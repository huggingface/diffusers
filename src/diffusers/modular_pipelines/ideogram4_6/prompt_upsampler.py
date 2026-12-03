# Copyright 2026 Ideogram AI and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Prompt upsampling for Ideogram 4.6 dev with Ideogram's magic-prompt LoRA.

Ideogram 4.6 dev is trained on structured JSON captions. The magic-prompt LoRA, trained on the pipeline's own Qwen3-VL
text encoder, rewrites a short prompt into that caption. The blocks here graft `prompt_enhancer_head` (the Qwen3-VL LM
head) onto the head-less `text_encoder` and prompt it the way the LoRA was trained. Load the adapter onto the text
encoder once, in float32 as it was trained (`load_adapter` alone would cast it to the text encoder's dtype), and switch
it on only while upsampling:

```py
from peft.tuners.tuners_utils import cast_adapter_dtype

lora = {"adapter_name": "magic_prompt", "adapter_kwargs": {"subfolder": "magic_prompt_lora"}}
text_encoder.load_adapter(repo_id, **lora)
cast_adapter_dtype(text_encoder, "magic_prompt")  # float32 LoRA layers
text_encoder.load_adapter(repo_id, **lora, hotswap=True)  # reload the float32 weights into them

text_encoder.enable_adapters()  # before upsampling
text_encoder.disable_adapters()  # before encoding prompts for image generation
```
"""

import io
import json
import math

import PIL.Image
import torch
from transformers import GenerationConfig, Qwen3VLModel, Qwen3VLProcessor

from ...pipelines.ideogram4_6.prompt_enhancer import Ideogram46PromptEnhancerHead
from ...utils import is_peft_available, logging
from ..modular_pipeline import ModularPipelineBlocks, PipelineState
from ..modular_pipeline_utils import ComponentSpec, InputParam, OutputParam
from .modular_pipeline import Ideogram46ModularPipeline


if is_peft_available():
    from peft.tuners.tuners_utils import BaseTunerLayer


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


# The system prompts the magic-prompt LoRA was trained with, verbatim (`magic_prompt_lora/system_prompts.json`).
TEXT_TO_IMAGE_BRIEF_SYSTEM_PROMPT = (
    "You receive short prompts and expand them into structured image-generation briefs. Output raw JSON only — no fences, no preamble:\n"
    "\n"
    "{\n"
    '  "aspect_ratio": "<W:H>",\n'
    '  "prompt": "<YAML-style structured brief, multi-line string>"\n'
    "}\n"
    "\n"
    '`aspect_ratio` uses colon notation (`1:1`, `16:9`, `9:16`, `4:5`, `3:2`, etc.); never `"auto"`. The `prompt` value is one YAML-style string with these sections in order, joined by `\\n`:\n'
    "\n"
    "```\n"
    "medium: <photograph | illustration | 3D render | graphic design>\n"
    "scene: <one sentence — setting, atmosphere, mood>\n"
    "elements:\n"
    "  - <subject 1 with key modifiers>\n"
    "  - <subject 2 ...>\n"
    "text:\n"
    "  - text: '<exact characters>'\n"
    "    position: '<placement>'\n"
    "description: <prose visual treatment — composition, palette, lighting, materials>\n"
    "```\n"
    "\n"
    "`scene`, `elements`, `position` and `description` are always English; only `text:` entry strings follow the brief's language and script. Use `text: []` only when the scene genuinely has none."
)
TEXT_TO_IMAGE_CAPTION_SYSTEM_PROMPT = (
    "You are a v4 JSON composer for image generation. Given a brief and an aspect ratio, emit a single bare minified JSON object with these top-level fields in this order:\n"
    "\n"
    "{\n"
    '  "aspect_ratio": "<W:H>",\n'
    '  "high_level_description": "...",\n'
    '  "compositional_deconstruction": {\n'
    '    "background": "...",\n'
    '    "elements": [{"type": "obj"|"text", "text": "..."?, "desc": "..."}]\n'
    "  }\n"
    "}\n"
    "\n"
    'JSON only — no fences, no extra keys, no bbox field. If the input aspect ratio is a specific `X:Y`, echo it. If it is `auto`, pick one for the brief (default `1:1` when nothing argues for a specific frame; never emit `"auto"`). `background` is the scene shell plus atmospheric and ground-surface context; distinct subjects, products, signs, props, and figures live in `elements`. Single subject = single element. On-object text is its own `text` element. Translate, don\'t elaborate.'
)
IMAGE_TO_IMAGE_SYSTEM_PROMPT = (
    "You are an image editing instruction assistant. Given one or more reference images — the\n"
    "first is the image being edited — their aspect ratios, and a user's edit request, generate\n"
    'the edit specification as a single JSON object. Emit "target_canvas" first, as one aspect\n'
    'ratio string "W:H": two positive integers reduced to lowest terms, with width divided by\n'
    "height between 1/6 and 6 inclusive. The user turn lists each reference's ratio in that form;\n"
    "when the canvas is a reference's shape, copy that reference's listed ratio exactly, and only\n"
    "clamp it to 1:6 or 6:1 if it lies outside the range; do not round it or replace it\n"
    "with a more familiar ratio. Choose a ratio yourself only when the\n"
    'requested shape comes from no reference. Then emit "instruction_caption" containing a\n'
    "high_level_instruction string and four lists: content_change_instructions,\n"
    "content_that_stay_the_same, style_change_instructions, and style_that_stay_the_same. Each\n"
    "list element gives a type and a description. Never emit a bounding box or any coordinate\n"
    "field; state position in words. Describe only the edit the request asks for; you cannot see\n"
    "the edited result.\n"
)

# The LoRA's sampling settings (`magic_prompt_lora/generation_config.json`).
PROMPT_UPSAMPLE_TEMPERATURE = 0.7
PROMPT_UPSAMPLE_TOP_P = 0.8
PROMPT_UPSAMPLE_TOP_K = 20

# Repos the upsampler's components load from by default. The LM head is the stock Qwen3-VL-8B-Instruct one, which
# the magic-prompt LoRA runs on, and the processor matches the one exported with the LoRA.
PROMPT_ENHANCER_HEAD_REPO = "diffusers/qwen3-vl-8b-instruct-lm-head"
PROCESSOR_REPO = "Qwen/Qwen3-VL-8B-Instruct"

# Training shrank larger references to this longest side, re-encoded as JPEG at this quality.
_REFERENCE_MAX_SIDE_PX = 1024
_REFERENCE_JPEG_QUALITY = 90
_MAX_ASPECT_QUOTIENT = 6

# Key orders of Ideogram's caption schema; the LLM sometimes writes keys in another order.
_ELEMENT_KEY_ORDER = ("type", "bbox", "text", "desc", "color_palette")
_INSTRUCTION_CAPTION_KEY_ORDER = (
    "high_level_instruction",
    "content_change_instructions",
    "content_that_stay_the_same",
    "style_change_instructions",
    "style_that_stay_the_same",
)
_INSTRUCTION_ENTRY_KEY_ORDER = ("type", "desc")


def build_prompt_enhancer(text_encoder, prompt_enhancer_head):
    """Combine the head-less Qwen3-VL `text_encoder` body with `prompt_enhancer_head` into a generative model.

    The body is shared by reference (no second copy in memory); only the small head is extra.
    """
    from accelerate import init_empty_weights
    from transformers import Qwen3VLForConditionalGeneration

    with init_empty_weights():
        enhancer = Qwen3VLForConditionalGeneration(text_encoder.config)
    enhancer.model = text_encoder
    enhancer.lm_head = prompt_enhancer_head.lm_head
    return enhancer.eval()


def lowest_terms_aspect_ratio(width: int, height: int) -> str:
    """`width:height` reduced by their gcd and clamped to 1:6..6:1, as in training."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Image size must be positive, got {width}x{height}.")
    if width > _MAX_ASPECT_QUOTIENT * height:
        return f"{_MAX_ASPECT_QUOTIENT}:1"
    if height > _MAX_ASPECT_QUOTIENT * width:
        return f"1:{_MAX_ASPECT_QUOTIENT}"
    divisor = math.gcd(width, height)
    return f"{width // divisor}:{height // divisor}"


def _text_to_image_user_turn(aspect_ratio: str, text: str) -> str:
    return f"Aspect ratio: {aspect_ratio}\nPrompt: {text}"


def _image_to_image_user_text(prompt: str, reference_sizes: list[tuple[int, int]]) -> str:
    lines = [
        f"  image {i}: {lowest_terms_aspect_ratio(width, height)}"
        for i, (width, height) in enumerate(reference_sizes, start=1)
    ]
    return "REFERENCE IMAGE ASPECT RATIOS:\n" + "\n".join(lines) + "\n\nUSER PROMPT:\n" + prompt


def _shrink_reference(image: PIL.Image.Image) -> PIL.Image.Image:
    """Downscale a reference the way training did; smaller images pass through unchanged."""
    if max(image.size) <= _REFERENCE_MAX_SIDE_PX:
        return image
    image = image.copy()
    image.thumbnail((_REFERENCE_MAX_SIDE_PX, _REFERENCE_MAX_SIDE_PX))
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=_REFERENCE_JPEG_QUALITY)
    buffer.seek(0)
    return PIL.Image.open(buffer)


def _strip_code_fences(text: str) -> str:
    text = text.strip()
    if not text.startswith("```"):
        return text
    lines = text.splitlines()[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _load_json_object(response: str, what: str) -> dict:
    try:
        data = json.loads(_strip_code_fences(response))
    except json.JSONDecodeError:
        data = None
    if not isinstance(data, dict):
        raise ValueError(f"The prompt enhancer LoRA did not return a JSON {what}: {response[:500]}")
    return data


def _parse_brief(response: str) -> str:
    brief = _load_json_object(response, "brief").get("prompt")
    if not isinstance(brief, str) or not brief.strip():
        raise ValueError(f"The prompt enhancer LoRA returned no brief: {response[:500]}")
    return brief


def _parse_text_to_image_caption(response: str) -> str:
    """The caption the transformer reads: no aspect ratio, no bboxes, element keys in schema order."""
    data = _load_json_object(response, "caption")
    data.pop("aspect_ratio", None)
    composition = data.get("compositional_deconstruction")
    elements = composition.get("elements") if isinstance(composition, dict) else None
    if isinstance(elements, list):
        composition["elements"] = [
            {k: element[k] for k in [*_ELEMENT_KEY_ORDER, *element] if k in element and k != "bbox"}
            if isinstance(element, dict)
            else element
            for element in elements
        ]
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def _parse_instruction_caption(response: str) -> str:
    """`{"instruction_caption": {...}}` with schema keys only, in schema order (`target_canvas` is dropped)."""
    caption = _load_json_object(response, "instruction caption").get("instruction_caption")
    if not isinstance(caption, dict):
        raise ValueError(f"The prompt enhancer LoRA returned no instruction_caption: {response[:500]}")
    ordered = {}
    for key in _INSTRUCTION_CAPTION_KEY_ORDER:
        if key not in caption:
            continue
        value = caption[key]
        if isinstance(value, list):
            value = [
                {k: entry[k] for k in _INSTRUCTION_ENTRY_KEY_ORDER if k in entry} if isinstance(entry, dict) else entry
                for entry in value
            ]
        ordered[key] = value
    return json.dumps({"instruction_caption": ordered}, ensure_ascii=False, separators=(",", ":"))


def _check_adapter_enabled(text_encoder: Qwen3VLModel) -> None:
    """Raise unless the text encoder carries a LoRA adapter that is switched on."""
    layers = (
        [module for module in text_encoder.modules() if isinstance(module, BaseTunerLayer)]
        if is_peft_available()
        else []
    )
    if not layers:
        raise ValueError(
            "Prompt upsampling needs Ideogram's magic-prompt LoRA on the text encoder: "
            "`text_encoder.load_adapter(repo_id, adapter_name='magic_prompt', "
            "adapter_kwargs={'subfolder': 'magic_prompt_lora'})` (needs `peft`)."
        )
    if any(layer.disable_adapters for layer in layers):
        raise ValueError("The text encoder's LoRA is switched off; call `text_encoder.enable_adapters()` first.")
    lora_dtypes = {p.dtype for layer in layers for name, p in layer.named_parameters() if "lora_" in name}
    if lora_dtypes != {torch.float32}:
        raise ValueError(
            f"The magic-prompt LoRA's weights are {sorted(map(str, lora_dtypes))}, not float32 as it was trained; "
            "load it as shown in `diffusers.modular_pipelines.ideogram4_6.prompt_upsampler`."
        )


def _generation_config(
    tokenizer, temperature: float, top_p: float, top_k: int, max_new_tokens: int
) -> GenerationConfig:
    """The LoRA's sampling settings; `temperature=0` is greedy."""
    im_end_id, end_of_text_id = tokenizer.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"])
    greedy = temperature <= 0
    return GenerationConfig(
        do_sample=not greedy,
        temperature=None if greedy else temperature,
        top_p=None if greedy else top_p,
        top_k=None if greedy else top_k,
        repetition_penalty=1.0,
        eos_token_id=[im_end_id, end_of_text_id],
        pad_token_id=end_of_text_id,
        bos_token_id=end_of_text_id,
        max_new_tokens=max_new_tokens,
    )


def _sampling_seed(generator: torch.Generator | list[torch.Generator] | None) -> int | None:
    if generator is None:
        return None
    generator = generator[0] if isinstance(generator, list) else generator
    return int(torch.randint(0, 2**63 - 1, (1,), generator=generator, device=generator.device).item())


def _generate(prompt_enhancer, processor, system_prompt, user_content, generation_config, seed, device) -> str:
    """One chat turn of the LoRA: the decoded response to `user_content` under `system_prompt`."""
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_content}]
    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    ).to(device)
    fork_devices = [device] if getattr(device, "type", None) == "cuda" else []
    with torch.no_grad(), torch.random.fork_rng(devices=fork_devices, enabled=seed is not None):
        if seed is not None:
            torch.manual_seed(seed)
        generated = prompt_enhancer.generate(**inputs, generation_config=generation_config)
    new_tokens = generated[0, inputs["input_ids"].shape[1] :]
    eos_ids = set(generation_config.eos_token_id)
    max_new_tokens = generation_config.max_new_tokens
    if len(new_tokens) >= max_new_tokens and int(new_tokens[-1]) not in eos_ids:
        raise ValueError(
            f"The prompt enhancer LoRA hit max_new_tokens={max_new_tokens}; its response is cut off. Raise "
            "`max_new_tokens`."
        )
    return processor.decode(new_tokens, skip_special_tokens=True)


def _upsample_components() -> list[ComponentSpec]:
    return [
        ComponentSpec("text_encoder", Qwen3VLModel, description="The Qwen3-VL text encoder, with the LoRA loaded."),
        ComponentSpec(
            "prompt_enhancer_head",
            Ideogram46PromptEnhancerHead,
            pretrained_model_name_or_path=PROMPT_ENHANCER_HEAD_REPO,
            description="The Qwen3-VL LM head, grafted onto the text encoder for prompt upsampling.",
        ),
        ComponentSpec(
            "processor",
            Qwen3VLProcessor,
            pretrained_model_name_or_path=PROCESSOR_REPO,
            description="The Qwen3-VL processor that builds the LoRA's chat prompts.",
        ),
    ]


def _sampling_inputs() -> list[InputParam]:
    return [
        InputParam(
            name="temperature",
            type_hint=float,
            default=PROMPT_UPSAMPLE_TEMPERATURE,
            description="Sampling temperature of the LoRA; 0 for greedy decoding.",
        ),
        InputParam(name="top_p", type_hint=float, default=PROMPT_UPSAMPLE_TOP_P, description="Top-p sampling."),
        InputParam(name="top_k", type_hint=int, default=PROMPT_UPSAMPLE_TOP_K, description="Top-k sampling."),
        InputParam(
            name="max_new_tokens",
            type_hint=int,
            default=2048,
            description="The most tokens each LoRA response may have; a longer one raises.",
        ),
        InputParam.template("generator"),
    ]


# auto_docstring
class Ideogram46PromptUpsampleStep(ModularPipelineBlocks):
    """
    Prompt upsampling step for text-to-image: Ideogram's magic-prompt LoRA expands each prompt into a brief, then the
    brief into the structured JSON caption Ideogram 4.6 dev reads. Needs the LoRA loaded on the text encoder and
    switched on.

      Components:
          text_encoder (`Qwen3VLModel`): The Qwen3-VL text encoder, with the LoRA loaded. prompt_enhancer_head
          (`Ideogram46PromptEnhancerHead`): The Qwen3-VL LM head, grafted onto the text encoder for prompt upsampling.
          [pretrained_model_name_or_path=diffusers/qwen3-vl-8b-instruct-lm-head] processor (`Qwen3VLProcessor`): The
          Qwen3-VL processor that builds the LoRA's chat prompts.
          [pretrained_model_name_or_path=Qwen/Qwen3-VL-8B-Instruct]

      Inputs:
          prompt (`str`):
              The prompt or prompts to guide image generation.
          height (`int`, *optional*):
              The height in pixels of the generated image.
          width (`int`, *optional*):
              The width in pixels of the generated image.
          temperature (`float`, *optional*, defaults to 0.7):
              Sampling temperature of the LoRA; 0 for greedy decoding.
          top_p (`float`, *optional*, defaults to 0.8):
              Top-p sampling.
          top_k (`int`, *optional*, defaults to 20):
              Top-k sampling.
          max_new_tokens (`int`, *optional*, defaults to 2048):
              The most tokens each LoRA response may have; a longer one raises.
          generator (`Generator`, *optional*):
              Torch generator for deterministic generation.

      Outputs:
          prompt (`list`):
              The upsampled JSON caption of each prompt.
    """

    model_name = "ideogram4_6"

    @property
    def description(self) -> str:
        return (
            "Prompt upsampling step for text-to-image: Ideogram's magic-prompt LoRA expands each prompt into a brief, "
            "then the brief into the structured JSON caption Ideogram 4.6 dev reads. Needs the LoRA loaded on the "
            "text encoder and switched on."
        )

    @property
    def expected_components(self) -> list[ComponentSpec]:
        return _upsample_components()

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam.template("prompt", required=True),
            InputParam.template("height"),
            InputParam.template("width"),
            *_sampling_inputs(),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [OutputParam(name="prompt", type_hint=list, description="The upsampled JSON caption of each prompt.")]

    @torch.no_grad()
    def __call__(
        self, components: Ideogram46ModularPipeline, state: PipelineState
    ) -> tuple[Ideogram46ModularPipeline, PipelineState]:
        block_state = self.get_block_state(state)

        _check_adapter_enabled(components.text_encoder)
        prompts = [block_state.prompt] if isinstance(block_state.prompt, str) else list(block_state.prompt)
        height = block_state.height or components.default_height
        width = block_state.width or components.default_width
        aspect_ratio = lowest_terms_aspect_ratio(width, height)

        processor = components.processor
        prompt_enhancer = build_prompt_enhancer(components.text_encoder, components.prompt_enhancer_head)
        generation_config = _generation_config(
            processor.tokenizer,
            block_state.temperature,
            block_state.top_p,
            block_state.top_k,
            block_state.max_new_tokens,
        )
        sampling_seed = _sampling_seed(block_state.generator)
        device = components._execution_device

        captions = []
        for i, text_prompt in enumerate(prompts):
            seed = None if sampling_seed is None else sampling_seed + i
            brief_turn = _text_to_image_user_turn(aspect_ratio, text_prompt)
            response = _generate(
                prompt_enhancer,
                processor,
                TEXT_TO_IMAGE_BRIEF_SYSTEM_PROMPT,
                [{"type": "text", "text": brief_turn}],
                generation_config,
                seed,
                device,
            )
            caption_turn = _text_to_image_user_turn(aspect_ratio, _parse_brief(response))
            response = _generate(
                prompt_enhancer,
                processor,
                TEXT_TO_IMAGE_CAPTION_SYSTEM_PROMPT,
                [{"type": "text", "text": caption_turn}],
                generation_config,
                seed,
                device,
            )
            captions.append(_parse_text_to_image_caption(response))
        block_state.prompt = captions

        self.set_block_state(state, block_state)
        return components, state


# auto_docstring
class Ideogram46ImageConditionedPromptUpsampleStep(ModularPipelineBlocks):
    """
    Prompt upsampling step for an edit: Ideogram's magic-prompt LoRA looks at the reference images and rewrites the
    edit request into the JSON instruction caption Ideogram 4.6 dev reads. Needs the LoRA loaded on the text encoder
    and switched on.

      Components:
          text_encoder (`Qwen3VLModel`): The Qwen3-VL text encoder, with the LoRA loaded. prompt_enhancer_head
          (`Ideogram46PromptEnhancerHead`): The Qwen3-VL LM head, grafted onto the text encoder for prompt upsampling.
          [pretrained_model_name_or_path=diffusers/qwen3-vl-8b-instruct-lm-head] processor (`Qwen3VLProcessor`): The
          Qwen3-VL processor that builds the LoRA's chat prompts.
          [pretrained_model_name_or_path=Qwen/Qwen3-VL-8B-Instruct]

      Inputs:
          prompt (`str`):
              The edit prompt (a single one).
          reference_images (`list`):
              The reference images of the edit, a list of PIL images.
          temperature (`float`, *optional*, defaults to 0.7):
              Sampling temperature of the LoRA; 0 for greedy decoding.
          top_p (`float`, *optional*, defaults to 0.8):
              Top-p sampling.
          top_k (`int`, *optional*, defaults to 20):
              Top-k sampling.
          max_new_tokens (`int`, *optional*, defaults to 2048):
              The most tokens each LoRA response may have; a longer one raises.
          generator (`Generator`, *optional*):
              Torch generator for deterministic generation.

      Outputs:
          prompt (`list`):
              The edit's JSON instruction caption.
    """

    model_name = "ideogram4_6"

    @property
    def description(self) -> str:
        return (
            "Prompt upsampling step for an edit: Ideogram's magic-prompt LoRA looks at the reference images and "
            "rewrites the edit request into the JSON instruction caption Ideogram 4.6 dev reads. Needs the LoRA "
            "loaded on the text encoder and switched on."
        )

    @property
    def expected_components(self) -> list[ComponentSpec]:
        return _upsample_components()

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam(name="prompt", required=True, type_hint=str, description="The edit prompt (a single one)."),
            InputParam(
                name="reference_images",
                required=True,
                type_hint=list,
                description="The reference images of the edit, a list of PIL images.",
            ),
            *_sampling_inputs(),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [OutputParam(name="prompt", type_hint=list, description="The edit's JSON instruction caption.")]

    @torch.no_grad()
    def __call__(
        self, components: Ideogram46ModularPipeline, state: PipelineState
    ) -> tuple[Ideogram46ModularPipeline, PipelineState]:
        block_state = self.get_block_state(state)

        _check_adapter_enabled(components.text_encoder)
        prompts = [block_state.prompt] if isinstance(block_state.prompt, str) else list(block_state.prompt)
        if len(prompts) != 1:
            raise ValueError(f"An edit takes a single prompt, got {len(prompts)}.")
        images = block_state.reference_images
        if not isinstance(images, list) or not images or not all(isinstance(i, PIL.Image.Image) for i in images):
            raise TypeError("`reference_images` must be a non-empty list of PIL images.")

        processor = components.processor
        prompt_enhancer = build_prompt_enhancer(components.text_encoder, components.prompt_enhancer_head)
        generation_config = _generation_config(
            processor.tokenizer,
            block_state.temperature,
            block_state.top_p,
            block_state.top_k,
            block_state.max_new_tokens,
        )
        content = [{"type": "image", "image": _shrink_reference(image)} for image in images]
        content.append(
            {"type": "text", "text": _image_to_image_user_text(prompts[0], [image.size for image in images])}
        )
        response = _generate(
            prompt_enhancer,
            processor,
            IMAGE_TO_IMAGE_SYSTEM_PROMPT,
            content,
            generation_config,
            _sampling_seed(block_state.generator),
            components._execution_device,
        )
        block_state.prompt = [_parse_instruction_caption(response)]

        self.set_block_state(state, block_state)
        return components, state
