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


import PIL.Image
import torch
from transformers import PreTrainedModel, Qwen2Tokenizer, Qwen3VLModel

from ...configuration_utils import FrozenDict
from ...image_processor import VaeImageProcessor
from ...models import AutoencoderKLFlux2
from ...utils import is_peft_available, is_transformers_version, logging
from ..modular_pipeline import ModularPipelineBlocks, PipelineState
from ..modular_pipeline_utils import ComponentSpec, ConfigSpec, InputParam, OutputParam
from .modular_pipeline import Ideogram46ModularPipeline


if is_peft_available():
    from peft.tuners.tuners_utils import BaseTunerLayer


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


# Hidden states of these Qwen3-VL decoder layers are concatenated to form the per-token
# text conditioning consumed by the Ideogram 4.6 dev transformer.
QWEN3_VL_ACTIVATION_LAYERS = (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35)


# Copied from diffusers.pipelines.ideogram4_6.pipeline_ideogram4_6._get_text_encoder_hidden_states
def _get_text_encoder_hidden_states(
    text_encoder: PreTrainedModel,
    token_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    pos_2d: torch.Tensor,
) -> list[torch.Tensor]:
    """Run the text encoder, returning the hidden states tapped at each activation layer."""
    # The model was trained on the last decoder layer's output before the final norm, which `hidden_states` holds
    # only with `tie_last_hidden_states=False`; set it for this call only.
    config = text_encoder.language_model.config
    tie_last_hidden_states = getattr(config, "tie_last_hidden_states", None)
    config.tie_last_hidden_states = False
    try:
        outputs = text_encoder(
            input_ids=token_ids, attention_mask=attention_mask, position_ids=pos_2d, output_hidden_states=True
        )
    finally:
        config.tie_last_hidden_states = tie_last_hidden_states
    # hidden_states[0] is the embedding output, so layer i is at index i + 1.
    return [outputs.hidden_states[i + 1] for i in QWEN3_VL_ACTIVATION_LAYERS]


def _encode_prompts(
    text_encoder: Qwen3VLModel,
    tokenizer: Qwen2Tokenizer,
    prompts: list[str],
    max_sequence_length: int,
    add_generation_prompt: bool,
    device: torch.device,
) -> tuple[torch.Tensor, list[int]]:
    """Encode chat-formatted prompts into per-token text features (left-padded to the longest prompt, padding zeroed)
    and their real token counts. Raises if a prompt has more than `max_sequence_length` tokens."""
    if is_peft_available() and any(
        isinstance(module, BaseTunerLayer) and not module.disable_adapters for module in text_encoder.modules()
    ):
        raise ValueError(
            "The text encoder has a LoRA switched on (e.g. the magic-prompt LoRA used for prompt upsampling); call "
            "`text_encoder.disable_adapters()` before encoding prompts for image generation."
        )
    tokenized = []
    for text_prompt in prompts:
        text = f"<|im_start|>user\n{text_prompt}<|im_end|>\n"
        if add_generation_prompt:
            text += "<|im_start|>assistant\n"
        toks = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        if toks.shape[0] > max_sequence_length:
            raise ValueError(f"prompt has {toks.shape[0]} tokens, exceeds max_sequence_length={max_sequence_length}")
        tokenized.append(toks)
    text_lengths = [int(toks.shape[0]) for toks in tokenized]

    batch_size = len(prompts)
    max_text_tokens = max(text_lengths)
    token_ids = torch.zeros(batch_size, max_text_tokens, dtype=torch.long)
    attention_mask = torch.zeros(batch_size, max_text_tokens, dtype=torch.long)
    text_position_ids = torch.zeros(batch_size, max_text_tokens, dtype=torch.long)
    for b, toks in enumerate(tokenized):
        offset = max_text_tokens - text_lengths[b]
        token_ids[b, offset:] = toks
        attention_mask[b, offset:] = 1
        text_position_ids[b, offset:] = torch.arange(text_lengths[b])

    attention_mask = attention_mask.to(device)
    selected = _get_text_encoder_hidden_states(
        text_encoder, token_ids.to(device), attention_mask, text_position_ids.to(device)
    )
    text_features = torch.stack(selected, dim=0).permute(1, 2, 3, 0).reshape(batch_size, max_text_tokens, -1)
    text_features = (text_features * attention_mask.to(text_features.dtype).unsqueeze(-1)).to(torch.float32)
    return text_features, text_lengths


# auto_docstring
class Ideogram46TextEncoderStep(ModularPipelineBlocks):
    """
    Text encoder step that tokenizes the prompt(s) and runs the Qwen3-VL text encoder, returning the per-token text
    features (concatenated from a fixed set of activation layers). Only the text tokens are encoded; the packed image
    tokens are appended later (the encoder is causal with image after text, so they never affect the text features).

      Components:
          - text_encoder (`Qwen3VLModel`): The Qwen3-VL text encoder.
          - tokenizer (`Qwen2Tokenizer`): The tokenizer paired with the text encoder.

      Configs:
          - max_sequence_length (default: 2048): Maximum number of tokens per prompt; longer prompts raise an error.

      Inputs:
          prompt (`str`):
              The prompt or prompts to guide image generation.

      Outputs:
          text_features (`Tensor`):
              Per-prompt text features (B, longest prompt's token count, llm_features_dim), padding zeroed.
          text_lengths (`list`):
              Per-prompt real text-token counts, used to lay out the packed sequence.
    """

    model_name = "ideogram4_6"

    def __init__(self):
        # Deferred from module scope so that importing this module does not require Transformers 5.18.
        if is_transformers_version("<", "5.18.0"):
            raise ImportError(
                "Ideogram 4.6 needs `transformers>=5.18.0` for the `tie_last_hidden_states` config flag."
            )
        super().__init__()

    @property
    def description(self) -> str:
        return (
            "Text encoder step that tokenizes the prompt(s) and runs the Qwen3-VL text encoder, returning the "
            "per-token text features (concatenated from a fixed set of activation layers). Only the text tokens are "
            "encoded; the packed image tokens are appended later (the encoder is causal with image after text, so "
            "they never affect the text features)."
        )

    @property
    def expected_components(self) -> list[ComponentSpec]:
        return [
            ComponentSpec("text_encoder", Qwen3VLModel, description="The Qwen3-VL text encoder."),
            ComponentSpec("tokenizer", Qwen2Tokenizer, description="The tokenizer paired with the text encoder."),
        ]

    @property
    def expected_configs(self) -> list[ConfigSpec]:
        return [
            ConfigSpec(
                name="max_sequence_length",
                default=2048,
                description="Maximum number of tokens per prompt; longer prompts raise an error.",
            )
        ]

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam.template("prompt", required=True),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [
            OutputParam(
                name="text_features",
                type_hint=torch.Tensor,
                description="Per-prompt text features (B, longest prompt's token count, llm_features_dim), padding zeroed.",
            ),
            OutputParam(
                name="text_lengths",
                type_hint=list,
                description="Per-prompt real text-token counts, used to lay out the packed sequence.",
            ),
        ]

    @torch.no_grad()
    def __call__(
        self, components: Ideogram46ModularPipeline, state: PipelineState
    ) -> tuple[Ideogram46ModularPipeline, PipelineState]:
        block_state = self.get_block_state(state)

        prompts = [block_state.prompt] if isinstance(block_state.prompt, str) else list(block_state.prompt)
        block_state.text_features, block_state.text_lengths = _encode_prompts(
            components.text_encoder,
            components.tokenizer,
            prompts,
            components.config.max_sequence_length,
            add_generation_prompt=True,
            device=components._execution_device,
        )

        self.set_block_state(state, block_state)
        return components, state


# auto_docstring
class Ideogram46ImageConditionedTextEncoderStep(ModularPipelineBlocks):
    """
    Text encoder step for an edit: encodes the prompt(s) like the text-to-image step, but without the assistant
    generation prompt, since the reference image tokens continue the user turn.

      Components:
          - text_encoder (`Qwen3VLModel`): The Qwen3-VL text encoder.
          - tokenizer (`Qwen2Tokenizer`): The tokenizer paired with the text encoder.

      Configs:
          - max_sequence_length (default: 2048): Maximum number of tokens per prompt; longer prompts raise an error.

      Inputs:
          prompt (`str`):
              The prompt or prompts to guide image generation.

      Outputs:
          text_features (`Tensor`):
              Per-prompt text features (B, longest prompt's token count, llm_features_dim), padding zeroed.
          text_lengths (`list`):
              Per-prompt real text-token counts, used to lay out the packed sequence.
    """

    model_name = "ideogram4_6"

    def __init__(self):
        # Deferred from module scope so that importing this module does not require Transformers 5.18.
        if is_transformers_version("<", "5.18.0"):
            raise ImportError(
                "Ideogram 4.6 needs `transformers>=5.18.0` for the `tie_last_hidden_states` config flag."
            )
        super().__init__()

    @property
    def description(self) -> str:
        return (
            "Text encoder step for an edit: encodes the prompt(s) like the text-to-image step, but without the "
            "assistant generation prompt, since the reference image tokens continue the user turn."
        )

    @property
    def expected_components(self) -> list[ComponentSpec]:
        return [
            ComponentSpec("text_encoder", Qwen3VLModel, description="The Qwen3-VL text encoder."),
            ComponentSpec("tokenizer", Qwen2Tokenizer, description="The tokenizer paired with the text encoder."),
        ]

    @property
    def expected_configs(self) -> list[ConfigSpec]:
        return [
            ConfigSpec(
                name="max_sequence_length",
                default=2048,
                description="Maximum number of tokens per prompt; longer prompts raise an error.",
            )
        ]

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam.template("prompt"),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [
            OutputParam(
                name="text_features",
                type_hint=torch.Tensor,
                description="Per-prompt text features (B, longest prompt's token count, llm_features_dim), padding zeroed.",
            ),
            OutputParam(
                name="text_lengths",
                type_hint=list,
                description="Per-prompt real text-token counts, used to lay out the packed sequence.",
            ),
        ]

    @torch.no_grad()
    def __call__(
        self, components: Ideogram46ModularPipeline, state: PipelineState
    ) -> tuple[Ideogram46ModularPipeline, PipelineState]:
        block_state = self.get_block_state(state)

        prompts = [block_state.prompt] if isinstance(block_state.prompt, str) else list(block_state.prompt)
        block_state.text_features, block_state.text_lengths = _encode_prompts(
            components.text_encoder,
            components.tokenizer,
            prompts,
            components.config.max_sequence_length,
            add_generation_prompt=False,
            device=components._execution_device,
        )

        self.set_block_state(state, block_state)
        return components, state


# auto_docstring
class Ideogram46ReferenceImageEncoderStep(ModularPipelineBlocks):
    """
    Step that VAE-encodes the reference images of an edit into normalized reference latents. `reference_images` is one
    list of images shared by every prompt, or one list per prompt. Without `height` and `width`, the output gets the
    size of the first reference image: it is generated at that size snapped to the reference token grid and resized
    back by the decode step.

      Components:
          - vae (`AutoencoderKLFlux2`)
          - image_processor (`VaeImageProcessor`)

      Configs:
          - min_image_side (default: 256): The shortest image side the model supports.

      Inputs:
          reference_images (`list`):
              The reference images of the edit: a list of PIL images shared by every prompt, or one list of PIL images
              per prompt.
          height (`int`, *optional*):
              The height in pixels of the generated image.
          width (`int`, *optional*):
              The width in pixels of the generated image.

      Outputs:
          reference_latents (`list`):
              The normalized latents of each reference image, one (1, C, H, W) tensor per image: a flat list when the
              prompts share the references, one list per prompt otherwise.
          height (`int`):
              The height the image is generated at (derived from the first reference image if not given).
          width (`int`):
              The width the image is generated at (derived from the first reference image if not given).
          output_size (`tuple`):
              (width, height) of the first reference image, to resize the decoded image to. None when `height` and
              `width` are given.
    """

    model_name = "ideogram4_6"

    max_reference_tokens = 20480

    @property
    def description(self) -> str:
        return (
            "Step that VAE-encodes the reference images of an edit into normalized reference latents. "
            "`reference_images` is one list of images shared by every prompt, or one list per prompt. Without "
            "`height` and `width`, the output gets the size of the first reference image: it is generated at that "
            "size snapped to the reference token grid and resized back by the decode step."
        )

    @property
    def expected_components(self) -> list[ComponentSpec]:
        return [
            ComponentSpec("vae", AutoencoderKLFlux2),
            ComponentSpec(
                "image_processor",
                VaeImageProcessor,
                config=FrozenDict({"vae_scale_factor": 16}),
                default_creation_method="from_config",
            ),
        ]

    @property
    def expected_configs(self) -> list[ConfigSpec]:
        return [
            ConfigSpec(name="min_image_side", default=256, description="The shortest image side the model supports.")
        ]

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam(
                name="reference_images",
                required=True,
                type_hint=list,
                description=(
                    "The reference images of the edit: a list of PIL images shared by every prompt, or one list of "
                    "PIL images per prompt."
                ),
            ),
            InputParam.template("height"),
            InputParam.template("width"),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [
            OutputParam(
                name="reference_latents",
                type_hint=list,
                description=(
                    "The normalized latents of each reference image, one (1, C, H, W) tensor per image: a flat list "
                    "when the prompts share the references, one list per prompt otherwise."
                ),
            ),
            OutputParam(
                name="height",
                type_hint=int,
                description="The height the image is generated at (derived from the first reference image if not given).",
            ),
            OutputParam(
                name="width",
                type_hint=int,
                description="The width the image is generated at (derived from the first reference image if not given).",
            ),
            OutputParam(
                name="output_size",
                type_hint=tuple,
                description=(
                    "(width, height) of the first reference image, to resize the decoded image to. None when `height` "
                    "and `width` are given."
                ),
            ),
        ]

    @staticmethod
    def _check_image_size(
        name: str,
        width: int,
        height: int,
        min_image_side: int,
        max_image_side: int = 8192,
        max_image_pixels: int = 4096 * 4096,
        max_aspect_ratio: float = 6.0,
    ) -> None:
        """Raise if a (width, height) is outside the sizes the model supports."""
        if (
            min(width, height) < min_image_side
            or max(width, height) > max_image_side
            or width * height > max_image_pixels
            or max(width, height) > max_aspect_ratio * min(width, height)
        ):
            raise ValueError(
                f"{name} is {width}x{height} (width x height), outside the sizes the model supports: each side from "
                f"{min_image_side} to {max_image_side} pixels, at most {max_image_pixels} pixels in "
                f"total and an aspect ratio of at most {max_aspect_ratio:g}:1."
            )

    @staticmethod
    def _snap_reference_size(
        size: tuple[int, int],
        pixels_per_side: int,
        max_reference_pixels: int = 4096 * 4096,
    ) -> tuple[int, int]:
        """Snap a (width, height) to multiples of `pixels_per_side`, covering at most `max_reference_pixels`."""
        width, height = size
        scale = min(1.0, (max_reference_pixels / float(width * height)) ** 0.5)
        new_width = max(pixels_per_side, int(width * scale) // pixels_per_side * pixels_per_side)
        new_height = max(pixels_per_side, int(height * scale) // pixels_per_side * pixels_per_side)
        return new_width, new_height

    @staticmethod
    def _encode_reference_image(
        image: PIL.Image.Image,
        vae: AutoencoderKLFlux2,
        image_processor: VaeImageProcessor,
        patch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Encode one reference image, already snapped to the reference token grid, into normalized latents
        (1, C, H, W)."""
        pixel_values = image_processor.preprocess(image).to(device=device, dtype=vae.dtype)
        z = vae.encode(pixel_values).latent_dist.mode().to(torch.float32)

        # The VAE batch-norm statistics live on the packed-channel latent space (per (patch, patch, ae_channels)
        # slot), so undo the packing to tile them over the latent grid.
        ae_channels = vae.config.latent_channels
        bn_mean = vae.bn.running_mean.to(device=z.device, dtype=z.dtype)
        bn_std = torch.sqrt(vae.bn.running_var + vae.config.batch_norm_eps).to(device=z.device, dtype=z.dtype)
        shift = bn_mean.view(patch_size, patch_size, ae_channels).permute(2, 0, 1)
        scale = bn_std.view(patch_size, patch_size, ae_channels).permute(2, 0, 1)
        _, _, latent_h, latent_w = z.shape
        tiles = (1, latent_h // patch_size, latent_w // patch_size)
        z = (z - shift.repeat(tiles)) / scale.repeat(tiles)
        return z

    @torch.no_grad()
    def __call__(
        self, components: Ideogram46ModularPipeline, state: PipelineState
    ) -> tuple[Ideogram46ModularPipeline, PipelineState]:
        block_state = self.get_block_state(state)

        # One list of images shared by every prompt, or one list of images per prompt.
        reference_images = block_state.reference_images
        if not isinstance(reference_images, list) or not reference_images:
            raise TypeError("`reference_images` must be a non-empty list of PIL images, or one such list per prompt.")
        per_prompt = all(isinstance(images, list) for images in reference_images)
        image_lists = reference_images if per_prompt else [reference_images]
        for images in image_lists:
            if not images or not all(isinstance(image, PIL.Image.Image) for image in images):
                raise TypeError(
                    "`reference_images` must be a non-empty list of PIL images, or one such list per prompt."
                )
        if (block_state.height is None) != (block_state.width is None):
            raise ValueError("Pass both `height` and `width`, or neither.")

        pixels_per_side = components.vae_scale_factor * components.reference_patch_size
        block_state.output_size = None
        if block_state.height is None:
            first_sizes = {images[0].size for images in image_lists}
            if len(first_sizes) > 1:
                raise ValueError(
                    "`height` and `width` are required when the prompts' first reference images differ in size: "
                    f"{sorted(first_sizes)}."
                )
            block_state.output_size = first_sizes.pop()
            block_state.width, block_state.height = self._snap_reference_size(block_state.output_size, pixels_per_side)

        device = components._execution_device
        reference_latents = []
        for images in image_lists:
            # Checked from the snapped sizes, before paying for the VAE.
            sizes = [self._snap_reference_size(image.size, pixels_per_side) for image in images]
            for i, (image, (w, h)) in enumerate(zip(images, sizes)):
                self._check_image_size(
                    f"Reference image {i} ({image.size[0]}x{image.size[1]} before resizing)",
                    w,
                    h,
                    min_image_side=components.config.min_image_side,
                )
            num_tokens = sum((w // pixels_per_side) * (h // pixels_per_side) for w, h in sizes)
            if num_tokens > self.max_reference_tokens:
                raise ValueError(
                    f"{len(images)} reference image(s) need {num_tokens} tokens at sizes {sizes}, exceeding "
                    f"max_reference_tokens={self.max_reference_tokens}."
                )

            latents = []
            for image, size in zip(images, sizes):
                image = image.convert("RGB")
                if size != image.size:
                    logger.warning(
                        f"Reference image {image.size} resized to {size}: sides must be multiples of "
                        f"{pixels_per_side} and cover at most 4096 * 4096 pixels."
                    )
                    image = image.resize(size, PIL.Image.Resampling.BICUBIC)
                z = self._encode_reference_image(
                    image, components.vae, components.image_processor, components.patch_size, device
                )
                latents.append(z)
            reference_latents.append(latents)
        block_state.reference_latents = reference_latents if per_prompt else reference_latents[0]

        self.set_block_state(state, block_state)
        return components, state
