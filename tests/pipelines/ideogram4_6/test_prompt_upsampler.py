# coding=utf-8
# Copyright 2026 HuggingFace Inc.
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

"""Tests for `Ideogram46AutoPromptUpsampleStep` (the magic-prompt LoRA), on tiny models and a tiny random adapter."""

import json

import numpy as np
import PIL.Image
import pytest
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from diffusers import Ideogram46AutoBlocks, Ideogram46AutoPromptUpsampleStep, Ideogram46PromptEnhancerHead
from diffusers.modular_pipelines.ideogram4_6.prompt_upsampler import (
    IMAGE_TO_IMAGE_SYSTEM_PROMPT,
    TEXT_TO_IMAGE_BRIEF_SYSTEM_PROMPT,
    TEXT_TO_IMAGE_CAPTION_SYSTEM_PROMPT,
    build_prompt_enhancer,
    lowest_terms_aspect_ratio,
)
from diffusers.utils import is_peft_available

from ...testing_utils import torch_device
from .test_pipeline_ideogram4_6 import (  # noqa: F401 (`_allow_tiny_images` is an autouse fixture)
    _TEXT_HIDDEN_SIZE,
    _VOCAB_SIZE,
    _allow_tiny_images,
    _get_dummy_components,
    _get_dummy_inputs,
)


if is_peft_available():
    from peft import LoraConfig, get_peft_model
    from peft.tuners.tuners_utils import cast_adapter_dtype

pytestmark = pytest.mark.skipif(not is_peft_available(), reason="requires peft")

_TINY_PROCESSOR = "hf-internal-testing/tiny-random-Qwen2VLForConditionalGeneration"
_LORA = {"adapter_name": "magic_prompt"}
_BRIEF_TEXT = "medium: photograph\nscene: A dog on a beach.\nelements:\n  - a dog"
_CAPTION = {
    "aspect_ratio": "2:1",
    "high_level_description": "A dog on a beach.",
    "compositional_deconstruction": {
        "background": "A beach.",
        "elements": [
            {"desc": "A sign.", "text": "SURF", "type": "text"},
            {"type": "obj", "bbox": [0, 0, 500, 500], "desc": "A dog."},
        ],
    },
}
_EXPECTED_CAPTION = (
    '{"high_level_description":"A dog on a beach.","compositional_deconstruction":{"background":"A beach.",'
    '"elements":[{"type":"text","text":"SURF","desc":"A sign."},{"type":"obj","desc":"A dog."}]}}'
)
_INSTRUCTION = {
    "target_canvas": {"aspect_ratio": "3:2"},
    "instruction_caption": {
        "content_change_instructions": [{"desc": "The car is red.", "type": "obj"}],
        "high_level_instruction": "Make the car red.",
        "content_that_stay_the_same": [{"type": "obj", "desc": "The street."}],
        "style_change_instructions": [],
        "style_that_stay_the_same": [{"type": "style", "desc": "Photo."}],
    },
}


def _head():
    torch.manual_seed(1)
    return Ideogram46PromptEnhancerHead(hidden_size=_TEXT_HIDDEN_SIZE, vocab_size=_VOCAB_SIZE)


def _load_lora(text_encoder, adapter_dir):
    """Load the adapter in float32, as the docs show."""
    text_encoder.load_adapter(adapter_dir, **_LORA)
    cast_adapter_dtype(text_encoder, "magic_prompt")
    text_encoder.load_adapter(adapter_dir, **_LORA, hotswap=True)


@pytest.fixture(scope="module")
def adapter_dir(tmp_path_factory):
    """A random adapter saved from the generative model, as the magic-prompt LoRA is."""
    path = tmp_path_factory.mktemp("magic_prompt_lora")
    components = _get_dummy_components()
    peft_model = get_peft_model(
        build_prompt_enhancer(components["text_encoder"], _head()),
        LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj", "qkv"], init_lora_weights=False),
    )
    peft_model.save_pretrained(str(path))
    return str(path)


def _upsampler(adapter_dir=None, text_encoder=None):
    text_encoder = text_encoder if text_encoder is not None else _get_dummy_components()["text_encoder"]
    if adapter_dir is not None:
        _load_lora(text_encoder, adapter_dir)
    upsampler = Ideogram46AutoPromptUpsampleStep().init_pipeline()
    upsampler.update_components(
        text_encoder=text_encoder,
        prompt_enhancer_head=_head(),
        processor=AutoProcessor.from_pretrained(_TINY_PROCESSOR),
    )
    upsampler.to(torch_device)
    return upsampler


def _hidden(text_encoder):
    with torch.no_grad():
        ids = torch.tensor([[1, 2, 3, 4, 5]], device=text_encoder.device)
        return text_encoder(input_ids=ids).last_hidden_state


def _stub_generate(upsampler, monkeypatch, responses):
    """Answer each generate call with the next response; record the kwargs and whether the adapter was on."""
    tokenizer = upsampler.processor.tokenizer
    end_of_turn = tokenizer.convert_tokens_to_ids("<|im_end|>")
    q_proj = upsampler.text_encoder.language_model.layers[0].self_attn.q_proj
    pending = list(responses)
    calls = []

    def fake_generate(self, **kwargs):
        calls.append({**kwargs, "adapter_enabled": not q_proj.disable_adapters})
        answer = tokenizer(pending.pop(0), return_tensors="pt")["input_ids"].to(kwargs["input_ids"].device)
        end = torch.tensor([[end_of_turn]], device=answer.device)
        return torch.cat([kwargs["input_ids"], answer, end], dim=1)

    monkeypatch.setattr(Qwen3VLForConditionalGeneration, "generate", fake_generate)
    return calls


def _sent(upsampler, call):
    return upsampler.processor.tokenizer.decode(call["input_ids"][0])


def test_text_to_image_runs_brief_then_caption(adapter_dir, monkeypatch):
    upsampler = _upsampler(adapter_dir)
    upsampler.text_encoder.enable_adapters()
    brief = json.dumps({"aspect_ratio": "2:1", "prompt": _BRIEF_TEXT})
    calls = _stub_generate(upsampler, monkeypatch, [brief, json.dumps(_CAPTION)])

    captions = upsampler(prompt="a dog on a beach", height=16, width=32, output="prompt")

    assert captions == [_EXPECTED_CAPTION]
    first, second = calls
    assert _sent(upsampler, first).endswith(
        f"<|im_start|>system\n{TEXT_TO_IMAGE_BRIEF_SYSTEM_PROMPT}<|im_end|>\n"
        "<|im_start|>user\nAspect ratio: 2:1\nPrompt: a dog on a beach<|im_end|>\n<|im_start|>assistant\n"
    )
    assert _sent(upsampler, second).endswith(
        f"<|im_start|>system\n{TEXT_TO_IMAGE_CAPTION_SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\nAspect ratio: 2:1\nPrompt: {_BRIEF_TEXT}<|im_end|>\n<|im_start|>assistant\n"
    )
    for call in calls:
        assert call["adapter_enabled"]
        config = call["generation_config"]
        assert (config.do_sample, config.temperature, config.top_p, config.top_k) == (True, 0.7, 0.8, 20)
        assert config.max_new_tokens == 2048


def test_edit_writes_an_instruction_caption(adapter_dir, monkeypatch):
    upsampler = _upsampler(adapter_dir)
    upsampler.text_encoder.enable_adapters()
    calls = _stub_generate(upsampler, monkeypatch, [json.dumps(_INSTRUCTION)])
    references = [PIL.Image.new("RGB", (1500, 1000)), PIL.Image.new("RGB", (700, 100))]

    captions = upsampler(prompt="make the car red", reference_images=references, output="prompt")

    assert captions == [
        json.dumps(
            {
                "instruction_caption": {
                    "high_level_instruction": "Make the car red.",
                    "content_change_instructions": [{"type": "obj", "desc": "The car is red."}],
                    "content_that_stay_the_same": [{"type": "obj", "desc": "The street."}],
                    "style_change_instructions": [],
                    "style_that_stay_the_same": [{"type": "style", "desc": "Photo."}],
                }
            },
            separators=(",", ":"),
        )
    ]
    (call,) = calls
    sent = _sent(upsampler, call)
    assert f"<|im_start|>system\n{IMAGE_TO_IMAGE_SYSTEM_PROMPT}<|im_end|>" in sent
    assert sent.count("<|vision_start|>") == 2
    assert sent.endswith(
        "<|vision_end|>REFERENCE IMAGE ASPECT RATIOS:\n  image 1: 3:2\n  image 2: 6:1\n\n"
        "USER PROMPT:\nmake the car red<|im_end|>\n<|im_start|>assistant\n"
    )
    assert call["adapter_enabled"]


def test_edit_takes_a_single_prompt(adapter_dir):
    upsampler = _upsampler(adapter_dir)
    upsampler.text_encoder.enable_adapters()
    with pytest.raises(ValueError, match="single prompt"):
        upsampler(prompt=["a", "b"], reference_images=[PIL.Image.new("RGB", (32, 32))], output="prompt")


def test_temperature_zero_is_greedy(adapter_dir, monkeypatch):
    upsampler = _upsampler(adapter_dir)
    upsampler.text_encoder.enable_adapters()
    calls = _stub_generate(upsampler, monkeypatch, [json.dumps({"prompt": _BRIEF_TEXT}), json.dumps(_CAPTION)])

    upsampler(prompt="a dog", temperature=0, output="prompt")

    for call in calls:
        config = call["generation_config"]
        assert (config.do_sample, config.temperature, config.top_p, config.top_k) == (False, None, None, None)


@pytest.mark.parametrize("response", ["not json", '{"aspect_ratio": "1:1"}', '{"prompt": ""}'])
def test_bad_brief_raises(adapter_dir, monkeypatch, response):
    upsampler = _upsampler(adapter_dir)
    upsampler.text_encoder.enable_adapters()
    _stub_generate(upsampler, monkeypatch, [response])
    with pytest.raises(ValueError, match="brief"):
        upsampler(prompt="a dog", output="prompt")


def test_real_generate_stops_at_max_new_tokens(adapter_dir):
    upsampler = _upsampler(adapter_dir)
    upsampler.text_encoder.enable_adapters()
    with pytest.raises(ValueError, match="hit max_new_tokens=3"):
        upsampler(prompt="a dog", max_new_tokens=3, generator=torch.manual_seed(0), output="prompt")


def test_needs_the_lora_switched_on(adapter_dir):
    with pytest.raises(ValueError, match="needs Ideogram's magic-prompt LoRA"):
        _upsampler()(prompt="a dog", output="prompt")
    upsampler = _upsampler(adapter_dir)
    upsampler.text_encoder.disable_adapters()
    with pytest.raises(ValueError, match="enable_adapters"):
        upsampler(prompt="a dog", output="prompt")


def test_needs_a_float32_lora(adapter_dir):
    text_encoder = _get_dummy_components()["text_encoder"].to(torch.bfloat16)
    # `load_adapter` alone casts the LoRA to the text encoder's dtype.
    text_encoder.load_adapter(adapter_dir, **_LORA)
    upsampler = _upsampler(text_encoder=text_encoder)
    with pytest.raises(ValueError, match="not float32"):
        upsampler(prompt="a dog", output="prompt")

    text_encoder = _get_dummy_components()["text_encoder"].to(torch.bfloat16)
    _load_lora(text_encoder, adapter_dir)
    assert {p.dtype for name, p in text_encoder.named_parameters() if "lora_" in name} == {torch.float32}


def test_auto_step_picks_the_workflow():
    blocks = Ideogram46AutoPromptUpsampleStep()
    text2image = blocks.get_execution_blocks(prompt="a dog")
    edit = blocks.get_execution_blocks(prompt="a dog", reference_images=[PIL.Image.new("RGB", (32, 32))])
    assert type(text2image).__name__ == "Ideogram46PromptUpsampleStep"
    assert type(edit).__name__ == "Ideogram46ImageConditionedPromptUpsampleStep"


def test_the_lora_only_changes_the_text_encoder_while_on(adapter_dir):
    components = _get_dummy_components()
    text_encoder = components["text_encoder"]
    pipe = Ideogram46AutoBlocks().init_pipeline()
    pipe.update_components(**components)
    pipe.to(torch_device)
    hidden_before = _hidden(text_encoder)
    image_before = pipe(**_get_dummy_inputs(), output="images")

    _load_lora(text_encoder, adapter_dir)
    text_encoder.enable_adapters()
    assert not torch.allclose(_hidden(text_encoder), hidden_before)
    with pytest.raises(ValueError, match="disable_adapters"):
        pipe(**_get_dummy_inputs(), output="images")

    text_encoder.disable_adapters()
    assert torch.equal(_hidden(text_encoder), hidden_before)
    assert np.array_equal(np.asarray(pipe(**_get_dummy_inputs(), output="images")), np.asarray(image_before))


@pytest.mark.parametrize(
    ("size", "expected"), [((1024, 1024), "1:1"), ((1500, 1000), "3:2"), ((700, 100), "6:1"), ((100, 1000), "1:6")]
)
def test_lowest_terms_aspect_ratio(size, expected):
    assert lowest_terms_aspect_ratio(*size) == expected
