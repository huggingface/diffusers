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

import pytest
import torch

from diffusers import Ideogram46Transformer2DModel
from diffusers.models.transformers.transformer_ideogram4_6 import (
    IMAGE_POSITION_OFFSET,
    INPUT_IMAGE_LATENT_INDICATOR,
    LLM_TOKEN_INDICATOR,
    OUTPUT_IMAGE_INDICATOR,
    SEQUENCE_PADDING_INDICATOR,
    Ideogram46MRoPE,
)
from diffusers.utils.torch_utils import randn_tensor

from ...testing_utils import enable_full_determinism, torch_device
from ..testing_utils import (
    AttentionTesterMixin,
    BaseModelTesterConfig,
    LoraTesterMixin,
    MemoryTesterMixin,
    ModelTesterMixin,
    SingleFileTesterMixin,
    TrainingTesterMixin,
)


enable_full_determinism()


class Ideogram46TransformerTesterConfig(BaseModelTesterConfig):
    _hidden_size = 32
    _num_heads = 4
    _head_dim = _hidden_size // _num_heads  # 8
    _in_channels = 16
    _ref_in_channels = 8
    _llm_features_dim = 24
    _max_text_tokens = 4
    _num_reference_tokens = 4
    _num_image_tokens = 4

    @property
    def model_class(self):
        return Ideogram46Transformer2DModel

    @property
    def main_input_name(self) -> str:
        return "hidden_states"

    @property
    def _seq_len(self) -> int:
        return self._max_text_tokens + self._num_reference_tokens + self._num_image_tokens

    @property
    def output_shape(self) -> tuple[int, ...]:
        return (1, self._seq_len, self._in_channels)

    @property
    def input_shape(self) -> tuple[int, ...]:
        return (1, self._seq_len, self._in_channels)

    @property
    def model_split_percents(self) -> list:
        return [0.9, 0.9, 0.9]

    @property
    def generator(self):
        return torch.Generator("cpu").manual_seed(0)

    def get_init_dict(self) -> dict:
        return {
            "in_channels": self._in_channels,
            "ref_in_channels": self._ref_in_channels,
            "num_layers": 2,
            "attention_head_dim": self._head_dim,
            "num_attention_heads": self._num_heads,
            "intermediate_size": 32,
            "adaln_dim": 16,
            "llm_features_dim": self._llm_features_dim,
            "rope_theta": 10_000,
            "mrope_section": (2, 1, 1),
            "norm_eps": 1e-5,
        }

    def get_dummy_inputs(self) -> dict[str, torch.Tensor]:
        batch_size = 1
        max_text_tokens = self._max_text_tokens
        num_reference_tokens = self._num_reference_tokens
        num_image_tokens = self._num_image_tokens
        seq_len = self._seq_len
        # Packed layout: [text][reference latents][image].
        ref_start = max_text_tokens
        image_start = max_text_tokens + num_reference_tokens

        hidden_states = torch.zeros(
            batch_size, seq_len, self._in_channels, device=torch_device, dtype=self.torch_dtype
        )
        hidden_states[:, image_start:] = randn_tensor(
            (batch_size, num_image_tokens, self._in_channels),
            generator=self.generator,
            device=torch_device,
            dtype=self.torch_dtype,
        )

        encoder_hidden_states = torch.zeros(
            batch_size, seq_len, self._llm_features_dim, device=torch_device, dtype=self.torch_dtype
        )
        encoder_hidden_states[:, :max_text_tokens] = randn_tensor(
            (batch_size, max_text_tokens, self._llm_features_dim),
            generator=self.generator,
            device=torch_device,
            dtype=self.torch_dtype,
        )

        reference_hidden_states = torch.zeros(
            batch_size, seq_len, self._ref_in_channels, device=torch_device, dtype=self.torch_dtype
        )
        reference_hidden_states[:, ref_start:image_start] = randn_tensor(
            (batch_size, num_reference_tokens, self._ref_in_channels),
            generator=self.generator,
            device=torch_device,
            dtype=self.torch_dtype,
        )

        position_ids = torch.zeros(batch_size, seq_len, 3, dtype=torch.long, device=torch_device)
        text_pos = torch.arange(max_text_tokens, device=torch_device)
        position_ids[:, :max_text_tokens, 0] = text_pos
        position_ids[:, :max_text_tokens, 1] = text_pos
        position_ids[:, :max_text_tokens, 2] = text_pos
        # Reference tokens get a 2x2 grid anchored right after the text positions.
        ref_h = torch.tensor([0, 0, 1, 1], device=torch_device)
        ref_w = torch.tensor([0, 1, 0, 1], device=torch_device)
        position_ids[:, ref_start:image_start, 0] = max_text_tokens
        position_ids[:, ref_start:image_start, 1] = ref_h + max_text_tokens
        position_ids[:, ref_start:image_start, 2] = ref_w + max_text_tokens
        # Image tokens get a 2x2 grid with the IMAGE_POSITION_OFFSET applied.
        image_h = torch.tensor([0, 0, 1, 1], device=torch_device)
        image_w = torch.tensor([0, 1, 0, 1], device=torch_device)
        position_ids[:, image_start:, 0] = IMAGE_POSITION_OFFSET
        position_ids[:, image_start:, 1] = image_h + IMAGE_POSITION_OFFSET
        position_ids[:, image_start:, 2] = image_w + IMAGE_POSITION_OFFSET

        segment_ids = torch.ones(batch_size, seq_len, dtype=torch.long, device=torch_device)
        indicator = torch.empty(batch_size, seq_len, dtype=torch.long, device=torch_device)
        indicator[:, :max_text_tokens] = LLM_TOKEN_INDICATOR
        indicator[:, ref_start:image_start] = INPUT_IMAGE_LATENT_INDICATOR
        indicator[:, image_start:] = OUTPUT_IMAGE_INDICATOR
        timestep = torch.tensor([0.5], device=torch_device, dtype=self.torch_dtype)

        return {
            "hidden_states": hidden_states,
            "encoder_hidden_states": encoder_hidden_states,
            "reference_hidden_states": reference_hidden_states,
            "timestep": timestep,
            "position_ids": position_ids,
            "segment_ids": segment_ids,
            "indicator": indicator,
        }


class TestIdeogram46Transformer(Ideogram46TransformerTesterConfig, ModelTesterMixin):
    """Core model tests for Ideogram 4.6 dev Transformer."""

    def _text_to_image_inputs(self):
        # Turn the reference positions into padding, so the sample has no reference tokens.
        inputs = self.get_dummy_inputs()
        ref_start, image_start = self._max_text_tokens, self._max_text_tokens + self._num_reference_tokens
        inputs["indicator"][:, ref_start:image_start] = SEQUENCE_PADDING_INDICATOR
        inputs["segment_ids"][:, ref_start:image_start] = SEQUENCE_PADDING_INDICATOR
        return inputs

    def test_reference_hidden_states_is_optional(self):
        model = self.model_class(**self.get_init_dict()).to(torch_device).eval()
        inputs = self._text_to_image_inputs()
        with torch.no_grad():
            with_zeros = model(
                **{**inputs, "reference_hidden_states": torch.zeros_like(inputs["reference_hidden_states"])}
            )
            del inputs["reference_hidden_states"]
            without = model(**inputs)
        assert torch.equal(with_zeros.sample, without.sample)

    def test_reference_positions_need_reference_hidden_states(self):
        model = self.model_class(**self.get_init_dict()).to(torch_device).eval()
        inputs = self.get_dummy_inputs()
        del inputs["reference_hidden_states"]
        with pytest.raises(ValueError, match="no `reference_hidden_states`"):
            model(**inputs)

    def test_preprojected_encoder_hidden_states_matches_raw(self):
        model = self.model_class(**self.get_init_dict()).to(torch_device).eval()
        inputs = self.get_dummy_inputs()
        text_seq_len = self._max_text_tokens
        text_mask = (inputs["indicator"][:, :text_seq_len] == LLM_TOKEN_INDICATOR).to(inputs["hidden_states"].dtype)
        text_mask = text_mask.unsqueeze(-1)
        with torch.no_grad():
            raw = inputs["encoder_hidden_states"][:, :text_seq_len]
            projected = model.llm_cond_proj(model.llm_cond_norm(raw * text_mask)) * text_mask
            raw_out = model(**inputs).sample
            # A shorter conditioning tensor skips the image positions, which are all zeros in `raw`.
            projected_inputs = {
                **inputs,
                "encoder_hidden_states": projected,
            }
            projected_out = model(**projected_inputs).sample
            # A full-sequence pre-projected tensor still masks non-LLM positions internally.
            full_projected = torch.full(
                (*inputs["encoder_hidden_states"].shape[:2], model.hidden_size),
                3.0,
                dtype=inputs["encoder_hidden_states"].dtype,
                device=inputs["encoder_hidden_states"].device,
            )
            full_projected[:, :text_seq_len] = projected
            full_projected_inputs = {
                **inputs,
                "encoder_hidden_states": full_projected,
            }
            full_projected_out = model(**full_projected_inputs).sample
        assert projected_out.shape == raw_out.shape
        assert torch.allclose(projected_out, raw_out, atol=1e-5, rtol=1e-5)
        assert torch.allclose(full_projected_out, raw_out, atol=1e-5, rtol=1e-5)


class TestIdeogram46TransformerMemory(Ideogram46TransformerTesterConfig, MemoryTesterMixin):
    """Memory optimization tests for Ideogram 4.6 dev Transformer."""


class TestIdeogram46TransformerTraining(Ideogram46TransformerTesterConfig, TrainingTesterMixin):
    """Training tests for Ideogram 4.6 dev Transformer."""

    def test_gradient_checkpointing_is_applied(self):
        expected_set = {"Ideogram46Transformer2DModel"}
        super().test_gradient_checkpointing_is_applied(expected_set=expected_set)


class TestIdeogram46TransformerAttention(Ideogram46TransformerTesterConfig, AttentionTesterMixin):
    """Attention processor tests for Ideogram 4.6 dev Transformer."""


def test_ideogram4_6_mrope_is_autocast_invariant():
    # Ideogram 4.6 dev's image positions start at IMAGE_POSITION_OFFSET (65536), so the rotary matmul must
    # run in float32: under an ambient autocast it would otherwise execute in bfloat16 and round every
    # image position to the same value, collapsing all spatial information (the decoded image goes flat).
    rope = Ideogram46MRoPE(head_dim=256, base=5_000_000, mrope_section=(24, 20, 20)).to(torch_device)
    position_ids = torch.tensor([[[0, 0, 0], [0, 0, 1], [0, 63, 63]]], device=torch_device) + IMAGE_POSITION_OFFSET

    cos_ref, sin_ref = rope(position_ids)
    with torch.autocast(device_type=torch.device(torch_device).type, dtype=torch.bfloat16):
        cos_ac, sin_ac = rope(position_ids)

    # Distinct image positions must keep distinct embeddings, identical to the float32 computation.
    assert not torch.equal(cos_ac[0, 0], cos_ac[0, 1])
    assert torch.equal(cos_ac, cos_ref)
    assert torch.equal(sin_ac, sin_ref)


class TestIdeogram46TransformerLoRA(Ideogram46TransformerTesterConfig, LoraTesterMixin):
    pass


class TestIdeogram46TransformerSingleFile(Ideogram46TransformerTesterConfig, SingleFileTesterMixin):
    @property
    def ckpt_path(self):
        return "https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy/blob/main/diffusion_models/ideogram_4.6_bf16.safetensors"

    @property
    def pretrained_model_name_or_path(self):
        return "ideogram-ai/Ideogram-4.6-dev"

    @property
    def pretrained_model_kwargs(self):
        return {"subfolder": "transformer"}

    @property
    def torch_dtype(self):
        return torch.bfloat16
