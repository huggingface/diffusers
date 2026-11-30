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

from diffusers import ConsisIDTransformer3DModel
from diffusers.utils.torch_utils import randn_tensor

from ...testing_utils import enable_full_determinism, torch_device
from ..testing_utils import (
    BaseModelTesterConfig,
    MemoryTesterMixin,
    ModelTesterMixin,
    TrainingTesterMixin,
)


enable_full_determinism()


class ConsisIDTransformerTesterConfig(BaseModelTesterConfig):
    @property
    def model_class(self):
        return ConsisIDTransformer3DModel

    @property
    def main_input_name(self) -> str:
        return "hidden_states"

    @property
    def input_shape(self) -> tuple:
        return (1, 4, 8, 8)

    @property
    def output_shape(self) -> tuple:
        return (1, 4, 8, 8)

    @property
    def generator(self):
        return torch.Generator("cpu").manual_seed(0)

    def get_init_dict(self) -> dict:
        return {
            "num_attention_heads": 2,
            "attention_head_dim": 8,
            "in_channels": 4,
            "out_channels": 4,
            "time_embed_dim": 2,
            "text_embed_dim": 8,
            "num_layers": 1,
            "sample_width": 8,
            "sample_height": 8,
            "sample_frames": 8,
            "patch_size": 2,
            "temporal_compression_ratio": 4,
            "max_text_seq_length": 8,
            "cross_attn_interval": 1,
            "is_kps": False,
            "is_train_face": True,
            "cross_attn_dim_head": 1,
            "cross_attn_num_heads": 1,
            "LFE_id_dim": 2,
            "LFE_vit_dim": 2,
            "LFE_depth": 5,
            "LFE_dim_head": 8,
            "LFE_num_heads": 2,
            "LFE_num_id_token": 1,
            "LFE_num_querie": 1,
            "LFE_output_dim": 10,
            "LFE_ff_mult": 1,
            "LFE_num_scale": 1,
        }

    def get_dummy_inputs(self, batch_size: int = 2) -> dict[str, torch.Tensor]:
        num_channels = 4
        num_frames = 1
        height = width = 8
        embedding_dim = 8
        sequence_length = 8

        return {
            "hidden_states": randn_tensor(
                (batch_size, num_frames, num_channels, height, width), generator=self.generator, device=torch_device
            ),
            "encoder_hidden_states": randn_tensor(
                (batch_size, sequence_length, embedding_dim), generator=self.generator, device=torch_device
            ),
            "timestep": torch.randint(0, 1000, size=(batch_size,), generator=self.generator).to(torch_device),
            "id_vit_hidden": [torch.ones([batch_size, 2, 2]).to(torch_device)] * 1,
            "id_cond": torch.ones(batch_size, 2).to(torch_device),
        }


class TestConsisIDTransformer(ConsisIDTransformerTesterConfig, ModelTesterMixin):
    @pytest.mark.parametrize("gradient_checkpointing", [False, True])
    def test_attention_kwargs_mask_joint_attention(self, gradient_checkpointing):
        model = self.model_class(**self.get_init_dict()).to(torch_device)
        if gradient_checkpointing:
            model.enable_gradient_checkpointing()

        inputs = self.get_dummy_inputs(batch_size=1)
        _, num_frames, _, height, width = inputs["hidden_states"].shape
        patch_size = model.config.patch_size
        num_video_tokens = num_frames * (height // patch_size) * (width // patch_size)
        num_text_tokens = inputs["encoder_hidden_states"].shape[1]
        attention_mask = torch.ones(1, 1, 1, num_text_tokens + num_video_tokens, dtype=torch.bool, device=torch_device)
        attention_mask[..., 0] = False
        attention_kwargs = {"attention_mask": attention_mask}

        encoder_hidden_states = inputs["encoder_hidden_states"].clone()
        encoder_hidden_states[:, 0, 0] += 20
        changed_inputs = {**inputs, "encoder_hidden_states": encoder_hidden_states}

        with torch.no_grad():
            expected = model(**inputs, attention_kwargs=attention_kwargs).sample
            unmasked = model(**changed_inputs).sample
        actual = model(**changed_inputs, attention_kwargs=attention_kwargs).sample
        torch.testing.assert_close(actual, expected)
        assert not torch.allclose(unmasked, expected)
        actual.square().mean().backward()


class TestConsisIDTransformerMemory(ConsisIDTransformerTesterConfig, MemoryTesterMixin):
    pass


class TestConsisIDTransformerTraining(ConsisIDTransformerTesterConfig, TrainingTesterMixin):
    def test_gradient_checkpointing_is_applied(self):
        expected_set = {"ConsisIDTransformer3DModel"}
        super().test_gradient_checkpointing_is_applied(expected_set=expected_set)
