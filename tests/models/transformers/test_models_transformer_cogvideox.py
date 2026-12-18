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

import torch

from diffusers import CogVideoXTransformer3DModel
from diffusers.utils.torch_utils import randn_tensor

from ...testing_utils import enable_full_determinism, torch_device
from ..testing_utils import (
    AttentionTesterMixin,
    BaseModelTesterConfig,
    FasterCacheTesterMixin,
    LoraTesterMixin,
    MemoryTesterMixin,
    ModelTesterMixin,
    PyramidAttentionBroadcastTesterMixin,
    TorchCompileTesterMixin,
    TrainingTesterMixin,
)


enable_full_determinism()


class CogVideoXTransformerTesterConfig(BaseModelTesterConfig):
    @property
    def model_class(self):
        return CogVideoXTransformer3DModel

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
    def model_split_percents(self) -> list:
        return [0.7, 0.7, 0.8]

    @property
    def generator(self):
        return torch.Generator("cpu").manual_seed(0)

    def get_init_dict(self) -> dict:
        return {
            # Product of num_attention_heads * attention_head_dim must be divisible by 16 for 3D positional embeddings.
            "num_attention_heads": 2,
            "attention_head_dim": 8,
            "in_channels": 4,
            "out_channels": 4,
            "time_embed_dim": 2,
            "text_embed_dim": 8,
            "num_layers": 2,
            "sample_width": 8,
            "sample_height": 8,
            "sample_frames": 8,
            "patch_size": 2,
            "patch_size_t": None,
            "temporal_compression_ratio": 4,
            "max_text_seq_length": 8,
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
        }


class CogVideoX15TransformerTesterConfig(CogVideoXTransformerTesterConfig):
    @property
    def output_shape(self) -> tuple:
        return (2, 4, 8, 8)

    @property
    def model_split_percents(self) -> list:
        return [0.9]

    def get_init_dict(self) -> dict:
        return {
            # Product of num_attention_heads * attention_head_dim must be divisible by 16 for 3D positional embeddings.
            "num_attention_heads": 2,
            "attention_head_dim": 8,
            "in_channels": 4,
            "out_channels": 4,
            "time_embed_dim": 2,
            "text_embed_dim": 8,
            "num_layers": 2,
            "sample_width": 8,
            "sample_height": 8,
            "sample_frames": 8,
            "patch_size": 2,
            "patch_size_t": 2,
            "temporal_compression_ratio": 4,
            "max_text_seq_length": 8,
            "use_rotary_positional_embeddings": True,
        }

    def get_dummy_inputs(self, batch_size: int = 2) -> dict[str, torch.Tensor]:
        num_channels = 4
        num_frames = 2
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
        }


class TestCogVideoXTransformer(CogVideoXTransformerTesterConfig, ModelTesterMixin):
    pass


class TestCogVideoXTransformerCompile(CogVideoXTransformerTesterConfig, TorchCompileTesterMixin):
    """Torch compile tests for CogVideoX Transformer."""


class TestCogVideoXTransformerPyramidAttentionBroadcast(
    CogVideoXTransformerTesterConfig, PyramidAttentionBroadcastTesterMixin
):
    pass


class TestCogVideoXTransformerFasterCache(CogVideoXTransformerTesterConfig, FasterCacheTesterMixin):
    FASTER_CACHE_CONFIG = {
        "spatial_attention_block_skip_range": 2,
        "tensor_format": "BFCHW",
    }


class TestCogVideoXTransformerMemory(CogVideoXTransformerTesterConfig, MemoryTesterMixin):
    pass


class TestCogVideoXTransformerAttention(CogVideoXTransformerTesterConfig, AttentionTesterMixin):
    pass


class TestCogVideoXTransformerTraining(CogVideoXTransformerTesterConfig, TrainingTesterMixin):
    def test_gradient_checkpointing_is_applied(self):
        expected_set = {"CogVideoXTransformer3DModel"}
        super().test_gradient_checkpointing_is_applied(expected_set=expected_set)


class TestCogVideoX15Transformer(CogVideoX15TransformerTesterConfig, ModelTesterMixin):
    pass


class TestCogVideoX15TransformerMemory(CogVideoX15TransformerTesterConfig, MemoryTesterMixin):
    pass


class TestCogVideoX15TransformerAttention(CogVideoX15TransformerTesterConfig, AttentionTesterMixin):
    pass


class TestCogVideoX15TransformerTraining(CogVideoX15TransformerTesterConfig, TrainingTesterMixin):
    def test_gradient_checkpointing_is_applied(self):
        expected_set = {"CogVideoXTransformer3DModel"}
        super().test_gradient_checkpointing_is_applied(expected_set=expected_set)


class TestCogVideoXTransformerLoRA(CogVideoXTransformerTesterConfig, LoraTesterMixin):
    pass
