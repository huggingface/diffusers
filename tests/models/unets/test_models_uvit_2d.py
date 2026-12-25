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

from diffusers import UVit2DModel
from diffusers.utils.torch_utils import randn_tensor

from ...testing_utils import enable_full_determinism, torch_device
from ..testing_utils import BaseModelTesterConfig, TrainingTesterMixin


enable_full_determinism()


class UVit2DModelForTraining(UVit2DModel):
    def forward(self, *args, return_dict=True, **kwargs):
        logits = super().forward(*args, **kwargs)
        return logits if return_dict else (logits,)


class UVit2DModelTesterConfig(BaseModelTesterConfig):
    @property
    def model_class(self):
        return UVit2DModelForTraining

    @property
    def main_input_name(self) -> str:
        return "input_ids"

    @property
    def output_shape(self) -> tuple:
        return (32, 4, 4)

    def get_init_dict(self) -> dict:
        return {
            "hidden_size": 32,
            "use_bias": False,
            "hidden_dropout": 0.0,
            "cond_embed_dim": 32,
            "micro_cond_encode_dim": 2,
            "micro_cond_embed_dim": 10,
            "encoder_hidden_size": 32,
            "vocab_size": 32,
            "codebook_size": 32,
            "in_channels": 32,
            "block_out_channels": 32,
            "num_res_blocks": 1,
            "downsample": True,
            "upsample": True,
            "block_num_heads": 1,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "attention_dropout": 0.0,
            "intermediate_size": 32,
            "layer_norm_eps": 1e-6,
            "ln_elementwise_affine": True,
        }

    def get_dummy_inputs(self) -> dict:
        generator = torch.Generator("cpu").manual_seed(0)
        return {
            "input_ids": torch.randint(0, 32, (2, 4, 4), generator=generator).to(torch_device),
            "encoder_hidden_states": randn_tensor((2, 8, 32), generator=generator, device=torch_device),
            "pooled_text_emb": randn_tensor((2, 32), generator=generator, device=torch_device),
            "micro_conds": randn_tensor((2, 5), generator=generator, device=torch_device),
        }


class TestUVit2DModelTraining(UVit2DModelTesterConfig, TrainingTesterMixin):
    def test_gradient_checkpointing_is_applied(self):
        super().test_gradient_checkpointing_is_applied(expected_set={"UVit2DModelForTraining"})
