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

from diffusers import KandinskyImageSRTransformer3DModel
from diffusers.utils.torch_utils import randn_tensor

from ...testing_utils import enable_full_determinism, torch_device
from ..testing_utils import (
    AttentionTesterMixin,
    BaseModelTesterConfig,
    MemoryTesterMixin,
    ModelTesterMixin,
    TorchCompileTesterMixin,
    TrainingTesterMixin,
)


enable_full_determinism()


class KandinskyImageSRTransformerTesterConfig(BaseModelTesterConfig):
    @property
    def model_class(self):
        return KandinskyImageSRTransformer3DModel

    @property
    def pretrained_model_name_or_path(self):
        return "kandinskylab/Kandinsky-ImageSR-2.0-Diffusers"

    @property
    def pretrained_model_kwargs(self):
        return {"subfolder": "transformer"}

    @property
    def main_input_name(self) -> str:
        return "hidden_states"

    @property
    def generator(self):
        return torch.Generator("cpu").manual_seed(0)

    def get_init_dict(self) -> dict:
        return {
            "in_visual_dim": 4,
            "out_visual_dim": 4,
            "time_dim": 16,
            "patch_size": (1, 2, 2),
            "model_dim": 16,
            "ff_dim": 32,
            "num_visual_blocks": 2,
            # head_dim = sum(axes_dims)
            "axes_dims": (2, 2, 4),
            "baked_timesteps": (0.05, 0.15, 0.244),
            "baked_latent_size": 8,
        }

    def get_dummy_inputs(self, height: int = 8, width: int = 8) -> dict:
        return {
            "hidden_states": randn_tensor((1, 1, height, width, 4), generator=self.generator, device=torch_device),
            "timestep": torch.tensor([150.0], device=torch_device),
        }

    @property
    def input_shape(self) -> tuple[int, ...]:
        return (1, 8, 8, 4)

    @property
    def output_shape(self) -> tuple[int, ...]:
        return (1, 8, 8, 4)


class TestKandinskyImageSRTransformerModel(KandinskyImageSRTransformerTesterConfig, ModelTesterMixin):
    def test_timestep_selects_baked_row(self):
        model = self.model_class(**self.get_init_dict()).to(torch_device).eval()
        num_timesteps, time_dim = model.time_embed_table.shape
        with torch.no_grad():
            model.time_embed_table.copy_(torch.randn(num_timesteps, time_dim, generator=self.generator))
            for block in model.visual_transformer_blocks:
                block.xattn_bias_table.copy_(torch.randn(block.xattn_bias_table.shape, generator=self.generator))
            # The out-layer modulation is zero-initialized, so it would hide the time embedding.
            weight = model.out_layer.modulation.out_layer.weight
            weight.copy_(torch.randn(weight.shape, generator=self.generator))

            inputs = self.get_dummy_inputs()
            output = model(**inputs).sample
            nearby = model(hidden_states=inputs["hidden_states"], timestep=inputs["timestep"] + 1e-3).sample
            other = model(hidden_states=inputs["hidden_states"], timestep=torch.tensor([50.0], device=torch_device))

        assert torch.equal(output, nearby)
        assert not torch.allclose(output, other.sample)


class TestKandinskyImageSRTransformerMemory(KandinskyImageSRTransformerTesterConfig, MemoryTesterMixin):
    pass


class TestKandinskyImageSRTransformerTorchCompile(KandinskyImageSRTransformerTesterConfig, TorchCompileTesterMixin):
    @property
    def different_shapes_for_compilation(self):
        return [(8, 8), (8, 16), (16, 16)]


class TestKandinskyImageSRTransformerTraining(KandinskyImageSRTransformerTesterConfig, TrainingTesterMixin):
    def test_gradient_checkpointing_is_applied(self):
        super().test_gradient_checkpointing_is_applied(expected_set={"KandinskyImageSRTransformer3DModel"})


class TestKandinskyImageSRTransformerAttention(KandinskyImageSRTransformerTesterConfig, AttentionTesterMixin):
    pass
