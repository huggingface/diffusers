# Copyright 2026 The AnyFlow Team, NVIDIA Corp., and The HuggingFace Team. All rights reserved.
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

from diffusers import (
    AnyFlow2CurvatureHead,
    Flux1AnyFlow2Transformer2DModel,
    Flux3AnyFlow2Transformer2DModel,
    MiniMaxH3AnyFlow2Transformer3DModel,
    WanAnyFlow2Transformer3DModel,
)
from diffusers.utils.torch_utils import randn_tensor

from ...testing_utils import enable_full_determinism, torch_device
from ..testing_utils import (
    BaseModelTesterConfig,
    ModelTesterMixin,
    TorchCompileTesterMixin,
)


enable_full_determinism()


class TestAnyFlow2CurvatureHead:
    @pytest.mark.parametrize(
        "shift,num_train_timesteps,invert_time,t,r",
        [
            (3.2, 1.0, False, 1.0, 0.75),
            (6.93, 1.0, False, 0.9, 0.5),
            (10.0, 1000.0, False, 900.0, 500.0),
            (12.0, 1.0, True, 0.0, 0.2),
            (3.0, 1.0, True, 0.1, 1.0),
        ],
    )
    def test_coefficients_partition_of_unity(self, shift, num_train_timesteps, invert_time, t, r):
        base = torch.nn.Linear(16, 8)
        head = AnyFlow2CurvatureHead(
            base,
            num_horizon_basis=32,
            shift=shift,
            num_train_timesteps=num_train_timesteps,
            invert_time=invert_time,
        )
        t_tensor = torch.tensor([[t]], dtype=torch.float32)
        r_tensor = torch.tensor([[r]], dtype=torch.float32)
        coeffs = head._coefficients(t_tensor, r_tensor)
        assert coeffs.shape == (1, 1, 32)
        assert torch.all(coeffs >= -1e-6)
        assert torch.allclose(coeffs.sum(dim=-1), torch.ones(1, 1), atol=1e-5)

    def test_repeated_base_matches_base_linear_bit_exact(self):
        torch.manual_seed(0)
        base = torch.nn.Linear(16, 8)
        head = AnyFlow2CurvatureHead(base, num_horizon_basis=16, shift=12.0, num_train_timesteps=1.0, invert_time=True)
        x = torch.randn(2, 6, 16)
        ref = base(x)
        t = torch.full((2, 6), 0.1)
        r = torch.full((2, 6), 0.6)
        out = head(x, timestep=t, r_timestep=r)
        assert torch.allclose(out, ref, atol=1e-5)

    def test_load_from_base_state_dict(self):
        base = torch.nn.Linear(16, 8)
        head = AnyFlow2CurvatureHead(base, num_horizon_basis=8, shift=3.2)
        base_sd = base.state_dict()
        missing, unexpected = head.load_state_dict(base_sd, strict=False)
        assert missing == []
        assert unexpected == []
        assert torch.allclose(head.basis_proj.weight[:8], base.weight)
        assert torch.allclose(head.basis_proj.weight[-8:], base.weight)


class Flux1AnyFlow2TesterConfig(BaseModelTesterConfig):
    @property
    def model_class(self):
        return Flux1AnyFlow2Transformer2DModel

    @property
    def output_shape(self) -> tuple[int, ...]:
        return (1, 4, 8)

    @property
    def input_shape(self) -> tuple[int, ...]:
        return (1, 4, 8)

    @property
    def main_input_name(self) -> str:
        return "hidden_states"

    @property
    def generator(self):
        return torch.Generator("cpu").manual_seed(0)

    def get_init_dict(self):
        return {
            "patch_size": 1,
            "in_channels": 8,
            "num_layers": 1,
            "num_single_layers": 1,
            "attention_head_dim": 8,
            "num_attention_heads": 2,
            "joint_attention_dim": 16,
            "pooled_projection_dim": 8,
            "axes_dims_rope": (2, 2, 4),
            "guidance_embeds": True,
        }

    def get_dummy_inputs(self):
        return {
            "hidden_states": randn_tensor(
                (1, 4, 8), generator=self.generator, device=torch_device, dtype=self.torch_dtype
            ),
            "encoder_hidden_states": randn_tensor(
                (1, 3, 16), generator=self.generator, device=torch_device, dtype=self.torch_dtype
            ),
            "pooled_projections": randn_tensor(
                (1, 8), generator=self.generator, device=torch_device, dtype=self.torch_dtype
            ),
            "timestep": torch.tensor([0.8], device=torch_device, dtype=self.torch_dtype),
            "r_timestep": torch.tensor([0.4], device=torch_device, dtype=self.torch_dtype),
            "img_ids": torch.zeros(4, 3, device=torch_device, dtype=self.torch_dtype),
            "txt_ids": torch.zeros(3, 3, device=torch_device, dtype=self.torch_dtype),
            "guidance": torch.tensor([3.5], device=torch_device, dtype=self.torch_dtype),
        }


class TestFlux1AnyFlow2Transformer2D(Flux1AnyFlow2TesterConfig, ModelTesterMixin):
    def test_continuous_basis_forward(self):
        model = self.model_class(**self.get_init_dict()).to(torch_device).eval()
        model.setup_continuous_basis_model(num_horizon_basis=8, shift=3.2)
        out = model(**self.get_dummy_inputs(), return_dict=False)[0]
        assert out.shape == self.output_shape


class TestFlux1AnyFlow2Transformer2DCompile(Flux1AnyFlow2TesterConfig, TorchCompileTesterMixin):
    pass


class Flux3AnyFlow2TesterConfig(BaseModelTesterConfig):
    @property
    def model_class(self):
        return Flux3AnyFlow2Transformer2DModel

    @property
    def output_shape(self) -> tuple[int, ...]:
        return (1, 4, 8)

    @property
    def input_shape(self) -> tuple[int, ...]:
        return (1, 4, 8)

    @property
    def main_input_name(self) -> str:
        return "hidden_states"

    @property
    def generator(self):
        return torch.Generator("cpu").manual_seed(0)

    def get_init_dict(self):
        return {
            "in_channels": 8,
            "num_layers": 1,
            "num_single_layers": 1,
            "attention_head_dim": 8,
            "num_attention_heads": 2,
            "joint_attention_dim": 16,
            "axes_dims_rope": (2, 2, 2, 2),
        }

    def get_dummy_inputs(self):
        return {
            "hidden_states": randn_tensor(
                (1, 4, 8), generator=self.generator, device=torch_device, dtype=self.torch_dtype
            ),
            "encoder_hidden_states": randn_tensor(
                (1, 3, 16), generator=self.generator, device=torch_device, dtype=self.torch_dtype
            ),
            "timestep": torch.tensor([0.9], device=torch_device, dtype=self.torch_dtype),
            "r_timestep": torch.tensor([0.5], device=torch_device, dtype=self.torch_dtype),
            "img_ids": torch.zeros(4, 4, device=torch_device, dtype=self.torch_dtype),
            "txt_ids": torch.zeros(3, 4, device=torch_device, dtype=self.torch_dtype),
        }


class TestFlux3AnyFlow2Transformer2D(Flux3AnyFlow2TesterConfig, ModelTesterMixin):
    def test_continuous_basis_forward(self):
        model = self.model_class(**self.get_init_dict()).to(torch_device).eval()
        model.setup_continuous_basis_model(num_horizon_basis=8, shift=6.93)
        out = model(**self.get_dummy_inputs(), return_dict=False)[0]
        assert out.shape == self.output_shape


class WanAnyFlow2TesterConfig(BaseModelTesterConfig):
    @property
    def model_class(self):
        return WanAnyFlow2Transformer3DModel

    @property
    def output_shape(self) -> tuple[int, ...]:
        return (1, 16, 2, 4, 4)

    @property
    def input_shape(self) -> tuple[int, ...]:
        return (1, 16, 2, 4, 4)

    @property
    def main_input_name(self) -> str:
        return "hidden_states"

    @property
    def generator(self):
        return torch.Generator("cpu").manual_seed(0)

    def get_init_dict(self):
        return {
            "patch_size": (1, 2, 2),
            "num_attention_heads": 2,
            "attention_head_dim": 12,
            "in_channels": 16,
            "out_channels": 16,
            "text_dim": 32,
            "freq_dim": 256,
            "ffn_dim": 32,
            "num_layers": 1,
            "cross_attn_norm": True,
            "qk_norm": "rms_norm_across_heads",
            "rope_max_seq_len": 32,
        }

    def get_dummy_inputs(self):
        return {
            "hidden_states": randn_tensor(
                (1, 16, 2, 4, 4), generator=self.generator, device=torch_device, dtype=self.torch_dtype
            ),
            "timestep": torch.tensor([[900.0, 900.0]], device=torch_device, dtype=self.torch_dtype),
            "r_timestep": torch.tensor([[500.0, 500.0]], device=torch_device, dtype=self.torch_dtype),
            "encoder_hidden_states": randn_tensor(
                (1, 4, 32), generator=self.generator, device=torch_device, dtype=self.torch_dtype
            ),
        }


class TestWanAnyFlow2Transformer3D(WanAnyFlow2TesterConfig, ModelTesterMixin):
    def test_continuous_basis_forward(self):
        model = self.model_class(**self.get_init_dict()).to(torch_device).eval()
        model.setup_continuous_basis_model(num_horizon_basis=8, shift=10.0)
        out = model(**self.get_dummy_inputs(), return_dict=False)[0]
        assert out.shape == self.output_shape


class MiniMaxH3AnyFlow2TesterConfig(BaseModelTesterConfig):
    @property
    def model_class(self):
        return MiniMaxH3AnyFlow2Transformer3DModel

    @property
    def main_input_name(self) -> str:
        return "hidden_states"

    @property
    def input_shape(self) -> tuple[int, int]:
        return (4, 8)

    @property
    def output_shape(self) -> tuple[int, int]:
        return (4, 8)

    @property
    def generator(self):
        return torch.Generator("cpu").manual_seed(0)

    def get_init_dict(self) -> dict:
        return {
            "num_attention_heads": 2,
            "attention_head_dim": 16,
            "hidden_size": 24,
            "num_layers": 1,
            "num_refiner_layers": 1,
            "ffn_dim": 32,
            "in_channels": 8,
            "audio_in_channels": 4,
            "patch_size": (1, 1, 1),
            "text_dim": 8,
            "freq_dim": 8,
            "time_embed_hidden_dim": 24,
            "time_embed_dim": 16,
            "rope_freq_dim": 2,
        }

    def get_dummy_inputs(self, batch_size: int = 1) -> dict:
        device = torch_device
        num_text, num_audio, num_video = 2, 2, 4
        seq_len = num_text + num_audio + num_video
        text_idx = torch.arange(num_text, device=device)
        audio_idx = torch.arange(num_text, num_text + num_audio, device=device)
        video_idx = torch.arange(num_text + num_audio, seq_len, device=device)
        token_tags = torch.zeros(seq_len, dtype=torch.long, device=device)
        token_tags[text_idx] = 1
        token_tags[audio_idx] = 2
        ts_idx = torch.zeros(seq_len, dtype=torch.long, device=device)
        ts_idx[audio_idx] = 1
        ts_idx[video_idx] = 2
        pos_ids = torch.zeros(seq_len, 3, dtype=torch.float32, device=device)
        pos_ids[:, 0] = torch.arange(seq_len, dtype=torch.float32, device=device)
        return {
            "hidden_states": randn_tensor((batch_size, num_video, 8), generator=self.generator, device=device),
            "audio_hidden_states": randn_tensor((batch_size, num_audio, 4), generator=self.generator, device=device),
            "encoder_hidden_states": randn_tensor((batch_size, num_text, 8), generator=self.generator, device=device),
            "timestep": torch.tensor([1.0, 0.2, 0.0], device=device),
            "r_timestep": torch.tensor([1.0, 0.6, 0.3], device=device),
            "timestep_indices": ts_idx,
            "token_tags": token_tags,
            "position_ids": pos_ids,
            "video_indices": video_idx,
            "audio_indices": audio_idx,
            "text_indices": text_idx,
        }


class TestMiniMaxH3AnyFlow2Transformer3D(MiniMaxH3AnyFlow2TesterConfig, ModelTesterMixin):
    def test_continuous_basis_forward(self):
        model = self.model_class(**self.get_init_dict()).to(torch_device).eval()
        model.setup_continuous_basis_model(num_horizon_basis=8, video_shift=12.0, audio_shift=3.0)
        v_out, a_out = model(**self.get_dummy_inputs(), return_dict=False)
        assert v_out.shape == (1, 4, 8)
        assert a_out.shape == (1, 2, 4)


class TestMiniMaxH3AnyFlow2Transformer3DCompile(MiniMaxH3AnyFlow2TesterConfig, TorchCompileTesterMixin):
    pass
