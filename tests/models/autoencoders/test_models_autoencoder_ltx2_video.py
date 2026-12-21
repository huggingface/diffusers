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

from diffusers import AutoencoderKLLTX2Video
from diffusers.utils.torch_utils import randn_tensor

from ...testing_utils import enable_full_determinism, torch_device
from ..testing_utils import BaseModelTesterConfig, MemoryTesterMixin, ModelTesterMixin, TrainingTesterMixin
from .testing_utils import AutoencoderTesterMixin


enable_full_determinism()


class AutoencoderKLLTX2VideoTesterConfig(BaseModelTesterConfig):
    @property
    def main_input_name(self):
        return "sample"

    @property
    def model_class(self):
        return AutoencoderKLLTX2Video

    @property
    def output_shape(self):
        return (3, 9, 16, 16)

    @property
    def generator(self):
        return torch.Generator("cpu").manual_seed(0)

    def get_init_dict(self):
        return {
            "in_channels": 3,
            "out_channels": 3,
            "latent_channels": 8,
            "block_out_channels": (8, 8, 8, 8),
            "decoder_block_out_channels": (16, 32, 64),
            "layers_per_block": (1, 1, 1, 1, 1),
            "decoder_layers_per_block": (1, 1, 1, 1),
            "spatio_temporal_scaling": (True, True, True, True),
            "decoder_spatio_temporal_scaling": (True, True, True),
            "decoder_inject_noise": (False, False, False, False),
            "downsample_type": ("spatial", "temporal", "spatiotemporal", "spatiotemporal"),
            "upsample_residual": (True, True, True),
            "upsample_factor": (2, 2, 2),
            "timestep_conditioning": False,
            "patch_size": 1,
            "patch_size_t": 1,
            "encoder_causal": True,
            "decoder_causal": False,
            "encoder_spatial_padding_mode": "zeros",
            # Full model uses `reflect` but this does not have deterministic backward implementation, so use `zeros`
            "decoder_spatial_padding_mode": "zeros",
        }

    def get_dummy_inputs(self):
        batch_size = 2
        num_frames = 9
        num_channels = 3
        sizes = (16, 16)
        image = randn_tensor(
            (batch_size, num_channels, num_frames, *sizes), generator=self.generator, device=torch_device
        )
        return {"sample": image}


class TestAutoencoderKLLTX2Video(AutoencoderKLLTX2VideoTesterConfig, ModelTesterMixin):
    base_precision = 1e-2

    def test_outputs_equivalence(self):
        pytest.skip("Unsupported test.")


class TestAutoencoderKLLTX2VideoTraining(AutoencoderKLLTX2VideoTesterConfig, TrainingTesterMixin):
    """Training tests for AutoencoderKLLTX2Video."""

    def test_gradient_checkpointing_is_applied(self):
        expected_set = {
            "LTX2VideoEncoder3d",
            "LTX2VideoDecoder3d",
            "LTX2VideoDownBlock3D",
            "LTX2VideoMidBlock3d",
            "LTX2VideoUpBlock3d",
        }
        super().test_gradient_checkpointing_is_applied(expected_set=expected_set)


class TestAutoencoderKLLTX2VideoMemory(AutoencoderKLLTX2VideoTesterConfig, MemoryTesterMixin):
    """Memory optimization tests for AutoencoderKLLTX2Video."""


class TestAutoencoderKLLTX2VideoSlicingTiling(AutoencoderKLLTX2VideoTesterConfig, AutoencoderTesterMixin):
    """Slicing and tiling tests for AutoencoderKLLTX2Video."""

    @pytest.mark.parametrize("num_timesteps", [1, 3])
    @pytest.mark.parametrize("causal", [True, False])
    def test_decode_slicing_mismatched_timesteps(self, num_timesteps, causal):
        init_dict = self.get_init_dict()
        init_dict["timestep_conditioning"] = True
        torch.manual_seed(0)
        model = self.model_class(**init_dict).to(torch_device).eval()
        latents = randn_tensor(
            (2, init_dict["latent_channels"], 2, 2, 2), generator=self.generator, device=torch_device
        )
        model.enable_slicing()
        with torch.no_grad(), pytest.raises(ValueError):
            model.decode(latents, temb=torch.ones(num_timesteps, device=torch_device), causal=causal)

    @pytest.mark.parametrize("batch_size", [1, 2, 3])
    @pytest.mark.parametrize("return_dict", [True, False])
    @pytest.mark.parametrize("causal", [None, True, False])
    def test_decode_slicing_with_timestep(self, batch_size, return_dict, causal):
        init_dict = self.get_init_dict()
        init_dict["timestep_conditioning"] = True
        torch.manual_seed(0)
        model = self.model_class(**init_dict).to(torch_device).eval()
        latents = randn_tensor(
            (batch_size, init_dict["latent_channels"], 2, 2, 2), generator=self.generator, device=torch_device
        )
        timesteps = torch.linspace(0.05, 0.15, batch_size, device=torch_device)

        with torch.no_grad():
            expected = torch.cat(
                [
                    model.decode(latents[i : i + 1], temb=timesteps[i : i + 1], causal=causal).sample
                    for i in range(batch_size)
                ]
            )
            batched = model.decode(latents, temb=timesteps, causal=causal).sample
            torch.testing.assert_close(batched, expected, atol=1e-5, rtol=1e-4)

            model.enable_slicing()
            output = model.decode(latents, temb=timesteps, causal=causal, return_dict=return_dict)
            if return_dict:
                sliced = output.sample
            else:
                assert isinstance(output, tuple)
                assert len(output) == 1
                sliced = output[0]

            assert sliced.shape == (batch_size, *self.output_shape)
            assert sliced.dtype == latents.dtype
            torch.testing.assert_close(sliced, expected, atol=1e-5, rtol=1e-4)

            model.disable_slicing()
            restored = model.decode(latents, temb=timesteps, causal=causal).sample
            torch.testing.assert_close(restored, batched, atol=0, rtol=0)
