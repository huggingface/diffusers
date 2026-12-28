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
import torch.nn.functional as F

from diffusers import AutoencoderKLWan
from diffusers.models.autoencoders.autoencoder_kl_qwenimage import QwenImageCausalConv3d
from diffusers.models.autoencoders.autoencoder_kl_wan import WanCausalConv3d
from diffusers.utils.torch_utils import randn_tensor

from ...testing_utils import enable_full_determinism, torch_device
from ..testing_utils import (
    BaseModelTesterConfig,
    MemoryTesterMixin,
    ModelTesterMixin,
    SingleFileTesterMixin,
    TrainingTesterMixin,
)
from .testing_utils import AutoencoderTesterMixin


LEAF_LEVEL_CONV_IN_STAYS_ONLOADED = pytest.mark.xfail(
    reason="Leaf-level offloading with a stream leaves `decoder.conv_in` onloaded after the forward pass.",
    raises=AssertionError,
    strict=True,
)


enable_full_determinism()


class AutoencoderKLWanTesterConfig(BaseModelTesterConfig):
    @property
    def model_class(self):
        return AutoencoderKLWan

    @property
    def output_shape(self):
        return (3, 9, 16, 16)

    @property
    def generator(self):
        return torch.Generator("cpu").manual_seed(0)

    def get_init_dict(self):
        return {
            "base_dim": 3,
            "z_dim": 16,
            "dim_mult": [1, 1, 1, 1],
            "num_res_blocks": 1,
            "temperal_downsample": [False, True, True],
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


class TestAutoencoderKLWan(AutoencoderKLWanTesterConfig, ModelTesterMixin):
    base_precision = 1e-2


class TestAutoencoderKLWanTraining(AutoencoderKLWanTesterConfig, TrainingTesterMixin):
    """Training tests for AutoencoderKLWan."""

    @pytest.mark.skip(reason="Gradient checkpointing has not been implemented yet")
    def test_gradient_checkpointing_is_applied(self):
        pass


class TestAutoencoderKLWanMemory(AutoencoderKLWanTesterConfig, MemoryTesterMixin):
    """Memory optimization tests for AutoencoderKLWan."""

    @pytest.mark.skip(reason="RuntimeError: fill_out not implemented for 'Float8_e4m3fn'")
    def test_layerwise_casting_memory(self):
        pass

    @pytest.mark.skip(reason="RuntimeError: fill_out not implemented for 'Float8_e4m3fn'")
    def test_layerwise_casting_training(self):
        pass

    @pytest.mark.parametrize(
        "offload_type", ["block_level", pytest.param("leaf_level", marks=LEAF_LEVEL_CONV_IN_STAYS_ONLOADED)]
    )
    def test_group_offloading_low_cpu_mem_usage_with_stream(self, base_model_output, offload_type):
        super().test_group_offloading_low_cpu_mem_usage_with_stream(base_model_output, offload_type)


class TestAutoencoderKLWanSlicingTiling(AutoencoderKLWanTesterConfig, AutoencoderTesterMixin):
    """Slicing and tiling tests for AutoencoderKLWan."""


class TestAutoencoderKLWanSingleFile(AutoencoderKLWanTesterConfig, SingleFileTesterMixin):
    @property
    def ckpt_path(self):
        return "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/blob/main/split_files/vae/wan_2.1_vae.safetensors"

    @property
    def pretrained_model_name_or_path(self):
        return "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"

    @property
    def pretrained_model_kwargs(self):
        return {"subfolder": "vae"}


class TestCausalConv3dSingleFrameFastPath:
    @pytest.mark.parametrize("conv_cls", [WanCausalConv3d, QwenImageCausalConv3d])
    @pytest.mark.parametrize(
        "kernel_size,stride,padding,frames,use_cache",
        [
            (3, 1, 1, 1, False),
            (1, 1, 0, 1, False),
            ((3, 1, 1), 1, (1, 0, 0), 1, False),
            (3, 1, 1, 4, False),
            (3, 1, 1, 1, True),
            ((3, 1, 1), (2, 1, 1), (0, 0, 0), 3, False),
        ],
    )
    def test_matches_reference_conv3d(self, conv_cls, kernel_size, stride, padding, frames, use_cache):
        torch.manual_seed(0)
        conv = conv_cls(4, 6, kernel_size=kernel_size, stride=stride, padding=padding).to("cpu", dtype=torch.float32)
        conv.eval()
        x = torch.randn(1, 4, frames, 8, 8)
        cache_x = torch.randn(1, 4, 2, 8, 8) if use_cache else None

        with torch.no_grad():
            actual = conv(x, cache_x=cache_x)

            ref_x = x
            ref_pad = list(conv._padding)
            if cache_x is not None and conv._padding[4] > 0:
                ref_x = torch.cat([cache_x, ref_x], dim=2)
                ref_pad[4] -= cache_x.shape[2]
            expected = F.conv3d(
                F.pad(ref_x, ref_pad),
                conv.weight,
                conv.bias,
                stride=conv.stride,
                padding=0,
                dilation=conv.dilation,
                groups=conv.groups,
            )

        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
