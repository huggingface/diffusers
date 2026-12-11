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

from diffusers import AutoencoderKLMagvit
from diffusers.utils.torch_utils import randn_tensor

from ...testing_utils import enable_full_determinism, torch_device
from ..testing_utils import BaseModelTesterConfig, MemoryTesterMixin, ModelTesterMixin, TrainingTesterMixin
from .testing_utils import AutoencoderTesterMixin


LEAF_LEVEL_CONV_IN_STAYS_ONLOADED = pytest.mark.xfail(
    reason="Leaf-level offloading with a stream leaves `decoder.conv_in` onloaded after the forward pass.",
    raises=AssertionError,
    strict=True,
)


enable_full_determinism()


class AutoencoderKLMagvitTesterConfig(BaseModelTesterConfig):
    @property
    def model_class(self):
        return AutoencoderKLMagvit

    @property
    def main_input_name(self) -> str:
        return "sample"

    @property
    def output_shape(self) -> tuple:
        return (3, 9, 16, 16)

    @property
    def generator(self):
        return torch.Generator("cpu").manual_seed(0)

    def get_init_dict(self) -> dict:
        return {
            "in_channels": 3,
            "latent_channels": 4,
            "out_channels": 3,
            "block_out_channels": [8, 8, 8, 8],
            "down_block_types": [
                "SpatialDownBlock3D",
                "SpatialTemporalDownBlock3D",
                "SpatialTemporalDownBlock3D",
                "SpatialTemporalDownBlock3D",
            ],
            "up_block_types": [
                "SpatialUpBlock3D",
                "SpatialTemporalUpBlock3D",
                "SpatialTemporalUpBlock3D",
                "SpatialTemporalUpBlock3D",
            ],
            "layers_per_block": 1,
            "norm_num_groups": 8,
            "spatial_group_norm": True,
        }

    def get_dummy_inputs(self) -> dict:
        batch_size = 2
        num_frames = 9
        num_channels = 3
        height = 16
        width = 16
        image = randn_tensor(
            (batch_size, num_channels, num_frames, height, width), generator=self.generator, device=torch_device
        )
        return {"sample": image}


class TestAutoencoderKLMagvit(AutoencoderKLMagvitTesterConfig, ModelTesterMixin):
    pass


class TestAutoencoderKLMagvitTraining(AutoencoderKLMagvitTesterConfig, TrainingTesterMixin):
    """Training tests for AutoencoderKLMagvit."""

    def test_gradient_checkpointing_is_applied(self):
        expected_set = {"EasyAnimateEncoder", "EasyAnimateDecoder"}
        super().test_gradient_checkpointing_is_applied(expected_set=expected_set)

    @pytest.mark.skip("Not quite sure why this test fails. Revisit later.")
    def test_gradient_checkpointing_equivalence(self):
        super().test_gradient_checkpointing_equivalence()


class TestAutoencoderKLMagvitMemory(AutoencoderKLMagvitTesterConfig, MemoryTesterMixin):
    """Memory optimization tests for AutoencoderKLMagvit."""

    @pytest.mark.parametrize(
        "offload_type", ["block_level", pytest.param("leaf_level", marks=LEAF_LEVEL_CONV_IN_STAYS_ONLOADED)]
    )
    def test_group_offloading_low_cpu_mem_usage_with_stream(self, base_model_output, offload_type):
        super().test_group_offloading_low_cpu_mem_usage_with_stream(base_model_output, offload_type)


class TestAutoencoderKLMagvitSlicingTiling(AutoencoderKLMagvitTesterConfig, AutoencoderTesterMixin):
    """Slicing and tiling tests for AutoencoderKLMagvit."""

    @pytest.mark.skip("Unsupported test.")
    def test_forward_with_norm_groups(self):
        super().test_forward_with_norm_groups()

    @pytest.mark.skip(
        "Unsupported test. Error: RuntimeError: Sizes of tensors must match except in dimension 0. "
        "Expected size 9 but got size 12 for tensor number 1 in the list."
    )
    def test_enable_disable_slicing(self):
        super().test_enable_disable_slicing()

    def test_tiled_encode_keeps_the_last_tile(self):
        """Tiled encoding has to use every tile, including the bottom-right one."""
        # Keep the spatial compression at 2 so that a 16x16 input becomes an 8x8 latent split in 2x2 tiles.
        model = AutoencoderKLMagvit(
            in_channels=3,
            out_channels=3,
            latent_channels=4,
            down_block_types=["SpatialDownBlock3D", "SpatialDownBlock3D"],
            up_block_types=["SpatialUpBlock3D", "SpatialUpBlock3D"],
            block_out_channels=[4, 8],
            layers_per_block=1,
            norm_num_groups=2,
        )
        model.eval()
        model.enable_tiling(
            tile_sample_min_height=8,
            tile_sample_min_width=8,
            tile_sample_stride_height=4,
            tile_sample_stride_width=4,
        )

        x = randn_tensor(
            (1, 3, 4, 16, 16), generator=torch.Generator("cpu").manual_seed(0), device=torch_device
        )
        with torch.no_grad():
            base = model.encode(x).latent_dist.mode()

            # Only the bottom-right tile changes, so the latent has to change as well.
            perturbed = x.clone()
            perturbed[:, :, :, 12:, 12:] += 3.0
            out = model.encode(perturbed).latent_dist.mode()

        assert base.shape == out.shape
        assert (base - out).abs().max() > 1e-2, "the bottom-right tile does not reach the tiled latent"
