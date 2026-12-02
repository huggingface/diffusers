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

import unittest

import torch

from diffusers import AutoencoderKLHunyuanImageRefiner

from ...testing_utils import torch_device


class TestAutoencoderKLHunyuanImageRefinerTiling(unittest.TestCase):
    """Tiled encoding and decoding have to produce the same shapes as the non-tiled paths."""

    def get_model(self):
        torch.manual_seed(0)
        model = AutoencoderKLHunyuanImageRefiner(
            in_channels=3,
            out_channels=3,
            latent_channels=4,
            block_out_channels=(4, 8),
            layers_per_block=1,
            spatial_compression_ratio=2,
            temporal_compression_ratio=1,
        )
        return model.to(torch_device).eval()

    def enable_tiling(self, model):
        # 32x32 input -> 16x16 latent, cut in overlapping 8x8 latent tiles.
        model.enable_tiling(
            tile_sample_min_height=16,
            tile_sample_min_width=16,
            tile_sample_stride_height=12,
            tile_sample_stride_width=12,
            tile_overlap_factor=0.25,
        )

    def test_tiled_encode_matches_non_tiled_shape(self):
        model = self.get_model()
        x = torch.randn(1, 3, 1, 32, 32, device=torch_device)

        with torch.no_grad():
            expected = model.encode(x).latent_dist.mode()
            self.enable_tiling(model)
            tiled = model.encode(x).latent_dist.mode()

        self.assertEqual(tiled.shape, expected.shape)

    def test_tiled_decode_matches_non_tiled_shape(self):
        model = self.get_model()
        x = torch.randn(1, 3, 1, 32, 32, device=torch_device)

        with torch.no_grad():
            z = model.encode(x).latent_dist.mode()
            expected = model.decode(z).sample
            self.enable_tiling(model)
            tiled = model.decode(z).sample

        self.assertEqual(tiled.shape, expected.shape)
