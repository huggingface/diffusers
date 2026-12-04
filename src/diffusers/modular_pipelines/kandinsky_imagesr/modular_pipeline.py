# Copyright 2026 The Kandinsky Team and The HuggingFace Team. All rights reserved.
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

from ...utils import logging
from ..modular_pipeline import ModularPipeline


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name

# Flow timesteps calibrated for creativity levels 0 to 8 at each upscale factor. Level 4 is the default.
CREATIVITY_TIMESTEPS = {
    1: (0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118),
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}


def check_upscale_factor(upscale_factor: int) -> None:
    if type(upscale_factor) is not int or upscale_factor not in CREATIVITY_TIMESTEPS:
        raise ValueError(f"`upscale_factor` must be one of {list(CREATIVITY_TIMESTEPS)} but is {upscale_factor}.")


def tile_positions(length: int, tile: int, stride: int) -> list[int]:
    """Start positions of tiles of size `tile` placed every `stride` pixels, the last one flush with the end."""
    if length <= tile:
        return [0]
    positions = list(range(0, length - tile, stride))
    if positions[-1] + tile < length:
        positions.append(length - tile)
    return positions


def tile_layout(height: int, width: int, tile: int, overlap: float) -> tuple[int, int, list[int], list[int]]:
    """
    Layout of the low-resolution tiles of an image: the size it is replicate-padded to so that it holds at least one
    tile, and the tile start positions along each side.
    """
    padded_height, padded_width = max(height, tile), max(width, tile)
    stride = max(1, int(tile * (1.0 - overlap)))
    return (
        padded_height,
        padded_width,
        tile_positions(padded_height, tile, stride),
        tile_positions(padded_width, tile, stride),
    )


class KandinskyImageSRModularPipeline(ModularPipeline):
    """
    A ModularPipeline for Kandinsky ImageSR 2.0 image super-resolution.

    """

    default_blocks_name = "KandinskyImageSRBlocks"

    @property
    def vae_scale_factor(self):
        vae_scale_factor = 8
        if getattr(self, "vae", None) is not None:
            vae_scale_factor = 2 ** (len(self.vae.config.block_out_channels) - 1)
        return vae_scale_factor

    @property
    def tile_size(self):
        # Output tile side in pixels: the latent size the transformer tables were computed for.
        tile_size = 1024
        if getattr(self, "transformer", None) is not None:
            tile_size = self.transformer.config.baked_latent_size * self.vae_scale_factor
        return tile_size
