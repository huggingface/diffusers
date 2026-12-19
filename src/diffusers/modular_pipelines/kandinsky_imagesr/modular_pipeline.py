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
