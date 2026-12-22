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

from ...configuration_utils import FrozenDict
from ...image_processor import VaeImageProcessor
from ...models import AutoencoderKL
from ...utils import logging
from ..modular_pipeline import ModularPipeline, ModularPipelineBlocks
from ..modular_pipeline_utils import ComponentSpec, ConfigSpec


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


class KandinskyImageSRVaeStep(ModularPipelineBlocks):
    default_wavelet_correction = False

    @property
    def expected_components(self) -> list[ComponentSpec]:
        return [
            ComponentSpec("vae", AutoencoderKL),
            ComponentSpec(
                "image_processor",
                VaeImageProcessor,
                # Images keep their exact size and stay in [0, 1]; the pipeline pads and normalizes the tiles itself.
                config=FrozenDict({"do_resize": False, "do_normalize": False, "do_convert_rgb": True}),
                default_creation_method="from_config",
            ),
        ]

    @property
    def expected_configs(self) -> list[ConfigSpec]:
        return [
            ConfigSpec(
                "wavelet_correction",
                default=self.default_wavelet_correction,
                description="Match low-frequency colors to the input image after decoding.",
            )
        ]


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
        if getattr(self, "transformer", None) is not None:
            return self.transformer.config.baked_latent_size * self.vae_scale_factor
        # A standalone encoder only loads the VAE, whose sample size is the output tile size in pixels.
        if getattr(self, "vae", None) is not None:
            return self.vae.config.sample_size
        return 1024


class KandinskyImageSRFlashModularPipeline(KandinskyImageSRModularPipeline):
    """Modular pipeline for Kandinsky ImageSR 2.0 Flash with a shared latent grid per image."""

    default_blocks_name = "KandinskyImageSRFlashBlocks"
