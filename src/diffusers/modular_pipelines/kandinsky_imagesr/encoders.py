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

import torch
import torch.nn.functional as F

from ...configuration_utils import FrozenDict
from ...image_processor import PipelineImageInput, VaeImageProcessor
from ...models import AutoencoderKL
from ...utils import logging
from ..modular_pipeline import ModularPipelineBlocks, PipelineState
from ..modular_pipeline_utils import ComponentSpec, InputParam, OutputParam
from .modular_pipeline import KandinskyImageSRModularPipeline


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


def encode_image(vae: AutoencoderKL, image: torch.Tensor) -> torch.Tensor:
    """
    Encodes a `(batch_size, 3, height, width)` image in `[0, 1]` into VAE latents scaled by the VAE `scaling_factor`.
    The model was trained without the VAE `shift_factor`, so it is not applied.
    """
    image = (image * 2.0 - 1.0).to(dtype=vae.dtype)
    latents = vae.encode(image).latent_dist.mode()
    return latents.float() * vae.config.scaling_factor


class KandinskyImageSRVaeEncoderStep(ModularPipelineBlocks):
    model_name = "kandinsky-imagesr"

    @property
    def description(self) -> str:
        return (
            "VAE encoder step that splits every image into overlapping low-resolution tiles, upscales each tile "
            "bicubically to the transformer tile size and encodes it."
        )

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
    def inputs(self) -> list[InputParam]:
        return [
            InputParam.template(
                "image",
                type_hint=PipelineImageInput,
                description="The image(s) to enhance: PIL images, float NumPy arrays of shape `(height, width, 3)`, "
                "or float tensors of shape `(3, height, width)` or `(batch_size, 3, height, width)` with values in "
                "`[0, 1]`. Colors are taken as sRGB.",
            ),
            InputParam(
                "upscale_factor",
                type_hint=int,
                default=4,
                description="Output scale: `1` enhances the image at its original resolution, `2` and `4` upscale it.",
            ),
            InputParam(
                "overlap",
                type_hint=float,
                default=0.25,
                description="Overlap between neighbouring low-resolution tiles as a fraction of the tile size, in "
                "`(0, 1)`.",
            ),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [
            OutputParam.template(
                "image_latents",
                type_hint=list[torch.Tensor],
                description="Scaled VAE latents of the tiles of every image, one `(num_tiles, channels, latent_size, "
                "latent_size)` tensor per image.",
            ),
            OutputParam(
                "tile_positions",
                type_hint=list[list[tuple[int, int]]],
                description="`(top, left)` corner of every tile in the input image, in the order of `image_latents`.",
            ),
            OutputParam(
                "image_sizes",
                type_hint=list[tuple[int, int]],
                description="Original `(height, width)` of every image.",
            ),
        ]

    @staticmethod
    def check_inputs(block_state):
        if block_state.upscale_factor not in (1, 2, 4):
            raise ValueError(f"`upscale_factor` must be 1, 2 or 4 but is {block_state.upscale_factor}.")
        # Every inner tile's first row and column has zero blending weight, so neighbouring tiles must overlap.
        if not 0.0 < block_state.overlap < 1.0:
            raise ValueError(f"`overlap` must be in (0, 1) but is {block_state.overlap}.")

    @torch.no_grad()
    def __call__(self, components: KandinskyImageSRModularPipeline, state: PipelineState) -> PipelineState:
        block_state = self.get_block_state(state)
        self.check_inputs(block_state)

        images = block_state.image if isinstance(block_state.image, list) else [block_state.image]
        images = [pixels for item in images for pixels in components.image_processor.preprocess(item).split(1)]

        tile_size = components.tile_size
        lq_tile_size = tile_size // block_state.upscale_factor
        stride = max(1, int(lq_tile_size * (1.0 - block_state.overlap)))
        block_state.image_latents = []
        block_state.tile_positions = []
        block_state.image_sizes = []
        for pixels in images:
            pixels = pixels.to(device=components._execution_device, dtype=torch.float32)
            height, width = pixels.shape[-2:]
            # Images smaller than a tile are padded to hold one; the last tile on each side is flush with the end.
            padded_height, padded_width = max(height, lq_tile_size), max(width, lq_tile_size)
            pixels = F.pad(pixels, (0, padded_width - width, 0, padded_height - height), mode="replicate")
            tops = [*range(0, padded_height - lq_tile_size, stride), padded_height - lq_tile_size]
            lefts = [*range(0, padded_width - lq_tile_size, stride), padded_width - lq_tile_size]
            tile_positions = [(top, left) for top in tops for left in lefts]
            tile_latents = []
            for top, left in tile_positions:
                tile = pixels[:, :, top : top + lq_tile_size, left : left + lq_tile_size]
                if block_state.upscale_factor != 1:
                    tile = F.interpolate(tile, size=(tile_size,) * 2, mode="bicubic", align_corners=False)
                tile_latents.append(encode_image(components.vae, tile.clamp(0.0, 1.0)))
            block_state.image_latents.append(torch.cat(tile_latents))
            block_state.tile_positions.append(tile_positions)
            block_state.image_sizes.append((height, width))

        self.set_block_state(state, block_state)
        return components, state
