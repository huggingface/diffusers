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

import math

import torch

from ...configuration_utils import FrozenDict
from ...image_processor import VaeImageProcessor
from ...models import AutoencoderKL
from ...utils import logging
from ..modular_pipeline import ModularPipelineBlocks, PipelineState
from ..modular_pipeline_utils import ComponentSpec, InputParam, OutputParam
from .modular_pipeline import KandinskyImageSRModularPipeline, tile_layout


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


def decode_latents(vae: AutoencoderKL, latents: torch.Tensor) -> torch.Tensor:
    """Decodes scaled VAE latents into a `(batch_size, 3, height, width)` image in `[0, 1]`."""
    image = vae.decode((latents / vae.config.scaling_factor).to(vae.dtype), return_dict=False)[0]
    return (image.float().clamp(-1.0, 1.0) + 1.0) * 0.5


def boundary_aware_window(
    height: int, width: int, top: bool, bottom: bool, left: bool, right: bool, device: torch.device
) -> torch.Tensor:
    """2D Hann window whose halves facing an image border are flat, so border pixels keep their full weight."""
    window_y = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(height, device=device) / height)
    window_x = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(width, device=device) / width)
    if top:
        window_y[: height // 2] = 1.0
    if bottom:
        window_y[height // 2 :] = 1.0
    if left:
        window_x[: width // 2] = 1.0
    if right:
        window_x[width // 2 :] = 1.0
    return window_y[:, None] * window_x[None, :]


class KandinskyImageSRDecodeStep(ModularPipelineBlocks):
    model_name = "kandinsky-imagesr"

    @property
    def description(self) -> str:
        return (
            "Decode step that decodes every tile, blends the tiles back with boundary-aware Hann windows and crops "
            "each image to its upscaled size."
        )

    @property
    def expected_components(self) -> list[ComponentSpec]:
        return [
            ComponentSpec("vae", AutoencoderKL),
            ComponentSpec(
                "image_processor",
                VaeImageProcessor,
                config=FrozenDict({"do_resize": False, "do_normalize": False, "do_convert_rgb": True}),
                default_creation_method="from_config",
            ),
        ]

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam(
                "latents",
                required=True,
                type_hint=list[torch.Tensor],
                description="Corrected latents of the tiles of every image, from the denoise step.",
            ),
            InputParam(
                "image_sizes",
                required=True,
                type_hint=list[tuple[int, int]],
                description="Original `(height, width)` of every image, from the VAE encoder step.",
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
            InputParam.template("output_type"),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [OutputParam.template("images", description="The super-resolved images.")]

    @staticmethod
    def check_inputs(block_state):
        if block_state.output_type not in ("pil", "np", "pt"):
            raise ValueError(f"`output_type` must be 'pil', 'np' or 'pt' but is {block_state.output_type!r}.")
        if block_state.output_type != "pil" and len(set(block_state.image_sizes)) > 1:
            raise ValueError("Images of different sizes can only be returned with `output_type='pil'`.")
        if len(block_state.latents) != len(block_state.image_sizes):
            raise ValueError(
                f"Got tile latents for {len(block_state.latents)} images but {len(block_state.image_sizes)} image sizes."
            )

    @torch.no_grad()
    def __call__(self, components: KandinskyImageSRModularPipeline, state: PipelineState) -> PipelineState:
        block_state = self.get_block_state(state)
        self.check_inputs(block_state)

        tile_size = components.tile_size
        upscale_factor = block_state.upscale_factor
        device = components._execution_device
        outputs = []
        for tile_latents, (height, width) in zip(block_state.latents, block_state.image_sizes):
            padded_height, padded_width, tops, lefts = tile_layout(
                height, width, tile_size // upscale_factor, block_state.overlap
            )
            canvas_height, canvas_width = padded_height * upscale_factor, padded_width * upscale_factor
            image_acc = torch.zeros((1, 3, canvas_height, canvas_width), device=device)
            weight_acc = torch.zeros((1, 1, canvas_height, canvas_width), device=device)
            tile_grid = [(top, left) for top in tops for left in lefts]
            if tile_latents.shape[0] != len(tile_grid):
                raise ValueError(
                    f"Got {tile_latents.shape[0]} tile latents for a {height}x{width} image that has {len(tile_grid)}"
                    " tiles; pass the same `upscale_factor` and `overlap` as to the VAE encoder step."
                )
            for (top, left), latent in zip(tile_grid, tile_latents.split(1)):
                window = boundary_aware_window(
                    tile_size,
                    tile_size,
                    top=top == tops[0],
                    bottom=top == tops[-1],
                    left=left == lefts[0],
                    right=left == lefts[-1],
                    device=device,
                )
                top, left = top * upscale_factor, left * upscale_factor
                tile_area = (..., slice(top, top + tile_size), slice(left, left + tile_size))
                image_acc[tile_area] += decode_latents(components.vae, latent) * window
                weight_acc[tile_area] += window
            image = image_acc / weight_acc.clamp_min(1e-6)
            outputs.append(image[:, :, : height * upscale_factor, : width * upscale_factor])

        if block_state.output_type == "pil":
            block_state.images = [
                components.image_processor.postprocess(output, output_type="pil")[0] for output in outputs
            ]
        else:
            block_state.images = components.image_processor.postprocess(
                torch.cat(outputs), output_type=block_state.output_type
            )

        self.set_block_state(state, block_state)
        return components, state
