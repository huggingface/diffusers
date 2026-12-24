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

from ...models import AutoencoderKL
from ...utils import logging
from ..modular_pipeline import PipelineState
from ..modular_pipeline_utils import InputParam, OutputParam
from .modular_pipeline import (
    KandinskyImageSRFlashModularPipeline,
    KandinskyImageSRModularPipeline,
    KandinskyImageSRVaeStep,
)
from .tiling import apply_vae_tiles, boundary_aware_window


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


def decode_latents(vae: AutoencoderKL, latents: torch.Tensor) -> torch.Tensor:
    """Decodes scaled VAE latents into a `(batch_size, 3, height, width)` image in `[0, 1]`."""
    image = vae.decode((latents / vae.config.scaling_factor).to(vae.dtype), return_dict=False)[0]
    return (image.float().clamp(-1.0, 1.0) + 1.0) * 0.5


def apply_wavelet_correction(image: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Restore low-frequency colors from the input while preserving fine details from the decoder."""
    reference = reference.to(image)
    if reference.shape[-2:] != image.shape[-2:]:
        reference = F.interpolate(reference, size=image.shape[-2:], mode="bicubic", align_corners=False).clamp_(0, 1)

    # Five levels of the undecimated binomial filter isolate the low-frequency difference in each RGB channel.
    kernel = image.new_tensor([0.25, 0.5, 0.25])
    kernel = torch.outer(kernel, kernel)[None, None].repeat(3, 1, 1, 1)
    delta = reference - image
    for dilation in (1, 2, 4, 8, 16):
        delta = F.conv2d(F.pad(delta, (dilation,) * 4, mode="replicate"), kernel, dilation=dilation, groups=3)
    return (image + delta).clamp_(0, 1)


class KandinskyImageSRDecodeStep(KandinskyImageSRVaeStep):
    model_name = "kandinsky-imagesr"

    @property
    def description(self) -> str:
        return (
            "Decode step that decodes every tile, blends the tiles back with boundary-aware Hann windows and crops "
            "each image to its upscaled size."
        )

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
                "tile_positions",
                required=True,
                type_hint=list[list[tuple[int, int]]],
                description="`(top, left)` corner of every tile in the input image, from the VAE encoder step.",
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
                "reference_images",
                type_hint=list[torch.Tensor],
                description="RGB images from the VAE encoder, required when wavelet correction is enabled.",
            ),
            InputParam.template("output_type"),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [OutputParam.template("images", description="The super-resolved images.")]

    @staticmethod
    def check_inputs(output_type, image_sizes):
        if output_type not in ("pil", "np", "pt"):
            raise ValueError(f"`output_type` must be 'pil', 'np' or 'pt' but is {output_type!r}.")
        if output_type != "pil" and len(set(image_sizes)) > 1:
            raise ValueError("Images of different sizes can only be returned with `output_type='pil'`.")

    @staticmethod
    def postprocess(image_processor, outputs, output_type, reference_images, wavelet_correction):
        if wavelet_correction:
            if reference_images is None or len(reference_images) != len(outputs):
                raise ValueError("Wavelet correction requires one entry in `reference_images` per output image.")
            outputs = [apply_wavelet_correction(image, ref) for image, ref in zip(outputs, reference_images)]

        if output_type == "pil":
            return [image_processor.postprocess(output, output_type="pil")[0] for output in outputs]
        return image_processor.postprocess(torch.cat(outputs), output_type=output_type)

    @torch.no_grad()
    def __call__(self, components: KandinskyImageSRModularPipeline, state: PipelineState) -> PipelineState:
        block_state = self.get_block_state(state)
        self.check_inputs(block_state.output_type, block_state.image_sizes)

        upscale_factor = block_state.upscale_factor
        device = components._execution_device
        outputs = []
        for tile_latents, tile_positions, (height, width) in zip(
            block_state.latents, block_state.tile_positions, block_state.image_sizes
        ):
            tile_size = tile_latents.shape[-1] * components.vae_scale_factor
            last_top = max(top for top, _ in tile_positions)
            last_left = max(left for _, left in tile_positions)
            canvas_height, canvas_width = last_top * upscale_factor + tile_size, last_left * upscale_factor + tile_size
            image_acc = torch.zeros((1, 3, canvas_height, canvas_width), device=device)
            weight_acc = torch.zeros((1, 1, canvas_height, canvas_width), device=device)
            for (top, left), latent in zip(tile_positions, tile_latents.split(1)):
                window = boundary_aware_window(
                    tile_size,
                    tile_size,
                    top=top == 0,
                    bottom=top == last_top,
                    left=left == 0,
                    right=left == last_left,
                    device=device,
                )
                top, left = top * upscale_factor, left * upscale_factor
                tile_area = (..., slice(top, top + tile_size), slice(left, left + tile_size))
                image_acc[tile_area] += decode_latents(components.vae, latent) * window
                weight_acc[tile_area] += window
            image = image_acc / weight_acc.clamp_min(1e-6)
            outputs.append(image[:, :, : height * upscale_factor, : width * upscale_factor])

        block_state.images = self.postprocess(
            components.image_processor,
            outputs,
            block_state.output_type,
            reference_images=block_state.reference_images,
            wavelet_correction=components.config.wavelet_correction,
        )
        self.set_block_state(state, block_state)
        return components, state


class KandinskyImageSRFlashDecodeStep(KandinskyImageSRDecodeStep):
    model_name = "kandinsky-imagesr-flash"
    default_wavelet_correction = True

    @property
    def description(self):
        return "Decode the shared latent grid in overlapping tiles and crop each image to its output size."

    @property
    def inputs(self):
        return [
            InputParam(
                "latents",
                required=True,
                type_hint=list[torch.Tensor],
                description="One corrected latent grid per image.",
            ),
            InputParam(
                "tile_positions",
                required=True,
                type_hint=list[list[tuple[int, int, int, int]]],
                description="VAE tile bounds from the encoder.",
            ),
            InputParam(
                "output_sizes",
                required=True,
                type_hint=list[tuple[int, int]],
                description="Output height and width of each image before padding.",
            ),
            InputParam(
                "reference_images",
                type_hint=list[torch.Tensor],
                description="RGB images from the VAE encoder, required when wavelet correction is enabled.",
            ),
            InputParam.template("output_type"),
        ]

    @torch.no_grad()
    def __call__(self, components: KandinskyImageSRFlashModularPipeline, state: PipelineState) -> PipelineState:
        block_state = self.get_block_state(state)
        self.check_inputs(block_state.output_type, block_state.output_sizes)

        outputs = []
        for latent, positions, (height, width) in zip(
            block_state.latents, block_state.tile_positions, block_state.output_sizes
        ):
            dtype = components.vae.dtype
            with torch.autocast(
                components._execution_device.type, dtype=dtype, enabled=dtype in (torch.float16, torch.bfloat16)
            ):
                decoded = apply_vae_tiles(
                    components.vae, decode_latents, latent, positions, components.vae_scale_factor, 1
                )
            outputs.append(decoded[..., :height, :width])

        block_state.images = self.postprocess(
            components.image_processor,
            outputs,
            block_state.output_type,
            reference_images=block_state.reference_images,
            wavelet_correction=components.config.wavelet_correction,
        )
        self.set_block_state(state, block_state)
        return components, state
