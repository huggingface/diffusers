# Copyright 2026 Ideogram AI and The HuggingFace Team. All rights reserved.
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


import numpy as np
import PIL.Image
import torch

from ...configuration_utils import FrozenDict
from ...image_processor import VaeImageProcessor
from ...models import AutoencoderKLFlux2
from ...utils import is_opencv_available, logging
from ..modular_pipeline import ModularPipelineBlocks, PipelineState
from ..modular_pipeline_utils import ComponentSpec, InputParam, OutputParam, normalize_condition
from .modular_pipeline import Ideogram46ModularPipeline


if is_opencv_available():
    import cv2


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


CHANGE_THRESHOLD = 15.0
BLUR = 8.0
FEATHER = 60.0


# Copied from diffusers.pipelines.ideogram4_6.snapback.diff_snapback
def diff_snapback(
    output: PIL.Image.Image,
    reference: PIL.Image.Image,
    mask: PIL.Image.Image | None = None,
    *,
    change_thr: float = CHANGE_THRESHOLD,
    blur: float = BLUR,
    feather: float = FEATHER,
    shade_match: bool = True,
    change_reference: PIL.Image.Image | None = None,
) -> PIL.Image.Image:
    """Restore the pixels of `output` that the edit did not change from `reference`."""
    if not is_opencv_available():
        raise ImportError("Snapback requires `opencv-python`. Install it, or pass `snapback=False`.")
    out = np.asarray(output.convert("RGB"), np.float32)
    ref_img = reference.convert("RGB")
    if ref_img.size != output.size:
        ref_img = ref_img.resize(output.size, PIL.Image.Resampling.LANCZOS)
    ref = np.asarray(ref_img, np.float32)

    cref_img = (change_reference or reference).convert("RGB")
    if cref_img.size != output.size:
        cref_img = cref_img.resize(output.size, PIL.Image.Resampling.LANCZOS)
    cref = np.asarray(cref_img, np.float32)

    d = np.abs(out - cref).mean(-1)
    if blur > 0:
        d = cv2.GaussianBlur(d, (0, 0), blur)
    core = d >= change_thr
    if mask is not None:
        m = mask.convert("L")
        if m.size != output.size:
            m = m.resize(output.size, PIL.Image.Resampling.NEAREST)
        core = core | (np.asarray(m) > 127)
    core = core.astype(np.uint8)

    if feather > 0:
        dist = cv2.distanceTransform(1 - core, cv2.DIST_L2, 5)
        a = np.clip(1.0 - dist / feather, 0.0, 1.0)
        a = a * a * (3 - 2 * a)
    else:
        a = core.astype(np.float32)

    if shade_match and core.any():
        ksz = 2 * max(int(round(feather)), 1) + 1
        ring = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))).astype(bool) & ~core.astype(
            bool
        )
        if ring.sum() > 50:
            lo_lab = _to_lab(out.astype(np.uint8))
            lr_lab = _to_lab(ref.astype(np.uint8))
            for c in range(3):
                lo_lab[..., c] += float(lr_lab[..., c][ring].mean() - lo_lab[..., c][ring].mean())
            out = np.asarray(_from_lab(lo_lab), np.float32)

    a = a[..., None]
    res = ref * (1 - a) + out * a
    return PIL.Image.fromarray(res.clip(0, 255).astype(np.uint8))


# Copied from diffusers.pipelines.ideogram4_6.snapback._to_lab
def _to_lab(rgb_uint8: np.ndarray) -> np.ndarray:
    return np.asarray(cv2.cvtColor(rgb_uint8.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB))


# Copied from diffusers.pipelines.ideogram4_6.snapback._from_lab
def _from_lab(lab: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return np.asarray((rgb.clip(0, 1) * 255).round().astype(np.uint8))


# auto_docstring
# Copied from diffusers.pipelines.ideogram4_6.pipeline_ideogram4_6._resize_to_output_size
def _resize_to_output_size(
    image_processor: VaeImageProcessor, decoded: torch.Tensor, output_size: tuple[int, int]
) -> torch.Tensor:
    """Resize decoded images (in [-1, 1]) to `output_size` (width, height) the way Ideogram's reference code does: as
    8-bit PIL images, with PIL's bicubic filter."""
    images = image_processor.postprocess(decoded, output_type="pil")
    images = [image.resize(output_size, PIL.Image.Resampling.BICUBIC) for image in images]
    resized = image_processor.numpy_to_pt(image_processor.pil_to_numpy(images))
    return image_processor.normalize(resized).to(device=decoded.device, dtype=decoded.dtype)


# Copied from diffusers.modular_pipelines.ideogram4.decoders.Ideogram4DecodeStep with Ideogram4->Ideogram46, ideogram4->ideogram4_6
class Ideogram46DecodeStep(ModularPipelineBlocks):
    """
    Step that decodes the unpatchified (B, ae_channels, H, W) latents into images: de-normalizes with the VAE
    batch-norm statistics and decodes through the VAE.

      Components:
          - vae (`AutoencoderKLFlux2`)
          - image_processor (`VaeImageProcessor`)

      Inputs:
          output_type (`str`, *optional*, defaults to pil):
              Output format: 'pil', 'np', 'pt'.
          latents (`Tensor`):
              The unpatchified (B, ae_channels, H, W) latents to decode, from the after-denoise step.

      Outputs:
          images (`list`):
              Generated images.
    """

    model_name = "ideogram4_6"

    @property
    def description(self) -> str:
        return (
            "Step that decodes the unpatchified (B, ae_channels, H, W) latents into images: de-normalizes with the "
            "VAE batch-norm statistics and decodes through the VAE."
        )

    @property
    def expected_components(self) -> list[ComponentSpec]:
        return [
            ComponentSpec("vae", AutoencoderKLFlux2),
            ComponentSpec(
                "image_processor",
                VaeImageProcessor,
                config=FrozenDict({"vae_scale_factor": 16}),
                default_creation_method="from_config",
            ),
        ]

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam.template("output_type", default="pil"),
            InputParam(
                name="latents",
                required=True,
                type_hint=torch.Tensor,
                description="The unpatchified (B, ae_channels, H, W) latents to decode, from the after-denoise step.",
            ),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [OutputParam.template("images")]

    @torch.no_grad()
    def __call__(
        self, components: Ideogram46ModularPipeline, state: PipelineState
    ) -> tuple[Ideogram46ModularPipeline, PipelineState]:
        block_state = self.get_block_state(state)

        z = block_state.latents
        patch = components.patch_size
        ae_channels = z.shape[1]
        grid_h, grid_w = z.shape[2] // patch, z.shape[3] // patch

        # VAE bn stores per-channel statistics over the packed channels, laid out as (patch_row, patch_col,
        # ae_channel). Reshape them into an (ae_channels, patch, patch) tile and repeat across the grid so the
        # denormalization on the unpatchified latents matches the packed-space statistics.
        bn_mean = components.vae.bn.running_mean.view(patch, patch, ae_channels).permute(2, 0, 1)
        bn_std = torch.sqrt(components.vae.bn.running_var + components.vae.config.batch_norm_eps)
        bn_std = bn_std.view(patch, patch, ae_channels).permute(2, 0, 1)
        bn_mean = bn_mean.repeat(1, grid_h, grid_w).to(device=z.device, dtype=z.dtype)
        bn_std = bn_std.repeat(1, grid_h, grid_w).to(device=z.device, dtype=z.dtype)
        z = z * bn_std + bn_mean

        decoded = components.vae.decode(z.to(components.vae.dtype), return_dict=False)[0]
        block_state.images = components.image_processor.postprocess(
            decoded.float(), output_type=block_state.output_type
        )

        self.set_block_state(state, block_state)
        return components, state


# auto_docstring
class Ideogram46ImageConditionedDecodeStep(ModularPipelineBlocks):
    """
    Step that decodes the unpatchified (B, ae_channels, H, W) latents of an edit into images: de-normalizes with the
    VAE batch-norm statistics, decodes through the VAE and resizes to `output_size` (the reference image's size when it
    is off the reference token grid).

      Components:
          - vae (`AutoencoderKLFlux2`)
          - image_processor (`VaeImageProcessor`)

      Inputs:
          output_type (`str`, *optional*, defaults to pil):
              Output format: 'pil', 'np', 'pt'.
          latents (`Tensor`):
              The unpatchified (B, ae_channels, H, W) latents to decode, from the after-denoise step.
          output_size (`tuple`, *optional*):
              (width, height) to resize the decoded image to, or None to keep the generated size.

      Outputs:
          images (`list`):
              Generated images.
    """

    model_name = "ideogram4_6"

    @property
    def description(self) -> str:
        return (
            "Step that decodes the unpatchified (B, ae_channels, H, W) latents of an edit into images: de-normalizes "
            "with the VAE batch-norm statistics, decodes through the VAE and resizes to `output_size` (the reference "
            "image's size when it is off the reference token grid)."
        )

    @property
    def expected_components(self) -> list[ComponentSpec]:
        return [
            ComponentSpec("vae", AutoencoderKLFlux2),
            ComponentSpec(
                "image_processor",
                VaeImageProcessor,
                config=FrozenDict({"vae_scale_factor": 16}),
                default_creation_method="from_config",
            ),
        ]

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam.template("output_type", default="pil"),
            InputParam(
                name="latents",
                required=True,
                type_hint=torch.Tensor,
                description="The unpatchified (B, ae_channels, H, W) latents to decode, from the after-denoise step.",
            ),
            InputParam(
                name="output_size",
                type_hint=tuple,
                description="(width, height) to resize the decoded image to, or None to keep the generated size.",
            ),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [OutputParam.template("images")]

    @torch.no_grad()
    def __call__(
        self, components: Ideogram46ModularPipeline, state: PipelineState
    ) -> tuple[Ideogram46ModularPipeline, PipelineState]:
        block_state = self.get_block_state(state)

        z = block_state.latents
        patch = components.patch_size
        ae_channels = z.shape[1]
        grid_h, grid_w = z.shape[2] // patch, z.shape[3] // patch

        # VAE bn stores per-channel statistics over the packed channels, laid out as (patch_row, patch_col,
        # ae_channel). Reshape them into an (ae_channels, patch, patch) tile and repeat across the grid so the
        # denormalization on the unpatchified latents matches the packed-space statistics.
        bn_mean = components.vae.bn.running_mean.view(patch, patch, ae_channels).permute(2, 0, 1)
        bn_std = torch.sqrt(components.vae.bn.running_var + components.vae.config.batch_norm_eps)
        bn_std = bn_std.view(patch, patch, ae_channels).permute(2, 0, 1)
        bn_mean = bn_mean.repeat(1, grid_h, grid_w).to(device=z.device, dtype=z.dtype)
        bn_std = bn_std.repeat(1, grid_h, grid_w).to(device=z.device, dtype=z.dtype)
        z = z * bn_std + bn_mean

        decoded = components.vae.decode(z.to(components.vae.dtype), return_dict=False)[0].float()
        output_size = block_state.output_size
        if output_size is not None and output_size != (decoded.shape[-1], decoded.shape[-2]):
            decoded = _resize_to_output_size(components.image_processor, decoded, output_size)
        block_state.images = components.image_processor.postprocess(decoded, output_type=block_state.output_type)

        self.set_block_state(state, block_state)
        return components, state


# auto_docstring
class Ideogram46SnapbackStep(ModularPipelineBlocks):
    """
    Step that restores the pixels an edit did not change from its first reference image, in every image that has that
    reference's size (other images are left as they are). Needs `opencv-python`.

      Components:
          - image_processor (`VaeImageProcessor`)

      Inputs:
          images (`list`):
              The decoded images to snap back.
          reference_images (`list`):
              The reference images of the edit; images snap back to the first one.
          output_type (`str`, *optional*, defaults to pil):
              Output format: 'pil', 'np', 'pt'.

      Outputs:
          images (`list`):
              Generated images.
    """

    model_name = "ideogram4_6"

    @property
    def description(self) -> str:
        return (
            "Step that restores the pixels an edit did not change from its first reference image, in every image "
            "that has that reference's size (other images are left as they are). Needs `opencv-python`."
        )

    @property
    def expected_components(self) -> list[ComponentSpec]:
        return [
            ComponentSpec(
                "image_processor",
                VaeImageProcessor,
                config=FrozenDict({"vae_scale_factor": 16}),
                default_creation_method="from_config",
            ),
        ]

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam(name="images", required=True, type_hint=list, description="The decoded images to snap back."),
            InputParam(
                name="reference_images",
                required=True,
                type_hint=list,
                description="The reference images of the edit; images snap back to the first one.",
                # One item is the list of reference images of one prompt
                condition_type="image",
                condition_multiple=True,
            ),
            InputParam.template("output_type", default="pil"),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [OutputParam.template("images")]

    @torch.no_grad()
    def __call__(
        self, components: Ideogram46ModularPipeline, state: PipelineState
    ) -> tuple[Ideogram46ModularPipeline, PipelineState]:
        block_state = self.get_block_state(state)

        if not is_opencv_available():
            raise ImportError(
                "Snapback requires `opencv-python`. Install it, or remove the step with "
                "`blocks.sub_blocks.pop('snapback')`."
            )
        output_type = block_state.output_type
        if output_type not in ("pil", "np", "pt"):
            raise ValueError(
                f"Snapback needs decoded images (`output_type` 'pil', 'np' or 'pt'), got {output_type!r}."
            )

        image_processor = components.image_processor
        # A list of lists of images: 1 list is shared by every prompt, otherwise there is one list per prompt.
        image_lists = normalize_condition(self.inputs, "reference_images", block_state.reference_images)
        images = block_state.images
        for i in range(len(images)):
            if output_type == "pil":
                output = images[i]
            elif output_type == "np":
                output = image_processor.numpy_to_pil(images[i : i + 1])[0]
            else:
                output = image_processor.numpy_to_pil(image_processor.pt_to_numpy(images[i : i + 1]))[0]
            # Image i belongs to prompt i // num_images_per_prompt.
            reference = image_lists[i * len(image_lists) // len(images)][0]
            if output.size != reference.size:
                continue
            snapped = diff_snapback(output, reference)
            if output_type == "pil":
                images[i] = snapped
            else:
                array = image_processor.pil_to_numpy(snapped)
                images[i] = array[0] if output_type == "np" else image_processor.numpy_to_pt(array)[0]
        block_state.images = images

        self.set_block_state(state, block_state)
        return components, state
