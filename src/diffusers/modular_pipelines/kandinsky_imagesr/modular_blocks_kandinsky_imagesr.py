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
from ..modular_pipeline import SequentialPipelineBlocks
from ..modular_pipeline_utils import InsertableDict, OutputParam
from .decoders import KandinskyImageSRDecodeStep, KandinskyImageSRFlashDecodeStep
from .denoise import KandinskyImageSRDenoiseStep, KandinskyImageSRFlashDenoiseStep
from .encoders import KandinskyImageSRFlashVaeEncoderStep, KandinskyImageSRVaeEncoderStep


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


KANDINSKY_IMAGESR_BLOCKS = InsertableDict(
    [
        ("vae_encoder", KandinskyImageSRVaeEncoderStep()),
        ("denoise", KandinskyImageSRDenoiseStep()),
        ("decode", KandinskyImageSRDecodeStep()),
    ]
)


# auto_docstring
class KandinskyImageSRBlocks(SequentialPipelineBlocks):
    """
    Modular pipeline for image super-resolution with Kandinsky ImageSR 2.0: the image is enhanced at its original
    resolution or upscaled 2x or 4x in overlapping tiles, each corrected by a single flow step.

      Components:
          - vae (`AutoencoderKL`)
          - image_processor (`VaeImageProcessor`)
          - transformer (`KandinskyImageSRTransformer3DModel`)
          - scheduler (`FlowMatchEulerDiscreteScheduler`)

      Configs:
          - wavelet_correction (default: False): Match low-frequency colors to the input image after decoding.

      Inputs:
          image (`Image | ndarray | Tensor | list | list | list`):
              The image(s) to enhance: PIL images, float NumPy arrays of shape `(height, width, 3)`, or float tensors
              of shape `(3, height, width)` or `(batch_size, 3, height, width)` with values in `[0, 1]`. Colors are
              taken as sRGB.
          upscale_factor (`int`, *optional*, defaults to 4):
              Output scale: `1` enhances the image at its original resolution, `2` and `4` upscale it.
          overlap (`float`, *optional*, defaults to 0.25):
              Overlap between neighbouring tiles as a fraction of the tile size, in `(0, 1)`.
          creativity (`int`, *optional*, defaults to 4):
              Calibrated strength level from `0` to `8`. Lower levels preserve fine text and details, higher levels
              synthesize more texture.
          one_step_t (`float`, *optional*):
              Raw flow timestep in `(0, 1)` that replaces the `creativity` preset. Must be one of
              `transformer.config.baked_timesteps`.
          output_type (`str`, *optional*, defaults to pil):
              Output format: 'pil', 'np', 'pt'.

      Outputs:
          images (`list`):
              The super-resolved images.
    """

    model_name = "kandinsky-imagesr"

    block_classes = KANDINSKY_IMAGESR_BLOCKS.values()
    block_names = KANDINSKY_IMAGESR_BLOCKS.keys()

    @property
    def description(self):
        return (
            "Modular pipeline for image super-resolution with Kandinsky ImageSR 2.0: the image is enhanced at its "
            "original resolution or upscaled 2x or 4x in overlapping tiles, each corrected by a single flow step."
        )

    @property
    def outputs(self):
        return [OutputParam.template("images", description="The super-resolved images.")]


KANDINSKY_IMAGESR_FLASH_BLOCKS = InsertableDict(
    [
        ("vae_encoder", KandinskyImageSRFlashVaeEncoderStep()),
        ("denoise", KandinskyImageSRFlashDenoiseStep()),
        ("decode", KandinskyImageSRFlashDecodeStep()),
    ]
)


# auto_docstring
class KandinskyImageSRFlashBlocks(SequentialPipelineBlocks):
    """
    Modular pipeline for Kandinsky ImageSR 2.0 Flash. The VAE encodes and decodes overlapping tiles. One flow step with
    sliding neighborhood attention corrects the whole image latent.

      Components:
          - vae (`AutoencoderKL`)
          - image_processor (`VaeImageProcessor`)
          - transformer (`KandinskyImageSRTransformer3DModel`)
          - scheduler (`FlowMatchEulerDiscreteScheduler`)

      Configs:
          - wavelet_correction (default: True): Match low-frequency colors to the input image after decoding.

      Inputs:
          image (`Image | ndarray | Tensor | list | list | list`):
              The image(s) to enhance: PIL images, float NumPy arrays of shape `(height, width, 3)`, or float tensors
              of shape `(3, height, width)` or `(batch_size, 3, height, width)` with values in `[0, 1]`. Colors are
              taken as sRGB.
          upscale_factor (`int`, *optional*, defaults to 4):
              Output scale: `1` enhances the image at its original resolution, `2` and `4` upscale it.
          overlap (`float`, *optional*, defaults to 0.25):
              Overlap between neighbouring tiles as a fraction of the tile size, in `(0, 1)`.
          creativity (`int`, *optional*, defaults to 4):
              Calibrated strength level from `0` to `8`. Lower levels preserve fine text and details, higher levels
              synthesize more texture.
          one_step_t (`float`, *optional*):
              Raw flow timestep in `(0, 1)` that replaces the `creativity` preset. Must be one of
              `transformer.config.baked_timesteps`.
          output_type (`str`, *optional*, defaults to pil):
              Output format: 'pil', 'np', 'pt'.

      Outputs:
          images (`list`):
              The super-resolved images.
    """

    model_name = "kandinsky-imagesr-flash"
    block_classes = KANDINSKY_IMAGESR_FLASH_BLOCKS.values()
    block_names = KANDINSKY_IMAGESR_FLASH_BLOCKS.keys()

    @property
    def description(self):
        return (
            "Modular pipeline for Kandinsky ImageSR 2.0 Flash. The VAE encodes and decodes overlapping tiles. "
            "One flow step with sliding neighborhood attention corrects the whole image latent."
        )

    @property
    def outputs(self):
        return [OutputParam.template("images", description="The super-resolved images.")]
