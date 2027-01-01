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


import math

import torch

from ...models.transformers.transformer_ideogram4_6 import (
    IMAGE_POSITION_OFFSET,
    INPUT_IMAGE_LATENT_INDICATOR,
    LLM_TOKEN_INDICATOR,
    OUTPUT_IMAGE_INDICATOR,
    SEQUENCE_PADDING_INDICATOR,
    Ideogram46Transformer2DModel,
)
from ...schedulers import FlowMatchEulerDiscreteScheduler
from ...utils import deprecate, logging
from ...utils.torch_utils import randn_tensor
from ..modular_pipeline import ModularPipelineBlocks, PipelineState
from ..modular_pipeline_utils import (
    ComponentSpec,
    ConfigSpec,
    InputParam,
    OutputParam,
    repeat_tensor_to_batch_size,
)
from .modular_pipeline import Ideogram46ModularPipeline


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


# Copied from diffusers.pipelines.ideogram4_6.pipeline_ideogram4_6._logit_normal_sigmas
def _logit_normal_sigmas(
    num_inference_steps: int,
    mu: float,
    std: float = 1.0,
    logsnr_min: float = -15.0,
    logsnr_max: float = 18.0,
    device: torch.device | None = None,
) -> torch.Tensor:
    r"""
    Build a length-`num_inference_steps` sigma schedule using the Ideogram 4.6 dev logit-normal flow-matching schedule.

    Sigmas are returned in `[0, 1]` in decreasing order (sigma close to 1 corresponds to pure noise, sigma close to 0
    to clean data), matching diffusers conventions.

    The Ideogram 4.6 dev schedule applies `sigma(s) = 1 - logit_normal_cdf_inverse(1 - s)` to `s = linspace(0, 1, N +
    1)` and keeps the first `N` entries; a terminal zero is appended downstream by the scheduler.
    """
    intervals = torch.linspace(0.0, 1.0, num_inference_steps + 1, dtype=torch.float64)
    # Apply the inverse CDF of a normal then push through the logistic to obtain a logit-normal CDF inverse.
    z = torch.special.ndtri(intervals)
    y = mu + std * z
    t = 1.0 - torch.special.expit(y)
    t_min = 1.0 / (1.0 + math.exp(0.5 * logsnr_max))
    t_max = 1.0 / (1.0 + math.exp(0.5 * logsnr_min))
    t = t.clamp(t_min, t_max)
    # Convert from model time (0 = noise, 1 = data) to diffusers sigma (1 = noise, 0 = data) and reverse.
    sigmas = (1.0 - t).flip(0)
    # Drop the trailing 0; FlowMatchEulerDiscreteScheduler.set_timesteps appends one back internally.
    sigmas = sigmas[:-1].to(dtype=torch.float32, device=device)
    return sigmas


# Copied from diffusers.pipelines.ideogram4_6.pipeline_ideogram4_6._resolution_aware_mu
def _resolution_aware_mu(
    height: int,
    width: int,
    base_mu: float,
    alpha: float,
    base_resolution: tuple[int, int] = (512, 512),
) -> float:
    """Shift the schedule mean by `alpha * log(num_pixels / base_pixels)`."""
    num_pixels = height * width
    base_pixels = base_resolution[0] * base_resolution[1]
    return base_mu + alpha * math.log(num_pixels / base_pixels)


# Copied from diffusers.pipelines.ideogram4_6.pipeline_ideogram4_6._reference_position_ids
def _reference_position_ids(grids: list[tuple[int, int]], start_position: int) -> torch.Tensor:
    """(t, h, w) positions for reference tokens, anchored just past the text tokens.

    Reproduces Qwen-VL mRoPE over a `[vision_start, image tokens] * num_images` sequence: each reference's grid starts
    one position past the previous reference's block (the vision_start token consumes that one position), and the whole
    run is translated so the first reference lands on `start_position`.
    """
    blocks = []
    next_start = 0
    for grid_h, grid_w in grids:
        offset = next_start + 1
        h_idx = torch.arange(grid_h).view(-1, 1).expand(grid_h, grid_w).reshape(-1)
        w_idx = torch.arange(grid_w).view(1, -1).expand(grid_h, grid_w).reshape(-1)
        t_idx = torch.zeros_like(h_idx)
        blocks.append(torch.stack([t_idx, h_idx, w_idx], dim=1) + offset)
        next_start = offset + max(grid_h, grid_w)
    position_ids = torch.cat(blocks, dim=0)
    return position_ids - int(position_ids.min()) + start_position


# auto_docstring
class Ideogram46TextInputsStep(ModularPipelineBlocks):
    """
    Input step that determines `batch_size`/`dtype` from the per-prompt `text_features` and replicates the text outputs
    to `batch_size * num_images_per_prompt`. Place after the text encoder.

      Inputs:
          num_images_per_prompt (`int`, *optional*, defaults to 1):
              The number of images to generate per prompt.
          text_features (`Tensor`):
              Per-prompt text features from the encoder.
          text_lengths (`list`):
              Per-prompt text-token counts from the encoder.

      Outputs:
          batch_size (`int`):
              Number of prompts, the final batch size of model inputs should be `batch_size * num_images_per_prompt`.
          dtype (`dtype`):
              The dtype of the text features.
          text_features (`Tensor`):
              Text features, batch-expanded.
          text_lengths (`list`):
              Text-token counts, batch-expanded.
    """

    model_name = "ideogram4_6"

    @property
    def description(self) -> str:
        return (
            "Input step that determines `batch_size`/`dtype` from the per-prompt `text_features` and replicates the "
            "text outputs to `batch_size * num_images_per_prompt`. Place after the text encoder."
        )

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam.template("num_images_per_prompt", default=1),
            InputParam(
                name="text_features",
                required=True,
                type_hint=torch.Tensor,
                description="Per-prompt text features from the encoder.",
            ),
            InputParam(
                name="text_lengths",
                required=True,
                type_hint=list,
                description="Per-prompt text-token counts from the encoder.",
            ),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [
            OutputParam(
                name="batch_size",
                type_hint=int,
                description="Number of prompts, the final batch size of model inputs should be `batch_size * num_images_per_prompt`.",
            ),
            OutputParam(name="dtype", type_hint=torch.dtype, description="The dtype of the text features."),
            OutputParam(name="text_features", type_hint=torch.Tensor, description="Text features, batch-expanded."),
            OutputParam(name="text_lengths", type_hint=list, description="Text-token counts, batch-expanded."),
        ]

    @torch.no_grad()
    def __call__(
        self, components: Ideogram46ModularPipeline, state: PipelineState
    ) -> tuple[Ideogram46ModularPipeline, PipelineState]:
        block_state = self.get_block_state(state)

        prompt_batch = block_state.text_features.shape[0]
        num_per_prompt = block_state.num_images_per_prompt

        block_state.dtype = block_state.text_features.dtype
        block_state.text_features = repeat_tensor_to_batch_size(
            "text_features", block_state.text_features, prompt_batch, num_per_prompt
        )
        block_state.text_lengths = repeat_tensor_to_batch_size(
            "text_lengths", block_state.text_lengths, prompt_batch, num_per_prompt
        )
        block_state.batch_size = prompt_batch

        self.set_block_state(state, block_state)
        return components, state


# auto_docstring
class Ideogram46PrepareLatentsStep(ModularPipelineBlocks):
    """
    Step that checks the output size and prepares the packed image latents (B, num_image_tokens, latent_dim) for the
    denoising loop.

      Components:
          - transformer (`Ideogram46Transformer2DModel`)

      Configs:
          - min_image_side (default: 256): The shortest image side the model supports.

      Inputs:
          latents (`Tensor`, *optional*):
              Pre-generated noisy latents for image generation.
          height (`int`, *optional*):
              The height in pixels of the generated image.
          width (`int`, *optional*):
              The width in pixels of the generated image.
          generator (`Generator`, *optional*):
              Torch generator for deterministic generation.
          batch_size (`int`):
              Number of prompts, the final batch size of model inputs should be `batch_size * num_images_per_prompt`.
          num_images_per_prompt (`int`, *optional*, defaults to 1):
              The number of images to generate per prompt.

      Outputs:
          latents (`Tensor`):
              The initial packed image latents (B, num_image_tokens, latent_dim).
          num_image_tokens (`int`):
              Number of image tokens (grid_h * grid_w).
          height (`int`):
              The height in pixels of the generated image.
          width (`int`):
              The width in pixels of the generated image.
    """

    model_name = "ideogram4_6"

    @property
    def description(self) -> str:
        return (
            "Step that checks the output size and prepares the packed image latents (B, num_image_tokens, latent_dim) "
            "for the denoising loop."
        )

    @property
    def expected_components(self) -> list[ComponentSpec]:
        return [ComponentSpec("transformer", Ideogram46Transformer2DModel)]

    @property
    def expected_configs(self) -> list[ConfigSpec]:
        return [
            ConfigSpec(name="min_image_side", default=256, description="The shortest image side the model supports.")
        ]

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam.template("latents"),
            InputParam.template("height"),
            InputParam.template("width"),
            InputParam.template("generator"),
            InputParam(
                name="batch_size",
                required=True,
                type_hint=int,
                description="Number of prompts, the final batch size of model inputs should be `batch_size * num_images_per_prompt`.",
            ),
            InputParam.template("num_images_per_prompt", default=1),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [
            OutputParam(
                name="latents",
                type_hint=torch.Tensor,
                description="The initial packed image latents (B, num_image_tokens, latent_dim).",
            ),
            OutputParam(
                name="num_image_tokens", type_hint=int, description="Number of image tokens (grid_h * grid_w)."
            ),
            OutputParam(name="height", type_hint=int, description="The height in pixels of the generated image."),
            OutputParam(name="width", type_hint=int, description="The width in pixels of the generated image."),
        ]

    @staticmethod
    # Copied from diffusers.modular_pipelines.ideogram4_6.encoders.Ideogram46ReferenceImageEncoderStep._check_image_size
    def _check_image_size(
        name: str,
        width: int,
        height: int,
        min_image_side: int,
        max_image_side: int = 8192,
        max_image_pixels: int = 4096 * 4096,
        max_aspect_ratio: float = 6.0,
    ) -> None:
        """Raise if a (width, height) is outside the sizes the model supports."""
        if (
            min(width, height) < min_image_side
            or max(width, height) > max_image_side
            or width * height > max_image_pixels
            or max(width, height) > max_aspect_ratio * min(width, height)
        ):
            raise ValueError(
                f"{name} is {width}x{height} (width x height), outside the sizes the model supports: each side from "
                f"{min_image_side} to {max_image_side} pixels, at most {max_image_pixels} pixels in "
                f"total and an aspect ratio of at most {max_aspect_ratio:g}:1."
            )

    @torch.no_grad()
    def __call__(
        self, components: Ideogram46ModularPipeline, state: PipelineState
    ) -> tuple[Ideogram46ModularPipeline, PipelineState]:
        block_state = self.get_block_state(state)

        if (block_state.height is None) != (block_state.width is None):
            raise ValueError("Pass both `height` and `width`, or neither.")
        if block_state.height is None:
            block_state.height = components.default_height
            block_state.width = components.default_width

        device = components._execution_device
        pixels_per_token = components.vae_scale_factor * components.patch_size
        if block_state.height % pixels_per_token != 0 or block_state.width % pixels_per_token != 0:
            raise ValueError(
                f"`height` ({block_state.height}) and `width` ({block_state.width}) must both be divisible by "
                f"{pixels_per_token} (vae_scale_factor * patch_size)."
            )
        self._check_image_size(
            "The output image",
            block_state.width,
            block_state.height,
            min_image_side=components.config.min_image_side,
        )

        grid_h = block_state.height // pixels_per_token
        grid_w = block_state.width // pixels_per_token
        num_image_tokens = grid_h * grid_w
        latent_dim = components.transformer.config.in_channels

        batch_size = block_state.batch_size * block_state.num_images_per_prompt
        shape = (batch_size, num_image_tokens, latent_dim)
        if block_state.latents is None:
            block_state.latents = randn_tensor(
                shape, generator=block_state.generator, device=device, dtype=torch.float32
            )
        else:
            if block_state.latents.shape != shape:
                raise ValueError(f"Unexpected latents shape, got {block_state.latents.shape}, expected {shape}")
            block_state.latents = block_state.latents.to(device=device, dtype=torch.float32)

        block_state.num_image_tokens = num_image_tokens

        self.set_block_state(state, block_state)
        return components, state


# auto_docstring
class Ideogram46ImageConditionedPrepareLatentsStep(Ideogram46PrepareLatentsStep):
    """
    Step that checks the output size and prepares the packed image latents (B, num_image_tokens, latent_dim) for an
    edit. `height` and `width` are required: the reference image encoder provides them.

      Components:
          - transformer (`Ideogram46Transformer2DModel`)

      Configs:
          - min_image_side (default: 256): The shortest image side the model supports.

      Inputs:
          latents (`Tensor`, *optional*):
              Pre-generated noisy latents for image generation.
          height (`int`):
              The height in pixels of the generated image.
          width (`int`):
              The width in pixels of the generated image.
          generator (`Generator`, *optional*):
              Torch generator for deterministic generation.
          batch_size (`int`):
              Number of prompts, the final batch size of model inputs should be `batch_size * num_images_per_prompt`.
          num_images_per_prompt (`int`, *optional*, defaults to 1):
              The number of images to generate per prompt.

      Outputs:
          latents (`Tensor`):
              The initial packed image latents (B, num_image_tokens, latent_dim).
          num_image_tokens (`int`):
              Number of image tokens (grid_h * grid_w).
          height (`int`):
              The height in pixels of the generated image.
          width (`int`):
              The width in pixels of the generated image.
    """

    model_name = "ideogram4_6"

    @property
    def description(self) -> str:
        return (
            "Step that checks the output size and prepares the packed image latents (B, num_image_tokens, latent_dim) "
            "for an edit. `height` and `width` are required: the reference image encoder provides them."
        )

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam.template("latents"),
            InputParam.template("height", required=True),
            InputParam.template("width", required=True),
            InputParam.template("generator"),
            InputParam(
                name="batch_size",
                required=True,
                type_hint=int,
                description="Number of prompts, the final batch size of model inputs should be `batch_size * num_images_per_prompt`.",
            ),
            InputParam.template("num_images_per_prompt", default=1),
        ]


# auto_docstring
class Ideogram46SetTimestepsStep(ModularPipelineBlocks):
    """
    Step that sets the resolution-aware logit-normal sigma schedule on the scheduler.

      Components:
          - scheduler (`FlowMatchEulerDiscreteScheduler`)

      Configs:
          - mu (default: 1.25): Base mean of the logit-normal schedule.
          - std (default: 2.25): Std of the logit-normal schedule.
          - alpha (default: 0.25): Strength of the resolution shift of the schedule mean.

      Inputs:
          num_inference_steps (`int`, *optional*, defaults to 12):
              The number of denoising steps.
          height (`int`):
              The height in pixels of the generated image.
          width (`int`):
              The width in pixels of the generated image.

      Outputs:
          timesteps (`Tensor`):
              The denoising timesteps.
    """

    model_name = "ideogram4_6"

    @property
    def description(self) -> str:
        return "Step that sets the resolution-aware logit-normal sigma schedule on the scheduler."

    @property
    def expected_components(self) -> list[ComponentSpec]:
        return [ComponentSpec("scheduler", FlowMatchEulerDiscreteScheduler)]

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam.template("num_inference_steps", default=12),
            InputParam.template("height", required=True),
            InputParam.template("width", required=True),
        ]

    @property
    def expected_configs(self) -> list[ConfigSpec]:
        return [
            ConfigSpec(name="mu", default=1.25, description="Base mean of the logit-normal schedule."),
            ConfigSpec(name="std", default=2.25, description="Std of the logit-normal schedule."),
            ConfigSpec(
                name="alpha", default=0.25, description="Strength of the resolution shift of the schedule mean."
            ),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [OutputParam(name="timesteps", type_hint=torch.Tensor, description="The denoising timesteps.")]

    @torch.no_grad()
    def __call__(
        self, components: Ideogram46ModularPipeline, state: PipelineState
    ) -> tuple[Ideogram46ModularPipeline, PipelineState]:
        block_state = self.get_block_state(state)

        device = components._execution_device
        schedule_mu = _resolution_aware_mu(
            height=block_state.height,
            width=block_state.width,
            base_mu=components.config.mu,
            alpha=components.config.alpha,
        )
        sigmas = _logit_normal_sigmas(
            block_state.num_inference_steps, schedule_mu, std=components.config.std, device=device
        )
        components.scheduler.set_timesteps(sigmas=sigmas.tolist(), device=device)

        block_state.timesteps = components.scheduler.timesteps

        self.set_block_state(state, block_state)
        return components, state


# auto_docstring
class Ideogram46PrepareAdditionalInputsStep(ModularPipelineBlocks):
    """
    Step that prepares the additional denoiser inputs from the packed `[pad][text][image]` layout: the
    encoder_hidden_states (text features of the conditioning region) and the position_ids/segment_ids/indicator. Place
    after prepare_latents.

      Inputs:
          height (`int`):
              The height in pixels of the generated image.
          width (`int`):
              The width in pixels of the generated image.
          text_features (`Tensor`):
              Batch-expanded text features.
          text_lengths (`list`):
              Batch-expanded text-token counts.
          batch_size (`int`):
              Number of prompts, the final batch size of model inputs should be `batch_size * num_images_per_prompt`.
          num_images_per_prompt (`int`, *optional*, defaults to 1):
              The number of images to generate per prompt.

      Outputs:
          prompt_embeds (`Tensor`):
              Text features for the conditioning region of the packed sequence (B, cond_len, dim).
          position_ids (`Tensor`):
              3-axis MRoPE position ids.
          segment_ids (`Tensor`):
              Block-diagonal segment ids.
          has_padding (`bool`):
              Whether the batch has padding.
          indicator (`Tensor`):
              Per-token text/image/pad role.
    """

    model_name = "ideogram4_6"

    @property
    def description(self) -> str:
        return (
            "Step that prepares the additional denoiser inputs from the packed `[pad][text][image]` layout: the "
            "encoder_hidden_states (text features of the conditioning region) and the "
            "position_ids/segment_ids/indicator. Place after prepare_latents."
        )

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam.template("height", required=True),
            InputParam.template("width", required=True),
            InputParam(
                name="text_features",
                required=True,
                type_hint=torch.Tensor,
                description="Batch-expanded text features.",
            ),
            InputParam(
                name="text_lengths", required=True, type_hint=list, description="Batch-expanded text-token counts."
            ),
            InputParam(
                name="batch_size",
                required=True,
                type_hint=int,
                description="Number of prompts, the final batch size of model inputs should be `batch_size * num_images_per_prompt`.",
            ),
            InputParam.template("num_images_per_prompt", default=1),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [
            OutputParam(
                name="prompt_embeds",
                type_hint=torch.Tensor,
                description="Text features for the conditioning region of the packed sequence (B, cond_len, dim).",
            ),
            OutputParam(name="position_ids", type_hint=torch.Tensor, description="3-axis MRoPE position ids."),
            OutputParam(name="segment_ids", type_hint=torch.Tensor, description="Block-diagonal segment ids."),
            OutputParam(name="has_padding", type_hint=bool, description="Whether the batch has padding."),
            OutputParam(name="indicator", type_hint=torch.Tensor, description="Per-token text/image/pad role."),
        ]

    @staticmethod
    # Copied from diffusers.pipelines.ideogram4_6.pipeline_ideogram4_6.Ideogram46Pipeline._prepare_ids
    def _prepare_ids(
        text_lengths: list[int],
        reference_grids: list[list[tuple[int, int]]],
        grid_h: int,
        grid_w: int,
        cond_len: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build the packed `[left-pad][text][reference latents][image]` layout from the per-prompt text lengths,
        per-prompt reference token grids and the image grid.

        Returns `position_ids` (3-axis MRoPE), `segment_ids` (block-diagonal attention) and `indicator` (per-token
        text/reference/image/pad role).
        """
        batch_size = len(text_lengths)
        num_image_tokens = grid_h * grid_w
        total_seq_len = cond_len + num_image_tokens

        # Image position ids (t=0, h, w); offset keeps them disjoint from text and reference positions.
        h_idx = torch.arange(grid_h).view(-1, 1).expand(grid_h, grid_w).reshape(-1)
        w_idx = torch.arange(grid_w).view(1, -1).expand(grid_h, grid_w).reshape(-1)
        t_idx = torch.zeros_like(h_idx)
        image_pos = torch.stack([t_idx, h_idx, w_idx], dim=1) + IMAGE_POSITION_OFFSET

        position_ids = torch.zeros(batch_size, total_seq_len, 3, dtype=torch.long)
        segment_ids = torch.full((batch_size, total_seq_len), SEQUENCE_PADDING_INDICATOR, dtype=torch.long)
        indicator = torch.full((batch_size, total_seq_len), SEQUENCE_PADDING_INDICATOR, dtype=torch.long)

        for b, (num_text, grids) in enumerate(zip(text_lengths, reference_grids)):
            num_ref = sum(ref_h * ref_w for ref_h, ref_w in grids)

            # Layout: [pad][text tokens][reference latent tokens][image tokens]
            text_start = cond_len - num_text - num_ref
            ref_start = text_start + num_text

            text_pos = torch.arange(num_text)
            text_pos_3d = torch.stack([text_pos, text_pos, text_pos], dim=1)
            position_ids[b, text_start:ref_start] = text_pos_3d
            position_ids[b, cond_len:] = image_pos

            indicator[b, text_start:ref_start] = LLM_TOKEN_INDICATOR
            indicator[b, cond_len:] = OUTPUT_IMAGE_INDICATOR

            if num_ref:
                # Reference positions continue right after this sample's text positions.
                position_ids[b, ref_start:cond_len] = _reference_position_ids(grids, start_position=num_text)
                indicator[b, ref_start:cond_len] = INPUT_IMAGE_LATENT_INDICATOR

            # Segment id 1 for the whole (text + references + image) sample; padding stays -1.
            segment_ids[b, text_start:] = 1

        return position_ids.to(device), segment_ids.to(device), indicator.to(device)

    @torch.no_grad()
    def __call__(
        self, components: Ideogram46ModularPipeline, state: PipelineState
    ) -> tuple[Ideogram46ModularPipeline, PipelineState]:
        block_state = self.get_block_state(state)

        device = components._execution_device
        pixels_per_token = components.vae_scale_factor * components.patch_size
        grid_h = block_state.height // pixels_per_token
        grid_w = block_state.width // pixels_per_token

        text_features = block_state.text_features
        batch_size = block_state.batch_size * block_state.num_images_per_prompt
        text_lengths = block_state.text_lengths
        # The text features are already left-padded to `cond_len` tokens.
        cond_len = text_features.shape[1]
        reference_grids = [[] for _ in range(batch_size)]
        position_ids, segment_ids, indicator = self._prepare_ids(
            text_lengths, reference_grids, grid_h, grid_w, cond_len, device
        )
        has_padding = min(text_lengths) < cond_len

        # The text features cover the conditioning region only; the image positions after it carry none.
        prompt_embeds = torch.zeros(
            batch_size, cond_len, text_features.shape[-1], dtype=text_features.dtype, device=device
        )
        for b, num_text in enumerate(text_lengths):
            prompt_embeds[b, cond_len - num_text : cond_len] = text_features[b, cond_len - num_text :]

        block_state.prompt_embeds = prompt_embeds
        block_state.position_ids = position_ids
        block_state.segment_ids = segment_ids
        block_state.has_padding = has_padding
        block_state.indicator = indicator

        self.set_block_state(state, block_state)
        return components, state


# auto_docstring
class Ideogram46ImageConditionedPrepareAdditionalInputsStep(ModularPipelineBlocks):
    """
    Step that prepares the additional denoiser inputs of an edit from the packed `[pad][text][reference
    latents][image]` layout: the encoder_hidden_states (text features packed with padding), the packed reference
    latents and the position_ids/segment_ids/indicator. The prompts either share the reference images or have their
    own. Place after prepare_latents.

      Inputs:
          height (`int`):
              The height in pixels of the generated image.
          width (`int`):
              The width in pixels of the generated image.
          text_features (`Tensor`):
              Batch-expanded text features.
          text_lengths (`list`):
              Batch-expanded text-token counts.
          batch_size (`int`):
              Number of prompts, the final batch size of model inputs should be `batch_size * num_images_per_prompt`.
          num_images_per_prompt (`int`, *optional*, defaults to 1):
              The number of images to generate per prompt.
          reference_latents (`list`):
              The normalized latents of the reference images from the reference image encoder, as a list of lists with
              one (1, C, H, W) tensor per image: 1 list shared by every prompt, or one list per prompt.

      Outputs:
          prompt_embeds (`Tensor`):
              Text features for the text positions (B, text_len, dim).
          position_ids (`Tensor`):
              3-axis MRoPE position ids.
          segment_ids (`Tensor`):
              Block-diagonal segment ids.
          has_padding (`bool`):
              Whether the batch has padding.
          indicator (`Tensor`):
              Per-token text/image/pad role.
          reference_hidden_states (`Tensor`):
              Reference latents for the text and reference positions (B, cond_len, ref_dim).
    """

    model_name = "ideogram4_6"

    @property
    def description(self) -> str:
        return (
            "Step that prepares the additional denoiser inputs of an edit from the packed "
            "`[pad][text][reference latents][image]` layout: the encoder_hidden_states (text features packed with "
            "padding), the packed reference latents and the position_ids/segment_ids/indicator. The prompts either "
            "share the reference images or have their own. Place after prepare_latents."
        )

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam.template("height", required=True),
            InputParam.template("width", required=True),
            InputParam(
                name="text_features",
                required=True,
                type_hint=torch.Tensor,
                description="Batch-expanded text features.",
            ),
            InputParam(
                name="text_lengths", required=True, type_hint=list, description="Batch-expanded text-token counts."
            ),
            InputParam(
                name="batch_size",
                required=True,
                type_hint=int,
                description="Number of prompts, the final batch size of model inputs should be `batch_size * num_images_per_prompt`.",
            ),
            InputParam.template("num_images_per_prompt", default=1),
            InputParam(
                name="reference_latents",
                required=True,
                type_hint=list,
                description=(
                    "The normalized latents of the reference images from the reference image encoder, as a list of "
                    "lists with one (1, C, H, W) tensor per image: 1 list shared by every prompt, or one list per "
                    "prompt."
                ),
            ),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [
            OutputParam(
                name="prompt_embeds",
                type_hint=torch.Tensor,
                description="Text features for the text positions (B, text_len, dim).",
            ),
            OutputParam(name="position_ids", type_hint=torch.Tensor, description="3-axis MRoPE position ids."),
            OutputParam(name="segment_ids", type_hint=torch.Tensor, description="Block-diagonal segment ids."),
            OutputParam(name="has_padding", type_hint=bool, description="Whether the batch has padding."),
            OutputParam(name="indicator", type_hint=torch.Tensor, description="Per-token text/image/pad role."),
            OutputParam(
                name="reference_hidden_states",
                type_hint=torch.Tensor,
                kwargs_type="denoiser_input_fields",
                description="Reference latents for the text and reference positions (B, cond_len, ref_dim).",
            ),
        ]

    @staticmethod
    # Copied from diffusers.pipelines.ideogram4_6.pipeline_ideogram4_6.Ideogram46Pipeline._prepare_ids
    def _prepare_ids(
        text_lengths: list[int],
        reference_grids: list[list[tuple[int, int]]],
        grid_h: int,
        grid_w: int,
        cond_len: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build the packed `[left-pad][text][reference latents][image]` layout from the per-prompt text lengths,
        per-prompt reference token grids and the image grid.

        Returns `position_ids` (3-axis MRoPE), `segment_ids` (block-diagonal attention) and `indicator` (per-token
        text/reference/image/pad role).
        """
        batch_size = len(text_lengths)
        num_image_tokens = grid_h * grid_w
        total_seq_len = cond_len + num_image_tokens

        # Image position ids (t=0, h, w); offset keeps them disjoint from text and reference positions.
        h_idx = torch.arange(grid_h).view(-1, 1).expand(grid_h, grid_w).reshape(-1)
        w_idx = torch.arange(grid_w).view(1, -1).expand(grid_h, grid_w).reshape(-1)
        t_idx = torch.zeros_like(h_idx)
        image_pos = torch.stack([t_idx, h_idx, w_idx], dim=1) + IMAGE_POSITION_OFFSET

        position_ids = torch.zeros(batch_size, total_seq_len, 3, dtype=torch.long)
        segment_ids = torch.full((batch_size, total_seq_len), SEQUENCE_PADDING_INDICATOR, dtype=torch.long)
        indicator = torch.full((batch_size, total_seq_len), SEQUENCE_PADDING_INDICATOR, dtype=torch.long)

        for b, (num_text, grids) in enumerate(zip(text_lengths, reference_grids)):
            num_ref = sum(ref_h * ref_w for ref_h, ref_w in grids)

            # Layout: [pad][text tokens][reference latent tokens][image tokens]
            text_start = cond_len - num_text - num_ref
            ref_start = text_start + num_text

            text_pos = torch.arange(num_text)
            text_pos_3d = torch.stack([text_pos, text_pos, text_pos], dim=1)
            position_ids[b, text_start:ref_start] = text_pos_3d
            position_ids[b, cond_len:] = image_pos

            indicator[b, text_start:ref_start] = LLM_TOKEN_INDICATOR
            indicator[b, cond_len:] = OUTPUT_IMAGE_INDICATOR

            if num_ref:
                # Reference positions continue right after this sample's text positions.
                position_ids[b, ref_start:cond_len] = _reference_position_ids(grids, start_position=num_text)
                indicator[b, ref_start:cond_len] = INPUT_IMAGE_LATENT_INDICATOR

            # Segment id 1 for the whole (text + references + image) sample; padding stays -1.
            segment_ids[b, text_start:] = 1

        return position_ids.to(device), segment_ids.to(device), indicator.to(device)

    @torch.no_grad()
    def __call__(
        self, components: Ideogram46ModularPipeline, state: PipelineState
    ) -> tuple[Ideogram46ModularPipeline, PipelineState]:
        block_state = self.get_block_state(state)

        device = components._execution_device
        pixels_per_token = components.vae_scale_factor * components.patch_size
        grid_h = block_state.height // pixels_per_token
        grid_w = block_state.width // pixels_per_token

        text_features = block_state.text_features
        batch_size = block_state.batch_size * block_state.num_images_per_prompt

        # A flat list of tensors, e.g. [(1, C, H, W), (1, C, H, W)], is the deprecated form: it is read as one list.
        latent_lists = block_state.reference_latents
        if all(isinstance(latents, torch.Tensor) for latents in latent_lists):
            deprecate(
                "flat list of reference_latents",
                "0.46.0",
                "Passing `reference_latents` as a flat list of tensors is deprecated and will be removed in version "
                "0.46.0. Pass a list of lists instead, e.g. `[reference_latents]` for a list shared by all prompts.",
                standard_warn=False,
            )
            latent_lists = [latent_lists]

        # Pack each reference's latent grid into tokens; its token grid follows from the latent's shape.
        reference_patch_size = components.reference_patch_size
        reference_tokens, reference_grids = [], []
        for latents in latent_lists:
            packed_latents, grids = [], []
            for z in latents:
                _, ae_channels, latent_h, latent_w = z.shape
                ref_h = latent_h // reference_patch_size
                ref_w = latent_w // reference_patch_size
                z = z.view(1, ae_channels, ref_h, reference_patch_size, ref_w, reference_patch_size)
                # (patch row, patch col, channel) fastest-last, matching the packed output-image latent layout.
                z = z.permute(0, 2, 4, 3, 5, 1).reshape(ref_h * ref_w, ae_channels * reference_patch_size**2)
                packed_latents.append(z)
                grids.append((ref_h, ref_w))
            reference_tokens.append(torch.cat(packed_latents))
            reference_grids.append(grids)

        # One entry per image of the batch: 1 list is shared by every prompt, otherwise there is one list per prompt,
        # repeated for its `num_images_per_prompt` images.
        reference_tokens = repeat_tensor_to_batch_size(
            "reference_latents", reference_tokens, block_state.batch_size, block_state.num_images_per_prompt
        )
        reference_grids = repeat_tensor_to_batch_size(
            "reference_latents", reference_grids, block_state.batch_size, block_state.num_images_per_prompt
        )
        reference_lengths = [tokens.shape[0] for tokens in reference_tokens]

        # Layout: [pad][text][reference latents][image]. The text features are already left-padded, so the
        # conditioning region is the padded text followed by the longest run of reference tokens.
        max_text_tokens = text_features.shape[1]
        cond_len = max_text_tokens + max(reference_lengths)
        position_ids, segment_ids, indicator = self._prepare_ids(
            block_state.text_lengths, reference_grids, grid_h, grid_w, cond_len, device
        )
        has_padding = any(
            n_text + n_ref < cond_len for n_text, n_ref in zip(block_state.text_lengths, reference_lengths)
        )

        # Place the text features and reference latents at their positions in the packed sequence, which is ordered
        # [text][reference latents][image]. `prompt_embeds` covers the [text] positions and `reference_hidden_states`
        # covers the [text][reference latents] positions; neither includes the [image] positions.
        text_seq_len = cond_len - min(reference_lengths)
        prompt_embeds = torch.zeros(
            batch_size, text_seq_len, text_features.shape[-1], dtype=text_features.dtype, device=device
        )
        reference_hidden_states = torch.zeros(
            batch_size, cond_len, reference_tokens[0].shape[-1], dtype=torch.float32, device=device
        )
        for b, (num_text, num_ref) in enumerate(zip(block_state.text_lengths, reference_lengths)):
            text_start = cond_len - num_text - num_ref
            prompt_embeds[b, text_start : text_start + num_text] = text_features[b, max_text_tokens - num_text :]
            reference_hidden_states[b, cond_len - num_ref : cond_len] = reference_tokens[b].to(device)

        block_state.prompt_embeds = prompt_embeds
        block_state.reference_hidden_states = reference_hidden_states
        block_state.position_ids = position_ids
        block_state.segment_ids = segment_ids
        block_state.has_padding = has_padding
        block_state.indicator = indicator

        self.set_block_state(state, block_state)
        return components, state
