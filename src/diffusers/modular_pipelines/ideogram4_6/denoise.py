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


import inspect

import torch

from ...models.transformers.transformer_ideogram4_6 import Ideogram46Transformer2DModel
from ...schedulers import FlowMatchEulerDiscreteScheduler
from ...utils import logging
from ..modular_pipeline import (
    BlockState,
    LoopSequentialPipelineBlocks,
    ModularPipelineBlocks,
    PipelineState,
)
from ..modular_pipeline_utils import ComponentSpec, InputParam, OutputParam
from .modular_pipeline import Ideogram46ModularPipeline


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


class Ideogram46LoopBeforeDenoiser(ModularPipelineBlocks):
    model_name = "ideogram4_6"

    @property
    def description(self) -> str:
        return (
            "Within the denoising loop: build the packed input `[conditioning-padding][image latents]` and the "
            "model timestep. Compose into the `sub_blocks` of `Ideogram46DenoiseLoopWrapper`."
        )

    @property
    def expected_components(self) -> list[ComponentSpec]:
        return [ComponentSpec("scheduler", FlowMatchEulerDiscreteScheduler)]

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam(name="latents", required=True, type_hint=torch.Tensor, description="Packed image latents."),
            InputParam(name="position_ids", required=True, type_hint=torch.Tensor, description="Position ids."),
            InputParam(name="batch_size", required=True, type_hint=int, description="Effective batch size."),
        ]

    @torch.no_grad()
    def __call__(
        self, components: Ideogram46ModularPipeline, block_state: BlockState, i: int, t: torch.Tensor
    ) -> tuple[Ideogram46ModularPipeline, BlockState]:
        # The packed sequence is [conditioning-padding][image latents]; the conditioning (text + reference)
        # region length = total - image tokens.
        cond_len = block_state.position_ids.shape[1] - block_state.latents.shape[1]
        cond_z_padding = torch.zeros(
            block_state.latents.shape[0],
            cond_len,
            block_state.latents.shape[-1],
            dtype=block_state.latents.dtype,
            device=block_state.latents.device,
        )
        block_state.packed_latents = torch.cat([cond_z_padding, block_state.latents], dim=1)
        block_state.cond_len = cond_len

        # Map sigma-domain timestep to model time t in [0, 1] (0 = noise, 1 = clean data).
        num_train_timesteps = components.scheduler.config.num_train_timesteps
        t_model = 1.0 - (t.float() / num_train_timesteps)
        block_state.t_model = t_model.expand(block_state.batch_size)
        return components, block_state


class Ideogram46LoopDenoiser(ModularPipelineBlocks):
    model_name = "ideogram4_6"

    @property
    def description(self) -> str:
        return (
            "Within the denoising loop: run the `transformer` on the full packed sequence (one pass per step, no "
            "classifier-free guidance). Compose into `Ideogram46DenoiseLoopWrapper`."
        )

    @property
    def expected_components(self) -> list[ComponentSpec]:
        return [ComponentSpec("transformer", Ideogram46Transformer2DModel)]

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam(
                name="prompt_embeds",
                required=True,
                type_hint=torch.Tensor,
                description="Packed encoder_hidden_states.",
            ),
            InputParam(
                name="position_ids",
                required=True,
                type_hint=torch.Tensor,
                description="3-axis MRoPE position ids.",
            ),
            InputParam(
                name="segment_ids",
                required=True,
                type_hint=torch.Tensor,
                description="Block-diagonal segment ids.",
            ),
            InputParam(
                name="has_padding",
                required=True,
                type_hint=bool,
                description="Whether the batch has padding.",
            ),
            InputParam(
                name="indicator",
                required=True,
                type_hint=torch.Tensor,
                description="Per-token text/image/pad role.",
            ),
            InputParam(name="latents", required=True, type_hint=torch.Tensor, description="Packed image latents."),
            InputParam.template("attention_kwargs"),
            InputParam.template("denoiser_input_fields"),
        ]

    @torch.no_grad()
    def __call__(
        self, components: Ideogram46ModularPipeline, block_state: BlockState, i: int, t: torch.Tensor
    ) -> tuple[Ideogram46ModularPipeline, BlockState]:
        transformer = components.transformer

        # Tagged fields that match the forward signature go straight to the transformer (`reference_hidden_states`
        # for edits).
        transformer_args = set(inspect.signature(transformer.forward).parameters.keys())
        transformer_kwargs = {
            k: v.to(transformer.dtype) if torch.is_tensor(v) and v.is_floating_point() else v
            for k, v in block_state.denoiser_input_fields.items()
            if k in transformer_args
        }

        # Prompts of different lengths are left-padded to a common length. The attention only needs a mask to keep
        # that padding apart from the real tokens, so without padding it runs unmasked.
        segment_ids = block_state.segment_ids if block_state.has_padding else None

        # The transformer operates on the full packed sequence; the velocity is the image-token region.
        model_out = transformer(
            hidden_states=block_state.packed_latents.to(transformer.dtype),
            timestep=block_state.t_model.to(transformer.dtype),
            encoder_hidden_states=block_state.prompt_embeds.to(transformer.dtype),
            position_ids=block_state.position_ids,
            segment_ids=segment_ids,
            indicator=block_state.indicator,
            attention_kwargs=block_state.attention_kwargs,
            return_dict=False,
            **transformer_kwargs,
        )[0]
        v = model_out[:, block_state.cond_len :].to(torch.float32)
        # The scheduler integrates `-v` (Ideogram predicts velocity v = x0 - noise).
        block_state.noise_pred = -v
        return components, block_state


# Copied from diffusers.modular_pipelines.ideogram4.denoise.Ideogram4LoopAfterDenoiser with Ideogram4->Ideogram46, ideogram4->ideogram4_6
class Ideogram46LoopAfterDenoiser(ModularPipelineBlocks):
    model_name = "ideogram4_6"

    @property
    def description(self) -> str:
        return "Within the denoising loop: scheduler step. Compose into `Ideogram46DenoiseLoopWrapper`."

    @property
    def expected_components(self) -> list[ComponentSpec]:
        return [ComponentSpec("scheduler", FlowMatchEulerDiscreteScheduler)]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [OutputParam(name="latents", type_hint=torch.Tensor, description="The denoised latents.")]

    @torch.no_grad()
    def __call__(
        self, components: Ideogram46ModularPipeline, block_state: BlockState, i: int, t: torch.Tensor
    ) -> tuple[Ideogram46ModularPipeline, BlockState]:
        block_state.latents = components.scheduler.step(
            block_state.noise_pred, t, block_state.latents, return_dict=False
        )[0]
        return components, block_state


# auto_docstring
class Ideogram46DenoiseStep(LoopSequentialPipelineBlocks):
    """
    Denoising loop that iteratively denoises the packed image latents over `timesteps`, with one transformer pass per
    step (no classifier-free guidance).

      Components:
          - scheduler (`FlowMatchEulerDiscreteScheduler`)
          - transformer (`Ideogram46Transformer2DModel`)

      Inputs:
          timesteps (`Tensor`):
              Denoising timesteps from set_timesteps.
          num_inference_steps (`int`, *optional*, defaults to 12):
              The number of denoising steps.
          latents (`Tensor`):
              Packed image latents.
          position_ids (`Tensor`):
              Position ids.
          batch_size (`int`):
              Effective batch size.
          prompt_embeds (`Tensor`):
              Packed encoder_hidden_states.
          position_ids (`Tensor`):
              3-axis MRoPE position ids.
          segment_ids (`Tensor`):
              Block-diagonal segment ids.
          has_padding (`bool`):
              Whether the batch has padding.
          indicator (`Tensor`):
              Per-token text/image/pad role.
          attention_kwargs (`dict`, *optional*):
              Additional kwargs for attention processors.
          **denoiser_input_fields (`None`, *optional*):
              conditional model inputs for the denoiser: e.g. prompt_embeds, negative_prompt_embeds, etc.

      Outputs:
          latents (`Tensor`):
              The denoised latents.
    """

    model_name = "ideogram4_6"
    block_classes = [Ideogram46LoopBeforeDenoiser, Ideogram46LoopDenoiser, Ideogram46LoopAfterDenoiser]
    block_names = ["before_denoiser", "denoiser", "after_denoiser"]

    @property
    def description(self) -> str:
        return (
            "Denoising loop that iteratively denoises the packed image latents over `timesteps`, with one "
            "transformer pass per step (no classifier-free guidance)."
        )

    @property
    def loop_expected_components(self) -> list[ComponentSpec]:
        return [ComponentSpec("scheduler", FlowMatchEulerDiscreteScheduler)]

    @property
    def loop_inputs(self) -> list[InputParam]:
        return [
            InputParam(
                name="timesteps",
                required=True,
                type_hint=torch.Tensor,
                description="Denoising timesteps from set_timesteps.",
            ),
            InputParam.template("num_inference_steps", default=12),
        ]

    @torch.no_grad()
    def __call__(
        self, components: Ideogram46ModularPipeline, state: PipelineState
    ) -> tuple[Ideogram46ModularPipeline, PipelineState]:
        block_state = self.get_block_state(state)

        with self.progress_bar(total=block_state.num_inference_steps) as progress_bar:
            for i, t in enumerate(block_state.timesteps):
                components, block_state = self.loop_step(components, block_state, i=i, t=t)
                progress_bar.update()

        self.set_block_state(state, block_state)
        return components, state


# auto_docstring
# Copied from diffusers.modular_pipelines.ideogram4.denoise.Ideogram4AfterDenoiseStep with Ideogram4->Ideogram46, ideogram4->ideogram4_6
class Ideogram46AfterDenoiseStep(ModularPipelineBlocks):
    """
    Step that runs after the denoising loop: unpatchifies the packed image latents (B, num_image_tokens, ae_channels *
    patch ** 2) into a (B, ae_channels, H, W) latent for the decoder.

      Inputs:
          height (`int`):
              The height in pixels of the generated image.
          width (`int`):
              The width in pixels of the generated image.
          latents (`Tensor`):
              The denoised packed image latents (B, num_image_tokens, latent_dim).

      Outputs:
          latents (`Tensor`):
              Unpatchified latents (B, ae_channels, H, W) ready for the VAE decoder.
    """

    model_name = "ideogram4_6"

    @property
    def description(self) -> str:
        return (
            "Step that runs after the denoising loop: unpatchifies the packed image latents "
            "(B, num_image_tokens, ae_channels * patch ** 2) into a (B, ae_channels, H, W) latent for the decoder."
        )

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam.template("height", required=True),
            InputParam.template("width", required=True),
            InputParam(
                name="latents",
                required=True,
                type_hint=torch.Tensor,
                description="The denoised packed image latents (B, num_image_tokens, latent_dim).",
            ),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [
            OutputParam(
                name="latents",
                type_hint=torch.Tensor,
                description="Unpatchified latents (B, ae_channels, H, W) ready for the VAE decoder.",
            )
        ]

    @torch.no_grad()
    def __call__(
        self, components: Ideogram46ModularPipeline, state: PipelineState
    ) -> tuple[Ideogram46ModularPipeline, PipelineState]:
        block_state = self.get_block_state(state)

        z = block_state.latents
        patch = components.patch_size
        grid_h = block_state.height // (components.vae_scale_factor * patch)
        grid_w = block_state.width // (components.vae_scale_factor * patch)

        ae_channels = z.shape[-1] // (patch * patch)
        z = z.view(z.shape[0], grid_h, grid_w, patch, patch, ae_channels)
        z = z.permute(0, 5, 1, 3, 2, 4).contiguous()
        z = z.view(z.shape[0], ae_channels, grid_h * patch, grid_w * patch)

        block_state.latents = z

        self.set_block_state(state, block_state)
        return components, state
