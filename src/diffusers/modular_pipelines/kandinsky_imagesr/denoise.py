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

from ...models import KandinskyImageSRTransformer3DModel
from ...schedulers import FlowMatchEulerDiscreteScheduler
from ...utils import logging
from ..modular_pipeline import ModularPipelineBlocks, PipelineState
from ..modular_pipeline_utils import ComponentSpec, InputParam, OutputParam
from .modular_pipeline import KandinskyImageSRFlashModularPipeline, KandinskyImageSRModularPipeline


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name

# Flow timesteps calibrated for creativity levels 0 to 8 at each upscale factor. Level 4 is the default.
CREATIVITY_TIMESTEPS = {
    1: (0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118),
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}


class KandinskyImageSRDenoiseStep(ModularPipelineBlocks):
    model_name = "kandinsky-imagesr"

    @property
    def description(self) -> str:
        return "Denoise step that corrects each latent with a single flow step from timestep `t` to 0."

    @property
    def expected_components(self) -> list[ComponentSpec]:
        return [
            ComponentSpec("transformer", KandinskyImageSRTransformer3DModel),
            ComponentSpec("scheduler", FlowMatchEulerDiscreteScheduler),
        ]

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam(
                "image_latents",
                required=True,
                type_hint=list[torch.Tensor],
                description="Scaled VAE latents from the encoder, one tensor per image.",
            ),
            InputParam(
                "upscale_factor",
                type_hint=int,
                default=4,
                description="Output scale: `1` enhances the image at its original resolution, `2` and `4` upscale it.",
            ),
            InputParam(
                "creativity",
                type_hint=int,
                default=4,
                description="Calibrated strength level from `0` to `8`. Lower levels preserve fine text and details, "
                "higher levels synthesize more texture.",
            ),
            InputParam(
                "one_step_t",
                type_hint=float,
                description="Raw flow timestep in `(0, 1)` that replaces the `creativity` preset. Must be one of "
                "`transformer.config.baked_timesteps`.",
            ),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [
            OutputParam.template(
                "latents",
                type_hint=list[torch.Tensor],
                description="Corrected latents in the layout of `image_latents`.",
            )
        ]

    @staticmethod
    def check_inputs(components, block_state):
        if block_state.upscale_factor not in (1, 2, 4):
            raise ValueError(f"`upscale_factor` must be 1, 2 or 4 but is {block_state.upscale_factor}.")
        if type(block_state.creativity) is not int or not 0 <= block_state.creativity <= 8:
            raise ValueError(f"`creativity` must be an integer from 0 to 8 but is {block_state.creativity!r}.")
        baked_timesteps = components.transformer.config.baked_timesteps
        if block_state.one_step_t is not None and not any(
            abs(block_state.one_step_t - value) <= 1e-6 for value in baked_timesteps
        ):
            raise ValueError(
                f"`one_step_t` must be one of the timesteps the transformer supports, {list(baked_timesteps)}, but is"
                f" {block_state.one_step_t}."
            )

    @torch.no_grad()
    def __call__(self, components: KandinskyImageSRModularPipeline, state: PipelineState) -> PipelineState:
        block_state = self.get_block_state(state)
        self.check_inputs(components, block_state)

        one_step_t = block_state.one_step_t
        if one_step_t is None:
            one_step_t = CREATIVITY_TIMESTEPS[block_state.upscale_factor][block_state.creativity]
        device = components._execution_device

        block_state.latents = []
        for tile_latents in block_state.image_latents:
            corrected = []
            for lq_latent in tile_latents.split(1):
                # The scheduler's step index advances with every step, so each tile starts a fresh one-step schedule.
                components.scheduler.set_timesteps(sigmas=[one_step_t], device=device)
                timestep = components.scheduler.timesteps[0]
                # The transformer works on `(batch, frames, height, width, channels)` latents
                hidden_states = lq_latent.permute(0, 2, 3, 1).unsqueeze(1).to(components.transformer.dtype)
                velocity = components.transformer(
                    hidden_states=hidden_states, timestep=timestep.expand(1), return_dict=False
                )[0]
                velocity = velocity.squeeze(1).permute(0, 3, 1, 2).float()
                corrected.append(components.scheduler.step(velocity, timestep, lq_latent, return_dict=False)[0])
            block_state.latents.append(torch.cat(corrected))

        self.set_block_state(state, block_state)
        return components, state


class KandinskyImageSRFlashDenoiseStep(KandinskyImageSRDenoiseStep):
    model_name = "kandinsky-imagesr-flash"

    @torch.no_grad()
    def __call__(self, components: KandinskyImageSRFlashModularPipeline, state: PipelineState) -> PipelineState:
        dtype = components.transformer.dtype
        with torch.autocast(
            components._execution_device.type, dtype=dtype, enabled=dtype in (torch.float16, torch.bfloat16)
        ):
            return super().__call__(components, state)
