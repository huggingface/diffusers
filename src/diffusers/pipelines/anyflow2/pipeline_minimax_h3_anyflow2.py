# Copyright 2026 The AnyFlow Team, NVIDIA Corp., and The HuggingFace Team. All rights reserved.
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
from typing import Optional

import torch
import torch.nn as nn

from ...modular_pipelines.minimax_h3.before_denoise import (
    MiniMaxH3FL2VAPrepareLatentsStep,
    MiniMaxH3NoKeyframeAnchorsStep,
    MiniMaxH3PrepareConditionLatentsStep,
    MiniMaxH3PrepareLatentsStep,
    MiniMaxH3PrepareLayoutStep,
    MiniMaxH3SetTimestepsStep,
)
from ...modular_pipelines.minimax_h3.decoders import MiniMaxH3AfterDenoiseStep
from ...modular_pipelines.minimax_h3.denoise import (
    MiniMaxH3DenoiseLoopWrapper,
    MiniMaxH3LoopDenoiser,
    MiniMaxH3LoopSchedulerStep,
)
from ...modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import (
    MiniMaxH3AutoBeforeEncodeStep,
    MiniMaxH3AutoDenoiseStep,
    MiniMaxH3AutoTextEncoderStep,
    MiniMaxH3AutoVaeEncoderStep,
    MiniMaxH3Blocks,
    MiniMaxH3CoreDenoiseStep,
    MiniMaxH3DecodeStep,
    MiniMaxH3FL2VACoreDenoiseStep,
)
from ...modular_pipelines.minimax_h3.modular_pipeline import MiniMaxH3ModularPipeline


def _build_row_timestep_pairs(
    video_indices: torch.Tensor,
    audio_indices: torch.Tensor,
    num_condition_video_rows: int,
    num_condition_audio_rows: int,
    num_text_tokens: int,
    video_timestep: float,
    video_r_timestep: float,
    audio_timestep: float,
    audio_r_timestep: float,
    condition_video_timestep: float,
    condition_audio_timestep: float,
):
    sequence_length = int(num_text_tokens + video_indices.numel() + audio_indices.numel())
    row_timesteps = torch.full((sequence_length,), video_timestep, dtype=torch.float32)
    row_r_timesteps = torch.full((sequence_length,), video_r_timestep, dtype=torch.float32)

    if num_condition_video_rows > 0:
        cond_video = video_indices[:num_condition_video_rows]
        row_timesteps[cond_video] = condition_video_timestep
        row_r_timesteps[cond_video] = condition_video_timestep

    if num_condition_audio_rows > 0:
        cond_audio = audio_indices[:num_condition_audio_rows]
        row_timesteps[cond_audio] = condition_audio_timestep
        row_r_timesteps[cond_audio] = condition_audio_timestep
    if audio_indices.numel() > num_condition_audio_rows:
        target_audio = audio_indices[num_condition_audio_rows:]
        row_timesteps[target_audio] = audio_timestep
        row_r_timesteps[target_audio] = audio_r_timestep

    unique_pairs, timestep_indices = torch.unique(
        torch.stack((row_timesteps, row_r_timesteps), dim=-1), sorted=True, return_inverse=True, dim=0
    )
    return unique_pairs[:, 0], unique_pairs[:, 1], timestep_indices


class MiniMaxH3AnyFlow2SetTimestepsStep(MiniMaxH3SetTimestepsStep):
    @torch.no_grad()
    def __call__(self, components, state):
        block_state = self.get_block_state(state)
        device = components._execution_device

        components.scheduler.set_timesteps(block_state.num_inference_steps, device=device)
        components.audio_scheduler.set_timesteps(block_state.num_inference_steps, device=device)

        # Standard FlowMapEulerDiscreteScheduler(invert_sigmas=True, num_train_timesteps=1) stores
        # length-(N+1) ascending sigmas [0, ..., 1] and length-N timesteps.
        video_nodes = components.scheduler.sigmas.to(device=device, dtype=torch.float32)
        audio_nodes = components.audio_scheduler.sigmas.to(device=device, dtype=torch.float32)

        block_state.timesteps = video_nodes[:-1]
        block_state.audio_timesteps = audio_nodes[:-1]
        video_r_timesteps = video_nodes[1:]
        audio_r_timesteps = audio_nodes[1:]
        block_state.row_timestep_plan = [
            tuple(
                tensor.to(device)
                for tensor in _build_row_timestep_pairs(
                    block_state.video_indices,
                    block_state.audio_indices,
                    block_state.num_condition_video_rows,
                    block_state.num_condition_audio_rows,
                    block_state.text_indices.numel(),
                    float(v_t),
                    float(v_r),
                    float(a_t),
                    float(a_r),
                    max(float(v_t), components.keyframe_noise_aug),
                    1.0,
                )
            )
            for v_t, v_r, a_t, a_r in zip(
                block_state.timesteps, video_r_timesteps, block_state.audio_timesteps, audio_r_timesteps
            )
        ]

        self.set_block_state(state, block_state)
        return components, state


class MiniMaxH3AnyFlow2LoopDenoiser(MiniMaxH3LoopDenoiser):
    def __call__(self, components, block_state, i, t):
        transformer = getattr(components, self.transformer_name)
        unique_timesteps, unique_r_timesteps, timestep_indices = block_state.current_row_timestep_plan
        layout_kwargs = {
            name: value
            for name, value in block_state.denoiser_input_fields.items()
            if name in inspect.signature(transformer.forward).parameters
        }
        block_state.noise_pred, block_state.audio_noise_pred = transformer(
            hidden_states=block_state.latents[None],
            audio_hidden_states=block_state.audio_latents[None],
            encoder_hidden_states=block_state.prompt_embeds,
            timestep=unique_timesteps,
            r_timestep=unique_r_timesteps,
            timestep_indices=timestep_indices,
            attention_kwargs=block_state.attention_kwargs,
            return_dict=False,
            **layout_kwargs,
        )
        if block_state.noise_pred.ndim == 4:
            block_state.noise_pred = block_state.noise_pred[:, 0]
        if block_state.audio_noise_pred.ndim == 4:
            block_state.audio_noise_pred = block_state.audio_noise_pred[:, 0]
        return components, block_state


class MiniMaxH3AnyFlow2LoopSchedulerStep(MiniMaxH3LoopSchedulerStep):
    def __call__(self, components, block_state, i, t):
        num_condition_video_rows = block_state.num_condition_video_rows
        num_condition_audio_rows = block_state.num_condition_audio_rows

        video_sample = block_state.latents[num_condition_video_rows:].float()
        video_pred = block_state.noise_pred[0, num_condition_video_rows:].float()
        block_state.latents[num_condition_video_rows:] = components.scheduler.step(
            video_pred,
            block_state.current_video_timestep,
            video_sample,
            r_timestep=block_state.current_video_r_timestep,
            return_dict=False,
        )[0].to(block_state.latents.dtype)

        audio_sample = block_state.audio_latents[num_condition_audio_rows:].float()
        audio_pred = block_state.audio_noise_pred[0, num_condition_audio_rows:].float()
        block_state.audio_latents[num_condition_audio_rows:] = components.audio_scheduler.step(
            audio_pred,
            block_state.current_audio_timestep,
            audio_sample,
            r_timestep=block_state.current_audio_r_timestep,
            return_dict=False,
        )[0].to(block_state.audio_latents.dtype)
        return components, block_state


class MiniMaxH3AnyFlow2DenoiseStep(MiniMaxH3DenoiseLoopWrapper):
    block_classes = [MiniMaxH3AnyFlow2LoopDenoiser, MiniMaxH3AnyFlow2LoopSchedulerStep]
    block_names = ["denoiser", "update"]

    @torch.no_grad()
    def __call__(self, components, state):
        block_state = self.get_block_state(state)
        video_nodes = torch.cat([block_state.timesteps, block_state.timesteps.new_tensor([1.0])])
        audio_nodes = torch.cat([block_state.audio_timesteps, block_state.audio_timesteps.new_tensor([1.0])])
        num_steps = block_state.timesteps.shape[0]

        with self.progress_bar(total=num_steps) as progress_bar:
            for i in range(num_steps):
                v_t, v_r = video_nodes[i], video_nodes[i + 1]
                a_t, a_r = audio_nodes[i], audio_nodes[i + 1]
                block_state.current_video_timestep = v_t
                block_state.current_video_r_timestep = v_r
                block_state.current_audio_timestep = a_t
                block_state.current_audio_r_timestep = a_r
                block_state.current_row_timestep_plan = block_state.row_timestep_plan[i]
                components, block_state = self.loop_step(components, block_state, i=i, t=v_t)
                progress_bar.update()

        self.set_block_state(state, block_state)
        return components, state


class MiniMaxH3AnyFlow2CoreDenoiseStep(MiniMaxH3CoreDenoiseStep):
    block_classes = [
        MiniMaxH3NoKeyframeAnchorsStep,
        MiniMaxH3PrepareLayoutStep,
        MiniMaxH3PrepareLatentsStep,
        MiniMaxH3AnyFlow2SetTimestepsStep,
        MiniMaxH3AnyFlow2DenoiseStep,
        MiniMaxH3AfterDenoiseStep,
    ]


class MiniMaxH3AnyFlow2FL2VACoreDenoiseStep(MiniMaxH3FL2VACoreDenoiseStep):
    block_classes = [
        MiniMaxH3PrepareLayoutStep,
        MiniMaxH3PrepareConditionLatentsStep,
        MiniMaxH3PrepareLatentsStep,
        MiniMaxH3FL2VAPrepareLatentsStep,
        MiniMaxH3AnyFlow2SetTimestepsStep,
        MiniMaxH3AnyFlow2DenoiseStep,
        MiniMaxH3AfterDenoiseStep,
    ]


class MiniMaxH3AnyFlow2AutoDenoiseStep(MiniMaxH3AutoDenoiseStep):
    block_classes = [MiniMaxH3AnyFlow2FL2VACoreDenoiseStep, MiniMaxH3AnyFlow2CoreDenoiseStep]
    block_names = ["fl2va", "t2va"]


class MiniMaxH3AnyFlow2Blocks(MiniMaxH3Blocks):
    """Modular pipeline blocks for 4-step AnyFlow 2.0 MiniMax-H3 T2VA / FL2VA generation."""

    block_classes = [
        MiniMaxH3AutoBeforeEncodeStep,
        MiniMaxH3AutoTextEncoderStep,
        MiniMaxH3AutoVaeEncoderStep,
        MiniMaxH3AnyFlow2AutoDenoiseStep,
        MiniMaxH3DecodeStep,
    ]


class _MiniMaxH3AnyFlow2TransformerAdapter(nn.Module):
    """Bridges the modular pipeline's `layout_kwargs` to [`MiniMaxH3AnyFlow2Transformer3DModel.forward`]."""

    def __init__(self, transformer: nn.Module):
        super().__init__()
        self.transformer = transformer

    @property
    def config(self):
        return self.transformer.config

    @property
    def device(self) -> torch.device:
        return self.transformer.device

    @property
    def dtype(self) -> torch.dtype:
        return self.transformer.dtype

    def forward(
        self,
        hidden_states,
        audio_hidden_states,
        encoder_hidden_states,
        timestep,
        timestep_indices,
        token_tags,
        position_ids,
        video_indices,
        audio_indices,
        text_indices,
        r_timestep=None,
        attention_kwargs=None,
        return_dict=True,
    ):
        return self.transformer(
            hidden_states=hidden_states,
            audio_hidden_states=audio_hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            timestep=timestep,
            timestep_indices=timestep_indices,
            token_tags=token_tags,
            position_ids=position_ids,
            video_indices=video_indices,
            audio_indices=audio_indices,
            text_indices=text_indices,
            r_timestep=r_timestep,
            attention_kwargs=attention_kwargs,
            return_dict=return_dict,
        )


class MiniMaxH3AnyFlow2T2VAPipeline:
    """
    Wrapper around [`MiniMaxH3ModularPipeline`] configured with [`MiniMaxH3AnyFlow2Blocks`] for 4-step synchronized
    text-to-video-and-audio generation with AnyFlow 2.0.

    Use [`FlowMapEulerDiscreteScheduler`] with `invert_sigmas=True, num_train_timesteps=1` for both `scheduler`
    (`shift=12.0, final_step_size_scale=0.5`) and `audio_scheduler` (`shift=3.0, final_step_size_scale=0.5`).
    """

    def __init__(
        self,
        model_name: str,
        transformer: nn.Module,
        scheduler,
        audio_scheduler,
        vae: Optional[nn.Module] = None,
        audio_vae: Optional[nn.Module] = None,
        text_encoder: Optional[nn.Module] = None,
        tokenizer=None,
        processor=None,
        components_manager=None,
    ):
        self.pipeline = MiniMaxH3ModularPipeline(
            blocks=MiniMaxH3AnyFlow2Blocks(),
            pretrained_model_name_or_path=model_name,
            workflow="t2va",
            components_manager=components_manager,
        )
        components = {
            "text_encoder": text_encoder,
            "tokenizer": tokenizer,
            "processor": processor,
            "scheduler": scheduler,
            "audio_scheduler": audio_scheduler,
            "transformer": _MiniMaxH3AnyFlow2TransformerAdapter(transformer),
            "vae": vae,
            "audio_vae": audio_vae,
        }
        self.pipeline.update_components(**{k: v for k, v in components.items() if v is not None})

    def __call__(self, *args, **kwargs):
        return self.pipeline(*args, **kwargs)
