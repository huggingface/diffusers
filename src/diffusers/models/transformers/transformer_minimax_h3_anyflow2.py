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

from typing import Any, Dict, Optional, Tuple, Union

import torch

from ...utils import apply_lora_scale
from .anyflow2_curvature_head import AnyFlow2CurvatureHead
from .transformer_minimax_h3 import MINIMAX_H3_MODALITY_NUM, MiniMaxH3Transformer3DModel, MiniMaxH3TransformerOutput


class MiniMaxH3AnyFlow2Transformer3DModel(MiniMaxH3Transformer3DModel):
    """
    MiniMax-H3 Audio-Video 3D Transformer with AnyFlow 2.0 continuous-horizon curvature output heads for 4-step
    synchronized video-audio generation (T2VA and Ref2VA).

    Inherits all architecture and configuration from [`MiniMaxH3Transformer3DModel`]. Calling
    [`setup_continuous_basis_model`] replaces both `proj_out` (video) and `audio_proj_out` (audio) with
    [`AnyFlow2CurvatureHead`] modules parameterized in MiniMax-H3's inverted unit time (`model_time = 1 - sigma`).
    """

    @classmethod
    def from_config(cls, config, return_unused_kwargs=False, **kwargs):
        config = dict(config)
        num_horizon_basis = config.pop("num_horizon_basis", None)
        video_shift = config.pop("curvature_head_video_shift", 12.0)
        audio_shift = config.pop("curvature_head_audio_shift", 3.0)
        result = super().from_config(config, return_unused_kwargs=return_unused_kwargs, **kwargs)
        model = result[0] if return_unused_kwargs else result
        if num_horizon_basis is not None:
            model.setup_continuous_basis_model(
                num_horizon_basis=num_horizon_basis,
                video_shift=video_shift,
                audio_shift=audio_shift,
            )
        return result

    def setup_continuous_basis_model(
        self,
        num_horizon_basis: int = 128,
        video_shift: float = 12.0,
        audio_shift: float = 3.0,
    ) -> None:
        """
        Replace `self.proj_out` and `self.audio_proj_out` with [`AnyFlow2CurvatureHead`] modules.

        Args:
            num_horizon_basis (`int`, defaults to `128`):
                Number of raw-time triangular basis functions.
            video_shift (`float`, defaults to `12.0`):
                Flow-schedule shift for the video head.
            audio_shift (`float`, defaults to `3.0`):
                Flow-schedule shift for the audio head.
        """
        self.proj_out = AnyFlow2CurvatureHead(
            self.proj_out,
            num_horizon_basis=num_horizon_basis,
            shift=video_shift,
            num_train_timesteps=1.0,
            invert_time=True,
        )
        self.audio_proj_out = AnyFlow2CurvatureHead(
            self.audio_proj_out,
            num_horizon_basis=num_horizon_basis,
            shift=audio_shift,
            num_train_timesteps=1.0,
            invert_time=True,
        )
        self.register_to_config(
            num_horizon_basis=num_horizon_basis,
            curvature_head_video_shift=video_shift,
            curvature_head_audio_shift=audio_shift,
        )

    @apply_lora_scale("attention_kwargs")
    def forward(
        self,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
        r_timestep: Optional[torch.Tensor] = None,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        return_dict: bool = True,
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], MiniMaxH3TransformerOutput]:
        """
        The [`MiniMaxH3AnyFlow2Transformer3DModel`] forward method.

        Accepts the same inputs as [`MiniMaxH3Transformer3DModel.forward`], plus the optional flow-map interval
        endpoint `r_timestep`.
        """
        if position_ids.ndim != 2 or position_ids.shape[-1] != 3:
            raise ValueError(f"`position_ids` must be a `(seq_len, 3)` tensor, got {list(position_ids.shape)}.")
        sequence_length = position_ids.shape[0]
        if token_tags.shape != (sequence_length,) or timestep_indices.shape != (sequence_length,):
            raise ValueError(
                "`token_tags` and `timestep_indices` must both be `(seq_len,)` tensors matching "
                f"`position_ids`, got {list(token_tags.shape)} and {list(timestep_indices.shape)} "
                f"for seq_len={sequence_length}."
            )

        rotary_emb = self.rope(position_ids)

        video_embeds = self.proj_in(hidden_states.to(self.proj_in.weight.dtype))
        audio_embeds = self.audio_proj_in(audio_hidden_states.to(self.audio_proj_in.weight.dtype))
        text_embeds = self.context_embedder(encoder_hidden_states.to(self.context_embedder.weight.dtype))
        text_embeds = self.token_refiner(text_embeds)

        packed = text_embeds.new_zeros((text_embeds.shape[0], sequence_length, text_embeds.shape[-1]))
        packed = packed.index_copy(1, text_indices, text_embeds)
        packed = packed.index_copy(1, video_indices, video_embeds.to(text_embeds.dtype))
        packed = packed.index_copy(1, audio_indices, audio_embeds.to(text_embeds.dtype))

        temb = self.time_proj(timestep)
        temb = self.time_embedder(temb.to(self.time_embedder.linear_1.weight.dtype))
        adaln_indices = timestep_indices * MINIMAX_H3_MODALITY_NUM + token_tags

        for block in self.transformer_blocks:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                packed = self._gradient_checkpointing_func(block, packed, temb, adaln_indices, rotary_emb)
            else:
                packed = block(packed, temb, adaln_indices, rotary_emb)

        head_dtype = (
            self.proj_out.basis_proj.weight.dtype
            if isinstance(self.proj_out, AnyFlow2CurvatureHead)
            else self.proj_out.weight.dtype
        )
        packed = self.norm_out(packed, temb, timestep_indices).to(head_dtype)

        if isinstance(self.proj_out, AnyFlow2CurvatureHead):
            token_timestep = timestep.index_select(0, timestep_indices).unsqueeze(0)
            token_r_timestep = (
                token_timestep if r_timestep is None else r_timestep.index_select(0, timestep_indices).unsqueeze(0)
            )
            video_output = self.proj_out(packed, timestep=token_timestep, r_timestep=token_r_timestep).index_select(
                1, video_indices
            )
            audio_output = self.audio_proj_out(
                packed, timestep=token_timestep, r_timestep=token_r_timestep
            ).index_select(1, audio_indices)
        else:
            video_output = self.proj_out(packed).index_select(1, video_indices)
            audio_output = self.audio_proj_out(packed).index_select(1, audio_indices)

        if not return_dict:
            return (video_output, audio_output)
        return MiniMaxH3TransformerOutput(sample=video_output, audio_sample=audio_output)
