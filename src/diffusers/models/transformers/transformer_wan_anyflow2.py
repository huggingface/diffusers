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

from typing import Any, Dict, Optional, Union

import torch

from ...utils import apply_lora_scale
from ..modeling_outputs import Transformer2DModelOutput
from .anyflow2_curvature_head import AnyFlow2CurvatureHead
from .transformer_wan import WanTransformer3DModel


class WanAnyFlow2Transformer3DModel(WanTransformer3DModel):
    """
    Wan2.1 3D Transformer with an AnyFlow 2.0 continuous-horizon curvature output head for 4-step flow-map video
    generation.

    Inherits all architecture and configuration from [`WanTransformer3DModel`]. Calling
    [`setup_continuous_basis_model`] replaces `proj_out` with an [`AnyFlow2CurvatureHead`] parameterized in Wan's
    `[0, num_train_timesteps]` time scale.
    """

    @classmethod
    def from_config(cls, config, return_unused_kwargs=False, **kwargs):
        config = dict(config)
        num_horizon_basis = config.pop("num_horizon_basis", None)
        shift = config.pop("curvature_head_shift", 10.0)
        num_train_timesteps = config.pop("curvature_head_num_train_timesteps", 1000)
        result = super().from_config(config, return_unused_kwargs=return_unused_kwargs, **kwargs)
        model = result[0] if return_unused_kwargs else result
        if num_horizon_basis is not None:
            model.setup_continuous_basis_model(
                num_horizon_basis=num_horizon_basis,
                shift=shift,
                num_train_timesteps=num_train_timesteps,
            )
        return result

    def setup_continuous_basis_model(
        self,
        num_horizon_basis: int = 128,
        shift: float = 10.0,
        num_train_timesteps: int = 1000,
    ) -> None:
        """
        Replace `self.proj_out` with an [`AnyFlow2CurvatureHead`] initialized by repeating the base projection weights.

        Args:
            num_horizon_basis (`int`, defaults to `128`):
                Number of raw-time triangular basis functions.
            shift (`float`, defaults to `10.0`):
                Flow-schedule shift matching the Wan2.1 AnyFlow 2.0 distilled LoRA.
            num_train_timesteps (`int`, defaults to `1000`):
                Timestep scaling factor for Wan's model time.
        """
        self.proj_out = AnyFlow2CurvatureHead(
            self.proj_out,
            num_horizon_basis=num_horizon_basis,
            shift=shift,
            num_train_timesteps=float(num_train_timesteps),
            invert_time=False,
        )
        self.register_to_config(
            num_horizon_basis=num_horizon_basis,
            curvature_head_shift=shift,
            curvature_head_num_train_timesteps=num_train_timesteps,
        )

    @apply_lora_scale("attention_kwargs")
    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.LongTensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: Optional[torch.Tensor] = None,
        return_dict: bool = True,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        r_timestep: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        The [`WanAnyFlow2Transformer3DModel`] forward method.

        Accepts the same inputs as [`WanTransformer3DModel.forward`], plus the optional flow-map interval endpoint
        `r_timestep`.
        """
        batch_size, _num_channels, num_frames, height, width = hidden_states.shape
        p_t, p_h, p_w = self.config.patch_size
        post_patch_num_frames = num_frames // p_t
        post_patch_height = height // p_h
        post_patch_width = width // p_w

        rotary_emb = self.rope(hidden_states)

        hidden_states = self.patch_embedding(hidden_states)
        hidden_states = hidden_states.flatten(2).transpose(1, 2).contiguous()
        sequence_length = hidden_states.shape[1]

        ts_seq_len = timestep.shape[1] if timestep.ndim == 2 else None
        flat_timestep = timestep.flatten() if timestep.ndim == 2 else timestep

        temb, timestep_proj, encoder_hidden_states, encoder_hidden_states_image = self.condition_embedder(
            flat_timestep,
            encoder_hidden_states,
            encoder_hidden_states_image,
            timestep_seq_len=ts_seq_len,
        )
        if ts_seq_len is not None:
            if ts_seq_len != sequence_length:
                if sequence_length % ts_seq_len != 0:
                    raise ValueError(
                        f"Cannot expand {ts_seq_len} timestep embeddings to {sequence_length} hidden tokens."
                    )
                repeat = sequence_length // ts_seq_len
                temb = temb.repeat_interleave(repeat, dim=1)
                timestep_proj = timestep_proj.repeat_interleave(repeat, dim=1)
            timestep_proj = timestep_proj.unflatten(2, (6, -1))
        else:
            timestep_proj = timestep_proj.unflatten(1, (6, -1))

        if encoder_hidden_states_image is not None:
            encoder_hidden_states = torch.concat([encoder_hidden_states_image, encoder_hidden_states], dim=1)

        if torch.is_grad_enabled() and self.gradient_checkpointing:
            for block in self.blocks:
                hidden_states = self._gradient_checkpointing_func(
                    block, hidden_states, encoder_hidden_states, timestep_proj, rotary_emb
                )
        else:
            for block in self.blocks:
                hidden_states = block(hidden_states, encoder_hidden_states, timestep_proj, rotary_emb)

        if temb.ndim == 3:
            shift, scale = (self.scale_shift_table.unsqueeze(0).to(temb.device) + temb.unsqueeze(2)).chunk(2, dim=2)
            shift = shift.squeeze(2)
            scale = scale.squeeze(2)
        else:
            shift, scale = (self.scale_shift_table.to(temb.device) + temb.unsqueeze(1)).chunk(2, dim=1)

        shift = shift.to(hidden_states.device)
        scale = scale.to(hidden_states.device)

        hidden_states = (self.norm_out(hidden_states.float()) * (1 + scale) + shift).type_as(hidden_states)
        if isinstance(self.proj_out, AnyFlow2CurvatureHead):
            t_in = timestep if timestep.ndim == 2 else timestep[:, None]
            if r_timestep is None:
                r_in = t_in
            else:
                r_in = r_timestep if r_timestep.ndim == 2 else r_timestep[:, None]
            hidden_states = self.proj_out(hidden_states, timestep=t_in, r_timestep=r_in)
        else:
            hidden_states = self.proj_out(hidden_states)

        hidden_states = hidden_states.reshape(
            batch_size, post_patch_num_frames, post_patch_height, post_patch_width, p_t, p_h, p_w, -1
        )
        hidden_states = hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6)
        output = hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3).contiguous()

        if not return_dict:
            return (output,)
        return Transformer2DModelOutput(sample=output)
