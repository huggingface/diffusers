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

from ..modeling_outputs import Transformer2DModelOutput
from .anyflow2_curvature_head import AnyFlow2CurvatureHead
from .transformer_flux3 import Flux3Transformer2DModel


class Flux3AnyFlow2Transformer2DModel(Flux3Transformer2DModel):
    """
    FLUX.3 Transformer with an AnyFlow 2.0 continuous-horizon curvature output head for few-step flow-map sampling.

    Inherits all architecture and configuration from [`Flux3Transformer2DModel`]. Calling
    [`setup_continuous_basis_model`] replaces `proj_out` with an [`AnyFlow2CurvatureHead`] so a single forward pass can
    read out interval-averaged velocities over `[timestep, r_timestep]`.
    """

    @classmethod
    def from_config(cls, config, return_unused_kwargs=False, **kwargs):
        config = dict(config)
        num_horizon_basis = config.pop("num_horizon_basis", None)
        shift = config.pop("curvature_head_shift", 6.93)
        result = super().from_config(config, return_unused_kwargs=return_unused_kwargs, **kwargs)
        model = result[0] if return_unused_kwargs else result
        if num_horizon_basis is not None:
            model.setup_continuous_basis_model(num_horizon_basis=num_horizon_basis, shift=shift)
        return result

    def setup_continuous_basis_model(
        self,
        num_horizon_basis: int = 128,
        shift: float = 6.93,
    ) -> None:
        """
        Replace `self.proj_out` with an [`AnyFlow2CurvatureHead`] initialized by repeating the base projection weights.

        Args:
            num_horizon_basis (`int`, defaults to `128`):
                Number of raw-time triangular basis functions.
            shift (`float`, defaults to `6.93`):
                Flow-schedule shift matching the FLUX.3 AnyFlow 2.0 distilled LoRA.
        """
        self.proj_out = AnyFlow2CurvatureHead(
            self.proj_out,
            num_horizon_basis=num_horizon_basis,
            shift=shift,
            num_train_timesteps=1.0,
            invert_time=False,
        )
        self.register_to_config(num_horizon_basis=num_horizon_basis, curvature_head_shift=shift)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        timestep: torch.LongTensor = None,
        img_ids: torch.Tensor = None,
        txt_ids: torch.Tensor = None,
        image_cond_hidden_states: Optional[torch.Tensor] = None,
        image_cond_ids: Optional[torch.Tensor] = None,
        target_timestep: Optional[torch.Tensor] = None,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        return_dict: bool = True,
        r_timestep: Optional[torch.Tensor] = None,
    ) -> Union[Tuple[torch.Tensor], Transformer2DModelOutput]:
        """
        The [`Flux3AnyFlow2Transformer2DModel`] forward method.

        Accepts the same inputs as [`Flux3Transformer2DModel.forward`], plus the optional flow-map interval endpoint
        `r_timestep`.
        """
        output = super().forward(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            timestep=timestep,
            img_ids=img_ids,
            txt_ids=txt_ids,
            image_cond_hidden_states=image_cond_hidden_states,
            image_cond_ids=image_cond_ids,
            target_timestep=target_timestep,
            attention_kwargs=attention_kwargs,
            return_dict=False,
        )[0]

        if isinstance(self.proj_out, AnyFlow2CurvatureHead):
            batch = hidden_states.shape[0]
            t = torch.as_tensor(timestep, device=hidden_states.device, dtype=torch.float32).expand(batch)
            end = (
                t if r_timestep is None else torch.as_tensor(r_timestep, device=t.device, dtype=t.dtype).expand(batch)
            )
            output = self.proj_out.integrate(output, t, end)

        if not return_dict:
            return (output,)
        return Transformer2DModelOutput(sample=output)
