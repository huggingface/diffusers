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

from typing import Optional

import torch
import torch.nn as nn

from ...utils.torch_utils import maybe_adjust_dtype_for_device


class AnyFlow2CurvatureHead(nn.Module):
    """
    Continuous-horizon triangular-basis output head for AnyFlow 2.0 distilled diffusion models.

    Replaces a transformer's linear output projection with a bank of `num_horizon_basis` linear projections
    parameterized in global raw time. Given a query interval `[t, r]`, the head integrates the triangular basis
    functions against the shifted time measure to return the exact interval-averaged velocity (or point velocity when
    `t == r`).

    Supports all three time conventions used across AnyFlow 2.0 backbones:
    - Unit sigma (`num_train_timesteps=1.0, invert_time=False`): FLUX.1, FLUX.3.
    - Scaled sigma (`num_train_timesteps=1000.0, invert_time=False`): Wan2.1.
    - Inverted unit time (`num_train_timesteps=1.0, invert_time=True`): MiniMax-H3 (`model_time = 1 - sigma`).

    Args:
        base_proj (`nn.Linear`):
            The backbone's original output projection layer. Its weight (and optional bias) are repeated
            `num_horizon_basis` times to initialize `basis_proj`.
        num_horizon_basis (`int`, defaults to `128`):
            Number of triangular basis functions spanning `[0, 1]` in raw time.
        shift (`float`, defaults to `1.0`):
            Timestep shift used by the backbone's flow schedule. Must be strictly positive.
        num_train_timesteps (`float`, defaults to `1.0`):
            Scale dividing `model_time` before converting to raw time (`1000.0` for Wan2.1, `1.0` for FLUX / H3).
        invert_time (`bool`, defaults to `False`):
            Set to `True` for models whose time runs from `0` (noise) to `1` (clean), such as MiniMax-H3.
    """

    def __init__(
        self,
        base_proj: nn.Linear,
        num_horizon_basis: int = 128,
        shift: float = 1.0,
        num_train_timesteps: float = 1.0,
        invert_time: bool = False,
    ):
        super().__init__()
        if num_horizon_basis < 1 or shift <= 0 or num_train_timesteps <= 0:
            raise ValueError(
                "`num_horizon_basis`, `shift`, and `num_train_timesteps` must all be strictly positive, "
                f"got ({num_horizon_basis}, {shift}, {num_train_timesteps})."
            )
        self.num_horizon_basis = int(num_horizon_basis)
        self.shift = float(shift)
        self.num_train_timesteps = float(num_train_timesteps)
        self.invert_time = bool(invert_time)
        self.in_features = base_proj.in_features
        self.out_features = base_proj.out_features

        self.basis_proj = nn.Linear(
            self.in_features,
            self.out_features * self.num_horizon_basis,
            bias=base_proj.bias is not None,
            device=base_proj.weight.device,
            dtype=base_proj.weight.dtype,
        )
        if base_proj.weight.device.type != "meta":
            with torch.no_grad():
                self.basis_proj.weight.copy_(base_proj.weight.detach().repeat(self.num_horizon_basis, 1))
                if base_proj.bias is not None:
                    self.basis_proj.bias.copy_(base_proj.bias.detach().repeat(self.num_horizon_basis))

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        missing_basis = prefix + "basis_proj.weight" not in state_dict
        if missing_basis and prefix + "weight" in state_dict:
            state_dict[prefix + "basis_proj.weight"] = (
                state_dict[prefix + "weight"].detach().repeat(self.num_horizon_basis, 1)
            )
            if self.basis_proj.bias is not None and prefix + "bias" in state_dict:
                state_dict[prefix + "basis_proj.bias"] = (
                    state_dict[prefix + "bias"].detach().repeat(self.num_horizon_basis)
                )
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        for key in (prefix + "weight", prefix + "bias"):
            if key in unexpected_keys:
                unexpected_keys.remove(key)

    def _raw_time(self, model_time: torch.Tensor) -> torch.Tensor:
        compute_dtype = maybe_adjust_dtype_for_device(torch.float64, model_time.device)
        if self.invert_time:
            t = model_time.to(compute_dtype) / self.num_train_timesteps
            return (1.0 - t) / (1.0 + (self.shift - 1.0) * t)
        sigma = model_time.to(compute_dtype) / self.num_train_timesteps
        return sigma / (self.shift - (self.shift - 1.0) * sigma)

    def _coefficients(self, timestep: torch.Tensor, r_timestep: torch.Tensor) -> torch.Tensor:
        shift = self.shift
        count = self.num_horizon_basis
        start, end = torch.broadcast_tensors(1.0 - self._raw_time(timestep), 1.0 - self._raw_time(r_timestep))
        if not torch.compiler.is_compiling():
            eps = 1e-5
            in_range = (
                (start >= -eps) & (start <= 1.0 + eps) & (end >= -eps) & (end <= 1.0 + eps) & (start <= end + eps)
            )
            if not torch.all(in_range):
                raise ValueError("Query intervals must follow descending raw time within [0, 1].")
        start, end = start.clamp(0.0, 1.0), end.clamp(0.0, 1.0)
        if count == 1:
            return torch.ones(*start.shape, 1, device=start.device, dtype=torch.float32)

        centers = torch.linspace(0.0, 1.0, count, device=start.device, dtype=start.dtype)
        spacing = 1.0 / (count - 1)
        point = (1.0 - (start[..., None] - centers).abs() / spacing).clamp_min(0.0)
        k = shift - 1.0

        def integrate_segment(left, right, slope, value_at_left):
            length = (right - left).clamp_min(0.0)
            z_left = 1.0 + k * (1.0 - left)
            z_right = z_left - k * length
            mass = shift * length / (z_left * z_right)
            beta = k * length / z_left
            # Exact weighted mean position within this segment; Taylor series avoids cancellation near beta = 0.
            small = beta.abs() < 1e-3
            safe_beta = torch.where(small, torch.full_like(beta, 0.5), beta)
            fraction = (safe_beta + (1.0 - safe_beta) * torch.log1p(-safe_beta)) / safe_beta.square()
            fraction = torch.where(small, 0.5 + beta / 6.0 + beta.square() / 12.0 + beta.pow(3) / 20.0, fraction)
            return mass * (value_at_left + slope * length * fraction)

        left = torch.maximum(start[..., None], centers - spacing)
        right = torch.minimum(end[..., None], centers)
        rising = integrate_segment(left, right, 1.0 / spacing, 1.0 + (left - centers) / spacing)

        left = torch.maximum(start[..., None], centers)
        right = torch.minimum(end[..., None], centers + spacing)
        falling = integrate_segment(left, right, -1.0 / spacing, 1.0 - (left - centers) / spacing)

        interval = end - start
        z_start = 1.0 + k * (1.0 - start)
        z_end = 1.0 + k * (1.0 - end)
        delta = shift * interval / (z_start * z_end)
        safe_delta = torch.where(delta == 0, torch.ones_like(delta), delta)
        average = (rising + falling) / safe_delta[..., None]
        return torch.where((interval < 1e-6)[..., None], point, average).float()

    def integrate(
        self,
        bases: torch.Tensor,
        timestep: torch.Tensor,
        r_timestep: torch.Tensor,
    ) -> torch.Tensor:
        """
        Contract precomputed basis outputs `[B, N, K, D]` against the interval `[timestep, r_timestep]`.

        Supports both per-batch (`[B]`) timesteps (FLUX.1 / FLUX.3) and per-frame / per-token (`[B, F]` or `[B, N]`)
        timesteps (Wan2.1 / MiniMax-H3).
        """
        if timestep.ndim == 1:
            coeffs = self._coefficients(timestep, r_timestep)
            return torch.einsum("bnkc,bk->bnc", bases.float(), coeffs)

        if timestep.ndim == 2:
            coeffs = self._coefficients(timestep, r_timestep)
            num_tokens = bases.shape[1]
            if num_tokens % coeffs.shape[1] != 0:
                raise ValueError(
                    f"Cannot expand {coeffs.shape[1]} query coefficient groups to {num_tokens} hidden tokens."
                )
            if coeffs.shape[1] != num_tokens:
                coeffs = coeffs.repeat_interleave(num_tokens // coeffs.shape[1], dim=1)
            return torch.einsum("bnkd,bnk->bnd", bases, coeffs.to(bases.dtype)).contiguous()

        raise ValueError(f"Expected 1D or 2D `timestep`, got shape {tuple(timestep.shape)}.")

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: Optional[torch.Tensor] = None,
        r_timestep: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bases = self.basis_proj(hidden_states).unflatten(-1, (self.num_horizon_basis, self.out_features))
        if timestep is None and r_timestep is None:
            return bases
        if timestep is None or r_timestep is None:
            raise ValueError("`timestep` and `r_timestep` must both be provided when integrating in `forward`.")
        return self.integrate(bases, timestep, r_timestep)
