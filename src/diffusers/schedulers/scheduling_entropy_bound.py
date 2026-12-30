# Copyright 2026 The HuggingFace Team. All rights reserved.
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

from __future__ import annotations

import torch

from ..configuration_utils import ConfigMixin, register_to_config
from .scheduling_utils import DiscreteSchedulerOutput, SchedulerMixin


class EntropyBoundScheduler(SchedulerMixin, ConfigMixin):
    """
    Entropy bound scheduler for the uniform corruption process.

    At each step the scheduler samples a candidate token per position and accepts the `k` lowest-entropy positions such
    that `sum_i^k entropy_i - max(entropy_1, ..., entropy_k) <= entropy_bound`. The left-hand side upper-bounds the
    joint mutual information between the accepted tokens, so they are approximately independent. Accepted positions
    keep their sampled token; the rest are renoised with uniformly random tokens (there is no mask token).

    Proposed in "Accelerated Sampling from Masked Diffusion Models via Entropy Bounded Unmasking"
    (https://huggingface.co/papers/2505.24857).

    The sampling temperature is annealed from `t_max` on the first step toward `t_min`, matching the released
    checkpoint's sampler (sharper sampling as denoising advances). It is applied to the logits before both the
    candidate sampling and the entropy that drives acceptance.

    Args:
        entropy_bound (`float`, defaults to 0.1):
            Maximum cumulative entropy of the predictions preceding a candidate in ascending entropy order.
        t_max (`float`, defaults to 0.8):
            Sampling temperature on the first denoising step.
        t_min (`float`, defaults to 0.4):
            Lower endpoint of the annealing schedule.
        num_inference_steps (`int`, defaults to 32):
            The maximum number of denoising steps.
    """

    order = 1

    @register_to_config
    def __init__(
        self, entropy_bound: float = 0.1, t_max: float = 0.8, t_min: float = 0.4, num_inference_steps: int = 32
    ):
        # The annealed temperature divides the logits, so it must stay strictly positive across the whole
        # schedule. Since it moves linearly between `t_min` and `t_max`, bounding both ends is what guarantees
        # that -- `t_max > 0` alone would still let a negative `t_min` cross exactly zero mid-schedule, where
        # the division yields `inf` and the entropy becomes `nan`.
        if t_max <= 0.0 or t_min < 0.0:
            raise ValueError(
                f"`t_max` must be > 0 and `t_min` must be >= 0, got t_max={t_max}, t_min={t_min}. The annealed "
                "temperature divides the logits, so it can never reach zero. For greedy sampling use "
                "`DiscreteDDIMScheduler`."
            )
        self.set_timesteps(num_inference_steps)

    def set_timesteps(self, num_inference_steps: int, device: str | torch.device | None = None) -> None:
        if num_inference_steps <= 0:
            raise ValueError(f"`num_inference_steps` must be > 0, got {num_inference_steps}.")
        self.num_inference_steps = num_inference_steps
        self.timesteps = torch.arange(num_inference_steps, device=device)
        fractions = (num_inference_steps - self.timesteps.float()) / num_inference_steps
        self.temperatures = self.config.t_min + (self.config.t_max - self.config.t_min) * fractions

    # Copied from diffusers.schedulers.scheduling_block_refinement.BlockRefinementScheduler._validate_step_index
    def _validate_step_index(self, step_index, allow_overrun=False):
        if isinstance(step_index, torch.Tensor):
            step_index = step_index.item()
        if (
            type(step_index) is not int
            or step_index < 0
            or (not allow_overrun and step_index >= self.num_inference_steps)
        ):
            raise ValueError(f"Invalid `step_index` {step_index} for {self.num_inference_steps} steps.")
        return step_index

    @staticmethod
    # Copied from diffusers.schedulers.scheduling_block_refinement.BlockRefinementScheduler._sample_tokens
    def _sample_tokens(model_output, sampling_logits, generator):
        if sampling_logits is None:
            tokens = model_output.argmax(dim=-1)
        else:
            probs = sampling_logits.flatten(0, 1).float().softmax(dim=-1)
            tokens = torch.multinomial(probs, 1, generator=generator).view(model_output.shape[:-1])
        confidence = model_output.float().softmax(dim=-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
        return tokens, confidence

    def step(
        self,
        model_output: torch.Tensor,
        step_index: int | torch.Tensor,
        sample: torch.LongTensor,
        *,
        sampling_logits: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
        return_dict: bool = True,
    ) -> DiscreteSchedulerOutput | tuple:
        """
        Accept low-entropy predictions and resample the remaining positions.

        Args:
            model_output (`torch.Tensor` of shape `(batch_size, block_length, vocab_size)`):
                Raw model logits used to compute the confidence of each predicted token.
            step_index (`int` or `torch.Tensor`):
                Zero-based index of the current step in the block.
            sample (`torch.LongTensor` of shape `(batch_size, block_length)`):
                Current token IDs.
            sampling_logits (`torch.Tensor`, *optional*):
                Logits used for both sampling and entropy estimation. If omitted, the scheduler applies its temperature
                schedule to `model_output`.
            generator (`torch.Generator`, *optional*):
                Random number generator for reproducible sampling.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`DiscreteSchedulerOutput`] or a tuple.

        Returns:
            [`DiscreteSchedulerOutput`] or `tuple`:
                Use `prev_sample` as the input to the next step. If `return_dict=False`, the first tuple element
                contains the updated token IDs.
        """
        step_index = self._validate_step_index(step_index)
        entropy_bound = float(self.config.entropy_bound)
        scaled_logits = model_output / self.temperatures[step_index] if sampling_logits is None else sampling_logits
        sampled_tokens, sampled_probs = self._sample_tokens(model_output, scaled_logits, generator)

        token_entropy = torch.distributions.Categorical(
            logits=scaled_logits.float()
        ).entropy()  # (batch, block_length)
        sorted_token_entropy, sorted_indices = torch.sort(token_entropy, dim=-1, descending=False)
        cumulative_entropy = torch.cumsum(sorted_token_entropy, dim=-1)

        # `sorted_token_entropy` is the running maximum entropy (ascending order), so the left-hand side bounds the
        # joint mutual information of the accepted tokens.
        sorted_accepted = cumulative_entropy - sorted_token_entropy <= entropy_bound
        accepted_index = torch.scatter(
            input=torch.zeros_like(sorted_accepted), dim=-1, index=sorted_indices, src=sorted_accepted
        )
        # On the final step, commit all predicted tokens so the finished block holds no random noise.
        if step_index == self.num_inference_steps - 1:
            accepted_index = torch.ones_like(accepted_index)

        random_tokens = torch.randint(
            low=0, high=model_output.shape[-1], size=sample.shape, device=sample.device, generator=generator
        )
        prev_sample = torch.where(accepted_index, sampled_tokens, random_tokens)

        if not return_dict:
            return prev_sample, sampled_tokens, sampled_probs, scaled_logits, accepted_index, None
        return DiscreteSchedulerOutput(
            prev_sample=prev_sample,
            pred_original_sample=sampled_tokens,
            sampled_probs=sampled_probs,
            # Self-conditioning wants the distribution the candidates were actually drawn from.
            pred_logits=scaled_logits,
            committed_mask=accepted_index,
        )


__all__ = ["EntropyBoundScheduler"]
