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


class UniformRefinementScheduler(SchedulerMixin, ConfigMixin):
    """
    Commit-by-confidence scheduler for the uniform corruption process.

    Each position holds a real token. The caller tracks committed positions for each canvas and passes them to `step`.
    The scheduler fills undecided positions with uniformly random tokens.

    Args:
        num_inference_steps (`int`, defaults to 32):
            The number of denoising steps the commit quota is spread across.
    """

    order = 1

    @register_to_config
    def __init__(
        self,
        num_inference_steps: int = 32,
    ):
        self.set_timesteps(num_inference_steps)

    # Copied from diffusers.schedulers.scheduling_block_refinement.BlockRefinementScheduler.set_timesteps
    def set_timesteps(self, num_inference_steps: int, device: str | torch.device | None = None) -> None:
        if num_inference_steps <= 0:
            raise ValueError(f"`num_inference_steps` must be > 0, got {num_inference_steps}.")
        self.num_inference_steps = num_inference_steps
        self.timesteps = 1 - torch.arange(num_inference_steps, device=device) / num_inference_steps

    def step(
        self,
        model_output: torch.Tensor,
        step_index: int | torch.Tensor,
        sample: torch.LongTensor,
        *,
        sampling_logits: torch.Tensor | None = None,
        committed: torch.BoolTensor | None = None,
        threshold: float = 0.95,
        editing_threshold: float | None = None,
        generator: torch.Generator | None = None,
        return_dict: bool = True,
    ) -> DiscreteSchedulerOutput | tuple:
        """
        Commit confident predictions and fill undecided positions with uniformly random tokens.

        Args:
            model_output (`torch.Tensor` of shape `(batch_size, block_length, vocab_size)`):
                Raw model logits used to compute the confidence of each predicted token.
            step_index (`int` or `torch.Tensor`):
                Zero-based index of the current step in the block.
            sample (`torch.LongTensor` of shape `(batch_size, block_length)`):
                Current token IDs.
            sampling_logits (`torch.Tensor`, *optional*):
                Logits used to sample candidate tokens. If omitted, the scheduler selects the most likely token at each
                position.
            committed (`torch.BoolTensor` of shape `(batch_size, block_length)`, *optional*):
                Positions committed in earlier steps of this canvas. Start with an all-false mask and update it after
                each step with `committed |= output.committed_mask`.
            threshold (`float`, *optional*, defaults to 0.95):
                Commit predictions above this confidence even when the step quota is met.
            editing_threshold (`float`, *optional*):
                Replace a resolved token if a different prediction exceeds this confidence. Omit this argument or pass
                a nonpositive value to disable editing.
            generator (`torch.Generator`, *optional*):
                Random number generator for reproducible sampling.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`DiscreteSchedulerOutput`] or a tuple.

        Returns:
            [`DiscreteSchedulerOutput`] or `tuple`:
                Use `prev_sample` as the input to the next step. If `return_dict=False`, the first tuple element
                contains the updated token IDs.
        """
        if isinstance(step_index, torch.Tensor):
            step_index = step_index.item()
        if threshold < 0.0:
            raise ValueError(f"`threshold` must be >= 0 (use > 1 to commit on quota alone), got {threshold}.")
        if sampling_logits is None:
            sampled_tokens = model_output.argmax(dim=-1)
        else:
            probs = sampling_logits.flatten(0, 1).float().softmax(dim=-1)
            rand_device = generator.device if generator is not None else probs.device
            sampled_tokens = (
                torch.multinomial(probs.to(rand_device), 1, generator=generator)
                .to(probs.device)
                .view(model_output.shape[:-1])
            )
        sampled_probs = model_output.float().softmax(dim=-1).gather(-1, sampled_tokens.unsqueeze(-1)).squeeze(-1)

        block_length = sample.shape[1]
        if committed is None:
            committed = torch.zeros_like(sample, dtype=torch.bool)
        elif committed.shape != sample.shape:
            raise ValueError("`committed` must have the same shape as `sample`.")
        confidence = sampled_probs.to(dtype=torch.float32)

        # Cumulative quota: spread the block evenly across the steps and commit whatever is still owed. Integer
        # arithmetic off `step_index`, so the boundary is exact for any `(block_length, num_inference_steps)`.
        steps_done = step_index + 1
        target = (steps_done * block_length + self.num_inference_steps - 1) // self.num_inference_steps
        needed = (target - committed.sum(dim=-1)).clamp(min=0)

        masked_confidence = confidence.masked_fill(committed, float("-inf"))
        ranks = masked_confidence.argsort(dim=-1, descending=True).argsort(dim=-1)
        committed_mask = ~committed & ((ranks < needed[:, None]) | (confidence > threshold))

        edited_mask = torch.zeros_like(committed_mask)
        if editing_threshold is not None and editing_threshold > 0.0:
            edited_mask = committed & (sampled_tokens != sample) & (confidence > float(editing_threshold))

        prev_sample = torch.where(committed_mask | edited_mask, sampled_tokens, sample)

        rand_device = generator.device if generator is not None else sample.device
        random_tokens = torch.randint(
            low=0, high=model_output.shape[-1], size=sample.shape, device=rand_device, generator=generator
        ).to(sample.device)
        prev_sample = torch.where(committed | committed_mask, prev_sample, random_tokens)

        pred_logits = model_output if sampling_logits is None else sampling_logits
        if not return_dict:
            return prev_sample, sampled_tokens, sampled_probs, pred_logits, committed_mask, edited_mask
        return DiscreteSchedulerOutput(
            prev_sample=prev_sample,
            pred_original_sample=sampled_tokens,
            sampled_probs=sampled_probs,
            pred_logits=pred_logits,
            committed_mask=committed_mask,
            edited_mask=edited_mask,
        )


__all__ = ["UniformRefinementScheduler"]
