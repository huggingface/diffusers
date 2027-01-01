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

from dataclasses import dataclass

import torch

from ..configuration_utils import ConfigMixin, register_to_config
from ..utils import deprecate
from .scheduling_utils import DiscreteSchedulerOutput, SchedulerMixin


@dataclass
class BlockRefinementSchedulerOutput(DiscreteSchedulerOutput):
    """
    Deprecated output class for [`BlockRefinementScheduler`], kept for one release.

    It is now a [`DiscreteSchedulerOutput`] with two deprecated aliases: `transfer_index` for `committed_mask` and
    `editing_transfer_index` for `edited_mask`. The aliases resolve on attribute access only — `BaseOutput.__getitem__`
    and iteration see dataclass fields, so `output["transfer_index"]` will not work.
    """

    @property
    def transfer_index(self) -> torch.BoolTensor:
        deprecate(
            "transfer_index",
            "1.0.0",
            "`transfer_index` is deprecated; use `committed_mask`, which every discrete scheduler now returns.",
        )
        return self.committed_mask

    @property
    def editing_transfer_index(self) -> torch.BoolTensor | None:
        deprecate(
            "editing_transfer_index",
            "1.0.0",
            "`editing_transfer_index` is deprecated; use `edited_mask`, which every discrete scheduler now returns.",
        )
        return self.edited_mask


class BlockRefinementScheduler(SchedulerMixin, ConfigMixin):
    """
    Scheduler for block-wise iterative refinement (commit-by-confidence).

    At each step, the scheduler samples candidate tokens from model logits and commits those with the highest
    confidence. The number of tokens to commit per step is determined by evenly distributing the block length across
    the number of refinement steps.

    Optionally supports editing: after all mask tokens are resolved, tokens can be replaced if the model predicts a
    different token with confidence above a positive `editing_threshold` (`None`, `0.0`, or negative disables editing).

    This scheduler models the absorbing (masked) corruption process. For the uniform process, where every position
    always holds a real token and there is no mask token, use [`UniformRefinementScheduler`].

    Args:
        block_length (`int`, defaults to 32):
            The block size this scheduler is configured for. Pipelines read it as their default block size; the commit
            quota itself is taken from the width of `sample`.
        num_inference_steps (`int`, defaults to 32):
            The number of refinement steps the commit quota is spread across.
    """

    order = 1

    @register_to_config
    def __init__(
        self,
        block_length: int = 32,
        num_inference_steps: int = 32,
    ):
        self.set_timesteps(num_inference_steps)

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
        mask_token_id: int,
        prompt_mask: torch.BoolTensor | None = None,
        threshold: float = 0.95,
        editing_threshold: float | None = None,
        generator: torch.Generator | None = None,
        return_dict: bool = True,
    ) -> BlockRefinementSchedulerOutput | tuple:
        """
        Fill masked positions and optionally edit previously resolved tokens.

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
            mask_token_id (`int`):
                Token ID that marks positions to fill.
            prompt_mask (`torch.BoolTensor` of shape `(block_length,)`, *optional*):
                Positions protected from editing across the batch.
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

        batch_size, block_length = sample.shape
        active_block = sample == mask_token_id
        masks_remaining = active_block.any()

        # --- Mask-filling transfer ---
        committed_mask = torch.zeros_like(sampled_tokens, dtype=torch.bool)
        if masks_remaining:
            # Per-step quota: `block_length` commits spread evenly over the schedule, remainder on the first steps.
            # Integer arithmetic off `step_index`, and clamped so a schedule overrun keeps the final step's quota
            # (matching the previous `_transfer_schedule` lookup).
            quota_step = min(step_index, self.num_inference_steps - 1)
            base, remainder = divmod(block_length, self.num_inference_steps)
            num_to_transfer = base + (1 if quota_step < remainder else 0)

            confidence = torch.where(
                active_block,
                sampled_probs.to(dtype=torch.float32),
                torch.full_like(sampled_probs, -torch.inf, dtype=torch.float32),
            )

            for b in range(batch_size):
                high_conf = confidence[b] > threshold
                if high_conf.sum().item() >= num_to_transfer:
                    committed_mask[b] = high_conf
                else:
                    k = min(num_to_transfer, int(active_block[b].sum().item()))
                    if k > 0:
                        _, idx = torch.topk(confidence[b], k=k)
                        committed_mask[b, idx] = True

        # --- Editing transfer (already-resolved, non-prompt positions) ---
        edited_mask = torch.zeros_like(sampled_tokens, dtype=torch.bool)
        if editing_threshold is not None and editing_threshold > 0.0:
            editable = ~active_block
            if prompt_mask is not None:
                editable = editable & (~prompt_mask.unsqueeze(0))
            editing_conf = torch.where(
                editable,
                sampled_probs.to(dtype=torch.float32),
                torch.full_like(sampled_probs, -torch.inf, dtype=torch.float32),
            )
            edited_mask = (editing_conf > float(editing_threshold)) & (sampled_tokens != sample) & editable

        prev_sample = sample.clone()
        final_transfer = committed_mask | edited_mask
        if final_transfer.any():
            prev_sample[final_transfer] = sampled_tokens[final_transfer]

        pred_logits = model_output if sampling_logits is None else sampling_logits
        if not return_dict:
            return prev_sample, sampled_tokens, sampled_probs, pred_logits, committed_mask, edited_mask
        return BlockRefinementSchedulerOutput(
            prev_sample=prev_sample,
            pred_original_sample=sampled_tokens,
            sampled_probs=sampled_probs,
            pred_logits=pred_logits,
            committed_mask=committed_mask,
            edited_mask=edited_mask,
        )

    def add_noise(
        self,
        original_samples: torch.LongTensor,
        noise_level: float | torch.Tensor,
        *,
        mask_token_id: int,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.LongTensor, torch.BoolTensor]:
        """
        Apply the forward (noising) process: replace each position with `mask_token_id` with probability `noise_level`.

        `noise_level` is the corruption level in `[0, 1]`, so it *is* the expected masking fraction — `1` masks
        everything, `0` masks nothing.

        Args:
            original_samples (`torch.LongTensor` of shape `(batch_size, seq_len)`):
                Clean token IDs.
            noise_level (`float` or `torch.Tensor`):
                Masking probability. A scalar applies to the whole batch; a tensor of shape `(batch_size,)` or
                `(batch_size, 1)` gives a per-example rate.
            mask_token_id (`int`):
                Token used to replace masked positions.
            generator (`torch.Generator`, *optional*):
                RNG for reproducibility.

        Returns:
            `tuple[torch.LongTensor, torch.BoolTensor]`: the noisy tokens and the boolean mask of noised positions.
        """
        if not isinstance(noise_level, torch.Tensor):
            noise_level = torch.full(
                (original_samples.shape[0], 1), float(noise_level), device=original_samples.device, dtype=torch.float32
            )
        else:
            noise_level = noise_level.to(device=original_samples.device, dtype=torch.float32)
            if noise_level.ndim == 1:
                noise_level = noise_level[:, None]

        rand_device = generator.device if generator is not None else original_samples.device
        draw = torch.rand(original_samples.shape, device=rand_device, generator=generator).to(original_samples.device)
        mask = draw < noise_level
        noisy = torch.where(mask, torch.full_like(original_samples, mask_token_id), original_samples)
        return noisy, mask


__all__ = ["BlockRefinementScheduler", "BlockRefinementSchedulerOutput"]
