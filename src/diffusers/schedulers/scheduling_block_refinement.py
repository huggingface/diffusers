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

    def set_timesteps(self, num_inference_steps: int, device: str | torch.device | None = None, **kwargs) -> None:
        if kwargs.pop("block_length", None) is not None:
            deprecate(
                "block_length",
                "1.0.0",
                "Passing `block_length` to `set_timesteps` is deprecated and has no effect: the commit quota is now "
                "taken from the width of `sample` on each `step`.",
            )
        if kwargs:
            raise TypeError(f"Unexpected keyword arguments: {sorted(kwargs)}.")
        if num_inference_steps <= 0:
            raise ValueError(f"`num_inference_steps` must be > 0, got {num_inference_steps}.")
        self.num_inference_steps = num_inference_steps
        self.timesteps = torch.arange(num_inference_steps, device=device)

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
    def _sample_tokens(model_output, sampling_logits, generator):
        if sampling_logits is None:
            tokens = model_output.argmax(dim=-1)
        else:
            probs = sampling_logits.flatten(0, 1).float().softmax(dim=-1)
            tokens = torch.multinomial(probs, 1, generator=generator).view(model_output.shape[:-1])
        confidence = model_output.float().softmax(dim=-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
        return tokens, confidence

    def get_num_transfer_tokens(self, block_length: int, num_inference_steps: int) -> torch.LongTensor:
        """
        Evenly distribute `block_length` token commits across `num_inference_steps` steps.

        Deprecated: the per-step quota is now computed inline in [`~BlockRefinementScheduler.step`] from `step_index`,
        so there is no schedule tensor to build.
        """
        deprecate(
            "get_num_transfer_tokens",
            "1.0.0",
            "`get_num_transfer_tokens` is deprecated; the per-step commit quota is computed inline in `step`.",
        )
        if num_inference_steps <= 0:
            return torch.zeros((0,), dtype=torch.long)
        base = block_length // num_inference_steps
        remainder = block_length % num_inference_steps
        out = torch.full((num_inference_steps,), base, dtype=torch.long)
        out[:remainder] += 1
        return out

    def _edited_mask(
        self,
        sampled_tokens: torch.LongTensor,
        sampled_probs: torch.Tensor,
        sample: torch.LongTensor,
        resolved: torch.BoolTensor,
        editing_threshold: float | None,
        prompt_mask: torch.BoolTensor | None,
    ) -> torch.BoolTensor:
        """Positions that overwrite an already-resolved token with a different, confident prediction."""
        edited = torch.zeros_like(sampled_tokens, dtype=torch.bool)
        if editing_threshold is None or editing_threshold <= 0.0:
            return edited
        editable = resolved
        if prompt_mask is not None:
            editable = editable & (~prompt_mask.unsqueeze(0))
        editing_conf = torch.where(
            editable,
            sampled_probs.to(dtype=torch.float32),
            torch.full_like(sampled_probs, -torch.inf, dtype=torch.float32),
        )
        return (editing_conf > float(editing_threshold)) & (sampled_tokens != sample) & editable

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
        step_index = self._validate_step_index(step_index, allow_overrun=True)
        if threshold < 0.0:
            raise ValueError(f"`threshold` must be >= 0 (use > 1 to commit on quota alone), got {threshold}.")
        sampled_tokens, sampled_probs = self._sample_tokens(model_output, sampling_logits, generator)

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
        edited_mask = self._edited_mask(
            sampled_tokens,
            sampled_probs,
            sample,
            ~active_block,
            editing_threshold,
            prompt_mask,
        )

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

    @staticmethod
    def check_eos_finished(
        cur_x: torch.LongTensor,
        sampled_tokens: torch.LongTensor,
        final_transfer: torch.BoolTensor,
        finished: torch.BoolTensor,
        eos_token_id: int,
        mask_token_id: int,
        prompt_length: int,
    ) -> torch.BoolTensor:
        """
        Update per-batch finished flags when EOS tokens are committed.

        Args:
            cur_x (`torch.LongTensor` of shape `(batch_size, seq_len)`):
                Current full sequence including all blocks up to the current window.
            sampled_tokens (`torch.LongTensor` of shape `(batch_size, block_length)`):
                Tokens sampled by the scheduler in this step.
            final_transfer (`torch.BoolTensor` of shape `(batch_size, block_length)`):
                Combined mask of committed and edited positions.
            finished (`torch.BoolTensor` of shape `(batch_size,)`):
                Current per-batch finished flags.
            eos_token_id (`int`):
                EOS token ID.
            mask_token_id (`int`):
                Mask token ID.
            prompt_length (`int`):
                Number of prompt tokens at the start of the sequence.

        Returns:
            `torch.BoolTensor`: Updated finished flags.
        """
        deprecate(
            "check_eos_finished",
            "1.0.0",
            "`check_eos_finished` is deprecated and moves to the pipeline: it is denoising-loop control, not "
            "scheduling, and requiring it on the scheduler prevents swapping in another discrete scheduler.",
        )
        batch_size = cur_x.shape[0]
        for b in range(batch_size):
            if finished[b]:
                continue
            eos_in_commits = (sampled_tokens[b][final_transfer[b]] == eos_token_id).any().item()
            if not eos_in_commits:
                continue
            eos_pos = (cur_x[b] == eos_token_id).nonzero(as_tuple=True)
            if len(eos_pos[0]) == 0:
                continue
            eos_pos = int(eos_pos[0][0].item())
            # The first generated token sits at index `prompt_length`; allow EOS there.
            if eos_pos < prompt_length:
                continue
            if (cur_x[b, prompt_length:eos_pos] != mask_token_id).all().item():
                finished[b] = True
        return finished

    def check_block_should_continue(
        self,
        step_idx: int,
        masks_remaining: bool,
        editing_enabled: bool,
        editing_transfer_index: torch.BoolTensor,
        post_steps: int,
        max_post_steps: int,
        finished: torch.BoolTensor,
    ) -> bool:
        """
        Determine whether the inner refinement loop should continue for the current block.

        Args:
            step_idx (`int`):
                Current refinement step index within this block.
            masks_remaining (`bool`):
                Whether any mask tokens remain in the block.
            editing_enabled (`bool`):
                Whether editing mode is active.
            editing_transfer_index (`torch.BoolTensor`):
                Which tokens were edited in this step.
            post_steps (`int`):
                Number of post-mask editing steps taken so far.
            max_post_steps (`int`):
                Maximum allowed post-mask editing steps.
            finished (`torch.BoolTensor`):
                Per-batch finished flags (from EOS detection).

        Returns:
            `bool`: `True` if refinement should continue, `False` to break.
        """
        deprecate(
            "check_block_should_continue",
            "1.0.0",
            "`check_block_should_continue` is deprecated and moves to the pipeline: it is denoising-loop control, "
            "not scheduling, and requiring it on the scheduler prevents swapping in another discrete scheduler.",
        )
        if finished.all():
            return False
        if not masks_remaining and not editing_enabled:
            return False
        if not masks_remaining and not editing_transfer_index.any():
            return False
        if masks_remaining and step_idx >= self.num_inference_steps:
            return False
        if not masks_remaining and post_steps > max_post_steps:
            return False
        return True

    def add_noise(
        self,
        original_samples: torch.LongTensor,
        timesteps: float | torch.Tensor,
        *,
        mask_token_id: int,
        generator: torch.Generator | None = None,
        **kwargs,
    ) -> tuple[torch.LongTensor, torch.BoolTensor]:
        """
        Apply the forward (noising) process: replace each position with `mask_token_id` with probability `timesteps`.

        `timesteps` is the corruption level in `[0, 1]`, so it *is* the expected masking fraction — `1` masks
        everything, `0` masks nothing. The caller chooses it, matching every other `add_noise` in the library.

        Args:
            original_samples (`torch.LongTensor` of shape `(batch_size, seq_len)`):
                Clean token IDs.
            mask_token_id (`int`):
                Token used to replace masked positions.
            timesteps (`float` or `torch.Tensor`):
                Masking probability. A scalar applies to the whole batch; a tensor of shape `(batch_size,)` or
                `(batch_size, 1)` gives a per-example rate.
            generator (`torch.Generator`, *optional*):
                RNG for reproducibility.

        Returns:
            `tuple[torch.LongTensor, torch.BoolTensor]`: the noisy tokens and the boolean mask of noised positions.
        """
        if any(key in kwargs for key in ("attention_mask", "prompt_length", "block_length")):
            raise ValueError(
                "`add_noise` no longer takes `attention_mask`/`prompt_length`/`block_length`, and "
                "its second positional argument is now `timesteps` (the masking probability) rather than "
                "`attention_mask`. It returns `(noisy, mask)` instead of `(noisy, noisy_rev, masked, masked_rev)`; "
                "build the complementary view in the caller as `~mask & valid`. This is a hard break rather than a "
                "deprecation because the meaning of the second positional argument changed, so a shim would "
                "silently corrupt data."
            )
        if kwargs:
            raise TypeError(f"Unexpected keyword arguments: {sorted(kwargs)}.")

        if not isinstance(timesteps, torch.Tensor):
            timesteps = torch.full(
                (original_samples.shape[0], 1), float(timesteps), device=original_samples.device, dtype=torch.float32
            )
        else:
            timesteps = timesteps.to(device=original_samples.device, dtype=torch.float32)
            if timesteps.ndim == 1:
                timesteps = timesteps[:, None]

        draw = torch.rand(original_samples.shape, device=original_samples.device, generator=generator)
        mask = draw < timesteps
        noisy = torch.where(mask, torch.full_like(original_samples, mask_token_id), original_samples)
        return noisy, mask


__all__ = ["BlockRefinementScheduler", "BlockRefinementSchedulerOutput"]
