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

import math

import torch

from ..configuration_utils import ConfigMixin, register_to_config
from .scheduling_utils import DiscreteSchedulerOutput, SchedulerMixin


class DiscreteDDIMScheduler(SchedulerMixin, ConfigMixin):
    """
    Discrete DDIM scheduler for the uniform corruption process, following "Structured Denoising Diffusion Models in
    Discrete State-Spaces" (D3PM, https://huggingface.co/papers/2107.03006).

    On the linear schedule the survival probability of a clean token at time `t` is `alpha(t) = 1 - t`. One denoising
    step from time `t` to `s < t` samples every block position from the exact posterior `q(x_s | x_t, x0)`, which for
    the uniform kernel decomposes into three routes: jump to the predicted clean token `x0`, stay on the current token,
    or jump to a uniformly random token. Unlike masked diffusion, there is no mask token; uncommitted positions carry
    random tokens.

    An optional predictor-corrector mode follows "Uniform Diffusion Models Revisited: Leave-One-Out Denoiser and
    Absorbing State Reformulation" via the leave-one-out (LOO) denoiser (https://huggingface.co/papers/2605.22765).
    When `corrector_steps > 0`, `set_timesteps` schedules that many Gibbs corrector sweeps after the early predictor
    steps and `step` dispatches them automatically, resampling the least-confident positions from the one-coordinate
    conditional `Cat(alpha_s * x0_loo + (1 - alpha_s) / K)` while holding the rest fixed, which leaves the marginal
    `p_s` invariant and improves generation at no training cost.

    Args:
        num_inference_steps (`int`, defaults to 32):
            The number of denoising steps, defining the linear time grid the posterior is evaluated on.
        corrector_steps (`int`, defaults to 0):
            Number of Gibbs corrector sweeps run after each predictor step. `0` recovers plain ancestral DDIM sampling.
        corrector_k (`int`, defaults to 1):
            Number of positions resampled per corrector sweep.
        corrector_selection (`str`, defaults to `"lowest_log_margin"`):
            How the resampled positions are chosen: `"lowest_log_margin"`, `"lowest_maxprob"`, `"lowest_current_prob"`,
            or `"random"`.
        corrector_selection_tau (`float`, defaults to 1.0):
            Temperature of the Gumbel-top-k position selection (lower is greedier).
        remasking_max_cap (`float`, defaults to 0.0):
            Max-capped remasking rate of ReMDM (https://huggingface.co/papers/2503.00307). `0.0` recovers plain DDIM;
            when positive, each step re-noises a would-stay position with probability `min((1 - alpha_s) / alpha_t,
            remasking_max_cap)`, letting the sampler revise already-committed tokens. The final step is unaffected.
    """

    order = 1

    @register_to_config
    def __init__(
        self,
        num_inference_steps: int = 32,
        corrector_steps: int = 0,
        corrector_k: int = 1,
        corrector_selection: str = "lowest_log_margin",
        corrector_selection_tau: float = 1.0,
        remasking_max_cap: float = 0.0,
    ):
        self.set_timesteps(num_inference_steps)

    def set_timesteps(self, num_inference_steps: int, device: str | torch.device | None = None) -> None:
        if num_inference_steps <= 0:
            raise ValueError(f"`num_inference_steps` must be > 0, got {num_inference_steps}.")
        # `num_inference_steps` is the number of model calls. Each corrector sweep costs one call, so the first
        # `corrected_steps` predictor steps are each followed by `corrector_steps` sweeps, and the rest by none.
        corrector_steps = self.config.corrector_steps
        corrected_steps = (num_inference_steps - 1) // (1 + corrector_steps)
        predictor_steps = num_inference_steps - corrected_steps * corrector_steps

        # One entry per model call. A predictor call moves from `alphas[i]` to `alphas[i + 1]`,
        # a corrector call stays at the same level.
        alphas = [0.0]
        is_corrector = []
        for i in range(predictor_steps):
            alphas.append((i + 1) / predictor_steps)
            is_corrector.append(False)
            if i < corrected_steps:
                alphas.extend([(i + 1) / predictor_steps] * corrector_steps)
                is_corrector.extend([True] * corrector_steps)

        self.num_inference_steps = num_inference_steps
        # The noise level of the canvas going into each call (`alpha(t) = 1 - t`).
        self.timesteps = torch.tensor([1 - alpha for alpha in alphas[:-1]], device=device)
        self.alphas = alphas
        self.is_corrector = is_corrector

    @staticmethod
    def _to_loo_logits(logits: torch.Tensor, tokens: torch.LongTensor, alpha: float) -> torch.Tensor:
        """
        Convert plain-denoiser logits to the leave-one-out posterior for the uniform kernel.

        Subtracts `log(1 + K * alpha / (1 - alpha))` from the observed token's logit (eq. 13 of
        https://huggingface.co/papers/2605.22765); renormalization happens in the following softmax.
        """
        if alpha <= 0.0 or alpha >= 1.0:
            return logits
        delta = math.log1p(logits.shape[-1] * alpha / (1.0 - alpha))
        shifted = logits.clone()
        src = torch.full((*tokens.shape, 1), -delta, dtype=shifted.dtype, device=shifted.device)
        shifted.scatter_add_(-1, tokens.unsqueeze(-1), src)
        return shifted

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
        Run one denoising step from the flattened predictor-corrector schedule.

        Args:
            model_output (`torch.Tensor` of shape `(batch_size, block_length, vocab_size)`):
                Raw model logits used to compute the confidence of each predicted token.
            step_index (`int` or `torch.Tensor`):
                Zero-based index of the current step in the block.
            sample (`torch.LongTensor` of shape `(batch_size, block_length)`):
                Current token IDs.
            sampling_logits (`torch.Tensor`, *optional*):
                Logits used to sample candidate tokens on predictor steps. If omitted, the scheduler selects the most
                likely token at each position. Ignored on corrector steps.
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
        if self.is_corrector[step_index]:
            # Same noise level: re-draw the worst-fitting positions.
            return self._step_correct(model_output, step_index, sample, generator=generator, return_dict=return_dict)
        if sampling_logits is None:
            sampled_tokens = model_output.argmax(dim=-1)
        else:
            probs = sampling_logits.flatten(0, 1).float().softmax(dim=-1)
            sampled_tokens = torch.multinomial(probs, 1, generator=generator).view(model_output.shape[:-1])
        sampled_probs = model_output.float().softmax(dim=-1).gather(-1, sampled_tokens.unsqueeze(-1)).squeeze(-1)

        vocab_size = model_output.shape[-1]
        alpha_t, alpha_s = self.alphas[step_index], self.alphas[step_index + 1]
        survival = alpha_t / alpha_s

        same = (sample == sampled_tokens).float()
        clean_mass = alpha_s * (1 - survival) / vocab_size + survival * alpha_s * same
        stay_mass = survival * (1 - alpha_s) / vocab_size * torch.ones_like(same)
        noise_mass = (1 - survival) * (1 - alpha_s) / vocab_size * torch.ones_like(same)

        # ReMDM remasking (https://huggingface.co/papers/2503.00307): move `p_st` of the stay mass onto the noise
        # route so an already-committed token can be re-corrupted and revised on a later step. `p_st` vanishes on the
        # final step (alpha_s = 1), so the deterministic commit is preserved.
        remasking_max_cap = self.config.remasking_max_cap
        if remasking_max_cap > 0.0 and alpha_t > 0.0:
            p_st = min((1 - alpha_s) / alpha_t, remasking_max_cap)
            noise_mass = noise_mass + p_st * stay_mass
            stay_mass = (1 - p_st) * stay_mass

        route_probs = torch.stack([clean_mass, stay_mass, noise_mass], dim=-1)
        route_probs = route_probs / route_probs.sum(dim=-1, keepdim=True)
        routes = torch.multinomial(route_probs.view(-1, 3), num_samples=1, generator=generator).view_as(sample)

        random_tokens = torch.randint(
            low=0, high=vocab_size, size=sample.shape, device=sample.device, generator=generator
        )
        prev_sample = torch.where(routes == 0, sampled_tokens, sample)
        prev_sample = torch.where(routes == 2, random_tokens, prev_sample)

        # The clean route is the one that adopts the predicted token; on the final step (`alpha_s = 1`) it is the
        # only route with mass, so every position commits.
        committed_mask = routes == 0

        pred_logits = model_output if sampling_logits is None else sampling_logits
        if not return_dict:
            return prev_sample, sampled_tokens, sampled_probs, pred_logits, committed_mask, None
        return DiscreteSchedulerOutput(
            prev_sample=prev_sample,
            pred_original_sample=sampled_tokens,
            sampled_probs=sampled_probs,
            pred_logits=pred_logits,
            committed_mask=committed_mask,
        )

    def _select_positions(
        self, sample: torch.LongTensor, cond_log_probs: torch.Tensor, generator: torch.Generator | None
    ) -> torch.LongTensor:
        """Pick `corrector_k` positions per row to resample, least-confident first (Gumbel-top-k without replacement)."""
        selection = self.config.corrector_selection
        batch_size, seq_len = sample.shape
        k_eff = min(max(1, int(self.config.corrector_k)), seq_len)

        if selection == "random":
            scores = torch.rand(batch_size, seq_len, device=sample.device, generator=generator)
            return torch.topk(scores, k=k_eff, dim=-1).indices

        if selection == "lowest_maxprob":
            confidence = -cond_log_probs.max(dim=-1).values
        elif selection == "lowest_current_prob":
            confidence = -torch.gather(cond_log_probs, -1, sample.unsqueeze(-1)).squeeze(-1)
        elif selection == "lowest_log_margin":
            log_current = torch.gather(cond_log_probs, -1, sample.unsqueeze(-1)).squeeze(-1)
            alt = cond_log_probs.clone().scatter_(-1, sample.unsqueeze(-1), float("-inf"))
            confidence = -(log_current - alt.max(dim=-1).values)
        else:
            raise ValueError(f"Unknown `corrector_selection`: {selection!r}.")

        keys = confidence / float(self.config.corrector_selection_tau)
        u = torch.rand(keys.shape, device=keys.device, generator=generator).clamp_(1e-12, 1.0 - 1e-12)
        keys = keys + (-torch.log(-torch.log(u)))
        return torch.topk(keys, k=k_eff, dim=-1).indices

    def _step_correct(
        self,
        model_output: torch.Tensor,
        step_index: int | torch.Tensor,
        sample: torch.LongTensor,
        *,
        generator: torch.Generator | None = None,
        return_dict: bool = True,
    ) -> DiscreteSchedulerOutput | tuple:
        """
        Run one Gibbs corrector sweep at the post-predictor time `s`, following the leave-one-out predictor-corrector
        of https://huggingface.co/papers/2605.22765.

        The model logits (recomputed on the current `sample`) are converted to the LOO denoiser, the one-coordinate
        conditional `p_s(x^l | x^{-l}) = Cat(alpha_s * x0_loo + (1 - alpha_s) / K)` is formed, the least-confident
        `corrector_k` positions are selected, and those positions are resampled while the rest are held fixed. The
        sweep preserves `p_s`, so it refines the sample without changing its marginal and needs no extra training.

        Args:
            model_output (`torch.Tensor` of shape `(batch_size, block_length, vocab_size)`):
                Raw logits from the model recomputed on the current (post-predictor) `sample`.
            step_index (`int`):
                Zero-based index into the flattened schedule.
            sample (`torch.LongTensor` of shape `(batch_size, block_length)`):
                Current block token IDs to refine.
            generator (`torch.Generator`, *optional*):
                RNG for sampling.
            return_dict (`bool`):
                Whether to return a [`DiscreteSchedulerOutput`] or a plain tuple.
        """
        if isinstance(step_index, torch.Tensor):
            step_index = step_index.item()
        alpha_s = self.alphas[step_index + 1]
        vocab_size = model_output.shape[-1]

        # Match the reference corrector, which forms the conditional in float64 (the LOO correction reaches ~log(K)).
        loo_logits = self._to_loo_logits(model_output.double(), sample, alpha_s)
        loo_log_probs = torch.log_softmax(loo_logits, dim=-1)
        if alpha_s >= 1.0:
            cond_log_probs = loo_log_probs
        else:
            log_uniform = math.log1p(-alpha_s) - math.log(vocab_size)
            cond_log_probs = torch.logaddexp(
                math.log(alpha_s) + loo_log_probs, torch.full_like(loo_log_probs, log_uniform)
            )

        positions = self._select_positions(sample, cond_log_probs, generator)
        rows = torch.arange(sample.shape[0], device=sample.device).unsqueeze(-1).expand_as(positions)
        chosen_probs = cond_log_probs[rows, positions].exp()
        resampled = torch.multinomial(
            chosen_probs.reshape(-1, vocab_size), num_samples=1, generator=generator
        ).view_as(positions)

        prev_sample = sample.clone()
        prev_sample[rows, positions] = resampled

        # A corrector sweep has no separate `x0` prediction — it resamples coordinates of `p_s` in place — so the
        # refined tokens *are* the prediction. Both this and `sampled_probs` are reported at full sequence length,
        # measured under the one-coordinate conditional, so they satisfy the `DiscreteSchedulerOutput` shape
        # contract; the previous per-position variants were `(batch_size, corrector_k)` and disagreed with it.
        sampled_probs = torch.gather(cond_log_probs, -1, prev_sample.unsqueeze(-1)).squeeze(-1).exp()
        committed_mask = torch.zeros_like(sample, dtype=torch.bool)
        committed_mask[rows, positions] = True

        if not return_dict:
            return prev_sample, prev_sample, sampled_probs, None, committed_mask, None
        return DiscreteSchedulerOutput(
            prev_sample=prev_sample,
            pred_original_sample=prev_sample,
            sampled_probs=sampled_probs,
            pred_logits=None,
            committed_mask=committed_mask,
        )


__all__ = ["DiscreteDDIMScheduler"]
