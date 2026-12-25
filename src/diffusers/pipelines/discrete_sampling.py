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


import torch


def _top_p_filtering(logits: torch.Tensor, top_p: float | None) -> torch.Tensor:
    """Nucleus (top-p) logit filtering."""
    if top_p is None or top_p == 1.0:
        return logits
    if not (0.0 < top_p <= 1.0):
        raise ValueError(f"`top_p` must be in (0, 1], got {top_p}.")

    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    sorted_probs = torch.softmax(sorted_logits, dim=-1)
    cumulative_probs = sorted_probs.cumsum(dim=-1)

    sorted_indices_to_remove = cumulative_probs > float(top_p)
    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
    sorted_indices_to_remove[..., 0] = 0

    sorted_logits = sorted_logits.masked_fill(sorted_indices_to_remove, torch.finfo(sorted_logits.dtype).min)
    filtered = logits.scatter(-1, sorted_indices, sorted_logits)
    return filtered


def _top_k_filtering(logits: torch.Tensor, top_k: int | None) -> torch.Tensor:
    """Top-k logit filtering."""
    if top_k is None or top_k <= 0:
        return logits
    if top_k >= logits.shape[-1]:
        return logits
    values, _ = torch.topk(logits, k=top_k, dim=-1)
    min_keep = values[..., -1, None]
    return logits.masked_fill(logits < min_keep, torch.finfo(logits.dtype).min)


def prepare_sampling_logits(logits, temperature, top_k=None, top_p=None):
    if temperature < 0:
        raise ValueError(f"`temperature` must be >= 0, got {temperature}.")
    if temperature == 0:
        return None
    scaled = logits if temperature == 1 else logits / temperature
    return _top_p_filtering(_top_k_filtering(scaled, top_k), top_p)
