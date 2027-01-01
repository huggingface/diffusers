<!--Copyright 2025 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.
-->

# BlockRefinementScheduler

The `BlockRefinementScheduler` manages block-wise iterative refinement for discrete token diffusion. At each step it
commits the most confident tokens and optionally edits already-committed tokens when the model predicts a different
token with high confidence.

This scheduler is used by [`LLaDA2Pipeline`].

For the uniform corruption process, which has no mask token, use [`UniformRefinementScheduler`] instead.


The [discrete scheduler API](overview#discrete-diffusion-schedulers) uses a zero-based integer `step_index`.
Each call to `step` returns a [`DiscreteSchedulerOutput`].

## Mask tokens during training

Pass a masking probability in `[0, 1]` to [`~BlockRefinementScheduler.add_noise`] and provide the tokenizer's
`mask_token_id`. Use a scalar for the entire batch or a tensor of shape `(batch_size,)` for per-example rates.
The method returns the noisy token IDs and a boolean mask of the positions it replaced.

```py
noisy_ids, mask = scheduler.add_noise(input_ids, noise_level=0.3, mask_token_id=tokenizer.mask_token_id)
```

If you're updating a training loop, the second argument is now the masking probability. Apply prompt and
padding exclusions in your training loop. For a complementary view, use `~mask & valid` where `valid` marks
the positions eligible for masking.

## BlockRefinementScheduler
[[autodoc]] BlockRefinementScheduler

## DiscreteSchedulerOutput
[[autodoc]] schedulers.scheduling_utils.DiscreteSchedulerOutput
