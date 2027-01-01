<!--Copyright 2025 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.
-->

# EntropyBoundScheduler

The `EntropyBoundScheduler` sorts token predictions by increasing entropy. It accepts a prediction if the
sum of the entropies of the preceding predictions is at most `entropy_bound`. It fills the remaining
positions with random tokens. The final step accepts all predictions.

The temperature starts at `t_max` and decreases by `(t_max - t_min) / num_inference_steps` after each step.
For example, with `t_max=0.8`, `t_min=0.4`, and four steps, the temperatures are 0.8, 0.7, 0.6, and 0.5.

The method was proposed in
[Accelerated Sampling from Masked Diffusion Models via Entropy Bounded Unmasking](https://huggingface.co/papers/2505.24857).

This scheduler is used by [`DiffusionGemmaPipeline`].


The [discrete scheduler API](overview#discrete-diffusion-schedulers) uses a zero-based integer `step_index`.
Each call to `step` returns a [`DiscreteSchedulerOutput`].

## EntropyBoundScheduler
[[autodoc]] EntropyBoundScheduler

## DiscreteSchedulerOutput
[[autodoc]] schedulers.scheduling_utils.DiscreteSchedulerOutput
