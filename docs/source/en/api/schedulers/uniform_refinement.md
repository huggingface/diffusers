<!--Copyright 2026 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.
-->

# UniformRefinementScheduler

The `UniformRefinementScheduler` denoises the uniform corruption process by committing tokens in order of
confidence. Unlike the absorbing (masked) process of [`BlockRefinementScheduler`], there is no mask token: every
position holds a real token. Start each canvas with an all-false `committed` mask. After each step,
update it with `committed |= output.committed_mask` and pass it into the next step. The scheduler
fills undecided positions with uniformly random tokens.

This scheduler is used by [`DiffusionGemmaPipeline`].


The [discrete scheduler API](overview#discrete-diffusion-schedulers) uses a zero-based integer `step_index`.
Each call to `step` returns a [`DiscreteSchedulerOutput`].

## UniformRefinementScheduler
[[autodoc]] UniformRefinementScheduler

## DiscreteSchedulerOutput
[[autodoc]] schedulers.scheduling_utils.DiscreteSchedulerOutput
