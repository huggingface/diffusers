<!--Copyright 2026 The AnyFlow Team, NVIDIA Corp., and The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.
-->

# AnyFlow 2.0 Transformers & Curvature Head

AnyFlow 2.0 equips existing Diffusion Transformers with a continuous-horizon triangular-basis output head
([`AnyFlow2CurvatureHead`]) so that a single model forward pass predicts interval-averaged velocities across any
descending raw-time step `[t, r]`.

## AnyFlow2CurvatureHead

[[autodoc]] AnyFlow2CurvatureHead

## Flux1AnyFlow2Transformer2DModel

[[autodoc]] Flux1AnyFlow2Transformer2DModel

## Flux3AnyFlow2Transformer2DModel

[[autodoc]] Flux3AnyFlow2Transformer2DModel

## WanAnyFlow2Transformer3DModel

[[autodoc]] WanAnyFlow2Transformer3DModel

## MiniMaxH3AnyFlow2Transformer3DModel

[[autodoc]] MiniMaxH3AnyFlow2Transformer3DModel
