<!--Copyright 2026 The Kandinsky Team and The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.
-->

# KandinskyImageSRTransformer3DModel

The text-free Kandinsky 5 transformer used by [`KandinskyImageSRModularPipeline`] to correct one image tile latent in a
single flow step. The time embedding, the block modulation and the zero-text cross-attention are stored as tables
for the supported timesteps.

[`KandinskyImageSRFlashModularPipeline`] uses the same class. The Flash checkpoint sets `flash_layout` to the
attention head count and feed-forward width of each of its 47 blocks. It uses a single QKV projection per block,
a residual bridge before block 36 and sliding 31 × 31 attention windows. Flash accepts one frame per image
(`num_frames=1`). At image edges, windows shift inward to keep the same number of keys.
See [Flash](../pipelines/kandinsky_imagesr#flash) for the optional NATTEN processor.

```python
import torch
from diffusers import KandinskyImageSRTransformer3DModel

transformer = KandinskyImageSRTransformer3DModel.from_pretrained(
    "kandinskylab/Kandinsky-ImageSR-2.0-Diffusers", subfolder="transformer", dtype=torch.bfloat16
)
```

## KandinskyImageSRTransformer3DModel

[[autodoc]] KandinskyImageSRTransformer3DModel
  - all
  - forward

