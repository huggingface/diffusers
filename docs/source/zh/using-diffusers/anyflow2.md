<!--Copyright 2026 The AnyFlow Team, NVIDIA Corp., and The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.
-->

# AnyFlow 2.0

[AnyFlow 2.0: Large-Scale Video Diffusion Distillation with Distributional Trajectory Regression](https://huggingface.co/papers/2612.05524) 通过在原生 DiT 底座上替换连续时间三角基输出头（[`AnyFlow2CurvatureHead`]）并叠加 rank-256 LoRA，实现免训练数据的 4 步图像、视频及音视频同步生成。

## 支持的模型与权重

官方 4 步 LoRA 权重发布在 [`dc-ai/AnyFlow2-LoRA-Collections`](https://huggingface.co/dc-ai/AnyFlow2-LoRA-Collections)：

| 底座模型 | 任务 | 基函数数量 | Shift | `final_step_size_scale` | 管线 |
|---|---|---|---|---|---|
| `FLUX.1-dev` | 文生图 | 128 | 3.2 | 1.0 | [`Flux1AnyFlow2Pipeline`] |
| `FLUX.3-klein-base` | 文生图 | 128 | 6.93 | 1.0 | [`Flux3AnyFlow2Pipeline`] |
| `Wan2.1-T2V-14B` | 文生视频 | 128 | 10.0 | 0.3 | [`WanAnyFlow2Pipeline`] |
| `MiniMax-H3`（`transformer`） | 文生音视频 | 128 | 12.0 / 3.0 | 0.5 | [`MiniMaxH3AnyFlow2T2VAPipeline`] |
| `MiniMax-H3`（`transformer_ref`） | 参考生音视频 | 128 | 12.0 / 3.0 | 0.6 | [`MiniMaxH3AnyFlow2Ref2VAPipeline`] |

使用转换脚本将官方 `.pt` 权重转为标准 PEFT safetensors LoRA：

```bash
python scripts/convert_anyflow2_to_diffusers.py \
  --input_path AnyFlow2-Wan2.1-T2V-14B-4step.pt \
  --output_dir ./anyflow2-wan2.1-lora
```

## 快速上手（Wan2.1 4 步文生视频）

```python
import torch
from peft import PeftModel
from diffusers import (
    FlowMapEulerDiscreteScheduler,
    WanAnyFlow2Pipeline,
    WanAnyFlow2Transformer3DModel,
)
from diffusers.utils import export_to_video

model_id = "Wan-AI/Wan2.1-T2V-14B-Diffusers"
transformer = WanAnyFlow2Transformer3DModel.from_pretrained(
    model_id, subfolder="transformer", torch_dtype=torch.bfloat16
)
transformer.setup_continuous_basis_model(num_horizon_basis=128, shift=10.0)
transformer = PeftModel.from_pretrained(transformer, "./anyflow2-wan2.1-lora").merge_and_unload()

pipe = WanAnyFlow2Pipeline.from_pretrained(
    model_id,
    transformer=transformer,
    scheduler=FlowMapEulerDiscreteScheduler(shift=10.0, final_step_size_scale=0.3),
    torch_dtype=torch.bfloat16,
).to("cuda")

frames = pipe(
    prompt="A red panda eating bamboo in a misty forest, cinematic lighting",
    height=480,
    width=832,
    num_frames=81,
    num_inference_steps=4,
    guidance_scale=1.0,
    generator=torch.Generator("cpu").manual_seed(1),
).frames[0]
export_to_video(frames, "wan_anyflow2.mp4", fps=16)
```
