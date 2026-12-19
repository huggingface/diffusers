<!--Copyright 2026 The AnyFlow Team, NVIDIA Corp., and The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.
-->

# AnyFlow 2.0

[AnyFlow 2.0: Large-Scale Video Diffusion Distillation with Distributional Trajectory Regression](https://huggingface.co/papers/2612.05524) by Yuchao Gu, Guian Fang et al. distills large image, video, and audio-video diffusion models into 4-step generators without requiring training data.

Instead of adding a separate timestep-difference conditioning branch, AnyFlow 2.0 replaces each backbone's output projection with a continuous-horizon triangular-basis head ([`AnyFlow2CurvatureHead`]) and trains a rank-256 LoRA on top of the base transformer. At inference time, a single forward pass reads out the exact interval-averaged velocity across `[t, r]`, running in **4 NFEs** with no classifier-free guidance.

## Supported models & checkpoints

Official 4-step LoRA checkpoints are hosted in [`dc-ai/AnyFlow2-LoRA-Collections`](https://huggingface.co/dc-ai/AnyFlow2-LoRA-Collections):

| Backbone | Task | Bases | Shift | `final_step_size_scale` | Pipeline |
|---|---|---|---|---|---|
| `FLUX.1-dev` | Text-to-Image | 128 | 3.2 | 1.0 | [`Flux1AnyFlow2Pipeline`] |
| `FLUX.3-klein-base` | Text-to-Image | 128 | 6.93 | 1.0 | [`Flux3AnyFlow2Pipeline`] |
| `Wan2.1-T2V-14B` | Text-to-Video | 128 | 10.0 | 0.3 | [`WanAnyFlow2Pipeline`] |
| `MiniMax-H3` (`transformer`) | Text-to-Video+Audio | 128 | 12.0 / 3.0 | 0.5 | [`MiniMaxH3AnyFlow2T2VAPipeline`] |
| `MiniMax-H3` (`transformer_ref`) | Ref-to-Video+Audio | 128 | 12.0 / 3.0 | 0.6 | [`MiniMaxH3AnyFlow2Ref2VAPipeline`] |

Convert any released `.pt` EMA LoRA into a standard PEFT safetensors adapter with:

```bash
python scripts/convert_anyflow2_to_diffusers.py \
  --input_path AnyFlow2-Wan2.1-T2V-14B-4step.pt \
  --output_dir ./anyflow2-wan2.1-lora
```

## Quickstart (Wan2.1 4-step T2V)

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

## Quickstart (MiniMax-H3 4-step T2VA)

```python
import torch
from peft import PeftModel
from transformers import AutoProcessor, AutoTokenizer, Qwen3VLForConditionalGeneration
from diffusers import (
    AutoencoderKLMiniMaxH3,
    AutoencoderKLMiniMaxH3Audio,
    FlowMapEulerDiscreteScheduler,
    MiniMaxH3AnyFlow2T2VAPipeline,
    MiniMaxH3AnyFlow2Transformer3DModel,
)
from diffusers.utils import export_to_video

model_id = "MiniMaxAI/MiniMax-H3"
transformer = MiniMaxH3AnyFlow2Transformer3DModel.from_pretrained(
    model_id, subfolder="transformer", torch_dtype=torch.bfloat16
)
transformer.setup_continuous_basis_model(num_horizon_basis=128, video_shift=12.0, audio_shift=3.0)
transformer = PeftModel.from_pretrained(transformer, "./anyflow2-h3-t2va-lora").merge_and_unload().to("cuda")

pipe = MiniMaxH3AnyFlow2T2VAPipeline(
    model_name=model_id,
    transformer=transformer,
    tokenizer=AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer"),
    processor=AutoProcessor.from_pretrained(model_id, subfolder="processor"),
    text_encoder=Qwen3VLForConditionalGeneration.from_pretrained(model_id, subfolder="text_encoder", torch_dtype=torch.bfloat16).to("cuda"),
    vae=AutoencoderKLMiniMaxH3.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.bfloat16).to("cuda"),
    audio_vae=AutoencoderKLMiniMaxH3Audio.from_pretrained(model_id, subfolder="audio_vae", torch_dtype=torch.bfloat16).to("cuda"),
    scheduler=FlowMapEulerDiscreteScheduler(num_train_timesteps=1, shift=12.0, final_step_size_scale=0.5, invert_sigmas=True),
    audio_scheduler=FlowMapEulerDiscreteScheduler(num_train_timesteps=1, shift=3.0, final_step_size_scale=0.5, invert_sigmas=True),
)
result = pipe(
    prompt="integrated_multimodal_description:\n[Shot 1] A golden retriever runs across a sunny lawn.\n\noverall_soundscape:\nPanting and light paw steps on grass.\n\nnon_diegetic_music:\nN/A",
    height=768,
    width=1344,
    num_frames=124,
    num_inference_steps=4,
    generator=torch.Generator("cpu").manual_seed(1),
    output_type="pil",
    output=["videos", "audio", "sampling_rate"],
)
```

## API Reference

### Flux1AnyFlow2Pipeline

[[autodoc]] Flux1AnyFlow2Pipeline
    - all
    - __call__

### Flux3AnyFlow2Pipeline

[[autodoc]] Flux3AnyFlow2Pipeline
    - all
    - __call__

### WanAnyFlow2Pipeline

[[autodoc]] WanAnyFlow2Pipeline
    - all
    - __call__

### MiniMaxH3AnyFlow2T2VAPipeline

[[autodoc]] MiniMaxH3AnyFlow2T2VAPipeline

### MiniMaxH3AnyFlow2Ref2VAPipeline

[[autodoc]] MiniMaxH3AnyFlow2Ref2VAPipeline
