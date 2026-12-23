<!--Copyright 2026 Ideogram AI and The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.
-->

# Ideogram 4.6 dev

Ideogram 4.6 dev is a flow-matching text-to-image and image-to-image model that uses a multimodal text encoder. The
pipeline runs without classifier-free guidance, with a single `transformer` pass per step over the full packed text +
image sequence, in 12 steps. `guidance_scale` defaults to 1.0 (no guidance); values above 1.0 add a `negative_prompt`
pass, for LoRAs trained with caption dropout to run with classifier-free guidance.

The defaults are the recommended sampler settings: 12 flow-matching steps on a resolution-aware logit-normal schedule
(`mu=1.25`, `std=2.25`, `alpha=0.25`). `mu`, `std` and `alpha` are pipeline configs, as is `max_sequence_length` (2048,
the most text tokens a prompt may have); change them with `pipe.register_to_config(...)`.

On top of Ideogram 4, the 4.6 transformer conditions on VAE-encoded reference images: pass `reference_images` (one
list of PIL images per prompt) and the references are packed into the conditioning sequence between the text and
output-image tokens.

Key inference-time knobs are exposed via the pipeline call:

- `num_inference_steps` sets the number of steps of the resolution-aware logit-normal flow-matching schedule.
- `reference_images` enables image-conditioned generation.

A short prompt is best rewritten into the model's structured caption first (see [Prompt upsampling](#prompt-upsampling)).

## Text-to-image

```python
import torch
from diffusers import Ideogram46Pipeline

pipe = Ideogram46Pipeline.from_pretrained("ideogram-ai/Ideogram-4.6-dev", dtype=torch.bfloat16)
pipe.to("cuda")  # or "mps", "xpu", "cpu"

prompt = "A photo of a cat holding a sign that says hello world"
# The defaults are the recommended settings for best quality.
image = pipe(prompt, height=1024, width=1024, generator=torch.Generator("cuda").manual_seed(0)).images[0]
image.save("ideogram4_6.png")
```

## Image-conditioned generation

Pass `reference_images` to condition the generation on one or more reference images. It takes one list of PIL images
per prompt (an empty list for prompts without references), so prompts with and without references can share a batch:

```python
import torch
from diffusers import Ideogram46Pipeline
from diffusers.utils import load_image

pipe = Ideogram46Pipeline.from_pretrained("ideogram-ai/Ideogram-4.6-dev", dtype=torch.bfloat16)
pipe.to("cuda")

reference = load_image(
    "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/astronaut.jpg"
)
image = pipe(
    "Make the astronaut ride a horse",
    reference_images=[[reference]],
    generator=torch.Generator("cuda").manual_seed(0),
).images[0]
image.save("ideogram4_6_reference.png")
```

Each reference is resized so both sides are multiples of `vae_scale_factor * reference_patch_size` and it covers at
most `pipe.max_reference_pixels` pixels; the packed reference tokens per prompt may not exceed
`pipe.max_reference_tokens`. After resizing, each reference must have both sides between 256 and 8192
pixels and an aspect ratio of at most 6:1; the output `height` and `width` have the same limits, plus at most 4096x4096
pixels in total. Sizes outside these limits raise an error.

With reference images you can leave out `height` and `width`. The output then has the size of the first reference
image, so an edit lines up with the image it edits:

```py
image = pipe(
    "Make the astronaut's suit bright red",
    reference_images=[[reference]],
).images[0]
assert image.size == reference.size
```

The image is generated at the reference's size snapped to the reference token grid and then resized to the reference's
exact size (not for `output_type="latent"`). In a batch, every prompt needs a reference image and their first reference
images must share one size; otherwise pass `height` and `width`, which always give an output of exactly that size.
Without reference images the output defaults to 2048x2048.

Regions the prompt does not mention can still differ slightly from the input. The hosted
[Ideogram API](https://developer.ideogram.ai) applies additional processing to edits that is not part of this
pipeline.

By default (`snapback=True`), when an output has the size of its prompt's first reference image, the pixels the edit
did not change are restored from that reference, so they don't drift over repeated edits. This needs `opencv-python`;
without it, an edit raises before generating unless you pass `snapback=False`.
An edit that changes the whole image only slightly, such as a subtle restyle, can be partly reverted; pass
`snapback=False` to get the raw model output.

## Prompt upsampling

Ideogram 4.6 dev is trained on a structured JSON caption rather than a free-form prompt, so a short prompt is best
expanded into that native schema before generation.

### Local with Ideogram's magic-prompt LoRA

Ideogram's magic-prompt LoRA is trained on the same Qwen3-VL text encoder to write the native caption, for
text-to-image and for edits with reference images. The LoRA ships in the model repo's `magic_prompt_lora/` folder and
needs `peft`. The blocks that run it are hosted as a [modular prompt
enhancer](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-prompt-enhancer), with the Qwen3-VL LM head they need.
They load code from the Hub and run it locally, so loading needs `trust_remote_code=True`. Load the LoRA onto the text
encoder once, share that text encoder with the main pipeline, and switch the LoRA on only while upsampling.

```python
import torch
from peft.tuners.tuners_utils import cast_adapter_dtype
from diffusers import ModularPipeline

repo_id = "ideogram-ai/Ideogram-4.6-dev"

# The upsampler: the model's text encoder, the Qwen3-VL LM head and processor.
upsampler = ModularPipeline.from_pretrained("ideogram-ai/Ideogram-4.6-dev-prompt-enhancer", trust_remote_code=True)
upsampler.load_components(dtype=torch.bfloat16, trust_remote_code=True)
text_encoder = upsampler.text_encoder
# The LoRA was trained in float32; `load_adapter` alone would cast it to bfloat16.
lora = {"adapter_name": "magic_prompt", "adapter_kwargs": {"subfolder": "magic_prompt_lora"}}
text_encoder.load_adapter(repo_id, **lora)
cast_adapter_dtype(text_encoder, "magic_prompt")
text_encoder.load_adapter(repo_id, **lora, hotswap=True)
upsampler.to("cuda")

# The main pipeline reuses the upsampler's text encoder.
pipe = ModularPipeline.from_pretrained(repo_id)
pipe.update_components(text_encoder=text_encoder)
pipe.load_components(dtype=torch.bfloat16)
pipe.to("cuda")

generator = torch.Generator("cuda").manual_seed(0)
prompt = "a poster for a bake sale that says 'Sweet Saturday'"

# 1. Upsample, LoRA on.
text_encoder.enable_adapters()
caption = upsampler(prompt=prompt, height=1536, width=1024, generator=generator, output="prompt")
# 2. Generate, LoRA off.
text_encoder.disable_adapters()
image = pipe(prompt=caption, height=1536, width=1024, generator=generator, output="images")[0]
```

With `reference_images`, the upsampler writes an edit's instruction caption instead:

```python
from PIL import Image

reference = Image.open("dog.png").convert("RGB")
text_encoder.enable_adapters()
caption = upsampler(prompt="change the dog into a black labrador", reference_images=[reference], output="prompt")
text_encoder.disable_adapters()
image = pipe(prompt=caption, reference_images=[reference], output="images")[0]
```

Upsampling a text-to-image prompt takes two LLM calls; an edit takes one. The text encoder refuses to encode prompts for
image generation while the LoRA is switched on. The caption also works with [`Ideogram46Pipeline`].

### Remote (Ideogram API)

You can also expand the prompt with Ideogram's hosted magic-prompt API and pass the returned caption to the pipeline
(get a key at [developer.ideogram.ai](https://developer.ideogram.ai/)):

```python
import json
import requests
import torch
from diffusers import Ideogram46Pipeline

pipe = Ideogram46Pipeline.from_pretrained("ideogram-ai/Ideogram-4.6-dev", dtype=torch.bfloat16)
pipe.to("cuda")  # or "mps", "xpu", "cpu"

# Expand the prompt into a structured JSON caption with Ideogram's hosted magic-prompt API.
response = requests.post(
    "https://api.ideogram.ai/v1/ideogram-v4/magic-prompt",
    headers={"Api-Key": "your_ideogram_api_key"},
    json={"text_prompt": "A photo of a cat holding a sign that says hello world", "aspect_ratio": "1x1"},
).json()
caption = json.dumps(response["json_prompt"])

image = pipe(caption, height=1024, width=1024, generator=torch.Generator("cuda").manual_seed(0)).images[0]
image.save("ideogram4_6_upsampled.png")
```

## Loading single-file checkpoints

```python
import torch
from diffusers import Ideogram46Pipeline, Ideogram46Transformer2DModel

transformer = Ideogram46Transformer2DModel.from_single_file(
    "https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy/blob/main/diffusion_models/ideogram_4.6_bf16.safetensors",
    dtype=torch.bfloat16,
)
pipe = Ideogram46Pipeline.from_pretrained(
    "ideogram-ai/Ideogram-4.6-dev", transformer=transformer, dtype=torch.bfloat16
).to("cuda")
```

The INT8 ConvRot checkpoint loads with [`ComfyQuantizationConfig`] (requires `comfy-kitchen`, see
[Comfy Quantization](../../quantization/comfy)).

```python
import torch
from diffusers import ComfyQuantizationConfig, Ideogram46Pipeline, Ideogram46Transformer2DModel

transformer = Ideogram46Transformer2DModel.from_single_file(
    "https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy/blob/main/diffusion_models/ideogram_4.6_int8_convrot.safetensors",
    quantization_config=ComfyQuantizationConfig(compute_dtype=torch.bfloat16),
)
pipe = Ideogram46Pipeline.from_pretrained(
    "ideogram-ai/Ideogram-4.6-dev", transformer=transformer, dtype=torch.bfloat16
).to("cuda")
```

The INT8 checkpoint is meant to run attention in INT8 on every layer except 22, 23, 24 and 30 to 33. Diffusers uses the
default attention backend on all layers, so set the [`comfy_kitchen_int8`](../../optimization/attention_backends)
backend on those layers to use the checkpoint as it was made and get faster inference.

```python
for i, layer in enumerate(transformer.layers):
    if i not in (22, 23, 24, 30, 31, 32, 33):
        layer.attention.set_attention_backend("comfy_kitchen_int8")
```

> [!NOTE]
> INT8 attention changes the output compared to the default attention backend.

## Ideogram46Pipeline

[[autodoc]] Ideogram46Pipeline
	- all
	- __call__

## Ideogram46PipelineOutput

[[autodoc]] pipelines.ideogram4_6.pipeline_output.Ideogram46PipelineOutput
