<!-- Copyright 2026 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License. -->

# MiniMax-H3-Image

MiniMax-H3-Image is an image model by MiniMax based on [MiniMax-H3](./minimax_h3), for text-to-image generation and reference-image editing. You can find the checkpoint at [MiniMaxAI/MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image).

Like MiniMax-H3, it is integrated as [Modular Diffusers](../../modular_diffusers/overview) blocks only: [`MiniMaxH3ImageBlocks`] and their [`MiniMaxH3ImageModularPipeline`] are the whole integration.

```py
import torch
from diffusers import ComponentsManager, ModularPipeline

manager = ComponentsManager()
manager.enable_auto_cpu_offload(device="cuda")

pipe = ModularPipeline.from_pretrained("MiniMaxAI/MiniMax-H3-Image", components_manager=manager)
pipe.load_components(dtype=torch.bfloat16)
```

The transformer and the text encoder are about 62 GB each in bfloat16 and do not fit on an 80 GB GPU together, so the examples use auto offloading: the [`ComponentsManager`] moves each component onto the accelerator when a block needs it. A 4736x3552 image then peaks at about 65 GB.

Text-to-image:

```py
prompt = (
    "An overhead photograph of a rustic farm-to-table spread on a weathered wooden table: a round loaf of sourdough "
    "on burlap, wedges of cheese on a dark board, a copper bowl of vegetables, vine tomatoes, olives and walnuts."
)
image = pipe(
    prompt=prompt, height=3552, width=4736, generator=torch.Generator().manual_seed(42), output="images"
)[0]
```

Editing a reference image:

```py
from diffusers.utils import load_image

reference = load_image("https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/main/examples/reference1.png")
image = pipe(
    prompt="Keep everything in <Picture 1> as it is, but remove the headphones and have the two hosts fist bump.",
    image=reference,
    height=4096,
    width=4096,
    generator=torch.Generator().manual_seed(1234),
    output="images",
)[0]
```

## Components

| Component | Class |
|---|---|
| `transformer` | [`MiniMaxH3ImageTransformer2DModel`] |
| `text_encoder` | `Qwen3VLForConditionalGeneration` |
| `vae` | [`AutoencoderKLMiniMaxH3Image`] |
| `tokenizer`, `processor` | The text encoder's tokenizer and a `Qwen3VLProcessor` |
| `scheduler` | [`MiniMaxH3Scheduler`] |

The text encoder is the same one [MiniMax-H3](./minimax_h3) uses. The checkpoint keeps its own copy so that the repository is self-contained; the Hub deduplicates identical files across repositories, so the copy takes no extra storage there.

## Workflows

The workflow is selected on the `image` input:

- **`text2image`** generates from `prompt`.
- **`image_conditioned`** generates from `prompt` and one or more reference images passed as `image`. The prompt refers to them in order as `<Picture 1>`, `<Picture 2>`, and so on. The references keep their own size: each is resized only when its short edge is outside 1024 to 2048 pixels, and never to the size of the generated image.

The prompt is used verbatim, with no chat template, and long, complete descriptions work best. An edit prompt typically names what to preserve, then what to change, then describes the target image in full.

### Compress visual references with CodecOPSD

[CodecOPSD](https://huggingface.co/HikariDawn/CodecOPSD-H3-Image) prunes visual reference tokens during editing while preserving image sizes and the sampling schedule.

<details>
<summary>Install the codec reader</summary>

Run one command for your platform. Linux selects the wheel automatically. Skip this step if you installed the reader for [MiniMax-H3](./minimax_h3#compress-visual-references-with-codecopsd).

**Linux (x86_64 or aarch64, glibc 2.28+)**

```bash
python -m pip install "imageio-ffmpeg==0.7.0" "https://github.com/Kiteretsu77/CodecOPSD/releases/download/v0.1.0/codecopsd_codec-0.1.0-cp310-abi3-linux_$(uname -m).whl"
```

**Windows (x64)**

```powershell
python -m pip install "imageio-ffmpeg==0.7.0" "https://github.com/Kiteretsu77/CodecOPSD/releases/download/v0.1.1/codecopsd_codec-0.1.0-cp310-abi3-win_amd64.whl"
```

**macOS (Apple silicon, arm64)**

```bash
python -m pip install "imageio-ffmpeg==0.7.0" "https://github.com/Kiteretsu77/CodecOPSD/releases/download/v0.1.2/codecopsd_codec-0.1.0-cp310-abi3-macosx_11_0_arm64.whl"
```

</details>

Reuse `pipe` and `reference` from the editing example above.

```py
pipe.load_reference_lora_weights(
    "HikariDawn/CodecOPSD-H3-Image",
    weight_name="codecopsd_minimax_h3_image.safetensors",
)
try:
    image = pipe(
        prompt="Remove the headphones in <Picture 1> and have the two hosts fist bump.",
        image=reference,
        height=4096,
        width=4096,
        reference_keep_masks="codecopsd",
        generator=torch.Generator().manual_seed(1234),
        output="images",
    )[0]
finally:
    pipe.unload_reference_lora_weights()
```

Set `vlm_drop=False` to keep all vision tokens for the language model. After unloading the LoRA, omit `reference_keep_masks` to restore the default edit.

## Prompt enhancement

[MiniMax-H3-Image-PE](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image-PE) is MiniMax's prompt expansion model: it rewrites a short request into the kind of detailed description the image model works best with, and recommends an aspect ratio. The `diffusers/minimax-h3-image-pe-blocks` custom blocks run it as a pipeline of its own. They need `xgrammar`, and about 18 GB of GPU memory.

```py
import torch
from diffusers import ModularPipeline

enhancer = ModularPipeline.from_pretrained("diffusers/minimax-h3-image-pe-blocks", trust_remote_code=True)
enhancer.load_components(dtype=torch.bfloat16, device_map="cuda")

state = enhancer(prompt="a cozy cabin in the snow")
prompt, aspect_ratio = state.get("prompt"), state.get("aspect_ratio")
```

Pass the reference images as `image` to expand an editing instruction instead. Then pass `prompt` to the image pipeline, with a `height` and `width` that match `aspect_ratio`.

## Image size

`height` and `width` are the size of the returned image and default to 2048. The model generates at 4 megapixels or more: a smaller request is generated on a larger canvas of the same aspect ratio and resized back, so a 1024x1024 request costs as much as a 2048x2048 one. `min_generation_area` sets that threshold in pixels; pass `1024` to always generate at the requested size. Either way the canvas sides are rounded to multiples of 32.

MiniMax recommends 4096x4096 for 1:1, 4736x3552 for 4:3, 5024x3360 for 3:2, 5472x3072 for 16:9 and 6272x2688 for 21:9, or the same sizes with height and width swapped for portrait formats.

## Sampling

- The checkpoint samples in 6 steps over its `sample_sigmas`, and the transformer has one output head per step, so there is no `num_inference_steps`.
- The model is guidance-distilled, so there is no guider, `negative_prompt` or `guidance_scale`.

## VAE decoding

The VAE decodes the latents in tiles, and by default the decoder runs once per tile. A 2048x2048 canvas is 121 tiles, so most of the decode time goes to per-tile overhead. [`~AutoencoderKLMiniMaxH3Image.enable_tiling`] takes a `tile_decode_batch_size` that decodes several tiles in one decoder pass:

```py
pipe.vae.enable_tiling(tile_decode_batch_size=16)
```

On a Radeon AI PRO R9700, this brings the bfloat16 decode of a 2048x2048 canvas from 1916 ms down to 836 ms. Larger batches need more memory. Any value other than 1 changes the low-precision rounding, so the image is no longer bitwise identical to the default one-tile-at-a-time decode.

## MiniMaxH3ImageModularPipeline

[[autodoc]] MiniMaxH3ImageModularPipeline

## MiniMaxH3ImageBlocks

[[autodoc]] MiniMaxH3ImageBlocks
