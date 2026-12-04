<!--Copyright 2026 The Kandinsky Team and The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.
-->

# Kandinsky ImageSR 2.0

Kandinsky ImageSR 2.0 is an image super-resolution model from [Kandinsky Lab](https://huggingface.co/kandinskylab).
A single text-free Kandinsky 5 transformer enhances an image at its original resolution (×1) or upscales it ×2 or
×4. The image is processed in overlapping 1024-pixel output tiles: every tile is encoded with the FLUX VAE, corrected
by one flow step, decoded, and blended back with boundary-aware Hann windows.

Kandinsky ImageSR 2.0 is integrated as a [modular pipeline](../../modular_diffusers/overview) only; there is no
standard `DiffusionPipeline` class for it. [`KandinskyImageSRBlocks`] runs three blocks in sequence: `vae_encoder`
tiles and encodes the images, `denoise` corrects every tile latent with a single flow step, and `decode` decodes and
blends the tiles.

## Available models

| Model | Notes |
|---|---|
| [`kandinskylab/Kandinsky-ImageSR-2.0-Diffusers`](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Diffusers) | BF16 transformer and VAE |
| [`kandinskylab/Kandinsky-ImageSR-2.0-GGUF`](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-GGUF) | GGUF Q8_0 transformer, see [GGUF checkpoint](#gguf-checkpoint) |

## Super-resolution

```python
import torch
from diffusers import ModularPipeline
from diffusers.utils import load_image

pipe = ModularPipeline.from_pretrained("kandinskylab/Kandinsky-ImageSR-2.0-Diffusers")
pipe.load_components(dtype=torch.bfloat16)
pipe.to("cuda")

image = load_image("input.png")
pipe(image=image, upscale_factor=4, creativity=4, output="images")[0].save("output.png")
```

`creativity` selects one of nine calibrated flow timesteps for the chosen scale. Lower levels preserve fine text and
details; higher levels synthesize more texture. `one_step_t` sets the timestep directly, in place of the
`creativity` preset, and must be one of `pipe.transformer.config.baked_timesteps`.

| Scale | Creativity range (`t`) | Default (level 4) |
|---:|---:|---:|
| ×1 | 0.005–0.118 | 0.05 |
| ×2 | 0.07–0.30 | 0.15 |
| ×4 | 0.17–0.38 | 0.244 |

Inputs are treated as sRGB; convert images with an embedded color profile beforehand.

The blocks also run on their own. Pass the same `upscale_factor` and `overlap` to `vae_encoder`, `denoise` and
`decode`: the decoder blends the tiles with the layout they were encoded with.

## Speed

Compile the repeated transformer blocks and the VAE decoder for repeated inference. Every tile has the same shape, so
the compiled graphs are reused across tiles and images.

```python
pipe.transformer.compile_repeated_blocks(fullgraph=True)
pipe.vae.decoder.compile()
```

Attention runs on PyTorch SDPA by default. Switch to FlashAttention-2, or FlashAttention-3 on a supported Hopper GPU,
with [`~ModelMixin.set_attention_backend`]:

```python
pipe.transformer.set_attention_backend("flash")  # or "_flash_3_hub"
```

## GGUF checkpoint

The GGUF Q8_0 transformer loads with [`~loaders.FromOriginalModelMixin.from_single_file`]. Load the VAE and the
scheduler from the pipeline repository and pass it the transformer.

```python
import torch
from diffusers import GGUFQuantizationConfig, KandinskyImageSRTransformer3DModel, ModularPipeline

transformer = KandinskyImageSRTransformer3DModel.from_single_file(
    "https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-GGUF/blob/main/Kandinsky-ImageSR-2.0-x1-Q8_0.gguf",
    config="kandinskylab/Kandinsky-ImageSR-2.0-Diffusers",
    subfolder="transformer",
    quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
    dtype=torch.bfloat16,
)
pipe = ModularPipeline.from_pretrained("kandinskylab/Kandinsky-ImageSR-2.0-Diffusers")
pipe.load_components(names=["vae", "scheduler"], dtype=torch.bfloat16)
pipe.update_components(transformer=transformer)
pipe.to("cuda")
```

## KandinskyImageSRModularPipeline

[[autodoc]] KandinskyImageSRModularPipeline

## KandinskyImageSRBlocks

[[autodoc]] KandinskyImageSRBlocks
