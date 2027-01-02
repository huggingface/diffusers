# PANDORA

[PANDORA](https://vdkhoi20.github.io/PANDORA/) removes a selected object without a text prompt. It suppresses strong attention links inside the selected area and uses local latent guidance to reconstruct the background.

This pipeline uses the existing Stable Diffusion 1.5 weights. It runs DDIM inversion and denoising internally. Use a standard four-channel checkpoint. Input images are resized to 512 × 512 for this checkpoint.

## Edit an image

Prepare `input.png` and an aligned binary `mask.png`. Mark the object in white and the rest of the image in black. Pass one image and mask per call.

```python
import torch
from diffusers import StableDiffusionPANDORAPipeline
from PIL import Image

pipe = StableDiffusionPANDORAPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
    use_safetensors=True,
).to("cuda")

result = pipe(
    image=Image.open("input.png").convert("RGB"),
    mask_image=Image.open("mask.png").convert("L"),
    num_inference_steps=50,
)
result.images[0].save("pandora.png")
```

Use a lossless mask with pure white object pixels. The default `border_size=17` expands the region to cover object edges. Reduce it if the mask already extends beyond the object. The `percentile` parameter controls which attention weights are suppressed.

To reuse components from an existing [`StableDiffusionPipeline`], call `StableDiffusionPANDORAPipeline.from_pipe(pipe)`. Run edits sequentially because each call temporarily replaces the UNet attention processors.

## StableDiffusionPANDORAPipeline

[[autodoc]] StableDiffusionPANDORAPipeline
    - __call__

## Resources

- [PANDORA: Pixel-wise Attention Dissolution and Latent Guidance for Zero-Shot Object Removal](https://arxiv.org/abs/2603.27555)
- [Original implementation](https://github.com/vdkhoi20/PANDORA)
