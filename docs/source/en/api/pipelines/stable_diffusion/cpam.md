# CPAM

[CPAM](https://huggingface.co/papers/2506.18438) uses a source image and a binary mask to edit an object or its surroundings. It refines the mask with cross-attention maps during denoising.

This pipeline uses the existing Stable Diffusion 1.5 weights. It runs DDIM inversion and denoising internally. Use a standard four-channel checkpoint. Input images are resized to 512 × 512 for this checkpoint.

## Edit an image

Prepare `input.png` and an aligned binary `mask.png`. Mark the object in white and the rest of the image in black. Pass one image and mask per call.

```python
import torch
from diffusers import StableDiffusionCPAMPipeline
from PIL import Image

pipe = StableDiffusionCPAMPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
    use_safetensors=True,
).to("cuda")

result = pipe(
    image=Image.open("input.png").convert("RGB"),
    mask_image=Image.open("mask.png").convert("L"),
    prompt="a red velvet armchair",
    num_inference_steps=50,
)
result.images[0].save("cpam.png")
```

Use `object_type="background"` to edit the area outside the marked object. The default `threshold=0.45` controls which parts of the attention map enter the refined mask. Increase it for a smaller selected region.

To reuse components from an existing [`StableDiffusionPipeline`], call `StableDiffusionCPAMPipeline.from_pipe(pipe)`. Run edits sequentially because each call temporarily replaces the UNet attention processors.

## StableDiffusionCPAMPipeline

[[autodoc]] StableDiffusionCPAMPipeline
    - __call__

## Resources

- [CPAM: Context-Preserving Adaptive Manipulation for Zero-Shot Real Image Editing](https://arxiv.org/abs/2506.18438)
- [Original implementation](https://github.com/vdkhoi20/CPAM)
