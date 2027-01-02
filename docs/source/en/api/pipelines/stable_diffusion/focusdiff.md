# FocusDiff

[FocusDiff](https://vdkhoi20.github.io/FocusDiff/) edits a selected object in a cluttered scene. It inverts the original image and a second view with a blurred background, then combines information from both views during denoising.

This pipeline uses the existing Stable Diffusion 1.5 weights. It runs DDIM inversion and denoising internally. Use a standard four-channel checkpoint. Input images are resized to 512 × 512 for this checkpoint.

## Edit an image

Prepare `input.png` and an aligned binary `mask.png`. Mark the object in white and the rest of the image in black. Pass one image and mask per call.

```python
import torch
from diffusers import StableDiffusionFocusDiffPipeline
from PIL import Image

pipe = StableDiffusionFocusDiffPipeline.from_pretrained(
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
result.images[0].save("focusdiff.png")
```

Adjust `blur_kernel` and `blur_sigma` to control the background blur in the second view. This pipeline processes a single square view. For the full panorama workflow, see the original repository.

To reuse components from an existing [`StableDiffusionPipeline`], call `StableDiffusionFocusDiffPipeline.from_pipe(pipe)`. Run edits sequentially because each call temporarily replaces the UNet attention processors.

## StableDiffusionFocusDiffPipeline

[[autodoc]] StableDiffusionFocusDiffPipeline
    - __call__

## Resources

- [FocusDiff: Toward 360-Degree Indoor Panorama Editing via Tuning-Free Diffusion Model with Refocusing Cross-Attention](https://arxiv.org/abs/2606.14035)
- [Original implementation](https://github.com/vdkhoi20/FocusDiff)
