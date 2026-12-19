"""FocusDiff SD 1.5 image editing based on vdkhoi20/FocusDiff."""

import torch
import torch.nn.functional as F
from PIL import Image

from ..pipeline_utils import DiffusionPipeline
from .editing_utils import (
    EditingAttnProcessor,
    StableDiffusionEditingMixin,
    _attend,
    _check_prompt,
    _expand,
    _image_tensor,
    _mask,
    _pil,
    _project,
)


class _Focus(EditingAttnProcessor):
    def __init__(self, mask, erase, guidance):
        super().__init__(mask)
        self.erase = erase
        self.guidance = guidance

    def self_attention(self, q, k, v):
        mask = _project(self.mask, q.size(2))
        # Branches: output, source inversion, refocused inversion, unconditional, conditional.
        background = _attend(q[:1], k[1:2], v[1:2], ~mask)
        rest = _attend(q[1:], k[1:], v[1:])
        if self.erase:
            return torch.cat([background, rest])
        foreground = _attend(q[:1], k[-1:], v[-1:], mask)
        target = torch.where(mask[:, None], foreground, background)
        blurred = _attend(q[-2:], k[2:3], v[2:3], ~mask)
        edited = torch.where(mask[:, None], rest[-2:], blurred)
        return torch.cat([target, rest[:2], edited])


class StableDiffusionFocusDiffPipeline(StableDiffusionEditingMixin, DiffusionPipeline):
    """Localized editing with separate inversions of the source and refocused image."""

    @torch.no_grad()
    def __call__(
        self,
        image,
        mask_image,
        prompt,
        *,
        num_inference_steps=50,
        guidance_scale=10.0,
        mask_scale=0.1,
        blur_kernel=47,
        blur_sigma=8.0,
        do_erase=False,
        output_type="pil",
        return_dict=True,
    ):
        """
        Args:
            image (PIL.Image.Image or str): Input image or local path.
            mask_image (PIL.Image.Image or str): Binary mask with white pixels marking the object.
            prompt (str): Description of the desired edit.
            guidance_scale (float): Classifier-free guidance strength on the object branch.
            mask_scale (float): Dilation relative to the square root of the mask area.
            blur_kernel (int): Gaussian kernel width. Even values round up to the next odd integer.
            blur_sigma (float): Gaussian standard deviation in pixels.
            do_erase (bool): Use only background attention for the output branch.
            num_inference_steps (int): Number of DDIM steps for each inversion and denoising pass.
            output_type (str): Choose `pil`, `np`, `pt`, or `latent`.
            return_dict (bool): Return a structured output when enabled.

        Returns:
            StableDiffusionPipelineOutput or tuple containing the edited image and safety flags.
        """
        _check_prompt(prompt)
        if blur_kernel < 1 or blur_sigma <= 0:
            raise ValueError("blur_kernel and blur_sigma must be positive.")
        rgb = _pil(image, "RGB").resize((self._side, self._side), Image.Resampling.LANCZOS)
        mask = _mask(mask_image, size=self._side)
        pixels = (_image_tensor(rgb) + 1) / 2
        radius = blur_kernel // 2
        if radius >= self._side:
            raise ValueError("The Gaussian blur radius must be smaller than the image.")
        coordinates = torch.arange(-radius, radius + 1, dtype=torch.float32)
        weights = torch.softmax(-0.5 * (coordinates / blur_sigma).square(), dim=0)
        kernel = weights.expand(3, 1, 1, -1)
        blurred = F.conv2d(F.pad(pixels, (radius, radius, 0, 0), mode="reflect"), kernel, groups=3)
        blurred = F.conv2d(F.pad(blurred, (0, 0, radius, radius), mode="reflect"), kernel.transpose(2, 3), groups=3)
        focused = torch.where(mask.bool(), pixels, blurred)
        focused = (focused.clamp(0, 1) * 255).floor() / 127.5 - 1
        processor = _Focus(_expand(mask, mask_scale).to(self._execution_device), do_erase, guidance_scale)
        images = [_image_tensor(rgb), focused]
        return self._edit(images, ["", "", "", "", prompt], processor, num_inference_steps, output_type, return_dict)

    def _denoise(self, scheduler, embeddings, processor, source, focused):
        target, obj = source[0], focused[0]
        for i, t in enumerate(self.progress_bar(scheduler.timesteps)):
            processor.step, processor.layer = i, 0
            batch = torch.cat([target, source[i], focused[i], obj, obj])
            output, _, _, uncond, cond = self.unet(batch, t, encoder_hidden_states=embeddings).sample.chunk(5)
            noise = torch.cat([output, uncond + processor.guidance * (cond - uncond)])
            target, obj = scheduler.step(noise, t, torch.cat([target, obj])).prev_sample.chunk(2)
        return target
