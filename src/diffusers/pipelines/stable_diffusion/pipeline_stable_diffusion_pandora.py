"""PANDORA SD 1.5 adaptation of vdkhoi20/PANDORA (GPL-3.0)."""

import torch
import torch.nn.functional as F

from ..pipeline_utils import DiffusionPipeline
from .editing_utils import (
    EditingAttnProcessor,
    StableDiffusionEditingMixin,
    _attend,
    _image_tensor,
    _mask,
    _pil,
    _project,
)


class _Pandora(EditingAttnProcessor):
    def __init__(self, mask, percentile, stop_step, guidance):
        super().__init__(mask)
        self.percentile = percentile
        self.stop_step = stop_step
        self.guidance = guidance

    def cross_attention(self, q, k, v):
        return _attend(q, k, v)

    def self_attention(self, q, k, v):
        if self.step >= self.stop_step:
            return _attend(q, k, v)
        mask = _project(self.mask, q.size(2))
        # Bound peak memory when computing a percentile over all keys per query.
        chunks = []
        for query in q[1:].split(128, dim=2):
            scores = (query @ k[:1].transpose(-1, -2)) * (q.size(-1) ** -0.5)
            scores.masked_fill_(mask, torch.finfo(scores.dtype).min)
            probs = scores.softmax(-1)
            threshold = torch.quantile(probs.float(), self.percentile / 100, dim=-1, keepdim=True)
            dissolved = scores.masked_fill(probs >= threshold, torch.finfo(scores.dtype).min)
            chunks.append(dissolved.softmax(-1) @ v[:1])
        obj = torch.cat(chunks, dim=2)
        bg = _attend(q[1:], k[:1], v[:1], ~mask)
        blend = mask.to(q.dtype).clamp(0.01, 0.99)[:, None]
        return torch.cat([_attend(q[:1], k[:1], v[:1]), obj * blend + bg * (1 - blend)])


class StableDiffusionPANDORAPipeline(StableDiffusionEditingMixin, DiffusionPipeline):
    """Prompt-free removal with attention dissolution and local latent guidance."""

    @torch.no_grad()
    def __call__(
        self,
        image,
        mask_image,
        *,
        num_inference_steps=50,
        guidance_scale_ladg=1.6,
        percentile=95.0,
        step_query=45,
        border_size=17,
        output_type="pil",
        return_dict=True,
    ):
        """
        Args:
            image (PIL.Image.Image or str): Input image or local path.
            mask_image (PIL.Image.Image or str): Binary mask with white pixels marking the object.
            guidance_scale_ladg (float): Local latent guidance strength. Values up to one disable it.
            percentile (float): Percentile above which attention weights are suppressed.
            step_query (int): Stop dissolving attention at this zero-based step.
            border_size (int): Width of the square mask dilation kernel in pixels.
            num_inference_steps (int): Number of DDIM steps for each inversion and denoising pass.
            output_type (str): Choose `pil`, `np`, `pt`, or `latent`.
            return_dict (bool): Return a structured output when enabled.

        Returns:
            StableDiffusionPipelineOutput or tuple containing the edited image and safety flags.
        """
        if not 0 <= percentile <= 100 or not 1 <= border_size <= self._side:
            raise ValueError("Expected percentile in [0,100] and a positive border_size within the image.")
        mask = _mask(mask_image, 254)
        mask = F.interpolate(mask[None, None], (self._side, self._side))
        mask = F.max_pool2d(mask, border_size, stride=1, padding=border_size // 2)
        mask = mask[0, 0, : self._side, : self._side]
        if mask.all() or not mask.any():
            raise ValueError("Resize or dilation removed the object or all background. Check mask and border_size.")
        processor = _Pandora(mask.to(self._execution_device), percentile, step_query, guidance_scale_ladg)
        pixels = F.interpolate(
            _image_tensor(_pil(image, "RGB")), (self._side, self._side), mode="bilinear", align_corners=False
        )
        return self._edit([pixels], ["", ""], processor, num_inference_steps, output_type, return_dict)

    def _denoise(self, scheduler, embeddings, processor, source):
        target = source[0]
        local = F.interpolate(processor.mask[None, None], target.shape[-2:]).bool()
        for i, t in enumerate(self.progress_bar(scheduler.timesteps)):
            processor.step, processor.layer = i, 0
            batch = torch.cat([source[i], target])
            ref, noise = self.unet(batch, t, encoder_hidden_states=embeddings).sample.chunk(2)
            if processor.guidance > 1:
                noise = torch.where(local, ref + processor.guidance * (noise - ref), noise)
            target = scheduler.step(noise, t, target).prev_sample
        return target
