"""CPAM SD 1.5 adaptation of vdkhoi20/CPAM (GPL-3.0)."""

import torch
import torch.nn.functional as F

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


class _CPAM(EditingAttnProcessor):
    def __init__(self, source, target, threshold, change_step, start_step, start_layer, guidance):
        super().__init__(target)
        self.source = source
        self.threshold = threshold
        self.change_step = change_step
        self.start_step = start_step
        self.start_layer = start_layer
        self.guidance = guidance
        self.accumulated = None

    def cross_attention(self, q, k, v):
        # Begin with the last cross-attention map of the change step, as in CPAM.
        last = self.layer + 1 == self.cross_count
        if self.step + 1 > self.change_step or (self.step + 1 == self.change_step and last):
            weights = (q[-1] @ k[-1].transpose(-1, -2) * (q.size(-1) ** -0.5)).softmax(-1)
            scores = weights[..., 1 : self.token_end].float()
            heat = scores.mean(dim=(0, 2)) / scores.amax().clamp_min(1e-12)
            side = int(heat.numel() ** 0.5)
            heat = F.interpolate(heat.view(1, 1, side, side), (64, 64), mode="nearest")[0, 0]
            self.accumulated = heat if self.accumulated is None else self.accumulated + heat
            if last:
                low, high = self.accumulated.aminmax()
                refined = (self.accumulated - low) >= self.threshold * (high - low)
                self.mask = torch.where(high > low, refined, _project(self.mask, 4096).view(64, 64)).float()
        return super().cross_attention(q, k, v)

    def self_attention(self, q, k, v):
        target = _project(self.mask, q.size(2))
        source = _project(self.source, q.size(2))
        background = _attend(q[1:], k[:1], v[:1], ~source)
        if self.step >= self.start_step and self.layer >= self.start_layer:
            foreground = _attend(q[1:], k[:1], v[:1], target)
        else:
            foreground = _attend(q[1:], k[1:], v[1:])
        edited = torch.where(target[:, None], foreground, background)
        return torch.cat([_attend(q[:1], k[:1], v[:1]), edited])


class StableDiffusionCPAMPipeline(StableDiffusionEditingMixin, DiffusionPipeline):
    """Context-preserving object or background editing with adaptive mask refinement."""

    @torch.no_grad()
    def __call__(
        self,
        image,
        mask_image,
        prompt,
        *,
        num_inference_steps=50,
        guidance_scale=7.5,
        mask_scale=0.1,
        threshold=0.45,
        step_change_mask=1,
        step_query=7,
        layer_query=17,
        object_type="object",
        output_type="pil",
        return_dict=True,
    ):
        """
        Args:
            image (PIL.Image.Image or str): Input image or local path.
            mask_image (PIL.Image.Image or str): Binary mask with white pixels marking the object.
            prompt (str): Description of the desired edit.
            guidance_scale (float): Classifier-free guidance strength.
            mask_scale (float): Dilation relative to the square root of the mask area.
            threshold (float): Cutoff for the normalized cross-attention map.
            step_change_mask (int): First denoising step for mask refinement, starting at one.
            step_query (int): First zero-based step for foreground attention transfer.
            layer_query (int): First zero-based layer for foreground attention transfer.
            object_type (str): Select `object` or invert the selection with `background`.
            num_inference_steps (int): Number of DDIM steps for each inversion and denoising pass.
            output_type (str): Choose `pil`, `np`, `pt`, or `latent`.
            return_dict (bool): Return a structured output when enabled.

        Returns:
            StableDiffusionPipelineOutput or tuple containing the edited image and safety flags.
        """
        _check_prompt(prompt)
        if object_type not in ("object", "background"):
            raise ValueError("object_type must be object or background.")
        if not 0 <= threshold <= 1 or step_change_mask < 1:
            raise ValueError("Expected threshold in [0,1] and step_change_mask >= 1.")
        source = _mask(mask_image, 0)
        if object_type == "background":
            source, mask_scale = 1 - source, 0.001
        target = _expand(source, mask_scale)
        processor = _CPAM(
            source.to(self._execution_device),
            target.to(self._execution_device),
            threshold,
            step_change_mask,
            step_query,
            layer_query,
            guidance_scale,
        )
        pixels = F.interpolate(_image_tensor(_pil(image, "RGB")), (self._side, self._side))
        return self._edit([pixels], ["", "", prompt], processor, num_inference_steps, output_type, return_dict)

    def _denoise(self, scheduler, embeddings, processor, source):
        processor.token_end = max(2, int((processor.tokens != self.tokenizer.pad_token_id).sum()))
        target = source[0]
        for i, t in enumerate(self.progress_bar(scheduler.timesteps)):
            processor.step, processor.layer = i, 0
            batch = torch.cat([source[i], target, target])
            _, uncond, cond = self.unet(batch, t, encoder_hidden_states=embeddings).sample.chunk(3)
            noise = uncond + processor.guidance * (cond - uncond)
            target = scheduler.step(noise, t, target).prev_sample
        return target
