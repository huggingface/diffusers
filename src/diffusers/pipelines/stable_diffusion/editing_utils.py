from contextlib import contextmanager
from math import isqrt
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPImageProcessor, CLIPTextModel, CLIPTokenizer

from ...image_processor import VaeImageProcessor
from ...models import AutoencoderKL, UNet2DConditionModel
from ...schedulers import DDIMInverseScheduler, DDIMScheduler, KarrasDiffusionSchedulers
from .pipeline_output import StableDiffusionPipelineOutput
from .safety_checker import StableDiffusionSafetyChecker


def _pil(value, mode):
    if isinstance(value, Image.Image):
        return value.convert(mode)
    with Image.open(Path(value)) as image:
        return image.convert(mode)


def _mask(mask_image, threshold=127, size=None):
    image = _pil(mask_image, "L")
    if size:
        image = image.resize((size, size), Image.Resampling.NEAREST)
    mask = torch.from_numpy(np.asarray(image) > threshold).float()
    if not mask.any() or mask.all():
        raise ValueError("mask_image must contain both edited (white) and preserved (black) pixels.")
    return mask


def _expand(mask, scale):
    if not 0 <= scale <= 1:
        raise ValueError("mask_scale must be between 0 and 1.")
    kernel = int(mask.sum().sqrt().item() * scale)
    if kernel <= 1:
        return mask
    # Symmetric padding also reproduces the reference's extra pixel for even kernels.
    return F.max_pool2d(mask[None, None], kernel, stride=1, padding=kernel // 2)[0, 0]


def _project(mask, length):
    side = isqrt(length)
    return F.interpolate(mask[None, None], size=(side, side), mode="nearest").flatten().bool()


def _attend(q, k, v, keys=None):
    mask = None if keys is None else keys[None, None, None, :]
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


class EditingAttnProcessor:
    """Attention processor for the standard SD 1.5 transformer blocks."""

    def __init__(self, mask):
        self.mask = mask
        self.step = 0
        self.layer = 0

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, **kwargs):
        if attention_mask is not None:
            raise ValueError("External attention masks are unsupported.")
        cross = encoder_hidden_states is not None
        context = encoder_hidden_states if cross else hidden_states

        def heads(x):
            return x.unflatten(-1, (attn.heads, -1)).transpose(1, 2)

        q = heads(attn.to_q(hidden_states))
        k, v = heads(attn.to_k(context)), heads(attn.to_v(context))
        if cross:
            out = self.cross_attention(q, k, v)
            self.layer += 1
        else:
            out = self.self_attention(q, k, v)
        return attn.to_out[1](attn.to_out[0](out.transpose(1, 2).flatten(2)))

    def cross_attention(self, q, k, v):
        # Only the conditional edit branch receives text in the selected region.
        out = _attend(q, k, v)
        mask = _project(self.mask, q.size(2))
        background = _attend(q[-1:], k[:1], v[:1])
        out[-1:] = torch.where(mask[:, None], out[-1:], background)
        return out


@contextmanager
def _installed(unet, processor):
    original = unet.attn_processors
    processor.cross_count = sum(key.endswith("attn2.processor") for key in original)
    if not processor.cross_count:
        raise ValueError("Expected a Stable Diffusion UNet with cross-attention.")
    try:
        unet.set_attn_processor(processor)
        yield
    finally:
        unet.set_attn_processor(original.copy())


class StableDiffusionEditingMixin:
    """DDIM inversion and reconstruction shared by the three SD 1.5 editors."""

    model_cpu_offload_seq = "text_encoder->unet->vae"
    _optional_components = ["safety_checker", "feature_extractor"]
    _exclude_from_cpu_offload = ["safety_checker"]

    def __init__(
        self,
        vae: AutoencoderKL,
        text_encoder: CLIPTextModel,
        tokenizer: CLIPTokenizer,
        unet: UNet2DConditionModel,
        scheduler: KarrasDiffusionSchedulers,
        safety_checker: StableDiffusionSafetyChecker,
        feature_extractor: CLIPImageProcessor,
        requires_safety_checker: bool = True,
    ):
        super().__init__()
        if safety_checker is not None and feature_extractor is None:
            raise ValueError("An enabled safety checker requires a feature extractor.")
        self.register_modules(
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            unet=unet,
            scheduler=scheduler,
            safety_checker=safety_checker,
            feature_extractor=feature_extractor,
        )
        self.register_to_config(requires_safety_checker=requires_safety_checker)
        self.vae_scale_factor = 2 ** (len(vae.config.block_out_channels) - 1) if vae else 8
        self.image_processor = VaeImageProcessor(vae_scale_factor=self.vae_scale_factor)

    @property
    def _side(self):
        return self.unet.config.sample_size * self.vae_scale_factor

    def _embeddings(self, prompts):
        tokens = self.tokenizer(
            prompts,
            padding="max_length",
            truncation=True,
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt",
        ).input_ids
        return self.text_encoder(tokens.to(self._execution_device))[0].to(self.unet.dtype), tokens

    def invert(self, image, empty, scheduler):
        """Return DDIM inversion states in denoising order for one normalized image."""
        latent = self.vae.encode(image.to(self._execution_device, self.vae.dtype)).latent_dist.mean
        latent = (latent * self.vae.config.scaling_factor).to(self.unet.dtype)
        history = []
        for t in self.progress_bar(scheduler.timesteps):
            noise = self.unet(latent, t, encoder_hidden_states=empty).sample
            latent = scheduler.step(noise, t, latent).prev_sample
            history.append(latent)
        return history[::-1]

    def _edit(self, images, prompts, processor, steps, output_type, return_dict):
        if not isinstance(steps, int) or not 1 <= steps < 1000:
            raise ValueError("num_inference_steps must be an integer from 1 to 999.")
        if output_type not in ("pil", "np", "pt", "latent"):
            raise ValueError("output_type must be pil, np, pt or latent.")
        if (
            self.unet.config.in_channels != 4
            or self.unet.config.cross_attention_dim == 1024
            or self.unet.config.addition_embed_type
        ):
            raise ValueError("Use a standard SD 1.5 checkpoint, without an inpainting or XL UNet.")
        # Keep the caller's scheduler and processors intact, including when inference fails.
        scheduler = DDIMScheduler.from_config(
            self.scheduler.config,
            num_train_timesteps=1000,
            prediction_type="epsilon",
            timestep_spacing="leading",
            beta_start=0.00085,
            beta_end=0.012,
            beta_schedule="scaled_linear",
            clip_sample=False,
            set_alpha_to_one=False,
            steps_offset=1,
        )
        inverse = DDIMInverseScheduler.from_config(scheduler.config)
        inverse.set_timesteps(steps)
        scheduler.set_timesteps(steps)
        try:
            embeddings, tokens = self._embeddings(prompts)
            processor.tokens = tokens[-1]
            histories = [self.invert(image, embeddings[:1], inverse) for image in images]
            with _installed(self.unet, processor):
                latent = self._denoise(scheduler, embeddings, processor, *histories)
            flags = None
            result = latent
            if output_type != "latent":
                decoded = self.vae.decode(latent.to(self.vae.dtype) / self.vae.config.scaling_factor).sample
                if self.safety_checker is not None:
                    images = self.image_processor.postprocess(decoded, output_type="pil")
                    features = self.feature_extractor(images, return_tensors="pt").pixel_values
                    decoded, flags = self.safety_checker(
                        images=decoded, clip_input=features.to(self._execution_device, embeddings.dtype)
                    )
                result = self.image_processor.postprocess(
                    decoded,
                    output_type=output_type,
                    do_denormalize=None if flags is None else [not flag for flag in flags],
                )
            if not return_dict:
                return result, flags
            return StableDiffusionPipelineOutput(images=result, nsfw_content_detected=flags)
        finally:
            self.maybe_free_model_hooks()


def _image_tensor(image):
    pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None]
    return pixels.float() / 127.5 - 1


def _check_prompt(prompt):
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("A non-empty edit prompt is required.")
