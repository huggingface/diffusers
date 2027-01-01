# Copyright 2026 The AnyFlow Team, NVIDIA Corp., and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5TokenizerFast

from ...image_processor import VaeImageProcessor
from ...models import AutoencoderKL, Flux1AnyFlow2Transformer2DModel
from ...schedulers import FlowMapEulerDiscreteScheduler
from ...utils import logging, replace_example_docstring
from ...utils.torch_utils import randn_tensor
from ..flux.pipeline_flux import FluxPipeline
from ..flux.pipeline_output import FluxPipelineOutput
from ..pipeline_utils import DiffusionPipeline


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name

EXAMPLE_DOC_STRING = """
    Examples:
        ```py
        >>> import torch
        >>> from diffusers import (
        ...     FlowMapEulerDiscreteScheduler,
        ...     Flux1AnyFlow2Pipeline,
        ...     Flux1AnyFlow2Transformer2DModel,
        ... )

        >>> model_id = "black-forest-labs/FLUX.1-dev"
        >>> transformer = Flux1AnyFlow2Transformer2DModel.from_pretrained(
        ...     model_id, subfolder="transformer", torch_dtype=torch.bfloat16
        ... )
        >>> transformer.setup_continuous_basis_model(num_horizon_basis=128, shift=3.2)
        >>> # Load the converted AnyFlow 2.0 FLUX.1-Dev 4-step LoRA adapter before inference.
        >>> pipe = Flux1AnyFlow2Pipeline.from_pretrained(
        ...     model_id,
        ...     transformer=transformer,
        ...     scheduler=FlowMapEulerDiscreteScheduler(num_train_timesteps=1, shift=3.2),
        ...     torch_dtype=torch.bfloat16,
        ... ).to("cuda")
        >>> image = pipe(
        ...     prompt="A cat holding a sign that says hello world",
        ...     height=1024,
        ...     width=1024,
        ...     num_inference_steps=4,
        ...     generator=torch.Generator("cpu").manual_seed(1),
        ... ).images[0]
        >>> image.save("flux1_anyflow2.png")
        ```
"""


class Flux1AnyFlow2Pipeline(DiffusionPipeline):
    """
    Pipeline for 4-step text-to-image generation with FLUX.1-dev distilled via AnyFlow 2.0.

    Uses [`Flux1AnyFlow2Transformer2DModel`] (with an [`AnyFlow2CurvatureHead`]) and
    [`FlowMapEulerDiscreteScheduler`] to integrate interval-averaged velocities in 4 steps without classifier-free
    guidance.

    Args:
        transformer ([`Flux1AnyFlow2Transformer2DModel`]):
            FLUX.1 transformer equipped with an AnyFlow 2.0 curvature head.
        scheduler ([`FlowMapEulerDiscreteScheduler`]):
            Flow-map Euler scheduler configured with the FLUX.1 shift (default `shift=3.2`, `num_train_timesteps=1`).
        vae ([`AutoencoderKL`], *optional*):
            Variational Auto-Encoder model to decode latent images.
        tokenizer ([`CLIPTokenizer`], *optional*):
            CLIP tokenizer for pooled text conditioning.
        tokenizer_2 ([`T5TokenizerFast`], *optional*):
            T5 tokenizer for sequence text conditioning.
        text_encoder ([`CLIPTextModel`], *optional*):
            CLIP text encoder.
        text_encoder_2 ([`T5EncoderModel`], *optional*):
            T5 text encoder.
    """

    model_cpu_offload_seq = "text_encoder->text_encoder_2->transformer->vae"
    _optional_components = ["vae", "tokenizer", "tokenizer_2", "text_encoder", "text_encoder_2"]

    def __init__(
        self,
        transformer: Flux1AnyFlow2Transformer2DModel,
        scheduler: FlowMapEulerDiscreteScheduler,
        vae: Optional[AutoencoderKL] = None,
        tokenizer: Optional[CLIPTokenizer] = None,
        tokenizer_2: Optional[T5TokenizerFast] = None,
        text_encoder: Optional[CLIPTextModel] = None,
        text_encoder_2: Optional[T5EncoderModel] = None,
    ):
        super().__init__()
        self.register_modules(
            transformer=transformer,
            scheduler=scheduler,
            vae=vae,
            tokenizer=tokenizer,
            tokenizer_2=tokenizer_2,
            text_encoder=text_encoder,
            text_encoder_2=text_encoder_2,
        )
        self.vae_scale_factor = 2 ** (len(self.vae.config.block_out_channels) - 1) if self.vae is not None else 8
        self.image_processor = VaeImageProcessor(vae_scale_factor=self.vae_scale_factor)

    def check_inputs(
        self,
        prompt: Optional[Union[str, List[str]]],
        height: int,
        width: int,
        prompt_embeds: Optional[torch.Tensor] = None,
        pooled_prompt_embeds: Optional[torch.Tensor] = None,
        sigmas: Optional[List[float]] = None,
        timesteps: Optional[List[float]] = None,
    ) -> None:
        if height % (self.vae_scale_factor * 2) != 0 or width % (self.vae_scale_factor * 2) != 0:
            raise ValueError(
                f"`height` and `width` must be divisible by {self.vae_scale_factor * 2}, got ({height}, {width})."
            )
        if prompt is not None and prompt_embeds is not None:
            raise ValueError("Cannot pass both `prompt` and `prompt_embeds`.")
        if prompt is None and prompt_embeds is None:
            raise ValueError("Must provide either `prompt` or `prompt_embeds`.")
        if prompt_embeds is not None and pooled_prompt_embeds is None:
            raise ValueError("`pooled_prompt_embeds` must be provided when `prompt_embeds` is passed.")
        if sigmas is not None and timesteps is not None:
            raise ValueError("Cannot pass both `sigmas` and `timesteps`.")

    def encode_prompt(
        self,
        prompt: Union[str, List[str]],
        device: Optional[torch.device] = None,
        max_sequence_length: int = 512,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = device or self._execution_device
        prompts = [prompt] if isinstance(prompt, str) else list(prompt)
        clip_ids = self.tokenizer(
            prompts,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).input_ids.to(device)
        t5_ids = self.tokenizer_2(
            prompts,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            return_tensors="pt",
        ).input_ids.to(device)
        pooled_prompt_embeds = self.text_encoder(clip_ids, output_hidden_states=False).pooler_output.detach()
        prompt_embeds = self.text_encoder_2(t5_ids, output_hidden_states=False)[0].detach()
        return prompt_embeds, pooled_prompt_embeds

    def prepare_latents(
        self,
        batch_size: int,
        height: int,
        width: int,
        device: torch.device,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if latents is not None:
            return latents.to(device=device, dtype=torch.float32)
        channels = self.transformer.config.in_channels // 4
        shape = (batch_size, channels, height // self.vae_scale_factor, width // self.vae_scale_factor)
        return randn_tensor(shape, generator=generator, device=torch.device("cpu"), dtype=torch.float32).to(device)

    @torch.no_grad()
    @replace_example_docstring(EXAMPLE_DOC_STRING)
    def __call__(
        self,
        prompt: Optional[Union[str, List[str]]] = None,
        height: int = 1024,
        width: int = 1024,
        num_inference_steps: int = 4,
        sigmas: Optional[List[float]] = None,
        timesteps: Optional[List[float]] = None,
        guidance_scale: float = 3.5,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        prompt_embeds: Optional[torch.Tensor] = None,
        pooled_prompt_embeds: Optional[torch.Tensor] = None,
        latents: Optional[torch.Tensor] = None,
        joint_attention_kwargs: Optional[Dict[str, Any]] = None,
        max_sequence_length: int = 512,
        output_type: str = "pil",
        return_dict: bool = True,
    ) -> Union[FluxPipelineOutput, Tuple]:
        """
        Invoke the FLUX.1 AnyFlow 2.0 pipeline for generation.

        Args:
            prompt (`str` or `List[str]`, *optional*):
                Prompt or prompts guiding image generation.
            height (`int`, defaults to `1024`):
                Output image height in pixels.
            width (`int`, defaults to `1024`):
                Output image width in pixels.
            num_inference_steps (`int`, defaults to `4`):
                Number of flow-map denoising steps.
            sigmas (`List[float]`, *optional*):
                Optional custom sigma schedule.
            timesteps (`List[float]`, *optional*):
                Optional custom timestep schedule.
            guidance_scale (`float`, defaults to `3.5`):
                Embedded guidance value passed to FLUX.1's guidance embedder (no CFG double forward).
            generator (`torch.Generator` or `List[torch.Generator]`, *optional*):
                Generator for deterministic noise sampling.
            prompt_embeds (`torch.Tensor`, *optional*):
                Precomputed T5 text embeddings.
            pooled_prompt_embeds (`torch.Tensor`, *optional*):
                Precomputed CLIP pooled text embeddings.
            latents (`torch.Tensor`, *optional*):
                Optional initial 4D latents of shape `(B, C, H // 8, W // 8)`.
            joint_attention_kwargs (`dict`, *optional*):
                Extra kwargs forwarded to the transformer's attention processors.
            max_sequence_length (`int`, defaults to `512`):
                Maximum T5 token length.
            output_type (`str`, defaults to `"pil"`):
                Output format (`"pil"`, `"np"`, `"pt"`, or `"latent"`).
            return_dict (`bool`, defaults to `True`):
                Whether to return a [`FluxPipelineOutput`] or a plain tuple.

        Examples:

        Returns:
            [`FluxPipelineOutput`] or `tuple`:
                Generated images.
        """
        self.check_inputs(
            prompt=prompt,
            height=height,
            width=width,
            prompt_embeds=prompt_embeds,
            pooled_prompt_embeds=pooled_prompt_embeds,
            sigmas=sigmas,
            timesteps=timesteps,
        )

        device = self._execution_device
        if prompt_embeds is None:
            prompt_embeds, pooled_prompt_embeds = self.encode_prompt(
                prompt=prompt, device=device, max_sequence_length=max_sequence_length
            )

        batch_size = prompt_embeds.shape[0]
        latents = self.prepare_latents(batch_size, height, width, device, generator, latents)
        channels, latent_h, latent_w = latents.shape[1], latents.shape[2], latents.shape[3]

        self.scheduler.set_timesteps(
            num_inference_steps=num_inference_steps if (sigmas is None and timesteps is None) else None,
            device=device,
            sigmas=sigmas,
            timesteps=timesteps,
        )
        sigma_schedule = self.scheduler.sigmas.to(device=device, dtype=torch.float32)

        dtype = self.transformer.dtype
        prompt_embeds = prompt_embeds.to(device=device, dtype=dtype)
        pooled_prompt_embeds = pooled_prompt_embeds.to(device=device, dtype=dtype)
        image_ids = FluxPipeline._prepare_latent_image_ids(batch_size, latent_h // 2, latent_w // 2, device, dtype)
        text_ids = torch.zeros(prompt_embeds.shape[1], 3, device=device, dtype=dtype)
        guidance = torch.full((batch_size,), guidance_scale, device=device, dtype=dtype)

        with self.progress_bar(total=len(sigma_schedule) - 1) as progress_bar:
            for t_sigma, r_sigma in zip(sigma_schedule[:-1], sigma_schedule[1:]):
                packed = FluxPipeline._pack_latents(latents.to(dtype), batch_size, channels, latent_h, latent_w)
                with self.transformer.cache_context("cond", timestep=t_sigma):
                    noise_pred = self.transformer(
                        hidden_states=packed,
                        encoder_hidden_states=prompt_embeds,
                        pooled_projections=pooled_prompt_embeds,
                        timestep=t_sigma.expand(batch_size),
                        r_timestep=r_sigma.expand(batch_size),
                        img_ids=image_ids,
                        txt_ids=text_ids,
                        guidance=guidance,
                        joint_attention_kwargs=joint_attention_kwargs,
                        return_dict=False,
                    )[0]
                velocity = FluxPipeline._unpack_latents(
                    noise_pred,
                    latent_h * self.vae_scale_factor,
                    latent_w * self.vae_scale_factor,
                    self.vae_scale_factor,
                )
                latents = self.scheduler.step(
                    velocity.float(), t_sigma, latents, r_timestep=r_sigma, return_dict=False
                )[0]
                progress_bar.update()

        if output_type == "latent":
            images = latents
        else:
            with torch.autocast(latents.device.type, enabled=False):
                decoded = self.vae.decode(
                    latents.to(self.vae.dtype) / self.vae.config.scaling_factor + self.vae.config.shift_factor,
                    return_dict=False,
                )[0]
            images = self.image_processor.postprocess(decoded, output_type=output_type)

        self.maybe_free_model_hooks()

        if not return_dict:
            return (images,)
        return FluxPipelineOutput(images=images)
