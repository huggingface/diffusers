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

from ...models import AutoencoderKLFlux2, Flux3AnyFlow2Transformer2DModel
from ...modular_pipelines.flux3.decoders import Flux3DecodeStep
from ...modular_pipelines.flux3.encoders import Flux3TextEncoderStep
from ...modular_pipelines.flux3.image_processor import Flux3ImageProcessor
from ...modular_pipelines.flux3.prompt_upsampler import upsample_prompt
from ...schedulers import FlowMapEulerDiscreteScheduler
from ...utils import logging, replace_example_docstring
from ...utils.torch_utils import randn_tensor
from ..flux.pipeline_output import FluxPipelineOutput
from ..pipeline_utils import DiffusionPipeline


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name

EXAMPLE_DOC_STRING = """
    Examples:
        ```py
        >>> import torch
        >>> from diffusers import (
        ...     FlowMapEulerDiscreteScheduler,
        ...     Flux3AnyFlow2Pipeline,
        ...     Flux3AnyFlow2Transformer2DModel,
        ... )

        >>> model_id = "black-forest-labs/FLUX.3-klein-base"
        >>> transformer = Flux3AnyFlow2Transformer2DModel.from_pretrained(
        ...     model_id, subfolder="transformer", torch_dtype=torch.bfloat16
        ... )
        >>> transformer.setup_continuous_basis_model(num_horizon_basis=128, shift=6.93)
        >>> # Load the converted AnyFlow 2.0 FLUX.3-Klein-Base 4-step LoRA adapter before inference.
        >>> pipe = Flux3AnyFlow2Pipeline.from_pretrained(
        ...     model_id,
        ...     transformer=transformer,
        ...     scheduler=FlowMapEulerDiscreteScheduler(num_train_timesteps=1, shift=6.93),
        ...     torch_dtype=torch.bfloat16,
        ... ).to("cuda")
        >>> image = pipe(
        ...     prompt="A red fox in fresh snow at dawn",
        ...     height=1024,
        ...     width=1024,
        ...     num_inference_steps=4,
        ...     generator=torch.Generator("cpu").manual_seed(1),
        ... ).images[0]
        >>> image.save("flux3_anyflow2.png")
        ```
"""


class Flux3AnyFlow2Pipeline(DiffusionPipeline):
    """
    Pipeline for 4-step text-to-image generation with FLUX.3 distilled via AnyFlow 2.0.

    Uses [`Flux3AnyFlow2Transformer2DModel`] (with an [`AnyFlow2CurvatureHead`]) and
    [`FlowMapEulerDiscreteScheduler`], preserving each caption's native unpadded length during transformer forward
    passes.

    Args:
        transformer ([`Flux3AnyFlow2Transformer2DModel`]):
            FLUX.3 transformer equipped with an AnyFlow 2.0 curvature head.
        scheduler ([`FlowMapEulerDiscreteScheduler`]):
            Flow-map Euler scheduler configured with the FLUX.3 shift (default `shift=6.93`, `num_train_timesteps=1`).
        vae ([`AutoencoderKLFlux2`], *optional*):
            FLUX.2/3 VAE for decoding latents.
        tokenizer (*optional*):
            Processor/tokenizer for Qwen3-VL text encoding.
        text_encoder (*optional*):
            Qwen3-VL text encoder.
        prompt_upsampler (*optional*):
            Optional prompt upsampler model.
        prompt_upsampler_processor (*optional*):
            Processor for `prompt_upsampler`.
    """

    model_cpu_offload_seq = "prompt_upsampler->text_encoder->transformer->vae"
    _optional_components = ["vae", "tokenizer", "text_encoder", "prompt_upsampler", "prompt_upsampler_processor"]

    def __init__(
        self,
        transformer: Flux3AnyFlow2Transformer2DModel,
        scheduler: FlowMapEulerDiscreteScheduler,
        vae: Optional[AutoencoderKLFlux2] = None,
        tokenizer=None,
        text_encoder=None,
        prompt_upsampler=None,
        prompt_upsampler_processor=None,
    ):
        super().__init__()
        self.register_modules(
            transformer=transformer,
            scheduler=scheduler,
            vae=vae,
            tokenizer=tokenizer,
            text_encoder=text_encoder,
            prompt_upsampler=prompt_upsampler,
            prompt_upsampler_processor=prompt_upsampler_processor,
        )
        self.image_processor = Flux3ImageProcessor()

    def check_inputs(
        self,
        prompt: Optional[Union[str, List[str]]],
        height: int,
        width: int,
        prompt_embeds: Optional[List[torch.Tensor]] = None,
        sigmas: Optional[List[float]] = None,
        timesteps: Optional[List[float]] = None,
    ) -> None:
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(f"`height` and `width` must be divisible by 16, got ({height}, {width}).")
        if prompt is not None and prompt_embeds is not None:
            raise ValueError("Cannot pass both `prompt` and `prompt_embeds`.")
        if prompt is None and prompt_embeds is None:
            raise ValueError("Must provide either `prompt` or `prompt_embeds`.")
        if sigmas is not None and timesteps is not None:
            raise ValueError("Cannot pass both `sigmas` and `timesteps`.")

    def encode_prompt(
        self,
        prompt: Union[str, List[str]],
        device: Optional[torch.device] = None,
        max_sequence_length: int = 4096,
    ) -> List[torch.Tensor]:
        device = device or self._execution_device
        prompts = [prompt] if isinstance(prompt, str) else list(prompt)
        if self.prompt_upsampler is not None:
            prompts = [
                upsample_prompt(self.prompt_upsampler, self.prompt_upsampler_processor, request=p) for p in prompts
            ]
        return [
            Flux3TextEncoderStep._get_qwen3_vl_prompt_embeds(
                self.text_encoder,
                self.tokenizer,
                p,
                device=device,
                max_sequence_length=max_sequence_length,
            )[0].detach()
            for p in prompts
        ]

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
        shape = (batch_size, self.transformer.config.in_channels, height // 16, width // 16)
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
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        prompt_embeds: Optional[List[torch.Tensor]] = None,
        latents: Optional[torch.Tensor] = None,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        max_sequence_length: int = 4096,
        output_type: str = "pil",
        return_dict: bool = True,
    ) -> Union[FluxPipelineOutput, Tuple]:
        """
        Invoke the FLUX.3 AnyFlow 2.0 pipeline for generation.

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
            generator (`torch.Generator` or `List[torch.Generator]`, *optional*):
                Generator for deterministic noise sampling.
            prompt_embeds (`List[torch.Tensor]`, *optional*):
                List of unpadded per-sample text embeddings `[seq_i, dim]`.
            latents (`torch.Tensor`, *optional*):
                Optional initial 4D latents of shape `(B, C, H // 16, W // 16)`.
            attention_kwargs (`dict`, *optional*):
                Extra kwargs forwarded to the transformer's attention processors.
            max_sequence_length (`int`, defaults to `4096`):
                Maximum Qwen3-VL token length.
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
            sigmas=sigmas,
            timesteps=timesteps,
        )

        device = self._execution_device
        if prompt_embeds is None:
            prompt_embeds = self.encode_prompt(prompt=prompt, device=device, max_sequence_length=max_sequence_length)
        elif isinstance(prompt_embeds, torch.Tensor):
            prompt_embeds = [prompt_embeds[i] for i in range(prompt_embeds.shape[0])]

        batch_size = len(prompt_embeds)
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
        image_ids = torch.zeros(latent_h * latent_w, 4, device=device)
        grid = torch.meshgrid(
            torch.arange(latent_h, device=device), torch.arange(latent_w, device=device), indexing="ij"
        )
        image_ids[:, 1:3] = torch.stack(grid, dim=-1).reshape(-1, 2).float() * 0.5
        flow_map_cfg = bool(getattr(self.transformer.config, "flow_map", False))

        with self.progress_bar(total=len(sigma_schedule) - 1) as progress_bar:
            for t_sigma, r_sigma in zip(sigma_schedule[:-1], sigma_schedule[1:]):
                tokens = latents.to(dtype).flatten(2).transpose(1, 2)
                sample_preds = []
                for idx, text in enumerate(prompt_embeds):
                    text_dev = text.to(device=device, dtype=dtype)
                    text_ids = torch.zeros(text_dev.shape[0], 4, device=device)
                    text_ids[:, 3] = torch.arange(text_dev.shape[0], device=device)
                    t_item = t_sigma.expand(1)
                    r_item = r_sigma.expand(1)
                    pred = self.transformer(
                        hidden_states=tokens[idx : idx + 1],
                        encoder_hidden_states=text_dev[None],
                        timestep=t_item,
                        r_timestep=r_item,
                        target_timestep=t_item if flow_map_cfg else None,
                        img_ids=image_ids,
                        txt_ids=text_ids,
                        attention_kwargs=attention_kwargs,
                        return_dict=False,
                    )[0]
                    sample_preds.append(pred)
                velocity = (
                    torch.cat(sample_preds, dim=0)
                    .reshape(batch_size, latent_h, latent_w, channels)
                    .permute(0, 3, 1, 2)
                )
                latents = self.scheduler.step(
                    velocity.float(), t_sigma, latents, r_timestep=r_sigma, return_dict=False
                )[0]
                progress_bar.update()

        if output_type == "latent":
            images = latents
        else:
            with torch.autocast(latents.device.type, enabled=False):
                mean = self.vae.bn.running_mean.view(1, -1, 1, 1).to(latents)
                std = (self.vae.bn.running_var + self.vae.config.batch_norm_eps).sqrt().view(1, -1, 1, 1).to(latents)
                unpatchified = Flux3DecodeStep._unpatchify_latents(latents.float() * std + mean)
                decoded = self.vae.decode(unpatchified.to(self.vae.dtype), return_dict=False)[0]
            images = self.image_processor.postprocess(decoded, output_type=output_type)

        self.maybe_free_model_hooks()

        if not return_dict:
            return (images,)
        return FluxPipelineOutput(images=images)
