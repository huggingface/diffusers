# Copyright 2026 Black Forest Labs and The HuggingFace Team. All rights reserved.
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


import torch

from ...models import Flux3Transformer2DModel
from ...utils import logging
from ..modular_pipeline import ModularPipelineBlocks, PipelineState
from ..modular_pipeline_utils import ComponentSpec, InputParam, OutputParam, repeat_tensor_to_batch_size
from .modular_pipeline import Flux3ModularPipeline


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


class Flux3TextInputStep(ModularPipelineBlocks):
    model_name = "flux3"

    @property
    def description(self) -> str:
        return (
            "This step:\n"
            "  1. Determines `batch_size` from `prompt_embeds` and the compute `dtype` from the transformer\n"
            "  2. Ensures all text embeddings have consistent batch sizes (batch_size * num_images_per_prompt)"
        )

    @property
    def expected_components(self) -> list[ComponentSpec]:
        return [ComponentSpec("transformer", Flux3Transformer2DModel)]

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam.template("num_images_per_prompt"),
            InputParam(
                "prompt_embeds",
                required=True,
                kwargs_type="denoiser_input_fields",
                type_hint=torch.Tensor,
                description="Pre-generated text embeddings. Can be generated from text_encoder step.",
            ),
            InputParam(
                "negative_prompt_embeds",
                required=False,
                kwargs_type="denoiser_input_fields",
                type_hint=torch.Tensor,
                description="Pre-generated negative text embeddings. Can be generated from text_encoder step.",
            ),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [
            OutputParam(
                "batch_size",
                type_hint=int,
                description="Number of prompts, the final batch size of model inputs should be batch_size * num_images_per_prompt",
            ),
            OutputParam(
                "dtype",
                type_hint=torch.dtype,
                description="Data type of model tensor inputs (the transformer's dtype)",
            ),
            OutputParam(
                "prompt_embeds",
                type_hint=torch.Tensor,
                kwargs_type="denoiser_input_fields",
                description="Text embeddings used to guide the image generation",
            ),
            OutputParam(
                "negative_prompt_embeds",
                type_hint=torch.Tensor,
                kwargs_type="denoiser_input_fields",
                description="Negative text embeddings used to guide the image generation",
            ),
        ]

    @torch.no_grad()
    def __call__(self, components: Flux3ModularPipeline, state: PipelineState) -> PipelineState:
        block_state = self.get_block_state(state)

        block_state.batch_size = block_state.prompt_embeds.shape[0]
        # the denoiser consumes every tensor this chain prepares, so its dtype is the compute dtype:
        # the text encoder may run in a different precision (e.g. a bf16 encoder with an fp32 transformer)
        block_state.dtype = components.transformer.dtype

        block_state.prompt_embeds = repeat_tensor_to_batch_size(
            "prompt_embeds", block_state.prompt_embeds, block_state.batch_size, block_state.num_images_per_prompt
        ).to(block_state.dtype)

        if block_state.negative_prompt_embeds is not None:
            block_state.negative_prompt_embeds = repeat_tensor_to_batch_size(
                "negative_prompt_embeds",
                block_state.negative_prompt_embeds,
                block_state.batch_size,
                block_state.num_images_per_prompt,
            ).to(block_state.dtype)
        elif components.requires_unconditional_embeds:
            raise ValueError(
                "The guider needs unconditional embeddings but `negative_prompt_embeds` is None. Pass `negative_prompt` "
                "(an empty string for plain classifier-free guidance) to the text encoder step, or disable the guider."
            )

        self.set_block_state(state, block_state)
        return components, state


class Flux3DistilledTextInputStep(ModularPipelineBlocks):
    model_name = "flux3-distilled"

    @property
    def description(self) -> str:
        return (
            "This step:\n"
            "  1. Determines `batch_size` from `prompt_embeds` and the compute `dtype` from the transformer\n"
            "  2. Repeats the text embeddings to the batch size (batch_size * num_images_per_prompt)\n"
            "For the step-distilled FLUX.3 model, which samples without classifier-free guidance (no negative "
            "embeddings)."
        )

    @property
    def expected_components(self) -> list[ComponentSpec]:
        return [ComponentSpec("transformer", Flux3Transformer2DModel)]

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam.template("num_images_per_prompt"),
            InputParam(
                "prompt_embeds",
                required=True,
                kwargs_type="denoiser_input_fields",
                type_hint=torch.Tensor,
                description="Pre-generated text embeddings. Can be generated from text_encoder step.",
            ),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [
            OutputParam(
                "batch_size",
                type_hint=int,
                description="Number of prompts, the final batch size of model inputs should be batch_size * num_images_per_prompt",
            ),
            OutputParam(
                "dtype",
                type_hint=torch.dtype,
                description="Data type of model tensor inputs (the transformer's dtype)",
            ),
            OutputParam(
                "prompt_embeds",
                type_hint=torch.Tensor,
                kwargs_type="denoiser_input_fields",
                description="Text embeddings used to guide the image generation",
            ),
        ]

    @torch.no_grad()
    def __call__(self, components: Flux3ModularPipeline, state: PipelineState) -> PipelineState:
        block_state = self.get_block_state(state)

        block_state.batch_size = block_state.prompt_embeds.shape[0]
        # the denoiser consumes every tensor this chain prepares, so its dtype is the compute dtype
        block_state.dtype = components.transformer.dtype

        block_state.prompt_embeds = repeat_tensor_to_batch_size(
            "prompt_embeds", block_state.prompt_embeds, block_state.batch_size, block_state.num_images_per_prompt
        ).to(block_state.dtype)

        self.set_block_state(state, block_state)
        return components, state


class Flux3ImageCondInputStep(ModularPipelineBlocks):
    model_name = "flux3"

    @property
    def description(self) -> str:
        return (
            "Step that expands the reference image latents to the final batch size and sets the generation "
            "`height`/`width` when not provided: the first reference image's own size (its padded canvas for a "
            "single reference, which the decode step crops back). A given size is used as is, without the crop-back."
        )

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam(
                "image_cond_latents",
                required=True,
                type_hint=list[torch.Tensor],
                description="Normalized packed latents of the reference images, one tensor of shape (B, C, height_i//16, width_i//16) per image",
            ),
            InputParam(
                "height",
                type_hint=int,
                description="The height in pixels of the generated image; defaults to the first reference image's "
                "own height",
            ),
            InputParam(
                "width",
                type_hint=int,
                description="The width in pixels of the generated image; defaults to the first reference image's "
                "own width",
            ),
            InputParam(
                "reference_crop",
                type_hint=list[tuple[int, int, int, int] | None] | None,
                description="Per reference, the box of the reference inside its padded canvas or None, from the "
                "preprocess step",
            ),
            InputParam.template("num_images_per_prompt"),
            InputParam("batch_size", required=True, type_hint=int),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [
            OutputParam(
                "image_cond_latents",
                type_hint=list[torch.Tensor],
                description="Normalized packed latents of the reference images, expanded to the final batch size",
            ),
            OutputParam("height", type_hint=int, description="The height in pixels of the generated image"),
            OutputParam("width", type_hint=int, description="The width in pixels of the generated image"),
            OutputParam(
                "reference_crop",
                type_hint=list[tuple[int, int, int, int] | None] | None,
                description="The crop-back boxes for the decode step; None when the generation size was given",
            ),
        ]

    @torch.no_grad()
    def __call__(self, components: Flux3ModularPipeline, state: PipelineState) -> PipelineState:
        block_state = self.get_block_state(state)

        # the generation size defaults to the first (prepared) reference's own size; a given size is used as is and
        # disables the crop-back of a padded reference
        multiple_of = components.vae_scale_factor * 2
        latent_height, latent_width = block_state.image_cond_latents[0].shape[-2:]
        if block_state.height is not None or block_state.width is not None:
            block_state.reference_crop = None
        block_state.height = block_state.height or latent_height * multiple_of
        block_state.width = block_state.width or latent_width * multiple_of

        block_state.image_cond_latents = [
            repeat_tensor_to_batch_size(
                "image_cond_latents", latents, block_state.batch_size, block_state.num_images_per_prompt
            )
            for latents in block_state.image_cond_latents
        ]

        self.set_block_state(state, block_state)
        return components, state
