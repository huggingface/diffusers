# Copyright 2026 Ideogram AI and The HuggingFace Team. All rights reserved.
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


from ...utils import logging
from ..modular_pipeline import AutoPipelineBlocks, SequentialPipelineBlocks
from ..modular_pipeline_utils import InsertableDict, OutputParam
from .before_denoise import (
    Ideogram46ImageConditionedPrepareAdditionalInputsStep,
    Ideogram46ImageConditionedPrepareLatentsStep,
    Ideogram46PrepareAdditionalInputsStep,
    Ideogram46PrepareLatentsStep,
    Ideogram46SetTimestepsStep,
    Ideogram46TextInputsStep,
)
from .decoders import Ideogram46DecodeStep, Ideogram46ImageConditionedDecodeStep, Ideogram46SnapbackStep
from .denoise import Ideogram46AfterDenoiseStep, Ideogram46DenoiseStep
from .encoders import (
    Ideogram46ImageConditionedTextEncoderStep,
    Ideogram46ReferenceImageEncoderStep,
    Ideogram46TextEncoderStep,
)
from .prompt_upsampler import Ideogram46ImageConditionedPromptUpsampleStep, Ideogram46PromptUpsampleStep


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


###
### Encoders
###


# auto_docstring
class Ideogram46AutoReferenceImageEncoderStep(AutoPipelineBlocks):
    """
    Reference image encoder step for edits.
       - `Ideogram46ReferenceImageEncoderStep` is used when `reference_images` is provided.
       - If `reference_images` is not provided, step will be skipped.

      Components:
          vae (`AutoencoderKLFlux2`) image_processor (`VaeImageProcessor`)

      Inputs:
          reference_images (`list`, *optional*):
              The reference images of the edit: a list of PIL images shared by every prompt, or one list of PIL images
              per prompt.
          height (`int`, *optional*):
              The height in pixels of the generated image.
          width (`int`, *optional*):
              The width in pixels of the generated image.

      Outputs:
          reference_latents (`list`):
              The normalized latents of each reference image, one (1, C, H, W) tensor per image: a flat list when the
              prompts share the references, one list per prompt otherwise.
          height (`int`):
              Output height (from the references if not given).
          width (`int`):
              Output width (from the references if not given).
          output_size (`tuple`):
              (width, height) to resize the decoded image to, or None.
    """

    model_name = "ideogram4_6"

    block_classes = [Ideogram46ReferenceImageEncoderStep]
    block_names = ["reference_image_encoder"]
    block_trigger_inputs = ["reference_images"]

    @property
    def description(self) -> str:
        return (
            "Reference image encoder step for edits.\n"
            " - `Ideogram46ReferenceImageEncoderStep` is used when `reference_images` is provided.\n"
            " - If `reference_images` is not provided, step will be skipped."
        )


# auto_docstring
class Ideogram46AutoPromptUpsampleStep(AutoPipelineBlocks):
    """
    Prompt upsampling with Ideogram's magic-prompt LoRA, run as its own pipeline before the main one. Load the LoRA
    onto the text encoder and switch it on while upsampling, off while generating.
       - `Ideogram46ImageConditionedPromptUpsampleStep` is used when `reference_images` is provided (an edit).
       - `Ideogram46PromptUpsampleStep` is used otherwise (text-to-image).

      Components:
          text_encoder (`Qwen3VLModel`): The Qwen3-VL text encoder, with the LoRA loaded. prompt_enhancer_head
          (`Ideogram46PromptEnhancerHead`): The Qwen3-VL LM head, grafted onto the text encoder for prompt upsampling.
          [pretrained_model_name_or_path=diffusers/qwen3-vl-8b-instruct-lm-head] processor (`Qwen3VLProcessor`): The
          Qwen3-VL processor that builds the LoRA's chat prompts.
          [pretrained_model_name_or_path=Qwen/Qwen3-VL-8B-Instruct]

      Inputs:
          prompt (`str`):
              The edit prompt (a single one).
          reference_images (`list`, *optional*):
              The reference images of the edit, a list of PIL images.
          temperature (`float`, *optional*, defaults to 0.7):
              Sampling temperature of the LoRA; 0 for greedy decoding.
          top_p (`float`, *optional*, defaults to 0.8):
              Top-p sampling.
          top_k (`int`, *optional*, defaults to 20):
              Top-k sampling.
          max_new_tokens (`int`, *optional*, defaults to 2048):
              The most tokens each LoRA response may have; a longer one raises.
          generator (`Generator`, *optional*):
              Torch generator for deterministic generation.
          height (`int`, *optional*):
              The height in pixels of the generated image.
          width (`int`, *optional*):
              The width in pixels of the generated image.

      Outputs:
          prompt (`list`):
              The edit's JSON instruction caption.
    """

    model_name = "ideogram4_6"

    block_classes = [Ideogram46ImageConditionedPromptUpsampleStep, Ideogram46PromptUpsampleStep]
    block_names = ["image_conditioned", "text2image"]
    block_trigger_inputs = ["reference_images", None]

    @property
    def description(self) -> str:
        return (
            "Prompt upsampling with Ideogram's magic-prompt LoRA, run as its own pipeline before the main one. Load "
            "the LoRA onto the text encoder and switch it on while upsampling, off while generating.\n"
            " - `Ideogram46ImageConditionedPromptUpsampleStep` is used when `reference_images` is provided (an "
            "edit).\n"
            " - `Ideogram46PromptUpsampleStep` is used otherwise (text-to-image)."
        )


# auto_docstring
class Ideogram46AutoTextEncoderStep(AutoPipelineBlocks):
    """
    Text encoder step that selects the prompt format by the workflow.
       - `Ideogram46ImageConditionedTextEncoderStep` is used when `reference_images` is provided (an edit).
       - `Ideogram46TextEncoderStep` is used otherwise (text-to-image).

      Components:
          text_encoder (`Qwen3VLModel`): The Qwen3-VL text encoder. tokenizer (`Qwen2Tokenizer`): The tokenizer paired
          with the text encoder.

      Inputs:
          prompt (`str`):
              The prompt or prompts to guide image generation.
          max_sequence_length (`int`, *optional*, defaults to 2048):
              Maximum sequence length for prompt encoding.

      Outputs:
          text_features (`Tensor`):
              Per-prompt text features (B, max_sequence_length, llm_features_dim), padding zeroed.
          text_lengths (`list`):
              Per-prompt real text-token counts, used to lay out the packed sequence.
    """

    model_name = "ideogram4_6"

    block_classes = [Ideogram46ImageConditionedTextEncoderStep, Ideogram46TextEncoderStep]
    block_names = ["image_conditioned", "text2image"]
    block_trigger_inputs = ["reference_images", None]

    @property
    def description(self) -> str:
        return (
            "Text encoder step that selects the prompt format by the workflow.\n"
            " - `Ideogram46ImageConditionedTextEncoderStep` is used when `reference_images` is provided (an edit).\n"
            " - `Ideogram46TextEncoderStep` is used otherwise (text-to-image)."
        )


###
### Core denoise
###

# Core denoise: consumes the per-prompt text features and produces the unpatchified latents
# (batch/latents/timesteps/ids inputs -> denoising loop -> unpatchify).
CORE_DENOISE_BLOCKS = InsertableDict(
    [
        ("input", Ideogram46TextInputsStep()),
        ("prepare_latents", Ideogram46PrepareLatentsStep()),
        ("set_timesteps", Ideogram46SetTimestepsStep()),
        ("prepare_additional_inputs", Ideogram46PrepareAdditionalInputsStep()),
        ("denoise", Ideogram46DenoiseStep()),
        ("after_denoise", Ideogram46AfterDenoiseStep()),
    ]
)


# auto_docstring
class Ideogram46CoreDenoiseStep(SequentialPipelineBlocks):
    """
    Core denoising workflow for Ideogram 4.6 dev text-to-image: prepares the batch/latents/timesteps and the packed
    denoiser inputs, runs the denoising loop (one transformer pass per step, no classifier-free guidance), and
    unpatchifies the result for the decoder.

      Components:
          transformer (`Ideogram46Transformer2DModel`) scheduler (`FlowMatchEulerDiscreteScheduler`)

      Inputs:
          num_images_per_prompt (`int`, *optional*, defaults to 1):
              The number of images to generate per prompt.
          text_features (`Tensor`):
              Per-prompt text features from the encoder.
          text_lengths (`list`):
              Per-prompt text-token counts from the encoder.
          latents (`Tensor`, *optional*):
              Pre-generated noisy latents for image generation.
          height (`int`, *optional*):
              The height in pixels of the generated image.
          width (`int`, *optional*):
              The width in pixels of the generated image.
          generator (`Generator`, *optional*):
              Torch generator for deterministic generation.
          num_inference_steps (`int`, *optional*, defaults to 12):
              The number of denoising steps.
          mu (`float`, *optional*, defaults to 1.25):
              Base mean of the logit-normal schedule.
          std (`float`, *optional*, defaults to 2.25):
              Std of the logit-normal schedule.
          alpha (`float`, *optional*, defaults to 0.25):
              Strength of the resolution shift of the schedule mean.
          **denoiser_input_fields (`None`, *optional*):
              conditional model inputs for the denoiser: e.g. prompt_embeds, negative_prompt_embeds, etc.

      Outputs:
          latents (`Tensor`):
              Unpatchified (B, ae_channels, H, W) latents.
    """

    model_name = "ideogram4_6"
    block_classes = list(CORE_DENOISE_BLOCKS.values())
    block_names = list(CORE_DENOISE_BLOCKS.keys())

    @property
    def description(self) -> str:
        return (
            "Core denoising workflow for Ideogram 4.6 dev text-to-image: prepares the batch/latents/timesteps and the "
            "packed denoiser inputs, runs the denoising loop (one transformer pass per step, no classifier-free "
            "guidance), and unpatchifies the result for the decoder."
        )

    @property
    def outputs(self) -> list[OutputParam]:
        # The only meaningful product of the core step is the unpatchified latents; the batch/timesteps/packed-sequence
        # inputs prepared along the way are consumed within the loop and are not updated by it.
        return [OutputParam.template("latents", description="Unpatchified (B, ae_channels, H, W) latents.")]


IMAGE_CONDITIONED_CORE_DENOISE_BLOCKS = InsertableDict(
    [
        ("input", Ideogram46TextInputsStep()),
        ("prepare_latents", Ideogram46ImageConditionedPrepareLatentsStep()),
        ("set_timesteps", Ideogram46SetTimestepsStep()),
        ("prepare_additional_inputs", Ideogram46ImageConditionedPrepareAdditionalInputsStep()),
        ("denoise", Ideogram46DenoiseStep()),
        ("after_denoise", Ideogram46AfterDenoiseStep()),
    ]
)


# auto_docstring
class Ideogram46ImageConditionedCoreDenoiseStep(SequentialPipelineBlocks):
    """
    Core denoising workflow for an Ideogram 4.6 dev edit: like the text-to-image one, with the reference latents packed
    between the text and the image tokens.

      Components:
          transformer (`Ideogram46Transformer2DModel`) scheduler (`FlowMatchEulerDiscreteScheduler`)

      Inputs:
          num_images_per_prompt (`int`, *optional*, defaults to 1):
              The number of images to generate per prompt.
          text_features (`Tensor`):
              Per-prompt text features from the encoder.
          text_lengths (`list`):
              Per-prompt text-token counts from the encoder.
          latents (`Tensor`, *optional*):
              Pre-generated noisy latents for image generation.
          height (`int`):
              The height in pixels of the generated image.
          width (`int`):
              The width in pixels of the generated image.
          generator (`Generator`, *optional*):
              Torch generator for deterministic generation.
          num_inference_steps (`int`, *optional*, defaults to 12):
              The number of denoising steps.
          mu (`float`, *optional*, defaults to 1.25):
              Base mean of the logit-normal schedule.
          std (`float`, *optional*, defaults to 2.25):
              Std of the logit-normal schedule.
          alpha (`float`, *optional*, defaults to 0.25):
              Strength of the resolution shift of the schedule mean.
          reference_latents (`list`):
              The normalized latents of each reference image from the reference image encoder, one (1, C, H, W) tensor
              per image: a flat list when the prompts share the references, one list per prompt otherwise.
          **denoiser_input_fields (`None`, *optional*):
              conditional model inputs for the denoiser: e.g. prompt_embeds, negative_prompt_embeds, etc.

      Outputs:
          latents (`Tensor`):
              Unpatchified (B, ae_channels, H, W) latents.
    """

    model_name = "ideogram4_6"
    block_classes = list(IMAGE_CONDITIONED_CORE_DENOISE_BLOCKS.values())
    block_names = list(IMAGE_CONDITIONED_CORE_DENOISE_BLOCKS.keys())

    @property
    def description(self) -> str:
        return (
            "Core denoising workflow for an Ideogram 4.6 dev edit: like the text-to-image one, with the reference "
            "latents packed between the text and the image tokens."
        )

    @property
    def outputs(self) -> list[OutputParam]:
        return [OutputParam.template("latents", description="Unpatchified (B, ae_channels, H, W) latents.")]


# auto_docstring
class Ideogram46AutoCoreDenoiseStep(AutoPipelineBlocks):
    """
    Core denoise step that selects the Ideogram 4.6 dev denoising workflow by the conditioning inputs.
       - `Ideogram46ImageConditionedCoreDenoiseStep` is used when `reference_latents` is provided (an edit).
       - `Ideogram46CoreDenoiseStep` is used otherwise (text-to-image).

      Components:
          transformer (`Ideogram46Transformer2DModel`) scheduler (`FlowMatchEulerDiscreteScheduler`)

      Inputs:
          num_images_per_prompt (`int`, *optional*, defaults to 1):
              The number of images to generate per prompt.
          text_features (`Tensor`):
              Per-prompt text features from the encoder.
          text_lengths (`list`):
              Per-prompt text-token counts from the encoder.
          latents (`Tensor`):
              Pre-generated noisy latents for image generation.
          height (`int`):
              The height in pixels of the generated image.
          width (`int`):
              The width in pixels of the generated image.
          generator (`Generator`, *optional*):
              Torch generator for deterministic generation.
          num_inference_steps (`int`, *optional*, defaults to 12):
              The number of denoising steps.
          mu (`float`, *optional*, defaults to 1.25):
              Base mean of the logit-normal schedule.
          std (`float`, *optional*, defaults to 2.25):
              Std of the logit-normal schedule.
          alpha (`float`, *optional*, defaults to 0.25):
              Strength of the resolution shift of the schedule mean.
          reference_latents (`list`, *optional*):
              The normalized latents of each reference image from the reference image encoder, one (1, C, H, W) tensor
              per image: a flat list when the prompts share the references, one list per prompt otherwise.
          **denoiser_input_fields (`None`, *optional*):
              conditional model inputs for the denoiser: e.g. prompt_embeds, negative_prompt_embeds, etc.

      Outputs:
          latents (`Tensor`):
              Unpatchified (B, ae_channels, H, W) latents.
    """

    model_name = "ideogram4_6"
    block_classes = [Ideogram46ImageConditionedCoreDenoiseStep, Ideogram46CoreDenoiseStep]
    block_names = ["image_conditioned", "text2image"]
    block_trigger_inputs = ["reference_latents", None]

    @property
    def description(self) -> str:
        return (
            "Core denoise step that selects the Ideogram 4.6 dev denoising workflow by the conditioning inputs.\n"
            " - `Ideogram46ImageConditionedCoreDenoiseStep` is used when `reference_latents` is provided (an edit).\n"
            " - `Ideogram46CoreDenoiseStep` is used otherwise (text-to-image)."
        )


###
### Decoders
###


# auto_docstring
class Ideogram46AutoDecodeStep(AutoPipelineBlocks):
    """
    Decode step.
       - `Ideogram46ImageConditionedDecodeStep` is used when `output_size` is provided (an edit whose output takes the
         reference image's size).
       - `Ideogram46DecodeStep` is used otherwise.

      Components:
          vae (`AutoencoderKLFlux2`) image_processor (`VaeImageProcessor`)

      Inputs:
          output_type (`str`, *optional*, defaults to pil):
              Output format: 'pil', 'np', 'pt'.
          latents (`Tensor`):
              The unpatchified (B, ae_channels, H, W) latents to decode, from the after-denoise step.
          output_size (`tuple`, *optional*):
              (width, height) to resize the decoded image to, or None to keep the generated size.

      Outputs:
          images (`list`):
              Generated images.
    """

    model_name = "ideogram4_6"
    block_classes = [Ideogram46ImageConditionedDecodeStep, Ideogram46DecodeStep]
    block_names = ["image_conditioned", "text2image"]
    block_trigger_inputs = ["output_size", None]

    @property
    def description(self) -> str:
        return (
            "Decode step.\n"
            " - `Ideogram46ImageConditionedDecodeStep` is used when `output_size` is provided (an edit whose output "
            "takes the reference image's size).\n"
            " - `Ideogram46DecodeStep` is used otherwise."
        )


# auto_docstring
class Ideogram46AutoSnapbackStep(AutoPipelineBlocks):
    """
    Snapback step for edits.
       - `Ideogram46SnapbackStep` is used when `reference_images` is provided.
       - If `reference_images` is not provided, step will be skipped.

      Components:
          image_processor (`VaeImageProcessor`)

      Inputs:
          images (`list`, *optional*):
              The decoded images to snap back.
          reference_images (`list`, *optional*):
              The reference images of the edit; images snap back to the first one.
          output_type (`str`, *optional*, defaults to pil):
              Output format: 'pil', 'np', 'pt'.

      Outputs:
          images (`list`):
              Generated images.
    """

    model_name = "ideogram4_6"
    block_classes = [Ideogram46SnapbackStep]
    block_names = ["snapback"]
    block_trigger_inputs = ["reference_images"]

    @property
    def description(self) -> str:
        return (
            "Snapback step for edits.\n"
            " - `Ideogram46SnapbackStep` is used when `reference_images` is provided.\n"
            " - If `reference_images` is not provided, step will be skipped."
        )


###
### Auto blocks
###

AUTO_BLOCKS = InsertableDict(
    [
        ("reference_image_encoder", Ideogram46AutoReferenceImageEncoderStep()),
        ("text_encoder", Ideogram46AutoTextEncoderStep()),
        ("denoise", Ideogram46AutoCoreDenoiseStep()),
        ("decode", Ideogram46AutoDecodeStep()),
        ("snapback", Ideogram46AutoSnapbackStep()),
    ]
)


# auto_docstring
class Ideogram46AutoBlocks(SequentialPipelineBlocks):
    """
    Auto Modular pipeline for text-to-image generation and editing with reference images using Ideogram 4.6 dev.
    Text-to-image: encode text -> core denoise (no classifier-free guidance) -> decode. Edit (one prompt, a list of
    `reference_images`): encode reference images -> encode text -> core denoise -> decode -> snapback to the first
    reference image (pop the `snapback` step to turn it off).

      Supported workflows:
        - `text2image`: requires `prompt`
        - `image2image`: requires `prompt`, `reference_images`

      Components:
          vae (`AutoencoderKLFlux2`) image_processor (`VaeImageProcessor`) text_encoder (`Qwen3VLModel`): The Qwen3-VL
          text encoder. tokenizer (`Qwen2Tokenizer`): The tokenizer paired with the text encoder. transformer
          (`Ideogram46Transformer2DModel`) scheduler (`FlowMatchEulerDiscreteScheduler`)

      Inputs:
          reference_images (`list`, *optional*):
              The reference images of the edit: a list of PIL images shared by every prompt, or one list of PIL images
              per prompt.
          height (`int`, *optional*):
              The height in pixels of the generated image.
          width (`int`, *optional*):
              The width in pixels of the generated image.
          prompt (`str`):
              The prompt or prompts to guide image generation.
          max_sequence_length (`int`, *optional*, defaults to 2048):
              Maximum sequence length for prompt encoding.
          num_images_per_prompt (`int`, *optional*, defaults to 1):
              The number of images to generate per prompt.
          latents (`Tensor`):
              Pre-generated noisy latents for image generation.
          generator (`Generator`, *optional*):
              Torch generator for deterministic generation.
          num_inference_steps (`int`, *optional*, defaults to 12):
              The number of denoising steps.
          mu (`float`, *optional*, defaults to 1.25):
              Base mean of the logit-normal schedule.
          std (`float`, *optional*, defaults to 2.25):
              Std of the logit-normal schedule.
          alpha (`float`, *optional*, defaults to 0.25):
              Strength of the resolution shift of the schedule mean.
          reference_latents (`list`, *optional*):
              The normalized latents of each reference image from the reference image encoder, one (1, C, H, W) tensor
              per image: a flat list when the prompts share the references, one list per prompt otherwise.
          **denoiser_input_fields (`None`, *optional*):
              conditional model inputs for the denoiser: e.g. prompt_embeds, negative_prompt_embeds, etc.
          output_type (`str`, *optional*, defaults to pil):
              Output format: 'pil', 'np', 'pt'.
          output_size (`tuple`, *optional*):
              (width, height) to resize the decoded image to, or None to keep the generated size.

      Outputs:
          images (`list`):
              Generated images.
    """

    model_name = "ideogram4_6"
    block_classes = list(AUTO_BLOCKS.values())
    block_names = list(AUTO_BLOCKS.keys())

    # Workflow map declaring the trigger conditions for each supported workflow.
    # `True` means the workflow triggers when the input is not None.
    _workflow_map = {
        "text2image": {"prompt": True},
        "image2image": {"prompt": True, "reference_images": True},
    }

    @property
    def description(self) -> str:
        return (
            "Auto Modular pipeline for text-to-image generation and editing with reference images using Ideogram 4.6 "
            "dev. Text-to-image: encode text -> core denoise (no classifier-free guidance) -> decode. Edit (one prompt, a list of `reference_images`): encode reference images -> encode "
            "text -> core denoise -> decode -> snapback to the first reference image (pop the `snapback` step to "
            "turn it off)."
        )

    @property
    def outputs(self) -> list[OutputParam]:
        return [OutputParam.template("images")]
