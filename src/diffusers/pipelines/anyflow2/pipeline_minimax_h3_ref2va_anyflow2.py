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

from typing import Optional

import torch
import torch.nn as nn

from ...modular_pipelines.minimax_h3.before_denoise import (
    MiniMaxH3PrepareConditionLatentsStep,
    MiniMaxH3PrepareLatentsStep,
    MiniMaxH3Ref2VAPrepareLatentsStep,
    MiniMaxH3Ref2VAPrepareLayoutStep,
)
from ...modular_pipelines.minimax_h3.decoders import MiniMaxH3AfterDenoiseStep
from ...modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import (
    MiniMaxH3AutoBeforeEncodeStep,
    MiniMaxH3AutoTextEncoderStep,
    MiniMaxH3AutoVaeEncoderStep,
    MiniMaxH3DecodeStep,
    MiniMaxH3Ref2VACoreDenoiseStep,
)
from ...modular_pipelines.minimax_h3.modular_pipeline import MiniMaxH3ModularPipeline
from .pipeline_minimax_h3_anyflow2 import (
    MiniMaxH3AnyFlow2AutoDenoiseStep,
    MiniMaxH3AnyFlow2Blocks,
    MiniMaxH3AnyFlow2CoreDenoiseStep,
    MiniMaxH3AnyFlow2DenoiseStep,
    MiniMaxH3AnyFlow2FL2VACoreDenoiseStep,
    MiniMaxH3AnyFlow2LoopDenoiser,
    MiniMaxH3AnyFlow2LoopSchedulerStep,
    MiniMaxH3AnyFlow2SetTimestepsStep,
    _MiniMaxH3AnyFlow2TransformerAdapter,
)


class _Ref2VAConditionPipeline(MiniMaxH3ModularPipeline):
    @property
    def _execution_device(self):
        return self.condition_device


class MiniMaxH3AnyFlow2Ref2VALoopDenoiser(MiniMaxH3AnyFlow2LoopDenoiser):
    def __init__(self):
        super().__init__(transformer_name="transformer_ref")


class MiniMaxH3AnyFlow2Ref2VADenoiseStep(MiniMaxH3AnyFlow2DenoiseStep):
    block_classes = [MiniMaxH3AnyFlow2Ref2VALoopDenoiser, MiniMaxH3AnyFlow2LoopSchedulerStep]


class MiniMaxH3AnyFlow2Ref2VACoreDenoiseStep(MiniMaxH3Ref2VACoreDenoiseStep):
    block_classes = [
        MiniMaxH3Ref2VAPrepareLayoutStep,
        MiniMaxH3PrepareConditionLatentsStep,
        MiniMaxH3PrepareLatentsStep,
        MiniMaxH3Ref2VAPrepareLatentsStep,
        MiniMaxH3AnyFlow2SetTimestepsStep,
        MiniMaxH3AnyFlow2Ref2VADenoiseStep,
        MiniMaxH3AfterDenoiseStep,
    ]


class MiniMaxH3AnyFlow2Ref2VAAutoDenoiseStep(MiniMaxH3AnyFlow2AutoDenoiseStep):
    block_classes = [
        MiniMaxH3AnyFlow2Ref2VACoreDenoiseStep,
        MiniMaxH3AnyFlow2FL2VACoreDenoiseStep,
        MiniMaxH3AnyFlow2CoreDenoiseStep,
    ]
    block_names = ["ref2va", "fl2va", "t2va"]


class MiniMaxH3AnyFlow2Ref2VABlocks(MiniMaxH3AnyFlow2Blocks):
    """Modular pipeline blocks for 4-step AnyFlow 2.0 MiniMax-H3 Ref2VA generation."""

    block_classes = [
        MiniMaxH3AutoBeforeEncodeStep,
        MiniMaxH3AutoTextEncoderStep,
        MiniMaxH3AutoVaeEncoderStep,
        MiniMaxH3AnyFlow2Ref2VAAutoDenoiseStep,
        MiniMaxH3DecodeStep,
    ]


class MiniMaxH3AnyFlow2Ref2VAPipeline:
    """
    Wrapper around [`MiniMaxH3ModularPipeline`] configured with [`MiniMaxH3AnyFlow2Ref2VABlocks`] for 4-step
    reference-to-video-and-audio generation with AnyFlow 2.0.

    Use [`FlowMapEulerDiscreteScheduler`] with `invert_sigmas=True, num_train_timesteps=1` for both `scheduler`
    (`shift=12.0, final_step_size_scale=0.6`) and `audio_scheduler` (`shift=3.0, final_step_size_scale=0.6`).
    """

    def __init__(
        self,
        model_name: str,
        transformer: nn.Module,
        scheduler,
        audio_scheduler,
        vae: Optional[nn.Module] = None,
        audio_vae: Optional[nn.Module] = None,
        text_encoder: Optional[nn.Module] = None,
        tokenizer=None,
        processor=None,
        device: Optional[torch.device] = None,
        components_manager=None,
    ):
        self.pipeline = _Ref2VAConditionPipeline(
            blocks=MiniMaxH3AnyFlow2Ref2VABlocks(),
            pretrained_model_name_or_path=model_name,
            workflow="ref2va",
            components_manager=components_manager,
        )
        self.pipeline.register_to_config(reference_image_short_edge=768)
        components = {
            "text_encoder": text_encoder,
            "tokenizer": tokenizer,
            "processor": processor,
            "scheduler": scheduler,
            "audio_scheduler": audio_scheduler,
            "transformer_ref": _MiniMaxH3AnyFlow2TransformerAdapter(transformer),
            "vae": vae,
            "audio_vae": audio_vae,
        }
        self.pipeline.update_components(**{k: v for k, v in components.items() if v is not None})
        self.pipeline.condition_device = (
            torch.device(device) if device is not None else next(transformer.parameters()).device
        )

    def __call__(self, *args, **kwargs):
        video_processor = (
            getattr(self.pipeline.processor, "video_processor", None)
            if getattr(self.pipeline, "processor", None) is not None
            else None
        )
        prev_cap = getattr(video_processor, "cap_pixels_per_frame", None)
        if video_processor is not None and hasattr(video_processor, "cap_pixels_per_frame"):
            video_processor.cap_pixels_per_frame = False
        try:
            return self.pipeline(*args, **kwargs)
        finally:
            if video_processor is not None and prev_cap is not None:
                video_processor.cap_pixels_per_frame = prev_cap
