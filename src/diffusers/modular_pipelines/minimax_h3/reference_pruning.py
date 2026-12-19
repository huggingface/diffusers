# Copyright 2026 The CodecOPSD and HuggingFace Teams. All rights reserved.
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

"""Optional reference pruning for MiniMax-H3 Ref2VA."""

from collections.abc import Callable

import numpy as np
import torch

from ..minimax_h3_reference import MiniMaxH3ReferenceDenoiseMixin, compact_reference_rows, prune_vision_rows
from ..modular_pipeline import BlockState, PipelineState
from ..modular_pipeline_utils import InputParam, OutputParam
from .before_denoise import MiniMaxH3Ref2VAPrepareLatentsStep
from .denoise import MiniMaxH3Ref2VADenoiseStep
from .encoders import MiniMaxH3Ref2VATextEncoderStep, get_qwen3vl_prompt_embeds
from .modular_pipeline import MiniMaxH3ModularPipeline
from .references import MiniMaxH3Reference


class MiniMaxH3ReferenceTextEncoderStep(MiniMaxH3Ref2VATextEncoderStep):
    """Use the original presentation for rotary positions and filter only the language model input."""

    @property
    def inputs(self) -> list[InputParam]:
        return [
            *super().inputs,
            InputParam(
                "reference_pruning_masks", type_hint=list, description="Optional CodecOPSD per-reference masks."
            ),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [
            OutputParam(
                "vlm_keep_rows",
                type_hint=torch.Tensor,
                description="Rows retained from the full prompt, including all labels and text.",
            ),
            *super().intermediate_outputs,
        ]

    def get_block_state(self, state: PipelineState) -> BlockState:
        block_state = super().get_block_state(state)
        block_state.vlm_keep_rows = None
        return block_state

    @torch.no_grad()
    def __call__(
        self, components: MiniMaxH3ModularPipeline, state: PipelineState
    ) -> tuple[MiniMaxH3ModularPipeline, PipelineState]:
        masks = state.get("reference_pruning_masks")
        if not masks or masks[0].vlm_keep is None:
            return super().__call__(components, state)

        block_state = self.get_block_state(state)
        if not isinstance(block_state.prompt, str):
            raise ValueError("MiniMax-H3 packs one request into one sequence, so `prompt` must be a single string.")
        references = block_state.normalized_references
        vision_inputs, *presentation = self._gather_vision_features(components.processor, references, components.fps)
        token_ids, token_tags = self._build_presentation(
            components.tokenizer,
            block_state.prompt,
            references,
            *presentation,
            text_tag=components.text_tag,
            video_tag=components.video_tag,
        )
        with prune_vision_rows(
            components.text_encoder,
            masks,
            vision_inputs,
            components.processor,
            components.fps,
            self.video_sample_fps,
        ) as kept:
            block_state.prompt_embeds = get_qwen3vl_prompt_embeds(
                components.text_encoder,
                components.processor,
                token_ids,
                vision_inputs,
                text_encoder_layer=components.text_encoder_layer,
                device=components._execution_device,
                dtype=components.text_encoder.dtype,
            )
        rows = kept.get("rows")
        if rows is None or rows.numel() != len(token_ids) or int(rows.sum()) != block_state.prompt_embeds.shape[1]:
            raise ValueError("CodecOPSD VLM mask and prompt embeddings have different lengths.")
        block_state.vlm_keep_rows = rows
        block_state.text_token_tags = torch.tensor(token_tags, dtype=torch.long)

        self.set_block_state(state, block_state)
        return components, state


class MiniMaxH3ReferenceLatentsStep(MiniMaxH3Ref2VAPrepareLatentsStep):
    """Select visual rows after sampling the full noise, then pack both streams as usual."""

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam(
                "reference_keep_masks",
                type_hint=list[torch.Tensor] | Callable | str,
                description="One boolean patch grid per visual reference, a callable on resized RGB pixels, or the 'codecopsd' preset.",
            ),
            InputParam(
                "reference_pruning_masks",
                type_hint=list,
                description="CodecOPSD masks from reference preprocessing, one per visual reference.",
            ),
            InputParam(
                "vlm_keep_rows",
                type_hint=torch.Tensor,
                description="Rows retained by the language model in the original prompt layout.",
            ),
            InputParam("normalized_references", type_hint=list[MiniMaxH3Reference]),
            InputParam("condition_latents", type_hint=list[torch.Tensor]),
            InputParam("num_condition_video_rows", type_hint=int),
            InputParam("text_indices", type_hint=torch.Tensor),
            InputParam("position_ids", type_hint=torch.Tensor),
            InputParam("token_tags", type_hint=torch.Tensor),
            InputParam("video_indices", type_hint=torch.Tensor),
            InputParam("audio_indices", type_hint=torch.Tensor),
            *super().inputs,
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [
            OutputParam("text_indices", type_hint=torch.Tensor, kwargs_type="denoiser_input_fields"),
            OutputParam("position_ids", type_hint=torch.Tensor, kwargs_type="denoiser_input_fields"),
            OutputParam("token_tags", type_hint=torch.Tensor, kwargs_type="denoiser_input_fields"),
            OutputParam("video_indices", type_hint=torch.Tensor, kwargs_type="denoiser_input_fields"),
            OutputParam("audio_indices", type_hint=torch.Tensor, kwargs_type="denoiser_input_fields"),
            OutputParam("condition_rows", type_hint=torch.Tensor, description="The packed visual reference rows."),
            OutputParam(
                "num_condition_video_rows", type_hint=int, description="Number of retained visual reference rows."
            ),
            *super().intermediate_outputs,
        ]

    @torch.no_grad()
    def __call__(
        self, components: MiniMaxH3ModularPipeline, state: PipelineState
    ) -> tuple[MiniMaxH3ModularPipeline, PipelineState]:
        masks = state.get("reference_keep_masks")
        if masks is None:
            return super().__call__(components, state)

        block_state = self.get_block_state(state)
        if callable(masks):
            selector, masks = masks, []
            chunk, tail = components.vae_frames_per_chunk, components.vae_latents_per_chunk
            for ref in block_state.normalized_references:
                if ref.kind == "image":
                    masks.append(selector(torch.from_numpy(np.array(ref.image)).permute(2, 0, 1)))
                elif ref.kind == "video":
                    length = max(1, (len(ref.frames) - tail) // chunk) * chunk + tail
                    masks.append(selector(torch.from_numpy(ref.frames[:length]).permute(0, 3, 1, 2)))
        shapes = [
            tuple(size // patch for size, patch in zip(z.shape[2:], components.patch_size))
            for z in block_state.condition_latents
        ]
        block_state.video_indices, rows = compact_reference_rows(
            block_state, block_state.video_indices, block_state.num_condition_video_rows, masks, shapes
        )
        block_state.condition_rows = block_state.condition_rows.index_select(0, rows)
        block_state.num_condition_video_rows = rows.numel()
        self.set_block_state(state, block_state)
        return super().__call__(components, state)


class MiniMaxH3ReferenceDenoiseStep(MiniMaxH3ReferenceDenoiseMixin, MiniMaxH3Ref2VADenoiseStep):
    _reference_indices = "video_indices"
    _reference_count = "num_condition_video_rows"
