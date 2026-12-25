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

"""Reference pruning and reference-only LoRA shared by MiniMax-H3 Ref2VA and MiniMax-H3-Image.

The CodecOPSD preset follows Wang et al., "On-Policy Codec Distillation for Efficient All-in-One
Video Generation" (https://github.com/Kiteretsu77/CodecOPSD). The native reader is optional.
"""

import math
import os
import subprocess
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from ..loaders.lora_base import _fetch_state_dict


class ReferenceMask(NamedTuple):
    keep: torch.Tensor
    vlm_keep: torch.Tensor | None
    num_frames: int


def reference_video_size(height: int, width: int) -> tuple[int, int]:
    """Return the short edge and pixel budget for the first tier covering the output canvas."""
    tiers = ((320, 184320), (480, 399360), (544, 522240), (576, 589824), (768, 1032192))
    return next((tier for tier in tiers if tier[0] >= min(height, width)), tiers[-1])


def video_drop_rate(height: int, width: int) -> float:
    """Interpolate the minimum drop rate in output area, including the range below 480p."""
    area = min(max(height * width, 320 * 576), 768 * 1344)
    fraction = (area - 480 * 832) / (768 * 1344 - 480 * 832)
    return 0.66 * (1 - fraction) + 0.70 * fraction


def _frame_starts(frames: int) -> np.ndarray:
    # Each 17-frame H3 chunk has an anchor followed by groups of four frames.
    indices = np.arange(frames)
    return indices[np.isin(indices % 17, (0, 1, 5, 9, 13))]


def _read_codec_signals(rgb: np.ndarray, is_video: bool) -> tuple[torch.Tensor, torch.Tensor]:
    try:
        import imageio_ffmpeg
        from codecopsd_codec import read
    except ImportError as error:
        raise ImportError(
            'The "codecopsd" preset requires codecopsd-codec and imageio-ffmpeg==0.7.0. '
            'Run the pip command for your platform under "Compress visual references with CodecOPSD" '
            "in the MiniMax-H3 or MiniMax-H3-Image guide, or pass boolean masks instead."
        ) from error

    frames, height, width, _ = rgb.shape
    preset, crf, gop = ("ultrafast", 33, 250) if is_video else ("superfast", 35, 1)
    # x264 threading affects the residuals. Use the training settings independently of CPU count.
    with TemporaryDirectory() as directory:
        path = os.path.join(directory, "reference.mp4")
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            "16",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-g",
            str(gop),
            "-threads",
            str(height // 32),
            "-pix_fmt",
            "yuv444p",
            "-x264-params",
            f"keyint={gop}:min-keyint={gop}:scenecut=0:bframes=0:ref=1:aq-mode=0",
            path,
        ]
        subprocess.run(command, input=memoryview(np.ascontiguousarray(rgb)).cast("B"), check=True)
        motion, residual, skipped = read(path, frames, height, width, min(8, os.cpu_count() or 1))

    # Pool four 16 px macroblocks per spatial patch, then pool over the VAE's temporal groups.
    shape = (frames, height // 32, 2, width // 32, 2)
    coded = np.frombuffer(skipped, np.uint8).reshape(shape) == 0
    squared = (np.frombuffer(motion, np.int32).reshape(shape) * coded).max(axis=(2, 4))
    error = (np.frombuffer(residual, np.int32).reshape(shape) * coded).sum(axis=(2, 4))
    starts = _frame_starts(frames)
    motion = np.sqrt(np.maximum.reduceat(squared, starts).astype(np.float32))
    residual = np.maximum.reduceat(error, starts).astype(np.float32) / 1024
    return torch.from_numpy(motion), torch.from_numpy(residual)


def _percentile(values: torch.Tensor) -> torch.Tensor:
    """Rank all patches together, assigning tied values the mean rank."""
    levels, inverse, counts = torch.unique(values.flatten(), sorted=True, return_inverse=True, return_counts=True)
    if levels.numel() == 1:
        return torch.zeros_like(values)
    ranks = counts.cumsum(0) - counts + (counts - 1) / 2.0
    return (ranks[inverse] / (values.numel() - 1)).reshape_as(values)


def codecopsd_mask(pixels: np.ndarray, vlm_drop: bool, video_drop: float | None = None) -> ReferenceMask:
    """Read resized RGB pixels once and select patches for the denoiser and the language model."""
    is_video = pixels.ndim == 4
    rgb = pixels if is_video else pixels[None]
    frames, height, width, _ = rgb.shape
    if height % 32 or width % 32 or not height or not width:
        raise ValueError("CodecOPSD requires complete 32 x 32 pixel patches.")
    motion, residual = _read_codec_signals(rgb, is_video)
    motion_threshold = (5.0 if is_video else 4.0) * math.sqrt(height * width / (480 * 640))
    residual_threshold = 1.0 if is_video else 1.5 * math.sqrt(1024 / max(1024, min(height, width)))
    keep = (motion >= motion_threshold) | (residual > residual_threshold)
    if is_video and video_drop is not None and 1 - keep.sum().item() / keep.numel() < video_drop:
        # When thresholding retains too many patches, prefer residual detail boosted by motion.
        scores = _percentile(residual) * (1 + _percentile(motion))
        count = max(1, round((1 - video_drop) * keep.numel()))
        chosen = scores.flatten().argsort(descending=True, stable=True)[:count]
        keep.zero_()
        keep.view(-1)[chosen] = True
    if not keep.any():
        keep.view(-1)[0] = True

    vlm_keep = None
    if vlm_drop:
        vlm_keep = (
            keep if is_video else keep | (motion >= motion_threshold * 0.25) | (residual > residual_threshold * 0.25)
        )
    return ReferenceMask(keep, vlm_keep, frames)


def _vision_mask(masks, vision, processor, fps, sample_fps):
    """Project masks to Qwen3-VL's merged grid, preserving reference order and overlapping cells."""
    grids = {kind: iter(vision.get(f"{kind}_grid_thw", ())) for kind in ("image", "video")}
    merge = processor.image_processor.merge_size
    parts = []
    for mask in masks:
        is_video = mask.num_frames > 1
        blocks, height, width = map(int, next(grids["video" if is_video else "image"]))
        keep = mask.vlm_keep
        if is_video:
            # Each sampled block covers all VAE groups since the preceding block's last sample.
            stride = fps / sample_fps
            sampled, cursor = [], 0.0
            while round(cursor) < mask.num_frames:
                if not sampled or round(cursor) > sampled[-1]:
                    sampled.append(round(cursor))
                cursor += stride
            pairs = processor.video_processor.temporal_patch_size
            if blocks != math.ceil(len(sampled) / pairs):
                raise ValueError("Video processor and reference mask have different temporal grids.")
            starts = _frame_starts(mask.num_frames)
            groups = []
            first = 0
            for end in range(pairs, len(sampled) + pairs, pairs):
                last = sampled[min(end, len(sampled)) - 1]
                lo, hi = starts.searchsorted([first, last], side="right")
                groups.append(keep[lo - 1 : hi].any(dim=0))
                first = last + 1
            keep = torch.stack(groups)
        projected = F.adaptive_max_pool2d(keep.float(), (height // merge, width // merge))
        parts.append(projected.bool().flatten())
    return torch.cat(parts)


_vision_request = ContextVar("minimax_h3_vision_request", default=None)


@contextmanager
def prune_vision_rows(text_encoder, masks, vision, processor, fps=None, sample_fps=None):
    """Keep the full Qwen vision tower and compact the language model inputs for this request only."""
    if not masks or masks[0].vlm_keep is None:
        yield None
        return

    vision_keep = _vision_mask(masks, vision, processor, fps, sample_fps)
    request = object()
    result = {}

    def select_rows(module, args, kwargs):
        if _vision_request.get() is not request:
            return
        visual = kwargs["visual_pos_masks"]
        if int(visual.sum()) != vision_keep.numel():
            raise ValueError("The CodecOPSD mask does not match the vision encoder output.")
        keep = vision_keep.to(visual.device)
        rows = torch.ones_like(visual[0], dtype=torch.bool)
        rows[visual[0]] = keep
        result["rows"] = rows.cpu()
        kwargs["inputs_embeds"] = kwargs["inputs_embeds"][:, rows]
        kwargs["position_ids"] = kwargs["position_ids"][..., rows]
        kwargs["attention_mask"] = kwargs["attention_mask"][:, rows]
        kwargs["visual_pos_masks"] = visual[:, rows]
        kwargs["deepstack_visual_embeds"] = [features[keep] for features in kwargs["deepstack_visual_embeds"]]
        return args, kwargs

    with ExitStack() as hooks:
        hooks.callback(_vision_request.reset, _vision_request.set(request))
        hooks.enter_context(text_encoder.model.language_model.register_forward_pre_hook(select_rows, with_kwargs=True))
        yield result


def compact_reference_rows(state, visual_indices, count, masks, shapes):
    """Gather original rotary positions before compacting row indices, including any interleaved audio."""
    if isinstance(masks, str):
        if masks != "codecopsd" or state.reference_pruning_masks is None:
            raise ValueError("The codecopsd preset requires masks from reference preprocessing.")
        masks = [mask.keep for mask in state.reference_pruning_masks]
    if not isinstance(masks, (tuple, list)) or len(masks) != len(shapes):
        raise ValueError("reference_keep_masks must provide one mask per visual reference.")
    for index, (mask, shape) in enumerate(zip(masks, shapes)):
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or mask.shape != shape or not mask.any():
            raise ValueError(
                f"reference_keep_masks[{index}] must be boolean with shape {shape} and keep at least one patch."
            )

    keep = torch.cat([mask.flatten().cpu() for mask in masks])
    if keep.numel() != count:
        raise ValueError("reference_keep_masks and the packed reference layout disagree.")
    device = visual_indices.device
    visual = visual_indices.cpu()
    text = state.text_indices.cpu()
    layout = torch.ones(state.token_tags.numel(), dtype=torch.bool)
    layout[visual[:count]] = keep
    if state.vlm_keep_rows is not None:
        layout[text] = state.vlm_keep_rows.cpu()
    retained = layout.nonzero().flatten().to(device)
    state.position_ids = state.position_ids.index_select(0, retained)
    state.token_tags = state.token_tags.index_select(0, retained)
    indices = layout.cumsum(0) - 1
    state.text_indices = indices[text[layout[text]]].to(device)
    if getattr(state, "audio_indices", None) is not None:
        state.audio_indices = indices[state.audio_indices.cpu()].to(device)
    return indices[visual[layout[visual]]].to(device), keep.nonzero().flatten().to(device)


_reference_lora_request = ContextVar("minimax_h3_reference_lora_request", default=None)


class MiniMaxH3ReferenceLoraMixin:
    def load_reference_lora_weights(
        self,
        pretrained_model_name_or_path_or_dict: str | dict[str, torch.Tensor],
        lora_alpha: float | None = None,
        **kwargs,
    ) -> None:
        r"""
        Load a CodecOPSD adapter for the visual reference rows of an image edit or `ref2va`. This replaces any previous reference
        adapter and leaves ordinary LoRAs unchanged. Without `reference_keep_masks`, every visual reference patch
        receives the adapter.

        Args:
            pretrained_model_name_or_path_or_dict (`str` or `dict`):
                A Hub repository, local file or directory, or a state dict with
                `transformer_blocks.{i}.{projection}.lora_{A,B}.weight` pairs.
            lora_alpha (`float`, *optional*):
                Network alpha. Defaults to the file's `lora_alpha` metadata, or the rank if absent.
            kwargs:
                Loading options such as `weight_name`, `revision` or `local_files_only`.
        """
        transformer = getattr(self, self._reference_transformer, None)
        if transformer is None:
            raise ValueError("Load the appropriate reference transformer before loading a reference LoRA.")
        if transformer._parallel_config is not None:
            raise ValueError("Reference LoRAs do not support context or tensor parallelism.")

        state_dict = _fetch_state_dict(pretrained_model_name_or_path_or_dict, kwargs)
        if state_dict.metadata.get("model", self._reference_model) != self._reference_model:
            raise ValueError(f"Expected a MiniMax-H3 {self._reference_model} reference LoRA.")
        if state_dict.metadata.get("lora_rows", "reference") == "all":
            raise ValueError("This adapter targets all rows. Load a reference-only CodecOPSD adapter instead.")
        if lora_alpha is None:
            lora_alpha = state_dict.metadata.get("lora_alpha")

        names = {key.removesuffix(".lora_A.weight") for key in state_dict if key.endswith(".lora_A.weight")}
        if not names or set(state_dict) != {f"{name}.lora_{factor}.weight" for name in names for factor in ("A", "B")}:
            raise ValueError(
                "Expected matched `lora_A.weight` and `lora_B.weight` pairs for every reference projection."
            )

        projections = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.net.0.proj", "ff.net.2")
        adapter = {}
        for name in sorted(names):
            block, _, remainder = name.partition(".")
            index, _, projection = remainder.partition(".")
            if block != "transformer_blocks" or not index.isdecimal() or projection not in projections:
                raise ValueError(f"Unsupported reference LoRA projection: {name}.")
            try:
                module = transformer.get_submodule(name)
            except AttributeError as error:
                raise ValueError(f"Unknown reference LoRA projection: {name}.") from error
            down = state_dict[f"{name}.lora_A.weight"]
            up = state_dict[f"{name}.lora_B.weight"]
            if (
                down.ndim != 2
                or up.ndim != 2
                or down.shape[0] == 0
                or down.shape[0] != up.shape[1]
                or down.shape[1] != module.in_features
                or up.shape[0] != module.out_features
            ):
                raise ValueError(f"Incompatible reference LoRA shapes for {name}: {down.shape} and {up.shape}.")
            scale = 1.0 if lora_alpha is None else float(lora_alpha) / down.shape[0]
            adapter[name] = (down.detach(), up.detach(), scale)

        self._reference_lora = adapter

    def unload_reference_lora_weights(self) -> None:
        """Remove the visual reference adapter without changing ordinary LoRAs."""
        self._reference_lora = None


class MiniMaxH3ReferenceDenoiseMixin:
    @staticmethod
    def _reference_lora_hook(rows, down, up, scale, columns):
        request = _reference_lora_request.get()

        def add_reference_lora(module, inputs, output):
            nonlocal rows, down, up
            if _reference_lora_request.get() is not request:
                return output

            # Follow the activation dtype, since the projection weights may be quantized. Keep both factors
            # on the execution device for subsequent iterations of this request.
            rows = rows.to(inputs[0].device)
            down, up = down.to(inputs[0]), up.to(inputs[0])
            hidden_states = inputs[0].index_select(1, rows)
            delta = torch.nn.functional.linear(torch.nn.functional.linear(hidden_states, down), up)
            output[..., columns].index_add_(1, rows, delta.mul_(scale).to(output.dtype))
            return output

        return add_reference_lora

    @torch.no_grad()
    def __call__(self, components, state):
        with ExitStack() as hooks:
            # Other requests can share this transformer. Its hooks must only act on the request that added them.
            token = _reference_lora_request.set(object())
            hooks.callback(_reference_lora_request.reset, token)
            adapter = getattr(components, "_reference_lora", None)
            if not adapter:
                return super().__call__(components, state)

            num_rows = state.get(self._reference_count)
            if num_rows == 0:
                return super().__call__(components, state)
            indices = state.get(self._reference_indices)
            if indices is None or num_rows is None or not 0 < num_rows < indices.numel():
                raise ValueError(
                    f"A reference LoRA needs {self._reference_indices} and a valid {self._reference_count}."
                )
            rows = indices[:num_rows]
            transformer = getattr(components, components._reference_transformer)
            if transformer._parallel_config is not None:
                raise ValueError("Reference LoRAs do not support context or tensor parallelism.")

            for name, (down, up, scale) in adapter.items():
                module = transformer.get_submodule(name)
                columns = slice(None)
                parent, projection = name.rsplit(".", 1)
                if projection in ("to_q", "to_k", "to_v"):
                    attention = transformer.get_submodule(parent)
                    if attention.fused_projections:
                        module = attention.to_qkv
                        start = ("to_q", "to_k", "to_v").index(projection) * up.shape[0]
                        columns = slice(start, start + up.shape[0])
                hook = self._reference_lora_hook(rows, down, up, scale, columns)
                hooks.enter_context(module.register_forward_hook(hook))
            return super().__call__(components, state)
