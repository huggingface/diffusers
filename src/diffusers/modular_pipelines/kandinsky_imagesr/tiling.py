# Copyright 2026 The Kandinsky Team and The HuggingFace Team. All rights reserved.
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

import math
from collections.abc import Callable

import torch

from ...models import AutoencoderKL


def boundary_aware_window(
    height: int, width: int, top: bool, bottom: bool, left: bool, right: bool, device: torch.device
) -> torch.Tensor:
    """2D Hann window whose halves facing an image border are flat, so border pixels keep their full weight."""
    window_y = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(height, device=device) / height)
    window_x = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(width, device=device) / width)
    if top:
        window_y[: height // 2] = 1.0
    if bottom:
        window_y[height // 2 :] = 1.0
    if left:
        window_x[: width // 2] = 1.0
    if right:
        window_x[width // 2 :] = 1.0
    return window_y[:, None] * window_x[None, :]


def apply_vae_tiles(
    vae: AutoencoderKL,
    transform: Callable,
    image: torch.Tensor,
    tile_positions: list[tuple[int, int, int, int]],
    input_scale: int,
    output_scale: int,
) -> torch.Tensor:
    """Apply the encoder or decoder to the same grid of overlapping rectangles in output pixel coordinates."""
    if len(tile_positions) == 1:
        return transform(vae, image)

    height, width = (size * input_scale for size in image.shape[-2:])
    weights = image.new_zeros((1, 1, height // output_scale, width // output_scale))
    for index, (top, left, bottom, right) in enumerate(tile_positions):
        tile = image[..., top // input_scale : bottom // input_scale, left // input_scale : right // input_scale]
        result = transform(vae, tile)
        if index == 0:
            canvas = result.new_zeros((1, result.shape[1], *weights.shape[-2:]))
        window = boundary_aware_window(
            *result.shape[-2:],
            top=top == 0,
            bottom=bottom == height,
            left=left == 0,
            right=right == width,
            device=image.device,
        )
        area = (
            ...,
            slice(top // output_scale, bottom // output_scale),
            slice(left // output_scale, right // output_scale),
        )
        canvas[area].addcmul_(result, window)
        weights[area].add_(window)
    return canvas.div_(weights.clamp_min_(1e-8))
