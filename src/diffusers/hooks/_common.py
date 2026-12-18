# Copyright 2026 The HuggingFace Team. All rights reserved.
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

import functools
import inspect

import torch

from ..models.attention import AttentionModuleMixin, FeedForward, LuminaFeedForward
from ..models.attention_processor import Attention, MochiAttention


_ATTENTION_CLASSES = (Attention, MochiAttention, AttentionModuleMixin)
_FEEDFORWARD_CLASSES = (FeedForward, LuminaFeedForward)

_SPATIAL_TRANSFORMER_BLOCK_IDENTIFIERS = (
    "blocks",
    "transformer_blocks",
    "single_transformer_blocks",
    "layers",
    "visual_transformer_blocks",
)
_TEMPORAL_TRANSFORMER_BLOCK_IDENTIFIERS = ("temporal_transformer_blocks",)
_CROSS_TRANSFORMER_BLOCK_IDENTIFIERS = ("blocks", "transformer_blocks", "layers")

_ALL_TRANSFORMER_BLOCK_IDENTIFIERS = tuple(
    {
        *_SPATIAL_TRANSFORMER_BLOCK_IDENTIFIERS,
        *_TEMPORAL_TRANSFORMER_BLOCK_IDENTIFIERS,
        *_CROSS_TRANSFORMER_BLOCK_IDENTIFIERS,
    }
)

# Layers supported for group offloading and layerwise casting
_GO_LC_SUPPORTED_PYTORCH_LAYERS = (
    torch.nn.Conv1d,
    torch.nn.Conv2d,
    torch.nn.Conv3d,
    torch.nn.ConvTranspose1d,
    torch.nn.ConvTranspose2d,
    torch.nn.ConvTranspose3d,
    torch.nn.Linear,
    torch.nn.Embedding,
    # TODO(aryan): look into torch.nn.LayerNorm, torch.nn.GroupNorm later, seems to be causing some issues with CogVideoX
    # because of double invocation of the same norm layer in CogVideoXLayerNorm
)


def _get_submodule_from_fqn(module: torch.nn.Module, fqn: str) -> torch.nn.Module | None:
    for submodule_name, submodule in module.named_modules():
        if submodule_name == fqn:
            return submodule
    return None


@functools.lru_cache(maxsize=None)
def _forward_parameter_indices(block_cls: type) -> dict[str, int]:
    parameters = list(inspect.signature(block_cls.forward).parameters)[1:]
    return {name: index for index, name in enumerate(parameters)}


def _get_forward_argument(block_cls: type, name: str, args: tuple, kwargs: dict):
    if name in kwargs:
        return kwargs[name]
    index = _forward_parameter_indices(block_cls).get(name)
    if index is None or index >= len(args):
        return None
    return args[index]


def _get_block_inputs(block_cls: type, args: tuple, kwargs: dict) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return the main and text streams passed to a transformer block.

    Blocks whose forward does not name them `hidden_states` and `encoder_hidden_states` set `_cache_hidden_states_arg`
    and `_cache_encoder_hidden_states_arg` as class attributes.
    """
    hidden_states_arg = getattr(block_cls, "_cache_hidden_states_arg", "hidden_states")
    encoder_hidden_states_arg = getattr(block_cls, "_cache_encoder_hidden_states_arg", "encoder_hidden_states")
    hidden_states = _get_forward_argument(block_cls, hidden_states_arg, args, kwargs)
    if hidden_states is None:
        raise ValueError(
            f"`{hidden_states_arg}` was not passed to `{block_cls.__name__}.forward`. If the block names its main stream "
            "differently, set `_cache_hidden_states_arg` on the block class."
        )
    return hidden_states, _get_forward_argument(block_cls, encoder_hidden_states_arg, args, kwargs)
