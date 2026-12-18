# Copyright 2024 The HuggingFace Team. All rights reserved.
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

from dataclasses import dataclass
from typing import ClassVar

import torch

from ..utils import get_logger
from ._common import _ALL_TRANSFORMER_BLOCK_IDENTIFIERS
from .cache import CacheConfig, CacheState, StateManager, TransformerBlockCacheHook
from .hooks import HookRegistry


logger = get_logger(__name__)  # pylint: disable=invalid-name

_FBC_LEADER_BLOCK_HOOK = "fbc_leader_block_hook"
_FBC_BLOCK_HOOK = "fbc_block_hook"


@dataclass
class FirstBlockCacheConfig(CacheConfig):
    r"""
    Configuration for [First Block
    Cache](https://github.com/chengzeyi/ParaAttention/blob/7a266123671b55e7e5a2fe9af3121f07a36afc78/README.md#first-block-cache-our-dynamic-caching).

    Args:
        threshold (`float`, defaults to `0.05`):
            The threshold to determine whether or not a forward pass through all layers of the model is required. A
            higher threshold usually results in a forward pass through a lower number of layers and faster inference,
            but might lead to poorer generation quality. A lower threshold may not result in significant generation
            speedup. The threshold is compared against the absmean difference of the residuals between the current and
            cached outputs from the first transformer block. If the difference is below the threshold, the forward pass
            is skipped.
    """

    threshold: float = 0.05

    _hook_names: ClassVar[tuple[str, ...]] = (_FBC_LEADER_BLOCK_HOOK, _FBC_BLOCK_HOOK)

    def apply(self, module: torch.nn.Module) -> None:
        apply_first_block_cache(module, self)


class FBCSharedBlockState:
    def __init__(self) -> None:
        super().__init__()

        self.head_block_output: torch.Tensor | tuple[torch.Tensor, ...] = None
        self.head_block_residual: torch.Tensor = None
        self.tail_block_residuals: torch.Tensor | tuple[torch.Tensor, ...] = None
        self.should_compute: bool = True


class FBCHeadBlockHook(TransformerBlockCacheHook):
    def __init__(self, state_manager: StateManager, threshold: float):
        super().__init__(state_manager)
        self.threshold = threshold

    def new_forward(self, module: torch.nn.Module, *args, **kwargs):
        original_hidden_states, _ = self.get_inputs(args, kwargs)

        output = self.compute(*args, **kwargs)
        hidden_states, encoder_hidden_states = self.get_outputs(output)
        hidden_states_residual = hidden_states - original_hidden_states

        shared_state: FBCSharedBlockState = self.state_manager.get_state()
        should_compute = self._should_compute_remaining_blocks(hidden_states_residual)
        shared_state.should_compute = should_compute

        if should_compute:
            shared_state.head_block_output = (hidden_states, encoder_hidden_states)
            shared_state.head_block_residual = hidden_states_residual
            return output

        hidden_states = hidden_states + shared_state.tail_block_residuals[0]
        if encoder_hidden_states is not None:
            encoder_hidden_states = encoder_hidden_states + shared_state.tail_block_residuals[1]
        return self.make_output(hidden_states, encoder_hidden_states)

    @torch.compiler.disable
    def _should_compute_remaining_blocks(self, hidden_states_residual: torch.Tensor) -> bool:
        shared_state = self.state_manager.get_state()
        if shared_state.head_block_residual is None:
            return True
        prev_hidden_states_residual = shared_state.head_block_residual
        absmean = (hidden_states_residual - prev_hidden_states_residual).abs().mean()
        prev_hidden_states_absmean = prev_hidden_states_residual.abs().mean()
        diff = (absmean / prev_hidden_states_absmean).item()
        return diff > self.threshold


class FBCBlockHook(TransformerBlockCacheHook):
    def __init__(self, state_manager: StateManager, is_tail: bool = False):
        super().__init__(state_manager)
        self.is_tail = is_tail

    def new_forward(self, module: torch.nn.Module, *args, **kwargs):
        shared_state: FBCSharedBlockState = self.state_manager.get_state()

        if not shared_state.should_compute:
            hidden_states, encoder_hidden_states = self.get_inputs(args, kwargs)
            return self.make_output(hidden_states, encoder_hidden_states)

        output = self.compute(*args, **kwargs)
        if self.is_tail:
            hidden_states, encoder_hidden_states = self.get_outputs(output)
            head_hidden_states, head_encoder_hidden_states = shared_state.head_block_output
            encoder_hidden_states_residual = None
            if encoder_hidden_states is not None:
                encoder_hidden_states_residual = encoder_hidden_states - head_encoder_hidden_states
            shared_state.tail_block_residuals = (hidden_states - head_hidden_states, encoder_hidden_states_residual)
        return output


def apply_first_block_cache(module: torch.nn.Module, config: FirstBlockCacheConfig) -> None:
    """
    Applies [First Block
    Cache](https://github.com/chengzeyi/ParaAttention/blob/4de137c5b96416489f06e43e19f2c14a772e28fd/README.md#first-block-cache-our-dynamic-caching)
    to a given module.

    First Block Cache builds on the ideas of [TeaCache](https://huggingface.co/papers/2411.19108). It is much simpler
    to implement generically for a wide range of models and has been integrated first for experimental purposes.

    Args:
        module (`torch.nn.Module`):
            The pytorch module to apply FBCache to. Typically, this should be a transformer architecture supported in
            Diffusers, such as `CogVideoXTransformer3DModel`, but external implementations may also work.
        config (`FirstBlockCacheConfig`):
            The configuration to use for applying the FBCache method.

    Example:
        ```python
        >>> import torch
        >>> from diffusers import CogView4Pipeline
        >>> from diffusers.hooks import apply_first_block_cache, FirstBlockCacheConfig

        >>> pipe = CogView4Pipeline.from_pretrained("THUDM/CogView4-6B", torch_dtype=torch.bfloat16)
        >>> pipe.to("cuda")

        >>> apply_first_block_cache(pipe.transformer, FirstBlockCacheConfig(threshold=0.2))

        >>> prompt = "A photo of an astronaut riding a horse on mars"
        >>> image = pipe(prompt, generator=torch.Generator().manual_seed(42)).images[0]
        >>> image.save("output.png")
        ```
    """

    state_manager = StateManager(CacheState.get(module), FBCSharedBlockState)
    remaining_blocks = []

    for name, submodule in module.named_children():
        if name not in _ALL_TRANSFORMER_BLOCK_IDENTIFIERS or not isinstance(submodule, torch.nn.ModuleList):
            continue
        for index, block in enumerate(submodule):
            remaining_blocks.append((f"{name}.{index}", block))

    head_block_name, head_block = remaining_blocks.pop(0)
    tail_block_name, tail_block = remaining_blocks.pop(-1)

    logger.debug(f"Applying FBCHeadBlockHook to '{head_block_name}'")
    _apply_fbc_head_block_hook(head_block, state_manager, config.threshold)

    for name, block in remaining_blocks:
        logger.debug(f"Applying FBCBlockHook to '{name}'")
        _apply_fbc_block_hook(block, state_manager)

    logger.debug(f"Applying FBCBlockHook to tail block '{tail_block_name}'")
    _apply_fbc_block_hook(tail_block, state_manager, is_tail=True)


def _apply_fbc_head_block_hook(block: torch.nn.Module, state_manager: StateManager, threshold: float) -> None:
    registry = HookRegistry.check_if_exists_or_initialize(block)
    hook = FBCHeadBlockHook(state_manager, threshold)
    registry.register_hook(hook, _FBC_LEADER_BLOCK_HOOK)


def _apply_fbc_block_hook(block: torch.nn.Module, state_manager: StateManager, is_tail: bool = False) -> None:
    registry = HookRegistry.check_if_exists_or_initialize(block)
    hook = FBCBlockHook(state_manager, is_tail)
    registry.register_hook(hook, _FBC_BLOCK_HOOK)
