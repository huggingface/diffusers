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

from dataclasses import dataclass
from typing import Callable, ClassVar

import torch

from ..utils.torch_utils import unwrap_module
from ._helpers import TransformerBlockMetadata, TransformerBlockRegistry
from .hooks import ModelHook


@dataclass(frozen=True)
class CacheContext:
    """Information a pipeline attaches to a denoising call for the cache hooks, via `cache_context`.

    `name` identifies the call (usually `"cond"` or `"uncond"`) and keys the per-context hook state; the remaining
    fields describe where the denoising loop is. Fields default to `None`.
    """

    name: str
    step_index: int | None = None
    num_inference_steps: int | None = None
    timestep: float | torch.Tensor | None = None
    sigma: float | None = None


_DEFAULT_CONTEXT = CacheContext(name="inference")


class CacheConfig:
    """Base class for cache configs. A subclass lists the hook names it registers in `_hook_names` and installs its
    hooks on a model in `apply`; `CacheMixin.enable_cache` and `disable_cache` use nothing else."""

    _hook_names: ClassVar[tuple[str, ...]] = ()

    def apply(self, module: torch.nn.Module) -> None:
        raise NotImplementedError(f"{type(self).__name__} must implement `apply(module)`.")


class CacheState:
    """Per-model owner of the active `CacheContext` and of every `StateManager` created for the model."""

    def __init__(self) -> None:
        self.context: CacheContext | None = None
        self.state_managers: list[StateManager] = []

    @classmethod
    def get(cls, module: torch.nn.Module) -> "CacheState":
        if not hasattr(module, "_diffusers_cache_state"):
            module._diffusers_cache_state = cls()
        return module._diffusers_cache_state

    def reset(self) -> None:
        for state_manager in self.state_managers:
            state_manager.reset()
        self.context = None


class StateManager:
    """Holds one state object per `CacheContext.name`, created lazily from `state_factory`."""

    def __init__(self, cache_state: CacheState, state_factory: Callable[[], object]):
        cache_state.state_managers.append(self)
        self._cache_state = cache_state
        self._state_factory = state_factory
        self._state_cache: dict[str, object] = {}

    @property
    def has_context(self) -> bool:
        return self._cache_state.context is not None

    @property
    def context(self) -> CacheContext:
        if self._cache_state.context is None:
            return _DEFAULT_CONTEXT
        return self._cache_state.context

    def get_state(self):
        name = self.context.name
        if name not in self._state_cache:
            self._state_cache[name] = self._state_factory()
        return self._state_cache[name]

    def reset(self) -> None:
        self._state_cache.clear()


class CacheHook(ModelHook):
    """Base class for cache hooks. Holds the `StateManager` and exposes the wrapped forward as `compute`."""

    def __init__(self, state_manager: StateManager) -> None:
        super().__init__()
        self.state_manager = state_manager

    def compute(self, *args, **kwargs):
        return self.fn_ref.original_forward(*args, **kwargs)


class BlockCacheHook(CacheHook):
    """Cache hook on a transformer block. Reads the block's input and output layout from `TransformerBlockRegistry`."""

    _metadata: TransformerBlockMetadata = None

    def initialize_hook(self, module: torch.nn.Module) -> torch.nn.Module:
        self._metadata = TransformerBlockRegistry.get(unwrap_module(module).__class__)
        return module

    def get_inputs(self, args, kwargs) -> tuple[torch.Tensor, torch.Tensor | None]:
        metadata = self._metadata
        hidden_states = metadata._get_parameter_from_args_kwargs(metadata.hidden_states_argument_name, args, kwargs)
        encoder_hidden_states = None
        if metadata.return_encoder_hidden_states_index is not None:
            encoder_hidden_states = metadata._get_parameter_from_args_kwargs(
                metadata.encoder_hidden_states_argument_name, args, kwargs
            )
        return hidden_states, encoder_hidden_states

    def get_outputs(self, output) -> tuple[torch.Tensor, torch.Tensor | None]:
        metadata = self._metadata
        if not isinstance(output, tuple):
            return output, None
        encoder_hidden_states = None
        if metadata.return_encoder_hidden_states_index is not None:
            encoder_hidden_states = output[metadata.return_encoder_hidden_states_index]
        return output[metadata.return_hidden_states_index], encoder_hidden_states

    def make_output(self, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor | None = None):
        metadata = self._metadata
        if metadata.return_encoder_hidden_states_index is None:
            return hidden_states
        output = [None] * (max(metadata.return_hidden_states_index, metadata.return_encoder_hidden_states_index) + 1)
        output[metadata.return_hidden_states_index] = hidden_states
        output[metadata.return_encoder_hidden_states_index] = encoder_hidden_states
        return tuple(output)
