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

import bisect
import ctypes
import hashlib
import itertools
import os
import sys
import threading
import weakref
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from enum import Enum
from typing import Set

import safetensors.torch
import torch
from torch.utils._python_dispatch import is_traceable_wrapper_subclass

from ..utils import get_logger, is_accelerate_available
from ..utils.torch_utils import TorchDeviceBackend
from ._common import _GO_LC_SUPPORTED_PYTORCH_LAYERS
from .hooks import HookRegistry, ModelHook


if is_accelerate_available():
    from accelerate.hooks import AlignDevicesHook, CpuOffload
    from accelerate.utils import send_to_device


logger = get_logger(__name__)  # pylint: disable=invalid-name

_STREAM_PINNED_STAGING: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
# Slices of the staging buffer start at multiples of this, so every dtype can view its slice.
_STAGING_ALIGNMENT_BYTES = 16


def _apply_to_inner_tensors(tensor: torch.Tensor, fn) -> torch.Tensor:
    """Rebuild a wrapper subclass tensor with `fn` applied to each of its inner tensors.

    Wrapper subclasses differ in which tensor methods they implement and how: `.cpu()` can return the same object,
    `.pin_memory()` can dequantize, `.to()` can drop `non_blocking`, and the inner tensors can be stored on a nested
    object rather than as attributes. Going through `__tensor_flatten__`/`__tensor_unflatten__` only relies on the
    protocol that every wrapper subclass implements, and always returns a new wrapper so `tensor` is not mutated.
    """
    inner_tensor_names, ctx = tensor.__tensor_flatten__()
    inner_tensors = {}
    for attr_name in inner_tensor_names:
        inner_tensor = getattr(tensor, attr_name)
        if is_traceable_wrapper_subclass(inner_tensor):
            inner_tensors[attr_name] = _apply_to_inner_tensors(inner_tensor, fn)
        else:
            inner_tensors[attr_name] = fn(inner_tensor)
    return type(tensor).__tensor_unflatten__(inner_tensors, ctx, tensor.shape, tensor.stride())


def _swap_wrapper_tensor(param: torch.Tensor, source: torch.Tensor) -> None:
    """Replace the contents of a wrapper subclass parameter with those of `source` via `swap_tensors`.

    `param.data = source` does not work for `_make_wrapper_subclass` tensors because the `.data` setter only replaces
    the outer wrapper storage while leaving the subclass's inner tensors (e.g. TorchAO's `.qdata`, `.scale`) on the
    original device. `swap_tensors` swaps the full tensor contents in-place, preserving the parameter's identity so
    that any dict keyed by `id(param)` remains valid.

    `source` ends up holding the previous contents of `param`, so it must be a tensor that is not used afterwards.

    Refer to https://github.com/huggingface/diffusers/pull/13276#discussion_r2944471548 for the full discussion.
    """
    torch.utils.swap_tensors(param, source)


def _pin_memory(tensor: torch.Tensor) -> torch.Tensor:
    if is_traceable_wrapper_subclass(tensor):
        return _apply_to_inner_tensors(tensor, _pin_memory)
    return tensor if tensor.is_pinned() else tensor.pin_memory()


def _can_stage(tensor: torch.Tensor) -> bool:
    return not is_traceable_wrapper_subclass(tensor) and not tensor.is_pinned() and tensor.is_contiguous()


def _staging_nbytes(tensor: torch.Tensor) -> int:
    nbytes = tensor.numel() * tensor.element_size()
    return -(-nbytes // _STAGING_ALIGNMENT_BYTES) * _STAGING_ALIGNMENT_BYTES


def _record_stream_wrapper_tensor(param: torch.Tensor, stream) -> None:
    """Record stream for all inner tensors of a wrapper subclass parameter."""
    inner_tensor_names, _ = param.__tensor_flatten__()
    for attr_name in inner_tensor_names:
        inner_tensor = getattr(param, attr_name)
        if is_traceable_wrapper_subclass(inner_tensor):
            _record_stream_wrapper_tensor(inner_tensor, stream)
        else:
            inner_tensor.record_stream(stream)


# fmt: off
_GROUP_OFFLOADING = "group_offloading"
_LAYER_EXECUTION_TRACKER = "layer_execution_tracker"
_LAZY_PREFETCH_GROUP_OFFLOADING = "lazy_prefetch_group_offloading"
_GROUP_ID_LAZY_LEAF = "lazy_leafs"
# fmt: on


class GroupOffloadingType(str, Enum):
    BLOCK_LEVEL = "block_level"
    LEAF_LEVEL = "leaf_level"


@dataclass
class GroupOffloadingConfig:
    onload_device: torch.device
    offload_device: torch.device
    offload_type: GroupOffloadingType
    non_blocking: bool
    record_stream: bool
    low_cpu_mem_usage: bool
    num_blocks_per_group: int | None = None
    offload_to_disk_path: str | None = None
    stream: torch.cuda.Stream | torch.Stream | None = None
    block_modules: list[str] | None = None
    exclude_kwargs: list[str] | None = None
    module_prefix: str = ""
    pin_cpu_memory_in_place: bool = False


class ModuleGroup:
    def __init__(
        self,
        modules: list[torch.nn.Module],
        offload_device: torch.device,
        onload_device: torch.device,
        offload_leader: torch.nn.Module,
        onload_leader: torch.nn.Module | None = None,
        parameters: list[torch.nn.Parameter] | None = None,
        buffers: list[torch.Tensor] | None = None,
        non_blocking: bool = False,
        stream: torch.cuda.Stream | torch.Stream | None = None,
        record_stream: bool | None = False,
        low_cpu_mem_usage: bool = False,
        onload_self: bool = True,
        offload_to_disk_path: str | None = None,
        group_id: int | str | None = None,
    ) -> None:
        self.modules = modules
        self.offload_device = offload_device
        self.onload_device = onload_device
        self.offload_leader = offload_leader
        self.onload_leader = onload_leader
        self.parameters = parameters or []
        self.buffers = buffers or []
        self.non_blocking = non_blocking or stream is not None
        self.stream = stream
        self.record_stream = record_stream
        self.onload_self = onload_self
        self.low_cpu_mem_usage = low_cpu_mem_usage
        # Streamed groups copy from CPU tensors kept here; low_cpu_mem_usage groups keep them to restore the
        # original (e.g. memory-mapped) storage on offload instead of copying the weights back.
        self.keep_cpu_copies = stream is not None or low_cpu_mem_usage

        self.offload_to_disk_path = offload_to_disk_path
        self._is_offloaded_to_disk = False

        if self.offload_to_disk_path is not None:
            # Instead of `group_id or str(id(self))` we do this because `group_id` can be "" as well.
            self.group_id = group_id if group_id is not None else str(id(self))
            short_hash = _compute_group_hash(self.group_id)
            self.safetensors_file_path = os.path.join(self.offload_to_disk_path, f"group_{short_hash}.safetensors")

            all_tensors = []
            for module in self.modules:
                all_tensors.extend(list(module.parameters()))
                all_tensors.extend(list(module.buffers()))
            all_tensors.extend(self.parameters)
            all_tensors.extend(self.buffers)
            all_tensors = list(dict.fromkeys(all_tensors))  # Remove duplicates

            self.tensor_to_key = {tensor: f"tensor_{i}" for i, tensor in enumerate(all_tensors)}
            self.key_to_tensor = {v: k for k, v in self.tensor_to_key.items()}
            self.cpu_param_dict = {}
            # Buffers can be read without calling the forward of the module that owns them (e.g. a pipeline reading a
            # VAE's batch norm running statistics), so they may never be onloaded. Keep their values on the offload
            # device instead of the uninitialized tensors that offloaded parameters get.
            buffers = [buffer for module in self.modules for buffer in module.buffers()] + self.buffers
            self.cpu_buffer_dict = {buffer: buffer.data.to(self.offload_device) for buffer in buffers}
        else:
            self.cpu_param_dict = self._init_cpu_param_dict()

        self._torch_accelerator_module = TorchDeviceBackend(self.onload_device)

    @staticmethod
    def _to_cpu(tensor, low_cpu_mem_usage):
        if is_traceable_wrapper_subclass(tensor):
            t = _apply_to_inner_tensors(tensor, lambda inner_tensor: inner_tensor.data.cpu())
        else:
            t = tensor.data.cpu()
        return t if low_cpu_mem_usage else _pin_memory(t)

    def _init_cpu_param_dict(self):
        cpu_param_dict = {}
        if not self.keep_cpu_copies:
            return cpu_param_dict

        for module in self.modules:
            for param in module.parameters():
                cpu_param_dict[param] = self._to_cpu(param, self.low_cpu_mem_usage)
            for buffer in module.buffers():
                cpu_param_dict[buffer] = self._to_cpu(buffer, self.low_cpu_mem_usage)

        for param in self.parameters:
            cpu_param_dict[param] = self._to_cpu(param, self.low_cpu_mem_usage)

        for buffer in self.buffers:
            cpu_param_dict[buffer] = self._to_cpu(buffer, self.low_cpu_mem_usage)

        return cpu_param_dict

    @contextmanager
    def _pinned_memory_tensors(self):
        try:
            if self.stream is not None and self.low_cpu_mem_usage:
                staging_bytes = sum(
                    _staging_nbytes(tensor) for tensor in self.cpu_param_dict.values() if _can_stage(tensor)
                )
                staging = None
                if staging_bytes > 0:
                    # One buffer per stream is enough: `_onload_from_memory` synchronizes the stream before
                    # refilling it, so the previous transfer out of it has finished.
                    staging = _STREAM_PINNED_STAGING.get(self.stream)
                    if staging is None or staging.numel() < staging_bytes:
                        # A byte buffer: tensors of different dtypes share it, each viewing its own slice.
                        staging = torch.empty(staging_bytes, dtype=torch.uint8, pin_memory=True)
                        _STREAM_PINNED_STAGING[self.stream] = staging

                offset = 0
                pinned_dict = {}
                for param, tensor in self.cpu_param_dict.items():
                    if staging is not None and _can_stage(tensor):
                        nbytes = tensor.numel() * tensor.element_size()
                        view = staging[offset : offset + nbytes].view(tensor.dtype).reshape(tensor.shape)
                        view.copy_(tensor)
                        pinned_dict[param] = view
                        offset += _staging_nbytes(tensor)
                    else:
                        pinned_dict[param] = _pin_memory(tensor)
            else:
                pinned_dict = {param: _pin_memory(tensor) for param, tensor in self.cpu_param_dict.items()}
            yield pinned_dict
        finally:
            pinned_dict = None

    def _transfer_tensor_to_device(self, tensor, source_tensor, default_stream):
        if is_traceable_wrapper_subclass(tensor):
            moved = _apply_to_inner_tensors(
                source_tensor, lambda inner_tensor: inner_tensor.to(self.onload_device, non_blocking=self.non_blocking)
            )
            _swap_wrapper_tensor(tensor, moved)
        else:
            tensor.data = source_tensor.to(self.onload_device, non_blocking=self.non_blocking)
        if self.record_stream:
            if is_traceable_wrapper_subclass(tensor):
                _record_stream_wrapper_tensor(tensor, default_stream)
            else:
                tensor.data.record_stream(default_stream)

    def _process_tensors_from_modules(self, pinned_memory=None, default_stream=None):
        for group_module in self.modules:
            for param in group_module.parameters():
                source = pinned_memory[param] if pinned_memory else param.data
                self._transfer_tensor_to_device(param, source, default_stream)
            for buffer in group_module.buffers():
                source = pinned_memory[buffer] if pinned_memory else buffer.data
                self._transfer_tensor_to_device(buffer, source, default_stream)

        for param in self.parameters:
            source = pinned_memory[param] if pinned_memory else param.data
            self._transfer_tensor_to_device(param, source, default_stream)

        for buffer in self.buffers:
            source = pinned_memory[buffer] if pinned_memory else buffer.data
            self._transfer_tensor_to_device(buffer, source, default_stream)

    def _check_disk_offload_wrapper_tensors(self):
        all_tensors = list(self.tensor_to_key.keys())
        wrapper_tensor_types = {type(t).__name__ for t in all_tensors if is_traceable_wrapper_subclass(t)}
        if wrapper_tensor_types:
            raise ValueError(
                f"Disk offloading is not supported for wrapper subclass tensors ({sorted(wrapper_tensor_types)}) "
                "because safetensors cannot serialize them. Use memory offloading instead by not "
                "setting `offload_to_disk_path`."
            )

    def _onload_from_disk(self):
        self._check_disk_offload_wrapper_tensors()

        if self.stream is not None:
            # Wait for previous Host->Device transfer to complete
            self.stream.synchronize()

        context = nullcontext() if self.stream is None else self._torch_accelerator_module.stream(self.stream)
        current_stream = self._torch_accelerator_module.current_stream() if self.record_stream else None

        with context:
            if self.stream is not None:
                # Load to CPU first, pin memory, then async copy to the target device
                loaded_tensors = safetensors.torch.load_file(self.safetensors_file_path, device="cpu")
                for key, tensor_obj in self.key_to_tensor.items():
                    pinned_tensor = loaded_tensors[key].pin_memory()
                    tensor_obj.data = pinned_tensor.to(self.onload_device, non_blocking=self.non_blocking)
                    if self.record_stream:
                        tensor_obj.data.record_stream(current_stream)
            else:
                # Load directly to the target device
                onload_device = (
                    self.onload_device.type if isinstance(self.onload_device, torch.device) else self.onload_device
                )
                loaded_tensors = safetensors.torch.load_file(self.safetensors_file_path, device=onload_device)
                for key, tensor_obj in self.key_to_tensor.items():
                    tensor_obj.data = loaded_tensors[key]

    def _onload_from_memory(self):
        if self.stream is not None:
            # Wait for previous Host->Device transfer to complete
            self.stream.synchronize()

        context = nullcontext() if self.stream is None else self._torch_accelerator_module.stream(self.stream)
        default_stream = self._torch_accelerator_module.current_stream() if self.stream is not None else None

        with context:
            if self.stream is not None:
                with self._pinned_memory_tensors() as pinned_memory:
                    self._process_tensors_from_modules(pinned_memory, default_stream=default_stream)
            else:
                self._process_tensors_from_modules(None)

    def _offload_to_disk(self):
        self._check_disk_offload_wrapper_tensors()

        # Releasing the onloaded tensors below frees their device memory, which the compute stream may still be
        # reading. `record_stream` already prevents the allocator from reusing it too early.
        if self.stream is not None and not self.record_stream:
            self._torch_accelerator_module.current_stream().synchronize()

        # TODO: we can potentially optimize this code path by checking if the _all_ the desired
        # safetensor files exist on the disk and if so, skip this step entirely, reducing IO
        # overhead. Currently, we just check if the given `safetensors_file_path` exists and if not
        # we perform a write.
        # Check if the file has been saved in this session or if it already exists on disk.
        if not self._is_offloaded_to_disk and not os.path.exists(self.safetensors_file_path):
            os.makedirs(os.path.dirname(self.safetensors_file_path), exist_ok=True)
            tensors_to_save = {key: tensor.data.to(self.offload_device) for tensor, key in self.tensor_to_key.items()}
            safetensors.torch.save_file(tensors_to_save, self.safetensors_file_path)

        # The group is now considered offloaded to disk for the rest of the session.
        self._is_offloaded_to_disk = True

        # Free the RAM held by the parameters; they are reloaded from disk on onload. Buffers keep their values.
        for tensor_obj in self.tensor_to_key.keys():
            if tensor_obj in self.cpu_buffer_dict:
                tensor_obj.data = self.cpu_buffer_dict[tensor_obj]
            else:
                tensor_obj.data = torch.empty_like(tensor_obj.data, device=self.offload_device)

    def _offload_to_memory(self):
        if self.keep_cpu_copies:
            if self.stream is not None and not self.record_stream:
                self._torch_accelerator_module.current_stream().synchronize()

            for group_module in self.modules:
                for param in group_module.parameters():
                    if is_traceable_wrapper_subclass(param):
                        _swap_wrapper_tensor(param, _apply_to_inner_tensors(self.cpu_param_dict[param], lambda t: t))
                    else:
                        param.data = self.cpu_param_dict[param]
            for param in self.parameters:
                if is_traceable_wrapper_subclass(param):
                    _swap_wrapper_tensor(param, _apply_to_inner_tensors(self.cpu_param_dict[param], lambda t: t))
                else:
                    param.data = self.cpu_param_dict[param]
            for buffer in self.buffers:
                if is_traceable_wrapper_subclass(buffer):
                    _swap_wrapper_tensor(buffer, _apply_to_inner_tensors(self.cpu_param_dict[buffer], lambda t: t))
                else:
                    buffer.data = self.cpu_param_dict[buffer]
        else:
            for group_module in self.modules:
                group_module.to(self.offload_device, non_blocking=False)
            for param in self.parameters:
                if is_traceable_wrapper_subclass(param):
                    moved = _apply_to_inner_tensors(param, lambda t: t.to(self.offload_device, non_blocking=False))
                    _swap_wrapper_tensor(param, moved)
                else:
                    param.data = param.data.to(self.offload_device, non_blocking=False)
            for buffer in self.buffers:
                if is_traceable_wrapper_subclass(buffer):
                    moved = _apply_to_inner_tensors(buffer, lambda t: t.to(self.offload_device, non_blocking=False))
                    _swap_wrapper_tensor(buffer, moved)
                else:
                    buffer.data = buffer.data.to(self.offload_device, non_blocking=False)

    @torch.compiler.disable()
    def onload_(self):
        r"""Onloads the group of parameters to the onload_device."""
        if self.offload_to_disk_path is not None:
            self._onload_from_disk()
        else:
            self._onload_from_memory()

    @torch.compiler.disable()
    def offload_(self):
        r"""Offloads the group of parameters to the offload_device."""
        if self.offload_to_disk_path:
            self._offload_to_disk()
        else:
            self._offload_to_memory()


class GroupOffloadingHook(ModelHook):
    r"""
    A hook that offloads groups of torch.nn.Module to the CPU for storage and onloads to accelerator device for
    computation. Each group has one "onload leader" module that is responsible for onloading, and an "offload leader"
    module that is responsible for offloading. If prefetching is enabled, the onload leader of the previous module
    group is responsible for onloading the current module group.
    """

    _is_stateful = False

    def __init__(self, group: ModuleGroup, *, config: GroupOffloadingConfig) -> None:
        self.group = group
        self.next_group: ModuleGroup | None = None
        self.config = config

    def initialize_hook(self, module: torch.nn.Module) -> torch.nn.Module:
        if self.group.offload_leader == module:
            self.group.offload_()
        return module

    def pre_forward(self, module: torch.nn.Module, *args, **kwargs):
        # If there wasn't an onload_leader assigned, we assume that the submodule that first called its forward
        # method is the onload_leader of the group.
        if self.group.onload_leader is None:
            self.group.onload_leader = module

        # If the current module is the onload_leader of the group, we onload the group if it is supposed
        # to onload itself. In the case of using prefetching with streams, we onload the next group if
        # it is not supposed to onload itself.
        if self.group.onload_leader == module:
            if self.group.onload_self:
                self.group.onload_()
            else:
                # onload_self=False means this group relies on prefetching from a previous group.
                # However, for conditionally-executed modules (e.g. patch_short/patch_mid/patch_long in Helios),
                # the prefetch chain may not cover them if they were absent during the first forward pass
                # when the execution order was traced. In that case, their weights remain on offload_device,
                # so we fall back to a synchronous onload here.
                params = [p for m in self.group.modules for p in m.parameters()] + list(self.group.parameters)
                if params and params[0].device == self.group.offload_device:
                    self.group.onload_()
                    if self.group.stream is not None:
                        self.group.stream.synchronize()

            should_onload_next_group = self.next_group is not None and not self.next_group.onload_self
            if should_onload_next_group:
                self.next_group.onload_()

            should_synchronize = (
                not self.group.onload_self and self.group.stream is not None and not should_onload_next_group
            )
            if should_synchronize:
                # If this group didn't onload itself, it means it was asynchronously onloaded by the
                # previous group. We need to synchronize the side stream to ensure parameters
                # are completely loaded to proceed with forward pass. Without this, uninitialized
                # weights will be used in the computation, leading to incorrect results
                # Also, we should only do this synchronization if we don't already do it from the sync call in
                # self.next_group.onload_, hence the `not should_onload_next_group` check.
                self.group.stream.synchronize()

        args = send_to_device(args, self.group.onload_device, non_blocking=self.group.non_blocking)

        # Some Autoencoder models use a feature cache that is passed through submodules
        # and modified in place. The `send_to_device` call returns a copy of this feature cache object
        # which breaks the inplace updates. Use `exclude_kwargs` to mark these cache features
        exclude_kwargs = self.config.exclude_kwargs or []
        if exclude_kwargs:
            moved_kwargs = send_to_device(
                {k: v for k, v in kwargs.items() if k not in exclude_kwargs},
                self.group.onload_device,
                non_blocking=self.group.non_blocking,
            )
            kwargs.update(moved_kwargs)
        else:
            kwargs = send_to_device(kwargs, self.group.onload_device, non_blocking=self.group.non_blocking)

        return args, kwargs

    def post_forward(self, module: torch.nn.Module, output):
        if self.group.offload_leader == module:
            self.group.offload_()
        return output


class LazyPrefetchGroupOffloadingHook(ModelHook):
    r"""
    A hook, used in conjunction with GroupOffloadingHook, that applies lazy prefetching to groups of torch.nn.Module.
    This hook is used to determine the order in which the layers are executed during the forward pass. Once the layer
    invocation order is known, assignments of the next_group attribute for prefetching can be made, which allows
    prefetching groups in the correct order.
    """

    _is_stateful = False

    def __init__(self):
        self.execution_order: list[tuple[str, torch.nn.Module]] = []
        self._layer_execution_tracker_module_names = set()

    def initialize_hook(self, module):
        def make_execution_order_update_callback(current_name, current_submodule):
            def callback():
                if not torch.compiler.is_compiling():
                    logger.debug(f"Adding {current_name} to the execution order")
                self.execution_order.append((current_name, current_submodule))

            return callback

        # To every submodule that contains a group offloading hook (at this point, no prefetching is enabled for any
        # of the groups), we add a layer execution tracker hook that will be used to determine the order in which the
        # layers are executed during the forward pass.
        for name, submodule in module.named_modules():
            if name == "" or not hasattr(submodule, "_diffusers_hook"):
                continue

            registry = HookRegistry.check_if_exists_or_initialize(submodule)
            group_offloading_hook = registry.get_hook(_GROUP_OFFLOADING)

            if group_offloading_hook is not None:
                # For the first forward pass, we have to load in a blocking manner
                group_offloading_hook.group.non_blocking = False
                layer_tracker_hook = LayerExecutionTrackerHook(make_execution_order_update_callback(name, submodule))
                registry.register_hook(layer_tracker_hook, _LAYER_EXECUTION_TRACKER)
                self._layer_execution_tracker_module_names.add(name)

        return module

    def post_forward(self, module, output):
        # At this point, for the current modules' submodules, we know the execution order of the layers. We can now
        # remove the layer execution tracker hooks and apply prefetching by setting the next_group attribute for each
        # group offloading hook.
        num_executed = len(self.execution_order)
        execution_order_module_names = {name for name, _ in self.execution_order}

        # It may be possible that some layers were not executed during the forward pass. This can happen if the layer
        # is not used in the forward pass, or if the layer is not executed due to some other reason. In such cases, we
        # may not be able to apply prefetching in the correct order, which can lead to device-mismatch related errors
        # if the missing layers end up being executed in the future.
        if execution_order_module_names != self._layer_execution_tracker_module_names:
            unexecuted_layers = list(self._layer_execution_tracker_module_names - execution_order_module_names)
            if not torch.compiler.is_compiling():
                logger.warning(
                    "It seems like some layers were not executed during the forward pass. This may lead to problems when "
                    "applying lazy prefetching with automatic tracing and lead to device-mismatch related errors. Please "
                    "make sure that all layers are executed during the forward pass. The following layers were not executed:\n"
                    f"{unexecuted_layers=}"
                )

        # Remove the layer execution tracker hooks from the submodules
        base_module_registry = module._diffusers_hook
        registries = [submodule._diffusers_hook for _, submodule in self.execution_order]
        group_offloading_hooks = [registry.get_hook(_GROUP_OFFLOADING) for registry in registries]

        for i in range(num_executed):
            registries[i].remove_hook(_LAYER_EXECUTION_TRACKER, recurse=False)

        # Remove the current lazy prefetch group offloading hook so that it doesn't interfere with the next forward pass
        base_module_registry.remove_hook(_LAZY_PREFETCH_GROUP_OFFLOADING, recurse=False)

        # LazyPrefetchGroupOffloadingHook is only used with streams, so we know that non_blocking should be True.
        # We disable non_blocking for the first forward pass, but need to enable it for the subsequent passes to
        # see the benefits of prefetching.
        for hook in group_offloading_hooks:
            hook.group.non_blocking = True

        # Set required attributes for prefetching
        if num_executed > 0:
            base_module_group_offloading_hook = base_module_registry.get_hook(_GROUP_OFFLOADING)
            base_module_group_offloading_hook.next_group = group_offloading_hooks[0].group
            base_module_group_offloading_hook.next_group.onload_self = False

        for i in range(num_executed - 1):
            name1, _ = self.execution_order[i]
            name2, _ = self.execution_order[i + 1]
            if not torch.compiler.is_compiling():
                logger.debug(f"Applying lazy prefetch group offloading from {name1} to {name2}")
            group_offloading_hooks[i].next_group = group_offloading_hooks[i + 1].group
            group_offloading_hooks[i].next_group.onload_self = False

        return output


class LayerExecutionTrackerHook(ModelHook):
    r"""
    A hook that tracks the order in which the layers are executed during the forward pass by calling back to the
    LazyPrefetchGroupOffloadingHook to update the execution order.
    """

    _is_stateful = False

    def __init__(self, execution_order_update_callback):
        self.execution_order_update_callback = execution_order_update_callback

    def pre_forward(self, module, *args, **kwargs):
        self.execution_order_update_callback()
        return args, kwargs


def apply_group_offloading(
    module: torch.nn.Module,
    onload_device: str | torch.device,
    offload_device: str | torch.device = torch.device("cpu"),
    offload_type: str | GroupOffloadingType = "block_level",
    num_blocks_per_group: int | None = None,
    non_blocking: bool = False,
    use_stream: bool = False,
    record_stream: bool = False,
    low_cpu_mem_usage: bool = False,
    offload_to_disk_path: str | None = None,
    block_modules: list[str] | None = None,
    exclude_kwargs: list[str] | None = None,
    pin_cpu_memory_in_place: bool = False,
) -> None:
    r"""
    Applies group offloading to the internal layers of a torch.nn.Module. To understand what group offloading is, and
    where it is beneficial, we need to first provide some context on how other supported offloading methods work.

    Typically, offloading is done at two levels:
    - Module-level: In Diffusers, this can be enabled using the `ModelMixin::enable_model_cpu_offload()` method. It
      works by offloading each component of a pipeline to the CPU for storage, and onloading to the accelerator device
      when needed for computation. This method is more memory-efficient than keeping all components on the accelerator,
      but the memory requirements are still quite high. For this method to work, one needs memory equivalent to size of
      the model in runtime dtype + size of largest intermediate activation tensors to be able to complete the forward
      pass.
    - Leaf-level: In Diffusers, this can be enabled using the `ModelMixin::enable_sequential_cpu_offload()` method. It
      works by offloading the lowest leaf-level parameters of the computation graph to the CPU for storage, and
      onloading only the leafs to the accelerator device for computation. This uses the lowest amount of accelerator
      memory, but can be slower due to the excessive number of device synchronizations.

    Group offloading is a middle ground between the two methods. It works by offloading groups of internal layers,
    (either `torch.nn.ModuleList` or `torch.nn.Sequential`). This method uses lower memory than module-level
    offloading. It is also faster than leaf-level/sequential offloading, as the number of device synchronizations is
    reduced.

    Another supported feature (for CUDA devices with support for asynchronous data transfer streams) is the ability to
    overlap data transfer and computation to reduce the overall execution time compared to sequential offloading. This
    is enabled using layer prefetching with streams, i.e., the layer that is to be executed next starts onloading to
    the accelerator device while the current layer is being executed - this increases the memory requirements slightly.
    Note that this implementation also supports leaf-level offloading but can be made much faster when using streams.

    Args:
        module (`torch.nn.Module`):
            The module to which group offloading is applied.
        onload_device (`torch.device`):
            The device to which the group of modules are onloaded.
        offload_device (`torch.device`, defaults to `torch.device("cpu")`):
            The device to which the group of modules are offloaded. This should typically be the CPU. Default is CPU.
        offload_type (`str` or `GroupOffloadingType`, defaults to "block_level"):
            The type of offloading to be applied. Can be one of "block_level" or "leaf_level". Default is
            "block_level".
        offload_to_disk_path (`str`, *optional*, defaults to `None`):
            The path to the directory where parameters will be offloaded. Setting this option can be useful in limited
            RAM environment settings where a reasonable speed-memory trade-off is desired.
        num_blocks_per_group (`int`, *optional*):
            The number of blocks per group when using offload_type="block_level". This is required when using
            offload_type="block_level".
        non_blocking (`bool`, defaults to `False`):
            If True, offloading and onloading is done with non-blocking data transfer.
        use_stream (`bool`, defaults to `False`):
            If True, offloading and onloading is done asynchronously using a CUDA stream. This can be useful for
            overlapping computation and data transfer.
        record_stream (`bool`, defaults to `False`): When enabled with `use_stream`, it marks the current tensor
            as having been used by this stream. It is faster at the expense of slightly more memory usage. Refer to the
            [PyTorch official docs](https://pytorch.org/docs/stable/generated/torch.Tensor.record_stream.html) more
            details.
        low_cpu_mem_usage (`bool`, defaults to `False`):
            If True, the CPU memory usage is minimized by pinning tensors on-the-fly instead of pre-pinning them. This
            option only matters when using streamed CPU offloading (i.e. `use_stream=True`). This can be useful when
            the CPU memory is a bottleneck but may counteract the benefits of using streams.
        block_modules (`list[str]`, *optional*):
            List of module names that should be treated as blocks for offloading. If provided, only these modules will
            be considered for block-level offloading. If not provided, the default block detection logic will be used.
        exclude_kwargs (`list[str]`, *optional*):
            List of kwarg keys that should not be processed by send_to_device. This is useful for mutable state like
            caching lists that need to maintain their object identity across forward passes. If not provided, will be
            inferred from the module's `_skip_keys` attribute if it exists.
        pin_cpu_memory_in_place (`bool`, defaults to `False`):
            Only supported with `use_stream=True`, `low_cpu_mem_usage=True`, and no `offload_to_disk_path`. On Linux
            with CUDA or ROCm, page-locks the memory-mapped `.safetensors` files backing the module's CPU weights in
            place via `cudaHostRegister`. Streamed onloading can then copy directly from those mapped pages to the GPU
            without copying each block into a pinned staging buffer on every forward pass and without allocating a
            second copy of the weights in RAM. The mapped pages stay resident in RAM until the module is garbage
            collected. Tensors not backed by a file mapping (and non-Linux platforms) fall back to pinned staging.

    Example:
        ```python
        >>> from diffusers import CogVideoXTransformer3DModel
        >>> from diffusers.hooks import apply_group_offloading

        >>> transformer = CogVideoXTransformer3DModel.from_pretrained(
        ...     "THUDM/CogVideoX-5b", subfolder="transformer", torch_dtype=torch.bfloat16
        ... )

        >>> apply_group_offloading(
        ...     transformer,
        ...     onload_device=torch.device("cuda"),
        ...     offload_device=torch.device("cpu"),
        ...     offload_type="block_level",
        ...     num_blocks_per_group=2,
        ...     use_stream=True,
        ... )
        ```
    """

    onload_device = torch.device(onload_device) if isinstance(onload_device, str) else onload_device
    offload_device = torch.device(offload_device) if isinstance(offload_device, str) else offload_device
    offload_type = GroupOffloadingType(offload_type)

    stream = None
    if use_stream:
        backend = TorchDeviceBackend(onload_device)
        if onload_device.type == "cpu" or not hasattr(backend, "Stream"):
            raise ValueError(
                "Using streams for data transfer requires an onload device whose backend implements streams, "
                f"got `{onload_device.type}`. Pass `use_stream=False`."
            )
        stream = backend.Stream()

    if not use_stream and record_stream:
        raise ValueError("`record_stream` cannot be True when `use_stream=False`.")
    if pin_cpu_memory_in_place and not (use_stream and low_cpu_mem_usage and offload_to_disk_path is None):
        raise ValueError(
            "`pin_cpu_memory_in_place=True` requires `use_stream=True`, `low_cpu_mem_usage=True` and no `offload_to_disk_path`."
        )
    if offload_type == GroupOffloadingType.BLOCK_LEVEL and num_blocks_per_group is None:
        raise ValueError("`num_blocks_per_group` must be provided when using `offload_type='block_level'.")

    _raise_error_if_accelerate_model_or_sequential_hook_present(module)

    if block_modules is None:
        block_modules = getattr(module, "_group_offload_block_modules", None)

    if exclude_kwargs is None:
        exclude_kwargs = getattr(module, "_skip_keys", None)

    config = GroupOffloadingConfig(
        onload_device=onload_device,
        offload_device=offload_device,
        offload_type=offload_type,
        num_blocks_per_group=num_blocks_per_group,
        non_blocking=non_blocking,
        stream=stream,
        record_stream=record_stream,
        low_cpu_mem_usage=low_cpu_mem_usage,
        offload_to_disk_path=offload_to_disk_path,
        block_modules=block_modules,
        exclude_kwargs=exclude_kwargs,
        pin_cpu_memory_in_place=pin_cpu_memory_in_place,
    )
    _apply_group_offloading(module, config)


def _apply_group_offloading(module: torch.nn.Module, config: GroupOffloadingConfig) -> None:
    if config.offload_type == GroupOffloadingType.BLOCK_LEVEL:
        _apply_group_offloading_block_level(module, config)
    elif config.offload_type == GroupOffloadingType.LEAF_LEVEL:
        _apply_group_offloading_leaf_level(module, config)
    else:
        assert False
    if config.pin_cpu_memory_in_place:
        _pin_cpu_tensors_in_place(module)


_CUDA_HOST_REGISTER_READ_ONLY = 8


def _clear_last_cuda_error() -> None:
    # A failed `cudaHostRegister` leaves a sticky error in the runtime that PyTorch would surface later.
    # `RTLD_NOLOAD` ensures we only clear libraries PyTorch has already loaded into the process.
    mode = ctypes.DEFAULT_MODE | getattr(os, "RTLD_NOLOAD", 0)
    for library, name in (
        ("libcudart.so.13", "cudaGetLastError"),
        ("libcudart.so.12", "cudaGetLastError"),
        ("libcudart.so.11.0", "cudaGetLastError"),
        ("libamdhip64.so.7", "hipGetLastError"),
        ("libamdhip64.so.6", "hipGetLastError"),
    ):
        try:
            getattr(ctypes.CDLL(library, mode=mode), name)()
        except (OSError, AttributeError):
            continue


@dataclass
class _PinnedMmapEntry:
    refcount: int
    storage: torch.UntypedStorage


class _PinnedMmapRegistry:
    """Process-wide refcount table for memory-mapped file ranges pinned with `cudaHostRegister`.

    `cudaHostRegister` is process-global in the CUDA/HIP runtime and is not reference-counted: registering the same
    address range twice fails with `cudaErrorHostMemoryAlreadyRegistered`, and one `cudaHostUnregister` unpins it for
    the whole process. Tracking active `(start, end)` ranges here lets multiple modules share a mapped checkpoint file
    safely and keeps one `UntypedStorage` handle alive until the range is unregistered.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[tuple[int, int], _PinnedMmapEntry] = {}

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def contains(self, mapping: tuple[int, int]) -> bool:
        with self._lock:
            return mapping in self._entries

    def ranges(self) -> list[tuple[int, int]]:
        with self._lock:
            return list(self._entries.keys())

    def acquire(self, mapping: tuple[int, int], storage: torch.UntypedStorage) -> bool:
        with self._lock:
            entry = self._entries.get(mapping)
            if entry is not None:
                entry.refcount += 1
                return True

            if not (hasattr(torch, "cuda") and torch.cuda.is_available()):
                return False
            cudart = torch.cuda.cudart()
            if cudart is None:
                return False

            start, end = mapping
            # Try read-only registration first because safetensors mmaps checkpoint files read-only.
            for flags in (_CUDA_HOST_REGISTER_READ_ONLY, 0):
                if int(cudart.cudaHostRegister(start, end - start, flags)) == 0:
                    self._entries[mapping] = _PinnedMmapEntry(refcount=1, storage=storage)
                    return True
                _clear_last_cuda_error()

        logger.warning("Could not page-lock a memory-mapped CPU range in place; using pinned staging instead.")
        return False

    def release(self, mappings: list[tuple[int, int]]) -> None:
        with self._lock:
            to_unregister: list[tuple[int, torch.UntypedStorage]] = []
            for key in mappings:
                entry = self._entries.get(key)
                if entry is None:
                    continue
                entry.refcount -= 1
                if entry.refcount <= 0:
                    del self._entries[key]
                    to_unregister.append((key[0], entry.storage))

        if not to_unregister or not (hasattr(torch, "cuda") and torch.cuda.is_available()):
            return
        cudart = torch.cuda.cudart()
        if cudart is None:
            return
        for start, _storage in to_unregister:
            if int(cudart.cudaHostUnregister(start)) != 0:
                logger.warning(f"Could not unregister the page-locked CPU range at {start:#x}.")


_PINNED_MMAP_REGISTRY = _PinnedMmapRegistry()


def _pin_cpu_tensors_in_place(module: torch.nn.Module) -> None:
    if not sys.platform.startswith("linux"):
        logger.warning("`pin_cpu_memory_in_place=True` is only supported on Linux; falling back to pinned staging.")
        return
    if not (hasattr(torch, "cuda") and torch.cuda.is_available()):
        logger.warning(
            "`pin_cpu_memory_in_place=True` requires a CUDA or ROCm device; falling back to pinned staging."
        )
        return

    # `/proc/self/maps` lists virtual memory mappings of the current Linux process (including inside containers and
    # WSL2). Whole file mappings are registered rather than individual tensor byte spans because OS page-locking works
    # at page granularity: page-rounding one tensor's span would partially cover adjacent tensors in the same file, and
    # CUDA rejects copies from buffers that only partially overlap a registered range.
    try:
        with open("/proc/self/maps", encoding="utf-8") as f:
            map_lines = f.readlines()
    except OSError:
        logger.warning("Could not read `/proc/self/maps`; falling back to pinned staging.")
        return

    mappings: list[tuple[int, int]] = []
    for line in map_lines:
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and fields[5].startswith("/") and not fields[5].startswith(("/dev/", "/memfd:")):
            start, end = fields[0].split("-")
            mappings.append((int(start, 16), int(end, 16)))
    mappings.sort()
    starts = [start for start, _ in mappings]

    storage_by_mapping: dict[tuple[int, int], torch.UntypedStorage] = {}
    tensor_counts: dict[tuple[int, int], int] = {}
    rejected: set[tuple[int, int]] = set()
    num_skipped = 0

    for tensor in itertools.chain(module.parameters(), module.buffers()):
        if tensor.device.type != "cpu" or tensor.numel() == 0 or is_traceable_wrapper_subclass(tensor):
            continue
        storage = tensor.untyped_storage()
        begin, end = storage.data_ptr(), storage.data_ptr() + storage.nbytes()

        overlapping = []
        i = max(bisect.bisect_right(starts, begin) - 1, 0)
        while i < len(mappings) and mappings[i][0] < end:
            if begin < mappings[i][1]:
                overlapping.append(mappings[i])
            i += 1
        fully_inside_one = len(overlapping) == 1 and overlapping[0][0] <= begin and end <= overlapping[0][1]
        if not fully_inside_one or (tensor.is_pinned() and not _PINNED_MMAP_REGISTRY.contains(overlapping[0])):
            rejected.update(overlapping)
            num_skipped += 1
            continue

        mapping = overlapping[0]
        storage_by_mapping.setdefault(mapping, storage)
        tensor_counts[mapping] = tensor_counts.get(mapping, 0) + 1

    held: list[tuple[int, int]] = []
    for mapping, storage in storage_by_mapping.items():
        if mapping not in rejected and _PINNED_MMAP_REGISTRY.acquire(mapping, storage):
            held.append(mapping)
        else:
            num_skipped += tensor_counts[mapping]

    if num_skipped and not held:
        logger.warning(
            "`pin_cpu_memory_in_place=True` had no effect because none of the CPU tensors come from a memory-mapped "
            "file (load the model from safetensors with `low_cpu_mem_usage=True`)."
        )
    elif num_skipped:
        logger.info(
            f"{num_skipped} CPU tensors are not backed by a memory-mapped file and will use pinned staging instead."
        )
    if held:
        finalizer = weakref.finalize(module, _PINNED_MMAP_REGISTRY.release, held)
        finalizer.atexit = False


def _apply_group_offloading_block_level(module: torch.nn.Module, config: GroupOffloadingConfig) -> None:
    r"""
    This function applies offloading to groups of torch.nn.ModuleList or torch.nn.Sequential blocks, and explicitly
    defined block modules. In comparison to the "leaf_level" offloading, which is more fine-grained, this offloading is
    done at the top-level blocks and modules specified in block_modules.

    When block_modules is provided, only those modules will be treated as blocks for offloading. For each specified
    module, recursively apply block offloading to it.
    """
    if config.stream is not None and config.num_blocks_per_group != 1:
        logger.warning(
            f"Using streams is only supported for num_blocks_per_group=1. Got {config.num_blocks_per_group=}. Setting it to 1."
        )
        config.num_blocks_per_group = 1

    block_modules = set(config.block_modules) if config.block_modules is not None else set()

    # Create module groups for ModuleList and Sequential blocks, and explicitly defined block modules
    modules_with_group_offloading = set()
    unmatched_modules = []
    matched_module_groups = []

    for name, submodule in module.named_children():
        is_module_list = isinstance(submodule, torch.nn.ModuleList)
        if name in block_modules and is_module_list:
            logger.warning(
                f"'{name}' in `block_modules` is a `{submodule.__class__.__name__}`, which is already offloaded in "
                "groups of `num_blocks_per_group` blocks. Ignoring it."
            )

        # Check if this is an explicitly defined block module
        if name in block_modules and not is_module_list:
            # Track submodule using a prefix to avoid filename collisions during disk offload.
            # Without this, submodules sharing the same model class would be assigned identical
            # filenames (derived from the class name).
            prefix = f"{config.module_prefix}{name}." if config.module_prefix else f"{name}."
            submodule_config = replace(config, module_prefix=prefix)

            _apply_group_offloading_block_level(submodule, submodule_config)
            modules_with_group_offloading.add(name)

        elif isinstance(submodule, (torch.nn.ModuleList, torch.nn.Sequential)):
            # Handle ModuleList and Sequential blocks as before
            for i in range(0, len(submodule), config.num_blocks_per_group):
                current_modules = list(submodule[i : i + config.num_blocks_per_group])
                if len(current_modules) == 0:
                    continue

                group_id = f"{config.module_prefix}{name}_{i}_{i + len(current_modules) - 1}"
                group = ModuleGroup(
                    modules=current_modules,
                    offload_device=config.offload_device,
                    onload_device=config.onload_device,
                    offload_to_disk_path=config.offload_to_disk_path,
                    offload_leader=current_modules[-1],
                    onload_leader=current_modules[0],
                    non_blocking=config.non_blocking,
                    stream=config.stream,
                    record_stream=config.record_stream,
                    low_cpu_mem_usage=config.low_cpu_mem_usage,
                    onload_self=True,
                    group_id=group_id,
                )
                matched_module_groups.append(group)
                for j in range(i, i + len(current_modules)):
                    modules_with_group_offloading.add(f"{name}.{j}")
        else:
            # This is an unmatched module
            unmatched_modules.append((name, submodule))

    # Apply group offloading hooks to the module groups
    for i, group in enumerate(matched_module_groups):
        for group_module in group.modules:
            _apply_group_offloading_hook(group_module, group, config=config)

    # Parameters and Buffers of the top-level module need to be offloaded/onloaded separately
    # when the forward pass of this module is called. This is because the top-level module is not
    # part of any group (as doing so would lead to no VRAM savings).
    parameters = _gather_parameters_with_no_group_offloading_parent(module, modules_with_group_offloading)
    buffers = _gather_buffers_with_no_group_offloading_parent(module, modules_with_group_offloading)
    parameters = [param for _, param in parameters]
    buffers = [buffer for _, buffer in buffers]

    # Create a group for the remaining unmatched submodules of the top-level
    # module so that they are on the correct device when the forward pass is called.
    unmatched_modules = [unmatched_module for _, unmatched_module in unmatched_modules]
    if len(unmatched_modules) > 0 or len(parameters) > 0 or len(buffers) > 0:
        unmatched_group = ModuleGroup(
            modules=unmatched_modules,
            offload_device=config.offload_device,
            onload_device=config.onload_device,
            offload_to_disk_path=config.offload_to_disk_path,
            offload_leader=module,
            onload_leader=module,
            parameters=parameters,
            buffers=buffers,
            non_blocking=False,
            stream=None,
            record_stream=False,
            low_cpu_mem_usage=config.low_cpu_mem_usage,
            onload_self=True,
            group_id=f"{config.module_prefix}{module.__class__.__name__}_unmatched_group",
        )
        if config.stream is None:
            _apply_group_offloading_hook(module, unmatched_group, config=config)
        else:
            _apply_lazy_group_offloading_hook(module, unmatched_group, config=config)


def _apply_group_offloading_leaf_level(module: torch.nn.Module, config: GroupOffloadingConfig) -> None:
    r"""
    This function applies offloading to groups of leaf modules in a torch.nn.Module. This method has minimal memory
    requirements. However, it can be slower compared to other offloading methods due to the excessive number of device
    synchronizations. When using devices that support streams to overlap data transfer and computation, this method can
    reduce memory usage without any performance degradation.
    """
    # Create module groups for leaf modules and apply group offloading hooks
    modules_with_group_offloading = set()
    for name, submodule in module.named_modules():
        if not isinstance(submodule, _GO_LC_SUPPORTED_PYTORCH_LAYERS):
            continue
        group = ModuleGroup(
            modules=[submodule],
            offload_device=config.offload_device,
            onload_device=config.onload_device,
            offload_to_disk_path=config.offload_to_disk_path,
            offload_leader=submodule,
            onload_leader=submodule,
            non_blocking=config.non_blocking,
            stream=config.stream,
            record_stream=config.record_stream,
            low_cpu_mem_usage=config.low_cpu_mem_usage,
            onload_self=True,
            group_id=name,
        )
        _apply_group_offloading_hook(submodule, group, config=config)
        modules_with_group_offloading.add(name)

    # Parameters and Buffers at all non-leaf levels need to be offloaded/onloaded separately when the forward pass
    # of the module is called
    module_dict = dict(module.named_modules())
    parameters = _gather_parameters_with_no_group_offloading_parent(module, modules_with_group_offloading)
    buffers = _gather_buffers_with_no_group_offloading_parent(module, modules_with_group_offloading)

    # Find closest module parent for each parameter and buffer, and attach group hooks
    parent_to_parameters = {}
    for name, param in parameters:
        parent_name = _find_parent_module_in_module_dict(name, module_dict)
        if parent_name in parent_to_parameters:
            parent_to_parameters[parent_name].append(param)
        else:
            parent_to_parameters[parent_name] = [param]

    parent_to_buffers = {}
    for name, buffer in buffers:
        parent_name = _find_parent_module_in_module_dict(name, module_dict)
        if parent_name in parent_to_buffers:
            parent_to_buffers[parent_name].append(buffer)
        else:
            parent_to_buffers[parent_name] = [buffer]

    parent_names = set(parent_to_parameters.keys()) | set(parent_to_buffers.keys())
    for name in parent_names:
        parameters = parent_to_parameters.get(name, [])
        buffers = parent_to_buffers.get(name, [])
        parent_module = module_dict[name]
        group = ModuleGroup(
            modules=[],
            offload_device=config.offload_device,
            onload_device=config.onload_device,
            offload_leader=parent_module,
            onload_leader=parent_module,
            offload_to_disk_path=config.offload_to_disk_path,
            parameters=parameters,
            buffers=buffers,
            non_blocking=config.non_blocking,
            stream=config.stream,
            record_stream=config.record_stream,
            low_cpu_mem_usage=config.low_cpu_mem_usage,
            onload_self=True,
            group_id=name,
        )
        _apply_group_offloading_hook(parent_module, group, config=config)

    if config.stream is not None:
        # When using streams, we need to know the layer execution order for applying prefetching (to overlap data transfer
        # and computation). Since we don't know the order beforehand, we apply a lazy prefetching hook that will find the
        # execution order and apply prefetching in the correct order.
        unmatched_group = ModuleGroup(
            modules=[],
            offload_device=config.offload_device,
            onload_device=config.onload_device,
            offload_to_disk_path=config.offload_to_disk_path,
            offload_leader=module,
            onload_leader=module,
            parameters=None,
            buffers=None,
            non_blocking=False,
            stream=None,
            record_stream=False,
            low_cpu_mem_usage=config.low_cpu_mem_usage,
            onload_self=True,
            group_id=_GROUP_ID_LAZY_LEAF,
        )
        _apply_lazy_group_offloading_hook(module, unmatched_group, config=config)


def _apply_group_offloading_hook(
    module: torch.nn.Module,
    group: ModuleGroup,
    *,
    config: GroupOffloadingConfig,
) -> None:
    registry = HookRegistry.check_if_exists_or_initialize(module)

    # We may have already registered a group offloading hook if the module had a torch.nn.Parameter whose parent
    # is the current module. In such cases, we don't want to overwrite the existing group offloading hook.
    if registry.get_hook(_GROUP_OFFLOADING) is None:
        hook = GroupOffloadingHook(group, config=config)
        registry.register_hook(hook, _GROUP_OFFLOADING)


def _apply_lazy_group_offloading_hook(
    module: torch.nn.Module,
    group: ModuleGroup,
    *,
    config: GroupOffloadingConfig,
) -> None:
    registry = HookRegistry.check_if_exists_or_initialize(module)

    # We may have already registered a group offloading hook if the module had a torch.nn.Parameter whose parent
    # is the current module. In such cases, we don't want to overwrite the existing group offloading hook.
    if registry.get_hook(_GROUP_OFFLOADING) is None:
        hook = GroupOffloadingHook(group, config=config)
        registry.register_hook(hook, _GROUP_OFFLOADING)

    lazy_prefetch_hook = LazyPrefetchGroupOffloadingHook()
    registry.register_hook(lazy_prefetch_hook, _LAZY_PREFETCH_GROUP_OFFLOADING)


def _gather_parameters_with_no_group_offloading_parent(
    module: torch.nn.Module, modules_with_group_offloading: Set[str]
) -> list[torch.nn.Parameter]:
    parameters = []
    for name, parameter in module.named_parameters():
        has_parent_with_group_offloading = False
        atoms = name.split(".")
        while len(atoms) > 0:
            parent_name = ".".join(atoms)
            if parent_name in modules_with_group_offloading:
                has_parent_with_group_offloading = True
                break
            atoms.pop()
        if not has_parent_with_group_offloading:
            parameters.append((name, parameter))
    return parameters


def _gather_buffers_with_no_group_offloading_parent(
    module: torch.nn.Module, modules_with_group_offloading: Set[str]
) -> list[torch.Tensor]:
    buffers = []
    for name, buffer in module.named_buffers():
        has_parent_with_group_offloading = False
        atoms = name.split(".")
        while len(atoms) > 0:
            parent_name = ".".join(atoms)
            if parent_name in modules_with_group_offloading:
                has_parent_with_group_offloading = True
                break
            atoms.pop()
        if not has_parent_with_group_offloading:
            buffers.append((name, buffer))
    return buffers


def _find_parent_module_in_module_dict(name: str, module_dict: dict[str, torch.nn.Module]) -> str:
    atoms = name.split(".")
    while len(atoms) > 0:
        parent_name = ".".join(atoms)
        if parent_name in module_dict:
            return parent_name
        atoms.pop()
    return ""


def _raise_error_if_accelerate_model_or_sequential_hook_present(module: torch.nn.Module) -> None:
    if not is_accelerate_available():
        return
    for name, submodule in module.named_modules():
        if not hasattr(submodule, "_hf_hook"):
            continue
        if isinstance(submodule._hf_hook, (AlignDevicesHook, CpuOffload)):
            raise ValueError(
                f"Cannot apply group offloading to a module that is already applying an alternative "
                f"offloading strategy from Accelerate. If you want to apply group offloading, please "
                f"disable the existing offloading strategy first. Offending module: {name} ({type(submodule)})"
            )


def _get_top_level_group_offload_hook(module: torch.nn.Module) -> GroupOffloadingHook | None:
    for submodule in module.modules():
        if hasattr(submodule, "_diffusers_hook"):
            group_offloading_hook = submodule._diffusers_hook.get_hook(_GROUP_OFFLOADING)
            if group_offloading_hook is not None:
                return group_offloading_hook
    return None


def _is_group_offload_enabled(module: torch.nn.Module) -> bool:
    top_level_group_offload_hook = _get_top_level_group_offload_hook(module)
    return top_level_group_offload_hook is not None


def _get_group_onload_device(module: torch.nn.Module) -> torch.device:
    top_level_group_offload_hook = _get_top_level_group_offload_hook(module)
    if top_level_group_offload_hook is not None:
        return top_level_group_offload_hook.config.onload_device
    raise ValueError("Group offloading is not enabled for the provided module.")


def _compute_group_hash(group_id):
    hashed_id = hashlib.sha256(group_id.encode("utf-8")).hexdigest()
    # first 16 characters for a reasonably short but unique name
    return hashed_id[:16]


def _maybe_remove_and_reapply_group_offloading(module: torch.nn.Module) -> None:
    r"""
    Removes the group offloading hook from the module and re-applies it. This is useful when the module has been
    modified in-place and the group offloading hook references-to-tensors needs to be updated. The in-place
    modification can happen in a number of ways, for example, fusing QKV or unloading/loading LoRAs on-the-fly.

    In this implementation, we make an assumption that group offloading has only been applied at the top-level module,
    and therefore all submodules have the same onload and offload devices. If this assumption is not true, say in the
    case where user has applied group offloading at multiple levels, this function will not work as expected.

    There is some performance penalty associated with doing this when non-default streams are used, because we need to
    retrace the execution order of the layers with `LazyPrefetchGroupOffloadingHook`.
    """
    top_level_group_offload_hook = _get_top_level_group_offload_hook(module)

    if top_level_group_offload_hook is None:
        return

    registry = HookRegistry.check_if_exists_or_initialize(module)
    registry.remove_hook(_GROUP_OFFLOADING, recurse=True)
    registry.remove_hook(_LAYER_EXECUTION_TRACKER, recurse=True)
    registry.remove_hook(_LAZY_PREFETCH_GROUP_OFFLOADING, recurse=True)

    _apply_group_offloading(module, top_level_group_offload_hook.config)
