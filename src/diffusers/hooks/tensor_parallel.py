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

from typing import NamedTuple

import torch

from ..models._modeling_parallel import Conditional, TensorParallelConfig
from ..utils import get_logger, is_peft_available


logger = get_logger(__name__)  # pylint: disable=invalid-name

_SUPPORTED_TP_DEVICES = ("cuda", "neuron", "tpu", "xpu")


class PackedColwiseParallel:
    """Column-wise sharding for fused projections with heterogeneous block structure.

    `blocks` is a list of proportional integers whose sum divides the weight's row count. For example, `[1, 1]` for a
    SwiGLU gate+linear projection (two equal halves) or `[1, 1, 1, 3, 3]` for a Q+K+V+gate+linear projection with
    `mlp_ratio=3`. If `blocks` is `None`, the Linear module must carry a `_tp_packed_col_blocks` attribute set during
    model `__init__`.
    """

    def __init__(self, blocks: "list[int] | None" = None):
        self.blocks = blocks


class PackedRowwiseParallel:
    """Row-wise sharding for fused projections with heterogeneous block structure.

    `blocks` describes the input-column partition of the fused Linear (e.g. `[1, 3]` when the input concatenates an
    attention projection and an MLP projection with `mlp_ratio=3`). If `blocks` is `None`, the module must carry a
    `_tp_packed_row_blocks` attribute.
    """

    def __init__(self, blocks: "list[int] | None" = None):
        self.blocks = blocks


class ShardOutput:
    """Keep only this rank's contiguous chunk of a parameter-free module's output tensors along `dim`.

    For a module, such as a rotary embedding, whose outputs span all attention heads and are consumed next to
    column-sharded projections. If `dim` is `None`, the module must carry a `_tp_output_shard_dim` attribute set during
    model `__init__`.
    """

    def __init__(self, dim: "int | None" = None):
        self.dim = dim


def _output_shard_dim(style: ShardOutput, module, path: str) -> int:
    """The dim of a `ShardOutput` style: its own `dim`, else the `_tp_output_shard_dim` attribute on the module."""
    dim = style.dim if style.dim is not None else getattr(module, "_tp_output_shard_dim", None)
    if dim is None:
        raise ValueError(
            f"'{path}' uses ShardOutput but has no dim: pass `dim` to it, or set `_tp_output_shard_dim` on the module "
            f"in the model's `__init__`."
        )
    return dim


_SUPPORTED_STYLES_MESSAGE = (
    "Expected 'colwise', 'rowwise', 'rowwise_split_input', 'rmsnorm_across_heads', PackedColwiseParallel, "
    "PackedRowwiseParallel, or ShardOutput."
)


def _packed_blocks(style: "PackedColwiseParallel | PackedRowwiseParallel", module, path: str) -> "list[int]":
    """The blocks of a packed style: its own `blocks`, else the `_tp_packed_*_blocks` attribute on the Linear."""
    attr = "_tp_packed_col_blocks" if isinstance(style, PackedColwiseParallel) else "_tp_packed_row_blocks"
    blocks = style.blocks if style.blocks is not None else getattr(module, attr, None)
    if not blocks:
        raise ValueError(
            f"'{path}' uses {type(style).__name__} but has no blocks: pass `blocks` to it, or set `{attr}` on the "
            f"Linear in the model's `__init__`."
        )
    return blocks


def _blocks_to_block_sizes(total_size: int, blocks: "list[int]") -> "list[int]":
    """Convert proportional block counts to absolute sizes.

    `blocks` is a list of positive integers interpreted as proportional weights. Their sum must divide `total_size`
    evenly. Returns a list of absolute sizes that sum to `total_size`. For example, `_blocks_to_block_sizes(1152, [1,
    1, 1, 3, 3])` returns `[128, 128, 128, 384, 384]`.
    """
    total = sum(blocks)
    if total_size % total != 0:
        raise ValueError(
            f"Cannot split {total_size} into proportional blocks {blocks}: "
            f"sum({blocks})={total} does not divide {total_size}."
        )
    unit = total_size // total
    return [b * unit for b in blocks]


class TPShardSpec(NamedTuple):
    """How one parameter is laid out across the tensor-parallel ranks.

    `dim` is the dimension sharded across ranks, or `None` when the parameter is replicated on every rank (a rowwise
    bias, which is added after the all-reduce). `block_sizes` partitions `dim` into independently sharded blocks; a
    plain `"colwise"` / `"rowwise"` style has a single block covering the whole dimension, and packed styles have one
    per fused projection.
    """

    dim: "int | None"
    block_sizes: "list[int] | None"


def _local_shard(tensor, dim: int, block_sizes: "list[int]", tp_mesh) -> torch.Tensor:
    """Extract this rank's slice of `tensor` along `dim`.

    `tensor` may be a `torch.Tensor` or a safetensors `PySafeSlice`, so the same arithmetic serves both resharding a
    weight already in memory and reading only one rank's slice off disk. Note that `PySafeSlice` exposes `get_shape()`
    rather than `.ndim`, and that a `dim`-1 slice comes back strided, hence the final `contiguous()` —
    `DTensor.from_local` needs a contiguous local tensor.
    """
    rank = tp_mesh.get_local_rank()
    tp_size = tp_mesh.size()
    ndim = tensor.dim() if isinstance(tensor, torch.Tensor) else len(tensor.get_shape())

    parts, offset = [], 0
    for block_size in block_sizes:
        chunk = block_size // tp_size
        index = [slice(None)] * ndim
        index[dim] = slice(offset + rank * chunk, offset + (rank + 1) * chunk)
        parts.append(tensor[tuple(index)])
        offset += block_size

    local = parts[0] if len(parts) == 1 else torch.cat(parts, dim=dim)
    return local.contiguous()


def resolve_tp_shard_specs(model: torch.nn.Module, tp_plan: dict, tp_degree: int) -> "dict[str, TPShardSpec]":
    """Map every `_tp_plan`-covered parameter name to its `TPShardSpec`.

    Parameters absent from the result are untouched by tensor parallelism. Both `weight` and `bias` of each planned
    module are covered.

    Raises if any sharded block is not divisible by `tp_degree`, so an uneven split is rejected before any weight is
    read or sharded. Left to `Shard`, it would give the trailing ranks a smaller slice and break the paired
    colwise/rowwise matmul.

    The plan is expanded by `_resolve_tp_plan` so there is a single implementation of the glob rules; the `id(module)
    -> name` map recovers qualified names from the submodules it returns. Going back through `_resolve_tp_plan` also
    handles a model that reuses one block instance in two places, which re-expanding the globs here would get wrong.

    Safe to call on a meta model: only shapes, `bias is not None`, and the packed-block attributes set in the module's
    `__init__` are read.
    """
    names = {id(module): name for name, module in model.named_modules()}
    specs: dict[str, TPShardSpec] = {}

    for block, relative_plan in _resolve_tp_plan(model, tp_plan):
        prefix = names[id(block)]
        for relative_path, style in relative_plan.items():
            submodule = block
            for atom in relative_path.split("."):
                submodule = getattr(submodule, atom)
            path = f"{prefix}.{relative_path}" if prefix else relative_path

            # `_tp_packed_*_blocks` hold absolute sizes rather than proportions; that works because
            # they sum to the full dimension, so `_blocks_to_block_sizes` computes `unit == 1`.
            if style == "colwise":
                weight_spec = TPShardSpec(0, [submodule.weight.shape[0]])
                bias_spec = weight_spec
            elif style in ("rowwise", "rowwise_split_input"):
                # Both place the weight the same way; they differ only in the forward input/output hooks.
                weight_spec = TPShardSpec(1, [submodule.weight.shape[1]])
                bias_spec = TPShardSpec(None, None)
            elif isinstance(style, PackedColwiseParallel):
                blocks = _packed_blocks(style, submodule, path)
                weight_spec = TPShardSpec(0, _blocks_to_block_sizes(submodule.weight.shape[0], blocks))
                bias_spec = weight_spec
            elif isinstance(style, PackedRowwiseParallel):
                blocks = _packed_blocks(style, submodule, path)
                weight_spec = TPShardSpec(1, _blocks_to_block_sizes(submodule.weight.shape[1], blocks))
                bias_spec = TPShardSpec(None, None)
            elif style == "rmsnorm_across_heads":
                _check_rmsnorm(submodule, path)
                if submodule.weight is None:
                    continue
                # The norm weight lines up with the columns of the colwise projection that feeds it.
                weight_spec = TPShardSpec(0, [submodule.weight.shape[0]])
                bias_spec = None
            elif isinstance(style, ShardOutput):
                _output_shard_dim(style, submodule, path)
                continue  # no parameters to place
            else:
                raise ValueError(
                    f"Unsupported tensor-parallel style '{style}' for '{path}'. {_SUPPORTED_STYLES_MESSAGE}"
                )

            specs[f"{path}.weight"] = weight_spec
            if bias_spec is not None and getattr(submodule, "bias", None) is not None:
                specs[f"{path}.bias"] = bias_spec

            if style == "colwise" and relative_path.endswith("to_q"):
                _check_attention_heads(block, relative_path, path, tp_degree)

    for name, spec in specs.items():
        for block_size in spec.block_sizes or []:
            if block_size % tp_degree != 0:
                raise ValueError(
                    f"Cannot shard '{name}' across {tp_degree} tensor-parallel ranks: a block of size {block_size} "
                    f"along dim {spec.dim} is not divisible by {tp_degree}."
                )

    return specs


def _check_rmsnorm(module: torch.nn.Module, path: str) -> None:
    """Reject a `"rmsnorm_across_heads"` target that is not a `torch.nn.RMSNorm` over its last dimension."""
    if not isinstance(module, torch.nn.RMSNorm) or len(module.normalized_shape) != 1:
        raise ValueError(
            f"'{path}' uses 'rmsnorm_across_heads', which needs a `torch.nn.RMSNorm` over the last dimension, but got "
            f"'{module.__class__.__name__}'."
        )


def _check_attention_heads(block: torch.nn.Module, relative_path: str, path: str, tp_degree: int) -> None:
    """Reject a colwise `to_q` whose attention module has a head count that `tp_degree` does not divide.

    The shape checks alone would accept a split through the middle of a head whenever `heads * head_dim` divides by
    `tp_degree`. This catches attention modules that `config.num_attention_heads` does not describe, such as the audio
    attentions of LTX-2.
    """
    parent_path = relative_path.rpartition(".")[0]
    attention = block.get_submodule(parent_path) if parent_path else block
    heads = getattr(attention, "heads", None)
    if isinstance(heads, int) and heads % tp_degree != 0:
        raise ValueError(
            f"Cannot shard '{path}' across {tp_degree} tensor-parallel ranks: its attention module has {heads} heads, "
            f"which is not divisible by {tp_degree}."
        )


def _maybe_get_submodule(module: torch.nn.Module, path: str) -> "torch.nn.Module | None":
    """Resolve the dotted `path` on `module`, or return `None` if an attribute along it is missing or `None`."""
    for atom in path.split("."):
        module = getattr(module, atom, None)
        if module is None:
            return None
    return module


def _resolve_tp_plan(model: torch.nn.Module, tp_plan: dict, log_unmatched: bool = False) -> list:
    """Group a flat `_tp_plan` into per-block `(submodule, {relative_path: style})` plans.

    Each glob is split at its single `*`; the prefix must resolve to a `ModuleList` and the suffix is the per-element
    key. Grouping by block lets the caller issue one `parallelize_module` call per block, which `RowwiseParallel` needs
    to attach its input redistribution at the block boundary.

    A `Conditional` entry is unwrapped here and kept only for the blocks where its module exists, so the returned plans
    hold plain styles. `log_unmatched` logs the `Conditional` entries that match no module; it is off by default
    because the plan is resolved several times per model.

    Example: when `transformer_blocks` is a `ModuleList` of length 2, the input `{"transformer_blocks.*.ff.linear_out":
    "rowwise"}` returns `[(transformer_blocks[0], {"ff.linear_out": "rowwise"}), (transformer_blocks[1],
    {"ff.linear_out": "rowwise"})]`.
    """
    grouped: dict[int, tuple] = {}
    order: list[int] = []
    unmatched: list[str] = []

    for pattern, style in tp_plan.items():
        if pattern.count("*") > 1:
            raise ValueError(f"Wildcard '*' can only be used once in a `_tp_plan` key, got '{pattern}'.")

        conditional = isinstance(style, Conditional)
        if conditional:
            style = style.value

        if "*" in pattern:
            prefix, _, suffix = pattern.partition("*")
            prefix = prefix.strip(".")
            if conditional:
                container = _maybe_get_submodule(model, prefix)
            else:
                container = model
                for atom in prefix.split("."):
                    container = getattr(container, atom)
            if conditional and container is None:
                blocks = []
            elif not isinstance(container, torch.nn.ModuleList):
                raise ValueError(
                    f"`_tp_plan` wildcard '{pattern}' must expand over a `ModuleList`, but "
                    f"'{prefix}' resolved to '{container.__class__.__name__}'."
                )
            else:
                blocks = list(container)
            relative = suffix.strip(".")
        else:
            relative, blocks = pattern, [model]

        if conditional:
            blocks = [block for block in blocks if _maybe_get_submodule(block, relative) is not None]
            if not blocks:
                unmatched.append(pattern)

        for block in blocks:
            key = id(block)
            if key not in grouped:
                grouped[key] = (block, {})
                order.append(key)
            grouped[key][1][relative] = style

    if log_unmatched and unmatched:
        logger.debug(
            f"Skipping the `Conditional` `_tp_plan` entries that match no module of '{model.__class__.__name__}': "
            f"{unmatched}."
        )

    return [grouped[key] for key in order]


def _shard_packed_param(param, dim: int, blocks: "list[int]", device_mesh, src_data_rank) -> torch.nn.Parameter:
    """Shard a packed `param` along `dim`, splitting each fused block across the ranks separately.

    The parameter is replicated before slicing: the broadcast from `src_data_rank` is what makes one rank's weights
    authoritative when the model was randomly initialized rather than loaded from a checkpoint, in which case every
    rank starts with different values.
    """
    from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor

    full = distribute_tensor(param, device_mesh, [Replicate()], src_data_rank=src_data_rank).to_local()
    local = _local_shard(full, dim, _blocks_to_block_sizes(full.shape[dim], blocks), device_mesh)
    return torch.nn.Parameter(
        DTensor.from_local(local, device_mesh, [Shard(dim)], run_check=False), requires_grad=param.requires_grad
    )


def _rmsnorm_across_heads_style(partition: bool):
    """A style that makes a `torch.nn.RMSNorm` over all heads work on this rank's column slice.

    The weight is sharded like the colwise projection that feeds the norm. In the forward, the sum of squares of the
    local slice is all-reduced, so every rank normalizes by the statistics of the full row and the output matches the
    unsharded norm. Only a `[..., 1]` tensor is exchanged. `partition=False` leaves an already sharded weight in place.
    """
    import torch.distributed._functional_collectives as funcol
    from torch.distributed.tensor import DTensor, Shard, distribute_tensor
    from torch.distributed.tensor.parallel import ParallelStyle

    class _RMSNormAcrossHeads(ParallelStyle):
        def _apply(self, module, device_mesh):
            _check_rmsnorm(module, module.__class__.__name__)
            weight = module.weight
            if partition and weight is not None and not isinstance(weight, DTensor):
                module.register_parameter(
                    "weight",
                    torch.nn.Parameter(
                        distribute_tensor(weight, device_mesh, [Shard(0)], src_data_rank=self.src_data_rank),
                        requires_grad=weight.requires_grad,
                    ),
                )
            full_dim = module.normalized_shape[0]

            def forward(hidden_states: torch.Tensor) -> torch.Tensor:
                # Same math as `torch.nn.functional.rms_norm`: computed in float32, cast back at the end.
                upcast = hidden_states.float()
                square_sum = funcol.all_reduce(upcast.pow(2).sum(-1, keepdim=True), "sum", device_mesh)
                eps = module.eps if module.eps is not None else torch.finfo(hidden_states.dtype).eps
                output = upcast * torch.rsqrt(square_sum / full_dim + eps)
                if module.weight is not None:
                    weight = module.weight
                    weight = weight.to_local() if isinstance(weight, DTensor) else weight
                    output = output * weight
                return output.to(hidden_states.dtype)

            module.forward = forward
            return module

    return _RMSNormAcrossHeads()


def _shard_output_style(marker: ShardOutput):
    """A style that keeps only this rank's contiguous chunk of each output tensor of a parameter-free module."""
    from torch.distributed.tensor.parallel import ParallelStyle

    class _ShardOutputImpl(ParallelStyle):
        def _apply(self, module, device_mesh):
            dim = _output_shard_dim(marker, module, module.__class__.__name__)
            rank, world_size = device_mesh.get_local_rank(), device_mesh.size()

            def shard(tensor):
                if not isinstance(tensor, torch.Tensor):
                    return tensor
                size = tensor.shape[dim]
                if size % world_size != 0:
                    raise ValueError(
                        f"Cannot shard an output of '{module.__class__.__name__}' across {world_size} tensor-parallel "
                        f"ranks: its size {size} along dim {dim} is not divisible by {world_size}."
                    )
                chunk = size // world_size
                return tensor.narrow(dim, rank * chunk, chunk)

            def hook(_module, _args, output):
                if isinstance(output, (tuple, list)):
                    return type(output)(shard(tensor) for tensor in output)
                return shard(output)

            module.register_forward_hook(hook)
            return module

    return _ShardOutputImpl()


def _styles(relative_plan: dict) -> dict:
    """Map a `{relative_path: style}` plan to `parallelize_module` style instances.

    Values may be plain strings (`"colwise"` / `"rowwise"` / `"rowwise_split_input"` / `"rmsnorm_across_heads"`) or
    `PackedColwiseParallel` / `PackedRowwiseParallel` / `ShardOutput` marker instances. Returns `{relative_path:
    ParallelStyle}`. Divisibility by the TP degree is checked earlier, by `resolve_tp_shard_specs`.
    """
    from torch.distributed.tensor import Replicate, distribute_tensor
    from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel

    def _make_packed_col(marker: PackedColwiseParallel) -> ColwiseParallel:
        class _PackedColwiseImpl(ColwiseParallel):
            def _partition_linear_fn(self, name, module, device_mesh):
                blocks = _packed_blocks(marker, module, name)
                # Both weight (`[out, in]`) and bias (`[out]`) are sharded row-wise (dim 0) with the same per-block
                # slicing so each rank's bias rows line up with its weight rows for the packed layout.
                for param_name, param in module.named_parameters():
                    sharded = _shard_packed_param(param, 0, blocks, device_mesh, self.src_data_rank)
                    module.register_parameter(param_name, sharded)

        return _PackedColwiseImpl()

    def _make_packed_row(marker: PackedRowwiseParallel) -> RowwiseParallel:
        class _PackedRowwiseImpl(RowwiseParallel):
            def _partition_linear_fn(self, name, module, device_mesh):
                blocks = _packed_blocks(marker, module, name)
                # Only the weight (`[out, in]`) is sharded, column-wise (dim 1); the bias is added after the
                # all-reduce, so every rank keeps it whole.
                for param_name, param in module.named_parameters():
                    if param_name == "weight":
                        sharded = _shard_packed_param(param, 1, blocks, device_mesh, self.src_data_rank)
                    else:
                        sharded = torch.nn.Parameter(
                            distribute_tensor(param, device_mesh, [Replicate()], src_data_rank=self.src_data_rank),
                            requires_grad=param.requires_grad,
                        )
                    module.register_parameter(param_name, sharded)

        return _PackedRowwiseImpl()

    resolved = {}
    for path, style in relative_plan.items():
        if style == "colwise":
            resolved[path] = ColwiseParallel()
        elif style == "rowwise":
            resolved[path] = RowwiseParallel()
        elif style == "rowwise_split_input":
            # Same weight split as "rowwise", for a Linear whose input arrives whole instead of split by a "colwise"
            # layer before it; each rank slices its own columns locally. E.g. an AdaLN modulation projection reading
            # the timestep embedding (MiniMax-H3's `adaln_proj.linear`), or an output projection after a gathered
            # QK-norm. Same as the transformers style of the same name.
            resolved[path] = RowwiseParallel(input_layouts=Replicate())
        elif isinstance(style, PackedColwiseParallel):
            resolved[path] = _make_packed_col(style)
        elif isinstance(style, PackedRowwiseParallel):
            resolved[path] = _make_packed_row(style)
        elif style == "rmsnorm_across_heads":
            resolved[path] = _rmsnorm_across_heads_style(partition=True)
        elif isinstance(style, ShardOutput):
            resolved[path] = _shard_output_style(style)
        else:
            raise ValueError(f"Unsupported tensor-parallel style '{style}' for '{path}'. {_SUPPORTED_STYLES_MESSAGE}")
    return resolved


def _hooks_only_styles(relative_plan: dict) -> dict:
    """Map a `{relative_path: style}` plan to styles that partition nothing.

    Used when the caller has already placed every planned parameter as a sharded `DTensor`. `parallelize_module` then
    runs only to register the forward input/output hooks; `_partition_linear_fn` must not re-partition. Packed and
    plain styles share hook behaviour, so both collapse onto the two styles here.

    Note this is not purely additive: `distribute_module` still replicates any *remaining* plain parameter of the
    targeted module into a `Replicate()` DTensor via a broadcast. Callers should therefore place every planned
    parameter themselves, and must ensure none is left on `meta` — the broadcast would be issued on a meta tensor.
    """
    from torch.distributed.tensor import Replicate
    from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel

    class _NoPartitionColwise(ColwiseParallel):
        def _partition_linear_fn(self, name, module, device_mesh):
            pass  # weight already Shard(0)

    class _NoPartitionRowwise(RowwiseParallel):
        def _partition_linear_fn(self, name, module, device_mesh):
            pass  # weight already Shard(1)

    resolved = {}
    for path, style in relative_plan.items():
        if style == "colwise" or isinstance(style, PackedColwiseParallel):
            resolved[path] = _NoPartitionColwise()
        elif style == "rowwise" or isinstance(style, PackedRowwiseParallel):
            resolved[path] = _NoPartitionRowwise()
        elif style == "rowwise_split_input":
            resolved[path] = _NoPartitionRowwise(input_layouts=Replicate())
        elif style == "rmsnorm_across_heads":
            resolved[path] = _rmsnorm_across_heads_style(partition=False)
        elif isinstance(style, ShardOutput):
            resolved[path] = _shard_output_style(style)
        else:
            raise ValueError(f"Unsupported tensor-parallel style '{style}' for '{path}'. {_SUPPORTED_STYLES_MESSAGE}")
    return resolved


def _tp_degree(tp_config) -> int:
    """The TP degree, read the same way `_resolve_parallel_config` will, for checks run before the mesh is built."""
    return tp_config.mesh.size() if tp_config.mesh is not None else tp_config.tp_degree


def _is_tensor_parallel(module: torch.nn.Module) -> bool:
    """Whether `module` has been sharded with tensor parallelism."""
    parallel_config = getattr(module, "_parallel_config", None)
    return parallel_config is not None and parallel_config.tensor_parallel_config is not None


def _raise_if_tensor_parallel(module: torch.nn.Module, action: str, reason: str, error_cls=ValueError) -> None:
    """Reject an operation that cannot run on a model already sharded with tensor parallelism.

    `action` completes "so it cannot ...", and `reason` says why or what to do instead.
    """
    if _is_tensor_parallel(module):
        raise error_cls(
            f"'{module.__class__.__name__}' is sharded with tensor parallelism, so it cannot {action}. {reason}"
        )


def _check_tp_weights_format(model_files: list) -> None:
    """Reject non-safetensors weights for a tensor-parallel load, which needs to read one slice of each tensor.

    Separate from `_check_tp_supported` because it needs the resolved checkpoint files, which `from_pretrained` only
    knows later.
    """
    non_safetensors = [f for f in model_files if not str(f).endswith(".safetensors")]
    if non_safetensors:
        raise ValueError(
            f"A tensor-parallel `parallel_config` requires safetensors weights, so that each rank can "
            f"read only its own slice of each tensor. Got {non_safetensors}."
        )


def _check_tp_supported(
    model_name: str,
    tp_plan: "dict | None",
    num_heads: "int | None",
    tp_config,
    *,
    num_key_value_heads: "int | None" = None,
    model: "torch.nn.Module | None" = None,
    device_map=None,
    hf_quantizer=None,
    low_cpu_mem_usage: bool = True,
    use_flashpack: bool = False,
    use_safetensors: bool = True,
) -> None:
    """Reject a model class, `tp_degree`, loading option, or model state that tensor parallelism cannot shard.

    Both entry points run it before anything is loaded or sharded. `from_pretrained` passes its loading options:
    sharding on load needs a meta-initialized model and lazily sliceable safetensors files, and rather than silently
    falling back to loading the full checkpoint — which would quietly give up the memory saving — each unsupported
    option raises. `enable_parallelism` passes the `model` already in memory instead, whose parameters must be plain
    parameters owned by the model itself: a quantized, offloaded, or adapter-wrapped model is rejected up front rather
    than failing deep inside `parallelize_module` — or, worse, sharding successfully and producing wrong numbers.
    """
    if tp_plan is None:
        raise ValueError(
            f"`_tp_plan` must be set on the model class to use tensor parallelism. '{model_name}' does not define one."
        )

    tp_degree = _tp_degree(tp_config)
    if num_heads is not None and num_heads % tp_degree != 0:
        raise ValueError(f"`tp_degree` ({tp_degree}) must divide the number of attention heads ({num_heads}).")
    if num_key_value_heads is not None and num_key_value_heads % tp_degree != 0:
        raise ValueError(
            f"`tp_degree` ({tp_degree}) must divide the number of key/value heads ({num_key_value_heads})."
        )

    if device_map is not None:
        raise ValueError(
            "`device_map` cannot be combined with a tensor-parallel `parallel_config`: tensor parallelism "
            "already places each rank's shard on that rank's device. Drop `device_map`."
        )
    if hf_quantizer is not None:
        raise ValueError(
            "`quantization_config` cannot be combined with a tensor-parallel `parallel_config`: quantized "
            "parameters are packed into a quantizer-specific layout that cannot be sharded into `DTensor`s. "
            "Load the model unquantized to shard it."
        )
    if not low_cpu_mem_usage:
        raise ValueError(
            "`low_cpu_mem_usage=False` cannot be combined with a tensor-parallel `parallel_config`: "
            "streaming each rank's shard requires the model to be initialized on the meta device."
        )
    if use_flashpack:
        raise ValueError(
            "`use_flashpack=True` cannot be combined with a tensor-parallel `parallel_config`; FlashPack "
            "checkpoints cannot be sliced per rank."
        )
    if not use_safetensors:
        raise ValueError(
            "`use_safetensors=False` cannot be combined with a tensor-parallel `parallel_config`: each rank reads "
            "only its own slice of each tensor, which needs safetensors weights."
        )

    if model is not None:
        if getattr(model, "hf_quantizer", None) is not None or getattr(model, "is_quantized", False):
            raise ValueError(
                f"'{model.__class__.__name__}' is quantized, which cannot be combined with tensor parallelism: its "
                "parameters are packed into a quantizer-specific layout that cannot be sharded into `DTensor`s. Load "
                "the model unquantized to shard it."
            )

        from .group_offloading import _is_group_offload_enabled

        if _is_group_offload_enabled(model):
            raise ValueError(
                f"'{model.__class__.__name__}' has group offloading enabled, which cannot be combined with tensor "
                "parallelism: both decide where a parameter lives. Tensor parallelism already keeps only one shard of "
                "each weight per rank, so offloading is not needed on top of it."
            )

        # `device_map` dispatch and accelerate's CPU offloading both leave an `_hf_hook` on every module they placed,
        # and the weights they offloaded are `meta` tensors that `DTensor.from_local` cannot shard.
        if getattr(model, "hf_device_map", None) is not None or any(
            hasattr(module, "_hf_hook") for module in model.modules()
        ):
            raise ValueError(
                f"'{model.__class__.__name__}' is placed by accelerate — through `device_map` or CPU offloading — "
                "which cannot be combined with tensor parallelism: tensor parallelism already places each rank's "
                "shard on that rank's device. Load the model without `device_map` and without offloading to shard it."
            )

        if is_peft_available():
            from peft.tuners.tuners_utils import BaseTunerLayer

            if any(isinstance(module, BaseTunerLayer) for module in model.modules()):
                raise ValueError(
                    f"'{model.__class__.__name__}' has adapter (LoRA) layers injected, which cannot be combined with "
                    "tensor parallelism: `_tp_plan` covers the base `Linear` layers only, so the adapter weights "
                    "would stay unsharded and the result would be wrong. Unload the adapter before sharding."
                )


def apply_tensor_parallel(
    model: torch.nn.Module,
    config: TensorParallelConfig,
    tp_plan: dict,
    weights_already_sharded: bool = False,
) -> None:
    """Apply tensor parallel on a model from its flat `_tp_plan`.

    Args:
        model (`torch.nn.Module`):
            The model to shard in place.
        config (`TensorParallelConfig`):
            The tensor-parallel config. Its device mesh must already be set up with `config.setup(...)`.
        tp_plan (`dict`):
            A flat mapping of module-name globs to a tensor-parallel style (`"colwise"`, `"rowwise"`, a packed variant,
            ...), usually the model's `_tp_plan`.
        weights_already_sharded (`bool`, defaults to `False`):
            Whether the planned parameters are already `DTensor` shards, as they are after a streaming
            `from_pretrained` load. If `True`, only the forward hooks are registered. This is passed explicitly rather
            than detected, because a planned parameter missing from the checkpoint would still be a meta tensor and
            would make detection say "not sharded" for a model that is in fact half-sharded.
    """
    tp_mesh = config._mesh
    if tp_mesh is None:
        raise ValueError("`config._mesh` is None. Call `config.setup(rank, world_size, device)` before applying TP.")

    if tp_mesh.device_type not in _SUPPORTED_TP_DEVICES:
        raise ValueError(
            f"Tensor parallelism is not supported on device type '{tp_mesh.device_type}'. Supported device types are "
            f"{list(_SUPPORTED_TP_DEVICES)}. The device type comes from the `mesh` passed to `TensorParallelConfig`, "
            f"or from the active accelerator when the mesh is built from `tp_degree`."
        )

    backend = "neuron" if tp_mesh.device_type == "neuron" else "default"
    groups = _resolve_tp_plan(model, tp_plan, log_unmatched=True)
    logger.debug(f"Applying tensor parallel (backend={backend}) over {len(groups)} module group(s) on mesh {tp_mesh}.")

    from torch.distributed.tensor.parallel import parallelize_module

    if weights_already_sharded:
        for submodule, relative_plan in groups:
            parallelize_module(submodule, tp_mesh, _hooks_only_styles(relative_plan))
        return

    # Also validates every planned shard, so an uneven split raises before any module is sharded.
    specs = resolve_tp_shard_specs(model, tp_plan, tp_mesh.size())

    if backend == "neuron":
        from .tensor_parallel_neuron import _apply_tp_neuron

        _apply_tp_neuron(model, tp_mesh, groups, specs)
        return

    for submodule, relative_plan in groups:
        parallelize_module(submodule, tp_mesh, _styles(relative_plan))
