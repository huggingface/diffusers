# coding=utf-8
# Copyright 2026 HuggingFace Inc.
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

import os
import socket
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models import ModelMixin
from diffusers.models._modeling_parallel import (
    Conditional,
    ContextParallelConfig,
    ContextParallelInput,
    ContextParallelOutput,
    ParallelConfig,
    TensorParallelConfig,
)
from diffusers.models.attention_dispatch import AttentionBackendName, _AttentionBackendRegistry, attention_backend
from diffusers.utils import SAFE_WEIGHTS_INDEX_NAME, is_peft_available
from diffusers.utils.torch_utils import randn_tensor

from ...testing_utils import (
    is_attention,
    is_context_parallel,
    is_kernels_available,
    is_tensor_parallel,
    require_peft_version_greater,
    require_torch_multi_accelerator,
    require_torch_neuron,
    require_torch_tpu,
    torch_device,
)
from .common import calculate_expected_num_shards, compute_module_persistent_sizes
from .utils import _maybe_cast_to_bf16


# Device configuration mapping
DEVICE_CONFIG = {
    "cuda": {"backend": "nccl", "module": torch.cuda},
    "xpu": {"backend": "xccl", "module": torch.xpu},
    "tpu": {"backend": "tpu_dist", "module": None},
    "neuron": {"backend": "neuron", "module": getattr(torch, "neuron", None)},
}


def _find_free_port():
    """Find a free port on localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        s.listen(1)
        port = s.getsockname()[1]
    return port


def _prepare_tpu_environment(world_size: int) -> None:
    """Set the TorchTPU topology environment variables in the parent process, before spawning one worker per chip."""
    try:
        # Public API from torch_tpu 0.3.0.
        from torch.tpu.distributed import set_tpu_launch_env
    except ImportError:
        from torch_tpu._internal.distributed.launchers.singlehost_wrapper import prepare_tpu_environment

        prepare_tpu_environment(world_size)
    else:
        set_tpu_launch_env(nproc_per_node=world_size)


def _add_random_lora_to_tp_layers(model, rank: int = 4) -> dict:
    """Inject a randomly initialized LoRA adapter into every `_tp_plan`-sharded layer of `model`, in place.

    Returns the adapter's state dict on CPU, in the format `load_lora_adapter(..., prefix=None)` reads, so the
    tensor-parallel workers can load the same adapter. Skips the test for models without PEFT support.
    """
    from diffusers.hooks.tensor_parallel import resolve_tp_shard_specs
    from diffusers.loaders.peft import PeftAdapterMixin

    if not is_peft_available():
        pytest.skip("PEFT is not available.")
    if not isinstance(model, PeftAdapterMixin):
        pytest.skip(f"PEFT is not supported for this model ({model.__class__.__name__}).")

    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict

    # Target exactly the sharded layers, the ones whose adapters tensor parallelism has to shard or fuse.
    target_modules = sorted({name.rpartition(".")[0] for name in resolve_tp_shard_specs(model, model._tp_plan, 1)})
    # `init_lora_weights=False` gives a non-zero `lora_B`, so the adapter changes the output. `lora_alpha` equals the
    # rank because `load_lora_adapter` defaults to that when the state dict carries no metadata.
    model.add_adapter(LoraConfig(r=rank, lora_alpha=rank, target_modules=target_modules, init_lora_weights=False))
    return {k: v.detach().cpu() for k, v in get_peft_model_state_dict(model).items()}


# How the tensor-parallel workers combine the LoRA adapter with sharding, see `_tensor_parallel_worker`.
LORA_TP_MODES = ["fuse", "shard_after_loading", "load_after_sharding", "hotswap", "reload"]


def _prepare_tp_lora(model, mode: str, compile: bool = False) -> dict:
    """Add a random LoRA adapter to the reference `model`, and describe how the tensor-parallel workers load it."""
    state_dict = _add_random_lora_to_tp_layers(model)
    lora = {"mode": mode, "state_dict": state_dict, "compile": compile}
    if mode in ("hotswap", "reload"):
        # The workers load another adapter first, then hotswap the reference's adapter in, or delete the other
        # adapter and load the reference's under the same name.
        lora["first_state_dict"] = {k: torch.randn_like(v) * v.std() for k, v in state_dict.items()}
    return lora


def _compile_tp_model(model, device_type):
    # Inductor has no Neuron codegen; Neuron compiles through its own backend.
    if device_type == "neuron":
        return torch.compile(model, backend="neuron", dynamic=False)
    return torch.compile(model, dynamic=False)


class DummyConditionalPlanBlock(torch.nn.Module):
    def __init__(self, hidden_dim: int, use_conditional_layers: bool):
        super().__init__()
        self.up_proj = torch.nn.Linear(hidden_dim, 2 * hidden_dim)
        self.gate_proj = torch.nn.Linear(hidden_dim, 2 * hidden_dim) if use_conditional_layers else None
        self.down_proj = torch.nn.Linear(2 * hidden_dim, hidden_dim)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        projected = torch.nn.functional.silu(self.up_proj(hidden_states))
        if self.gate_proj is not None:
            projected = projected * self.gate_proj(hidden_states)
        return hidden_states + self.down_proj(projected)


class DummyConditionalPlanModel(ModelMixin, ConfigMixin):
    """A tiny model whose `_cp_plan` and `_tp_plan` have `Conditional` entries.

    The conditional layers exist only with `use_conditional_layers=True`. Without it, `pos_embed` is not created and
    each block's `gate_proj` is `None`, which are the two ways a layer can be absent. The forward breaks on a shape
    mismatch if a conditional layer exists but its plan entry is not applied.
    """

    _cp_plan = {
        "": {"hidden_states": ContextParallelInput(split_dim=1, expected_dims=3)},
        "pos_embed": Conditional({0: ContextParallelInput(split_dim=0, expected_dims=2, split_output=True)}),
        "proj_out": ContextParallelOutput(gather_dim=1, expected_dims=3),
    }
    _tp_plan = {
        "blocks.*.up_proj": "colwise",
        "blocks.*.gate_proj": Conditional("colwise"),
        "blocks.*.down_proj": "rowwise",
    }

    @register_to_config
    def __init__(
        self,
        hidden_dim: int = 8,
        num_layers: int = 2,
        max_positions: int = 16,
        use_conditional_layers: bool = True,
    ):
        super().__init__()
        if use_conditional_layers:
            self.pos_embed = torch.nn.Embedding(max_positions, hidden_dim)
        self.blocks = torch.nn.ModuleList(
            [DummyConditionalPlanBlock(hidden_dim, use_conditional_layers) for _ in range(num_layers)]
        )
        self.proj_out = torch.nn.Linear(hidden_dim, hidden_dim)

    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        if self.config.use_conditional_layers:
            hidden_states = hidden_states + self.pos_embed(position_ids)
        for block in self.blocks:
            hidden_states = block(hidden_states)
        return self.proj_out(hidden_states)


def _context_parallel_worker(
    rank,
    world_size,
    master_port,
    model_class,
    init_dict,
    cp_dict,
    inputs_dict,
    return_dict,
    attention_backend=None,
    state_dict=None,
):
    """Worker function for context parallel testing."""
    try:
        # Set up distributed environment
        os.environ["MASTER_ADDR"] = "localhost"
        os.environ["MASTER_PORT"] = str(master_port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)

        # Get device configuration
        device_config = DEVICE_CONFIG.get(torch_device, DEVICE_CONFIG["cuda"])
        backend = device_config["backend"]
        device_module = device_config["module"]

        # Initialize process group
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)

        # Set device for this process
        device_module.set_device(rank)
        device = torch.device(f"{torch_device}:{rank}")

        # Create model
        model = model_class(**init_dict)
        if state_dict is not None:
            model.load_state_dict(state_dict)
        model.to(device)
        model.eval()

        # Cast as needed.
        model, inputs_dict = _maybe_cast_to_bf16(attention_backend, model, inputs_dict)

        # Move inputs to device
        inputs_on_device = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs_dict.items()}

        # Enable attention backend
        if attention_backend:
            model.set_attention_backend(attention_backend)

        # Enable context parallelism
        cp_config = ContextParallelConfig(**cp_dict)
        model.enable_parallelism(config=cp_config)

        # Run forward pass
        with torch.no_grad():
            output = model(**inputs_on_device, return_dict=False)[0]

        # Only rank 0 reports results
        if rank == 0:
            return_dict["status"] = "success"
            return_dict["output_shape"] = list(output.shape)
            if state_dict is not None:
                # Serialise via nested list so the manager dict can transport it across processes.
                return_dict["output"] = output.cpu().tolist()

    except Exception as e:
        if rank == 0:
            return_dict["status"] = "error"
            return_dict["error"] = str(e)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _context_parallel_backward_worker(
    rank, world_size, master_port, model_class, init_dict, cp_dict, inputs_dict, return_dict
):
    """Worker function for context parallel backward pass testing."""
    try:
        # Set up distributed environment
        os.environ["MASTER_ADDR"] = "localhost"
        os.environ["MASTER_PORT"] = str(master_port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)

        # Get device configuration
        device_config = DEVICE_CONFIG.get(torch_device, DEVICE_CONFIG["cuda"])
        backend = device_config["backend"]
        device_module = device_config["module"]

        # Initialize process group
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)

        # Set device for this process
        device_module.set_device(rank)
        device = torch.device(f"{torch_device}:{rank}")

        # Create model in training mode
        model = model_class(**init_dict)
        model.to(device)
        model.train()

        # Move inputs to device
        inputs_on_device = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs_dict.items()}

        # Enable context parallelism
        cp_config = ContextParallelConfig(**cp_dict)
        model.enable_parallelism(config=cp_config)

        # Run forward and backward pass
        output = model(**inputs_on_device, return_dict=False)[0]
        loss = output.sum()
        loss.backward()

        # Check that backward actually produced at least one valid gradient
        grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
        has_valid_grads = len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)

        # Only rank 0 reports results
        if rank == 0:
            return_dict["status"] = "success"
            return_dict["has_valid_grads"] = bool(has_valid_grads)

    except Exception as e:
        if rank == 0:
            return_dict["status"] = "error"
            return_dict["error"] = str(e)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _custom_mesh_worker(
    rank,
    world_size,
    master_port,
    model_class,
    init_dict,
    cp_dict,
    mesh_shape,
    mesh_dim_names,
    inputs_dict,
    return_dict,
):
    """Worker function for context parallel testing with a user-provided custom DeviceMesh."""
    try:
        os.environ["MASTER_ADDR"] = "localhost"
        os.environ["MASTER_PORT"] = str(master_port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)

        # Get device configuration
        device_config = DEVICE_CONFIG.get(torch_device, DEVICE_CONFIG["cuda"])
        backend = device_config["backend"]
        device_module = device_config["module"]

        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)

        # Set device for this process
        device_module.set_device(rank)
        device = torch.device(f"{torch_device}:{rank}")

        model = model_class(**init_dict)
        model.to(device)
        model.eval()

        inputs_on_device = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs_dict.items()}

        # DeviceMesh must be created after init_process_group, inside each worker process.
        mesh = torch.distributed.device_mesh.init_device_mesh(
            torch_device, mesh_shape=mesh_shape, mesh_dim_names=mesh_dim_names
        )
        cp_config = ContextParallelConfig(**cp_dict, mesh=mesh)
        model.enable_parallelism(config=cp_config)

        with torch.no_grad():
            output = model(**inputs_on_device, return_dict=False)[0]

        if rank == 0:
            return_dict["status"] = "success"
            return_dict["output_shape"] = list(output.shape)

    except Exception as e:
        if rank == 0:
            return_dict["status"] = "error"
            return_dict["error"] = str(e)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _tensor_parallel_worker(
    rank,
    world_size,
    master_port,
    model_class,
    init_dict,
    inputs_dict,
    return_dict,
    state_dict,
    device_type=torch_device,
    lora=None,
):
    """Worker function for tensor parallel inference testing.

    Each rank builds the (identical, `state_dict`-loaded) model, sets up the accelerator device, shards the model
    with `enable_parallelism(config=TensorParallelConfig(tp_degree=world_size))` and runs a forward pass. Rank 0
    reports its output so the caller can compare it against a single-device reference (TP is mathematically equivalent
    to the unsharded model up to floating-point reduction order).

    With `lora` (from `_prepare_tp_lora`), each rank also loads its LoRA adapter, according to `lora["mode"]`:

    - `"fuse"`: load, fuse into the base weights and unload the adapter layers, then shard.
    - `"shard_after_loading"`: load, then shard the model with the adapter loaded.
    - `"load_after_sharding"`: shard, then load the adapter into the sharded model.
    - `"hotswap"`: shard, load another adapter, then hotswap the reference's adapter in.
    - `"reload"`: shard, load another adapter and delete it, then load the reference's adapter under the same name.

    With `lora["compile"]`, the model is compiled after loading. A hotswap then must not recompile.
    """
    try:
        from torch.distributed.tensor import DTensor

        os.environ["MASTER_ADDR"] = "localhost"
        os.environ["MASTER_PORT"] = str(master_port)
        os.environ["RANK"] = str(rank)
        os.environ["LOCAL_RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)

        device_config = DEVICE_CONFIG.get(device_type, DEVICE_CONFIG["cuda"])
        dist.init_process_group(backend=device_config["backend"], rank=rank, world_size=world_size)

        if device_type == "tpu":
            # Each spawned process is bound to one chip. Avoid bf16 matmuls to keep the tolerance tight.
            device = torch.device("tpu")
            torch.set_float32_matmul_precision("highest")
        else:
            device_config["module"].set_device(rank)
            device = torch.device(f"{device_type}:{rank}")

        model = model_class(**init_dict)
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()

        lora_mode = lora["mode"] if lora is not None else None
        if lora_mode in ("fuse", "shard_after_loading"):
            model.load_lora_adapter(lora["state_dict"], prefix=None)
            if lora_mode == "fuse":
                model.fuse_lora()
                model.unload_lora()
        if lora_mode == "hotswap" and lora["compile"]:
            lora_rank = next(v.shape[0] for k, v in lora["state_dict"].items() if "lora_A" in k)
            model.enable_lora_hotswap(target_rank=lora_rank)

        inputs_on_device = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs_dict.items()}
        for k, v in inputs_on_device.items():
            if isinstance(v, list):
                inputs_on_device[k] = [x.to(device) if isinstance(x, torch.Tensor) else x for x in v]

        # Shard the model across all ranks; the device mesh is built from `tp_degree` on the active accelerator.
        model.enable_parallelism(config=TensorParallelConfig(tp_degree=world_size))

        if lora_mode == "load_after_sharding":
            model.load_lora_adapter(lora["state_dict"], prefix=None)
            with pytest.raises(ValueError, match="fuse a LoRA adapter"):
                model.fuse_lora()
        elif lora_mode == "hotswap":
            model.load_lora_adapter(lora["first_state_dict"], prefix=None, adapter_name="adapter")
        elif lora_mode == "reload":
            # Both adapters get the default name `default_0`, so the second one reuses the deleted adapter's name.
            model.load_lora_adapter(lora["first_state_dict"], prefix=None)
            model.delete_adapters("default_0")
            model.load_lora_adapter(lora["state_dict"], prefix=None)

        compiled = lora is not None and lora["compile"]
        forward_model = _compile_tp_model(model, device_type) if compiled else model
        with torch.no_grad(), torch._dynamo.config.patch(error_on_recompile=compiled):
            if lora_mode == "hotswap":
                if compiled:
                    # Compile with the first adapter, so the hotswap below runs on the compiled model.
                    forward_model(**inputs_on_device, return_dict=False)
                model.load_lora_adapter(lora["state_dict"], prefix=None, adapter_name="adapter", hotswap=True)
            output = forward_model(**inputs_on_device, return_dict=False)[0]
        if isinstance(output, (list, tuple)):
            # Flatten list outputs to compare predictions with different shapes.
            output = torch.cat([sample.flatten() for sample in output])
        if isinstance(output, DTensor):
            output = output.full_tensor()

        if rank == 0:
            return_dict["status"] = "success"
            return_dict["output_shape"] = list(output.shape)
            # Serialise via nested list so the manager dict can transport it across processes.
            return_dict["output"] = output.float().cpu().tolist()

    except Exception as e:
        if rank == 0:
            return_dict["status"] = "error"
            return_dict["error"] = str(e)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _tensor_parallel_from_pretrained_worker(
    rank, world_size, master_port, model_class, checkpoint_dir, inputs_dict, return_dict
):
    """Worker for `from_pretrained(..., parallel_config=...)`, i.e. sharding while reading the checkpoint.

    Each rank loads only its own slice of every `_tp_plan` parameter straight into a `DTensor` and runs a forward
    pass. Rank 0 checks that exactly the parameters `_tp_plan` covers were loaded as `DTensor`s, each with the
    placement and local shape its shard spec implies, and reports its output so the caller can check the numerics.
    """
    try:
        os.environ["MASTER_ADDR"] = "localhost"
        os.environ["MASTER_PORT"] = str(master_port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)

        device_config = DEVICE_CONFIG.get(torch_device, DEVICE_CONFIG["cuda"])
        dist.init_process_group(backend=device_config["backend"], rank=rank, world_size=world_size)
        device_config["module"].set_device(rank)

        from torch.distributed.tensor import DTensor, Replicate, Shard

        from diffusers.hooks.tensor_parallel import resolve_tp_shard_specs

        model = model_class.from_pretrained(
            checkpoint_dir, parallel_config=TensorParallelConfig(tp_degree=world_size)
        ).eval()

        device = torch.device(f"{torch_device}:{rank}")
        inputs_on_device = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs_dict.items()}
        for k, v in inputs_on_device.items():
            if isinstance(v, list):
                inputs_on_device[k] = [x.to(device) if isinstance(x, torch.Tensor) else x for x in v]
        with torch.no_grad():
            output = model(**inputs_on_device, return_dict=False)[0]
        if isinstance(output, (list, tuple)):
            output = torch.cat([sample.flatten() for sample in output])
        if isinstance(output, DTensor):
            output = output.full_tensor()

        if rank == 0:
            specs = resolve_tp_shard_specs(model, model_class._tp_plan, world_size)
            state_dict = model.state_dict()

            # The numerics check alone wouldn't catch a planned parameter left unsharded.
            for name, spec in specs.items():
                param = state_dict[name]
                assert isinstance(param, DTensor), (
                    f"'{name}' is covered by `_tp_plan` but was not loaded as a DTensor."
                )
                placement = Replicate() if spec.dim is None else Shard(spec.dim)
                assert param.placements == (placement,), (
                    f"'{name}' has placements {param.placements}, not {placement}."
                )
                expected_local_shape = list(param.shape)
                if spec.dim is not None:
                    expected_local_shape[spec.dim] //= world_size
                assert list(param.to_local().shape) == expected_local_shape, (
                    f"'{name}' has local shape {list(param.to_local().shape)}, not {expected_local_shape}."
                )

            unplanned = sorted(k for k, v in state_dict.items() if isinstance(v, DTensor) and k not in specs)
            assert not unplanned, f"Parameters not covered by `_tp_plan` were loaded as DTensors: {unplanned}"

            return_dict["status"] = "success"
            return_dict["output"] = output.float().cpu().tolist()

    except Exception as e:
        if rank == 0:
            return_dict["status"] = "error"
            return_dict["error"] = f"{type(e).__name__}: {e}"
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _parallel_rng_sync_worker(
    rank,
    world_size,
    master_port,
    model_class,
    checkpoint_dir,
    inputs_dict,
    main_input_name,
    parallelism,
    loading,
    return_dict,
    device_type=torch_device,
):
    """Worker for the default RNG sync that loading with a parallel config does across the ranks of its mesh.

    Each rank seeds itself differently, loads the model with `parallelism`, then draws the main input from the default
    RNG and runs a forward pass. Rank 0 reports whether every rank drew the same input, along with its own input and
    output so the caller can compare against a single-device run on that input.
    """
    try:
        os.environ["MASTER_ADDR"] = "localhost"
        os.environ["MASTER_PORT"] = str(master_port)
        os.environ["RANK"] = str(rank)
        os.environ["LOCAL_RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)

        device_config = DEVICE_CONFIG.get(device_type, DEVICE_CONFIG["cuda"])
        dist.init_process_group(backend=device_config["backend"], rank=rank, world_size=world_size)

        if device_type == "tpu":
            # Each spawned process is bound to one chip. Avoid bf16 matmuls to keep the tolerance tight.
            device = torch.device("tpu")
            torch.set_float32_matmul_precision("highest")
        else:
            device_config["module"].set_device(rank)
            device = torch.device(f"{device_type}:{rank}")

        from torch.distributed.tensor import DTensor

        if parallelism == "tensor_parallel":
            config = TensorParallelConfig(tp_degree=world_size)
        elif parallelism == "context_parallel":
            config = ContextParallelConfig(ulysses_degree=world_size)
        else:
            # Every rank is its own one-rank TP group, i.e. an independent replica.
            mesh = torch.distributed.device_mesh.init_device_mesh(
                device_type, mesh_shape=(world_size, 1), mesh_dim_names=("dp", "tp")
            )
            config = TensorParallelConfig(mesh=mesh["tp"])

        torch.manual_seed(rank)
        if loading == "from_pretrained":
            model = model_class.from_pretrained(checkpoint_dir, parallel_config=config).to(device)
        else:
            model = model_class.from_pretrained(checkpoint_dir).to(device)
            model.enable_parallelism(config=config)
        model.eval()

        inputs_on_device = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs_dict.items()}
        for k, v in inputs_on_device.items():
            if isinstance(v, list):
                inputs_on_device[k] = [x.to(device) if isinstance(x, torch.Tensor) else x for x in v]

        # The main input is a tensor, or a list of them for models that take one tensor per sample.
        main_input = inputs_on_device[main_input_name]
        is_list = isinstance(main_input, list)
        noise = [
            randn_tensor(sample.shape, device=device, dtype=sample.dtype)
            for sample in (main_input if is_list else [main_input])
        ]
        inputs_on_device[main_input_name] = noise if is_list else noise[0]
        with torch.no_grad():
            output = model(**inputs_on_device, return_dict=False)[0]
        if isinstance(output, (list, tuple)):
            # Flatten list outputs to compare predictions with different shapes.
            output = torch.cat([sample.flatten() for sample in output])
        if isinstance(output, DTensor):
            output = output.full_tensor()

        flat_noise = torch.cat([sample.flatten() for sample in noise])
        gathered_noise = [torch.empty_like(flat_noise) for _ in range(world_size)]
        dist.all_gather(gathered_noise, flat_noise)
        if rank == 0:
            return_dict["status"] = "success"
            return_dict["same_noise_as_rank_0"] = [torch.equal(flat_noise, other) for other in gathered_noise]
            # Redraw from rank 0's seed, which is what a non-parallel run with that seed would draw.
            torch.manual_seed(rank)
            seeded_noise = [randn_tensor(sample.shape, device=device, dtype=sample.dtype) for sample in noise]
            return_dict["rank_0_seed_kept"] = all(torch.equal(a, b) for a, b in zip(noise, seeded_noise))
            # Serialise via nested list so the manager dict can transport it across processes.
            return_dict["noise"] = [sample.float().cpu().tolist() for sample in noise]
            return_dict["output"] = output.float().cpu().tolist()

    except Exception as e:
        if rank == 0:
            return_dict["status"] = "error"
            return_dict["error"] = f"{type(e).__name__}: {e}"
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _check_parallel_rng_sync(
    tester, inputs_dict, tmp_path, parallelism, loading, world_size=2, device_type=torch_device, atol=1e-3, rtol=1e-3
):
    """Check that loading `tester.model_class` with `parallelism` syncs the default RNG across the ranks of its mesh.

    The ranks start from different seeds and draw the main input after loading. They must all draw the same one,
    unless each rank is an independent replica (`"tensor_parallel_submesh"`), and rank 0's output must match a
    single-device run on its input. That run uses the device `inputs_dict` is on.
    """
    if not torch.distributed.is_available():
        pytest.skip("torch.distributed is not available.")

    model_class = tester.model_class
    plan_name = "_cp_plan" if parallelism == "context_parallel" else "_tp_plan"
    if getattr(model_class, plan_name, None) is None:
        pytest.skip(f"Model does not define a `{plan_name}`.")

    init_dict = tester.get_init_dict()
    num_heads = init_dict.get("num_attention_heads")
    if parallelism == "tensor_parallel" and num_heads is not None and num_heads % world_size != 0:
        pytest.skip(f"`num_attention_heads` ({num_heads}) is not divisible by tp_degree ({world_size}).")

    main_input_name = tester.main_input_name
    # The main input is a tensor, or a list of them for models that take one tensor per sample.
    is_list = isinstance(inputs_dict[main_input_name], list)
    main_input = inputs_dict[main_input_name] if is_list else [inputs_dict[main_input_name]]
    reference_device = main_input[0].device
    model = model_class(**init_dict).eval()
    checkpoint_dir = str(tmp_path / "checkpoint")
    model.save_pretrained(checkpoint_dir)

    # Move all tensors to CPU for multiprocessing
    cpu_inputs = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in inputs_dict.items()}
    for k, v in cpu_inputs.items():
        if isinstance(v, list):
            cpu_inputs[k] = [x.cpu() if isinstance(x, torch.Tensor) else x for x in v]

    return_dict = mp.Manager().dict()
    mp.spawn(
        _parallel_rng_sync_worker,
        args=(
            world_size,
            _find_free_port(),
            model_class,
            checkpoint_dir,
            cpu_inputs,
            main_input_name,
            parallelism,
            loading,
            return_dict,
            device_type,
        ),
        nprocs=world_size,
        join=True,
    )
    assert return_dict.get("status") == "success", (
        f"Parallel RNG sync failed: {return_dict.get('error', 'Unknown error')}"
    )
    # Independent replicas are outside each other's mesh, so they must keep their own seeds.
    rank_0_group_size = 1 if parallelism == "tensor_parallel_submesh" else world_size
    expected = [rank < rank_0_group_size for rank in range(world_size)]
    assert return_dict["same_noise_as_rank_0"] == expected, (
        f"Ranks drawing the same input as rank 0 from the default RNG: {return_dict['same_noise_as_rank_0']}, "
        f"expected {expected}."
    )
    assert return_dict["rank_0_seed_kept"], "Rank 0 did not draw the input a non-parallel run with its seed draws."

    noise = [
        torch.tensor(values, dtype=sample.dtype, device=reference_device)
        for values, sample in zip(return_dict["noise"], main_input)
    ]
    reference_inputs = {**inputs_dict, main_input_name: noise if is_list else noise[0]}
    with torch.no_grad():
        reference = model.to(reference_device)(**reference_inputs, return_dict=False)[0]
    if isinstance(reference, (list, tuple)):
        reference = torch.cat([sample.flatten() for sample in reference])
    torch.testing.assert_close(reference.float().cpu(), torch.tensor(return_dict["output"]), atol=atol, rtol=rtol)


@is_tensor_parallel
@require_torch_multi_accelerator
class TensorParallelTesterMixin:
    def test_tensor_parallel_inference(self, batch_size: int = 1, lora_mode: "str | None" = None, compile=False):
        if not torch.distributed.is_available():
            pytest.skip("torch.distributed is not available.")

        if getattr(self.model_class, "_tp_plan", None) is None:
            pytest.skip("Model does not define a `_tp_plan` for tensor parallel inference.")

        world_size = 2
        init_dict = self.get_init_dict()
        num_heads = init_dict.get("num_attention_heads")
        if num_heads is not None and num_heads % world_size != 0:
            pytest.skip(f"`num_attention_heads` ({num_heads}) is not divisible by tp_degree ({world_size}).")

        inputs_dict = self.get_dummy_inputs(batch_size=batch_size)

        # Single-device reference
        model = self.model_class(**init_dict).eval().to(torch_device)
        state_dict = {k: v.cpu() for k, v in model.state_dict().items()}
        lora = _prepare_tp_lora(model, lora_mode, compile) if lora_mode else None
        with torch.no_grad():
            ref_output = model(**inputs_dict, return_dict=False)[0]
        if isinstance(ref_output, (list, tuple)):
            ref_output = torch.cat([sample.flatten() for sample in ref_output])
        ref_output = ref_output.float().cpu()

        # Move all tensors to CPU for multiprocessing
        inputs_dict = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in inputs_dict.items()}
        for k, v in inputs_dict.items():
            if isinstance(v, list):
                inputs_dict[k] = [x.cpu() if isinstance(x, torch.Tensor) else x for x in v]

        master_port = _find_free_port()
        manager = mp.Manager()
        return_dict = manager.dict()

        mp.spawn(
            _tensor_parallel_worker,
            args=(
                world_size,
                master_port,
                self.model_class,
                init_dict,
                inputs_dict,
                return_dict,
                state_dict,
                torch_device,
                lora,
            ),
            nprocs=world_size,
            join=True,
        )

        assert return_dict.get("status") == "success", (
            f"Tensor parallel inference failed: {return_dict.get('error', 'Unknown error')}"
        )

        tp_output = torch.tensor(return_dict["output"])
        # Sharded matmuls + all-reduce reorder the summation, so allow a small tolerance over the reference.
        torch.testing.assert_close(ref_output, tp_output, atol=1e-3, rtol=1e-3)

    def test_tensor_parallel_batch_inputs(self):
        self.test_tensor_parallel_inference(batch_size=2)

    # PEFT 0.19.x imports TP helpers that transformers 5.16 removed whenever `torch.distributed` is initialized, so
    # loading the adapter in a worker fails (huggingface/peft#3261).
    @require_peft_version_greater("0.19.1")
    @pytest.mark.parametrize("lora_mode", LORA_TP_MODES)
    def test_tensor_parallel_lora_inference(self, lora_mode):
        """A LoRA adapter on a tensor-parallel model matches the unsharded model with the adapter."""
        self.test_tensor_parallel_inference(lora_mode=lora_mode)

    @require_peft_version_greater("0.19.1")
    def test_tensor_parallel_lora_hotswap_compile(self):
        """Hotswapping a LoRA adapter on a compiled tensor-parallel model doesn't recompile and stays correct."""
        self.test_tensor_parallel_inference(lora_mode="hotswap", compile=True)

    def _tp_checkpoint_and_reference(self, tmp_path, world_size, sharded):
        """Write a checkpoint for the sharded loaders to read, and record its single-device output.

        Returns `(checkpoint_dir, cpu_inputs, reference_output)`, or skips when the model cannot be sharded
        across `world_size` ranks.
        """
        if not torch.distributed.is_available():
            pytest.skip("torch.distributed is not available.")
        if getattr(self.model_class, "_tp_plan", None) is None:
            pytest.skip("Model does not define a `_tp_plan` for tensor parallel inference.")

        init_dict = self.get_init_dict()
        num_heads = init_dict.get("num_attention_heads")
        if num_heads is not None and num_heads % world_size != 0:
            pytest.skip(f"`num_attention_heads` ({num_heads}) is not divisible by tp_degree ({world_size}).")

        inputs_dict = self.get_dummy_inputs()
        model = self.model_class(**init_dict).eval().to(torch_device)
        with torch.no_grad():
            reference = model(**inputs_dict, return_dict=False)[0]
        if isinstance(reference, (list, tuple)):
            reference = torch.cat([sample.flatten() for sample in reference])
        reference = reference.float().cpu()

        checkpoint_dir = str(tmp_path / "checkpoint")
        max_shard_size = int(compute_module_persistent_sizes(model)[""] * 0.75) if sharded else "5GB"
        model.save_pretrained(checkpoint_dir, max_shard_size=max_shard_size)

        if sharded:
            index_path = os.path.join(checkpoint_dir, SAFE_WEIGHTS_INDEX_NAME)
            assert os.path.exists(index_path)
            expected_num_shards = calculate_expected_num_shards(index_path)
            actual_num_shards = len([file for file in os.listdir(checkpoint_dir) if file.endswith(".safetensors")])
            assert actual_num_shards == expected_num_shards > 1

        inputs_dict = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in inputs_dict.items()}
        for k, v in inputs_dict.items():
            if isinstance(v, list):
                inputs_dict[k] = [x.cpu() if isinstance(x, torch.Tensor) else x for x in v]
        return checkpoint_dir, inputs_dict, reference

    @pytest.mark.parametrize("sharded", [False, True], ids=["unsharded", "sharded"])
    def test_tensor_parallel_from_pretrained(self, tmp_path, sharded):
        """`from_pretrained(..., parallel_config=...)` shards while reading and matches the single-device reference."""
        world_size = 2
        checkpoint_dir, inputs_dict, reference = self._tp_checkpoint_and_reference(tmp_path, world_size, sharded)

        manager = mp.Manager()
        return_dict = manager.dict()
        mp.spawn(
            _tensor_parallel_from_pretrained_worker,
            args=(
                world_size,
                _find_free_port(),
                self.model_class,
                checkpoint_dir,
                inputs_dict,
                return_dict,
            ),
            nprocs=world_size,
            join=True,
        )
        assert return_dict.get("status") == "success", (
            f"Tensor parallel `from_pretrained` failed: {return_dict.get('error', 'Unknown error')}"
        )

        # Sharded matmuls + all-reduce reorder the summation, so allow a small tolerance over the reference.
        torch.testing.assert_close(reference, torch.tensor(return_dict["output"]), atol=1e-3, rtol=1e-3)

    @pytest.mark.parametrize("loading", ["enable_parallelism", "from_pretrained"])
    @pytest.mark.parametrize("parallelism", ["tensor_parallel", "tensor_parallel_submesh"], ids=["mesh", "submesh"])
    def test_tensor_parallel_rng_sync(self, tmp_path, parallelism, loading):
        """Loading with a TP config gives every rank of the TP mesh the same default RNG, and only those ranks."""
        _check_parallel_rng_sync(self, self.get_dummy_inputs(), tmp_path, parallelism, loading)


@is_tensor_parallel
@require_torch_tpu
class TensorParallelTPUTesterMixin:
    """Same check as `TensorParallelTesterMixin`, spawning one process per TPU chip.

    Run these tests in their own pytest process (e.g. `-k TensorParallelTPU`): `torch.manual_seed` or a backward pass
    in an earlier test binds every TPU chip to the pytest process, and the spawned workers then fail.
    """

    # Smallest slice every TPU generation supports, so the test is the same on any CI host.
    tp_world_size = 4

    def test_tensor_parallel_tpu_inference(self, atol=1e-3, rtol=1e-3, lora_mode=None, compile=False):
        from torch_tpu._internal.utils import hardware

        if getattr(self.model_class, "_tp_plan", None) is None:
            pytest.skip("Model does not define a `_tp_plan` for tensor parallel inference.")

        world_size = self.tp_world_size
        if hardware.get_tpu_device_count() < world_size:
            pytest.skip(f"Needs at least {world_size} TPU chips.")
        init_dict = self.get_init_dict()
        num_heads = init_dict.get("num_attention_heads")
        if num_heads is not None and num_heads % world_size != 0:
            pytest.skip(f"`num_attention_heads` ({num_heads}) is not divisible by tp_degree ({world_size}).")

        # Reference on CPU: touching the TPU here would bind every chip to this process.
        inputs_dict = self.get_dummy_inputs(device="cpu")
        model = self.model_class(**init_dict).eval()
        state_dict = model.state_dict()
        lora = _prepare_tp_lora(model, lora_mode, compile) if lora_mode else None
        with torch.no_grad():
            ref_output = model(**inputs_dict, return_dict=False)[0].float()

        tpu_env = ("TORCH_TPU_TOPOLOGY", "TORCH_TPU_SLICEBUILDER_ADDRESSES")
        for key in tpu_env:
            os.environ.pop(key, None)
        _prepare_tpu_environment(world_size)
        return_dict = mp.Manager().dict()
        try:
            mp.spawn(
                _tensor_parallel_worker,
                args=(
                    world_size,
                    _find_free_port(),
                    self.model_class,
                    init_dict,
                    inputs_dict,
                    return_dict,
                    state_dict,
                    "tpu",
                    lora,
                ),
                nprocs=world_size,
                join=True,
            )
        finally:
            for key in tpu_env:
                os.environ.pop(key, None)

        assert return_dict.get("status") == "success", (
            f"Tensor parallel inference failed: {return_dict.get('error', 'Unknown error')}"
        )
        tp_output = torch.tensor(return_dict["output"])
        torch.testing.assert_close(ref_output, tp_output, atol=atol, rtol=rtol)

    # PEFT 0.19.x imports TP helpers that transformers 5.16 removed whenever `torch.distributed` is initialized, so
    # loading the adapter in a worker fails (huggingface/peft#3261).
    @require_peft_version_greater("0.19.1")
    @pytest.mark.parametrize("lora_mode", LORA_TP_MODES)
    def test_tensor_parallel_tpu_lora_inference(self, lora_mode):
        """A LoRA adapter on a tensor-parallel model matches the unsharded model with the adapter."""
        self.test_tensor_parallel_tpu_inference(lora_mode=lora_mode)

    @require_peft_version_greater("0.19.1")
    def test_tensor_parallel_tpu_lora_hotswap_compile(self):
        """Hotswapping a LoRA adapter on a compiled tensor-parallel model doesn't recompile and stays correct."""
        self.test_tensor_parallel_tpu_inference(lora_mode="hotswap", compile=True)

    @pytest.mark.parametrize("loading", ["enable_parallelism", "from_pretrained"])
    @pytest.mark.parametrize("parallelism", ["tensor_parallel", "tensor_parallel_submesh"], ids=["mesh", "submesh"])
    def test_tensor_parallel_tpu_rng_sync(self, tmp_path, parallelism, loading, atol=2e-2, rtol=2e-2):
        """Loading with a TP config gives every rank of the TP mesh the same default RNG, and only those ranks."""
        from torch_tpu._internal.utils import hardware

        world_size = self.tp_world_size
        if hardware.get_tpu_device_count() < world_size:
            pytest.skip(f"Needs at least {world_size} TPU chips.")

        tpu_env = ("TORCH_TPU_TOPOLOGY", "TORCH_TPU_SLICEBUILDER_ADDRESSES")
        for key in tpu_env:
            os.environ.pop(key, None)
        _prepare_tpu_environment(world_size)
        try:
            # Inputs, and so the reference, stay on CPU: touching the TPU here would bind every chip to this process.
            _check_parallel_rng_sync(
                self,
                self.get_dummy_inputs(device="cpu"),
                tmp_path,
                parallelism,
                loading,
                world_size=world_size,
                device_type="tpu",
                atol=atol,
                rtol=rtol,
            )
        finally:
            for key in tpu_env:
                os.environ.pop(key, None)


def _context_and_tensor_parallel_worker(
    rank, world_size, master_port, device_type, model_class, checkpoint, inputs, reference, config, loading
):
    from torch.distributed.tensor import DTensor

    os.environ.update(
        MASTER_ADDR="localhost",
        MASTER_PORT=str(master_port),
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        LOCAL_WORLD_SIZE=str(world_size),
        WORLD_SIZE=str(world_size),
    )
    if device_type in ("cuda", "xpu"):
        DEVICE_CONFIG[device_type]["module"].set_device(rank)

    dist.init_process_group(backend=DEVICE_CONFIG[device_type]["backend"], timeout=timedelta(minutes=3))
    try:
        if device_type == "tpu":
            device = torch.device("tpu")
            torch.set_float32_matmul_precision("highest")
        elif device_type == "neuron":
            device = torch.neuron.current_device()
        else:
            device = torch.device(device_type, rank)

        if loading == "from_pretrained":
            model = model_class.from_pretrained(checkpoint, parallel_config=config)
        else:
            model = model_class.from_pretrained(checkpoint)
            if device_type == "neuron":
                model.enable_parallelism(config=config)
                model.to(device)
            else:
                model.to(device)
                model.enable_parallelism(config=config)

        assert any(
            isinstance(param, DTensor) and any(placement.is_shard() for placement in param.placements)
            for param in model.parameters()
        ), "No model weights were sharded by tensor parallelism."

        assert any(
            name.startswith(("cp_input", "cp_output"))
            for module in model.modules()
            for name in getattr(getattr(module, "_diffusers_hook", None), "hooks", {})
        ), "The combined config did not install context-parallel hooks."
        processors = model.attn_processors.values()
        assert processors and all(getattr(processor, "_parallel_config", None) is config for processor in processors)

        device_inputs = {
            name: value.to(device) if isinstance(value, torch.Tensor) else value for name, value in inputs.items()
        }
        with torch.no_grad():
            output = model(**device_inputs, return_dict=False)
        tolerance = 2e-2 if device_type in ("tpu", "neuron") else 1e-3
        torch.testing.assert_close(
            tuple(item.float().cpu() for item in output), reference, atol=tolerance, rtol=tolerance
        )
    finally:
        dist.destroy_process_group()


@is_context_parallel
@is_tensor_parallel
class ContextAndTensorParallelTesterMixin:
    """Run TPU and Neuron cases in a fresh pytest process so workers can acquire their devices."""

    @pytest.mark.parametrize("cp_axis", ["ulysses", "ring"])
    @pytest.mark.parametrize(
        ("loading", "batch_size"),
        [("enable_parallelism", 1), ("enable_parallelism", 2), ("from_pretrained", 1)],
        ids=["enable", "enable-batched", "load"],
    )
    def test_context_and_tensor_parallel_inference(self, tmp_path, cp_axis, loading, batch_size):
        if not dist.is_available():
            pytest.skip("torch.distributed is not available.")
        for plan in ("_tp_plan", "_cp_plan"):
            if not getattr(self.model_class, plan, None):
                pytest.skip(f"Model does not define a `{plan}`.")

        device_type = torch.device(torch_device).type
        if device_type == "cpu" and "DIFFUSERS_TEST_DEVICE" not in os.environ and hasattr(torch, "tpu"):
            device_type = "tpu"
        if device_type not in DEVICE_CONFIG:
            pytest.skip("Combined context and tensor parallelism requires CUDA, XPU, TPU, or Neuron.")

        active_backend, _ = _AttentionBackendRegistry.get_active_backend()
        if cp_axis == "ring" and active_backend == AttentionBackendName.NATIVE:
            pytest.skip("Ring attention requires an attention backend that returns log-sum-exp.")

        tp_degree = 2
        # Neuron all-to-all requires at least four ranks in each Ulysses group.
        cp_degree = 4 if device_type == "neuron" and cp_axis == "ulysses" else 2
        world_size = tp_degree * cp_degree
        device_count = (
            torch.accelerator.device_count()
            if device_type == "tpu"
            else DEVICE_CONFIG[device_type]["module"].device_count()
        )
        if device_count < world_size:
            pytest.skip(f"Needs {world_size} {device_type} devices, found {device_count}.")

        init_dict = self.get_init_dict()
        head_count = init_dict.get("num_attention_heads")
        head_divisor = world_size if cp_axis == "ulysses" else tp_degree
        if head_count is not None and head_count % head_divisor:
            pytest.skip(f"Number of attention heads ({head_count}) must be divisible by {head_divisor}.")

        inputs = self.get_dummy_inputs(batch_size=batch_size, device="cpu")
        with torch.random.fork_rng(devices=[]), torch.no_grad(), attention_backend(AttentionBackendName.NATIVE):
            torch.random.default_generator.manual_seed(0)
            model = self.model_class(**init_dict).eval()
            reference = tuple(item.float() for item in model(**inputs, return_dict=False))

        checkpoint = tmp_path / "checkpoint"
        model.save_pretrained(checkpoint)
        config = ParallelConfig(
            context_parallel_config=ContextParallelConfig(**{f"{cp_axis}_degree": cp_degree}),
            tensor_parallel_config=TensorParallelConfig(tp_degree=tp_degree),
        )
        with patch.dict(os.environ):
            if device_type == "tpu":
                torch.tpu.distributed.set_tpu_launch_env(nproc_per_node=world_size)
            mp.spawn(
                _context_and_tensor_parallel_worker,
                args=(
                    world_size,
                    _find_free_port(),
                    device_type,
                    self.model_class,
                    checkpoint,
                    inputs,
                    reference,
                    config,
                    loading,
                ),
                nprocs=world_size,
                join=True,
            )


@is_tensor_parallel
@require_torch_neuron
class TensorParallelNeuronTesterMixin:
    """Same check as `TensorParallelTesterMixin`, spawning one process per Neuron core.

    Run these tests in their own pytest process (e.g. `-k TensorParallelNeuron`): an earlier test that allocates a
    Neuron tensor initializes the Neuron runtime in the pytest process, and the spawned workers then fail to initialize
    theirs.
    """

    tp_world_size = 2

    def test_tensor_parallel_neuron_inference(self, atol=2e-2, rtol=2e-2, lora_mode=None, compile=False):
        if getattr(self.model_class, "_tp_plan", None) is None:
            pytest.skip("Model does not define a `_tp_plan` for tensor parallel inference.")

        world_size = self.tp_world_size
        init_dict = self.get_init_dict()
        num_heads = init_dict.get("num_attention_heads")
        if num_heads is not None and num_heads % world_size != 0:
            pytest.skip(f"`num_attention_heads` ({num_heads}) is not divisible by tp_degree ({world_size}).")

        # Reference on CPU: touching the Neuron device here would break the spawned workers.
        inputs_dict = self.get_dummy_inputs(device="cpu")
        model = self.model_class(**init_dict).eval()
        state_dict = model.state_dict()
        lora = _prepare_tp_lora(model, lora_mode, compile) if lora_mode else None
        with torch.no_grad():
            ref_output = model(**inputs_dict, return_dict=False)[0].float()

        return_dict = mp.Manager().dict()
        mp.spawn(
            _tensor_parallel_worker,
            args=(
                world_size,
                _find_free_port(),
                self.model_class,
                init_dict,
                inputs_dict,
                return_dict,
                state_dict,
                "neuron",
                lora,
            ),
            nprocs=world_size,
            join=True,
        )

        assert return_dict.get("status") == "success", (
            f"Tensor parallel inference failed: {return_dict.get('error', 'Unknown error')}"
        )
        tp_output = torch.tensor(return_dict["output"])
        # Neuron runs matmuls in bf16 internally, so compare with a bf16-level tolerance.
        torch.testing.assert_close(ref_output, tp_output, atol=atol, rtol=rtol)

    # PEFT 0.19.x imports TP helpers that transformers 5.16 removed whenever `torch.distributed` is initialized, so
    # loading the adapter in a worker fails (huggingface/peft#3261).
    @require_peft_version_greater("0.19.1")
    @pytest.mark.parametrize("lora_mode", LORA_TP_MODES)
    def test_tensor_parallel_neuron_lora_inference(self, lora_mode):
        """A LoRA adapter on a tensor-parallel model matches the unsharded model with the adapter."""
        self.test_tensor_parallel_neuron_inference(lora_mode=lora_mode)

    @require_peft_version_greater("0.19.1")
    def test_tensor_parallel_neuron_lora_hotswap_compile(self):
        """Hotswapping a LoRA adapter on a compiled tensor-parallel model doesn't recompile and stays correct."""
        self.test_tensor_parallel_neuron_inference(lora_mode="hotswap", compile=True)

    @pytest.mark.parametrize("loading", ["enable_parallelism", "from_pretrained"])
    @pytest.mark.parametrize("parallelism", ["tensor_parallel", "tensor_parallel_submesh"], ids=["mesh", "submesh"])
    def test_tensor_parallel_neuron_rng_sync(self, tmp_path, parallelism, loading, atol=2e-2, rtol=2e-2):
        """Loading with a TP config gives every rank of the TP mesh the same default RNG, and only those ranks."""
        # Inputs, and so the reference, stay on CPU: touching the Neuron device here would break the spawned workers.
        _check_parallel_rng_sync(
            self,
            self.get_dummy_inputs(device="cpu"),
            tmp_path,
            parallelism,
            loading,
            world_size=self.tp_world_size,
            device_type="neuron",
            atol=atol,
            rtol=rtol,
        )


@is_context_parallel
@require_torch_multi_accelerator
class ContextParallelTesterMixin:
    @pytest.mark.parametrize("cp_type", ["ulysses_degree", "ring_degree"], ids=["ulysses", "ring"])
    def test_context_parallel_inference(self, cp_type, batch_size: int = 1):
        if not torch.distributed.is_available():
            pytest.skip("torch.distributed is not available.")

        if not hasattr(self.model_class, "_cp_plan") or self.model_class._cp_plan is None:
            pytest.skip("Model does not have a _cp_plan defined for context parallel inference.")

        if cp_type == "ring_degree":
            active_backend, _ = _AttentionBackendRegistry.get_active_backend()
            if active_backend == AttentionBackendName.NATIVE:
                pytest.skip("Ring attention is not supported with the native attention backend.")

        world_size = 2
        init_dict = self.get_init_dict()
        inputs_dict = self.get_dummy_inputs(batch_size=batch_size)

        # Single-GPU reference
        model = self.model_class(**init_dict).eval().to(torch_device)
        state_dict = {k: v.cpu() for k, v in model.state_dict().items()}
        with torch.no_grad():
            ref_output = model(**inputs_dict, return_dict=False)[0].cpu()

        # Move all tensors to CPU for multiprocessing
        inputs_dict = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in inputs_dict.items()}
        cp_dict = {cp_type: world_size}

        # Find a free port for distributed communication
        master_port = _find_free_port()

        # Use multiprocessing manager for cross-process communication
        manager = mp.Manager()
        return_dict = manager.dict()

        # Spawn worker processes
        mp.spawn(
            _context_parallel_worker,
            args=(
                world_size,
                master_port,
                self.model_class,
                init_dict,
                cp_dict,
                inputs_dict,
                return_dict,
                None,
                state_dict,
            ),
            nprocs=world_size,
            join=True,
        )

        assert return_dict.get("status") == "success", (
            f"Context parallel inference failed: {return_dict.get('error', 'Unknown error')}"
        )

        cp_output = torch.tensor(return_dict["output"])
        torch.testing.assert_close(ref_output, cp_output, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("cp_type", ["ulysses_degree", "ring_degree"], ids=["ulysses", "ring"])
    def test_context_parallel_batch_inputs(self, cp_type):
        self.test_context_parallel_inference(cp_type, batch_size=2)

    @pytest.mark.parametrize("cp_type", ["ulysses_degree", "ring_degree"], ids=["ulysses", "ring"])
    def test_context_parallel_backward(self, cp_type, batch_size: int = 1):
        if not torch.distributed.is_available():
            pytest.skip("torch.distributed is not available.")

        if not hasattr(self.model_class, "_cp_plan") or self.model_class._cp_plan is None:
            pytest.skip("Model does not have a _cp_plan defined for context parallel inference.")

        if cp_type == "ring_degree":
            active_backend, _ = _AttentionBackendRegistry.get_active_backend()
            if active_backend == AttentionBackendName.NATIVE:
                pytest.skip("Ring attention is not supported with the native attention backend.")

        world_size = 2
        init_dict = self.get_init_dict()
        inputs_dict = self.get_dummy_inputs(batch_size=batch_size)

        # Move all tensors to CPU for multiprocessing
        inputs_dict = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in inputs_dict.items()}
        cp_dict = {cp_type: world_size}

        # Find a free port for distributed communication
        master_port = _find_free_port()

        # Use multiprocessing manager for cross-process communication
        manager = mp.Manager()
        return_dict = manager.dict()

        # Spawn worker processes
        mp.spawn(
            _context_parallel_backward_worker,
            args=(world_size, master_port, self.model_class, init_dict, cp_dict, inputs_dict, return_dict),
            nprocs=world_size,
            join=True,
        )

        assert return_dict.get("status") == "success", (
            f"Context parallel backward pass failed: {return_dict.get('error', 'Unknown error')}"
        )
        assert return_dict.get("has_valid_grads"), "Context parallel backward pass did not produce valid gradients."

    @pytest.mark.parametrize("cp_type", ["ulysses_degree", "ring_degree"], ids=["ulysses", "ring"])
    def test_context_parallel_backward_batch_inputs(self, cp_type):
        self.test_context_parallel_backward(cp_type, batch_size=2)

    @pytest.mark.parametrize(
        "cp_type,mesh_shape,mesh_dim_names",
        [
            ("ring_degree", (2, 1, 1), ("ring", "ulysses", "fsdp")),
            ("ulysses_degree", (1, 2, 1), ("ring", "ulysses", "fsdp")),
        ],
        ids=["ring-3d-fsdp", "ulysses-3d-fsdp"],
    )
    def test_context_parallel_custom_mesh(self, cp_type, mesh_shape, mesh_dim_names):
        if not torch.distributed.is_available():
            pytest.skip("torch.distributed is not available.")

        if not hasattr(self.model_class, "_cp_plan") or self.model_class._cp_plan is None:
            pytest.skip("Model does not have a _cp_plan defined for context parallel inference.")

        if cp_type == "ring_degree":
            active_backend, _ = _AttentionBackendRegistry.get_active_backend()
            if active_backend == AttentionBackendName.NATIVE:
                pytest.skip("Ring attention is not supported with the native attention backend.")

        world_size = 2
        init_dict = self.get_init_dict()
        inputs_dict = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in self.get_dummy_inputs().items()}
        cp_dict = {cp_type: world_size}

        master_port = _find_free_port()
        manager = mp.Manager()
        return_dict = manager.dict()

        mp.spawn(
            _custom_mesh_worker,
            args=(
                world_size,
                master_port,
                self.model_class,
                init_dict,
                cp_dict,
                mesh_shape,
                mesh_dim_names,
                inputs_dict,
                return_dict,
            ),
            nprocs=world_size,
            join=True,
        )

        assert return_dict.get("status") == "success", (
            f"Custom mesh context parallel inference failed: {return_dict.get('error', 'Unknown error')}"
        )

    @pytest.mark.parametrize("loading", ["enable_parallelism", "from_pretrained"])
    def test_context_parallel_rng_sync(self, tmp_path, loading):
        """Loading with a CP config gives every rank of the CP mesh the same default RNG."""
        _check_parallel_rng_sync(
            self, self.get_dummy_inputs(), tmp_path, "context_parallel", loading, atol=1e-4, rtol=1e-4
        )


@is_attention
@is_context_parallel
@require_torch_multi_accelerator
class ContextParallelAttentionBackendsTesterMixin:
    unsupported_attn_backends: list[str] = []

    @pytest.mark.parametrize("cp_type", ["ulysses_degree", "ring_degree"])
    @pytest.mark.parametrize(
        "attention_backend",
        [
            "native",
            pytest.param(
                "flash_hub",
                marks=pytest.mark.skipif(not is_kernels_available(), reason="`kernels` is not available."),
            ),
            pytest.param(
                "flash_varlen_hub",
                marks=pytest.mark.skipif(not is_kernels_available(), reason="`kernels` is not available."),
            ),
            pytest.param(
                "_flash_3_hub",
                marks=pytest.mark.skipif(not is_kernels_available(), reason="`kernels` is not available."),
            ),
            pytest.param(
                "_flash_3_varlen_hub",
                marks=pytest.mark.skipif(not is_kernels_available(), reason="`kernels` is not available."),
            ),
        ],
    )
    @pytest.mark.parametrize("ulysses_anything", [True, False])
    @torch.no_grad()
    def test_context_parallel_attn_backend_inference(self, cp_type, attention_backend, ulysses_anything):
        if not torch.distributed.is_available():
            pytest.skip("torch.distributed is not available.")

        if getattr(self.model_class, "_cp_plan", None) is None:
            pytest.skip("Model does not have a _cp_plan defined for context parallel inference.")

        if attention_backend in self.unsupported_attn_backends:
            pytest.skip(f"{attention_backend} is not supported for this model.")

        if cp_type == "ring_degree":
            if attention_backend == AttentionBackendName.NATIVE:
                pytest.skip("Skipping test because ring isn't supported with native attention backend.")
            elif attention_backend in ("flash_varlen_hub", "_flash_3_varlen_hub"):
                pytest.skip("`ring_degree` is not yet supported for varlen attention hub kernels.")

        if ulysses_anything and "ulysses" not in cp_type:
            pytest.skip("Skipping test as ulysses anything needs the ulysses degree set.")

        world_size = 2
        init_dict = self.get_init_dict()
        inputs_dict = self.get_dummy_inputs()

        # Single-GPU reference with the same attention backend (no context parallel)
        model = self.model_class(**init_dict).eval().to(torch_device)
        if attention_backend:
            model.set_attention_backend(attention_backend)

        # Copy inputs and cast model + inputs as needed
        ref_inputs = inputs_dict.copy()
        model, ref_inputs = _maybe_cast_to_bf16(attention_backend, model, ref_inputs)
        state_dict = {k: v.cpu() for k, v in model.state_dict().items()}
        with torch.no_grad():
            ref_output = model(**ref_inputs, return_dict=False)[0].cpu()

        # Move all tensors to CPU for multiprocessing
        inputs_dict = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in inputs_dict.items()}
        cp_dict = {cp_type: world_size}
        if ulysses_anything:
            cp_dict.update({"ulysses_anything": ulysses_anything})

        # Find a free port for distributed communication
        master_port = _find_free_port()

        # Use multiprocessing manager for cross-process communication
        manager = mp.Manager()
        return_dict = manager.dict()

        # Spawn worker processes
        mp.spawn(
            _context_parallel_worker,
            args=(
                world_size,
                master_port,
                self.model_class,
                init_dict,
                cp_dict,
                inputs_dict,
                return_dict,
                attention_backend,
                state_dict,
            ),
            nprocs=world_size,
            join=True,
        )

        assert return_dict.get("status") == "success", (
            f"Context parallel inference failed: {return_dict.get('error', 'Unknown error')}"
        )

        cp_output = torch.tensor(return_dict["output"], dtype=ref_output.dtype)
        torch.testing.assert_close(ref_output, cp_output, atol=1e-2, rtol=1e-2)
