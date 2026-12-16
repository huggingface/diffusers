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

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models import ModelMixin
from diffusers.models._modeling_parallel import ContextParallelConfig, ParallelConfig, TensorParallelConfig


class _HeadsModel(ModelMixin, ConfigMixin):
    @register_to_config
    def __init__(self, num_attention_heads: int = 6):
        super().__init__()
        self.proj = torch.nn.Linear(4, 4)


def _check_combined_mesh(rank, world_size, rendezvous, include_tp):
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=world_size, timeout=timedelta(seconds=30)
    )
    try:
        shape, names = ((2, 1, 2), ("tp", "ring", "ulysses")) if include_tp else ((1, 2), ("ring", "ulysses"))
        mesh = torch.distributed.device_mesh.init_device_mesh("cpu", shape, mesh_dim_names=names)
        if not include_tp:
            with pytest.raises(ValueError, match=r"\['tp'\].*missing"):
                ParallelConfig(
                    context_parallel_config=ContextParallelConfig(ulysses_degree=2, mesh=mesh),
                    tensor_parallel_config=TensorParallelConfig(tp_degree=2),
                )
            with pytest.raises(ValueError, match="exceeds the world size"):
                ParallelConfig(
                    context_parallel_config=ContextParallelConfig(ulysses_degree=2),
                    tensor_parallel_config=TensorParallelConfig(tp_degree=2),
                )
            return

        config = ParallelConfig(
            context_parallel_config=ContextParallelConfig(ulysses_degree=2),
            tensor_parallel_config=TensorParallelConfig(tp_degree=2),
        )
        config.setup(rank, world_size, torch.device("cpu"), mesh=mesh)
        tp_mesh = config.tensor_parallel_config._mesh
        cp_mesh = config.context_parallel_config._flattened_mesh
        cp_start = rank // 2 * 2
        assert dist.get_process_group_ranks(tp_mesh.get_group()) == [rank % 2, rank % 2 + 2]
        assert dist.get_process_group_ranks(cp_mesh.get_group()) == [cp_start, cp_start + 1]
        assert tp_mesh.get_local_rank() == rank // 2
        assert config.context_parallel_config._ulysses_local_rank == rank % 2
    finally:
        dist.destroy_process_group()


def _check_shared_mesh(rank, world_size, rendezvous):
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=world_size, timeout=timedelta(seconds=30)
    )
    try:
        mesh = torch.distributed.device_mesh.init_device_mesh(
            "cpu", (2, 1, 2), mesh_dim_names=("tp", "ring", "ulysses")
        )

        # The mesh may be given on either config. Both configs get it, and degrees left at 1 are read from its
        # dimensions, not from the size of the whole mesh.
        for config in (
            ParallelConfig(
                context_parallel_config=ContextParallelConfig(mesh=mesh),
                tensor_parallel_config=TensorParallelConfig(),
            ),
            ParallelConfig(
                context_parallel_config=ContextParallelConfig(ulysses_degree=2),
                tensor_parallel_config=TensorParallelConfig(mesh=mesh),
            ),
        ):
            assert config.context_parallel_config.mesh is mesh
            assert config.tensor_parallel_config.mesh is mesh
            assert config.context_parallel_config.mesh_shape == (1, 2)
            assert config.tensor_parallel_config.tp_degree == 2

        # Degrees that disagree with the mesh raise instead of being used for the checks.
        with pytest.raises(ValueError, match="`ulysses_degree` \\(4\\) must match"):
            ParallelConfig(
                context_parallel_config=ContextParallelConfig(ulysses_degree=4),
                tensor_parallel_config=TensorParallelConfig(mesh=mesh),
            )
        with pytest.raises(ValueError, match="`tp_degree` \\(4\\) must match"):
            TensorParallelConfig(tp_degree=4, mesh=mesh)

        other = torch.distributed.device_mesh.init_device_mesh(
            "cpu", (2, 1, 2), mesh_dim_names=("tp", "ring", "ulysses")
        )
        with pytest.raises(ValueError, match="one shared device mesh"):
            ParallelConfig(
                context_parallel_config=ContextParallelConfig(ulysses_degree=2, mesh=mesh),
                tensor_parallel_config=TensorParallelConfig(mesh=other),
            )

        # 6 heads cannot be split by tp_degree * ulysses_degree = 4. The check runs before any mesh is built.
        model = _HeadsModel(num_attention_heads=6)
        config = ParallelConfig(
            context_parallel_config=ContextParallelConfig(ulysses_degree=2),
            tensor_parallel_config=TensorParallelConfig(tp_degree=2),
        )
        with pytest.raises(ValueError, match="divisible by their product"):
            model._resolve_parallel_config(config)
        assert config._mesh is None
        assert model._parallel_config is None
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="test requires Gloo")
class TestCombinedParallelConfig:
    @pytest.mark.parametrize(
        ("include_tp", "world_size"), [(True, 4), (False, 2)], ids=["separate-groups", "missing-tp"]
    )
    def test_combined_mesh(self, tmp_path, include_tp, world_size):
        rendezvous = (tmp_path / "rendezvous").as_uri()
        mp.spawn(_check_combined_mesh, args=(world_size, rendezvous, include_tp), nprocs=world_size)

    def test_shared_mesh(self, tmp_path):
        rendezvous = (tmp_path / "rendezvous").as_uri()
        mp.spawn(_check_shared_mesh, args=(4, rendezvous), nprocs=4)
