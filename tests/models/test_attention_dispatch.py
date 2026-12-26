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

import contextlib
import os
import types

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from diffusers.models import attention_dispatch
from diffusers.models._modeling_parallel import ContextParallelConfig, ParallelConfig
from diffusers.models.attention_dispatch import (
    _HUB_KERNELS_REGISTRY,
    AttentionBackendName,
    _AttentionBackendRegistry,
    dispatch_attention_fn,
)
from diffusers.models.attention_dispatch import attention_backend as attention_backend_ctx
from diffusers.models.transformers.transformer_flux import FluxAttention

from ..testing_utils import (
    IS_ROCM_SYSTEM,
    is_attention,
    is_context_parallel,
    is_kernels_available,
    is_torch_compile,
    require_torch_accelerator,
    require_torch_multi_accelerator,
    torch_device,
)
from .testing_utils.attention import _IS_GFX1201
from .testing_utils.parallelism import DEVICE_CONFIG, _find_free_port


# Max allowed relative error between the context parallel gradients and the single-process reference.
GRAD_RTOL = 2e-2


def _attention_backward_parity_worker(rank, world_size, master_port, cp_dict, attention_backend, mask_type=None):
    """Op-level worker: check `dispatch_attention_fn` gradients against a single-process reference.

    This guards the ring-attention backward pass, which historically produced silently wrong
    gradients (see https://github.com/huggingface/diffusers/issues/14265) because it recomputed
    every ring iteration against the iteration-0 KV chunk.
    """
    try:
        os.environ["MASTER_ADDR"] = "localhost"
        os.environ["MASTER_PORT"] = str(master_port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)

        device_config = DEVICE_CONFIG.get(torch_device, DEVICE_CONFIG["cuda"])
        device_type = torch_device.split(":")[0]
        device_module = device_config["module"]

        dist.init_process_group(backend=device_config["backend"], rank=rank, world_size=world_size)
        device_module.set_device(rank)
        device = torch.device(f"{device_type}:{rank}")

        # Identical inputs on every rank so each rank can compute the same full-sequence reference.
        B, S, H, D = 1, 128, 4, 64
        torch.manual_seed(777)
        q = torch.randn(B, S, H, D, device=device, dtype=torch.bfloat16)
        k = torch.randn(B, S, H, D, device=device, dtype=torch.bfloat16)
        v = torch.randn(B, S, H, D, device=device, dtype=torch.bfloat16)
        grad_out = torch.randn(B, S, H, D, device=device, dtype=torch.bfloat16)
        attn_mask = None
        if mask_type is not None:
            attn_mask = torch.ones(1, 1, 1, S, device=device, dtype=torch.bool)
            if mask_type != "all_true":
                attn_mask[..., S // world_size - 16 : S // world_size] = False
                attn_mask[..., -24:] = False
            if mask_type == "additive":
                attn_mask = torch.zeros_like(attn_mask, dtype=q.dtype).masked_fill(~attn_mask, float("-inf"))

        # Reference: full-sequence fp32 SDPA gradients on a single process.
        q_ref, k_ref, v_ref = (t.float().requires_grad_(True) for t in (q, k, v))
        ref_out = F.scaled_dot_product_attention(
            q_ref.transpose(1, 2),
            k_ref.transpose(1, 2),
            v_ref.transpose(1, 2),
            attn_mask=attn_mask.float() if mask_type == "additive" else attn_mask,
        ).transpose(1, 2)
        ref_dq, ref_dk, ref_dv = torch.autograd.grad(ref_out, (q_ref, k_ref, v_ref), grad_out.float())

        mesh = dist.device_mesh.init_device_mesh(
            device_type,
            (cp_dict.get("ring_degree", 1), cp_dict.get("ulysses_degree", 1)),
            mesh_dim_names=("ring", "ulysses"),
        )
        cp_config = ContextParallelConfig(**cp_dict)
        cp_config.setup(rank, world_size, device, mesh)
        parallel_config = ParallelConfig(context_parallel_config=cp_config)

        # Each rank runs its sequence shard through the templated CP attention path.
        shard = slice(rank * S // world_size, (rank + 1) * S // world_size)
        qs, ks, vs = (t.detach()[:, shard].clone().requires_grad_(True) for t in (q, k, v))
        local_mask = attn_mask[..., shard].contiguous() if attn_mask is not None else None
        with attention_backend_ctx(attention_backend):
            out = dispatch_attention_fn(qs, ks, vs, attn_mask=local_mask, parallel_config=parallel_config)
        if mask_type is not None:
            torch.testing.assert_close(out.float(), ref_out[:, shard], atol=1e-2, rtol=1e-2)
        out.backward(grad_out[:, shard])

        for name, got, ref in (("dq", qs.grad, ref_dq), ("dk", ks.grad, ref_dk), ("dv", vs.grad, ref_dv)):
            ref_shard = ref[:, shard].to(got.dtype)
            rel_err = ((got - ref_shard).norm() / ref_shard.norm()).item()
            assert rel_err < GRAD_RTOL, (
                f"{attention_backend} {cp_dict} {mask_type} rank {rank} gradient {name}: {rel_err:.3e} >= {GRAD_RTOL:.1e}"
            )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _ring_padding_worker(rank, world_size, port):
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size)
    try:
        mesh = dist.device_mesh.init_device_mesh("cpu", (world_size, 1), mesh_dim_names=("ring", "ulysses"))
        cp = ContextParallelConfig(ring_degree=world_size)
        cp.setup(rank, world_size, torch.device("cpu"), mesh)
        config = ParallelConfig(context_parallel_config=cp)

        def scores(query, key, mask):
            logits = torch.einsum("bqhd,bkhd->bqhk", query, key) / query.size(-1) ** 0.5
            if mask is None:
                return logits
            return logits.masked_fill(~mask, -torch.inf) if mask.dtype == torch.bool else logits + mask

        def forward(ctx, query, key, value, mask, *args, _save_ctx, **kwargs):
            if _save_ctx:
                ctx.save_for_backward(query, key, value)
            logits = scores(query, key, mask)
            weights = logits.softmax(-1).nan_to_num()
            return torch.einsum("bqhk,bkhd->bqhd", weights, value), logits.logsumexp(-1)

        def backward(ctx, grad, query, key, value, out, lse, attn_mask):
            weights = (scores(query, key, attn_mask) - lse.unsqueeze(-1)).exp()
            dw = torch.einsum("bqhd,bkhd->bqhk", grad, value)
            ds = weights * (dw - (grad * out).sum(-1, keepdim=True)) / query.size(-1) ** 0.5
            return (
                torch.einsum("bqhk,bkhd->bqhd", ds, key),
                torch.einsum("bqhk,bqhd->bkhd", ds, query),
                torch.einsum("bqhk,bqhd->bkhd", weights, grad),
            )

        torch.manual_seed(777)
        length = 8 * world_size
        q, k, v = (torch.randn(2, length, 2, 8, requires_grad=True) for _ in range(3))
        grad = torch.randn_like(q)
        shard = slice(rank * 8, (rank + 1) * 8)
        padding = torch.ones(2, 1, 1, length, dtype=torch.bool)
        padding[0, ..., 8:] = False
        for mask in (padding, None, torch.zeros_like(padding, dtype=q.dtype).masked_fill(~padding, -torch.inf)):
            ref = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask
            ).transpose(1, 2)
            expected = torch.autograd.grad(ref, (q, k, v), grad)
            local = [x[:, shard].detach().contiguous().requires_grad_() for x in (q, k, v)]
            local_mask = mask[..., shard].contiguous() if mask is not None else None
            out, lse = attention_dispatch.TemplatedRingAttention.apply(
                *local, local_mask, 0.0, False, None, False, True, forward, backward, config
            )
            actual = torch.autograd.grad(out, local, grad[:, shard])
            torch.testing.assert_close(out, ref[:, shard])
            torch.testing.assert_close(lse, scores(q[:, shard], k, mask).logsumexp(-1))
            for got, target in zip(actual, expected):
                torch.testing.assert_close(got, target[:, shard])
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires Gloo")
@pytest.mark.parametrize("world_size", [2, 3, 4])
def test_ring_fully_masked_kv_shard(world_size):
    mp.spawn(_ring_padding_worker, args=(world_size, _find_free_port()), nprocs=world_size)


requires_cudnn = pytest.mark.skipif(torch_device != "cuda" or IS_ROCM_SYSTEM, reason="cuDNN attention requires CUDA.")


@is_attention
@requires_cudnn
class TestCudnnAttentionMask:
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("mask_type", ["none", "all_true", "padded", "additive"])
    def test_forward_matches_sdpa(self, dtype, mask_type):
        torch.manual_seed(0)
        query, key, value = (torch.randn(1, 32, 4, 64, device=torch_device, dtype=dtype) for _ in range(3))
        attn_mask = None
        if mask_type != "none":
            attn_mask = torch.ones(1, 1, 1, 32, device=torch_device, dtype=torch.bool)
            if mask_type != "all_true":
                attn_mask[..., 20:] = False
            if mask_type == "additive":
                attn_mask = torch.zeros_like(attn_mask, dtype=dtype).masked_fill(~attn_mask, float("-inf"))

        expected = F.scaled_dot_product_attention(
            query.transpose(1, 2).float(),
            key.transpose(1, 2).float(),
            value.transpose(1, 2).float(),
            attn_mask=attn_mask.float() if mask_type == "additive" else attn_mask,
        ).transpose(1, 2)
        actual, lse = attention_dispatch._cudnn_attention_forward_op(
            None, query, key, value, attn_mask=attn_mask, return_lse=True, _save_ctx=False
        )

        torch.testing.assert_close(actual.float(), expected, atol=1e-2, rtol=1e-2)
        assert torch.isfinite(lse).all()


@is_attention
@is_context_parallel
class TestContextParallelAttentionMask:
    @pytest.mark.parametrize(
        "attention_backend",
        [
            "native",
            pytest.param("_native_cudnn", marks=requires_cudnn),
        ],
    )
    @pytest.mark.parametrize("mask_shape", [(32, 32), (1, 1, 32, 32)])
    def test_ring_rejects_query_dependent_mask(self, attention_backend, mask_shape):
        query, key, value = (torch.randn(1, 32, 4, 64, device=torch_device, dtype=torch.bfloat16) for _ in range(3))
        attn_mask = torch.ones(mask_shape, device=torch_device, dtype=torch.bool)
        config = ParallelConfig(context_parallel_config=ContextParallelConfig(ring_degree=2))
        with pytest.raises(ValueError, match="Ring attention only supports key-padding attention masks"):
            dispatch_attention_fn(
                query, key, value, attn_mask=attn_mask, backend=attention_backend, parallel_config=config
            )

    @pytest.mark.parametrize("cp_type", ["ulysses_degree", "ring_degree"])
    def test_native_flash_rejects_padding_mask(self, cp_type):
        query, key, value = (torch.randn(1, 32, 4, 64, device=torch_device, dtype=torch.bfloat16) for _ in range(3))
        attn_mask = torch.ones(1, 1, 1, 32, device=torch_device, dtype=torch.bool)
        attn_mask[..., -8:] = False
        config = ParallelConfig(context_parallel_config=ContextParallelConfig(**{cp_type: 2}))
        with pytest.raises(ValueError, match="is not supported for native flash attention"):
            dispatch_attention_fn(
                query, key, value, attn_mask=attn_mask, backend="_native_flash", parallel_config=config
            )


@is_attention
@is_context_parallel
@require_torch_multi_accelerator
class TestContextParallelAttentionBackward:
    """Op-level tests for the context parallel backward of `dispatch_attention_fn`, model independent."""

    @pytest.mark.parametrize("cp_type", ["ulysses_degree", "ring_degree"])
    @pytest.mark.parametrize(
        "attention_backend",
        [
            "_native_flash",
            pytest.param(
                "_native_cudnn",
                marks=pytest.mark.skipif(torch_device != "cuda", reason="CUDA is required for _native_cudnn backend."),
            ),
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
                marks=[
                    pytest.mark.skipif(not is_kernels_available(), reason="`kernels` is not available."),
                    pytest.mark.skipif(torch_device != "cuda", reason="CUDA is required for _flash_3_hub backend."),
                ],
            ),
            pytest.param(
                "_flash_3_varlen_hub",
                marks=[
                    pytest.mark.skipif(not is_kernels_available(), reason="`kernels` is not available."),
                    pytest.mark.skipif(
                        torch_device != "cuda", reason="CUDA is required for _flash_3_varlen_hub backend."
                    ),
                ],
            ),
        ],
    )
    def test_attn_backend_backward_parity(self, cp_type, attention_backend):
        """Ring and Ulysses attention gradients must match a single-GPU reference.

        Regression test for https://github.com/huggingface/diffusers/issues/14265, where the ring
        backward silently used the iteration-0 KV chunk for every ring iteration.
        """
        if not torch.distributed.is_available():
            pytest.skip("torch.distributed is not available.")

        world_size = 2
        cp_dict = {cp_type: world_size}
        master_port = _find_free_port()

        mp.spawn(
            _attention_backward_parity_worker,
            args=(world_size, master_port, cp_dict, attention_backend),
            nprocs=world_size,
            join=True,
        )

    @pytest.mark.parametrize(
        "attention_backend, cp_type",
        [
            ("native", "ulysses_degree"),
            pytest.param("_native_cudnn", "ulysses_degree", marks=requires_cudnn),
            pytest.param("_native_cudnn", "ring_degree", marks=requires_cudnn),
        ],
    )
    @pytest.mark.parametrize("mask_type", ["all_true", "padded", "additive"])
    def test_mask_backward_parity(self, attention_backend, cp_type, mask_type):
        world_size = 2
        if not torch.distributed.is_available():
            pytest.skip("torch.distributed is not available.")
        mp.spawn(
            _attention_backward_parity_worker,
            args=(world_size, _find_free_port(), {cp_type: world_size}, attention_backend, mask_type),
            nprocs=world_size,
            join=True,
        )


@is_attention
class TestAttentionModuleSetAttentionBackend:
    @pytest.mark.skipif(not is_kernels_available(), reason="`kernels` is not available.")
    def test_hub_kernel_is_loaded(self, monkeypatch):
        import kernels

        def fake_sageattn(*args, **kwargs):
            raise NotImplementedError

        fake_kernel = types.SimpleNamespace(__name__="fake_sage_attention", sageattn=fake_sageattn)
        monkeypatch.setattr(kernels, "get_kernel", lambda *args, **kwargs: fake_kernel)
        monkeypatch.setattr(attention_dispatch, "DIFFUSERS_TRUST_REMOTE_KERNELS", True)
        config = attention_dispatch._HUB_KERNELS_REGISTRY[AttentionBackendName.SAGE_HUB]
        monkeypatch.setattr(config, "kernel_fn", None)

        attn = FluxAttention(query_dim=8, heads=2, dim_head=4)
        attn.set_attention_backend("sage_hub")

        assert attn.processor._attention_backend == AttentionBackendName.SAGE_HUB
        assert config.kernel_fn is fake_sageattn

    def test_backend_requirements_are_checked(self, monkeypatch):
        attn = FluxAttention(query_dim=8, heads=2, dim_head=4)

        monkeypatch.setattr(attention_dispatch, "_CAN_USE_FLASH_ATTN", False)
        with pytest.raises(RuntimeError, match="Flash Attention backend 'flash' is not usable"):
            attn.set_attention_backend("flash")

        monkeypatch.setattr(attention_dispatch, "is_kernels_available", lambda: False)
        with pytest.raises(RuntimeError, match="Backend 'sage_hub' is not usable because the `kernels` package"):
            attn.set_attention_backend("sage_hub")

        assert attn.processor._attention_backend is None


@is_attention
class TestVarlenAttentionCompile:
    """Op-level tests for the varlen backends under `torch.compile` with dynamic shapes, model independent."""

    @pytest.mark.parametrize(
        "attention_backend",
        [
            pytest.param(
                "flash_varlen_hub",
                marks=pytest.mark.skipif(not is_kernels_available(), reason="`kernels` is not available."),
            ),
            pytest.param(
                "_flash_3_varlen_hub",
                marks=pytest.mark.skipif(not is_kernels_available(), reason="`kernels` is not available."),
            ),
        ],
    )
    @is_torch_compile
    @require_torch_accelerator
    def test_dynamic_shapes(self, attention_backend):
        def make_qkv(seq_len):
            torch.manual_seed(0)
            return tuple(torch.randn(2, seq_len, 4, 64, device=torch_device, dtype=torch.bfloat16) for _ in range(3))

        with contextlib.ExitStack() as stack, torch.no_grad():
            try:
                stack.enter_context(attention_backend_ctx(attention_backend))
                dispatch_attention_fn(*make_qkv(128))
            except Exception as e:
                pytest.skip(f"Skipping test for backend '{attention_backend}': {e}")

            torch.compiler.reset()
            compiled_attention = torch.compile(dispatch_attention_fn, dynamic=True, fullgraph=True)
            try:
                with (
                    torch._inductor.utils.fresh_inductor_cache(),
                    torch._dynamo.config.patch(error_on_recompile=True),
                ):
                    for seq_len in (128, 256, 256):
                        q, k, v = make_qkv(seq_len)
                        torch.testing.assert_close(
                            compiled_attention(q, k, v), dispatch_attention_fn(q, k, v), atol=1e-3, rtol=1e-3
                        )
            finally:
                torch.compiler.reset()


@is_attention
class TestAiterSageHubFallback:
    """`aiter_sage_hub` runs the gfx1201 kernel only on inputs it supports and falls back to native SDPA otherwise.

    The kernel is replaced by a stub, so this runs without a gfx1201 GPU or the Hub kernel.
    """

    @pytest.fixture
    def kernel_calls(self, monkeypatch):
        calls = []

        def fake_sageattn(q, k, v, tensor_layout, is_causal, sm_scale):
            calls.append(tensor_layout)
            return torch.zeros_like(q)

        config = _HUB_KERNELS_REGISTRY[AttentionBackendName.AITER_SAGE_HUB]
        monkeypatch.setattr(config, "kernel_fn", fake_sageattn)
        return calls

    @staticmethod
    def _run(query, key, value, **kwargs):
        backend_fn = _AttentionBackendRegistry._backends[AttentionBackendName.AITER_SAGE_HUB]
        return backend_fn(query, key, value, **kwargs)

    @staticmethod
    def _qkv(seq_q=16, seq_kv=16, head_dim=128, dtype=torch.bfloat16):
        q = torch.randn(1, seq_q, 2, head_dim, dtype=dtype)
        k = torch.randn(1, seq_kv, 2, head_dim, dtype=dtype)
        v = torch.randn(1, seq_kv, 2, head_dim, dtype=dtype)
        return q, k, v

    def test_supported_inputs_use_kernel(self, kernel_calls):
        self._run(*self._qkv())
        assert len(kernel_calls) == 1

    @pytest.mark.parametrize(
        "qkv_kwargs, call_kwargs",
        [
            ({"head_dim": 64}, {}),
            ({"dtype": torch.float32}, {}),
            ({"seq_kv": 8}, {}),
            ({}, {"is_causal": True}),
            ({}, {"attn_mask": torch.ones(16, 16, dtype=torch.bool)}),
        ],
        ids=["head_dim_64", "fp32", "cross_attention", "causal", "mask"],
    )
    def test_unsupported_inputs_fall_back_to_native(self, kernel_calls, qkv_kwargs, call_kwargs):
        query, key, value = self._qkv(**qkv_kwargs)
        out = self._run(query, key, value, **call_kwargs)
        ref = _AttentionBackendRegistry._backends[AttentionBackendName.NATIVE](query, key, value, **call_kwargs)
        assert kernel_calls == []
        assert torch.equal(out, ref)

    def test_ring_attention_raises(self, kernel_calls):
        config = ParallelConfig(context_parallel_config=ContextParallelConfig(ring_degree=2))
        with pytest.raises(NotImplementedError, match="ring_degree"):
            self._run(*self._qkv(), _parallel_config=config)


@is_attention
@pytest.mark.skipif(not _IS_GFX1201, reason="A gfx1201 GPU is required for the aiter_sage_hub kernel.")
@pytest.mark.skipif(not is_kernels_available(), reason="`kernels` is not available.")
class TestAiterSageHubKernel:
    def test_output_close_to_native(self):
        torch.manual_seed(0)
        query, key, value = (torch.randn(1, 1024, 4, 128, device=torch_device, dtype=torch.bfloat16) for _ in range(3))
        ref = dispatch_attention_fn(query, key, value, backend=AttentionBackendName.NATIVE)
        with attention_backend_ctx(AttentionBackendName.AITER_SAGE_HUB):
            out = dispatch_attention_fn(query, key, value)
        # The quantized kernel never matches SDPA exactly, so equality would mean the fallback ran.
        assert not torch.equal(out, ref)
        cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0)
        assert cos > 0.99


@is_attention
@require_torch_accelerator
@pytest.mark.skipif(not IS_ROCM_SYSTEM, reason="K/V are only copied before native SDPA on ROCm.")
class TestNativeAttentionRocmKVPacking:
    """On ROCm, the native backend copies strided K/V before SDPA once K+V reach the architecture's threshold."""

    @pytest.fixture
    def kv_contiguity(self, monkeypatch):
        seen = []
        sdpa = F.scaled_dot_product_attention

        def recording_sdpa(query, key, value, **kwargs):
            seen.append((key.is_contiguous(), value.is_contiguous()))
            return sdpa(query, key, value, **kwargs)

        monkeypatch.setattr(F, "scaled_dot_product_attention", recording_sdpa)
        return seen

    # K+V of the (1, 64, 2, 64) bf16 inputs below take 32 KiB.
    @pytest.mark.parametrize(
        "min_bytes, packed",
        [(32 * 1024, True), (32 * 1024 + 1, False), (None, False)],
        ids=["at_threshold", "below_threshold", "arch_not_listed"],
    )
    def test_kv_copied_only_from_threshold(self, monkeypatch, kv_contiguity, min_bytes, packed):
        torch.manual_seed(0)
        query, key, value = (torch.randn(1, 64, 2, 64, device=torch_device, dtype=torch.bfloat16) for _ in range(3))

        monkeypatch.setattr(attention_dispatch, "_rocm_sdpa_pack_kv_min_bytes", lambda device: min_bytes)
        out = dispatch_attention_fn(query, key, value, backend=AttentionBackendName.NATIVE)
        assert kv_contiguity == [(packed, packed)]

        monkeypatch.setattr(attention_dispatch, "_rocm_sdpa_pack_kv_min_bytes", lambda device: None)
        ref = dispatch_attention_fn(query, key, value, backend=AttentionBackendName.NATIVE)
        assert torch.equal(out, ref)
