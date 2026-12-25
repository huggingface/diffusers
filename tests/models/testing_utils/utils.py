import torch

from diffusers.models.attention_dispatch import AttentionBackendName, _AttentionBackendRegistry


_BF16_REQUIRED_BACKENDS = {
    AttentionBackendName._NATIVE_CUDNN,
    AttentionBackendName.FLASH_HUB,
    AttentionBackendName.FLASH_VARLEN_HUB,
    AttentionBackendName._FLASH_3_HUB,
    AttentionBackendName._FLASH_3_VARLEN_HUB,
    # Sage attention quantizes QK to INT8 and PV to FP8/FP16, so it only accepts
    # fp16/bf16 inputs and rejects the fp32 the test models default to.
    AttentionBackendName.SAGE_HUB,
    AttentionBackendName.SAGE_BLACKWELL_HUB,
    # Sol-Attn's CUDA kernel takes fp32 on SM75 and SM80 only.
    AttentionBackendName.COMFY_KITCHEN_SOL,
}


def _maybe_cast_to_bf16(backend, model, inputs_dict):
    """
    Cast model and floating-point inputs to bfloat16 when the backend requires it.

    Pass `backend=None` for a model that runs on the active backend (`DIFFUSERS_ATTN_BACKEND`).
    """
    if not backend:
        backend, _ = _AttentionBackendRegistry.get_active_backend()
    if backend not in _BF16_REQUIRED_BACKENDS:
        return model, inputs_dict
    # Same split as `from_pretrained(torch_dtype=torch.bfloat16)`: `_keep_in_fp32_modules` stay in float32.
    keep_in_fp32_modules = getattr(model, "_keep_in_fp32_modules", None) or []
    for name, tensor in [*model.named_parameters(), *model.named_buffers()]:
        if tensor.is_floating_point() and not any(m in name.split(".") for m in keep_in_fp32_modules):
            tensor.data = tensor.data.to(torch.bfloat16)
    inputs_dict = {
        k: v.to(dtype=torch.bfloat16) if isinstance(v, torch.Tensor) and v.is_floating_point() else v
        for k, v in inputs_dict.items()
    }
    return model, inputs_dict


def run_nondeterministic(fn):
    """
    Run `fn` with `enable_full_determinism`'s deterministic-algorithm requirement lifted, restoring the previous
    setting afterwards.

    Several models reach a backward kernel that has no deterministic CUDA implementation (reflection/replication
    padding, average pooling), which makes every test doing a backward pass raise under
    `torch.use_deterministic_algorithms(True)`. Wrap those tests instead of relaxing determinism for the whole module,
    and name the offending op at the call site.
    """
    was_enabled = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(False)
    try:
        return fn()
    finally:
        torch.use_deterministic_algorithms(was_enabled)
