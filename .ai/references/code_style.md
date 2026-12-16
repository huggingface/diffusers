# Coding style and copied code

Shared reference for how diffusers code should read, and for the `# Copied from` mechanism.

## Coding style

Strive to write code as simple and explicit as possible.

- Prefer inlining small helper/utility functions over factoring them out — a reader should be able to follow the full flow without jumping between functions. If a private helper has only one caller, inlining it at the call site is usually the cleaner choice.
- No defensive code, unused code paths, or legacy stubs — do not add fallback paths, safety checks, or configuration options "just in case"; do not carry unused method parameters "for API consistency", backwards-compatibility aliases for names that never shipped, or deprecation shims for code that was never released. When porting from a research repo, delete training-time code paths, experimental flags, and ablation branches entirely — only keep the inference path you are actually integrating.
- Do not guess user intent and silently correct behavior. Make the expected inputs clear in the docstring, and raise a concise error for unsupported cases rather than adding complex fallback logic.

## Device handling

- **Hardcoded placement.** `.to("cuda")`, `device="cuda"`, and `f"cuda:{local_rank}"` assume CUDA and can conflict
  with the chosen device. Use the input tensor's `device` for tensors that interact with it. Use `self._execution_device`
  in inference pipelines and `components._execution_device` in modular blocks so placement works with offloading.
  Keep the device index when placing tensors or assigning ranks. Standalone scripts can use `get_device()` from
  `diffusers.utils.torch_utils` when the user leaves the device unspecified.
- **CUDA-only autocast.** `torch.amp.autocast("cuda", enabled=False)` leaves autocast on other backends untouched.
  Pass the input tensor's device type, for example `torch.amp.autocast(hidden_states.device.type, enabled=False)`.
- **Direct CUDA calls in shared code.** `torch.cuda.empty_cache()`, `torch.cuda.manual_seed(seed)`, and
  `torch.cuda.max_memory_allocated()` operate on the CUDA backend. Use `empty_device_cache(device.type)` for cache
  cleanup and `TorchDeviceBackend(device)` for seeding or memory statistics. Both are in `diffusers.utils.torch_utils`.
  `empty_device_cache()` can detect the backend when the execution device is unknown.
- **CUDA checks used as accelerator checks.** `torch.cuda.is_available()` and `torch.cuda.device_count()` miss other
  accelerators. Use `torch.accelerator.is_available()` and `torch.accelerator.device_count()` for host queries. Use
  `torch.get_device_module(device.type)` when an operation needs the specific device module and has no shared helper.
  Reserve CUDA-specific checks for features that require CUDA, such as a CUDA-only kernel or NCCL.

## Copied code

- Many classes are kept in sync with a source via a `# Copied from ...` header comment
- Do not edit a `# Copied from` block directly — run `make fix-copies` to propagate changes from the source
- Remove the header to intentionally break the link
