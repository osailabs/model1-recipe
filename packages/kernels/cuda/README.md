# CUDA / CUTLASS / CuTe Kernels

Native NVIDIA kernels targeting **Blackwell** (SM 100 / SM 120, e.g., RTX PRO 6000 Blackwell, B200) and Hopper (SM 90).

## Conventions
- Keep core math kernels framework-agnostic in C++/CUDA headers.
- Expose kernels to **JAX** via **JAX FFI** (`jax.ffi.register_ffi_target`) and to **PyTorch** via thin C++ bindings so both frontends share one verified implementation.
- Register Python wrappers with `@register_kernel(..., backend=Backend.CUDA, framework=...)`.
- Every kernel must pass `model1.kernels.parity.assert_parity` against `model1.kernels.reference`.
