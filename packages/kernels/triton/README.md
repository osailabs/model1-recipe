# Triton Kernels

Triton kernels for rapid fused-op iteration on NVIDIA (and ROCm) GPUs — e.g., fused RMSNorm+residual, RoPE, SwiGLU, chunked cross-entropy, and block-sparse attention.

- Usable from **JAX** (via Pallas/Triton backend or `jax_triton`) and **PyTorch** directly.
- Register wrappers via `@register_kernel(..., backend=Backend.CUDA, ...)`.
- Validate against `model1.kernels.reference` via `model1.kernels.parity.assert_parity`.
