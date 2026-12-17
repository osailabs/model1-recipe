# Pallas Kernels (Google TPU & GPU)

JAX **Pallas** kernels (Mosaic TPU & Mosaic GPU / Triton) — e.g., FlashAttention / SplashAttention, ring attention for long-context midtrain, MoE grouped matmuls, and fused cross-entropy.

- Register via `@register_kernel(..., backend=Backend.TPU, framework=Framework.JAX)` (or `Backend.CUDA` for GPU Pallas).
- Validate on TPU VMs and CPU interpret mode (`interpret=True`) against `model1.kernels.reference`.
