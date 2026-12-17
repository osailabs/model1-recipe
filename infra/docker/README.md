# Dockerfiles

Add hardware-specific container recipes here as environments stabilize:
- `Dockerfile.blackwell-jax` (NVIDIA CUDA + JAX + CUTLASS/Triton + optional PyTorch/vLLM)
- `Dockerfile.tpu-jax` (Google TPU VM runtime + JAX/Pallas)
- `Dockerfile.tenstorrent` (Tenstorrent Blackhole TT-XLA / TT-Metalium SDK)
