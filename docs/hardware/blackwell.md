# NVIDIA Blackwell & GPU Clusters (`blackwell` / `cuda`)

Target starting hardware: **RTX PRO 6000 Blackwell** (96 GB GDDR7, SM 120 workstation Blackwell), scaling up to multi-node **H100 / H200 / B200 / GB200** clusters.

## Software Stack

```bash
uv sync --extra jax-cuda --extra dev
# Add PyTorch for vLLM/SGLang RL rollouts or PyTorch kernel comparison:
uv sync --extra jax-cuda --extra torch --extra dev
```

## Precision & Kernels

- **Default compute precision:** `bf16` with `fp32` master weights / optimizer states for early ablations.
- **Low-precision exploration (Blackwell-native):**
  - `fp8` (E4M3 activations/weights, E5M2 gradients) with delayed or blockwise scaling.
  - `nvfp4` (micro-scaled FP4) experiments isolated in `packages/kernels/cuda/` and `experiments/` before graduation.
- **Custom kernel entrypoints:**
  - **Triton (`packages/kernels/triton/`):** Fast iteration for fused RMSNorm, RoPE, SwiGLU, cross-entropy, and block-sparse attention; callable from both JAX (via Pallas/Triton backend) and PyTorch.
  - **CUDA / CUTLASS / CuTe (`packages/kernels/cuda/`):** Maximum Blackwell Tensor Core throughput, exposed to JAX via **JAX FFI** and to PyTorch via shared C++ bindings (`packages/kernels/CMakeLists.txt`).

## Multi-GPU Parallelism

- Single workstation card (e.g., 1x RTX PRO 6000 Blackwell, 96 GB): `MeshSpec(dp=1, fsdp=1, tp=1)`.
- Multi-GPU single node (4x/8x): `fsdp` across NVLink/PCIe + `tp` only when layer activations or weights exceed single-GPU memory.
- Multi-node: `dp`/`fsdp` across nodes, `tp`/`cp` intra-node; tune `NCCL` and XLA collective overlap flags in `infra/`.
