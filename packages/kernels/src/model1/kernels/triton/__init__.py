"""Blackwell/CUDA Triton kernels registered with `model1.kernels` (lazy, CPU-safe)."""

from model1.kernels.triton._utils import HAS_TORCH, HAS_TRITON, get_num_sms
from model1.kernels.triton.activations import (
    quat_swiglu_packed_torch_ref,
    quat_swiglu_packed_triton,
    rmsnorm_silu_mul_torch_ref,
    rmsnorm_silu_mul_triton,
    swiglu_packed_torch_ref,
    swiglu_packed_triton,
)
from model1.kernels.triton.block_attn_res import (
    block_attn_res_torch_ref,
    block_attn_res_triton,
)
from model1.kernels.triton.cut_cross_entropy import (
    cut_linear_ce_torch_ref,
    cut_linear_ce_triton,
)
from model1.kernels.triton.ring_rmsnorm import ring_rmsnorm_torch_ref, ring_rmsnorm_triton

__all__ = [
    "HAS_TORCH",
    "HAS_TRITON",
    "block_attn_res_torch_ref",
    "block_attn_res_triton",
    "cut_linear_ce_torch_ref",
    "cut_linear_ce_triton",
    "get_num_sms",
    "quat_swiglu_packed_torch_ref",
    "quat_swiglu_packed_triton",
    "ring_rmsnorm_torch_ref",
    "ring_rmsnorm_triton",
    "rmsnorm_silu_mul_torch_ref",
    "rmsnorm_silu_mul_triton",
    "swiglu_packed_torch_ref",
    "swiglu_packed_triton",
]
