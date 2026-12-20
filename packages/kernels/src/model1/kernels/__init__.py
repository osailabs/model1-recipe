"""Layer 1 kernel dispatch, reference implementations, and numerical parity harness."""

from model1.kernels.parity import ParityResult, assert_parity, check_parity
from model1.kernels.reference import (
    apply_rope_ref,
    block_attn_res_ref,
    causal_sdpa_ref,
    fp8_linear_ref,
    grouped_gemm_ref,
    interleaved_rope_ref,
    linear_cross_entropy_ref,
    pin4_ring_rms_norm_ref,
    polar_express_ref,
    quat_swiglu_ref,
    ring_rms_norm_ref,
    rms_norm_ref,
    sigreg_char_fn_ref,
    swiglu_ref,
    symm_xxt_ref,
)
from model1.kernels.registry import (
    GLOBAL_KERNEL_REGISTRY,
    KernelRegistry,
    KernelSpec,
    dispatch_kernel,
    register_kernel,
)

__all__ = [
    "GLOBAL_KERNEL_REGISTRY",
    "KernelRegistry",
    "KernelSpec",
    "ParityResult",
    "apply_rope_ref",
    "assert_parity",
    "block_attn_res_ref",
    "causal_sdpa_ref",
    "check_parity",
    "dispatch_kernel",
    "fp8_linear_ref",
    "grouped_gemm_ref",
    "interleaved_rope_ref",
    "linear_cross_entropy_ref",
    "pin4_ring_rms_norm_ref",
    "polar_express_ref",
    "quat_swiglu_ref",
    "register_kernel",
    "ring_rms_norm_ref",
    "rms_norm_ref",
    "sigreg_char_fn_ref",
    "swiglu_ref",
    "symm_xxt_ref",
]
