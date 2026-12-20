"""Pure mathematical reference implementations (golden source of truth for all backends)."""

from model1.kernels.reference.ops import (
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

__all__ = [
    "apply_rope_ref",
    "block_attn_res_ref",
    "causal_sdpa_ref",
    "fp8_linear_ref",
    "grouped_gemm_ref",
    "interleaved_rope_ref",
    "linear_cross_entropy_ref",
    "pin4_ring_rms_norm_ref",
    "polar_express_ref",
    "quat_swiglu_ref",
    "ring_rms_norm_ref",
    "rms_norm_ref",
    "sigreg_char_fn_ref",
    "swiglu_ref",
    "symm_xxt_ref",
]
