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
from model1.kernels.triton.convnext1d import (
    convnext1d_gated_norm_torch_ref,
    convnext1d_gated_norm_triton,
)
from model1.kernels.triton.cut_cross_entropy import (
    cut_linear_ce_torch_ref,
    cut_linear_ce_triton,
)
from model1.kernels.triton.engram import (
    canon_dwconv1d_silu_add_torch_ref,
    canon_dwconv1d_silu_add_triton,
    causal_dwconv1d_silu_add_torch_ref,
    causal_dwconv1d_silu_add_triton,
    engram_dot_gate_torch_ref,
    engram_dot_gate_triton,
    engram_hash_triton,
)
from model1.kernels.triton.flash_rpb_sink import (
    flash_rpb_sink_torch_ref,
    flash_rpb_sink_triton,
)
from model1.kernels.triton.fp8_linear import (
    fp8_linear_hybrid_dw_triton,
    fp8_linear_pair_triton,
    fp8_linear_qkvg_triton,
    fp8_linear_torch_ref,
    fp8_linear_triton,
    quantize_weight_fp8_cat_pair,
    quantize_weight_fp8_pair,
)
from model1.kernels.triton.grouped_gemm import (
    grouped_gemm_gather_triton,
    grouped_gemm_torch_ref,
    grouped_gemm_triton,
    quantize_moe_weight_fp8_pair,
)
from model1.kernels.triton.grouped_gemm_nvfp4 import (
    grouped_gemm_nvfp4_gather_triton,
    grouped_gemm_nvfp4_swiglu_down_triton,
    quantize_moe_weight_nvfp4_2d_pair,
)
from model1.kernels.triton.moe import (
    moe_scatter_scale_add_torch_ref,
    moe_scatter_scale_add_triton,
    moe_topk_unpermute_torch_ref,
    moe_topk_unpermute_triton,
)
from model1.kernels.triton.multi_query_bar import (
    multi_query_block_attn_res_torch_ref,
    multi_query_block_attn_res_triton,
)
from model1.kernels.triton.muon import (
    polar_express_schedule,
    polar_express_torch_ref,
    polar_express_triton,
    symm_poly_gram_triton,
    symm_xxt_torch_ref,
    symm_xxt_triton,
)
from model1.kernels.triton.nvfp4_linear import (
    has_blackwell_nvfp4,
    nvfp4_linear_pair_triton,
    nvfp4_linear_qkvg_triton,
    nvfp4_linear_torch_ref,
    nvfp4_linear_triton,
    quantize_weight_nvfp4_2d_cat_pair,
    quantize_weight_nvfp4_2d_pair,
)
from model1.kernels.triton.ring_rmsnorm import (
    pin4_ring_rmsnorm_torch_ref,
    pin4_ring_rmsnorm_triton,
    ring_rmsnorm_torch_ref,
    ring_rmsnorm_triton,
)
from model1.kernels.triton.rope import (
    interleaved_rope_torch_ref,
    rope_qk_interleaved_torch_ref,
    rope_qk_interleaved_triton,
)
from model1.kernels.triton.short_conv import (
    short_conv_4tap_torch_ref,
    short_conv_4tap_triton,
)
from model1.kernels.triton.sigreg import (
    sigreg_char_fn_torch_ref,
    sigreg_char_fn_triton,
)
from model1.kernels.triton.softcap_lse import (
    fused_softcap_lse_gather_torch_ref,
    fused_softcap_lse_gather_triton,
)
from model1.kernels.triton.spin4 import (
    spin4_rotate_heads_torch_ref,
    spin4_rotate_heads_triton,
)
from model1.kernels.triton.spin_delta import (
    chunk_gated_delta_rule_torch_ref,
    chunk_gated_delta_rule_triton,
    quat_prefix_scan_torch_ref,
    quat_prefix_scan_triton,
    spin_delta_rule_torch_ref,
    spin_delta_rule_triton,
)

__all__ = [
    "HAS_TORCH",
    "HAS_TRITON",
    "block_attn_res_torch_ref",
    "block_attn_res_triton",
    "canon_dwconv1d_silu_add_torch_ref",
    "canon_dwconv1d_silu_add_triton",
    "causal_dwconv1d_silu_add_torch_ref",
    "causal_dwconv1d_silu_add_triton",
    "chunk_gated_delta_rule_torch_ref",
    "chunk_gated_delta_rule_triton",
    "convnext1d_gated_norm_torch_ref",
    "convnext1d_gated_norm_triton",
    "cut_linear_ce_torch_ref",
    "cut_linear_ce_triton",
    "engram_dot_gate_torch_ref",
    "engram_dot_gate_triton",
    "engram_hash_triton",
    "flash_rpb_sink_torch_ref",
    "flash_rpb_sink_triton",
    "fp8_linear_hybrid_dw_triton",
    "fp8_linear_pair_triton",
    "fp8_linear_qkvg_triton",
    "fp8_linear_torch_ref",
    "fp8_linear_triton",
    "fused_softcap_lse_gather_torch_ref",
    "fused_softcap_lse_gather_triton",
    "get_num_sms",
    "grouped_gemm_gather_triton",
    "grouped_gemm_nvfp4_gather_triton",
    "grouped_gemm_nvfp4_swiglu_down_triton",
    "grouped_gemm_torch_ref",
    "grouped_gemm_triton",
    "has_blackwell_nvfp4",
    "interleaved_rope_torch_ref",
    "moe_scatter_scale_add_torch_ref",
    "moe_scatter_scale_add_triton",
    "moe_topk_unpermute_torch_ref",
    "moe_topk_unpermute_triton",
    "multi_query_block_attn_res_torch_ref",
    "multi_query_block_attn_res_triton",
    "nvfp4_linear_pair_triton",
    "nvfp4_linear_qkvg_triton",
    "nvfp4_linear_torch_ref",
    "nvfp4_linear_triton",
    "pin4_ring_rmsnorm_torch_ref",
    "pin4_ring_rmsnorm_triton",
    "polar_express_schedule",
    "polar_express_torch_ref",
    "polar_express_triton",
    "quantize_moe_weight_fp8_pair",
    "quantize_moe_weight_nvfp4_2d_pair",
    "quantize_weight_fp8_cat_pair",
    "quantize_weight_fp8_pair",
    "quantize_weight_nvfp4_2d_cat_pair",
    "quantize_weight_nvfp4_2d_pair",
    "quat_prefix_scan_torch_ref",
    "quat_prefix_scan_triton",
    "quat_swiglu_packed_torch_ref",
    "quat_swiglu_packed_triton",
    "ring_rmsnorm_torch_ref",
    "ring_rmsnorm_triton",
    "rmsnorm_silu_mul_torch_ref",
    "rmsnorm_silu_mul_triton",
    "rope_qk_interleaved_torch_ref",
    "rope_qk_interleaved_triton",
    "short_conv_4tap_torch_ref",
    "short_conv_4tap_triton",
    "sigreg_char_fn_torch_ref",
    "sigreg_char_fn_triton",
    "spin4_rotate_heads_torch_ref",
    "spin4_rotate_heads_triton",
    "spin_delta_rule_torch_ref",
    "spin_delta_rule_triton",
    "swiglu_packed_torch_ref",
    "swiglu_packed_triton",
    "symm_poly_gram_triton",
    "symm_xxt_torch_ref",
    "symm_xxt_triton",
]
