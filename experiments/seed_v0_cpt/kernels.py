"""Fused Blackwell/CUDA Triton kernels & exact PyTorch references for `seed_v0_cpt`.

Re-exports the Layer-1 Blackwell Triton kernels from `model1.kernels.triton` (with exact
float32-accumulated PyTorch fallbacks) plus `chunked_linear_ce`, `fast_sdpa`, and
`grouped_expert_mm`.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from model1.kernels.triton import HAS_TRITON, grouped_gemm_triton
from model1.kernels.triton import block_attn_res_torch_ref as block_attn_res_ref
from model1.kernels.triton import block_attn_res_triton as block_attn_res
from model1.kernels.triton import (
    canon_dwconv1d_silu_add_torch_ref as canon_dwconv1d_silu_add_ref,
)
from model1.kernels.triton import canon_dwconv1d_silu_add_triton as canon_dwconv1d_silu_add
from model1.kernels.triton import (
    causal_dwconv1d_silu_add_torch_ref as causal_dwconv1d_silu_add_ref,
)
from model1.kernels.triton import causal_dwconv1d_silu_add_triton as causal_dwconv1d_silu_add
from model1.kernels.triton import (
    chunk_gated_delta_rule_torch_ref as chunk_gated_delta_rule_ref,
)
from model1.kernels.triton import chunk_gated_delta_rule_triton as chunk_gated_delta_rule
from model1.kernels.triton import (
    convnext1d_gated_norm_torch_ref as convnext1d_gated_norm_ref,
)
from model1.kernels.triton import convnext1d_gated_norm_triton as convnext1d_gated_norm
from model1.kernels.triton import cut_linear_ce_torch_ref as cut_linear_ce_ref
from model1.kernels.triton import cut_linear_ce_triton as cut_linear_ce
from model1.kernels.triton import engram_dot_gate_torch_ref as engram_dot_gate_ref
from model1.kernels.triton import engram_dot_gate_triton as engram_dot_gate
from model1.kernels.triton import engram_hash_triton as engram_hash
from model1.kernels.triton import fp8_linear_torch_ref as fp8_linear_ref
from model1.kernels.triton import fp8_linear_triton as fp8_linear
from model1.kernels.triton import moe_scatter_scale_add_torch_ref as moe_scatter_scale_add_ref
from model1.kernels.triton import moe_scatter_scale_add_triton as moe_scatter_scale_add
from model1.kernels.triton import pin4_ring_rmsnorm_torch_ref as pin4_ring_rmsnorm_ref
from model1.kernels.triton import pin4_ring_rmsnorm_triton as pin4_ring_rmsnorm
from model1.kernels.triton import polar_express_torch_ref as polar_express_ref
from model1.kernels.triton import polar_express_triton as polar_express
from model1.kernels.triton import quat_prefix_scan_torch_ref as quat_prefix_scan_ref
from model1.kernels.triton import quat_prefix_scan_triton as quat_prefix_scan
from model1.kernels.triton import quat_swiglu_packed_torch_ref as quat_swiglu_packed_ref
from model1.kernels.triton import quat_swiglu_packed_triton as quat_swiglu_packed
from model1.kernels.triton import ring_rmsnorm_torch_ref as ring_rmsnorm_ref
from model1.kernels.triton import ring_rmsnorm_triton as ring_rmsnorm
from model1.kernels.triton import rmsnorm_silu_mul_torch_ref as rmsnorm_silu_mul_ref
from model1.kernels.triton import rmsnorm_silu_mul_triton as rmsnorm_silu_mul
from model1.kernels.triton import rope_qk_interleaved_torch_ref as rope_qk_interleaved_ref
from model1.kernels.triton import rope_qk_interleaved_triton as rope_qk_interleaved
from model1.kernels.triton import sigreg_char_fn_torch_ref as sigreg_char_fn_ref
from model1.kernels.triton import sigreg_char_fn_triton as sigreg_char_fn
from model1.kernels.triton import spin4_rotate_heads_torch_ref as spin4_rotate_heads_ref
from model1.kernels.triton import spin4_rotate_heads_triton as spin4_rotate_heads
from model1.kernels.triton import spin_delta_rule_torch_ref as spin_delta_rule_ref
from model1.kernels.triton import spin_delta_rule_triton as spin_delta_rule
from model1.kernels.triton import swiglu_packed_torch_ref as swiglu_packed_ref
from model1.kernels.triton import swiglu_packed_triton as swiglu_packed
from model1.kernels.triton import symm_xxt_torch_ref as symm_xxt_ref
from model1.kernels.triton import symm_xxt_triton as symm_xxt

__all__ = [
    "HAS_TRITON",
    "block_attn_res",
    "block_attn_res_ref",
    "build_coarse_doc_block_mask",
    "build_doc_block_mask",
    "canon_dwconv1d_silu_add",
    "canon_dwconv1d_silu_add_ref",
    "causal_dwconv1d_silu_add",
    "causal_dwconv1d_silu_add_ref",
    "chunk_gated_delta_rule",
    "chunk_gated_delta_rule_ref",
    "chunked_linear_ce",
    "chunked_weighted_linear_ce",
    "convnext1d_gated_norm",
    "convnext1d_gated_norm_ref",
    "cut_linear_ce",
    "cut_linear_ce_ref",
    "engram_dot_gate",
    "engram_dot_gate_ref",
    "engram_hash",
    "fast_sdpa",
    "fp8_linear",
    "fp8_linear_ref",
    "grouped_expert_mm",
    "linear_op",
    "moe_scatter_scale_add",
    "moe_scatter_scale_add_ref",
    "pin4_ring_rmsnorm",
    "pin4_ring_rmsnorm_ref",
    "polar_express",
    "polar_express_ref",
    "quat_prefix_scan",
    "quat_prefix_scan_ref",
    "quat_swiglu_packed",
    "quat_swiglu_packed_ref",
    "ring_rmsnorm",
    "ring_rmsnorm_ref",
    "rmsnorm_silu_mul",
    "rmsnorm_silu_mul_ref",
    "rope_qk_interleaved",
    "rope_qk_interleaved_ref",
    "sigreg_char_fn",
    "sigreg_char_fn_ref",
    "spin4_rotate_heads",
    "spin4_rotate_heads_ref",
    "spin_delta_rule",
    "spin_delta_rule_ref",
    "swiglu_packed",
    "swiglu_packed_ref",
    "symm_xxt",
    "symm_xxt_ref",
]


def build_doc_block_mask(idx: torch.Tensor, eod_id: int) -> Any:
    """Build document-isolated causal FlexAttention BlockMask from EOD token positions."""
    from torch.nn.attention.flex_attention import create_block_mask

    b_sz, t_len = idx.shape
    eod_prev = F.pad((idx[:, :-1] == int(eod_id)).to(torch.int32), (1, 0), value=0)
    doc_ids = eod_prev.cumsum(dim=1)

    def _doc_causal_mask(b: Any, _h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return (q_idx >= kv_idx) & (doc_ids[b, q_idx] == doc_ids[b, kv_idx])

    return create_block_mask(
        _doc_causal_mask,
        B=b_sz,
        H=None,
        Q_LEN=t_len,
        KV_LEN=t_len,
        device=idx.device,
        _compile=idx.is_cuda,
    )


def build_coarse_doc_block_mask(idx: torch.Tensor, eod_id: int, stride: int) -> Any:
    """Build strictly causal coarse document BlockMask for 1D Hourglass Core (`M = ceil(T / stride)`).

    Matches `RingHourglassBridge`'s `C_bos` right-shift: coarse position `b = 0` holds the learned
    BOS state (attends only to itself), and coarse position `b >= 1` summarizes the active document
    at the end of token block `b - 1` (`t = b * stride - 1`).
    """
    from torch.nn.attention.flex_attention import create_block_mask

    p_stride = max(1, int(stride))
    b_sz, t_len = idx.shape
    eod_prev = F.pad((idx[:, :-1] == int(eod_id)).to(torch.int32), (1, 0), value=0)
    tok_doc_ids = eod_prev.cumsum(dim=1)
    pad = (p_stride - (t_len % p_stride)) % p_stride
    if pad > 0:
        tok_doc_ids = F.pad(tok_doc_ids, (0, pad), value=-2)
    m_len = tok_doc_ids.shape[1] // p_stride
    blk_end_doc = tok_doc_ids.view(b_sz, m_len, p_stride)[:, :, -1]
    bos_doc = torch.full((b_sz, 1), -1, device=idx.device, dtype=blk_end_doc.dtype)
    coarse_doc_ids = torch.cat((bos_doc, blk_end_doc[:, :-1]), dim=1)

    def _coarse_doc_causal_mask(b: Any, _h: Any, q_idx: Any, kv_idx: Any) -> Any:
        same_or_bos = (coarse_doc_ids[b, q_idx] == coarse_doc_ids[b, kv_idx]) | (kv_idx == 0)
        return (q_idx >= kv_idx) & same_or_bos

    return create_block_mask(
        _coarse_doc_causal_mask,
        B=b_sz,
        H=None,
        Q_LEN=m_len,
        KV_LEN=m_len,
        device=idx.device,
        _compile=idx.is_cuda,
    )


def fast_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool = True,
    block_mask: Any = None,
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Scaled dot-product attention with native GQA, Flash/cuDNN SDPA, and optional FlexAttention."""
    use_gqa = q.size(1) != k.size(1)
    if block_mask is not None:
        from torch.nn.attention.flex_attention import flex_attention

        return flex_attention(q, k, v, block_mask=block_mask, enable_gqa=use_gqa)
    return F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=attn_mask,
        is_causal=(is_causal and attn_mask is None),
        enable_gqa=use_gqa,
    )


class _ChunkedLinearCEFn(torch.autograd.Function):
    """Exact chunked Linear + Cross-Entropy saving >95% logits HBM on 64K+ vocabularies."""

    @staticmethod
    def forward(
        ctx,
        x_2d: torch.Tensor,
        weight: torch.Tensor,
        targets_1d: torch.Tensor,
        ignore_index: int,
        chunk_size: int,
    ) -> torch.Tensor:
        n_tok, _d_in = x_2d.shape
        y_l = targets_1d.long()
        valid_mask = y_l != ignore_index
        n_valid = valid_mask.sum()
        if int(n_valid.item()) == 0:
            ctx.empty = True
            ctx.save_for_backward(x_2d, weight)
            return torch.zeros((), device=x_2d.device, dtype=torch.float32)

        inv_n = 1.0 / n_valid.float()
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        w_comp = weight.to(x_2d.dtype)

        dx = torch.empty_like(x_2d) if need_dx else None
        dw = torch.zeros_like(weight, dtype=torch.float32) if need_dw else None
        loss_sum = torch.zeros((), device=x_2d.device, dtype=torch.float32)

        for start in range(0, n_tok, chunk_size):
            end = min(start + chunk_size, n_tok)
            xc = x_2d[start:end]
            yc = y_l[start:end]
            logits = F.linear(xc, w_comp).float()
            loss_sum = loss_sum + F.cross_entropy(
                logits, yc, ignore_index=ignore_index, reduction="sum"
            )
            if need_dx or need_dw:
                probs = F.softmax(logits, dim=-1)
                vc = yc != ignore_index
                safe_y = torch.where(vc, yc, torch.zeros_like(yc))
                probs[torch.arange(end - start, device=x_2d.device), safe_y] -= vc.float()
                dlogits = (probs * inv_n).to(xc.dtype)
                if dx is not None:
                    dx[start:end] = dlogits @ w_comp
                if dw is not None:
                    dw.add_(dlogits.t() @ xc)

        ctx.empty = False
        ctx.save_for_backward(
            dx if dx is not None else torch.empty(0, device=x_2d.device),
            dw.to(weight.dtype) if dw is not None else torch.empty(0, device=weight.device),
        )
        ctx.has_dx = dx is not None
        ctx.has_dw = dw is not None
        return loss_sum * inv_n

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.empty:
            x_2d, weight = ctx.saved_tensors
            return (
                torch.zeros_like(x_2d) if ctx.needs_input_grad[0] else None,
                torch.zeros_like(weight) if ctx.needs_input_grad[1] else None,
                None,
                None,
                None,
            )
        dx, dw = ctx.saved_tensors
        g = grad_out.to(dx.dtype if ctx.has_dx else dw.dtype)
        return (
            dx * g if ctx.has_dx else None,
            dw * g.to(dw.dtype) if ctx.has_dw else None,
            None,
            None,
            None,
        )


class _ChunkedWeightedLinearCEFn(torch.autograd.Function):
    """Exact per-token weighted Linear + Cross-Entropy without `[N, V]` HBM allocation.

    Computes `L = sum_i(v_i * w_i * nll_i) / max(1, sum_i(v_i))` with exact analytical gradients
    w.r.t. `x_2d`, `weight`, AND `token_weights_1d` (needed for Ouro per-token weighted-exit loss).
    """

    @staticmethod
    def forward(
        ctx,
        x_2d: torch.Tensor,
        weight: torch.Tensor,
        targets_1d: torch.Tensor,
        token_weights_1d: torch.Tensor,
        ignore_index: int,
        chunk_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_tok, _d_in = x_2d.shape
        y_l = targets_1d.long()
        tw_f = token_weights_1d.float()
        valid_mask = y_l != ignore_index
        n_valid = valid_mask.sum()
        if int(n_valid.item()) == 0:
            ctx.empty = True
            ctx.save_for_backward(x_2d, weight, tw_f)
            return (
                torch.zeros((), device=x_2d.device, dtype=torch.float32),
                torch.zeros((n_tok,), device=x_2d.device, dtype=torch.float32),
            )

        inv_n = 1.0 / n_valid.float()
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        need_dtw = ctx.needs_input_grad[3]
        w_comp = weight.to(x_2d.dtype)

        dx = torch.empty_like(x_2d) if need_dx else None
        dw = torch.zeros_like(weight, dtype=torch.float32) if need_dw else None
        per_tok_nll = torch.zeros((n_tok,), device=x_2d.device, dtype=torch.float32)
        loss_sum = torch.zeros((), device=x_2d.device, dtype=torch.float32)

        for start in range(0, n_tok, chunk_size):
            end = min(start + chunk_size, n_tok)
            xc = x_2d[start:end]
            yc = y_l[start:end]
            twc = tw_f[start:end]
            logits = F.linear(xc, w_comp).float()
            nll_c = F.cross_entropy(logits, yc, ignore_index=ignore_index, reduction="none")
            vc = yc != ignore_index
            nll_c = torch.where(vc, nll_c, torch.zeros_like(nll_c))
            per_tok_nll[start:end] = nll_c
            loss_sum = loss_sum + (nll_c * twc).sum()

            if need_dx or need_dw:
                probs = F.softmax(logits, dim=-1)
                safe_y = torch.where(vc, yc, torch.zeros_like(yc))
                probs[torch.arange(end - start, device=x_2d.device), safe_y] -= vc.float()
                scale_c = (torch.where(vc, twc, torch.zeros_like(twc)) * inv_n).unsqueeze(-1)
                dlogits = (probs * scale_c).to(xc.dtype)
                if dx is not None:
                    dx[start:end] = dlogits @ w_comp
                if dw is not None:
                    dw.add_(dlogits.t() @ xc)

        dtw = (per_tok_nll * inv_n) if need_dtw else None
        ctx.empty = False
        ctx.mark_non_differentiable(per_tok_nll)
        ctx.save_for_backward(
            dx if dx is not None else torch.empty(0, device=x_2d.device),
            dw.to(weight.dtype) if dw is not None else torch.empty(0, device=weight.device),
            dtw.to(token_weights_1d.dtype)
            if dtw is not None
            else torch.empty(0, device=x_2d.device),
        )
        ctx.has_dx = dx is not None
        ctx.has_dw = dw is not None
        ctx.has_dtw = dtw is not None
        return loss_sum * inv_n, per_tok_nll

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor, _grad_nll: Any):
        if ctx.empty:
            x_2d, weight, tw_f = ctx.saved_tensors
            return (
                torch.zeros_like(x_2d) if ctx.needs_input_grad[0] else None,
                torch.zeros_like(weight) if ctx.needs_input_grad[1] else None,
                None,
                torch.zeros_like(tw_f) if ctx.needs_input_grad[3] else None,
                None,
                None,
            )
        dx, dw, dtw = ctx.saved_tensors
        g_f = grad_out.float()
        return (
            (dx * g_f.to(dx.dtype)) if ctx.has_dx else None,
            (dw * g_f.to(dw.dtype)) if ctx.has_dw else None,
            None,
            (dtw * g_f.to(dtw.dtype)) if ctx.has_dtw else None,
            None,
            None,
        )


def chunked_weighted_linear_ce(
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    token_weights: torch.Tensor,
    *,
    ignore_index: int = -100,
    chunk_size: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Memory-efficient exact per-token weighted Linear + CE returning `(loss, per_tok_nll)`."""
    orig_shape = targets.shape
    loss, nll_1d = _ChunkedWeightedLinearCEFn.apply(
        x.reshape(-1, x.shape[-1]),
        weight,
        targets.reshape(-1),
        token_weights.reshape(-1),
        int(ignore_index),
        int(chunk_size),
    )
    return loss, nll_1d.reshape(orig_shape)


def chunked_linear_ce(
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = -100,
    chunk_size: int = 2048,
    use_fp8: bool = False,
    select_min_nll: float = 0.0,
    select_max_nll: float = 0.0,
    select_easy_keep: float = 1.0,
) -> torch.Tensor:
    """Memory-efficient exact Linear + Cross-Entropy (`[N, D] x [V, D] -> scalar`).

    Dispatches to zero-HBM Blackwell Triton Cut Cross-Entropy (`cut_linear_ce`) on CUDA
    BF16/FP16 when `V >= 1024`, falling back to chunked PyTorch on CPU/FP32 or tiny vocabs.
    """
    x_2d = x.reshape(-1, x.shape[-1])
    y_1d = targets.reshape(-1)
    use_select = (select_min_nll > 0.0) or (select_max_nll > 0.0)
    if (
        HAS_TRITON
        and x_2d.is_cuda
        and weight.is_cuda
        and y_1d.is_cuda
        and x_2d.dtype in (torch.bfloat16, torch.float16)
        and x_2d.shape[-1] >= 16
        and weight.shape[0] >= 1024
    ):
        return cut_linear_ce(
            x_2d,
            weight,
            y_1d,
            ignore_index=ignore_index,
            use_fp8=use_fp8,
            select_min_nll=select_min_nll,
            select_max_nll=select_max_nll,
            select_easy_keep=select_easy_keep,
        )
    if use_select:
        return cut_linear_ce_ref(
            x_2d,
            weight,
            y_1d,
            ignore_index=ignore_index,
            select_min_nll=select_min_nll,
            select_max_nll=select_max_nll,
            select_easy_keep=select_easy_keep,
        )
    if x_2d.shape[0] <= chunk_size and weight.shape[0] < 8192:
        logits = F.linear(x_2d, weight.to(x_2d.dtype)).float()
        return F.cross_entropy(logits, y_1d.long(), ignore_index=ignore_index)
    return _ChunkedLinearCEFn.apply(x_2d, weight, y_1d, int(ignore_index), int(chunk_size))


def linear_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    use_fp8: bool = False,
) -> torch.Tensor:
    """Linear projection dispatching to Blackwell rowwise FP8 (`fp8_linear`) when enabled."""
    if use_fp8:
        return fp8_linear(x, weight, bias=bias)
    return F.linear(x, weight, bias)


def grouped_expert_mm(
    x_sorted: torch.Tensor,
    weights: torch.Tensor,
    offs: torch.Tensor,
    *,
    use_fp8: bool = False,
) -> torch.Tensor:
    """Grouped GEMM for sorted MoE tokens (`x_sorted [M, K]`, `weights [E, K, N]`, `offs [E]`).

    Dispatches to the zero-host-sync persistent Blackwell Triton Grouped GEMM (`grouped_gemm_triton`)
    on CUDA BF16/FP16 (with optional in-register `1x64` blockwise FP8 Tensor Cores, 100% CUDA-Graph
    & `torch.compile(mode="reduce-overhead")` safe), falling back to clean per-expert slices on CPU/FP32.
    """
    if (
        HAS_TRITON
        and x_sorted.is_cuda
        and x_sorted.dtype in (torch.bfloat16, torch.float16)
        and x_sorted.shape[0] > 0
        and x_sorted.shape[-1] >= 16
        and weights.shape[-1] >= 16
    ):
        return grouped_gemm_triton(x_sorted, weights, offs, use_fp8=use_fp8)

    n_experts = weights.shape[0]
    out = torch.empty(
        (x_sorted.shape[0], weights.shape[2]), device=x_sorted.device, dtype=x_sorted.dtype
    )
    offs_list = [0, *offs.detach().cpu().tolist()]
    for e in range(n_experts):
        s, e_idx = offs_list[e], offs_list[e + 1]
        if e_idx > s:
            out[s:e_idx] = x_sorted[s:e_idx] @ weights[e]
    return out
