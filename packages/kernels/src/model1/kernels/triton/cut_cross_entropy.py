"""Blackwell Triton Cut Cross-Entropy (`cut_linear_ce`) with zero `[N, V]` HBM materialization.

Computes exact Linear + Cross-Entropy loss and `(dX, dW)` gradients for large vocabularies
(`V = 65,536+`) entirely in SRAM/registers without ever materializing `[N, V]` logits or
probabilities in HBM:
  - Forward: register-hoisted (`D <= 256`) and tiled-K (`D > 256`) Tensor Core GEMM + online
    base-2 logsumexp (`MUFU.EX2`), storing only `lse [N]` (256 KB for 64K tokens vs >17 GB
    of chunked logits/softmax traffic).
  - Backward: split zero-atomic Tensor Core kernels for `dX` and `dW` recomputing logits in
    SRAM, with exact sparse-tile skipping (`max(z - lse) <= -20.0` -> `p < 2.1e-9`, strictly
    below FP16/BF16 ULP) and FP32 final scaling (`grad_out / n_valid`) with zero host syncs.
  - Optional `use_fp8=True`: leverages Blackwell `sm_120` native `float8_e4m3fn` Tensor Cores
    (~516 TFLOPS vs ~260 TFLOPS BF16) with exact BF16/FP32 target-logit accumulation.
"""

from __future__ import annotations

from typing import Any

from model1.common.backend import Backend, Framework
from model1.kernels.registry import register_kernel
from model1.kernels.triton._utils import HAS_TORCH, HAS_TRITON, tl, torch, triton

_FP8_E4M3_MAX = 448.0


def cut_linear_ce_torch_ref(
    x: Any,
    weight: Any,
    targets: Any,
    *,
    ignore_index: int = -100,
    select_min_nll: float = 0.0,
    select_max_nll: float = 0.0,
    select_easy_keep: float = 1.0,
) -> Any:
    """Exact float32-accumulated PyTorch reference for Linear + Cross-Entropy (with optional selective token masking)."""
    x_2d = x.reshape(-1, x.shape[-1])
    y_1d = targets.reshape(-1).long()
    logits = torch.nn.functional.linear(x_2d.float(), weight.float())
    tok_loss = torch.nn.functional.cross_entropy(
        logits, y_1d, ignore_index=ignore_index, reduction="none"
    )
    valid = y_1d != ignore_index
    if select_min_nll > 0.0 or select_max_nll > 0.0:
        tl_det = tok_loss.detach()
        keep = valid
        if select_min_nll > 0.0:
            is_easy = tl_det < float(select_min_nll)
            if select_easy_keep <= 0.0:
                keep = keep & (~is_easy)
            elif select_easy_keep < 1.0:
                keep_easy = torch.rand_like(tl_det) < float(select_easy_keep)
                keep = keep & ((~is_easy) | keep_easy)
        if select_max_nll > 0.0:
            keep = keep & (tl_det <= float(select_max_nll))
        # Fall back cleanly to all valid tokens if every token was filtered out
        n_kept = keep.sum()
        keep = torch.where(n_kept > 0, keep, valid)
    else:
        keep = valid
    n_keep = keep.sum().float()
    loss_sum = torch.where(keep, tok_loss, torch.zeros_like(tok_loss)).sum()
    return torch.where(n_keep > 0, loss_sum / n_keep.clamp_min(1.0), torch.zeros_like(loss_sum))


if HAS_TRITON:
    _LOG2E = tl.constexpr(1.4426950408889634)
    _LN2 = tl.constexpr(0.6931471805599453)
    _SKIP_THRESH = tl.constexpr(-20.0)

    # -------------------------------------------------------------------------
    # Fast Register-Hoisted Path (D <= 256, loads X/W row tile ONCE per CTA)
    # -------------------------------------------------------------------------

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 128}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 128}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 128}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 128}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 128}, num_warps=8, num_stages=3),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=3),
        ],
        key=["N_BUCKET", "V_BUCKET", "D", "IS_FP8"],
    )
    @triton.jit
    def _cce_fwd_lse_hoisted_kernel(
        x_ptr,
        w_ptr,
        logit_scale_ptr,
        lse_ptr,
        stride_xm,
        stride_wv,
        N,
        V,
        D: tl.constexpr,
        D_PAD: tl.constexpr,
        N_BUCKET: tl.constexpr,
        V_BUCKET: tl.constexpr,
        IS_FP8: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = rm < N
        rm64 = rm.to(tl.int64)
        rd = tl.arange(0, D_PAD)
        d_mask = rd < D

        x_full = tl.load(
            x_ptr + rm64[:, None] * stride_xm + rd[None, :],
            mask=m_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        scale_log2 = tl.load(logit_scale_ptr) * _LOG2E if IS_FP8 else _LOG2E

        for v0 in range(0, V, BLOCK_N):
            rv = v0 + tl.arange(0, BLOCK_N)
            v_mask = rv < V
            rv64 = rv.to(tl.int64)
            w_full = tl.load(
                w_ptr + rv64[:, None] * stride_wv + rd[None, :],
                mask=v_mask[:, None] & d_mask[None, :],
                other=0.0,
            )
            z = tl.dot(x_full, tl.trans(w_full))
            z_log2 = tl.where(v_mask[None, :], z * scale_log2, -float("inf"))
            m_ij = tl.max(z_log2, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(z_log2 - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

        lse = (m_i + tl.log2(l_i)) * _LN2
        tl.store(lse_ptr + rm64, lse, mask=m_mask)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 128}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 128}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 128}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 128}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 128}, num_warps=8, num_stages=3),
        ],
        key=["N_BUCKET", "V_BUCKET", "D", "IS_FP8"],
    )
    @triton.jit
    def _cce_bwd_dx_hoisted_kernel(
        x_ptr,
        w_ptr,
        w_orig_ptr,
        y_ptr,
        lse_ptr,
        g_scale_ptr,
        logit_scale_ptr,
        w_scale_ptr,
        dx_ptr,
        stride_xm,
        stride_wv,
        stride_wov,
        stride_dxm,
        N,
        V,
        D: tl.constexpr,
        D_PAD: tl.constexpr,
        ignore_index,
        N_BUCKET: tl.constexpr,
        V_BUCKET: tl.constexpr,
        IS_FP8: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = rm < N
        rm64 = rm.to(tl.int64)
        rd = tl.arange(0, D_PAD)
        d_mask = rd < D

        y = tl.load(y_ptr + rm64, mask=m_mask, other=ignore_index)
        valid = m_mask & (y != ignore_index)
        safe_y = tl.where(valid, y, 0).to(tl.int64)
        lse = tl.load(lse_ptr + rm64, mask=valid, other=0.0)
        g_scale = tl.load(g_scale_ptr)
        logit_scale = tl.load(logit_scale_ptr) if IS_FP8 else 1.0
        w_scale = tl.load(w_scale_ptr) if IS_FP8 else 1.0

        x_full = tl.load(
            x_ptr + rm64[:, None] * stride_xm + rd[None, :],
            mask=m_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        acc_dx = tl.zeros([BLOCK_M, D_PAD], dtype=tl.float32)

        for v0 in range(0, V, BLOCK_N):
            rv = v0 + tl.arange(0, BLOCK_N)
            v_mask = rv < V
            rv64 = rv.to(tl.int64)
            w_full = tl.load(
                w_ptr + rv64[:, None] * stride_wv + rd[None, :],
                mask=v_mask[:, None] & d_mask[None, :],
                other=0.0,
            )
            z = tl.dot(x_full, tl.trans(w_full))
            if IS_FP8:
                z = z * logit_scale
            diff = tl.where(valid[:, None] & v_mask[None, :], z - lse[:, None], -1.0e9)
            if tl.max(diff) > _SKIP_THRESH:
                p = tl.where(valid[:, None] & v_mask[None, :], tl.exp2(diff * _LOG2E), 0.0)
                if IS_FP8:
                    # Scale probability tile into FP8 range [0, 448] to preserve small probabilities!
                    p_max = tl.maximum(tl.max(p), 1.0e-12)
                    p_inv_s = 448.0 / p_max
                    p_q = (p * p_inv_s).to(tl.float8e4nv)
                    acc_dx += tl.dot(p_q, w_full) * ((p_max / 448.0) * w_scale)
                else:
                    acc_dx = tl.dot(p.to(x_ptr.dtype.element_ty), w_full, acc_dx)

        w_tgt = tl.load(
            w_orig_ptr + safe_y[:, None] * stride_wov + rd[None, :],
            mask=valid[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        dx_final = tl.where(valid[:, None], (acc_dx - w_tgt) * g_scale, 0.0)
        tl.store(
            dx_ptr + rm64[:, None] * stride_dxm + rd[None, :],
            dx_final,
            mask=m_mask[:, None] & d_mask[None, :],
        )

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 128}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 128}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 128}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 128}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 128}, num_warps=8, num_stages=3),
        ],
        key=["N_BUCKET", "V_BUCKET", "D", "IS_FP8"],
    )
    @triton.jit
    def _cce_bwd_dw_hoisted_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        lse_ptr,
        g_scale_ptr,
        logit_scale_ptr,
        x_scale_ptr,
        dw_ptr,
        stride_xm,
        stride_wv,
        stride_dwv,
        N,
        V,
        D: tl.constexpr,
        D_PAD: tl.constexpr,
        ignore_index,
        N_BUCKET: tl.constexpr,
        V_BUCKET: tl.constexpr,
        IS_FP8: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        rv = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        v_mask = rv < V
        rv64 = rv.to(tl.int64)
        rd = tl.arange(0, D_PAD)
        d_mask = rd < D
        g_scale = tl.load(g_scale_ptr)
        logit_scale = tl.load(logit_scale_ptr) if IS_FP8 else 1.0
        x_scale = tl.load(x_scale_ptr) if IS_FP8 else 1.0

        w_full = tl.load(
            w_ptr + rv64[:, None] * stride_wv + rd[None, :],
            mask=v_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        acc_dw = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)

        for n0 in range(0, N, BLOCK_M):
            rm = n0 + tl.arange(0, BLOCK_M)
            m_mask = rm < N
            rm64 = rm.to(tl.int64)
            y = tl.load(y_ptr + rm64, mask=m_mask, other=ignore_index)
            valid = m_mask & (y != ignore_index)
            lse = tl.load(lse_ptr + rm64, mask=valid, other=0.0)

            x_full = tl.load(
                x_ptr + rm64[:, None] * stride_xm + rd[None, :],
                mask=m_mask[:, None] & d_mask[None, :],
                other=0.0,
            )
            z_t = tl.dot(w_full, tl.trans(x_full))
            if IS_FP8:
                z_t = z_t * logit_scale
            diff = tl.where(v_mask[:, None] & valid[None, :], z_t - lse[None, :], -1.0e9)
            if tl.max(diff) > _SKIP_THRESH:
                p_t = tl.where(v_mask[:, None] & valid[None, :], tl.exp2(diff * _LOG2E), 0.0)
                if IS_FP8:
                    p_max = tl.maximum(tl.max(p_t), 1.0e-12)
                    p_inv_s = 448.0 / p_max
                    p_q = (p_t * p_inv_s).to(tl.float8e4nv)
                    acc_dw += tl.dot(p_q, x_full) * ((p_max / 448.0) * x_scale)
                else:
                    acc_dw = tl.dot(p_t.to(x_ptr.dtype.element_ty), x_full, acc_dw)

        tl.store(
            dw_ptr + rv64[:, None] * stride_dwv + rd[None, :],
            acc_dw * g_scale,
            mask=v_mask[:, None] & d_mask[None, :],
        )

    # -------------------------------------------------------------------------
    # General Tiled-K / Tiled-D Path (D > 256, up to 8192+)
    # -------------------------------------------------------------------------

    @triton.jit
    def _cce_fwd_lse_tiled_kernel(
        x_ptr,
        w_ptr,
        lse_ptr,
        stride_xm,
        stride_wv,
        N,
        V,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = rm < N
        rm64 = rm.to(tl.int64)

        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)

        for v0 in range(0, V, BLOCK_N):
            rv = v0 + tl.arange(0, BLOCK_N)
            v_mask = rv < V
            rv64 = rv.to(tl.int64)
            z = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
            for k0 in range(0, D, BLOCK_K):
                rk = k0 + tl.arange(0, BLOCK_K)
                k_mask = rk < D
                x_tile = tl.load(
                    x_ptr + rm64[:, None] * stride_xm + rk[None, :],
                    mask=m_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                w_tile = tl.load(
                    w_ptr + rv64[:, None] * stride_wv + rk[None, :],
                    mask=v_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                z = tl.dot(x_tile, tl.trans(w_tile), z)
            z_log2 = tl.where(v_mask[None, :], z * _LOG2E, -float("inf"))
            m_ij = tl.max(z_log2, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(z_log2 - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

        tl.store(lse_ptr + rm64, (m_i + tl.log2(l_i)) * _LN2, mask=m_mask)

    @triton.jit
    def _cce_tgt_loss_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        lse_ptr,
        loss_ptr,
        stride_xm,
        stride_wv,
        N,
        D: tl.constexpr,
        ignore_index,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = rm < N
        rm64 = rm.to(tl.int64)

        y = tl.load(y_ptr + rm64, mask=m_mask, other=ignore_index)
        valid = m_mask & (y != ignore_index)
        safe_y = tl.where(valid, y, 0).to(tl.int64)

        dot = tl.zeros([BLOCK_M], dtype=tl.float32)
        for k0 in range(0, D, BLOCK_K):
            rk = k0 + tl.arange(0, BLOCK_K)
            k_mask = rk < D
            x_t = tl.load(
                x_ptr + rm64[:, None] * stride_xm + rk[None, :],
                mask=valid[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            w_t = tl.load(
                w_ptr + safe_y[:, None] * stride_wv + rk[None, :],
                mask=valid[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            dot += tl.sum(x_t * w_t, axis=1)

        lse = tl.load(lse_ptr + rm64, mask=valid, other=0.0)
        tl.store(loss_ptr + rm64, tl.where(valid, lse - dot, 0.0), mask=m_mask)

    @triton.jit
    def _cce_bwd_dx_tiled_d_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        lse_ptr,
        scale_ptr,
        dx_ptr,
        stride_xm,
        stride_wv,
        stride_dxm,
        N,
        V,
        D: tl.constexpr,
        ignore_index,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_d = tl.program_id(1)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rd = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        m_mask = rm < N
        d_mask = rd < D
        rm64 = rm.to(tl.int64)

        y = tl.load(y_ptr + rm64, mask=m_mask, other=ignore_index)
        valid = m_mask & (y != ignore_index)
        safe_y = tl.where(valid, y, 0).to(tl.int64)
        lse = tl.load(lse_ptr + rm64, mask=valid, other=0.0)
        g_scale = tl.load(scale_ptr)

        acc_dx = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)
        for v0 in range(0, V, BLOCK_N):
            rv = v0 + tl.arange(0, BLOCK_N)
            v_mask = rv < V
            rv64 = rv.to(tl.int64)
            z = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
            for k0 in range(0, D, BLOCK_K):
                rk = k0 + tl.arange(0, BLOCK_K)
                k_mask = rk < D
                x_t = tl.load(
                    x_ptr + rm64[:, None] * stride_xm + rk[None, :],
                    mask=m_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                w_t = tl.load(
                    w_ptr + rv64[:, None] * stride_wv + rk[None, :],
                    mask=v_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                z = tl.dot(x_t, tl.trans(w_t), z)
            diff = tl.where(valid[:, None] & v_mask[None, :], z - lse[:, None], -1.0e9)
            if tl.max(diff) > _SKIP_THRESH:
                p = tl.where(valid[:, None] & v_mask[None, :], tl.exp2(diff * _LOG2E), 0.0).to(
                    x_ptr.dtype.element_ty
                )
                w_d = tl.load(
                    w_ptr + rv64[:, None] * stride_wv + rd[None, :],
                    mask=v_mask[:, None] & d_mask[None, :],
                    other=0.0,
                )
                acc_dx = tl.dot(p, w_d, acc_dx)

        w_tgt = tl.load(
            w_ptr + safe_y[:, None] * stride_wv + rd[None, :],
            mask=valid[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        tl.store(
            dx_ptr + rm64[:, None] * stride_dxm + rd[None, :],
            tl.where(valid[:, None], (acc_dx - w_tgt) * g_scale, 0.0),
            mask=m_mask[:, None] & d_mask[None, :],
        )

    @triton.jit
    def _cce_bwd_dw_tiled_d_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        lse_ptr,
        scale_ptr,
        dw_ptr,
        stride_xm,
        stride_wv,
        stride_dwv,
        N,
        V,
        D: tl.constexpr,
        ignore_index,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_d = tl.program_id(1)
        rv = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rd = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        v_mask = rv < V
        d_mask = rd < D
        rv64 = rv.to(tl.int64)
        g_scale = tl.load(scale_ptr)

        acc_dw = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)
        for n0 in range(0, N, BLOCK_M):
            rm = n0 + tl.arange(0, BLOCK_M)
            m_mask = rm < N
            rm64 = rm.to(tl.int64)
            y = tl.load(y_ptr + rm64, mask=m_mask, other=ignore_index)
            valid = m_mask & (y != ignore_index)
            lse = tl.load(lse_ptr + rm64, mask=valid, other=0.0)
            z_t = tl.zeros([BLOCK_N, BLOCK_M], dtype=tl.float32)
            for k0 in range(0, D, BLOCK_K):
                rk = k0 + tl.arange(0, BLOCK_K)
                k_mask = rk < D
                w_t = tl.load(
                    w_ptr + rv64[:, None] * stride_wv + rk[None, :],
                    mask=v_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                x_t = tl.load(
                    x_ptr + rm64[:, None] * stride_xm + rk[None, :],
                    mask=m_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                z_t = tl.dot(w_t, tl.trans(x_t), z_t)
            diff = tl.where(v_mask[:, None] & valid[None, :], z_t - lse[None, :], -1.0e9)
            if tl.max(diff) > _SKIP_THRESH:
                p_t = tl.where(v_mask[:, None] & valid[None, :], tl.exp2(diff * _LOG2E), 0.0).to(
                    x_ptr.dtype.element_ty
                )
                x_d = tl.load(
                    x_ptr + rm64[:, None] * stride_xm + rd[None, :],
                    mask=m_mask[:, None] & d_mask[None, :],
                    other=0.0,
                )
                acc_dw = tl.dot(p_t, x_d, acc_dw)

        tl.store(
            dw_ptr + rv64[:, None] * stride_dwv + rd[None, :],
            acc_dw * g_scale,
            mask=v_mask[:, None] & d_mask[None, :],
        )

    def _size_bucket(n: int) -> int:
        if n <= 4096:
            return 4096
        if n <= 16384:
            return 16384
        if n <= 32768:
            return 32768
        return 65536

    def _quantize_fp8_tensor(t: Any) -> tuple[Any, Any]:
        amax = t.detach().abs().max().float()
        scale = (amax / _FP8_E4M3_MAX).clamp_min(1e-12)
        q = (t.float() / scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        return q.contiguous(), scale

    def _cce_bwd_impl(
        grad_out: torch.Tensor,
        x_2d: torch.Tensor,
        weight: torch.Tensor,
        targets_1d: torch.Tensor,
        x_q: torch.Tensor,
        w_q: torch.Tensor,
        x_scale: torch.Tensor,
        w_scale: torch.Tensor,
        logit_scale: torch.Tensor,
        lse: torch.Tensor,
        inv_n: torch.Tensor,
        ignore_index: int,
        fp8_active: bool,
        need_dx: bool,
        need_dw: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_c = x_2d.contiguous()
        w_c = weight.to(x_c.dtype).contiguous()
        y_l = targets_1d.to(torch.int64).contiguous()
        n_tok, d_in = x_c.shape
        v_size = w_c.shape[0]
        device = x_c.device

        g_scale = grad_out.to(torch.float32) * inv_n
        n_bkt = _size_bucket(n_tok)
        v_bkt = _size_bucket(v_size)

        if need_dx:
            dx = torch.empty_like(x_c)
            if d_in <= 256:
                d_pad = max(16, triton.next_power_of_2(d_in))
                _cce_bwd_dx_hoisted_kernel[lambda meta: (triton.cdiv(n_tok, meta["BLOCK_M"]),)](
                    x_q,
                    w_q,
                    w_c,
                    y_l,
                    lse,
                    g_scale,
                    logit_scale,
                    w_scale,
                    dx,
                    x_q.stride(0),
                    w_q.stride(0),
                    w_c.stride(0),
                    dx.stride(0),
                    n_tok,
                    v_size,
                    D=d_in,
                    D_PAD=d_pad,
                    ignore_index=ignore_index,
                    N_BUCKET=n_bkt,
                    V_BUCKET=v_bkt,
                    IS_FP8=fp8_active,
                )
            else:
                block_d = 128
                _cce_bwd_dx_tiled_d_kernel[(triton.cdiv(n_tok, 64), triton.cdiv(d_in, block_d))](
                    x_c,
                    w_c,
                    y_l,
                    lse,
                    g_scale,
                    dx,
                    x_c.stride(0),
                    w_c.stride(0),
                    dx.stride(0),
                    n_tok,
                    v_size,
                    D=d_in,
                    ignore_index=ignore_index,
                    BLOCK_M=64,
                    BLOCK_N=64,
                    BLOCK_K=64,
                    BLOCK_D=block_d,
                    num_warps=4,
                    num_stages=3,
                )
            dx_out = dx.to(x_2d.dtype)
        else:
            dx_out = torch.empty((0,), device=device, dtype=x_2d.dtype)

        if need_dw:
            dw_f32 = torch.empty((v_size, d_in), device=device, dtype=torch.float32)
            if d_in <= 256:
                d_pad = max(16, triton.next_power_of_2(d_in))
                _cce_bwd_dw_hoisted_kernel[lambda meta: (triton.cdiv(v_size, meta["BLOCK_N"]),)](
                    x_q,
                    w_q,
                    y_l,
                    lse,
                    g_scale,
                    logit_scale,
                    x_scale,
                    dw_f32,
                    x_q.stride(0),
                    w_q.stride(0),
                    dw_f32.stride(0),
                    n_tok,
                    v_size,
                    D=d_in,
                    D_PAD=d_pad,
                    ignore_index=ignore_index,
                    N_BUCKET=n_bkt,
                    V_BUCKET=v_bkt,
                    IS_FP8=fp8_active,
                )
            else:
                block_d = 128
                _cce_bwd_dw_tiled_d_kernel[(triton.cdiv(v_size, 64), triton.cdiv(d_in, block_d))](
                    x_c,
                    w_c,
                    y_l,
                    lse,
                    g_scale,
                    dw_f32,
                    x_c.stride(0),
                    w_c.stride(0),
                    dw_f32.stride(0),
                    n_tok,
                    v_size,
                    D=d_in,
                    ignore_index=ignore_index,
                    BLOCK_M=64,
                    BLOCK_N=64,
                    BLOCK_K=64,
                    BLOCK_D=block_d,
                    num_warps=4,
                    num_stages=3,
                )
            valid = y_l != ignore_index
            safe_y = torch.where(valid, y_l, torch.zeros_like(y_l))
            src_x = torch.where(
                valid.unsqueeze(-1),
                x_c.float() * (-g_scale),
                torch.zeros(1, device=device, dtype=torch.float32),
            )
            dw_f32.index_add_(0, safe_y, src_x)
            dw_out = dw_f32.to(weight.dtype)
        else:
            dw_out = torch.empty((0,), device=device, dtype=weight.dtype)

        return dx_out, dw_out

    def _cce_tgt_and_loss(
        x_c: torch.Tensor,
        w_c: torch.Tensor,
        y_l: torch.Tensor,
        lse: torch.Tensor,
        ignore_index: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_tok, d_in = x_c.shape
        tok_loss = torch.empty((n_tok,), device=x_c.device, dtype=torch.float32)
        blk_k = min(128, max(32, triton.next_power_of_2(d_in)))
        _cce_tgt_loss_kernel[(triton.cdiv(n_tok, 64),)](
            x_c,
            w_c,
            y_l,
            lse,
            tok_loss,
            x_c.stride(0),
            w_c.stride(0),
            n_tok,
            D=d_in,
            ignore_index=int(ignore_index),
            BLOCK_M=64,
            BLOCK_K=blk_k,
            num_warps=4,
        )
        valid = y_l != ignore_index
        n_valid = valid.sum().to(torch.float32)
        inv_n = torch.where(n_valid > 0, 1.0 / n_valid.clamp_min(1.0), torch.zeros_like(n_valid))
        loss = tok_loss.sum() * inv_n
        return loss, inv_n

    @torch.library.custom_op("model1::cut_linear_ce_bf16_fwd", mutates_args=())
    def _cut_linear_ce_bf16_fwd_op(
        x_2d: torch.Tensor,
        weight: torch.Tensor,
        targets_1d: torch.Tensor,
        ignore_index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_c = x_2d.contiguous()
        w_c = weight.to(x_c.dtype).contiguous()
        y_l = targets_1d.to(torch.int64).contiguous()
        n_tok, d_in = x_c.shape
        v_size = w_c.shape[0]
        device = x_c.device

        lse = torch.empty((n_tok,), device=device, dtype=torch.float32)
        if d_in <= 256:
            d_pad = max(16, triton.next_power_of_2(d_in))
            unit = torch.ones((), device=device, dtype=torch.float32)
            _cce_fwd_lse_hoisted_kernel[lambda meta: (triton.cdiv(n_tok, meta["BLOCK_M"]),)](
                x_c,
                w_c,
                unit,
                lse,
                x_c.stride(0),
                w_c.stride(0),
                n_tok,
                v_size,
                D=d_in,
                D_PAD=d_pad,
                N_BUCKET=_size_bucket(n_tok),
                V_BUCKET=_size_bucket(v_size),
                IS_FP8=False,
            )
        else:
            _cce_fwd_lse_tiled_kernel[(triton.cdiv(n_tok, 128),)](
                x_c,
                w_c,
                lse,
                x_c.stride(0),
                w_c.stride(0),
                n_tok,
                v_size,
                D=d_in,
                BLOCK_M=128,
                BLOCK_N=128,
                BLOCK_K=64,
                num_warps=4,
                num_stages=3,
            )
        loss, inv_n = _cce_tgt_and_loss(x_c, w_c, y_l, lse, ignore_index)
        return loss, lse, inv_n

    @_cut_linear_ce_bf16_fwd_op.register_fake
    def _cut_linear_ce_bf16_fwd_fake(
        x_2d: torch.Tensor,
        weight: torch.Tensor,
        targets_1d: torch.Tensor,
        ignore_index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _ = (weight, targets_1d, ignore_index)
        dev = x_2d.device
        return (
            torch.empty((), device=dev, dtype=torch.float32),
            torch.empty((x_2d.shape[0],), device=dev, dtype=torch.float32),
            torch.empty((), device=dev, dtype=torch.float32),
        )

    @torch.library.custom_op("model1::cut_linear_ce_bf16_bwd", mutates_args=())
    def _cut_linear_ce_bf16_bwd_op(
        grad_out: torch.Tensor,
        x_2d: torch.Tensor,
        weight: torch.Tensor,
        targets_1d: torch.Tensor,
        lse: torch.Tensor,
        inv_n: torch.Tensor,
        ignore_index: int,
        need_dx: bool,
        need_dw: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_c = x_2d.contiguous()
        w_c = weight.to(x_c.dtype).contiguous()
        unit = torch.ones((), device=x_c.device, dtype=torch.float32)
        return _cce_bwd_impl(
            grad_out,
            x_c,
            weight,
            targets_1d,
            x_c,
            w_c,
            unit,
            unit,
            unit,
            lse,
            inv_n,
            ignore_index,
            False,
            need_dx,
            need_dw,
        )

    @_cut_linear_ce_bf16_bwd_op.register_fake
    def _cut_linear_ce_bf16_bwd_fake(
        grad_out: torch.Tensor,
        x_2d: torch.Tensor,
        weight: torch.Tensor,
        targets_1d: torch.Tensor,
        lse: torch.Tensor,
        inv_n: torch.Tensor,
        ignore_index: int,
        need_dx: bool,
        need_dw: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _ = (grad_out, targets_1d, lse, inv_n, ignore_index)
        dx = (
            torch.empty_like(x_2d)
            if need_dx
            else torch.empty((0,), device=x_2d.device, dtype=x_2d.dtype)
        )
        dw = (
            torch.empty_like(weight)
            if need_dw
            else torch.empty((0,), device=weight.device, dtype=weight.dtype)
        )
        return dx, dw

    def _cut_linear_ce_bf16_setup_ctx(ctx: Any, inputs: Any, output: Any) -> None:
        x_2d, weight, targets_1d, ignore_index = inputs
        _loss, lse, inv_n = output
        ctx.mark_non_differentiable(lse, inv_n)
        ctx.save_for_backward(x_2d, weight, targets_1d, lse, inv_n)
        ctx.ignore_index = int(ignore_index)

    def _cut_linear_ce_bf16_autograd_bwd(
        ctx: Any, grad_out: Any, _g_lse: Any, _g_inv_n: Any
    ) -> tuple[Any, Any, None, None]:
        x_2d, weight, targets_1d, lse, inv_n = ctx.saved_tensors
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        dx, dw = _cut_linear_ce_bf16_bwd_op(
            grad_out, x_2d, weight, targets_1d, lse, inv_n, ctx.ignore_index, need_dx, need_dw
        )
        return (dx if need_dx else None), (dw if need_dw else None), None, None

    _cut_linear_ce_bf16_fwd_op.register_autograd(
        _cut_linear_ce_bf16_autograd_bwd, setup_context=_cut_linear_ce_bf16_setup_ctx
    )

    @torch.library.custom_op("model1::cut_linear_ce_sel_bf16_fwd", mutates_args=())
    def _cut_linear_ce_sel_bf16_fwd_op(
        x_2d: torch.Tensor,
        weight: torch.Tensor,
        targets_1d: torch.Tensor,
        ignore_index: int,
        select_min_nll: float,
        select_max_nll: float,
        select_easy_keep: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x_c = x_2d.contiguous()
        w_c = weight.to(x_c.dtype).contiguous()
        y_l = targets_1d.to(torch.int64).contiguous()
        n_tok, d_in = x_c.shape
        v_size = w_c.shape[0]
        device = x_c.device

        lse = torch.empty((n_tok,), device=device, dtype=torch.float32)
        if d_in <= 256:
            d_pad = max(16, triton.next_power_of_2(d_in))
            unit = torch.ones((), device=device, dtype=torch.float32)
            _cce_fwd_lse_hoisted_kernel[lambda meta: (triton.cdiv(n_tok, meta["BLOCK_M"]),)](
                x_c,
                w_c,
                unit,
                lse,
                x_c.stride(0),
                w_c.stride(0),
                n_tok,
                v_size,
                D=d_in,
                D_PAD=d_pad,
                N_BUCKET=_size_bucket(n_tok),
                V_BUCKET=_size_bucket(v_size),
                IS_FP8=False,
            )
        else:
            _cce_fwd_lse_tiled_kernel[(triton.cdiv(n_tok, 128),)](
                x_c,
                w_c,
                lse,
                x_c.stride(0),
                w_c.stride(0),
                n_tok,
                v_size,
                D=d_in,
                BLOCK_M=128,
                BLOCK_N=128,
                BLOCK_K=64,
                num_warps=4,
                num_stages=3,
            )

        tok_loss = torch.empty((n_tok,), device=device, dtype=torch.float32)
        blk_k = min(128, max(32, triton.next_power_of_2(d_in)))
        _cce_tgt_loss_kernel[(triton.cdiv(n_tok, 64),)](
            x_c,
            w_c,
            y_l,
            lse,
            tok_loss,
            x_c.stride(0),
            w_c.stride(0),
            n_tok,
            D=d_in,
            ignore_index=int(ignore_index),
            BLOCK_M=64,
            BLOCK_K=blk_k,
            num_warps=4,
        )
        valid = y_l != ignore_index
        keep = valid
        if select_min_nll > 0.0:
            is_easy = tok_loss < float(select_min_nll)
            if select_easy_keep <= 0.0:
                keep = keep & (~is_easy)
            elif select_easy_keep < 1.0:
                keep = keep & ((~is_easy) | (torch.rand_like(tok_loss) < float(select_easy_keep)))
        if select_max_nll > 0.0:
            keep = keep & (tok_loss <= float(select_max_nll))
        n_kept = keep.sum()
        keep = torch.where(n_kept > 0, keep, valid)
        y_eff = torch.where(keep, y_l, torch.full_like(y_l, int(ignore_index)))
        n_final = keep.sum().to(torch.float32)
        inv_n = torch.where(n_final > 0, 1.0 / n_final.clamp_min(1.0), torch.zeros_like(n_final))
        loss = torch.where(keep, tok_loss, torch.zeros_like(tok_loss)).sum() * inv_n
        return loss, lse, inv_n, y_eff

    @_cut_linear_ce_sel_bf16_fwd_op.register_fake
    def _cut_linear_ce_sel_bf16_fwd_fake(
        x_2d: torch.Tensor,
        weight: torch.Tensor,
        targets_1d: torch.Tensor,
        ignore_index: int,
        select_min_nll: float,
        select_max_nll: float,
        select_easy_keep: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _ = (weight, ignore_index, select_min_nll, select_max_nll, select_easy_keep)
        dev = x_2d.device
        return (
            torch.empty((), device=dev, dtype=torch.float32),
            torch.empty((x_2d.shape[0],), device=dev, dtype=torch.float32),
            torch.empty((), device=dev, dtype=torch.float32),
            torch.empty((targets_1d.shape[0],), device=dev, dtype=torch.int64),
        )

    def _cut_linear_ce_sel_bf16_setup_ctx(ctx: Any, inputs: Any, output: Any) -> None:
        x_2d, weight, _targets_1d, ignore_index, _mn, _mx, _ek = inputs
        _loss, lse, inv_n, y_eff = output
        ctx.mark_non_differentiable(lse, inv_n, y_eff)
        ctx.save_for_backward(x_2d, weight, y_eff, lse, inv_n)
        ctx.ignore_index = int(ignore_index)

    def _cut_linear_ce_sel_bf16_autograd_bwd(
        ctx: Any, grad_out: Any, _g_lse: Any, _g_inv_n: Any, _g_yeff: Any
    ) -> tuple[Any, Any, None, None, None, None, None]:
        x_2d, weight, y_eff, lse, inv_n = ctx.saved_tensors
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        dx, dw = _cut_linear_ce_bf16_bwd_op(
            grad_out, x_2d, weight, y_eff, lse, inv_n, ctx.ignore_index, need_dx, need_dw
        )
        return (dx if need_dx else None), (dw if need_dw else None), None, None, None, None, None

    _cut_linear_ce_sel_bf16_fwd_op.register_autograd(
        _cut_linear_ce_sel_bf16_autograd_bwd, setup_context=_cut_linear_ce_sel_bf16_setup_ctx
    )

    @torch.library.custom_op("model1::cut_linear_ce_fp8_fwd", mutates_args=())
    def _cut_linear_ce_fp8_fwd_op(
        x_2d: torch.Tensor,
        weight: torch.Tensor,
        targets_1d: torch.Tensor,
        ignore_index: int,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        x_c = x_2d.contiguous()
        w_c = weight.to(x_c.dtype).contiguous()
        y_l = targets_1d.to(torch.int64).contiguous()
        n_tok, d_in = x_c.shape
        v_size = w_c.shape[0]
        device = x_c.device

        x_q, x_scale = _quantize_fp8_tensor(x_c)
        w_q, w_scale = _quantize_fp8_tensor(w_c)
        logit_scale = x_scale * w_scale

        lse = torch.empty((n_tok,), device=device, dtype=torch.float32)
        d_pad = max(16, triton.next_power_of_2(d_in))
        _cce_fwd_lse_hoisted_kernel[lambda meta: (triton.cdiv(n_tok, meta["BLOCK_M"]),)](
            x_q,
            w_q,
            logit_scale,
            lse,
            x_q.stride(0),
            w_q.stride(0),
            n_tok,
            v_size,
            D=d_in,
            D_PAD=d_pad,
            N_BUCKET=_size_bucket(n_tok),
            V_BUCKET=_size_bucket(v_size),
            IS_FP8=True,
        )
        loss, inv_n = _cce_tgt_and_loss(x_c, w_c, y_l, lse, ignore_index)
        return loss, lse, inv_n, x_q, w_q, x_scale, w_scale, logit_scale

    @_cut_linear_ce_fp8_fwd_op.register_fake
    def _cut_linear_ce_fp8_fwd_fake(
        x_2d: torch.Tensor,
        weight: torch.Tensor,
        targets_1d: torch.Tensor,
        ignore_index: int,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        _ = (targets_1d, ignore_index)
        dev = x_2d.device
        fp8_dt = torch.float8_e4m3fn
        return (
            torch.empty((), device=dev, dtype=torch.float32),
            torch.empty((x_2d.shape[0],), device=dev, dtype=torch.float32),
            torch.empty((), device=dev, dtype=torch.float32),
            torch.empty(x_2d.shape, device=dev, dtype=fp8_dt),
            torch.empty(weight.shape, device=dev, dtype=fp8_dt),
            torch.empty((), device=dev, dtype=torch.float32),
            torch.empty((), device=dev, dtype=torch.float32),
            torch.empty((), device=dev, dtype=torch.float32),
        )

    @torch.library.custom_op("model1::cut_linear_ce_fp8_bwd", mutates_args=())
    def _cut_linear_ce_fp8_bwd_op(
        grad_out: torch.Tensor,
        x_2d: torch.Tensor,
        weight: torch.Tensor,
        targets_1d: torch.Tensor,
        x_q: torch.Tensor,
        w_q: torch.Tensor,
        x_scale: torch.Tensor,
        w_scale: torch.Tensor,
        logit_scale: torch.Tensor,
        lse: torch.Tensor,
        inv_n: torch.Tensor,
        ignore_index: int,
        need_dx: bool,
        need_dw: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _cce_bwd_impl(
            grad_out,
            x_2d,
            weight,
            targets_1d,
            x_q,
            w_q,
            x_scale,
            w_scale,
            logit_scale,
            lse,
            inv_n,
            ignore_index,
            True,
            need_dx,
            need_dw,
        )

    @_cut_linear_ce_fp8_bwd_op.register_fake
    def _cut_linear_ce_fp8_bwd_fake(
        grad_out: torch.Tensor,
        x_2d: torch.Tensor,
        weight: torch.Tensor,
        targets_1d: torch.Tensor,
        x_q: torch.Tensor,
        w_q: torch.Tensor,
        x_scale: torch.Tensor,
        w_scale: torch.Tensor,
        logit_scale: torch.Tensor,
        lse: torch.Tensor,
        inv_n: torch.Tensor,
        ignore_index: int,
        need_dx: bool,
        need_dw: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _ = (grad_out, targets_1d, x_q, w_q, x_scale, w_scale, logit_scale, lse, inv_n, ignore_index)
        dx = (
            torch.empty_like(x_2d)
            if need_dx
            else torch.empty((0,), device=x_2d.device, dtype=x_2d.dtype)
        )
        dw = (
            torch.empty_like(weight)
            if need_dw
            else torch.empty((0,), device=weight.device, dtype=weight.dtype)
        )
        return dx, dw

    def _cut_linear_ce_fp8_setup_ctx(ctx: Any, inputs: Any, output: Any) -> None:
        x_2d, weight, targets_1d, ignore_index = inputs
        _loss, lse, inv_n, x_q, w_q, x_scale, w_scale, logit_scale = output
        ctx.mark_non_differentiable(lse, inv_n, x_q, w_q, x_scale, w_scale, logit_scale)
        ctx.save_for_backward(
            x_2d, weight, targets_1d, x_q, w_q, x_scale, w_scale, logit_scale, lse, inv_n
        )
        ctx.ignore_index = int(ignore_index)

    def _cut_linear_ce_fp8_autograd_bwd(
        ctx: Any,
        grad_out: Any,
        _g1: Any,
        _g2: Any,
        _g3: Any,
        _g4: Any,
        _g5: Any,
        _g6: Any,
        _g7: Any,
    ) -> tuple[Any, Any, None, None]:
        x_2d, weight, targets_1d, x_q, w_q, x_scale, w_scale, logit_scale, lse, inv_n = (
            ctx.saved_tensors
        )
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        dx, dw = _cut_linear_ce_fp8_bwd_op(
            grad_out,
            x_2d,
            weight,
            targets_1d,
            x_q,
            w_q,
            x_scale,
            w_scale,
            logit_scale,
            lse,
            inv_n,
            ctx.ignore_index,
            need_dx,
            need_dw,
        )
        return (dx if need_dx else None), (dw if need_dw else None), None, None

    _cut_linear_ce_fp8_fwd_op.register_autograd(
        _cut_linear_ce_fp8_autograd_bwd, setup_context=_cut_linear_ce_fp8_setup_ctx
    )


def cut_linear_ce_triton(
    x: Any,
    weight: Any,
    targets: Any,
    *,
    ignore_index: int = -100,
    use_fp8: bool = False,
    select_min_nll: float = 0.0,
    select_max_nll: float = 0.0,
    select_easy_keep: float = 1.0,
) -> Any:
    """Blackwell zero-HBM Triton Cut Cross-Entropy with optional online selective token masking."""
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for cut_linear_ce_triton")
    x_2d = x.reshape(-1, x.shape[-1])
    y_1d = targets.reshape(-1)
    d_in = x_2d.shape[-1]
    use_select = (select_min_nll > 0.0) or (select_max_nll > 0.0)
    if (
        HAS_TRITON
        and x_2d.is_cuda
        and weight.is_cuda
        and targets.is_cuda
        and d_in >= 16
        and x_2d.dtype in (torch.bfloat16, torch.float16)
    ):
        if use_select:
            loss, *_ = _cut_linear_ce_sel_bf16_fwd_op(
                x_2d,
                weight,
                y_1d,
                int(ignore_index),
                float(select_min_nll),
                float(select_max_nll),
                float(select_easy_keep),
            )
            return loss
        if use_fp8 and d_in <= 256 and hasattr(torch, "float8_e4m3fn"):
            loss, *_ = _cut_linear_ce_fp8_fwd_op(x_2d, weight, y_1d, int(ignore_index))
            return loss
        loss, _lse, _inv_n = _cut_linear_ce_bf16_fwd_op(x_2d, weight, y_1d, int(ignore_index))
        return loss
    return cut_linear_ce_torch_ref(
        x_2d,
        weight,
        y_1d,
        ignore_index=ignore_index,
        select_min_nll=select_min_nll,
        select_max_nll=select_max_nll,
        select_easy_keep=select_easy_keep,
    )


if HAS_TRITON:
    register_kernel(
        "linear_cross_entropy",
        backend=Backend.CUDA,
        framework=Framework.TORCH,
        priority=50,
        dtypes=("bf16", "fp16"),
        description="Blackwell zero-HBM hoisted Tensor Core Triton Cut Cross-Entropy (BF16/FP16/FP8)",
    )(cut_linear_ce_triton)
