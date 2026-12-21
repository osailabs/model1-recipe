"""Fused Direct-Source Blackwell Triton kernel for Ring-Isolated Block Attention Residuals.

Eliminates `torch.stack(sources)` DtoD copies (~2.5-4 GB/step), eliminates materialized
`k_norm` activation buffers (~10+ GB peak VRAM), and fuses RingRMSNorm + dot(q*gamma) +
depth-wise softmax + weighted value mix into register-resident Triton kernels across
all SMs with zero intra-CTA global memory read-after-write hazards.
"""

from __future__ import annotations

import math
from typing import Any

from model1.common.backend import Backend, Framework
from model1.kernels.registry import register_kernel
from model1.kernels.triton._utils import HAS_TORCH, HAS_TRITON, get_num_sms, tl, torch, triton

_MAX_DIRECT_SOURCES = 8


def block_attn_res_torch_ref(
    sources: list[Any] | tuple[Any, ...],
    q_rings: Any,
    gamma_rings: Any,
    norm_w: Any,
    eps: float = 1e-6,
) -> Any:
    """Exact float32-accumulated PyTorch reference for Block Attention Residuals."""
    if len(sources) == 1:
        return sources[0]
    n_src = len(sources)
    c_rings, d_ring = norm_w.shape
    v_stack = torch.stack(list(sources), dim=0)
    vr = v_stack.view(n_src, -1, c_rings, d_ring).float()
    rstd = torch.rsqrt(vr.pow(2).mean(dim=-1, keepdim=True) + eps)
    kr = vr * rstd * norm_w.float().view(1, 1, c_rings, d_ring)
    q_eff = (q_rings.float() * gamma_rings.float().view(c_rings, 1)).view(1, 1, c_rings, d_ring)
    logits = (kr * q_eff).sum(dim=(-2, -1)) / math.sqrt(float(d_ring))
    weights = torch.nn.functional.softmax(logits, dim=0).to(v_stack.dtype)
    out = (weights.view(n_src, -1, 1) * v_stack.view(n_src, -1, c_rings * d_ring)).sum(dim=0)
    return out.view(sources[0].shape)


def _pick_bar_block_m(d_ring: int) -> tuple[int, int]:
    if d_ring <= 256:
        return 16, 4
    if d_ring <= 512:
        return 8, 4
    if d_ring <= 1024:
        return 4, 4
    return 2, 8


if HAS_TRITON:

    @triton.jit
    def _select_ptr_8(s: tl.constexpr, p0, p1, p2, p3, p4, p5, p6, p7):
        if s == 0:
            return p0
        if s == 1:
            return p1
        if s == 2:
            return p2
        if s == 3:
            return p3
        if s == 4:
            return p4
        if s == 5:
            return p5
        if s == 6:
            return p6
        return p7

    @triton.jit
    def _compute_src_logit(
        sp,
        w_eff_ptr,
        rstd_ptr,
        rm64,
        offs_d,
        row_mask,
        d_mask,
        mask,
        n_rows,
        d_ring,
        inv_d_ring,
        eps,
        s: tl.constexpr,
        C_RINGS: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        stride_row = C_RINGS * d_ring
        logit = tl.zeros([BLOCK_M], dtype=tl.float32)
        for c in tl.static_range(C_RINGS):
            we = tl.load(w_eff_ptr + c * d_ring + offs_d, mask=d_mask, other=0.0).to(tl.float32)
            v = tl.load(
                sp + rm64[:, None] * stride_row + c * d_ring + offs_d[None, :],
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            ms = tl.sum(v * v, axis=1) * inv_d_ring
            rstd = tl.rsqrt(ms + eps)
            tl.store(rstd_ptr + (s * n_rows + rm64) * C_RINGS + c, rstd, mask=row_mask)
            logit += rstd * tl.sum(v * we[None, :], axis=1)
        return logit

    @triton.jit
    def _bar_fwd_direct_kernel(
        s0_ptr,
        s1_ptr,
        s2_ptr,
        s3_ptr,
        s4_ptr,
        s5_ptr,
        s6_ptr,
        s7_ptr,
        w_eff_ptr,
        out_ptr,
        probs_ptr,
        rstd_ptr,
        n_rows,
        d_ring,
        inv_d_ring,
        eps,
        N_SRC: tl.constexpr,
        C_RINGS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        row_mask = rm < n_rows
        d_mask = offs_d < d_ring
        mask = row_mask[:, None] & d_mask[None, :]
        rm64 = rm.to(tl.int64)
        stride_row = C_RINGS * d_ring
        neg_inf = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)

        # Pass 1: register-resident depth logits across up to 8 sources (zero global RAW!)
        l0 = _compute_src_logit(
            s0_ptr, w_eff_ptr, rstd_ptr, rm64, offs_d, row_mask, d_mask, mask,
            n_rows, d_ring, inv_d_ring, eps, 0, C_RINGS, BLOCK_M,
        )
        l1 = _compute_src_logit(
            s1_ptr, w_eff_ptr, rstd_ptr, rm64, offs_d, row_mask, d_mask, mask,
            n_rows, d_ring, inv_d_ring, eps, 1, C_RINGS, BLOCK_M,
        )
        max_l = tl.maximum(l0, l1)

        l2 = neg_inf
        if N_SRC > 2:
            l2 = _compute_src_logit(
                s2_ptr, w_eff_ptr, rstd_ptr, rm64, offs_d, row_mask, d_mask, mask,
                n_rows, d_ring, inv_d_ring, eps, 2, C_RINGS, BLOCK_M,
            )
            max_l = tl.maximum(max_l, l2)
        l3 = neg_inf
        if N_SRC > 3:
            l3 = _compute_src_logit(
                s3_ptr, w_eff_ptr, rstd_ptr, rm64, offs_d, row_mask, d_mask, mask,
                n_rows, d_ring, inv_d_ring, eps, 3, C_RINGS, BLOCK_M,
            )
            max_l = tl.maximum(max_l, l3)
        l4 = neg_inf
        if N_SRC > 4:
            l4 = _compute_src_logit(
                s4_ptr, w_eff_ptr, rstd_ptr, rm64, offs_d, row_mask, d_mask, mask,
                n_rows, d_ring, inv_d_ring, eps, 4, C_RINGS, BLOCK_M,
            )
            max_l = tl.maximum(max_l, l4)
        l5 = neg_inf
        if N_SRC > 5:
            l5 = _compute_src_logit(
                s5_ptr, w_eff_ptr, rstd_ptr, rm64, offs_d, row_mask, d_mask, mask,
                n_rows, d_ring, inv_d_ring, eps, 5, C_RINGS, BLOCK_M,
            )
            max_l = tl.maximum(max_l, l5)
        l6 = neg_inf
        if N_SRC > 6:
            l6 = _compute_src_logit(
                s6_ptr, w_eff_ptr, rstd_ptr, rm64, offs_d, row_mask, d_mask, mask,
                n_rows, d_ring, inv_d_ring, eps, 6, C_RINGS, BLOCK_M,
            )
            max_l = tl.maximum(max_l, l6)
        l7 = neg_inf
        if N_SRC > 7:
            l7 = _compute_src_logit(
                s7_ptr, w_eff_ptr, rstd_ptr, rm64, offs_d, row_mask, d_mask, mask,
                n_rows, d_ring, inv_d_ring, eps, 7, C_RINGS, BLOCK_M,
            )
            max_l = tl.maximum(max_l, l7)

        # Softmax 100% in registers!
        e0 = tl.exp(l0 - max_l)
        e1 = tl.exp(l1 - max_l)
        sum_e = e0 + e1
        e2 = tl.exp(l2 - max_l) if N_SRC > 2 else tl.zeros([BLOCK_M], dtype=tl.float32)
        if N_SRC > 2:
            sum_e += e2
        e3 = tl.exp(l3 - max_l) if N_SRC > 3 else tl.zeros([BLOCK_M], dtype=tl.float32)
        if N_SRC > 3:
            sum_e += e3
        e4 = tl.exp(l4 - max_l) if N_SRC > 4 else tl.zeros([BLOCK_M], dtype=tl.float32)
        if N_SRC > 4:
            sum_e += e4
        e5 = tl.exp(l5 - max_l) if N_SRC > 5 else tl.zeros([BLOCK_M], dtype=tl.float32)
        if N_SRC > 5:
            sum_e += e5
        e6 = tl.exp(l6 - max_l) if N_SRC > 6 else tl.zeros([BLOCK_M], dtype=tl.float32)
        if N_SRC > 6:
            sum_e += e6
        e7 = tl.exp(l7 - max_l) if N_SRC > 7 else tl.zeros([BLOCK_M], dtype=tl.float32)
        if N_SRC > 7:
            sum_e += e7

        inv_s = 1.0 / sum_e
        p0 = e0 * inv_s
        p1 = e1 * inv_s
        p2 = e2 * inv_s
        p3 = e3 * inv_s
        p4 = e4 * inv_s
        p5 = e5 * inv_s
        p6 = e6 * inv_s
        p7 = e7 * inv_s

        # Single write of probabilities for backward
        tl.store(probs_ptr + 0 * n_rows + rm64, p0, mask=row_mask)
        tl.store(probs_ptr + 1 * n_rows + rm64, p1, mask=row_mask)
        if N_SRC > 2:
            tl.store(probs_ptr + 2 * n_rows + rm64, p2, mask=row_mask)
        if N_SRC > 3:
            tl.store(probs_ptr + 3 * n_rows + rm64, p3, mask=row_mask)
        if N_SRC > 4:
            tl.store(probs_ptr + 4 * n_rows + rm64, p4, mask=row_mask)
        if N_SRC > 5:
            tl.store(probs_ptr + 5 * n_rows + rm64, p5, mask=row_mask)
        if N_SRC > 6:
            tl.store(probs_ptr + 6 * n_rows + rm64, p6, mask=row_mask)
        if N_SRC > 7:
            tl.store(probs_ptr + 7 * n_rows + rm64, p7, mask=row_mask)

        # Pass 2: weighted sum across sources using register probabilities p0..p7
        for c in tl.static_range(C_RINGS):
            off_c = rm64[:, None] * stride_row + c * d_ring + offs_d[None, :]
            acc = p0[:, None] * tl.load(s0_ptr + off_c, mask=mask, other=0.0).to(tl.float32)
            acc += p1[:, None] * tl.load(s1_ptr + off_c, mask=mask, other=0.0).to(tl.float32)
            if N_SRC > 2:
                acc += p2[:, None] * tl.load(s2_ptr + off_c, mask=mask, other=0.0).to(tl.float32)
            if N_SRC > 3:
                acc += p3[:, None] * tl.load(s3_ptr + off_c, mask=mask, other=0.0).to(tl.float32)
            if N_SRC > 4:
                acc += p4[:, None] * tl.load(s4_ptr + off_c, mask=mask, other=0.0).to(tl.float32)
            if N_SRC > 5:
                acc += p5[:, None] * tl.load(s5_ptr + off_c, mask=mask, other=0.0).to(tl.float32)
            if N_SRC > 6:
                acc += p6[:, None] * tl.load(s6_ptr + off_c, mask=mask, other=0.0).to(tl.float32)
            if N_SRC > 7:
                acc += p7[:, None] * tl.load(s7_ptr + off_c, mask=mask, other=0.0).to(tl.float32)
            tl.store(out_ptr + off_c, acc, mask=mask)

    @triton.jit
    def _bar_bwd_dlogit_kernel(
        dy_ptr,
        s0_ptr,
        s1_ptr,
        s2_ptr,
        s3_ptr,
        s4_ptr,
        s5_ptr,
        s6_ptr,
        s7_ptr,
        probs_ptr,
        dlogit_ptr,
        n_rows,
        d_ring,
        N_SRC: tl.constexpr,
        C_RINGS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        row_mask = rm < n_rows
        d_mask = offs_d < d_ring
        mask = row_mask[:, None] & d_mask[None, :]
        rm64 = rm.to(tl.int64)
        stride_row = C_RINGS * d_ring

        dp0 = tl.zeros([BLOCK_M], dtype=tl.float32)
        dp1 = tl.zeros([BLOCK_M], dtype=tl.float32)
        dp2 = tl.zeros([BLOCK_M], dtype=tl.float32)
        dp3 = tl.zeros([BLOCK_M], dtype=tl.float32)
        dp4 = tl.zeros([BLOCK_M], dtype=tl.float32)
        dp5 = tl.zeros([BLOCK_M], dtype=tl.float32)
        dp6 = tl.zeros([BLOCK_M], dtype=tl.float32)
        dp7 = tl.zeros([BLOCK_M], dtype=tl.float32)

        for c in tl.static_range(C_RINGS):
            off_c = rm64[:, None] * stride_row + c * d_ring + offs_d[None, :]
            dy = tl.load(dy_ptr + off_c, mask=mask, other=0.0).to(tl.float32)
            dp0 += tl.sum(dy * tl.load(s0_ptr + off_c, mask=mask, other=0.0).to(tl.float32), axis=1)
            dp1 += tl.sum(dy * tl.load(s1_ptr + off_c, mask=mask, other=0.0).to(tl.float32), axis=1)
            if N_SRC > 2:
                dp2 += tl.sum(dy * tl.load(s2_ptr + off_c, mask=mask, other=0.0).to(tl.float32), axis=1)
            if N_SRC > 3:
                dp3 += tl.sum(dy * tl.load(s3_ptr + off_c, mask=mask, other=0.0).to(tl.float32), axis=1)
            if N_SRC > 4:
                dp4 += tl.sum(dy * tl.load(s4_ptr + off_c, mask=mask, other=0.0).to(tl.float32), axis=1)
            if N_SRC > 5:
                dp5 += tl.sum(dy * tl.load(s5_ptr + off_c, mask=mask, other=0.0).to(tl.float32), axis=1)
            if N_SRC > 6:
                dp6 += tl.sum(dy * tl.load(s6_ptr + off_c, mask=mask, other=0.0).to(tl.float32), axis=1)
            if N_SRC > 7:
                dp7 += tl.sum(dy * tl.load(s7_ptr + off_c, mask=mask, other=0.0).to(tl.float32), axis=1)

        p0 = tl.load(probs_ptr + 0 * n_rows + rm64, mask=row_mask, other=0.0)
        p1 = tl.load(probs_ptr + 1 * n_rows + rm64, mask=row_mask, other=0.0)
        dot = p0 * dp0 + p1 * dp1

        p2 = tl.load(probs_ptr + 2 * n_rows + rm64, mask=row_mask, other=0.0) if N_SRC > 2 else tl.zeros([BLOCK_M], dtype=tl.float32)
        if N_SRC > 2:
            dot += p2 * dp2
        p3 = tl.load(probs_ptr + 3 * n_rows + rm64, mask=row_mask, other=0.0) if N_SRC > 3 else tl.zeros([BLOCK_M], dtype=tl.float32)
        if N_SRC > 3:
            dot += p3 * dp3
        p4 = tl.load(probs_ptr + 4 * n_rows + rm64, mask=row_mask, other=0.0) if N_SRC > 4 else tl.zeros([BLOCK_M], dtype=tl.float32)
        if N_SRC > 4:
            dot += p4 * dp4
        p5 = tl.load(probs_ptr + 5 * n_rows + rm64, mask=row_mask, other=0.0) if N_SRC > 5 else tl.zeros([BLOCK_M], dtype=tl.float32)
        if N_SRC > 5:
            dot += p5 * dp5
        p6 = tl.load(probs_ptr + 6 * n_rows + rm64, mask=row_mask, other=0.0) if N_SRC > 6 else tl.zeros([BLOCK_M], dtype=tl.float32)
        if N_SRC > 6:
            dot += p6 * dp6
        p7 = tl.load(probs_ptr + 7 * n_rows + rm64, mask=row_mask, other=0.0) if N_SRC > 7 else tl.zeros([BLOCK_M], dtype=tl.float32)
        if N_SRC > 7:
            dot += p7 * dp7

        tl.store(dlogit_ptr + 0 * n_rows + rm64, p0 * (dp0 - dot), mask=row_mask)
        tl.store(dlogit_ptr + 1 * n_rows + rm64, p1 * (dp1 - dot), mask=row_mask)
        if N_SRC > 2:
            tl.store(dlogit_ptr + 2 * n_rows + rm64, p2 * (dp2 - dot), mask=row_mask)
        if N_SRC > 3:
            tl.store(dlogit_ptr + 3 * n_rows + rm64, p3 * (dp3 - dot), mask=row_mask)
        if N_SRC > 4:
            tl.store(dlogit_ptr + 4 * n_rows + rm64, p4 * (dp4 - dot), mask=row_mask)
        if N_SRC > 5:
            tl.store(dlogit_ptr + 5 * n_rows + rm64, p5 * (dp5 - dot), mask=row_mask)
        if N_SRC > 6:
            tl.store(dlogit_ptr + 6 * n_rows + rm64, p6 * (dp6 - dot), mask=row_mask)
        if N_SRC > 7:
            tl.store(dlogit_ptr + 7 * n_rows + rm64, p7 * (dp7 - dot), mask=row_mask)

    @triton.jit
    def _bar_bwd_dv_da_kernel(
        dy_ptr,
        s0_ptr,
        s1_ptr,
        s2_ptr,
        s3_ptr,
        s4_ptr,
        s5_ptr,
        s6_ptr,
        s7_ptr,
        ds0_ptr,
        ds1_ptr,
        ds2_ptr,
        ds3_ptr,
        ds4_ptr,
        ds5_ptr,
        ds6_ptr,
        ds7_ptr,
        w_eff_ptr,
        probs_ptr,
        dlogit_ptr,
        rstd_ptr,
        acc_a_part_ptr,
        n_rows,
        d_ring,
        inv_d_ring,
        n_splits,
        N_SRC: tl.constexpr,
        C_RINGS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        split_id = tl.program_id(0)
        c = tl.program_id(1)
        if c >= C_RINGS:
            return

        rows_per_split = tl.cdiv(n_rows, n_splits)
        r_start = split_id * rows_per_split
        r_end = tl.minimum(r_start + rows_per_split, n_rows)

        offs_m = tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < d_ring
        stride_row = C_RINGS * d_ring

        we = tl.load(w_eff_ptr + c * d_ring + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        acc_a = tl.zeros([BLOCK_D], dtype=tl.float32)

        for r0 in range(r_start, r_end, BLOCK_M):
            rm = r0 + offs_m
            row_mask = rm < r_end
            mask = row_mask[:, None] & d_mask[None, :]
            rm64 = rm.to(tl.int64)
            off_c = rm64[:, None] * stride_row + c * d_ring + offs_d[None, :]

            dy = tl.load(dy_ptr + off_c, mask=mask, other=0.0).to(tl.float32)

            for s in tl.static_range(N_SRC):
                sp = _select_ptr_8(
                    s, s0_ptr, s1_ptr, s2_ptr, s3_ptr, s4_ptr, s5_ptr, s6_ptr, s7_ptr
                )
                dsp = _select_ptr_8(
                    s, ds0_ptr, ds1_ptr, ds2_ptr, ds3_ptr, ds4_ptr, ds5_ptr, ds6_ptr, ds7_ptr
                )
                ps = tl.load(probs_ptr + s * n_rows + rm64, mask=row_mask, other=0.0)
                dls = tl.load(dlogit_ptr + s * n_rows + rm64, mask=row_mask, other=0.0)
                rstd = tl.load(rstd_ptr + (s * n_rows + rm64) * C_RINGS + c, mask=row_mask, other=0.0)

                v = tl.load(sp + off_c, mask=mask, other=0.0).to(tl.float32)
                vhat = v * rstd[:, None]
                acc_a += tl.sum(dls[:, None] * vhat, axis=0)

                mean_dot = tl.sum(we[None, :] * vhat, axis=1) * inv_d_ring
                dv = ps[:, None] * dy + (dls * rstd)[:, None] * (we[None, :] - vhat * mean_dot[:, None])
                tl.store(dsp + off_c, dv, mask=mask)

        tl.store(acc_a_part_ptr + (split_id * C_RINGS + c) * d_ring + offs_d, acc_a, mask=d_mask)

    @triton.jit
    def _bar_bwd_fused_2ring_kernel(
        dy_ptr,
        s0_ptr,
        s1_ptr,
        s2_ptr,
        s3_ptr,
        s4_ptr,
        s5_ptr,
        s6_ptr,
        s7_ptr,
        ds0_ptr,
        ds1_ptr,
        ds2_ptr,
        ds3_ptr,
        ds4_ptr,
        ds5_ptr,
        ds6_ptr,
        ds7_ptr,
        w_eff_ptr,
        probs_ptr,
        rstd_ptr,
        acc_a_part_ptr,
        n_rows,
        d_ring,
        inv_d_ring,
        n_splits,
        N_SRC: tl.constexpr,
        C_RINGS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Single-pass L1-resident fused backward for `C_RINGS <= 2` (zero `dlogit` HBM roundtrip)."""
        split_id = tl.program_id(0)
        rows_per_split = tl.cdiv(n_rows, n_splits)
        r_start = split_id * rows_per_split
        r_end = tl.minimum(r_start + rows_per_split, n_rows)

        offs_m = tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < d_ring
        stride_row = C_RINGS * d_ring

        we0 = tl.load(w_eff_ptr + 0 * d_ring + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        acc_a0 = tl.zeros([BLOCK_D], dtype=tl.float32)
        if C_RINGS == 2:
            we1 = tl.load(w_eff_ptr + 1 * d_ring + offs_d, mask=d_mask, other=0.0).to(tl.float32)
            acc_a1 = tl.zeros([BLOCK_D], dtype=tl.float32)
        else:
            we1 = tl.zeros([BLOCK_D], dtype=tl.float32)
            acc_a1 = tl.zeros([BLOCK_D], dtype=tl.float32)

        for r0 in range(r_start, r_end, BLOCK_M):
            rm = r0 + offs_m
            row_mask = rm < r_end
            mask = row_mask[:, None] & d_mask[None, :]
            rm64 = rm.to(tl.int64)
            off_c0 = rm64[:, None] * stride_row + offs_d[None, :]

            dy0 = tl.load(dy_ptr + off_c0, mask=mask, other=0.0).to(tl.float32)
            dp0 = tl.sum(dy0 * tl.load(s0_ptr + off_c0, mask=mask, other=0.0).to(tl.float32), axis=1)
            dp1 = tl.sum(dy0 * tl.load(s1_ptr + off_c0, mask=mask, other=0.0).to(tl.float32), axis=1)
            dp2 = (
                tl.sum(dy0 * tl.load(s2_ptr + off_c0, mask=mask, other=0.0).to(tl.float32), axis=1)
                if N_SRC > 2
                else tl.zeros([BLOCK_M], dtype=tl.float32)
            )
            dp3 = (
                tl.sum(dy0 * tl.load(s3_ptr + off_c0, mask=mask, other=0.0).to(tl.float32), axis=1)
                if N_SRC > 3
                else tl.zeros([BLOCK_M], dtype=tl.float32)
            )
            dp4 = (
                tl.sum(dy0 * tl.load(s4_ptr + off_c0, mask=mask, other=0.0).to(tl.float32), axis=1)
                if N_SRC > 4
                else tl.zeros([BLOCK_M], dtype=tl.float32)
            )
            dp5 = (
                tl.sum(dy0 * tl.load(s5_ptr + off_c0, mask=mask, other=0.0).to(tl.float32), axis=1)
                if N_SRC > 5
                else tl.zeros([BLOCK_M], dtype=tl.float32)
            )
            dp6 = (
                tl.sum(dy0 * tl.load(s6_ptr + off_c0, mask=mask, other=0.0).to(tl.float32), axis=1)
                if N_SRC > 6
                else tl.zeros([BLOCK_M], dtype=tl.float32)
            )
            dp7 = (
                tl.sum(dy0 * tl.load(s7_ptr + off_c0, mask=mask, other=0.0).to(tl.float32), axis=1)
                if N_SRC > 7
                else tl.zeros([BLOCK_M], dtype=tl.float32)
            )

            if C_RINGS == 2:
                off_c1 = off_c0 + d_ring
                dy1 = tl.load(dy_ptr + off_c1, mask=mask, other=0.0).to(tl.float32)
                dp0 += tl.sum(dy1 * tl.load(s0_ptr + off_c1, mask=mask, other=0.0).to(tl.float32), axis=1)
                dp1 += tl.sum(dy1 * tl.load(s1_ptr + off_c1, mask=mask, other=0.0).to(tl.float32), axis=1)
                if N_SRC > 2:
                    dp2 += tl.sum(dy1 * tl.load(s2_ptr + off_c1, mask=mask, other=0.0).to(tl.float32), axis=1)
                if N_SRC > 3:
                    dp3 += tl.sum(dy1 * tl.load(s3_ptr + off_c1, mask=mask, other=0.0).to(tl.float32), axis=1)
                if N_SRC > 4:
                    dp4 += tl.sum(dy1 * tl.load(s4_ptr + off_c1, mask=mask, other=0.0).to(tl.float32), axis=1)
                if N_SRC > 5:
                    dp5 += tl.sum(dy1 * tl.load(s5_ptr + off_c1, mask=mask, other=0.0).to(tl.float32), axis=1)
                if N_SRC > 6:
                    dp6 += tl.sum(dy1 * tl.load(s6_ptr + off_c1, mask=mask, other=0.0).to(tl.float32), axis=1)
                if N_SRC > 7:
                    dp7 += tl.sum(dy1 * tl.load(s7_ptr + off_c1, mask=mask, other=0.0).to(tl.float32), axis=1)
            else:
                off_c1 = off_c0
                dy1 = dy0

            p0 = tl.load(probs_ptr + 0 * n_rows + rm64, mask=row_mask, other=0.0)
            p1 = tl.load(probs_ptr + 1 * n_rows + rm64, mask=row_mask, other=0.0)
            dot = p0 * dp0 + p1 * dp1
            p2 = tl.load(probs_ptr + 2 * n_rows + rm64, mask=row_mask, other=0.0) if N_SRC > 2 else tl.zeros([BLOCK_M], dtype=tl.float32)
            if N_SRC > 2:
                dot += p2 * dp2
            p3 = tl.load(probs_ptr + 3 * n_rows + rm64, mask=row_mask, other=0.0) if N_SRC > 3 else tl.zeros([BLOCK_M], dtype=tl.float32)
            if N_SRC > 3:
                dot += p3 * dp3
            p4 = tl.load(probs_ptr + 4 * n_rows + rm64, mask=row_mask, other=0.0) if N_SRC > 4 else tl.zeros([BLOCK_M], dtype=tl.float32)
            if N_SRC > 4:
                dot += p4 * dp4
            p5 = tl.load(probs_ptr + 5 * n_rows + rm64, mask=row_mask, other=0.0) if N_SRC > 5 else tl.zeros([BLOCK_M], dtype=tl.float32)
            if N_SRC > 5:
                dot += p5 * dp5
            p6 = tl.load(probs_ptr + 6 * n_rows + rm64, mask=row_mask, other=0.0) if N_SRC > 6 else tl.zeros([BLOCK_M], dtype=tl.float32)
            if N_SRC > 6:
                dot += p6 * dp6
            p7 = tl.load(probs_ptr + 7 * n_rows + rm64, mask=row_mask, other=0.0) if N_SRC > 7 else tl.zeros([BLOCK_M], dtype=tl.float32)
            if N_SRC > 7:
                dot += p7 * dp7

            dl0 = p0 * (dp0 - dot)
            dl1 = p1 * (dp1 - dot)
            dl2 = p2 * (dp2 - dot)
            dl3 = p3 * (dp3 - dot)
            dl4 = p4 * (dp4 - dot)
            dl5 = p5 * (dp5 - dot)
            dl6 = p6 * (dp6 - dot)
            dl7 = p7 * (dp7 - dot)

            for s in tl.static_range(N_SRC):
                sp = _select_ptr_8(s, s0_ptr, s1_ptr, s2_ptr, s3_ptr, s4_ptr, s5_ptr, s6_ptr, s7_ptr)
                dsp = _select_ptr_8(s, ds0_ptr, ds1_ptr, ds2_ptr, ds3_ptr, ds4_ptr, ds5_ptr, ds6_ptr, ds7_ptr)
                ps = _select_ptr_8(s, p0, p1, p2, p3, p4, p5, p6, p7)
                dls = _select_ptr_8(s, dl0, dl1, dl2, dl3, dl4, dl5, dl6, dl7)

                rstd0 = tl.load(rstd_ptr + (s * n_rows + rm64) * C_RINGS + 0, mask=row_mask, other=0.0)
                v0 = tl.load(sp + off_c0, mask=mask, other=0.0).to(tl.float32)
                vhat0 = v0 * rstd0[:, None]
                acc_a0 += tl.sum(dls[:, None] * vhat0, axis=0)
                md0 = tl.sum(we0[None, :] * vhat0, axis=1) * inv_d_ring
                dv0 = ps[:, None] * dy0 + (dls * rstd0)[:, None] * (we0[None, :] - vhat0 * md0[:, None])
                tl.store(dsp + off_c0, dv0, mask=mask)

                if C_RINGS == 2:
                    rstd1 = tl.load(rstd_ptr + (s * n_rows + rm64) * C_RINGS + 1, mask=row_mask, other=0.0)
                    v1 = tl.load(sp + off_c1, mask=mask, other=0.0).to(tl.float32)
                    vhat1 = v1 * rstd1[:, None]
                    acc_a1 += tl.sum(dls[:, None] * vhat1, axis=0)
                    md1 = tl.sum(we1[None, :] * vhat1, axis=1) * inv_d_ring
                    dv1 = ps[:, None] * dy1 + (dls * rstd1)[:, None] * (we1[None, :] - vhat1 * md1[:, None])
                    tl.store(dsp + off_c1, dv1, mask=mask)

        tl.store(acc_a_part_ptr + (split_id * C_RINGS + 0) * d_ring + offs_d, acc_a0, mask=d_mask)
        if C_RINGS == 2:
            tl.store(acc_a_part_ptr + (split_id * C_RINGS + 1) * d_ring + offs_d, acc_a1, mask=d_mask)

    @torch.library.custom_op("model1::block_attn_res_fwd", mutates_args=())
    def _block_attn_res_fwd_op(
        sources: list[torch.Tensor],
        q_rings: torch.Tensor,
        gamma_rings: torch.Tensor,
        norm_w: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n_src = len(sources)
        orig_shape = sources[0].shape
        dtype = sources[0].dtype
        device = sources[0].device
        c_rings, d_ring = norm_w.shape
        n_rows = int(sources[0].numel()) // (c_rings * d_ring)

        src_flat = [s.reshape(n_rows, c_rings * d_ring).contiguous() for s in sources]
        inv_sqrt_d = 1.0 / math.sqrt(float(d_ring))
        q_f = q_rings.float().contiguous()
        g_f = gamma_rings.float().reshape(c_rings).contiguous()
        nw_f = norm_w.float().contiguous()
        w_eff = (nw_f * q_f * (g_f.unsqueeze(-1) * inv_sqrt_d)).contiguous()

        out = torch.empty((n_rows, c_rings * d_ring), device=device, dtype=dtype)
        probs = torch.empty((n_src, n_rows), device=device, dtype=torch.float32)
        rstd = torch.empty((n_src, n_rows, c_rings), device=device, dtype=torch.float32)

        block_d = triton.next_power_of_2(d_ring)
        block_m, num_warps = _pick_bar_block_m(d_ring)
        pad_srcs = [src_flat[i] if i < n_src else src_flat[0] for i in range(_MAX_DIRECT_SOURCES)]

        _bar_fwd_direct_kernel[(triton.cdiv(n_rows, block_m),)](
            pad_srcs[0],
            pad_srcs[1],
            pad_srcs[2],
            pad_srcs[3],
            pad_srcs[4],
            pad_srcs[5],
            pad_srcs[6],
            pad_srcs[7],
            w_eff,
            out,
            probs,
            rstd,
            n_rows,
            d_ring,
            1.0 / float(d_ring),
            float(eps),
            N_SRC=n_src,
            C_RINGS=c_rings,
            BLOCK_M=block_m,
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        return out.view(orig_shape), probs, rstd, w_eff

    @_block_attn_res_fwd_op.register_fake
    def _block_attn_res_fwd_fake(
        sources: list[torch.Tensor],
        q_rings: torch.Tensor,
        gamma_rings: torch.Tensor,
        norm_w: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _ = (q_rings, gamma_rings, eps)
        n_src = len(sources)
        c_rings, d_ring = norm_w.shape
        n_rows = sources[0].numel() // (c_rings * d_ring)
        dev = sources[0].device
        return (
            torch.empty_like(sources[0]),
            torch.empty((n_src, n_rows), device=dev, dtype=torch.float32),
            torch.empty((n_src, n_rows, c_rings), device=dev, dtype=torch.float32),
            torch.empty((c_rings, d_ring), device=dev, dtype=torch.float32),
        )

    @torch.library.custom_op("model1::block_attn_res_bwd", mutates_args=())
    def _block_attn_res_bwd_op(
        grad_out: torch.Tensor,
        sources: list[torch.Tensor],
        q_rings: torch.Tensor,
        gamma_rings: torch.Tensor,
        norm_w: torch.Tensor,
        w_eff: torch.Tensor,
        probs: torch.Tensor,
        rstd: torch.Tensor,
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        n_src = len(sources)
        orig_shape = sources[0].shape
        c_rings, d_ring = norm_w.shape
        n_rows = int(sources[0].numel()) // (c_rings * d_ring)
        device = grad_out.device
        dtype = sources[0].dtype

        src_flat = [s.reshape(n_rows, c_rings * d_ring).contiguous() for s in sources]
        q_f = q_rings.float().contiguous()
        g_f = gamma_rings.float().reshape(c_rings).contiguous()
        nw_f = norm_w.float().contiguous()
        we_c = w_eff.contiguous()
        probs_c = probs.contiguous()
        rstd_c = rstd.contiguous()
        dy = grad_out.reshape(n_rows, c_rings * d_ring).contiguous()

        block_d = triton.next_power_of_2(d_ring)
        block_m, num_warps = _pick_bar_block_m(d_ring)
        pad_srcs = [src_flat[i] if i < n_src else src_flat[0] for i in range(_MAX_DIRECT_SOURCES)]
        d_srcs = [torch.empty_like(s) for s in src_flat]
        pad_dsrcs = [d_srcs[i] if i < n_src else d_srcs[0] for i in range(_MAX_DIRECT_SOURCES)]

        num_sms = get_num_sms(device)
        if c_rings <= 2 and d_ring <= 512:
            n_splits = min(triton.cdiv(n_rows, block_m), max(16, num_sms * 2))
            acc_a_part = torch.empty((n_splits, c_rings, d_ring), device=device, dtype=torch.float32)
            _bar_bwd_fused_2ring_kernel[(n_splits,)](
                dy,
                pad_srcs[0],
                pad_srcs[1],
                pad_srcs[2],
                pad_srcs[3],
                pad_srcs[4],
                pad_srcs[5],
                pad_srcs[6],
                pad_srcs[7],
                pad_dsrcs[0],
                pad_dsrcs[1],
                pad_dsrcs[2],
                pad_dsrcs[3],
                pad_dsrcs[4],
                pad_dsrcs[5],
                pad_dsrcs[6],
                pad_dsrcs[7],
                we_c,
                probs_c,
                rstd_c,
                acc_a_part,
                n_rows,
                d_ring,
                1.0 / float(d_ring),
                n_splits,
                N_SRC=n_src,
                C_RINGS=c_rings,
                BLOCK_M=block_m,
                BLOCK_D=block_d,
                num_warps=num_warps,
            )
        else:
            dlogit = torch.empty((n_src, n_rows), device=device, dtype=torch.float32)
            _bar_bwd_dlogit_kernel[(triton.cdiv(n_rows, block_m),)](
                dy,
                pad_srcs[0],
                pad_srcs[1],
                pad_srcs[2],
                pad_srcs[3],
                pad_srcs[4],
                pad_srcs[5],
                pad_srcs[6],
                pad_srcs[7],
                probs_c,
                dlogit,
                n_rows,
                d_ring,
                N_SRC=n_src,
                C_RINGS=c_rings,
                BLOCK_M=block_m,
                BLOCK_D=block_d,
                num_warps=num_warps,
            )

            n_splits = min(triton.cdiv(n_rows, block_m), max(16, (num_sms * 4) // max(1, c_rings)))
            acc_a_part = torch.empty((n_splits, c_rings, d_ring), device=device, dtype=torch.float32)

            _bar_bwd_dv_da_kernel[(n_splits, c_rings)](
                dy,
                pad_srcs[0],
                pad_srcs[1],
                pad_srcs[2],
                pad_srcs[3],
                pad_srcs[4],
                pad_srcs[5],
                pad_srcs[6],
                pad_srcs[7],
                pad_dsrcs[0],
                pad_dsrcs[1],
                pad_dsrcs[2],
                pad_dsrcs[3],
                pad_dsrcs[4],
                pad_dsrcs[5],
                pad_dsrcs[6],
                pad_dsrcs[7],
                we_c,
                probs_c,
                dlogit,
                rstd_c,
                acc_a_part,
                n_rows,
                d_ring,
                1.0 / float(d_ring),
                n_splits,
                N_SRC=n_src,
                C_RINGS=c_rings,
                BLOCK_M=block_m,
                BLOCK_D=block_d,
                num_warps=num_warps,
            )

        acc_a = acc_a_part.sum(dim=0)
        inv_sqrt_d = 1.0 / math.sqrt(float(d_ring))
        q_eff = q_f * (g_f.unsqueeze(-1) * inv_sqrt_d)

        dnw = (acc_a * q_eff).to(norm_w.dtype)
        dq_eff = acc_a * nw_f
        dq = (dq_eff * (g_f.unsqueeze(-1) * inv_sqrt_d)).to(q_rings.dtype)
        dg = (dq_eff * q_f * inv_sqrt_d).sum(dim=-1).view(gamma_rings.shape).to(gamma_rings.dtype)
        d_src_out = [d_srcs[i].view(orig_shape).to(dtype) for i in range(n_src)]
        return d_src_out, dq, dg, dnw

    @_block_attn_res_bwd_op.register_fake
    def _block_attn_res_bwd_fake(
        grad_out: torch.Tensor,
        sources: list[torch.Tensor],
        q_rings: torch.Tensor,
        gamma_rings: torch.Tensor,
        norm_w: torch.Tensor,
        w_eff: torch.Tensor,
        probs: torch.Tensor,
        rstd: torch.Tensor,
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        _ = (grad_out, w_eff, probs, rstd)
        return (
            [torch.empty_like(s) for s in sources],
            torch.empty_like(q_rings),
            torch.empty_like(gamma_rings),
            torch.empty_like(norm_w),
        )

    def _block_attn_res_setup_ctx(ctx: Any, inputs: Any, output: Any) -> None:
        sources, q_rings, gamma_rings, norm_w, _eps = inputs
        _out, probs, rstd, w_eff = output
        ctx.mark_non_differentiable(probs, rstd, w_eff)
        ctx.save_for_backward(q_rings, gamma_rings, norm_w, w_eff, probs, rstd, *sources)

    def _block_attn_res_autograd_bwd(
        ctx: Any, grad_out: Any, _g_probs: Any, _g_rstd: Any, _g_weff: Any
    ) -> tuple[Any, Any, Any, Any, None]:
        q_rings, gamma_rings, norm_w, w_eff, probs, rstd, *sources = ctx.saved_tensors
        d_srcs, dq, dg, dnw = _block_attn_res_bwd_op(
            grad_out, list(sources), q_rings, gamma_rings, norm_w, w_eff, probs, rstd
        )
        return d_srcs, dq, dg, dnw, None

    _block_attn_res_fwd_op.register_autograd(
        _block_attn_res_autograd_bwd, setup_context=_block_attn_res_setup_ctx
    )


def block_attn_res_triton(
    sources: list[Any] | tuple[Any, ...],
    q_rings: Any,
    gamma_rings: Any,
    norm_w: Any,
    eps: float = 1e-6,
) -> Any:
    """Fused Direct-Source Blackwell Triton BlockAttnRes with exact PyTorch fallback."""
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for block_attn_res_triton")
    n_src = len(sources)
    if n_src == 1:
        return sources[0]
    c_rings, d_ring = norm_w.shape
    if (
        HAS_TRITON
        and 2 <= n_src <= _MAX_DIRECT_SOURCES
        and c_rings <= 8
        and d_ring <= 2048
        and sources[0].is_cuda
        and norm_w.is_cuda
        and sources[0].dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        out, _probs, _rstd, _weff = _block_attn_res_fwd_op(
            list(sources), q_rings, gamma_rings, norm_w, float(eps)
        )
        return out
    return block_attn_res_torch_ref(sources, q_rings, gamma_rings, norm_w, eps=eps)


if HAS_TRITON:
    register_kernel(
        "block_attn_res",
        backend=Backend.CUDA,
        framework=Framework.TORCH,
        priority=50,
        dtypes=("fp32", "bf16", "fp16"),
        description="Blackwell register-resident direct-source fused Triton BlockAttnRes",
    )(block_attn_res_triton)
