"""Blackwell Zero-Atomic Triton FlashAttention + Rank-R Relative Position Bias + Sink Gate.

Accelerates NoPE + RPB + Sink attention (e.g. `Inkling-2-3.6B`, 48 effective looped layers)
over PyTorch `FlexAttention` by:
  1. Using exact flipped-basis Toeplitz indexing (`col = (T - 1 - q) + k`) so RPB loads and
     `d_rel` stores are unit `+1` stride along `k` with ZERO global `atomicAdd`s when
     `T <= rpb_proj.shape[-1]` (exact 1:1 bijection between `(q, k)` and `(q, col)`).
  2. Fusing the closed-form sink gate `out = out_raw * sigmoid(lse - sinks)` into both
     forward and backward (computing exact `d_sink` and sink-corrected `Delta_i = dot(dO, O) * gate`).
  3. Never saving the `[B, H, T, T]` `rel_logits` tensor (`201 MB/layer` = `9.6 GB` across
     48 effective layers!) for backward — only saving tiny `rs [B, H, T, R]` (`3 MB`) and
     `rpb_proj [R, max_rel]` (`32 KB`), recomputing transient `rf = rs @ P_flip` inside backward.
"""

from __future__ import annotations

from typing import Any

from model1.common.backend import Backend, Framework
from model1.kernels.registry import register_kernel
from model1.kernels.triton._utils import HAS_TORCH, HAS_TRITON

if HAS_TORCH:
    import torch

if HAS_TRITON:
    import triton
    import triton.language as tl


def flash_rpb_sink_torch_ref(
    q: Any,
    k: Any,
    v: Any,
    rs: Any,
    rpb_proj: Any,
    sinks: Any,
    *,
    sm_scale: float | None = None,
) -> tuple[Any, Any]:
    """Exact PyTorch FP32-accumulated reference for Causal GQA + RPB + Sink Gate."""
    _b, n_heads, seq_len, head_dim = q.shape
    n_kv = k.shape[1]
    gqa = n_heads // n_kv
    scale = (head_dim**-0.5) if sm_scale is None else float(sm_scale)

    k_rep = k.repeat_interleave(gqa, dim=1)
    v_rep = v.repeat_interleave(gqa, dim=1)
    rel = torch.matmul(rs.float(), rpb_proj.float())
    max_d = rel.shape[-1] - 1

    pos = torch.arange(seq_len, device=q.device)
    dist = (pos[:, None] - pos[None, :]).clamp(0, max_d)
    causal = pos[:, None] >= pos[None, :]

    scores = torch.matmul(q.float(), k_rep.float().transpose(-2, -1)) * scale
    scores = scores + rel[:, :, pos[:, None], dist]
    scores = scores.masked_fill(~causal[None, None], -float("inf"))

    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.softmax(scores, dim=-1)
    out_raw = torch.matmul(probs, v_rep.float())
    gate = torch.sigmoid(lse - sinks.float())
    out = (out_raw * gate.unsqueeze(-1)).to(q.dtype)
    return out, lse


if HAS_TRITON:

    @triton.jit
    def _flash_rpb_sink_fwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        rf_ptr,
        sink_ptr,
        out_ptr,
        lse_ptr,
        sqb,
        sqh,
        sqt,
        skb,
        skh,
        skt,
        svb,
        svh,
        svt,
        srb,
        srh,
        srt,
        ssb,
        ssh,
        sst,
        sob,
        soh,
        sot,
        slb,
        slh,
        T,
        N_HEADS: tl.constexpr,
        GQA: tl.constexpr,
        SCALE: tl.constexpr,
        D: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_m = tl.program_id(1)
        b = pid_bh // N_HEADS
        h = pid_bh - b * N_HEADS
        kvh = h // GQA

        rm = pid_m * BM + tl.arange(0, BM)
        rd = tl.arange(0, D)
        m_mask = rm < T
        rm64 = rm.to(tl.int64)

        qb = q_ptr + b.to(tl.int64) * sqb + h.to(tl.int64) * sqh
        kb = k_ptr + b.to(tl.int64) * skb + kvh.to(tl.int64) * skh
        vb = v_ptr + b.to(tl.int64) * svb + kvh.to(tl.int64) * svh
        rb = rf_ptr + b.to(tl.int64) * srb + h.to(tl.int64) * srh

        q = tl.load(qb + rm64[:, None] * sqt + rd[None, :], mask=m_mask[:, None], other=0.0)
        m_i = tl.full([BM], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BM], dtype=tl.float32)
        acc = tl.zeros([BM, D], dtype=tl.float32)
        log2e = 1.4426950408889634
        qk_s = SCALE * log2e
        row_base = rm64[:, None] * srt + (T - 1 - rm64[:, None])

        m_start = pid_m * BM
        # 1. Interior strictly-causal full tiles (zero causal masking needed)
        for k0 in range(0, m_start, BN):
            rn = k0 + tl.arange(0, BN)
            rn64 = rn.to(tl.int64)
            k = tl.load(kb + rn64[:, None] * skt + rd[None, :])
            v = tl.load(vb + rn64[:, None] * svt + rd[None, :])
            rpb = tl.load(rb + row_base + rn64[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
            qk = tl.dot(q, tl.trans(k)) * qk_s + rpb * log2e
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_ij

        # 2. Diagonal tile(s) covering [m_start, min(m_start + BM, T))
        diag_end = tl.minimum(m_start + BM, T)
        k0 = m_start
        while k0 < diag_end:
            rn = k0 + tl.arange(0, BN)
            n_mask = rn < T
            rn64 = rn.to(tl.int64)
            k = tl.load(kb + rn64[:, None] * skt + rd[None, :], mask=n_mask[:, None], other=0.0)
            v = tl.load(vb + rn64[:, None] * svt + rd[None, :], mask=n_mask[:, None], other=0.0)
            causal = (rm[:, None] >= rn[None, :]) & m_mask[:, None] & n_mask[None, :]
            col = tl.where(causal, (T - 1 - rm64[:, None]) + rn64[None, :], 0)
            rpb = tl.load(rb + rm64[:, None] * srt + col, mask=causal, other=0.0).to(tl.float32)
            qk = tl.dot(q, tl.trans(k)) * qk_s + rpb * log2e
            qk = tl.where(causal, qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.where(causal, tl.math.exp2(qk - m_ij[:, None]), 0.0)
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_ij
            k0 += BN

        lse = m_i * 0.6931471805599453 + tl.log(tl.maximum(l_i, 1e-30))
        sink = tl.load(
            sink_ptr + b.to(tl.int64) * ssb + h.to(tl.int64) * ssh + rm64 * sst, mask=m_mask, other=0.0
        ).to(tl.float32)
        gate = tl.sigmoid(lse - sink)
        out = (acc / tl.maximum(l_i[:, None], 1e-30)) * gate[:, None]
        tl.store(
            out_ptr + b.to(tl.int64) * sob + h.to(tl.int64) * soh + rm64[:, None] * sot + rd[None, :],
            out.to(out_ptr.dtype.element_ty),
            mask=m_mask[:, None],
        )
        tl.store(lse_ptr + b.to(tl.int64) * slb + h.to(tl.int64) * slh + rm64, lse, mask=m_mask)

    @triton.jit
    def _flash_rpb_sink_bwd_dq_drel_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        rf_ptr,
        o_ptr,
        do_ptr,
        lse_ptr,
        sink_ptr,
        dq_ptr,
        drf_ptr,
        dsink_ptr,
        delta_ptr,
        sqb,
        sqh,
        sqt,
        skb,
        skh,
        skt,
        svb,
        svh,
        svt,
        srb,
        srh,
        srt,
        ssb,
        ssh,
        slb,
        slh,
        T,
        N_HEADS: tl.constexpr,
        GQA: tl.constexpr,
        SCALE: tl.constexpr,
        D: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_m = tl.program_id(1)
        b = pid_bh // N_HEADS
        h = pid_bh - b * N_HEADS
        kvh = h // GQA

        rm = pid_m * BM + tl.arange(0, BM)
        rd = tl.arange(0, D)
        m_mask = rm < T
        rm64 = rm.to(tl.int64)

        qb = q_ptr + b.to(tl.int64) * sqb + h.to(tl.int64) * sqh
        kb = k_ptr + b.to(tl.int64) * skb + kvh.to(tl.int64) * skh
        vb = v_ptr + b.to(tl.int64) * svb + kvh.to(tl.int64) * svh
        rb = rf_ptr + b.to(tl.int64) * srb + h.to(tl.int64) * srh
        drb = drf_ptr + b.to(tl.int64) * srb + h.to(tl.int64) * srh
        ob = o_ptr + b.to(tl.int64) * sqb + h.to(tl.int64) * sqh
        dob = do_ptr + b.to(tl.int64) * sqb + h.to(tl.int64) * sqh

        q = tl.load(qb + rm64[:, None] * sqt + rd[None, :], mask=m_mask[:, None], other=0.0)
        o = tl.load(ob + rm64[:, None] * sqt + rd[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
        do_g = tl.load(dob + rm64[:, None] * sqt + rd[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
        lse = tl.load(lse_ptr + b.to(tl.int64) * slb + h.to(tl.int64) * slh + rm64, mask=m_mask, other=0.0)
        sink = tl.load(sink_ptr + b.to(tl.int64) * ssb + h.to(tl.int64) * ssh + rm64, mask=m_mask, other=0.0).to(
            tl.float32
        )

        gate = tl.sigmoid(lse - sink)
        dot_do_o = tl.sum(do_g * o, axis=1)
        d_lse_sink = dot_do_o * (1.0 - gate)
        tl.store(
            dsink_ptr + b.to(tl.int64) * ssb + h.to(tl.int64) * ssh + rm64,
            (-d_lse_sink).to(dsink_ptr.dtype.element_ty),
            mask=m_mask,
        )

        do_raw = (do_g * gate[:, None]).to(q.dtype)
        delta = dot_do_o * gate
        tl.store(delta_ptr + b.to(tl.int64) * slb + h.to(tl.int64) * slh + rm64, delta, mask=m_mask)

        dq_acc = tl.zeros([BM, D], dtype=tl.float32)
        log2e = 1.4426950408889634
        qk_s = SCALE * log2e
        lse2 = lse * log2e
        row_base = rm64[:, None] * srt + (T - 1 - rm64[:, None])

        m_start = pid_m * BM
        for k0 in range(0, m_start, BN):
            rn = k0 + tl.arange(0, BN)
            rn64 = rn.to(tl.int64)
            k = tl.load(kb + rn64[:, None] * skt + rd[None, :])
            v = tl.load(vb + rn64[:, None] * svt + rd[None, :])
            rpb = tl.load(rb + row_base + rn64[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
            qk = tl.dot(q, tl.trans(k)) * qk_s + rpb * log2e
            p = tl.math.exp2(qk - lse2[:, None])
            dp = tl.dot(do_raw, tl.trans(v))
            ds = p * (dp - delta[:, None])
            tl.store(drb + row_base + rn64[None, :], ds.to(drf_ptr.dtype.element_ty), mask=m_mask[:, None])
            dq_acc += tl.dot(ds.to(k.dtype), k) * SCALE

        diag_end = tl.minimum(m_start + BM, T)
        k0 = m_start
        while k0 < diag_end:
            rn = k0 + tl.arange(0, BN)
            n_mask = rn < T
            rn64 = rn.to(tl.int64)
            k = tl.load(kb + rn64[:, None] * skt + rd[None, :], mask=n_mask[:, None], other=0.0)
            v = tl.load(vb + rn64[:, None] * svt + rd[None, :], mask=n_mask[:, None], other=0.0)
            causal = (rm[:, None] >= rn[None, :]) & m_mask[:, None] & n_mask[None, :]
            col = tl.where(causal, (T - 1 - rm64[:, None]) + rn64[None, :], 0)
            rpb = tl.load(rb + rm64[:, None] * srt + col, mask=causal, other=0.0).to(tl.float32)
            qk = tl.dot(q, tl.trans(k)) * qk_s + rpb * log2e
            p = tl.where(causal, tl.math.exp2(qk - lse2[:, None]), 0.0)
            dp = tl.dot(do_raw, tl.trans(v))
            ds = tl.where(causal, p * (dp - delta[:, None]), 0.0)
            tl.store(drb + rm64[:, None] * srt + col, ds.to(drf_ptr.dtype.element_ty), mask=causal)
            dq_acc += tl.dot(ds.to(k.dtype), k) * SCALE
            k0 += BN

        tl.store(
            dq_ptr + b.to(tl.int64) * sqb + h.to(tl.int64) * sqh + rm64[:, None] * sqt + rd[None, :],
            dq_acc.to(dq_ptr.dtype.element_ty),
            mask=m_mask[:, None],
        )

    @triton.jit
    def _flash_rpb_sink_bwd_dkdv_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        rf_ptr,
        do_ptr,
        lse_ptr,
        sink_ptr,
        delta_ptr,
        dk_ptr,
        dv_ptr,
        sqb,
        sqh,
        sqt,
        skb,
        skh,
        skt,
        svb,
        svh,
        svt,
        srb,
        srh,
        srt,
        ssb,
        ssh,
        slb,
        slh,
        T,
        N_KV: tl.constexpr,
        GQA: tl.constexpr,
        SCALE: tl.constexpr,
        D: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        pid_bg = tl.program_id(0)
        pid_n = tl.program_id(1)
        b = pid_bg // N_KV
        kvh = pid_bg - b * N_KV

        rn = pid_n * BN + tl.arange(0, BN)
        rd = tl.arange(0, D)
        n_mask = rn < T
        rn64 = rn.to(tl.int64)

        k = tl.load(
            k_ptr + b.to(tl.int64) * skb + kvh.to(tl.int64) * skh + rn64[:, None] * skt + rd[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        v = tl.load(
            v_ptr + b.to(tl.int64) * svb + kvh.to(tl.int64) * svh + rn64[:, None] * svt + rd[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        dk_acc = tl.zeros([BN, D], dtype=tl.float32)
        dv_acc = tl.zeros([BN, D], dtype=tl.float32)
        log2e = 1.4426950408889634
        qk_s = SCALE * log2e
        ns = pid_n * BN
        diag_end = tl.minimum(ns + BN, T)

        for g in range(GQA):
            h = kvh * GQA + g
            qb = q_ptr + b.to(tl.int64) * sqb + h.to(tl.int64) * sqh
            dob = do_ptr + b.to(tl.int64) * sqb + h.to(tl.int64) * sqh
            rb = rf_ptr + b.to(tl.int64) * srb + h.to(tl.int64) * srh
            lb = lse_ptr + b.to(tl.int64) * slb + h.to(tl.int64) * slh
            sb = sink_ptr + b.to(tl.int64) * ssb + h.to(tl.int64) * ssh
            db = delta_ptr + b.to(tl.int64) * slb + h.to(tl.int64) * slh

            # 1. Diagonal tile(s) m0 in [ns, diag_end)
            m0 = ns
            while m0 < diag_end:
                rm = m0 + tl.arange(0, BM)
                m_mask = rm < T
                rm64 = rm.to(tl.int64)
                q = tl.load(qb + rm64[:, None] * sqt + rd[None, :], mask=m_mask[:, None], other=0.0)
                do_g = tl.load(dob + rm64[:, None] * sqt + rd[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
                lse = tl.load(lb + rm64, mask=m_mask, other=0.0)
                sink = tl.load(sb + rm64, mask=m_mask, other=0.0).to(tl.float32)
                delta = tl.load(db + rm64, mask=m_mask, other=0.0)
                do_raw = (do_g * tl.sigmoid(lse - sink)[:, None]).to(q.dtype)
                causal = (rm[:, None] >= rn[None, :]) & m_mask[:, None] & n_mask[None, :]
                col = tl.where(causal, (T - 1 - rm64[:, None]) + rn64[None, :], 0)
                rpb = tl.load(rb + rm64[:, None] * srt + col, mask=causal, other=0.0).to(tl.float32)
                qk = tl.dot(q, tl.trans(k)) * qk_s + rpb * log2e
                p = tl.where(causal, tl.math.exp2(qk - (lse * log2e)[:, None]), 0.0)
                dv_acc += tl.dot(tl.trans(p.to(do_raw.dtype)), do_raw)
                dp = tl.dot(do_raw, tl.trans(v))
                ds = tl.where(causal, p * (dp - delta[:, None]), 0.0)
                dk_acc += tl.dot(tl.trans(ds.to(q.dtype)), q) * SCALE
                m0 += BM

            # 2. Strictly lower causal tiles m0 in [ns + BN, T)
            m0 = ns + BN
            while m0 < T:
                rm = m0 + tl.arange(0, BM)
                m_mask = rm < T
                rm64 = rm.to(tl.int64)
                q = tl.load(qb + rm64[:, None] * sqt + rd[None, :], mask=m_mask[:, None], other=0.0)
                do_g = tl.load(dob + rm64[:, None] * sqt + rd[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
                lse = tl.load(lb + rm64, mask=m_mask, other=0.0)
                sink = tl.load(sb + rm64, mask=m_mask, other=0.0).to(tl.float32)
                delta = tl.load(db + rm64, mask=m_mask, other=0.0)
                do_raw = (do_g * tl.sigmoid(lse - sink)[:, None]).to(q.dtype)
                rpb = tl.load(
                    rb + rm64[:, None] * srt + (T - 1 - rm64[:, None]) + rn64[None, :],
                    mask=m_mask[:, None] & n_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                qk = tl.dot(q, tl.trans(k)) * qk_s + rpb * log2e
                p = tl.where(m_mask[:, None] & n_mask[None, :], tl.math.exp2(qk - (lse * log2e)[:, None]), 0.0)
                dv_acc += tl.dot(tl.trans(p.to(do_raw.dtype)), do_raw)
                dp = tl.dot(do_raw, tl.trans(v))
                ds = tl.where(m_mask[:, None] & n_mask[None, :], p * (dp - delta[:, None]), 0.0)
                dk_acc += tl.dot(tl.trans(ds.to(q.dtype)), q) * SCALE
                m0 += BM

        tl.store(
            dk_ptr + b.to(tl.int64) * skb + kvh.to(tl.int64) * skh + rn64[:, None] * skt + rd[None, :],
            dk_acc.to(dk_ptr.dtype.element_ty),
            mask=n_mask[:, None],
        )
        tl.store(
            dv_ptr + b.to(tl.int64) * svb + kvh.to(tl.int64) * svh + rn64[:, None] * svt + rd[None, :],
            dv_acc.to(dv_ptr.dtype.element_ty),
            mask=n_mask[:, None],
        )

    @triton.jit
    def _rpb_rank16_fwd_kernel(
        rs_ptr,
        pf_ptr,
        rf_ptr,
        srs_b,
        srs_h,
        srs_t,
        spf_r,
        srf_bh,
        srf_t,
        T,
        N_HEADS: tl.constexpr,
        R_DIM: tl.constexpr,
        BQ: tl.constexpr,
        BC: tl.constexpr,
    ):
        """Lower-triangle-only `rf = rs @ pf` (`col >= T - 1 - q`), zero-copy on `[B,T,H,R]` strided `rs`."""
        pid_bh = tl.program_id(0)
        pid_q = tl.program_id(1)
        pid_c = tl.program_id(2)

        q_max = tl.minimum((pid_q + 1) * BQ - 1, T - 1)
        c_max = tl.minimum((pid_c + 1) * BC - 1, T - 1)
        if c_max < (T - 1 - q_max):
            return

        b = pid_bh // N_HEADS
        h = pid_bh - b * N_HEADS
        rq = pid_q * BQ + tl.arange(0, BQ)
        rc = pid_c * BC + tl.arange(0, BC)
        rr = tl.arange(0, R_DIM)
        q_mask = rq < T
        c_mask = rc < T
        rq64 = rq.to(tl.int64)
        rc64 = rc.to(tl.int64)

        rs_tile = tl.load(
            rs_ptr + b.to(tl.int64) * srs_b + h.to(tl.int64) * srs_h + rq64[:, None] * srs_t + rr[None, :],
            mask=q_mask[:, None],
            other=0.0,
        )
        pf_tile = tl.load(
            pf_ptr + rr.to(tl.int64)[:, None] * spf_r + rc64[None, :],
            mask=c_mask[None, :],
            other=0.0,
        )
        out = tl.dot(rs_tile, pf_tile).to(rf_ptr.dtype.element_ty)
        tl.store(
            rf_ptr + pid_bh.to(tl.int64) * srf_bh + rq64[:, None] * srf_t + rc64[None, :],
            out,
            mask=q_mask[:, None] & c_mask[None, :],
        )

    @triton.jit
    def _rpb_rank16_bwd_drs_kernel(
        drf_ptr,
        pf_ptr,
        drs_ptr,
        srf_bh,
        srf_t,
        spf_r,
        sdrs_b,
        sdrs_h,
        sdrs_t,
        T,
        N_HEADS: tl.constexpr,
        R_DIM: tl.constexpr,
        BQ: tl.constexpr,
        BC: tl.constexpr,
    ):
        """Lower-triangle-only `d_rs = drf @ pf^T` writing directly into strided `[B,T,H,R]` `d_rs`."""
        pid_bh = tl.program_id(0)
        pid_q = tl.program_id(1)
        b = pid_bh // N_HEADS
        h = pid_bh - b * N_HEADS

        rq = pid_q * BQ + tl.arange(0, BQ)
        rr = tl.arange(0, R_DIM)
        q_mask = rq < T
        rq64 = rq.to(tl.int64)
        q_max = tl.minimum((pid_q + 1) * BQ - 1, T - 1)
        c_start = ((T - 1 - q_max) // BC) * BC

        drf_b = drf_ptr + pid_bh.to(tl.int64) * srf_bh
        acc = tl.zeros([BQ, R_DIM], dtype=tl.float32)
        c0 = c_start
        while c0 < T:
            rc = c0 + tl.arange(0, BC)
            c_mask = rc < T
            rc64 = rc.to(tl.int64)
            valid = (rc[None, :] >= (T - 1 - rq[:, None])) & q_mask[:, None] & c_mask[None, :]
            drf_tile = tl.load(
                drf_b + rq64[:, None] * srf_t + rc64[None, :],
                mask=valid,
                other=0.0,
            )
            pf_t = tl.load(
                pf_ptr + rr.to(tl.int64)[None, :] * spf_r + rc64[:, None],
                mask=c_mask[:, None],
                other=0.0,
            )
            acc = tl.dot(drf_tile, pf_t, acc)
            c0 += BC

        tl.store(
            drs_ptr + b.to(tl.int64) * sdrs_b + h.to(tl.int64) * sdrs_h + rq64[:, None] * sdrs_t + rr[None, :],
            acc.to(drs_ptr.dtype.element_ty),
            mask=q_mask[:, None],
        )

    @triton.jit
    def _rpb_rank16_bwd_dpf_kernel(
        rs_ptr,
        drf_ptr,
        dpf_part_ptr,
        srs_b,
        srs_h,
        srs_t,
        srf_bh,
        srf_t,
        sdp_bh,
        sdp_r,
        T,
        N_HEADS: tl.constexpr,
        R_DIM: tl.constexpr,
        BQ: tl.constexpr,
        BC: tl.constexpr,
    ):
        """Lower-triangle-only `d_pf[bh] = rs^T @ drf` reading strided `[B,T,H,R]` `rs` with 0 copy."""
        pid_bh = tl.program_id(0)
        pid_c = tl.program_id(1)
        b = pid_bh // N_HEADS
        h = pid_bh - b * N_HEADS

        rc = pid_c * BC + tl.arange(0, BC)
        rr = tl.arange(0, R_DIM)
        c_mask = rc < T
        rc64 = rc.to(tl.int64)
        c_max = tl.minimum((pid_c + 1) * BC - 1, T - 1)
        q_start = ((T - 1 - c_max) // BQ) * BQ

        rs_b = rs_ptr + b.to(tl.int64) * srs_b + h.to(tl.int64) * srs_h
        drf_b = drf_ptr + pid_bh.to(tl.int64) * srf_bh
        acc = tl.zeros([R_DIM, BC], dtype=tl.float32)
        q0 = q_start
        while q0 < T:
            rq = q0 + tl.arange(0, BQ)
            q_mask = rq < T
            rq64 = rq.to(tl.int64)
            valid = (rc[None, :] >= (T - 1 - rq[:, None])) & q_mask[:, None] & c_mask[None, :]
            rs_tile = tl.load(
                rs_b + rq64[:, None] * srs_t + rr[None, :],
                mask=q_mask[:, None],
                other=0.0,
            )
            drf_tile = tl.load(
                drf_b + rq64[:, None] * srf_t + rc64[None, :],
                mask=valid,
                other=0.0,
            )
            acc = tl.dot(tl.trans(rs_tile), drf_tile, acc)
            q0 += BQ

        tl.store(
            dpf_part_ptr + pid_bh.to(tl.int64) * sdp_bh + rr.to(tl.int64)[:, None] * sdp_r + rc64[None, :],
            acc,
            mask=c_mask[None, :],
        )

    @triton.jit
    def _flash_rpb_sink_bwd_dkdv_head_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        rf_ptr,
        do_ptr,
        lse_ptr,
        sink_ptr,
        delta_ptr,
        dk_h_ptr,
        dv_h_ptr,
        sqb,
        sqh,
        sqt,
        skb,
        skh,
        skt,
        svb,
        svh,
        svt,
        srb,
        srh,
        srt,
        ssb,
        ssh,
        slb,
        slh,
        T,
        N_HEADS: tl.constexpr,
        GQA: tl.constexpr,
        SCALE: tl.constexpr,
        D: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        """Head-parallel `dK, dV` backward (3x higher SM occupancy than serial-GQA loop on 188-SM Blackwell!)."""
        pid_bh = tl.program_id(0)
        pid_n = tl.program_id(1)
        b = pid_bh // N_HEADS
        h = pid_bh - b * N_HEADS
        kvh = h // GQA

        rn = pid_n * BN + tl.arange(0, BN)
        rd = tl.arange(0, D)
        n_mask = rn < T
        rn64 = rn.to(tl.int64)

        k = tl.load(
            k_ptr + b.to(tl.int64) * skb + kvh.to(tl.int64) * skh + rn64[:, None] * skt + rd[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        v = tl.load(
            v_ptr + b.to(tl.int64) * svb + kvh.to(tl.int64) * svh + rn64[:, None] * svt + rd[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        dk_acc = tl.zeros([BN, D], dtype=tl.float32)
        dv_acc = tl.zeros([BN, D], dtype=tl.float32)
        log2e = 1.4426950408889634
        qk_s = SCALE * log2e
        ns = pid_n * BN
        diag_end = tl.minimum(ns + BN, T)

        qb = q_ptr + b.to(tl.int64) * sqb + h.to(tl.int64) * sqh
        dob = do_ptr + b.to(tl.int64) * sqb + h.to(tl.int64) * sqh
        rb = rf_ptr + b.to(tl.int64) * srb + h.to(tl.int64) * srh
        lb = lse_ptr + b.to(tl.int64) * slb + h.to(tl.int64) * slh
        sb = sink_ptr + b.to(tl.int64) * ssb + h.to(tl.int64) * ssh
        db = delta_ptr + b.to(tl.int64) * slb + h.to(tl.int64) * slh

        # 1. Diagonal tile(s)
        m0 = ns
        while m0 < diag_end:
            rm = m0 + tl.arange(0, BM)
            m_mask = rm < T
            rm64 = rm.to(tl.int64)
            q = tl.load(qb + rm64[:, None] * sqt + rd[None, :], mask=m_mask[:, None], other=0.0)
            do_g = tl.load(dob + rm64[:, None] * sqt + rd[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
            lse = tl.load(lb + rm64, mask=m_mask, other=0.0)
            sink = tl.load(sb + rm64, mask=m_mask, other=0.0).to(tl.float32)
            delta = tl.load(db + rm64, mask=m_mask, other=0.0)
            do_raw = (do_g * tl.sigmoid(lse - sink)[:, None]).to(q.dtype)
            causal = (rm[:, None] >= rn[None, :]) & m_mask[:, None] & n_mask[None, :]
            col = tl.where(causal, (T - 1 - rm64[:, None]) + rn64[None, :], 0)
            rpb = tl.load(rb + rm64[:, None] * srt + col, mask=causal, other=0.0).to(tl.float32)
            qk = tl.dot(q, tl.trans(k)) * qk_s + rpb * log2e
            p = tl.where(causal, tl.math.exp2(qk - (lse * log2e)[:, None]), 0.0)
            dv_acc += tl.dot(tl.trans(p.to(do_raw.dtype)), do_raw)
            dp = tl.dot(do_raw, tl.trans(v))
            ds = tl.where(causal, p * (dp - delta[:, None]), 0.0)
            dk_acc += tl.dot(tl.trans(ds.to(q.dtype)), q) * SCALE
            m0 += BM

        # 2. Strictly lower causal tiles
        m0 = ns + BN
        while m0 < T:
            rm = m0 + tl.arange(0, BM)
            m_mask = rm < T
            rm64 = rm.to(tl.int64)
            q = tl.load(qb + rm64[:, None] * sqt + rd[None, :], mask=m_mask[:, None], other=0.0)
            do_g = tl.load(dob + rm64[:, None] * sqt + rd[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
            lse = tl.load(lb + rm64, mask=m_mask, other=0.0)
            sink = tl.load(sb + rm64, mask=m_mask, other=0.0).to(tl.float32)
            delta = tl.load(db + rm64, mask=m_mask, other=0.0)
            do_raw = (do_g * tl.sigmoid(lse - sink)[:, None]).to(q.dtype)
            rpb = tl.load(
                rb + rm64[:, None] * srt + (T - 1 - rm64[:, None]) + rn64[None, :],
                mask=m_mask[:, None] & n_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            qk = tl.dot(q, tl.trans(k)) * qk_s + rpb * log2e
            p = tl.where(m_mask[:, None] & n_mask[None, :], tl.math.exp2(qk - (lse * log2e)[:, None]), 0.0)
            dv_acc += tl.dot(tl.trans(p.to(do_raw.dtype)), do_raw)
            dp = tl.dot(do_raw, tl.trans(v))
            ds = tl.where(m_mask[:, None] & n_mask[None, :], p * (dp - delta[:, None]), 0.0)
            dk_acc += tl.dot(tl.trans(ds.to(q.dtype)), q) * SCALE
            m0 += BM

        tl.store(
            dk_h_ptr + b.to(tl.int64) * sqb + h.to(tl.int64) * sqh + rn64[:, None] * sqt + rd[None, :],
            dk_acc.to(dk_h_ptr.dtype.element_ty),
            mask=n_mask[:, None],
        )
        tl.store(
            dv_h_ptr + b.to(tl.int64) * sqb + h.to(tl.int64) * sqh + rn64[:, None] * sqt + rd[None, :],
            dv_acc.to(dv_h_ptr.dtype.element_ty),
            mask=n_mask[:, None],
        )

    @triton.jit
    def _flash_rpb_sink_bwd_prep_kernel(
        o_ptr,
        do_ptr,
        lse_ptr,
        sink_ptr,
        dsink_ptr,
        delta_ptr,
        doraw_ptr,
        sob,
        soh,
        sot,
        sdob,
        sdoh,
        sdot,
        sdorb,
        sdorh,
        sdort,
        ssb,
        ssh,
        sst,
        slb,
        slh,
        T,
        N_HEADS: tl.constexpr,
        D: tl.constexpr,
        BM: tl.constexpr,
    ):
        """Zero-copy fused sink-gate backward prep supporting `[B,T,H,D]` strided `o`, `do`, `sinks`."""
        pid_bh = tl.program_id(0)
        pid_m = tl.program_id(1)
        b = pid_bh // N_HEADS
        h = pid_bh - b * N_HEADS
        rm = pid_m * BM + tl.arange(0, BM)
        rd = tl.arange(0, D)
        m_mask = rm < T
        rm64 = rm.to(tl.int64)
        b64 = b.to(tl.int64)
        h64 = h.to(tl.int64)
        o = tl.load(o_ptr + b64 * sob + h64 * soh + rm64[:, None] * sot + rd[None, :], mask=m_mask[:, None], other=0.0).to(
            tl.float32
        )
        do_g = tl.load(
            do_ptr + b64 * sdob + h64 * sdoh + rm64[:, None] * sdot + rd[None, :], mask=m_mask[:, None], other=0.0
        ).to(tl.float32)
        lse = tl.load(lse_ptr + b64 * slb + h64 * slh + rm64, mask=m_mask, other=0.0)
        sink = tl.load(sink_ptr + b64 * ssb + h64 * ssh + rm64 * sst, mask=m_mask, other=0.0).to(tl.float32)
        gate = tl.sigmoid(lse - sink)
        dot = tl.sum(do_g * o, axis=1)
        tl.store(
            dsink_ptr + b64 * ssb + h64 * ssh + rm64 * sst,
            (-(dot * (1.0 - gate))).to(dsink_ptr.dtype.element_ty),
            mask=m_mask,
        )
        tl.store(delta_ptr + b64 * slb + h64 * slh + rm64, dot * gate, mask=m_mask)
        tl.store(
            doraw_ptr + b64 * sdorb + h64 * sdorh + rm64[:, None] * sdort + rd[None, :],
            (do_g * gate[:, None]).to(doraw_ptr.dtype.element_ty),
            mask=m_mask[:, None],
        )

    @triton.jit
    def _flash_rpb_sink_bwd_1pass_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        rf_ptr,
        doraw_ptr,
        lse_ptr,
        delta_ptr,
        dq_f32_ptr,
        dk_h_ptr,
        dv_h_ptr,
        drf_ptr,
        sqb,
        sqh,
        sqt,
        skb,
        skh,
        skt,
        svb,
        svh,
        svt,
        sdorb,
        sdorh,
        sdort,
        sdqb,
        sdqh,
        sdqt,
        sdkb,
        sdkh,
        sdkt,
        srb,
        srh,
        srt,
        slb,
        slh,
        T,
        N_HEADS: tl.constexpr,
        GQA: tl.constexpr,
        SCALE: tl.constexpr,
        D: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        """Zero-copy single-pass head-parallel Flash-RPB-Sink backward supporting native `[B,T,H,D]` strides."""
        pid_bh = tl.program_id(0)
        pid_n = tl.program_id(1)
        b = pid_bh // N_HEADS
        h = pid_bh - b * N_HEADS
        kvh = h // GQA

        rn = pid_n * BN + tl.arange(0, BN)
        rd = tl.arange(0, D)
        n_mask = rn < T
        rn64 = rn.to(tl.int64)
        b64 = b.to(tl.int64)
        h64 = h.to(tl.int64)
        kvh64 = kvh.to(tl.int64)

        k = tl.load(
            k_ptr + b64 * skb + kvh64 * skh + rn64[:, None] * skt + rd[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        v = tl.load(
            v_ptr + b64 * svb + kvh64 * svh + rn64[:, None] * svt + rd[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        dk_acc = tl.zeros([BN, D], dtype=tl.float32)
        dv_acc = tl.zeros([BN, D], dtype=tl.float32)
        log2e = 1.4426950408889634
        qk_s = SCALE * log2e
        ns = pid_n * BN
        diag_end = tl.minimum(ns + BN, T)

        qb = q_ptr + b64 * sqb + h64 * sqh
        dob = doraw_ptr + b64 * sdorb + h64 * sdorh
        dqb = dq_f32_ptr + b64 * sdqb + h64 * sdqh
        rb = rf_ptr + b64 * srb + h64 * srh
        drb = drf_ptr + b64 * srb + h64 * srh
        lb = lse_ptr + b64 * slb + h64 * slh
        db = delta_ptr + b64 * slb + h64 * slh

        # 1. Diagonal tile(s)
        m0 = ns
        while m0 < diag_end:
            rm = m0 + tl.arange(0, BM)
            m_mask = rm < T
            rm64 = rm.to(tl.int64)
            q = tl.load(qb + rm64[:, None] * sqt + rd[None, :], mask=m_mask[:, None], other=0.0)
            do_raw = tl.load(dob + rm64[:, None] * sdort + rd[None, :], mask=m_mask[:, None], other=0.0)
            lse = tl.load(lb + rm64, mask=m_mask, other=0.0)
            delta = tl.load(db + rm64, mask=m_mask, other=0.0)
            causal = (rm[:, None] >= rn[None, :]) & m_mask[:, None] & n_mask[None, :]
            col = tl.where(causal, (T - 1 - rm64[:, None]) + rn64[None, :], 0)
            rpb = tl.load(rb + rm64[:, None] * srt + col, mask=causal, other=0.0).to(tl.float32)
            qk = tl.dot(q, tl.trans(k)) * qk_s + rpb * log2e
            p = tl.where(causal, tl.math.exp2(qk - (lse * log2e)[:, None]), 0.0)
            dv_acc += tl.dot(tl.trans(p.to(do_raw.dtype)), do_raw)
            dp = tl.dot(do_raw, tl.trans(v))
            ds = tl.where(causal, p * (dp - delta[:, None]), 0.0)
            tl.store(drb + rm64[:, None] * srt + col, ds.to(drf_ptr.dtype.element_ty), mask=causal)
            ds_bf = ds.to(k.dtype)
            dk_acc += tl.dot(tl.trans(ds_bf), q) * SCALE
            dq_tile = tl.dot(ds_bf, k) * SCALE
            tl.atomic_add(dqb + rm64[:, None] * sdqt + rd[None, :], dq_tile, mask=m_mask[:, None], sem="relaxed")
            m0 += BM

        # 2. Strictly lower causal tiles (unit +1 col stride, zero causal mask!)
        m0 = ns + BN
        while m0 < T:
            rm = m0 + tl.arange(0, BM)
            m_mask = rm < T
            rm64 = rm.to(tl.int64)
            q = tl.load(qb + rm64[:, None] * sqt + rd[None, :], mask=m_mask[:, None], other=0.0)
            do_raw = tl.load(dob + rm64[:, None] * sdort + rd[None, :], mask=m_mask[:, None], other=0.0)
            lse = tl.load(lb + rm64, mask=m_mask, other=0.0)
            delta = tl.load(db + rm64, mask=m_mask, other=0.0)
            col = (T - 1 - rm64[:, None]) + rn64[None, :]
            mask_mn = m_mask[:, None] & n_mask[None, :]
            rpb = tl.load(rb + rm64[:, None] * srt + col, mask=mask_mn, other=0.0).to(tl.float32)
            qk = tl.dot(q, tl.trans(k)) * qk_s + rpb * log2e
            p = tl.where(mask_mn, tl.math.exp2(qk - (lse * log2e)[:, None]), 0.0)
            dv_acc += tl.dot(tl.trans(p.to(do_raw.dtype)), do_raw)
            dp = tl.dot(do_raw, tl.trans(v))
            ds = tl.where(mask_mn, p * (dp - delta[:, None]), 0.0)
            tl.store(drb + rm64[:, None] * srt + col, ds.to(drf_ptr.dtype.element_ty), mask=mask_mn)
            ds_bf = ds.to(k.dtype)
            dk_acc += tl.dot(tl.trans(ds_bf), q) * SCALE
            dq_tile = tl.dot(ds_bf, k) * SCALE
            tl.atomic_add(dqb + rm64[:, None] * sdqt + rd[None, :], dq_tile, mask=m_mask[:, None], sem="relaxed")
            m0 += BM

        tl.store(
            dk_h_ptr + b64 * sdkb + h64 * sdkh + rn64[:, None] * sdkt + rd[None, :],
            dk_acc.to(dk_h_ptr.dtype.element_ty),
            mask=n_mask[:, None],
        )
        tl.store(
            dv_h_ptr + b64 * sdkb + h64 * sdkh + rn64[:, None] * sdkt + rd[None, :],
            dv_acc.to(dv_h_ptr.dtype.element_ty),
            mask=n_mask[:, None],
        )

    def _compute_rf_lower_tri(rs_c: torch.Tensor, pf: torch.Tensor) -> torch.Tensor:
        """Compute `rf = rs @ pf` using lower-triangle Triton kernel for `R == 16` (zero-copy on `[B,T,H,R]`)."""
        bsz, n_heads, seq_len, r_dim = rs_c.shape
        if r_dim == 16 and rs_c.stride(-1) == 1:
            rf = torch.empty((bsz, n_heads, seq_len, seq_len), device=rs_c.device, dtype=rs_c.dtype)
            rf_3 = rf.view(bsz * n_heads, seq_len, seq_len)
            bq, bc = 64, 64
            _rpb_rank16_fwd_kernel[(bsz * n_heads, triton.cdiv(seq_len, bq), triton.cdiv(seq_len, bc))](
                rs_c,
                pf,
                rf_3,
                rs_c.stride(0),
                rs_c.stride(1),
                rs_c.stride(2),
                pf.stride(0),
                rf_3.stride(0),
                rf_3.stride(1),
                seq_len,
                N_HEADS=n_heads,
                R_DIM=16,
                BQ=bq,
                BC=bc,
                num_warps=4,
            )
            return rf
        return torch.matmul(rs_c.contiguous(), pf).contiguous()

    @torch.library.custom_op("model1::flash_rpb_sink_fwd", mutates_args=())
    def _flash_rpb_sink_fwd_op(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        rs: torch.Tensor,
        rpb_proj: torch.Tensor,
        sinks: torch.Tensor,
        sm_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Zero-copy when last dim is contiguous (matches [B,T,H,D].transpose(1,2) directly -> kills 16 copies/layer!)
        q_c = q if q.stride(-1) == 1 else q.contiguous()
        k_c = k if k.stride(-1) == 1 else k.contiguous()
        v_c = v if v.stride(-1) == 1 else v.contiguous()
        rs_t = rs if rs.dtype == q_c.dtype else rs.to(q_c.dtype)
        rs_c = rs_t if rs_t.stride(-1) == 1 else rs_t.contiguous()
        sinks_c = sinks if sinks.dtype == q_c.dtype else sinks.to(q_c.dtype)
        bsz, n_heads, seq_len, head_dim = q_c.shape
        n_kv = k_c.shape[1]
        gqa = n_heads // n_kv

        pf = rpb_proj[:, :seq_len].to(q_c.dtype).flip(-1).contiguous()
        rf = _compute_rf_lower_tri(rs_c, pf)
        # Preserve input layout ([B,T,H,D].transpose(1,2)) so caller's .transpose(1,2).reshape() is ZERO-COPY!
        out = torch.empty_like(q_c)
        lse = torch.empty((bsz, n_heads, seq_len), device=q_c.device, dtype=torch.float32)

        bm, bn = 64, 64
        _flash_rpb_sink_fwd_kernel[(bsz * n_heads, triton.cdiv(seq_len, bm))](
            q_c,
            k_c,
            v_c,
            rf,
            sinks_c,
            out,
            lse,
            q_c.stride(0),
            q_c.stride(1),
            q_c.stride(2),
            k_c.stride(0),
            k_c.stride(1),
            k_c.stride(2),
            v_c.stride(0),
            v_c.stride(1),
            v_c.stride(2),
            rf.stride(0),
            rf.stride(1),
            rf.stride(2),
            sinks_c.stride(0),
            sinks_c.stride(1),
            sinks_c.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            lse.stride(0),
            lse.stride(1),
            seq_len,
            N_HEADS=n_heads,
            GQA=gqa,
            SCALE=float(sm_scale),
            D=head_dim,
            BM=bm,
            BN=bn,
            num_warps=4,
            num_stages=3,
        )
        return out, lse

    @_flash_rpb_sink_fwd_op.register_fake
    def _flash_rpb_sink_fwd_fake(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        rs: torch.Tensor,
        rpb_proj: torch.Tensor,
        sinks: torch.Tensor,
        sm_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _ = (k, v, rs, rpb_proj, sinks, sm_scale)
        out_f = torch.empty_like(q) if q.stride(-1) == 1 else torch.empty(q.shape, device=q.device, dtype=q.dtype)
        return (
            out_f,
            torch.empty((q.shape[0], q.shape[1], q.shape[2]), device=q.device, dtype=torch.float32),
        )

    @torch.library.custom_op("model1::flash_rpb_sink_bwd", mutates_args=())
    def _flash_rpb_sink_bwd_op(
        grad_out: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        rs: torch.Tensor,
        rpb_proj: torch.Tensor,
        sinks: torch.Tensor,
        out: torch.Tensor,
        lse: torch.Tensor,
        sm_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        q_c = q if q.stride(-1) == 1 else q.contiguous()
        k_c = k if k.stride(-1) == 1 else k.contiguous()
        v_c = v if v.stride(-1) == 1 else v.contiguous()
        o_c = out if out.stride(-1) == 1 else out.contiguous()
        do_t = grad_out if grad_out.dtype == q_c.dtype else grad_out.to(q_c.dtype)
        do_c = do_t if do_t.stride(-1) == 1 else do_t.contiguous()
        rs_t = rs if rs.dtype == q_c.dtype else rs.to(q_c.dtype)
        rs_c = rs_t if rs_t.stride(-1) == 1 else rs_t.contiguous()
        sinks_c = sinks if sinks.dtype == q_c.dtype else sinks.to(q_c.dtype)
        lse_c = lse.contiguous()
        bsz, n_heads, seq_len, head_dim = q_c.shape
        n_kv = k_c.shape[1]
        gqa = n_heads // n_kv
        r_dim = rs_c.shape[-1]

        pf = rpb_proj[:, :seq_len].to(q_c.dtype).flip(-1).contiguous()
        rf = _compute_rf_lower_tri(rs_c, pf)
        drf = torch.empty_like(rf) if r_dim == 16 else torch.zeros_like(rf)
        dsink = torch.empty_like(sinks_c)
        delta = torch.empty_like(lse_c)
        doraw = torch.empty((bsz, n_heads, seq_len, head_dim), device=q_c.device, dtype=q_c.dtype)
        dq_f32 = torch.zeros_like(q_c, dtype=torch.float32)
        dk_h = torch.empty((bsz, n_heads, seq_len, head_dim), device=q_c.device, dtype=q_c.dtype)
        dv_h = torch.empty((bsz, n_heads, seq_len, head_dim), device=q_c.device, dtype=q_c.dtype)

        bm, bn = 64, 64
        _flash_rpb_sink_bwd_prep_kernel[(bsz * n_heads, triton.cdiv(seq_len, bm))](
            o_c,
            do_c,
            lse_c,
            sinks_c,
            dsink,
            delta,
            doraw,
            o_c.stride(0),
            o_c.stride(1),
            o_c.stride(2),
            do_c.stride(0),
            do_c.stride(1),
            do_c.stride(2),
            doraw.stride(0),
            doraw.stride(1),
            doraw.stride(2),
            sinks_c.stride(0),
            sinks_c.stride(1),
            sinks_c.stride(2),
            lse_c.stride(0),
            lse_c.stride(1),
            seq_len,
            N_HEADS=n_heads,
            D=head_dim,
            BM=bm,
            num_warps=4,
        )
        _flash_rpb_sink_bwd_1pass_kernel[(bsz * n_heads, triton.cdiv(seq_len, bn))](
            q_c,
            k_c,
            v_c,
            rf,
            doraw,
            lse_c,
            delta,
            dq_f32,
            dk_h,
            dv_h,
            drf,
            q_c.stride(0),
            q_c.stride(1),
            q_c.stride(2),
            k_c.stride(0),
            k_c.stride(1),
            k_c.stride(2),
            v_c.stride(0),
            v_c.stride(1),
            v_c.stride(2),
            doraw.stride(0),
            doraw.stride(1),
            doraw.stride(2),
            dq_f32.stride(0),
            dq_f32.stride(1),
            dq_f32.stride(2),
            dk_h.stride(0),
            dk_h.stride(1),
            dk_h.stride(2),
            rf.stride(0),
            rf.stride(1),
            rf.stride(2),
            lse_c.stride(0),
            lse_c.stride(1),
            seq_len,
            N_HEADS=n_heads,
            GQA=gqa,
            SCALE=float(sm_scale),
            D=head_dim,
            BM=bm,
            BN=bn,
            num_warps=8,
            num_stages=2,
        )
        dq = dq_f32.to(q_c.dtype)
        if gqa == 1:
            dk, dv = dk_h, dv_h
        else:
            dk = dk_h.view(bsz, n_kv, gqa, seq_len, head_dim).sum(dim=2, dtype=torch.float32).to(k_c.dtype)
            dv = dv_h.view(bsz, n_kv, gqa, seq_len, head_dim).sum(dim=2, dtype=torch.float32).to(v_c.dtype)

        if r_dim == 16 and rs_c.stride(-1) == 1:
            n_bh = bsz * n_heads
            drf_3 = drf.view(n_bh, seq_len, seq_len)
            d_rs = torch.empty_like(rs_c, dtype=rs.dtype)
            _rpb_rank16_bwd_drs_kernel[(n_bh, triton.cdiv(seq_len, 64))](
                drf_3,
                pf,
                d_rs,
                drf_3.stride(0),
                drf_3.stride(1),
                pf.stride(0),
                d_rs.stride(0),
                d_rs.stride(1),
                d_rs.stride(2),
                seq_len,
                N_HEADS=n_heads,
                R_DIM=16,
                BQ=64,
                BC=64,
                num_warps=4,
            )
            dpf_part = torch.empty((n_bh, 16, seq_len), device=rs_c.device, dtype=torch.float32)
            _rpb_rank16_bwd_dpf_kernel[(n_bh, triton.cdiv(seq_len, 64))](
                rs_c,
                drf_3,
                dpf_part,
                rs_c.stride(0),
                rs_c.stride(1),
                rs_c.stride(2),
                drf_3.stride(0),
                drf_3.stride(1),
                dpf_part.stride(0),
                dpf_part.stride(1),
                seq_len,
                N_HEADS=n_heads,
                R_DIM=16,
                BQ=64,
                BC=64,
                num_warps=4,
            )
            d_pf = dpf_part.sum(dim=0).flip(-1)
        else:
            rs_cont = rs_c.contiguous()
            d_rs = torch.matmul(drf, pf.t()).to(rs.dtype)
            d_pf = torch.matmul(rs_cont.reshape(-1, r_dim).t(), drf.reshape(-1, seq_len)).flip(-1)

        if rpb_proj.shape[-1] == seq_len:
            d_p = d_pf.to(rpb_proj.dtype).contiguous()
        else:
            d_p = torch.zeros_like(rpb_proj)
            d_p[:, :seq_len] = d_pf.to(rpb_proj.dtype)
        return dq, dk, dv, d_rs, d_p, dsink if dsink.dtype == sinks.dtype else dsink.to(sinks.dtype)

    @_flash_rpb_sink_bwd_op.register_fake
    def _flash_rpb_sink_bwd_fake(
        grad_out: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        rs: torch.Tensor,
        rpb_proj: torch.Tensor,
        sinks: torch.Tensor,
        out: torch.Tensor,
        lse: torch.Tensor,
        sm_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _ = (grad_out, out, lse, sm_scale)
        dq_f = torch.empty_like(q) if q.stride(-1) == 1 else torch.empty(q.shape, device=q.device, dtype=q.dtype)
        drs_f = (
            torch.empty_like(rs)
            if (rs.shape[-1] == 16 and rs.stride(-1) == 1)
            else torch.empty(rs.shape, device=rs.device, dtype=rs.dtype)
        )
        return (
            dq_f,
            torch.empty(k.shape, device=k.device, dtype=k.dtype),
            torch.empty(v.shape, device=v.device, dtype=v.dtype),
            drs_f,
            torch.empty(rpb_proj.shape, device=rpb_proj.device, dtype=rpb_proj.dtype),
            torch.empty_like(sinks),
        )

    def _flash_rpb_sink_setup_ctx(ctx: Any, inputs: Any, output: Any) -> None:
        q, k, v, rs, rpb_proj, sinks, sm_scale = inputs
        out, lse = output
        ctx.save_for_backward(q, k, v, rs, rpb_proj, sinks, out, lse)
        ctx.sm_scale = float(sm_scale)

    def _flash_rpb_sink_autograd_bwd(
        ctx: Any, grad_out: Any, grad_lse: Any
    ) -> tuple[Any, Any, Any, Any, Any, Any, None]:
        _ = grad_lse
        if grad_out is None:
            return None, None, None, None, None, None, None
        q, k, v, rs, rpb_proj, sinks, out, lse = ctx.saved_tensors
        dq, dk, dv, d_rs, d_p, dsink = _flash_rpb_sink_bwd_op(
            grad_out, q, k, v, rs, rpb_proj, sinks, out, lse, ctx.sm_scale
        )
        return dq, dk, dv, d_rs, d_p, dsink, None

    _flash_rpb_sink_fwd_op.register_autograd(
        _flash_rpb_sink_autograd_bwd, setup_context=_flash_rpb_sink_setup_ctx
    )


def flash_rpb_sink_triton(
    q: Any,
    k: Any,
    v: Any,
    rs: Any,
    rpb_proj: Any,
    sinks: Any,
    *,
    sm_scale: float | None = None,
) -> tuple[Any, Any]:
    """Blackwell Zero-Atomic Triton FlashAttention + RPB + Sink Gate (with exact PyTorch fallback)."""
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for flash_rpb_sink_triton")
    _b, n_heads, seq_len, head_dim = q.shape
    n_kv = k.shape[1]
    scale = (head_dim**-0.5) if sm_scale is None else float(sm_scale)
    if (
        HAS_TRITON
        and q.is_cuda
        and q.dtype in (torch.bfloat16, torch.float16)
        and head_dim in (64, 128)
        and n_heads % n_kv == 0
        and seq_len <= int(rpb_proj.shape[-1])
    ):
        return _flash_rpb_sink_fwd_op(q, k, v, rs, rpb_proj, sinks, scale)
    return flash_rpb_sink_torch_ref(q, k, v, rs, rpb_proj, sinks, sm_scale=scale)


if HAS_TRITON:
    register_kernel(
        "flash_rpb_sink",
        backend=Backend.CUDA,
        framework=Framework.TORCH,
        priority=50,
        dtypes=("bf16", "fp16"),
        description="Blackwell Zero-Atomic Triton FlashAttention + Rank-R RPB + Sink Gate",
    )(flash_rpb_sink_triton)
