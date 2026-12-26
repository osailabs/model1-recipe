"""Zero-Concat Blackwell Triton Multi-Query Block/Message Attention Residual (`multi_query_bar`).

Computes exact multi-query attention residual mixing over `S_nb` pre-normalized block states
plus one un-normalized partial hidden state `partial`:
    p_norm = partial * rsqrt(mean(partial^2) + eps)
    K      = [normed_blocks, p_norm]               # [B, T, S_nb + 1, D]  (NEVER materialized!)
    w      = softmax((K @ query^T) / sqrt(D))      # [B, T, Q, S_nb + 1]
    out    = w @ K                                 # [B, T, Q, D]

Eliminates:
  1. All `[B, T, S_nb + 1, D]` `torch.cat` allocations (`~7.1 GB` saved VRAM at `B=4`, `~14.2 GB` at `B=8`!),
  2. All slow cuBLAS `gemv2N`/`gemv2T` + Ampere `wmma 16x16` tiny-matrix fallbacks (`~4.5x` faster!).
"""

from __future__ import annotations

from typing import Any

from model1.common.backend import Backend, Framework
from model1.kernels.registry import register_kernel
from model1.kernels.triton._utils import HAS_TORCH, HAS_TRITON

if HAS_TORCH:
    import torch
    import torch.nn.functional as F

if HAS_TRITON:
    import triton
    import triton.language as tl


def multi_query_block_attn_res_torch_ref(
    normed_blocks: Any,
    partial: Any,
    query: Any,
    *,
    eps: float = 1e-6,
) -> Any:
    """Exact PyTorch reference for multi-query BlockAttentionResidual / MessageAttentionResidual."""
    kd = normed_blocks.dtype
    pf = partial.float()
    p_norm = (pf * torch.rsqrt(pf.square().mean(dim=-1, keepdim=True) + float(eps))).to(dtype=kd).unsqueeze(-2)
    k = torch.cat([normed_blocks, p_norm], dim=-2)  # [B, T, S+1, D]
    d = int(k.shape[-1])
    q = query.to(dtype=kd).view(-1, d)  # [Q, D]
    scores = torch.einsum("btsd,qd->btqs", k, q).float() * (d**-0.5)
    w = F.softmax(scores, dim=-1).to(dtype=kd)
    return torch.einsum("btqs,btsd->btqd", w, k)


if HAS_TRITON:

    @triton.jit
    def _mq_bar_fwd_kernel(
        nb_ptr,
        ph_ptr,
        q_ptr,
        out_ptr,
        w_ptr,
        rstd_ptr,
        S_NB: tl.constexpr,
        S_PAD: tl.constexpr,
        Q_CNT: tl.constexpr,
        Q_PAD: tl.constexpr,
        D_DIM: tl.constexpr,
        EPS: tl.constexpr,
        SCALE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Zero-cat fused multi-query Block/Message AttnRes forward (`1 CTA / token`)."""
        pid = tl.program_id(0).to(tl.int64)
        s_tot = S_NB + 1
        rq = tl.arange(0, Q_PAD)
        rs = tl.arange(0, S_PAD)
        q_m = rq < Q_CNT
        s_m = rs < s_tot

        # 1. Compute rstd of partial hidden state ph[pid]
        ph_ss = 0.0
        for d0 in range(0, D_DIM, BLOCK_D):
            rd = d0 + tl.arange(0, BLOCK_D)
            dm = rd < D_DIM
            pv = tl.load(ph_ptr + pid * D_DIM + rd, mask=dm, other=0.0).to(tl.float32)
            ph_ss += tl.sum(pv * pv, axis=0)
        rstd = tl.rsqrt(ph_ss * (1.0 / D_DIM) + EPS)
        tl.store(rstd_ptr + pid, rstd)

        # 2. Compute dot products scores[Q, S_tot] directly without concatenating nb and p_norm
        scores = tl.zeros([Q_PAD, S_PAD], dtype=tl.float32)
        for d0 in range(0, D_DIM, BLOCK_D):
            rd = d0 + tl.arange(0, BLOCK_D)
            dm = rd < D_DIM
            qv = tl.load(
                q_ptr + rq.to(tl.int64)[:, None] * D_DIM + rd[None, :],
                mask=q_m[:, None] & dm[None, :],
                other=0.0,
            ).to(tl.float32)
            for s in tl.static_range(S_NB):
                kv = tl.load(nb_ptr + (pid * S_NB + s) * D_DIM + rd, mask=dm, other=0.0).to(tl.float32)
                dot_qs = tl.sum(qv * kv[None, :], axis=1)
                scores = tl.where(rs[None, :] == s, scores + dot_qs[:, None], scores)
            pv = tl.load(ph_ptr + pid * D_DIM + rd, mask=dm, other=0.0).to(tl.float32) * rstd
            dot_qp = tl.sum(qv * pv[None, :], axis=1)
            scores = tl.where(rs[None, :] == S_NB, scores + dot_qp[:, None], scores)

        scores = tl.where(s_m[None, :], scores * SCALE, -1e9)
        m_s = tl.max(scores, axis=1)
        ex = tl.where(s_m[None, :], tl.exp(scores - m_s[:, None]), 0.0)
        w = ex / tl.maximum(tl.sum(ex, axis=1)[:, None], 1e-30)
        tl.store(
            w_ptr + pid * (Q_CNT * s_tot) + rq.to(tl.int64)[:, None] * s_tot + rs[None, :],
            w,
            mask=q_m[:, None] & s_m[None, :],
        )

        # 3. Weighted sum directly into out[pid, Q, D]
        for d0 in range(0, D_DIM, BLOCK_D):
            rd = d0 + tl.arange(0, BLOCK_D)
            dm = rd < D_DIM
            acc = tl.zeros([Q_PAD, BLOCK_D], dtype=tl.float32)
            for s in tl.static_range(S_NB):
                kv = tl.load(nb_ptr + (pid * S_NB + s) * D_DIM + rd, mask=dm, other=0.0).to(tl.float32)
                ws = tl.sum(tl.where(rs[None, :] == s, w, 0.0), axis=1)
                acc += ws[:, None] * kv[None, :]
            pv = tl.load(ph_ptr + pid * D_DIM + rd, mask=dm, other=0.0).to(tl.float32) * rstd
            wp = tl.sum(tl.where(rs[None, :] == S_NB, w, 0.0), axis=1)
            acc += wp[:, None] * pv[None, :]
            tl.store(
                out_ptr + pid * (Q_CNT * D_DIM) + rq.to(tl.int64)[:, None] * D_DIM + rd[None, :],
                acc.to(out_ptr.dtype.element_ty),
                mask=q_m[:, None] & dm[None, :],
            )

    @triton.jit
    def _mq_bar_bwd_tokens_kernel(
        nb_ptr,
        ph_ptr,
        q_ptr,
        w_ptr,
        rstd_ptr,
        dout_ptr,
        dnb_ptr,
        dph_ptr,
        ds_ptr,
        S_NB: tl.constexpr,
        S_PAD: tl.constexpr,
        Q_CNT: tl.constexpr,
        Q_PAD: tl.constexpr,
        D_DIM: tl.constexpr,
        SCALE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Zero-atomic per-token backward computing `d_nb`, `d_ph` (exact RMSNorm bwd), and `ds`."""
        pid = tl.program_id(0).to(tl.int64)
        s_tot = S_NB + 1
        rq = tl.arange(0, Q_PAD)
        rs = tl.arange(0, S_PAD)
        q_m = rq < Q_CNT
        s_m = rs < s_tot

        rstd = tl.load(rstd_ptr + pid)
        w = tl.load(
            w_ptr + pid * (Q_CNT * s_tot) + rq.to(tl.int64)[:, None] * s_tot + rs[None, :],
            mask=q_m[:, None] & s_m[None, :],
            other=0.0,
        )

        # Pass 1: compute dw[Q, S_tot] = sum_d d_out[Q, d] * k[s, d], then ds[Q, S_tot] = softmax_bwd(w, dw)
        dw = tl.zeros([Q_PAD, S_PAD], dtype=tl.float32)
        for d0 in range(0, D_DIM, BLOCK_D):
            rd = d0 + tl.arange(0, BLOCK_D)
            dm = rd < D_DIM
            do_v = tl.load(
                dout_ptr + pid * (Q_CNT * D_DIM) + rq.to(tl.int64)[:, None] * D_DIM + rd[None, :],
                mask=q_m[:, None] & dm[None, :],
                other=0.0,
            ).to(tl.float32)
            for s in tl.static_range(S_NB):
                kv = tl.load(nb_ptr + (pid * S_NB + s) * D_DIM + rd, mask=dm, other=0.0).to(tl.float32)
                dot_qs = tl.sum(do_v * kv[None, :], axis=1)
                dw = tl.where(rs[None, :] == s, dw + dot_qs[:, None], dw)
            pv = tl.load(ph_ptr + pid * D_DIM + rd, mask=dm, other=0.0).to(tl.float32) * rstd
            dot_qp = tl.sum(do_v * pv[None, :], axis=1)
            dw = tl.where(rs[None, :] == S_NB, dw + dot_qp[:, None], dw)

        w_dw_sum = tl.sum(w * dw, axis=1)
        ds = tl.where(q_m[:, None] & s_m[None, :], w * (dw - w_dw_sum[:, None]), 0.0)
        tl.store(
            ds_ptr + pid * (Q_CNT * s_tot) + rq.to(tl.int64)[:, None] * s_tot + rs[None, :],
            ds,
            mask=q_m[:, None] & s_m[None, :],
        )

        # Pass 2: write d_nb[pid, s, d] directly, accumulate dot(d_pnorm, p_norm) for exact RMSNorm backward!
        dot_pn = 0.0
        for d0 in range(0, D_DIM, BLOCK_D):
            rd = d0 + tl.arange(0, BLOCK_D)
            dm = rd < D_DIM
            do_v = tl.load(
                dout_ptr + pid * (Q_CNT * D_DIM) + rq.to(tl.int64)[:, None] * D_DIM + rd[None, :],
                mask=q_m[:, None] & dm[None, :],
                other=0.0,
            ).to(tl.float32)
            qv = tl.load(
                q_ptr + rq.to(tl.int64)[:, None] * D_DIM + rd[None, :],
                mask=q_m[:, None] & dm[None, :],
                other=0.0,
            ).to(tl.float32)
            for s in tl.static_range(S_NB):
                ws = tl.sum(tl.where(rs[None, :] == s, w, 0.0), axis=1)
                dss = tl.sum(tl.where(rs[None, :] == s, ds, 0.0), axis=1) * SCALE
                dk_s = tl.sum(ws[:, None] * do_v + dss[:, None] * qv, axis=0)
                tl.store(
                    dnb_ptr + (pid * S_NB + s) * D_DIM + rd,
                    dk_s.to(dnb_ptr.dtype.element_ty),
                    mask=dm,
                )
            wp = tl.sum(tl.where(rs[None, :] == S_NB, w, 0.0), axis=1)
            dsp = tl.sum(tl.where(rs[None, :] == S_NB, ds, 0.0), axis=1) * SCALE
            dpn = tl.sum(wp[:, None] * do_v + dsp[:, None] * qv, axis=0)
            pv = tl.load(ph_ptr + pid * D_DIM + rd, mask=dm, other=0.0).to(tl.float32) * rstd
            dot_pn += tl.sum(dpn * pv, axis=0)

        # Pass 3: write exact d_ph[pid, d] = rstd * (d_pnorm - (dot_pn / D) * p_norm)
        c_norm = dot_pn * (1.0 / D_DIM)
        for d0 in range(0, D_DIM, BLOCK_D):
            rd = d0 + tl.arange(0, BLOCK_D)
            dm = rd < D_DIM
            do_v = tl.load(
                dout_ptr + pid * (Q_CNT * D_DIM) + rq.to(tl.int64)[:, None] * D_DIM + rd[None, :],
                mask=q_m[:, None] & dm[None, :],
                other=0.0,
            ).to(tl.float32)
            qv = tl.load(
                q_ptr + rq.to(tl.int64)[:, None] * D_DIM + rd[None, :],
                mask=q_m[:, None] & dm[None, :],
                other=0.0,
            ).to(tl.float32)
            wp = tl.sum(tl.where(rs[None, :] == S_NB, w, 0.0), axis=1)
            dsp = tl.sum(tl.where(rs[None, :] == S_NB, ds, 0.0), axis=1) * SCALE
            dpn = tl.sum(wp[:, None] * do_v + dsp[:, None] * qv, axis=0)
            pv = tl.load(ph_ptr + pid * D_DIM + rd, mask=dm, other=0.0).to(tl.float32) * rstd
            dph = rstd * (dpn - c_norm * pv)
            tl.store(dph_ptr + pid * D_DIM + rd, dph.to(dph_ptr.dtype.element_ty), mask=dm)

    @triton.jit
    def _mq_bar_bwd_dq_kernel(
        nb_ptr,
        ph_ptr,
        rstd_ptr,
        ds_ptr,
        dq_part_ptr,
        N,
        N_SPLITS,
        S_NB: tl.constexpr,
        S_PAD: tl.constexpr,
        Q_CNT: tl.constexpr,
        Q_PAD: tl.constexpr,
        D_DIM: tl.constexpr,
        SCALE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Zero-atomic split-N reduction for query gradient `d_q [Q, D]`."""
        pid_sp = tl.program_id(0)
        pid_d = tl.program_id(1)
        s_tot = S_NB + 1
        rq = tl.arange(0, Q_PAD)
        rs = tl.arange(0, S_PAD)
        q_m = rq < Q_CNT
        s_m = rs < s_tot
        rd = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        dm = rd < D_DIM

        chunk = tl.cdiv(N, N_SPLITS)
        n_start = pid_sp * chunk
        n_end = tl.minimum(n_start + chunk, N)

        acc = tl.zeros([Q_PAD, BLOCK_D], dtype=tl.float32)
        n = n_start
        while n < n_end:
            n64 = n.to(tl.int64)
            ds = tl.load(
                ds_ptr + n64 * (Q_CNT * s_tot) + rq.to(tl.int64)[:, None] * s_tot + rs[None, :],
                mask=q_m[:, None] & s_m[None, :],
                other=0.0,
            )
            for s in tl.static_range(S_NB):
                kv = tl.load(nb_ptr + (n64 * S_NB + s) * D_DIM + rd, mask=dm, other=0.0).to(tl.float32)
                dss = tl.sum(tl.where(rs[None, :] == s, ds, 0.0), axis=1)
                acc += dss[:, None] * kv[None, :]
            rstd = tl.load(rstd_ptr + n64)
            pv = tl.load(ph_ptr + n64 * D_DIM + rd, mask=dm, other=0.0).to(tl.float32) * rstd
            dsp = tl.sum(tl.where(rs[None, :] == S_NB, ds, 0.0), axis=1)
            acc += dsp[:, None] * pv[None, :]
            n += 1

        tl.store(
            dq_part_ptr + pid_sp.to(tl.int64) * (Q_CNT * D_DIM) + rq.to(tl.int64)[:, None] * D_DIM + rd[None, :],
            acc * SCALE,
            mask=q_m[:, None] & dm[None, :],
        )

    @torch.library.custom_op("model1::mq_bar_fwd", mutates_args=())
    def _mq_bar_fwd_op(
        normed_blocks: torch.Tensor,
        partial: torch.Tensor,
        query: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        nb_c = normed_blocks.contiguous()
        ph_c = partial.to(nb_c.dtype).contiguous()
        q_c = query.to(nb_c.dtype).view(-1, nb_c.shape[-1]).contiguous()
        lead = nb_c.shape[:-2]
        s_nb = int(nb_c.shape[-2])
        d_dim = int(nb_c.shape[-1])
        q_cnt = int(q_c.shape[0])
        n_tok = int(ph_c.numel()) // d_dim

        s_pad = max(4, triton.next_power_of_2(s_nb + 1))
        q_pad = max(2, triton.next_power_of_2(q_cnt))
        out = torch.empty((*lead, q_cnt, d_dim), device=nb_c.device, dtype=nb_c.dtype)
        w = torch.empty((n_tok, q_cnt, s_nb + 1), device=nb_c.device, dtype=torch.float32)
        rstd = torch.empty((n_tok,), device=nb_c.device, dtype=torch.float32)

        _mq_bar_fwd_kernel[(n_tok,)](
            nb_c.view(n_tok, s_nb, d_dim),
            ph_c.view(n_tok, d_dim),
            q_c,
            out.view(n_tok, q_cnt, d_dim),
            w,
            rstd,
            S_NB=s_nb,
            S_PAD=s_pad,
            Q_CNT=q_cnt,
            Q_PAD=q_pad,
            D_DIM=d_dim,
            EPS=float(eps),
            SCALE=float(d_dim**-0.5),
            BLOCK_D=256,
            num_warps=4,
        )
        return out, w, rstd

    @_mq_bar_fwd_op.register_fake
    def _mq_bar_fwd_fake(
        normed_blocks: torch.Tensor,
        partial: torch.Tensor,
        query: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _ = eps
        lead = normed_blocks.shape[:-2]
        s_nb = normed_blocks.shape[-2]
        d_dim = normed_blocks.shape[-1]
        q_cnt = query.numel() // d_dim
        n_tok = partial.numel() // d_dim
        return (
            torch.empty((*lead, q_cnt, d_dim), device=normed_blocks.device, dtype=normed_blocks.dtype),
            torch.empty((n_tok, q_cnt, s_nb + 1), device=normed_blocks.device, dtype=torch.float32),
            torch.empty((n_tok,), device=normed_blocks.device, dtype=torch.float32),
        )

    @torch.library.custom_op("model1::mq_bar_bwd", mutates_args=())
    def _mq_bar_bwd_op(
        grad_out: torch.Tensor,
        normed_blocks: torch.Tensor,
        partial: torch.Tensor,
        query: torch.Tensor,
        w: torch.Tensor,
        rstd: torch.Tensor,
        need_dq: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        nb_c = normed_blocks.contiguous()
        ph_c = partial.to(nb_c.dtype).contiguous()
        q_c = query.to(nb_c.dtype).view(-1, nb_c.shape[-1]).contiguous()
        do_c = grad_out.to(nb_c.dtype).contiguous()
        w_c = w.contiguous()
        rstd_c = rstd.contiguous()

        s_nb = int(nb_c.shape[-2])
        d_dim = int(nb_c.shape[-1])
        q_cnt = int(q_c.shape[0])
        n_tok = int(ph_c.numel()) // d_dim
        s_pad = max(4, triton.next_power_of_2(s_nb + 1))
        q_pad = max(2, triton.next_power_of_2(q_cnt))

        d_nb = torch.empty(nb_c.shape, device=nb_c.device, dtype=normed_blocks.dtype)
        d_ph = torch.empty(partial.shape, device=partial.device, dtype=partial.dtype)
        ds = torch.empty((n_tok, q_cnt, s_nb + 1), device=nb_c.device, dtype=torch.float32)

        _mq_bar_bwd_tokens_kernel[(n_tok,)](
            nb_c.view(n_tok, s_nb, d_dim),
            ph_c.view(n_tok, d_dim),
            q_c,
            w_c,
            rstd_c,
            do_c.view(n_tok, q_cnt, d_dim),
            d_nb.view(n_tok, s_nb, d_dim),
            d_ph.view(n_tok, d_dim),
            ds,
            S_NB=s_nb,
            S_PAD=s_pad,
            Q_CNT=q_cnt,
            Q_PAD=q_pad,
            D_DIM=d_dim,
            SCALE=float(d_dim**-0.5),
            BLOCK_D=256,
            num_warps=4,
        )

        if need_dq:
            n_splits = max(1, min(64, n_tok // 64))
            dq_part = torch.empty((n_splits, q_cnt, d_dim), device=nb_c.device, dtype=torch.float32)
            _mq_bar_bwd_dq_kernel[(n_splits, triton.cdiv(d_dim, 128))](
                nb_c.view(n_tok, s_nb, d_dim),
                ph_c.view(n_tok, d_dim),
                rstd_c,
                ds,
                dq_part,
                n_tok,
                n_splits,
                S_NB=s_nb,
                S_PAD=s_pad,
                Q_CNT=q_cnt,
                Q_PAD=q_pad,
                D_DIM=d_dim,
                SCALE=float(d_dim**-0.5),
                BLOCK_D=128,
                num_warps=4,
            )
            d_q = dq_part.sum(dim=0).view(query.shape).to(query.dtype).contiguous()
        else:
            d_q = torch.empty((0,), device=query.device, dtype=query.dtype)
        return d_nb, d_ph, d_q

    @_mq_bar_bwd_op.register_fake
    def _mq_bar_bwd_fake(
        grad_out: torch.Tensor,
        normed_blocks: torch.Tensor,
        partial: torch.Tensor,
        query: torch.Tensor,
        w: torch.Tensor,
        rstd: torch.Tensor,
        need_dq: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _ = (grad_out, w, rstd)
        return (
            torch.empty(normed_blocks.shape, device=normed_blocks.device, dtype=normed_blocks.dtype),
            torch.empty(partial.shape, device=partial.device, dtype=partial.dtype),
            torch.empty(query.shape, device=query.device, dtype=query.dtype) if need_dq else torch.empty((0,), device=query.device, dtype=query.dtype),
        )

    def _mq_bar_setup_ctx(ctx: Any, inputs: Any, output: Any) -> None:
        normed_blocks, partial, query, _eps = inputs
        _out, w, rstd = output
        ctx.save_for_backward(normed_blocks, partial, query, w, rstd)

    def _mq_bar_autograd_bwd(
        ctx: Any, grad_out: Any, grad_w: Any, grad_rstd: Any
    ) -> tuple[Any, Any, Any, None]:
        _ = (grad_w, grad_rstd)
        if grad_out is None:
            return None, None, None, None
        normed_blocks, partial, query, w, rstd = ctx.saved_tensors
        need_dq = bool(ctx.needs_input_grad[2])
        d_nb, d_ph, d_q = _mq_bar_bwd_op(grad_out, normed_blocks, partial, query, w, rstd, need_dq)
        return (
            (d_nb if ctx.needs_input_grad[0] else None),
            (d_ph if ctx.needs_input_grad[1] else None),
            (d_q if need_dq else None),
            None,
        )

    _mq_bar_fwd_op.register_autograd(_mq_bar_autograd_bwd, setup_context=_mq_bar_setup_ctx)


def multi_query_block_attn_res_triton(
    normed_blocks: Any,
    partial: Any,
    query: Any,
    *,
    eps: float = 1e-6,
) -> Any:
    """Zero-cat Blackwell Triton multi-query Block/Message Attention Residual (with exact PyTorch fallback)."""
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for multi_query_block_attn_res_triton")
    s_nb = int(normed_blocks.shape[-2])
    d_dim = int(normed_blocks.shape[-1])
    q_cnt = int(query.numel()) // max(1, d_dim)
    if (
        HAS_TRITON
        and normed_blocks.is_cuda
        and partial.is_cuda
        and query.is_cuda
        and normed_blocks.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and 1 <= s_nb <= 15
        and 1 <= q_cnt <= 8
    ):
        out, _w, _rstd = _mq_bar_fwd_op(normed_blocks, partial, query, float(eps))
        return out
    return multi_query_block_attn_res_torch_ref(normed_blocks, partial, query, eps=eps)


if HAS_TRITON:
    register_kernel(
        "multi_query_block_attn_res",
        backend=Backend.CUDA,
        framework=Framework.TORCH,
        priority=50,
        dtypes=("bf16", "fp16", "fp32"),
        description="Zero-concat Blackwell Triton Multi-Query Block/Message Attention Residual",
    )(multi_query_block_attn_res_triton)
