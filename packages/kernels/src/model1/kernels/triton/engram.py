"""Fused Blackwell Triton kernels for Engram conditional memory gating & causal depthwise conv.

Provides:
  - `engram_dot_gate_triton(hn, kn, v_cat, gk)`:
    Fuses `sigmoid(sum(hn * kn * gk) / sqrt(d_ring)) * v_cat` without allocating intermediate
    FP32 `[B, T, D]` tensors.
  - `causal_dwconv1d_silu_add_triton(un, cw, conv_alpha, u, scale)`:
    Runs a causal depthwise conv1d (`K <= 8`) directly on `[B, T, C*D_ring]` layout with ZERO
    `.transpose(1, 2)` copies and ZERO `F.pad` allocations, fusing conv1d + SiLU + per-ring
    `conv_alpha` + residual `+ u` + `* scale` into a single forward/backward Triton pass.
"""

from __future__ import annotations

import math
from typing import Any

from model1.kernels.triton._utils import HAS_TORCH, HAS_TRITON, get_num_sms, tl, torch, triton


def engram_dot_gate_torch_ref(hn: Any, kn: Any, v_cat: Any, gk: Any, d_ring: int) -> Any:
    """Exact PyTorch reference for Engram context-key dot-sigmoid gating."""
    b_size, t_len, d_tot = v_cat.shape
    c_rings = d_tot // d_ring
    h4 = hn.view(b_size, t_len, c_rings, d_ring).float()
    k4 = kn.view(b_size, t_len, c_rings, d_ring).float()
    dot = ((h4 * k4) * gk.float().view(1, 1, c_rings, 1)).sum(dim=(-2, -1)) / math.sqrt(float(d_ring))
    g = torch.sigmoid(dot).to(v_cat.dtype).unsqueeze(-1)
    return g * v_cat


def causal_dwconv1d_silu_add_torch_ref(
    un: Any,
    cw: Any,
    conv_alpha: Any,
    u: Any,
    scale: Any,
    d_ring: int,
) -> Any:
    """Exact PyTorch reference for `[B, T, D]` causal depthwise conv1d + SiLU + add + scale."""
    b_size, t_len, d_tot = un.shape
    c_rings = d_tot // d_ring
    k_sz = cw.shape[-1]
    un_pad = torch.nn.functional.pad(un.transpose(1, 2), (k_sz - 1, 0))
    c_out = torch.nn.functional.conv1d(un_pad, cw.to(un_pad.dtype), groups=d_tot).transpose(1, 2)
    ca = conv_alpha.to(un.dtype).view(1, 1, c_rings, 1)
    c_out = (torch.nn.functional.silu(c_out).view(b_size, t_len, c_rings, d_ring) * ca).reshape(
        b_size, t_len, d_tot
    )
    return (u + c_out) * scale.to(un.dtype).view(1, 1, 1)


if HAS_TRITON:

    @triton.jit
    def _engram_dot_gate_fwd_kernel(
        hn_ptr,
        kn_ptr,
        v_ptr,
        gk_ptr,
        u_ptr,
        g_ptr,
        n_rows,
        d_ring,
        inv_sqrt_d,
        C_RINGS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rd = tl.arange(0, BLOCK_D)
        row_mask = rm < n_rows
        d_mask = rd < d_ring
        mask = row_mask[:, None] & d_mask[None, :]
        rm64 = rm.to(tl.int64)
        stride_row = C_RINGS * d_ring

        dot = tl.zeros([BLOCK_M], dtype=tl.float32)
        for c in tl.static_range(C_RINGS):
            off_c = rm64[:, None] * stride_row + c * d_ring + rd[None, :]
            h = tl.load(hn_ptr + off_c, mask=mask, other=0.0).to(tl.float32)
            k = tl.load(kn_ptr + off_c, mask=mask, other=0.0).to(tl.float32)
            gk_c = tl.load(gk_ptr + c).to(tl.float32)
            dot += tl.sum(h * k, axis=1) * gk_c
        g = tl.sigmoid(dot * inv_sqrt_d)
        tl.store(g_ptr + rm64, g, mask=row_mask)

        for c in tl.static_range(C_RINGS):
            off_c = rm64[:, None] * stride_row + c * d_ring + rd[None, :]
            v = tl.load(v_ptr + off_c, mask=mask, other=0.0).to(tl.float32)
            tl.store(u_ptr + off_c, g[:, None] * v, mask=mask)

    @triton.jit
    def _engram_dot_gate_bwd_kernel(
        du_ptr,
        hn_ptr,
        kn_ptr,
        v_ptr,
        gk_ptr,
        g_ptr,
        dhn_ptr,
        dkn_ptr,
        dv_ptr,
        dgk_part_ptr,
        n_rows,
        d_ring,
        inv_sqrt_d,
        n_splits,
        C_RINGS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        split_id = tl.program_id(0)
        rows_per_split = tl.cdiv(n_rows, n_splits)
        r_start = split_id * rows_per_split
        r_end = tl.minimum(r_start + rows_per_split, n_rows)

        offs_m = tl.arange(0, BLOCK_M)
        rd = tl.arange(0, BLOCK_D)
        d_mask = rd < d_ring
        stride_row = C_RINGS * d_ring

        # Accumulate dgk per ring 100% in FP32 registers (zero intra-CTA global RAW!)
        dgk0 = 0.0
        dgk1 = 0.0
        dgk2 = 0.0
        dgk3 = 0.0
        dgk4 = 0.0
        dgk5 = 0.0
        dgk6 = 0.0
        dgk7 = 0.0

        for r0 in range(r_start, r_end, BLOCK_M):
            rm = r0 + offs_m
            row_mask = rm < r_end
            mask = row_mask[:, None] & d_mask[None, :]
            rm64 = rm.to(tl.int64)
            g = tl.load(g_ptr + rm64, mask=row_mask, other=0.0)

            dg = tl.zeros([BLOCK_M], dtype=tl.float32)
            for c in tl.static_range(C_RINGS):
                off_c = rm64[:, None] * stride_row + c * d_ring + rd[None, :]
                du = tl.load(du_ptr + off_c, mask=mask, other=0.0).to(tl.float32)
                v = tl.load(v_ptr + off_c, mask=mask, other=0.0).to(tl.float32)
                dg += tl.sum(du * v, axis=1)
                tl.store(dv_ptr + off_c, g[:, None] * du, mask=mask)

            ddot = dg * g * (1.0 - g) * inv_sqrt_d
            for c in tl.static_range(C_RINGS):
                off_c = rm64[:, None] * stride_row + c * d_ring + rd[None, :]
                h = tl.load(hn_ptr + off_c, mask=mask, other=0.0).to(tl.float32)
                k = tl.load(kn_ptr + off_c, mask=mask, other=0.0).to(tl.float32)
                gk_c = tl.load(gk_ptr + c).to(tl.float32)
                s_c = ddot * gk_c
                tl.store(dhn_ptr + off_c, s_c[:, None] * k, mask=mask)
                tl.store(dkn_ptr + off_c, s_c[:, None] * h, mask=mask)
                contrib = tl.sum(ddot * tl.sum(h * k, axis=1))
                if c == 0:
                    dgk0 += contrib
                if c == 1:
                    dgk1 += contrib
                if c == 2:
                    dgk2 += contrib
                if c == 3:
                    dgk3 += contrib
                if c == 4:
                    dgk4 += contrib
                if c == 5:
                    dgk5 += contrib
                if c == 6:
                    dgk6 += contrib
                if c == 7:
                    dgk7 += contrib

        tl.store(dgk_part_ptr + split_id * C_RINGS + 0, dgk0)
        if C_RINGS > 1:
            tl.store(dgk_part_ptr + split_id * C_RINGS + 1, dgk1)
        if C_RINGS > 2:
            tl.store(dgk_part_ptr + split_id * C_RINGS + 2, dgk2)
        if C_RINGS > 3:
            tl.store(dgk_part_ptr + split_id * C_RINGS + 3, dgk3)
        if C_RINGS > 4:
            tl.store(dgk_part_ptr + split_id * C_RINGS + 4, dgk4)
        if C_RINGS > 5:
            tl.store(dgk_part_ptr + split_id * C_RINGS + 5, dgk5)
        if C_RINGS > 6:
            tl.store(dgk_part_ptr + split_id * C_RINGS + 6, dgk6)
        if C_RINGS > 7:
            tl.store(dgk_part_ptr + split_id * C_RINGS + 7, dgk7)

    @triton.jit
    def _causal_dwconv4_silu_add_fwd_kernel(
        un_ptr,
        cw_ptr,
        ca_ptr,
        u_ptr,
        scale_ptr,
        out_ptr,
        B,
        T,
        D,
        d_ring,
        K: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_t = tl.program_id(1)
        pid_d = tl.program_id(2)

        rt = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        rd = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        t_mask = rt < T
        d_mask = rd < D
        mask = t_mask[:, None] & d_mask[None, :]
        rt64 = rt.to(tl.int64)
        base_b = pid_b.to(tl.int64) * T * D

        ring_idx = rd // d_ring
        ca = tl.load(ca_ptr + ring_idx, mask=d_mask, other=0.0).to(tl.float32)
        sc = tl.load(scale_ptr).to(tl.float32)

        conv = tl.zeros([BLOCK_T, BLOCK_D], dtype=tl.float32)
        for k in tl.static_range(K):
            w_k = tl.load(cw_ptr + rd * K + k, mask=d_mask, other=0.0).to(tl.float32)
            t_src = rt - (K - 1 - k)
            src_ok = (t_src >= 0) & (t_src < T)
            safe_t = tl.where(src_ok, t_src, 0).to(tl.int64)
            x_k = tl.load(
                un_ptr + base_b + safe_t[:, None] * D + rd[None, :],
                mask=src_ok[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            conv += x_k * w_k[None, :]

        c_out = (conv * tl.sigmoid(conv)) * ca[None, :]
        u_val = tl.load(u_ptr + base_b + rt64[:, None] * D + rd[None, :], mask=mask, other=0.0).to(
            tl.float32
        )
        tl.store(out_ptr + base_b + rt64[:, None] * D + rd[None, :], (u_val + c_out) * sc, mask=mask)

    @triton.jit
    def _causal_dwconv_bwd_pass1_kernel(
        dout_ptr,
        un_ptr,
        cw_ptr,
        ca_ptr,
        u_ptr,
        scale_ptr,
        du_ptr,
        dconv_ptr,
        dcw_part_ptr,
        dca_part_ptr,
        dscale_part_ptr,
        B,
        T,
        D,
        d_ring,
        C_RINGS: tl.constexpr,
        K: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)
        n_d_blks = tl.num_programs(1)

        rd = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = rd < D
        base_b = pid_b.to(tl.int64) * T * D
        ring_idx = rd // d_ring
        ca = tl.load(ca_ptr + ring_idx, mask=d_mask, other=0.0).to(tl.float32)
        sc = tl.load(scale_ptr).to(tl.float32)

        acc_dscale = 0.0
        acc_dca = tl.zeros([BLOCK_D], dtype=tl.float32)
        # Store K partial dcw accumulators in registers (K <= 4 specialized cleanly, general loop via partial store)
        dcw0 = tl.zeros([BLOCK_D], dtype=tl.float32)
        dcw1 = tl.zeros([BLOCK_D], dtype=tl.float32)
        dcw2 = tl.zeros([BLOCK_D], dtype=tl.float32)
        dcw3 = tl.zeros([BLOCK_D], dtype=tl.float32)

        w0 = tl.load(cw_ptr + rd * K + 0, mask=d_mask, other=0.0).to(tl.float32)
        w1 = tl.load(cw_ptr + rd * K + 1, mask=d_mask, other=0.0).to(tl.float32) if K > 1 else tl.zeros([BLOCK_D], dtype=tl.float32)
        w2 = tl.load(cw_ptr + rd * K + 2, mask=d_mask, other=0.0).to(tl.float32) if K > 2 else tl.zeros([BLOCK_D], dtype=tl.float32)
        w3 = tl.load(cw_ptr + rd * K + 3, mask=d_mask, other=0.0).to(tl.float32) if K > 3 else tl.zeros([BLOCK_D], dtype=tl.float32)

        for t0 in range(0, T, BLOCK_T):
            rt = t0 + tl.arange(0, BLOCK_T)
            t_mask = rt < T
            mask = t_mask[:, None] & d_mask[None, :]
            rt64 = rt.to(tl.int64)

            dout = tl.load(dout_ptr + base_b + rt64[:, None] * D + rd[None, :], mask=mask, other=0.0).to(tl.float32)
            u_val = tl.load(u_ptr + base_b + rt64[:, None] * D + rd[None, :], mask=mask, other=0.0).to(tl.float32)

            # Recompute causal conv taps x0..x3
            t_0 = rt - (K - 1)
            ok0 = (t_0 >= 0) & (t_0 < T)
            x0 = tl.load(un_ptr + base_b + tl.where(ok0, t_0, 0).to(tl.int64)[:, None] * D + rd[None, :], mask=ok0[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
            conv = x0 * w0[None, :]

            x1 = tl.zeros([BLOCK_T, BLOCK_D], dtype=tl.float32)
            if K > 1:
                t_1 = rt - (K - 2)
                ok1 = (t_1 >= 0) & (t_1 < T)
                x1 = tl.load(un_ptr + base_b + tl.where(ok1, t_1, 0).to(tl.int64)[:, None] * D + rd[None, :], mask=ok1[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
                conv += x1 * w1[None, :]

            x2 = tl.zeros([BLOCK_T, BLOCK_D], dtype=tl.float32)
            if K > 2:
                t_2 = rt - (K - 3)
                ok2 = (t_2 >= 0) & (t_2 < T)
                x2 = tl.load(un_ptr + base_b + tl.where(ok2, t_2, 0).to(tl.int64)[:, None] * D + rd[None, :], mask=ok2[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
                conv += x2 * w2[None, :]

            x3 = tl.zeros([BLOCK_T, BLOCK_D], dtype=tl.float32)
            if K > 3:
                t_3 = rt - (K - 4)
                ok3 = (t_3 >= 0) & (t_3 < T)
                x3 = tl.load(un_ptr + base_b + tl.where(ok3, t_3, 0).to(tl.int64)[:, None] * D + rd[None, :], mask=ok3[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
                conv += x3 * w3[None, :]

            sig = tl.sigmoid(conv)
            silu_c = conv * sig
            c_out = silu_c * ca[None, :]

            acc_dscale += tl.sum(dout * (u_val + c_out))
            d_sum = dout * sc
            tl.store(du_ptr + base_b + rt64[:, None] * D + rd[None, :], d_sum, mask=mask)

            acc_dca += tl.sum(d_sum * silu_c, axis=0)
            d_conv = d_sum * ca[None, :] * (sig * (1.0 + conv * (1.0 - sig)))
            tl.store(dconv_ptr + base_b + rt64[:, None] * D + rd[None, :], d_conv, mask=mask)

            dcw0 += tl.sum(d_conv * x0, axis=0)
            if K > 1:
                dcw1 += tl.sum(d_conv * x1, axis=0)
            if K > 2:
                dcw2 += tl.sum(d_conv * x2, axis=0)
            if K > 3:
                dcw3 += tl.sum(d_conv * x3, axis=0)

        tl.store(dcw_part_ptr + (pid_b * D + rd) * K + 0, dcw0, mask=d_mask)
        if K > 1:
            tl.store(dcw_part_ptr + (pid_b * D + rd) * K + 1, dcw1, mask=d_mask)
        if K > 2:
            tl.store(dcw_part_ptr + (pid_b * D + rd) * K + 2, dcw2, mask=d_mask)
        if K > 3:
            tl.store(dcw_part_ptr + (pid_b * D + rd) * K + 3, dcw3, mask=d_mask)

        tl.store(dca_part_ptr + pid_b * D + rd, acc_dca, mask=d_mask)
        tl.store(dscale_part_ptr + pid_b * n_d_blks + pid_d, acc_dscale)

    @triton.jit
    def _causal_dwconv_bwd_pass2_dun_kernel(
        dconv_ptr,
        cw_ptr,
        dun_ptr,
        B,
        T,
        D,
        K: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_t = tl.program_id(1)
        pid_d = tl.program_id(2)

        rt = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        rd = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        t_mask = rt < T
        d_mask = rd < D
        mask = t_mask[:, None] & d_mask[None, :]
        rt64 = rt.to(tl.int64)
        base_b = pid_b.to(tl.int64) * T * D

        dun = tl.zeros([BLOCK_T, BLOCK_D], dtype=tl.float32)
        for k in tl.static_range(K):
            w_k = tl.load(cw_ptr + rd * K + k, mask=d_mask, other=0.0).to(tl.float32)
            # Adjoint of causal tap: un[t] contributed to conv[t + (K - 1 - k)] with weight w_k
            t_dst = rt + (K - 1 - k)
            dst_ok = (t_dst >= 0) & (t_dst < T)
            safe_t = tl.where(dst_ok, t_dst, 0).to(tl.int64)
            dc_k = tl.load(
                dconv_ptr + base_b + safe_t[:, None] * D + rd[None, :],
                mask=dst_ok[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            dun += dc_k * w_k[None, :]

        tl.store(dun_ptr + base_b + rt64[:, None] * D + rd[None, :], dun, mask=mask)

    @triton.jit
    def _engram_hash_kernel(
        idx_ptr,
        pat_offs_ptr,
        pat_lens_ptr,
        pat_ids_ptr,
        primes_ptr,
        offsets_ptr,
        seeds_ptr,
        mults_ptr,
        out_ptr,
        stride_idx_b,
        stride_out_b,
        stride_out_t,
        B,
        T,
        N_HEADS: tl.constexpr,
        MAX_PAT_LEN: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        """Bit-exact 63-bit causal multi-head prime hashing in a single Triton launch."""
        pid_b = tl.program_id(0)
        pid_t = tl.program_id(1)
        rt = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        t_mask = rt < T
        rt64 = rt.to(tl.int64)
        base_in = pid_b.to(tl.int64) * stride_idx_b
        base_out = pid_b.to(tl.int64) * stride_out_b

        mask63 = tl.full([BLOCK_T], 0x7FFFFFFFFFFFFFFF, dtype=tl.int64)
        m4 = tl.load(mults_ptr + 4).to(tl.int64)

        for h in tl.static_range(N_HEADS):
            pi = tl.load(pat_ids_ptr + h).to(tl.int32)
            plen = tl.load(pat_lens_ptr + pi).to(tl.int32)

            acc = tl.zeros([BLOCK_T], dtype=tl.int64)
            for s in tl.static_range(MAX_PAT_LEN):
                if s < plen:
                    off = tl.load(pat_offs_ptr + pi * MAX_PAT_LEN + s).to(tl.int32)
                    t_src = rt - off
                    valid_t = t_mask & (t_src >= 0)
                    safe_t = tl.where(valid_t, t_src, 0).to(tl.int64)
                    tok = tl.where(
                        valid_t,
                        tl.load(idx_ptr + base_in + safe_t, mask=valid_t, other=0).to(tl.int64),
                        0,
                    ) + 1
                    m_s = tl.load(mults_ptr + (s % 6)).to(tl.int64)
                    acc = acc ^ ((tok * m_s) & mask63)

            acc = (acc ^ (acc >> 17)) * m4
            acc = (acc ^ (acc >> 31)) & mask63

            seed_h = tl.load(seeds_ptr + h).to(tl.int64)
            m_h = tl.load(mults_ptr + ((h + 1) % 6)).to(tl.int64)
            prime_h = tl.load(primes_ptr + h).to(tl.int64)
            offset_h = tl.load(offsets_ptr + h).to(tl.int64)

            z = ((acc ^ seed_h) * m_h) & mask63
            z = (z ^ (z >> 23)) & mask63
            bucket = (z % prime_h) + offset_h
            tl.store(out_ptr + base_out + rt64 * stride_out_t + h, bucket, mask=t_mask)

    @torch.library.custom_op("model1::engram_dot_gate_fwd", mutates_args=())
    def _engram_dot_gate_fwd_op(
        hn: torch.Tensor,
        kn: torch.Tensor,
        v_cat: torch.Tensor,
        gk: torch.Tensor,
        d_ring: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = v_cat.shape
        d_tot = orig_shape[-1]
        c_rings = d_tot // d_ring
        n_rows = int(v_cat.numel()) // d_tot
        hn2 = hn.reshape(n_rows, d_tot).contiguous()
        kn2 = kn.reshape(n_rows, d_tot).contiguous()
        v2 = v_cat.reshape(n_rows, d_tot).contiguous()
        gk1 = gk.reshape(c_rings).contiguous()

        u2 = torch.empty_like(v2)
        g = torch.empty((n_rows,), device=v_cat.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(d_ring)
        block_m = 16 if block_d <= 256 else 8
        _engram_dot_gate_fwd_kernel[(triton.cdiv(n_rows, block_m),)](
            hn2,
            kn2,
            v2,
            gk1,
            u2,
            g,
            n_rows,
            d_ring,
            1.0 / math.sqrt(float(d_ring)),
            C_RINGS=c_rings,
            BLOCK_M=block_m,
            BLOCK_D=block_d,
            num_warps=4,
        )
        return u2.view(orig_shape), g

    @_engram_dot_gate_fwd_op.register_fake
    def _engram_dot_gate_fwd_fake(
        hn: torch.Tensor,
        kn: torch.Tensor,
        v_cat: torch.Tensor,
        gk: torch.Tensor,
        d_ring: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _ = (hn, kn, gk, d_ring)
        n_rows = v_cat.numel() // v_cat.shape[-1]
        return (
            torch.empty_like(v_cat),
            torch.empty((n_rows,), device=v_cat.device, dtype=torch.float32),
        )

    @torch.library.custom_op("model1::engram_dot_gate_bwd", mutates_args=())
    def _engram_dot_gate_bwd_op(
        grad_u: torch.Tensor,
        hn: torch.Tensor,
        kn: torch.Tensor,
        v_cat: torch.Tensor,
        gk: torch.Tensor,
        g: torch.Tensor,
        d_ring: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = v_cat.shape
        d_tot = orig_shape[-1]
        c_rings = d_tot // d_ring
        n_rows = int(v_cat.numel()) // d_tot
        hn2 = hn.reshape(n_rows, d_tot).contiguous()
        kn2 = kn.reshape(n_rows, d_tot).contiguous()
        v2 = v_cat.reshape(n_rows, d_tot).contiguous()
        gk1 = gk.reshape(c_rings).contiguous()
        g_c = g.contiguous()
        du2 = grad_u.reshape(n_rows, d_tot).contiguous()
        dhn = torch.empty_like(hn2)
        dkn = torch.empty_like(kn2)
        dv = torch.empty_like(v2)

        block_d = triton.next_power_of_2(d_ring)
        block_m = 16 if block_d <= 256 else 8
        num_sms = get_num_sms(v2.device)
        n_splits = min(triton.cdiv(n_rows, block_m), max(16, num_sms * 2))
        dgk_part = torch.empty((n_splits, c_rings), device=v2.device, dtype=torch.float32)
        _engram_dot_gate_bwd_kernel[(n_splits,)](
            du2,
            hn2,
            kn2,
            v2,
            gk1,
            g_c,
            dhn,
            dkn,
            dv,
            dgk_part,
            n_rows,
            d_ring,
            1.0 / math.sqrt(float(d_ring)),
            n_splits,
            C_RINGS=c_rings,
            BLOCK_M=block_m,
            BLOCK_D=block_d,
            num_warps=4,
        )
        dgk = dgk_part.sum(dim=0).view(gk.shape).to(gk.dtype)
        return dhn.view(orig_shape), dkn.view(orig_shape), dv.view(orig_shape), dgk

    @_engram_dot_gate_bwd_op.register_fake
    def _engram_dot_gate_bwd_fake(
        grad_u: torch.Tensor,
        hn: torch.Tensor,
        kn: torch.Tensor,
        v_cat: torch.Tensor,
        gk: torch.Tensor,
        g: torch.Tensor,
        d_ring: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _ = (grad_u, g, d_ring)
        return (
            torch.empty_like(hn),
            torch.empty_like(kn),
            torch.empty_like(v_cat),
            torch.empty_like(gk),
        )

    def _engram_dot_gate_setup_ctx(ctx: Any, inputs: Any, output: Any) -> None:
        hn, kn, v_cat, gk, d_ring = inputs
        _u, g = output
        ctx.mark_non_differentiable(g)
        ctx.save_for_backward(hn, kn, v_cat, gk, g)
        ctx.d_ring = int(d_ring)

    def _engram_dot_gate_autograd_bwd(
        ctx: Any, grad_u: Any, _grad_g: Any
    ) -> tuple[Any, Any, Any, Any, None]:
        hn, kn, v_cat, gk, g = ctx.saved_tensors
        dhn, dkn, dv, dgk = _engram_dot_gate_bwd_op(grad_u, hn, kn, v_cat, gk, g, ctx.d_ring)
        return dhn, dkn, dv, dgk, None

    _engram_dot_gate_fwd_op.register_autograd(
        _engram_dot_gate_autograd_bwd, setup_context=_engram_dot_gate_setup_ctx
    )

    @torch.library.custom_op("model1::causal_dwconv1d_silu_add_fwd", mutates_args=())
    def _causal_dwconv_fwd_op(
        un: torch.Tensor,
        cw: torch.Tensor,
        conv_alpha: torch.Tensor,
        u: torch.Tensor,
        scale: torch.Tensor,
        d_ring: int,
    ) -> torch.Tensor:
        un_c = un.contiguous()
        u_c = u.contiguous()
        b_size, t_len, d_tot = un_c.shape
        k_sz = cw.shape[-1]
        c_rings = d_tot // d_ring
        cw2 = cw.reshape(d_tot, k_sz).contiguous()
        ca1 = conv_alpha.reshape(c_rings).contiguous()
        sc0 = scale.reshape(()).contiguous()

        out = torch.empty_like(un_c)
        block_d = min(128, max(64, triton.next_power_of_2(d_tot)))
        block_t = 32
        grid = (b_size, triton.cdiv(t_len, block_t), triton.cdiv(d_tot, block_d))
        _causal_dwconv4_silu_add_fwd_kernel[grid](
            un_c,
            cw2,
            ca1,
            u_c,
            sc0,
            out,
            b_size,
            t_len,
            d_tot,
            d_ring,
            K=k_sz,
            BLOCK_T=block_t,
            BLOCK_D=block_d,
            num_warps=4,
        )
        return out

    @_causal_dwconv_fwd_op.register_fake
    def _causal_dwconv_fwd_fake(
        un: torch.Tensor,
        cw: torch.Tensor,
        conv_alpha: torch.Tensor,
        u: torch.Tensor,
        scale: torch.Tensor,
        d_ring: int,
    ) -> torch.Tensor:
        _ = (cw, conv_alpha, u, scale, d_ring)
        return torch.empty_like(un)

    @torch.library.custom_op("model1::causal_dwconv1d_silu_add_bwd", mutates_args=())
    def _causal_dwconv_bwd_op(
        grad_out: torch.Tensor,
        un: torch.Tensor,
        cw: torch.Tensor,
        conv_alpha: torch.Tensor,
        u: torch.Tensor,
        scale: torch.Tensor,
        d_ring: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        un_c = un.contiguous()
        u_c = u.contiguous()
        b_size, t_len, d_tot = un_c.shape
        k_sz = cw.shape[-1]
        c_rings = d_tot // d_ring
        cw2 = cw.reshape(d_tot, k_sz).contiguous()
        ca1 = conv_alpha.reshape(c_rings).contiguous()
        sc0 = scale.reshape(()).contiguous()
        dout = grad_out.contiguous()

        du = torch.empty_like(u_c)
        dconv = torch.empty((b_size, t_len, d_tot), device=un_c.device, dtype=torch.float32)

        block_d = min(128, max(64, triton.next_power_of_2(d_tot)))
        block_t = 32
        n_d_blks = triton.cdiv(d_tot, block_d)
        dcw_part = torch.empty((b_size, d_tot, k_sz), device=un_c.device, dtype=torch.float32)
        dca_part = torch.empty((b_size, d_tot), device=un_c.device, dtype=torch.float32)
        dscale_part = torch.empty((b_size, n_d_blks), device=un_c.device, dtype=torch.float32)

        _causal_dwconv_bwd_pass1_kernel[(b_size, n_d_blks)](
            dout,
            un_c,
            cw2,
            ca1,
            u_c,
            sc0,
            du,
            dconv,
            dcw_part,
            dca_part,
            dscale_part,
            b_size,
            t_len,
            d_tot,
            d_ring,
            C_RINGS=c_rings,
            K=k_sz,
            BLOCK_T=block_t,
            BLOCK_D=block_d,
            num_warps=4,
        )

        dun = torch.empty_like(un_c)
        grid2 = (b_size, triton.cdiv(t_len, block_t), n_d_blks)
        _causal_dwconv_bwd_pass2_dun_kernel[grid2](
            dconv,
            cw2,
            dun,
            b_size,
            t_len,
            d_tot,
            K=k_sz,
            BLOCK_T=block_t,
            BLOCK_D=block_d,
            num_warps=4,
        )

        dcw = dcw_part.sum(dim=0).view(cw.shape).to(cw.dtype)
        dca = (
            dca_part.sum(dim=0)
            .view(c_rings, d_ring)
            .sum(dim=-1)
            .view(conv_alpha.shape)
            .to(conv_alpha.dtype)
        )
        dscale = dscale_part.sum().view(scale.shape).to(scale.dtype)
        return dun, dcw, dca, du, dscale

    @_causal_dwconv_bwd_op.register_fake
    def _causal_dwconv_bwd_fake(
        grad_out: torch.Tensor,
        un: torch.Tensor,
        cw: torch.Tensor,
        conv_alpha: torch.Tensor,
        u: torch.Tensor,
        scale: torch.Tensor,
        d_ring: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _ = (grad_out, d_ring)
        return (
            torch.empty_like(un),
            torch.empty_like(cw),
            torch.empty_like(conv_alpha),
            torch.empty_like(u),
            torch.empty_like(scale),
        )

    def _causal_dwconv_setup_ctx(ctx: Any, inputs: Any, output: Any) -> None:
        un, cw, conv_alpha, u, scale, d_ring = inputs
        _ = output
        ctx.save_for_backward(un, cw, conv_alpha, u, scale)
        ctx.d_ring = int(d_ring)

    def _causal_dwconv_autograd_bwd(
        ctx: Any, grad_out: Any
    ) -> tuple[Any, Any, Any, Any, Any, None]:
        un, cw, conv_alpha, u, scale = ctx.saved_tensors
        dun, dcw, dca, du, dscale = _causal_dwconv_bwd_op(
            grad_out, un, cw, conv_alpha, u, scale, ctx.d_ring
        )
        return dun, dcw, dca, du, dscale, None

    _causal_dwconv_fwd_op.register_autograd(
        _causal_dwconv_autograd_bwd, setup_context=_causal_dwconv_setup_ctx
    )

    @torch.library.custom_op("model1::engram_hash", mutates_args=())
    def _engram_hash_op(
        idx: torch.Tensor,
        pat_offs: torch.Tensor,
        pat_lens: torch.Tensor,
        pat_ids: torch.Tensor,
        primes: torch.Tensor,
        offsets: torch.Tensor,
        head_seeds: torch.Tensor,
        hash_mults: torch.Tensor,
    ) -> torch.Tensor:
        b_size, t_len = idx.shape
        n_heads = int(primes.shape[0])
        max_pat_len = int(pat_offs.shape[1])
        out = torch.empty((b_size, t_len, n_heads), device=idx.device, dtype=torch.int64)
        idx_c = idx.contiguous()
        block_t = 64
        _engram_hash_kernel[(b_size, triton.cdiv(t_len, block_t))](
            idx_c,
            pat_offs,
            pat_lens,
            pat_ids,
            primes,
            offsets,
            head_seeds,
            hash_mults,
            out,
            idx_c.stride(0),
            out.stride(0),
            out.stride(1),
            b_size,
            t_len,
            N_HEADS=n_heads,
            MAX_PAT_LEN=max_pat_len,
            BLOCK_T=block_t,
            num_warps=4,
        )
        return out

    @_engram_hash_op.register_fake
    def _engram_hash_fake(
        idx: torch.Tensor,
        pat_offs: torch.Tensor,
        pat_lens: torch.Tensor,
        pat_ids: torch.Tensor,
        primes: torch.Tensor,
        offsets: torch.Tensor,
        head_seeds: torch.Tensor,
        hash_mults: torch.Tensor,
    ) -> torch.Tensor:
        _ = (pat_offs, pat_lens, pat_ids, offsets, head_seeds, hash_mults)
        return torch.empty(
            (idx.shape[0], idx.shape[1], primes.shape[0]),
            device=idx.device,
            dtype=torch.int64,
        )


def engram_dot_gate_triton(hn: Any, kn: Any, v_cat: Any, gk: Any, d_ring: int) -> Any:
    """Fused Engram context-key dot-sigmoid gate with PyTorch fallback."""
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for engram_dot_gate_triton")
    c_rings = v_cat.shape[-1] // d_ring
    if (
        HAS_TRITON
        and v_cat.is_cuda
        and c_rings <= 8
        and d_ring <= 1024
        and v_cat.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        u, _g = _engram_dot_gate_fwd_op(hn, kn, v_cat, gk, int(d_ring))
        return u
    return engram_dot_gate_torch_ref(hn, kn, v_cat, gk, d_ring)


def causal_dwconv1d_silu_add_triton(
    un: Any,
    cw: Any,
    conv_alpha: Any,
    u: Any,
    scale: Any,
    d_ring: int,
) -> Any:
    """Zero-transpose fused causal depthwise conv1d + SiLU + add + scale with PyTorch fallback."""
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for causal_dwconv1d_silu_add_triton")
    k_sz = int(cw.shape[-1])
    if (
        HAS_TRITON
        and un.is_cuda
        and 1 <= k_sz <= 4
        and un.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return _causal_dwconv_fwd_op(un, cw, conv_alpha, u, scale, int(d_ring))
    return causal_dwconv1d_silu_add_torch_ref(un, cw, conv_alpha, u, scale, d_ring)


def engram_hash_triton(
    idx: Any,
    pat_offs: Any,
    pat_lens: Any,
    pat_ids: Any,
    primes: Any,
    offsets: Any,
    head_seeds: Any,
    hash_mults: Any,
) -> Any:
    """Single-launch bit-exact 63-bit causal multi-head prime hashing on CUDA."""
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for engram_hash_triton")
    return _engram_hash_op(
        idx, pat_offs, pat_lens, pat_ids, primes, offsets, head_seeds, hash_mults
    )
