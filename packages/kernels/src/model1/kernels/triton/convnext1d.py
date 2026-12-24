"""Fused Blackwell/CUDA Triton kernel for Dual-Scale Strictly Causal ConvNeXt-1D + RMSNorm + SiLU Gate.

Eliminates 100% of the PyTorch unfused `transpose + split + F.pad + F.conv1d + cat + transpose +
RMSNorm + SiLU` HBM round-trips identified in `arXiv:2612.37755` Appendix F.3 (`~69%` of block
wall-clock). Registers `@torch.library.custom_op` with `.register_fake` and `.register_autograd`
for `torch.compile(fullgraph=True)` with `0` graph breaks.
"""

from __future__ import annotations

from typing import Any

from model1.common.backend import Backend, Framework
from model1.kernels.registry import register_kernel
from model1.kernels.triton._utils import HAS_TORCH, HAS_TRITON, tl, torch, triton

if HAS_TORCH:
    import torch.nn.functional as F


def convnext1d_gated_norm_torch_ref(
    uv: Any,
    w_fine: Any,
    w_med: Any,
    norm_w: Any,
    prev_h: Any | None = None,
    alpha_loop: Any | None = None,
    *,
    med_dilation: int = 4,
    eps: float = 1e-6,
) -> tuple[Any, Any]:
    """Exact float32-accumulated PyTorch reference for Dual-Scale Causal ConvNeXt-1D + Norm + SiLU."""
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for convnext1d_gated_norm_torch_ref")
    dt = uv.dtype
    u_gate, u_val = uv.chunk(2, dim=-1)
    d_fine = int(w_fine.shape[0])
    d_med = int(w_med.shape[0])
    k_sz = int(w_fine.shape[-1])
    wf3 = w_fine.reshape(d_fine, 1, k_sz).float()
    wm3 = w_med.reshape(d_med, 1, k_sz).float()

    u_t = u_val.float().transpose(1, 2)
    u_fine_t, u_med_t = u_t.split((d_fine, d_med), dim=1)
    h_fine = F.conv1d(F.pad(u_fine_t, (k_sz - 1, 0)), wf3, groups=d_fine, dilation=1)
    h_med = F.conv1d(
        F.pad(u_med_t, ((k_sz - 1) * int(med_dilation), 0)),
        wm3,
        groups=d_med,
        dilation=int(med_dilation),
    )
    h_conv = torch.cat((h_fine, h_med), dim=1).transpose(1, 2)
    if prev_h is not None and alpha_loop is not None:
        h_conv = h_conv + torch.tanh(alpha_loop.float()) * prev_h.float()
    rstd = torch.rsqrt(h_conv.square().mean(dim=-1, keepdim=True) + float(eps))
    h_norm = h_conv * rstd * norm_w.float()
    y = F.silu(u_gate.float()) * h_norm
    return y.to(dt), h_conv.to(dt)


if HAS_TRITON and HAS_TORCH:

    @triton.jit
    def _convnext1d_fwd_kernel(
        uv_ptr,
        w_ptr,
        norm_w_ptr,
        prev_h_ptr,
        alpha_ptr,
        y_ptr,
        h_conv_ptr,
        rstd_ptr,
        B,
        T,
        D,
        D_FINE,
        eps,
        K: tl.constexpr,
        MED_DIL: tl.constexpr,
        T_TILE: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_PREV: tl.constexpr,
    ):
        """Single-pass coalesced forward: dual-scale causal DWConv1d + cross-pass carry + RMSNorm + SiLU."""
        pid_b = tl.program_id(0)
        pid_t = tl.program_id(1)

        t_start = pid_t * T_TILE
        t_end = tl.minimum(t_start + T_TILE, T)
        if t_start >= t_end:
            return

        rd = tl.arange(0, BLOCK_D)
        d_mask = rd < D
        dil = tl.where(rd < D_FINE, 1, MED_DIL)

        base_uv = pid_b.to(tl.int64) * T * (2 * D)
        base_d = pid_b.to(tl.int64) * T * D
        base_r = pid_b.to(tl.int64) * T

        # Pin RMSNorm weights, cross-pass scalar, and K=7 spatial taps in registers across T_TILE tokens
        nw = tl.load(norm_w_ptr + rd, mask=d_mask, other=0.0).to(tl.float32)
        gamma = 0.0
        if HAS_PREV:
            a_val = tl.load(alpha_ptr).to(tl.float32)
            e2 = tl.exp(2.0 * a_val)
            gamma = (e2 - 1.0) / (e2 + 1.0)

        w0 = tl.load(w_ptr + rd * K + (K - 1), mask=d_mask, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + rd * K + (K - 2), mask=d_mask, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + rd * K + (K - 3), mask=d_mask, other=0.0).to(tl.float32)
        w3 = tl.load(w_ptr + rd * K + (K - 4), mask=d_mask, other=0.0).to(tl.float32)
        w4 = tl.load(w_ptr + rd * K + (K - 5), mask=d_mask, other=0.0).to(tl.float32)
        w5 = tl.load(w_ptr + rd * K + (K - 6), mask=d_mask, other=0.0).to(tl.float32)
        w6 = tl.load(w_ptr + rd * K + (K - 7), mask=d_mask, other=0.0).to(tl.float32)

        inv_d = 1.0 / D.to(tl.float32)
        tau = t_start
        while tau < t_end:
            tau64 = tau.to(tl.int64)
            u_gate = tl.load(uv_ptr + base_uv + tau64 * (2 * D) + rd, mask=d_mask, other=0.0).to(
                tl.float32
            )

            # Tap k=0 (lag 0, always valid)
            u0 = tl.load(uv_ptr + base_uv + tau64 * (2 * D) + D + rd, mask=d_mask, other=0.0).to(
                tl.float32
            )
            hc = u0 * w0

            t1 = tau - dil
            u1 = tl.load(
                uv_ptr + base_uv + t1.to(tl.int64) * (2 * D) + D + rd,
                mask=d_mask & (t1 >= 0),
                other=0.0,
            ).to(tl.float32)
            hc += u1 * w1

            t2 = tau - 2 * dil
            u2 = tl.load(
                uv_ptr + base_uv + t2.to(tl.int64) * (2 * D) + D + rd,
                mask=d_mask & (t2 >= 0),
                other=0.0,
            ).to(tl.float32)
            hc += u2 * w2

            t3 = tau - 3 * dil
            u3 = tl.load(
                uv_ptr + base_uv + t3.to(tl.int64) * (2 * D) + D + rd,
                mask=d_mask & (t3 >= 0),
                other=0.0,
            ).to(tl.float32)
            hc += u3 * w3

            t4 = tau - 4 * dil
            u4 = tl.load(
                uv_ptr + base_uv + t4.to(tl.int64) * (2 * D) + D + rd,
                mask=d_mask & (t4 >= 0),
                other=0.0,
            ).to(tl.float32)
            hc += u4 * w4

            t5 = tau - 5 * dil
            u5 = tl.load(
                uv_ptr + base_uv + t5.to(tl.int64) * (2 * D) + D + rd,
                mask=d_mask & (t5 >= 0),
                other=0.0,
            ).to(tl.float32)
            hc += u5 * w5

            t6 = tau - 6 * dil
            u6 = tl.load(
                uv_ptr + base_uv + t6.to(tl.int64) * (2 * D) + D + rd,
                mask=d_mask & (t6 >= 0),
                other=0.0,
            ).to(tl.float32)
            hc += u6 * w6

            if HAS_PREV:
                ph = tl.load(prev_h_ptr + base_d + tau64 * D + rd, mask=d_mask, other=0.0).to(
                    tl.float32
                )
                hc = hc + gamma * ph

            ms = tl.sum(hc * hc, axis=0) * inv_d
            rstd = tl.rsqrt(ms + eps)
            sg = tl.sigmoid(u_gate)
            y_val = (u_gate * sg) * (hc * rstd * nw)

            tl.store(h_conv_ptr + base_d + tau64 * D + rd, hc, mask=d_mask)
            tl.store(y_ptr + base_d + tau64 * D + rd, y_val, mask=d_mask)
            tl.store(rstd_ptr + base_r + tau64, rstd)
            tau += 1

    @triton.jit
    def _convnext1d_bwd_norm_gate_kernel(
        dy_ptr,
        dh_next_ptr,
        uv_ptr,
        h_conv_ptr,
        rstd_ptr,
        norm_w_ptr,
        prev_h_ptr,
        alpha_ptr,
        duv_ptr,
        dh_tot_ptr,
        dprev_h_ptr,
        dnorm_w_part_ptr,
        dgamma_part_ptr,
        B,
        T,
        D,
        n_t_tiles,
        T_TILE: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_PREV: tl.constexpr,
        HAS_DH_NEXT: tl.constexpr,
    ):
        """Fused backward pass 1: SiLU gate + RMSNorm + cross-pass carry (0 atomics)."""
        pid_b = tl.program_id(0)
        pid_t = tl.program_id(1)
        part_idx = (pid_b * n_t_tiles + pid_t).to(tl.int64)

        t_start = pid_t * T_TILE
        t_end = tl.minimum(t_start + T_TILE, T)

        rd = tl.arange(0, BLOCK_D)
        d_mask = rd < D
        base_uv = pid_b.to(tl.int64) * T * (2 * D)
        base_d = pid_b.to(tl.int64) * T * D
        base_r = pid_b.to(tl.int64) * T

        nw = tl.load(norm_w_ptr + rd, mask=d_mask, other=0.0).to(tl.float32)
        gamma = 0.0
        if HAS_PREV:
            a_val = tl.load(alpha_ptr).to(tl.float32)
            e2 = tl.exp(2.0 * a_val)
            gamma = (e2 - 1.0) / (e2 + 1.0)

        acc_dnw = tl.zeros([BLOCK_D], dtype=tl.float32)
        acc_dg = 0.0
        inv_d = 1.0 / D.to(tl.float32)

        tau = t_start
        while tau < t_end:
            tau64 = tau.to(tl.int64)
            dy = tl.load(dy_ptr + base_d + tau64 * D + rd, mask=d_mask, other=0.0).to(tl.float32)
            u_gate = tl.load(uv_ptr + base_uv + tau64 * (2 * D) + rd, mask=d_mask, other=0.0).to(
                tl.float32
            )
            hc = tl.load(h_conv_ptr + base_d + tau64 * D + rd, mask=d_mask, other=0.0).to(
                tl.float32
            )
            rstd = tl.load(rstd_ptr + base_r + tau64).to(tl.float32)

            sg = tl.sigmoid(u_gate)
            silu_g = u_gate * sg
            dsilu_g = sg * (1.0 + u_gate * (1.0 - sg))

            h_unit = hc * rstd
            h_norm = h_unit * nw
            du_gate = dy * h_norm * dsilu_g
            tl.store(duv_ptr + base_uv + tau64 * (2 * D) + rd, du_gate, mask=d_mask)

            g_norm = dy * silu_g
            acc_dnw += g_norm * h_unit
            g_hs = g_norm * nw
            dot = tl.sum(g_hs * hc, axis=0)
            dh = rstd * (g_hs - (dot * rstd * rstd * inv_d) * hc)

            if HAS_DH_NEXT:
                dh_n = tl.load(dh_next_ptr + base_d + tau64 * D + rd, mask=d_mask, other=0.0).to(
                    tl.float32
                )
                dh = dh + dh_n

            tl.store(dh_tot_ptr + base_d + tau64 * D + rd, dh, mask=d_mask)

            if HAS_PREV:
                ph = tl.load(prev_h_ptr + base_d + tau64 * D + rd, mask=d_mask, other=0.0).to(
                    tl.float32
                )
                tl.store(dprev_h_ptr + base_d + tau64 * D + rd, gamma * dh, mask=d_mask)
                acc_dg += tl.sum(dh * ph, axis=0)

            tau += 1

        tl.store(dnorm_w_part_ptr + part_idx * D + rd, acc_dnw, mask=d_mask)
        if HAS_PREV:
            tl.store(dgamma_part_ptr + part_idx, acc_dg)

    @triton.jit
    def _convnext1d_bwd_dwconv_kernel(
        dh_tot_ptr,
        uv_ptr,
        w_ptr,
        duv_ptr,
        dw_part_ptr,
        B,
        T,
        D,
        D_FINE,
        n_t_chunks,
        K: tl.constexpr,
        MED_DIL: tl.constexpr,
        T_CHUNK: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused backward pass 2: dual-scale causal DWConv1d `du_val` + `dw_part` (0 atomics)."""
        pid_b = tl.program_id(0)
        pid_t = tl.program_id(1)
        pid_d = tl.program_id(2)
        part_idx = (pid_b * n_t_chunks + pid_t).to(tl.int64)

        t_start = pid_t * T_CHUNK
        t_end = tl.minimum(t_start + T_CHUNK, T)

        rd = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = rd < D
        dil = tl.where(rd < D_FINE, 1, MED_DIL)

        base_uv = pid_b.to(tl.int64) * T * (2 * D)
        base_d = pid_b.to(tl.int64) * T * D

        w0 = tl.load(w_ptr + rd * K + (K - 1), mask=d_mask, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + rd * K + (K - 2), mask=d_mask, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + rd * K + (K - 3), mask=d_mask, other=0.0).to(tl.float32)
        w3 = tl.load(w_ptr + rd * K + (K - 4), mask=d_mask, other=0.0).to(tl.float32)
        w4 = tl.load(w_ptr + rd * K + (K - 5), mask=d_mask, other=0.0).to(tl.float32)
        w5 = tl.load(w_ptr + rd * K + (K - 6), mask=d_mask, other=0.0).to(tl.float32)
        w6 = tl.load(w_ptr + rd * K + (K - 7), mask=d_mask, other=0.0).to(tl.float32)

        dw0 = tl.zeros([BLOCK_D], dtype=tl.float32)
        dw1 = tl.zeros([BLOCK_D], dtype=tl.float32)
        dw2 = tl.zeros([BLOCK_D], dtype=tl.float32)
        dw3 = tl.zeros([BLOCK_D], dtype=tl.float32)
        dw4 = tl.zeros([BLOCK_D], dtype=tl.float32)
        dw5 = tl.zeros([BLOCK_D], dtype=tl.float32)
        dw6 = tl.zeros([BLOCK_D], dtype=tl.float32)

        tau = t_start
        while tau < t_end:
            tau64 = tau.to(tl.int64)
            dh0 = tl.load(dh_tot_ptr + base_d + tau64 * D + rd, mask=d_mask, other=0.0).to(
                tl.float32
            )
            u0 = tl.load(uv_ptr + base_uv + tau64 * (2 * D) + D + rd, mask=d_mask, other=0.0).to(
                tl.float32
            )

            # du_val[tau] = sum_{k=0..6} dh[tau + k * dil] * w[K - 1 - k]
            du_v = dh0 * w0
            dw0 += dh0 * u0

            tp1 = tau + dil
            dh1 = tl.load(
                dh_tot_ptr + base_d + tp1.to(tl.int64) * D + rd,
                mask=d_mask & (tp1 < T),
                other=0.0,
            ).to(tl.float32)
            du_v += dh1 * w1
            tm1 = tau - dil
            u1 = tl.load(
                uv_ptr + base_uv + tm1.to(tl.int64) * (2 * D) + D + rd,
                mask=d_mask & (tm1 >= 0),
                other=0.0,
            ).to(tl.float32)
            dw1 += dh0 * u1

            tp2 = tau + 2 * dil
            dh2 = tl.load(
                dh_tot_ptr + base_d + tp2.to(tl.int64) * D + rd,
                mask=d_mask & (tp2 < T),
                other=0.0,
            ).to(tl.float32)
            du_v += dh2 * w2
            tm2 = tau - 2 * dil
            u2 = tl.load(
                uv_ptr + base_uv + tm2.to(tl.int64) * (2 * D) + D + rd,
                mask=d_mask & (tm2 >= 0),
                other=0.0,
            ).to(tl.float32)
            dw2 += dh0 * u2

            tp3 = tau + 3 * dil
            dh3 = tl.load(
                dh_tot_ptr + base_d + tp3.to(tl.int64) * D + rd,
                mask=d_mask & (tp3 < T),
                other=0.0,
            ).to(tl.float32)
            du_v += dh3 * w3
            tm3 = tau - 3 * dil
            u3 = tl.load(
                uv_ptr + base_uv + tm3.to(tl.int64) * (2 * D) + D + rd,
                mask=d_mask & (tm3 >= 0),
                other=0.0,
            ).to(tl.float32)
            dw3 += dh0 * u3

            tp4 = tau + 4 * dil
            dh4 = tl.load(
                dh_tot_ptr + base_d + tp4.to(tl.int64) * D + rd,
                mask=d_mask & (tp4 < T),
                other=0.0,
            ).to(tl.float32)
            du_v += dh4 * w4
            tm4 = tau - 4 * dil
            u4 = tl.load(
                uv_ptr + base_uv + tm4.to(tl.int64) * (2 * D) + D + rd,
                mask=d_mask & (tm4 >= 0),
                other=0.0,
            ).to(tl.float32)
            dw4 += dh0 * u4

            tp5 = tau + 5 * dil
            dh5 = tl.load(
                dh_tot_ptr + base_d + tp5.to(tl.int64) * D + rd,
                mask=d_mask & (tp5 < T),
                other=0.0,
            ).to(tl.float32)
            du_v += dh5 * w5
            tm5 = tau - 5 * dil
            u5 = tl.load(
                uv_ptr + base_uv + tm5.to(tl.int64) * (2 * D) + D + rd,
                mask=d_mask & (tm5 >= 0),
                other=0.0,
            ).to(tl.float32)
            dw5 += dh0 * u5

            tp6 = tau + 6 * dil
            dh6 = tl.load(
                dh_tot_ptr + base_d + tp6.to(tl.int64) * D + rd,
                mask=d_mask & (tp6 < T),
                other=0.0,
            ).to(tl.float32)
            du_v += dh6 * w6
            tm6 = tau - 6 * dil
            u6 = tl.load(
                uv_ptr + base_uv + tm6.to(tl.int64) * (2 * D) + D + rd,
                mask=d_mask & (tm6 >= 0),
                other=0.0,
            ).to(tl.float32)
            dw6 += dh0 * u6

            tl.store(duv_ptr + base_uv + tau64 * (2 * D) + D + rd, du_v, mask=d_mask)
            tau += 1

        p_base = part_idx * D * K + rd * K
        tl.store(dw_part_ptr + p_base + (K - 1), dw0, mask=d_mask)
        tl.store(dw_part_ptr + p_base + (K - 2), dw1, mask=d_mask)
        tl.store(dw_part_ptr + p_base + (K - 3), dw2, mask=d_mask)
        tl.store(dw_part_ptr + p_base + (K - 4), dw3, mask=d_mask)
        tl.store(dw_part_ptr + p_base + (K - 5), dw4, mask=d_mask)
        tl.store(dw_part_ptr + p_base + (K - 6), dw5, mask=d_mask)
        tl.store(dw_part_ptr + p_base + (K - 7), dw6, mask=d_mask)

    @torch.library.custom_op("model1::convnext1d_gated_norm_fwd", mutates_args=())
    def _convnext1d_fwd_op(
        uv: torch.Tensor,
        w_all: torch.Tensor,
        norm_w: torch.Tensor,
        prev_h: torch.Tensor,
        alpha_loop: torch.Tensor,
        d_fine: int,
        med_dilation: int,
        eps: float,
        has_prev: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        uv_c = uv.contiguous()
        w_c = w_all.contiguous()
        nw_c = norm_w.contiguous()
        ph_c = prev_h.contiguous() if has_prev else uv_c.new_empty((1,))
        al_c = alpha_loop.reshape(()).contiguous()

        b_sz, t_len, two_d = uv_c.shape
        d_mix = two_d // 2
        k_sz = int(w_c.shape[-1])
        y = torch.empty((b_sz, t_len, d_mix), device=uv_c.device, dtype=uv_c.dtype)
        h_conv = torch.empty((b_sz, t_len, d_mix), device=uv_c.device, dtype=uv_c.dtype)
        rstd = torch.empty((b_sz, t_len), device=uv_c.device, dtype=torch.float32)

        block_d = max(32, triton.next_power_of_2(d_mix))
        t_tile = 8
        n_warps = 4 if block_d <= 512 else 8
        grid = (b_sz, triton.cdiv(t_len, t_tile))
        _convnext1d_fwd_kernel[grid](
            uv_c,
            w_c,
            nw_c,
            ph_c,
            al_c,
            y,
            h_conv,
            rstd,
            b_sz,
            t_len,
            d_mix,
            int(d_fine),
            float(eps),
            K=k_sz,
            MED_DIL=int(med_dilation),
            T_TILE=t_tile,
            BLOCK_D=block_d,
            HAS_PREV=bool(has_prev),
            num_warps=n_warps,
        )
        return y, h_conv, rstd

    @_convnext1d_fwd_op.register_fake
    def _convnext1d_fwd_fake(
        uv: torch.Tensor,
        w_all: torch.Tensor,
        norm_w: torch.Tensor,
        prev_h: torch.Tensor,
        alpha_loop: torch.Tensor,
        d_fine: int,
        med_dilation: int,
        eps: float,
        has_prev: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _ = (w_all, norm_w, prev_h, alpha_loop, d_fine, med_dilation, eps, has_prev)
        b_sz, t_len, two_d = uv.shape
        d_mix = two_d // 2
        return (
            torch.empty((b_sz, t_len, d_mix), device=uv.device, dtype=uv.dtype),
            torch.empty((b_sz, t_len, d_mix), device=uv.device, dtype=uv.dtype),
            torch.empty((b_sz, t_len), device=uv.device, dtype=torch.float32),
        )

    @torch.library.custom_op("model1::convnext1d_gated_norm_bwd", mutates_args=())
    def _convnext1d_bwd_op(
        grad_y: torch.Tensor,
        grad_h_conv: torch.Tensor,
        uv: torch.Tensor,
        w_all: torch.Tensor,
        norm_w: torch.Tensor,
        prev_h: torch.Tensor,
        alpha_loop: torch.Tensor,
        h_conv: torch.Tensor,
        rstd: torch.Tensor,
        d_fine: int,
        med_dilation: int,
        has_prev: bool,
        has_dh_next: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dy_c = grad_y.contiguous()
        dhn_c = grad_h_conv.contiguous() if has_dh_next else dy_c.new_empty((1,))
        uv_c = uv.contiguous()
        w_c = w_all.contiguous()
        nw_c = norm_w.contiguous()
        ph_c = prev_h.contiguous() if has_prev else dy_c.new_empty((1,))
        al_c = alpha_loop.reshape(()).contiguous()
        hc_c = h_conv.contiguous()
        rs_c = rstd.contiguous()

        b_sz, t_len, two_d = uv_c.shape
        d_mix = two_d // 2
        k_sz = int(w_c.shape[-1])

        duv = torch.empty_like(uv_c)
        dh_tot = torch.empty((b_sz, t_len, d_mix), device=uv_c.device, dtype=uv_c.dtype)
        dprev_h = (
            torch.empty((b_sz, t_len, d_mix), device=uv_c.device, dtype=prev_h.dtype)
            if has_prev
            else uv_c.new_empty((1,))
        )

        # Pass 1: Fused SiLU gate + RMSNorm + cross-pass carry backward
        block_d = max(32, triton.next_power_of_2(d_mix))
        t_tile = 16
        n_t_tiles = triton.cdiv(t_len, t_tile)
        n_parts_norm = b_sz * n_t_tiles
        dnw_part = torch.empty((n_parts_norm, d_mix), device=uv_c.device, dtype=torch.float32)
        dg_part = (
            torch.empty((n_parts_norm,), device=uv_c.device, dtype=torch.float32)
            if has_prev
            else uv_c.new_empty((1,), dtype=torch.float32)
        )
        n_warps = 4 if block_d <= 512 else 8
        _convnext1d_bwd_norm_gate_kernel[(b_sz, n_t_tiles)](
            dy_c,
            dhn_c,
            uv_c,
            hc_c,
            rs_c,
            nw_c,
            ph_c,
            al_c,
            duv,
            dh_tot,
            dprev_h,
            dnw_part,
            dg_part,
            b_sz,
            t_len,
            d_mix,
            n_t_tiles,
            T_TILE=t_tile,
            BLOCK_D=block_d,
            HAS_PREV=bool(has_prev),
            HAS_DH_NEXT=bool(has_dh_next),
            num_warps=n_warps,
        )
        dnorm_w = dnw_part.sum(dim=0).to(norm_w.dtype)
        if has_prev:
            gamma = torch.tanh(alpha_loop.float())
            dalpha_loop = (dg_part.sum() * (1.0 - gamma * gamma)).view(alpha_loop.shape).to(
                alpha_loop.dtype
            )
        else:
            dalpha_loop = torch.zeros_like(alpha_loop)

        # Pass 2: Fused dual-scale causal DWConv1d backward (`du_val` + `dw_part`)
        block_dc = min(128, max(32, triton.next_power_of_2(d_mix)))
        t_chunk = 64
        n_t_chunks = triton.cdiv(t_len, t_chunk)
        n_d_blks = triton.cdiv(d_mix, block_dc)
        n_parts_c = b_sz * n_t_chunks
        dw_part = torch.empty((n_parts_c, d_mix, k_sz), device=uv_c.device, dtype=torch.float32)
        _convnext1d_bwd_dwconv_kernel[(b_sz, n_t_chunks, n_d_blks)](
            dh_tot,
            uv_c,
            w_c,
            duv,
            dw_part,
            b_sz,
            t_len,
            d_mix,
            int(d_fine),
            n_t_chunks,
            K=k_sz,
            MED_DIL=int(med_dilation),
            T_CHUNK=t_chunk,
            BLOCK_D=block_dc,
            num_warps=4,
        )
        dw_all = dw_part.sum(dim=0).to(w_all.dtype)
        return duv, dw_all, dnorm_w, dprev_h, dalpha_loop

    @_convnext1d_bwd_op.register_fake
    def _convnext1d_bwd_fake(
        grad_y: torch.Tensor,
        grad_h_conv: torch.Tensor,
        uv: torch.Tensor,
        w_all: torch.Tensor,
        norm_w: torch.Tensor,
        prev_h: torch.Tensor,
        alpha_loop: torch.Tensor,
        h_conv: torch.Tensor,
        rstd: torch.Tensor,
        d_fine: int,
        med_dilation: int,
        has_prev: bool,
        has_dh_next: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _ = (grad_y, grad_h_conv, h_conv, rstd, d_fine, med_dilation, has_dh_next)
        return (
            torch.empty_like(uv),
            torch.empty_like(w_all),
            torch.empty_like(norm_w),
            torch.empty_like(prev_h) if has_prev else uv.new_empty((1,)),
            torch.empty_like(alpha_loop),
        )

    def _convnext1d_setup_ctx(ctx: Any, inputs: Any, output: Any) -> None:
        uv, w_all, norm_w, prev_h, alpha_loop, d_fine, med_dilation, _eps, has_prev = inputs
        _y, h_conv, rstd = output
        ctx.save_for_backward(uv, w_all, norm_w, prev_h, alpha_loop, h_conv, rstd)
        ctx.d_fine = int(d_fine)
        ctx.med_dilation = int(med_dilation)
        ctx.has_prev = bool(has_prev)

    def _convnext1d_autograd_bwd(
        ctx: Any, grad_y: Any, grad_h_conv: Any, _grad_rstd: Any
    ) -> tuple[Any, Any, Any, Any, Any, None, None, None, None]:
        uv, w_all, norm_w, prev_h, alpha_loop, h_conv, rstd = ctx.saved_tensors
        has_dh = grad_h_conv is not None
        gy = grad_y if grad_y is not None else torch.zeros_like(h_conv)
        gh = grad_h_conv if has_dh else uv.new_empty((1,))
        duv, dw_all, dnorm_w, dprev_h, dalpha = _convnext1d_bwd_op(
            gy,
            gh,
            uv,
            w_all,
            norm_w,
            prev_h,
            alpha_loop,
            h_conv,
            rstd,
            ctx.d_fine,
            ctx.med_dilation,
            ctx.has_prev,
            has_dh,
        )
        return (
            duv,
            dw_all,
            dnorm_w,
            dprev_h if ctx.has_prev else None,
            dalpha if ctx.has_prev else None,
            None,
            None,
            None,
            None,
        )

    _convnext1d_fwd_op.register_autograd(
        _convnext1d_autograd_bwd, setup_context=_convnext1d_setup_ctx
    )


@register_kernel(
    "convnext1d_gated_norm",
    backend=Backend.CUDA,
    framework=Framework.TORCH,
    priority=100,
    dtypes=("bf16", "fp16", "fp32"),
    description="Fused Blackwell Triton dual-scale causal ConvNeXt-1D + cross-pass carry + RMSNorm + SiLU gate",
)
def convnext1d_gated_norm_triton(
    uv: Any,
    w_fine: Any,
    w_med: Any,
    norm_w: Any,
    prev_h: Any | None = None,
    alpha_loop: Any | None = None,
    *,
    med_dilation: int = 4,
    eps: float = 1e-6,
) -> tuple[Any, Any]:
    """Fused dual-scale causal ConvNeXt-1D + cross-pass carry + RMSNorm + SiLU gate."""
    d_fine = int(w_fine.shape[0])
    d_med = int(w_med.shape[0])
    d_mix = d_fine + d_med
    k_sz = int(w_fine.shape[-1])
    if (
        not HAS_TRITON
        or not HAS_TORCH
        or not uv.is_cuda
        or k_sz != 7
        or d_mix > 2048
        or uv.shape[-1] != 2 * d_mix
    ):
        return convnext1d_gated_norm_torch_ref(
            uv,
            w_fine,
            w_med,
            norm_w,
            prev_h=prev_h,
            alpha_loop=alpha_loop,
            med_dilation=med_dilation,
            eps=eps,
        )

    w_all = torch.cat((w_fine.reshape(d_fine, k_sz), w_med.reshape(d_med, k_sz)), dim=0)
    has_prev = (prev_h is not None) and (alpha_loop is not None)
    ph_in = prev_h if has_prev else uv.new_empty((1,))
    al_in = alpha_loop if has_prev else uv.new_zeros((1,), dtype=torch.float32)
    y, h_conv, _rstd = _convnext1d_fwd_op(
        uv,
        w_all,
        norm_w,
        ph_in,
        al_in,
        d_fine,
        int(med_dilation),
        float(eps),
        has_prev,
    )
    return y, h_conv


__all__ = [
    "convnext1d_gated_norm_torch_ref",
    "convnext1d_gated_norm_triton",
]
