"""Vectorized coalesced multi-row Blackwell Triton activation & gating kernels.

Provides:
  - `quat_swiglu_packed_triton(uv)`: 128-bit coalesced 2D-tiled Hamilton quaternion SwiGLU
    using in-register `tl.reshape` + `tl.split`/`tl.join` (eliminates stride-4 scatter/gather).
  - `swiglu_packed_triton(uv)`: 128-bit coalesced 2D-tiled SwiGLU.
  - `rmsnorm_silu_mul_triton(g_in, e, e_norm_w, eps)`: fused `silu(g_in) * rmsnorm(e, e_norm_w)`
    for Per-Layer Embedding (PLE) gating in a single kernel launch.
"""

from __future__ import annotations

from typing import Any

from model1.common.backend import Backend, Framework
from model1.kernels.registry import register_kernel
from model1.kernels.triton._utils import HAS_TORCH, HAS_TRITON, get_num_sms, tl, torch, triton


def _quat_mul_torch_ref(a: Any, b: Any) -> Any:
    a0, a1, a2, a3 = a.unbind(-1)
    b0, b1, b2, b3 = b.unbind(-1)
    return torch.stack(
        (
            a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
            a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
            a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
            a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
        ),
        dim=-1,
    )


def quat_swiglu_packed_torch_ref(uv: Any) -> Any:
    """Exact float32-accumulated PyTorch reference for packed Hamilton quaternion SwiGLU."""
    d_dim = uv.shape[-1] // 2
    u, v = uv.split(d_dim, dim=-1)
    dt = u.dtype
    a = torch.nn.functional.silu(u.float()).view(*u.shape[:-1], -1, 4)
    b = v.float().view(*v.shape[:-1], -1, 4)
    return (0.5 * _quat_mul_torch_ref(a, b)).reshape(u.shape).to(dt)


def swiglu_packed_torch_ref(uv: Any) -> Any:
    """Exact float32-accumulated PyTorch reference for packed SwiGLU."""
    d_dim = uv.shape[-1] // 2
    u, v = uv.split(d_dim, dim=-1)
    return (torch.nn.functional.silu(u.float()) * v.float()).to(uv.dtype)


def rmsnorm_silu_mul_torch_ref(g_in: Any, e: Any, e_norm_w: Any, eps: float = 1e-6) -> Any:
    """Exact PyTorch reference for `silu(g_in) * rmsnorm(e, e_norm_w)` (PLE gate inner op)."""
    ef = e.float()
    e_norm = ef * torch.rsqrt(ef.pow(2).mean(dim=-1, keepdim=True) + eps) * e_norm_w.float()
    return (torch.nn.functional.silu(g_in.float()) * e_norm).to(g_in.dtype)


if HAS_TRITON:

    @triton.jit
    def _quat_swiglu_coalesced_fwd_kernel(
        u_ptr,
        v_ptr,
        out_ptr,
        stride_u_row,
        stride_v_row,
        stride_o_row,
        n_rows,
        d_dim,
        BLOCK_M: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_q = tl.program_id(1)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = pid_q * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = (rm < n_rows)[:, None] & (offs_d < d_dim)[None, :]
        rm64 = rm.to(tl.int64)

        u_raw = tl.load(
            u_ptr + rm64[:, None] * stride_u_row + offs_d[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        v_raw = tl.load(
            v_ptr + rm64[:, None] * stride_v_row + offs_d[None, :], mask=mask, other=0.0
        ).to(tl.float32)

        # Coalesced register deinterleave: [..., (q0,q1,q2,q3)] -> (q0, q1, q2, q3)
        u_e, u_o = tl.split(tl.reshape(u_raw, (BLOCK_M, BLOCK_Q, 2, 2)))
        u0, u2 = tl.split(u_e)
        u1, u3 = tl.split(u_o)

        v_e, v_o = tl.split(tl.reshape(v_raw, (BLOCK_M, BLOCK_Q, 2, 2)))
        v0, v2 = tl.split(v_e)
        v1, v3 = tl.split(v_o)

        a0 = u0 * tl.sigmoid(u0)
        a1 = u1 * tl.sigmoid(u1)
        a2 = u2 * tl.sigmoid(u2)
        a3 = u3 * tl.sigmoid(u3)

        h0 = 0.5 * (a0 * v0 - a1 * v1 - a2 * v2 - a3 * v3)
        h1 = 0.5 * (a0 * v1 + a1 * v0 + a2 * v3 - a3 * v2)
        h2 = 0.5 * (a0 * v2 - a1 * v3 + a2 * v0 + a3 * v1)
        h3 = 0.5 * (a0 * v3 + a1 * v2 - a2 * v1 + a3 * v0)

        h_packed = tl.reshape(tl.join(tl.join(h0, h2), tl.join(h1, h3)), (BLOCK_M, BLOCK_D))
        tl.store(out_ptr + rm64[:, None] * stride_o_row + offs_d[None, :], h_packed, mask=mask)

    @triton.jit
    def _quat_swiglu_coalesced_bwd_kernel(
        do_ptr,
        u_ptr,
        v_ptr,
        du_ptr,
        dv_ptr,
        stride_o_row,
        stride_u_row,
        stride_v_row,
        stride_du_row,
        stride_dv_row,
        n_rows,
        d_dim,
        BLOCK_M: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_q = tl.program_id(1)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = pid_q * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = (rm < n_rows)[:, None] & (offs_d < d_dim)[None, :]
        rm64 = rm.to(tl.int64)

        g_raw = tl.load(
            do_ptr + rm64[:, None] * stride_o_row + offs_d[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        u_raw = tl.load(
            u_ptr + rm64[:, None] * stride_u_row + offs_d[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        v_raw = tl.load(
            v_ptr + rm64[:, None] * stride_v_row + offs_d[None, :], mask=mask, other=0.0
        ).to(tl.float32)

        g_e, g_o = tl.split(tl.reshape(g_raw, (BLOCK_M, BLOCK_Q, 2, 2)))
        g0, g2 = tl.split(g_e)
        g1, g3 = tl.split(g_o)

        u_e, u_o = tl.split(tl.reshape(u_raw, (BLOCK_M, BLOCK_Q, 2, 2)))
        u0, u2 = tl.split(u_e)
        u1, u3 = tl.split(u_o)

        v_e, v_o = tl.split(tl.reshape(v_raw, (BLOCK_M, BLOCK_Q, 2, 2)))
        v0, v2 = tl.split(v_e)
        v1, v3 = tl.split(v_o)

        s0, s1, s2, s3 = tl.sigmoid(u0), tl.sigmoid(u1), tl.sigmoid(u2), tl.sigmoid(u3)
        a0, a1, a2, a3 = u0 * s0, u1 * s1, u2 * s2, u3 * s3

        da0 = 0.5 * (g0 * v0 + g1 * v1 + g2 * v2 + g3 * v3)
        da1 = 0.5 * (-g0 * v1 + g1 * v0 - g2 * v3 + g3 * v2)
        da2 = 0.5 * (-g0 * v2 + g1 * v3 + g2 * v0 - g3 * v1)
        da3 = 0.5 * (-g0 * v3 - g1 * v2 + g2 * v1 + g3 * v0)

        du0 = da0 * s0 * (1.0 + u0 * (1.0 - s0))
        du1 = da1 * s1 * (1.0 + u1 * (1.0 - s1))
        du2 = da2 * s2 * (1.0 + u2 * (1.0 - s2))
        du3 = da3 * s3 * (1.0 + u3 * (1.0 - s3))

        dv0 = 0.5 * (g0 * a0 + g1 * a1 + g2 * a2 + g3 * a3)
        dv1 = 0.5 * (-g0 * a1 + g1 * a0 + g2 * a3 - g3 * a2)
        dv2 = 0.5 * (-g0 * a2 - g1 * a3 + g2 * a0 + g3 * a1)
        dv3 = 0.5 * (-g0 * a3 + g1 * a2 - g2 * a1 + g3 * a0)

        du_packed = tl.reshape(tl.join(tl.join(du0, du2), tl.join(du1, du3)), (BLOCK_M, BLOCK_D))
        dv_packed = tl.reshape(tl.join(tl.join(dv0, dv2), tl.join(dv1, dv3)), (BLOCK_M, BLOCK_D))
        tl.store(du_ptr + rm64[:, None] * stride_du_row + offs_d[None, :], du_packed, mask=mask)
        tl.store(dv_ptr + rm64[:, None] * stride_dv_row + offs_d[None, :], dv_packed, mask=mask)

    @triton.jit
    def _swiglu_coalesced_fwd_kernel(
        uv_ptr,
        out_ptr,
        stride_uv_row,
        stride_o_row,
        n_rows,
        d_dim,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_d = tl.program_id(1)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = (rm < n_rows)[:, None] & (offs_d < d_dim)[None, :]
        rm64 = rm.to(tl.int64)
        u = tl.load(
            uv_ptr + rm64[:, None] * stride_uv_row + offs_d[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        v = tl.load(
            uv_ptr + rm64[:, None] * stride_uv_row + d_dim + offs_d[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        tl.store(
            out_ptr + rm64[:, None] * stride_o_row + offs_d[None, :],
            (u * tl.sigmoid(u)) * v,
            mask=mask,
        )

    @triton.jit
    def _swiglu_coalesced_bwd_kernel(
        do_ptr,
        uv_ptr,
        duv_ptr,
        stride_o_row,
        stride_uv_row,
        stride_duv_row,
        n_rows,
        d_dim,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_d = tl.program_id(1)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = (rm < n_rows)[:, None] & (offs_d < d_dim)[None, :]
        rm64 = rm.to(tl.int64)
        g = tl.load(
            do_ptr + rm64[:, None] * stride_o_row + offs_d[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        u = tl.load(
            uv_ptr + rm64[:, None] * stride_uv_row + offs_d[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        v = tl.load(
            uv_ptr + rm64[:, None] * stride_uv_row + d_dim + offs_d[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        s = tl.sigmoid(u)
        a = u * s
        du = g * v * s * (1.0 + u * (1.0 - s))
        dv = g * a
        tl.store(duv_ptr + rm64[:, None] * stride_duv_row + offs_d[None, :], du, mask=mask)
        tl.store(duv_ptr + rm64[:, None] * stride_duv_row + d_dim + offs_d[None, :], dv, mask=mask)

    @triton.jit
    def _rmsnorm_silu_mul_fwd_kernel(
        g_ptr,
        e_ptr,
        w_ptr,
        out_ptr,
        rstd_ptr,
        stride_g_row,
        stride_e_row,
        stride_o_row,
        n_rows,
        d_dim,
        inv_d,
        eps,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        row_mask = rm < n_rows
        d_mask = offs_d < d_dim
        mask = row_mask[:, None] & d_mask[None, :]
        rm64 = rm.to(tl.int64)

        w = tl.load(w_ptr + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        g = tl.load(
            g_ptr + rm64[:, None] * stride_g_row + offs_d[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        e = tl.load(
            e_ptr + rm64[:, None] * stride_e_row + offs_d[None, :], mask=mask, other=0.0
        ).to(tl.float32)

        ms = tl.sum(e * e, axis=1) * inv_d
        rstd = tl.rsqrt(ms + eps)
        tl.store(rstd_ptr + rm64, rstd, mask=row_mask)

        e_norm = e * rstd[:, None] * w[None, :]
        out = (g * tl.sigmoid(g)) * e_norm
        tl.store(out_ptr + rm64[:, None] * stride_o_row + offs_d[None, :], out, mask=mask)

    @triton.jit
    def _rmsnorm_silu_mul_bwd_kernel(
        do_ptr,
        g_ptr,
        e_ptr,
        w_ptr,
        rstd_ptr,
        dg_ptr,
        de_ptr,
        dw_part_ptr,
        stride_do_row,
        stride_g_row,
        stride_e_row,
        stride_dg_row,
        stride_de_row,
        n_rows,
        d_dim,
        inv_d,
        n_splits,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        split_id = tl.program_id(0)
        rows_per_split = tl.cdiv(n_rows, n_splits)
        r_start = split_id * rows_per_split
        r_end = tl.minimum(r_start + rows_per_split, n_rows)

        offs_m = tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < d_dim

        w = tl.load(w_ptr + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        acc_dw = tl.zeros([BLOCK_D], dtype=tl.float32)

        for r0 in range(r_start, r_end, BLOCK_M):
            rm = r0 + offs_m
            row_mask = rm < r_end
            mask = row_mask[:, None] & d_mask[None, :]
            rm64 = rm.to(tl.int64)

            do = tl.load(
                do_ptr + rm64[:, None] * stride_do_row + offs_d[None, :], mask=mask, other=0.0
            ).to(tl.float32)
            g = tl.load(
                g_ptr + rm64[:, None] * stride_g_row + offs_d[None, :], mask=mask, other=0.0
            ).to(tl.float32)
            e = tl.load(
                e_ptr + rm64[:, None] * stride_e_row + offs_d[None, :], mask=mask, other=0.0
            ).to(tl.float32)
            rstd = tl.load(rstd_ptr + rm64, mask=row_mask, other=0.0)

            sig = tl.sigmoid(g)
            silu_g = g * sig
            ehat = e * rstd[:, None]
            e_norm = ehat * w[None, :]

            # d_g = do * e_norm * d(silu(g))/dg
            dg = do * e_norm * (sig * (1.0 + g * (1.0 - sig)))
            tl.store(dg_ptr + rm64[:, None] * stride_dg_row + offs_d[None, :], dg, mask=mask)

            # d(e_norm) = do * silu(g) -> backprop through RMSNorm(e, w)
            dy = do * silu_g
            acc_dw += tl.sum(dy * ehat, axis=0)
            dyw = dy * w[None, :]
            dot = tl.sum(dyw * ehat, axis=1) * inv_d
            de = (dyw - ehat * dot[:, None]) * rstd[:, None]
            tl.store(de_ptr + rm64[:, None] * stride_de_row + offs_d[None, :], de, mask=mask)

        tl.store(dw_part_ptr + split_id * d_dim + offs_d, acc_dw, mask=d_mask)

    @torch.library.custom_op("model1::quat_swiglu_packed_fwd", mutates_args=())
    def _quat_swiglu_fwd_op(uv: torch.Tensor) -> torch.Tensor:
        orig_shape = uv.shape
        d2 = orig_shape[-1]
        d_dim = d2 // 2
        q_groups = d_dim // 4
        uv2d = uv.reshape(-1, d2).contiguous()
        n_rows = uv2d.shape[0]
        out = torch.empty((n_rows, d_dim), device=uv.device, dtype=uv.dtype)

        block_q = min(64, max(16, triton.next_power_of_2(q_groups)))
        block_d = 4 * block_q
        block_m = 16 if block_d <= 256 else 8
        u_view, v_view = uv2d[:, :d_dim], uv2d[:, d_dim:]
        grid = (triton.cdiv(n_rows, block_m), triton.cdiv(q_groups, block_q))
        _quat_swiglu_coalesced_fwd_kernel[grid](
            u_view,
            v_view,
            out,
            u_view.stride(0),
            v_view.stride(0),
            out.stride(0),
            n_rows,
            d_dim,
            BLOCK_M=block_m,
            BLOCK_Q=block_q,
            BLOCK_D=block_d,
            num_warps=4,
        )
        return out.view(*orig_shape[:-1], d_dim)

    @_quat_swiglu_fwd_op.register_fake
    def _quat_swiglu_fwd_fake(uv: torch.Tensor) -> torch.Tensor:
        d_dim = uv.shape[-1] // 2
        return torch.empty((*uv.shape[:-1], d_dim), device=uv.device, dtype=uv.dtype)

    @torch.library.custom_op("model1::quat_swiglu_packed_bwd", mutates_args=())
    def _quat_swiglu_bwd_op(grad_out: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
        orig_shape = uv.shape
        d2 = orig_shape[-1]
        d_dim = d2 // 2
        q_groups = d_dim // 4
        uv2d = uv.reshape(-1, d2).contiguous()
        go2d = grad_out.reshape(-1, d_dim).contiguous()
        n_rows = uv2d.shape[0]
        duv = torch.empty_like(uv2d)
        block_q = min(64, max(16, triton.next_power_of_2(q_groups)))
        block_d = 4 * block_q
        block_m = 16 if block_d <= 256 else 8
        grid = (triton.cdiv(n_rows, block_m), triton.cdiv(q_groups, block_q))
        _quat_swiglu_coalesced_bwd_kernel[grid](
            go2d,
            uv2d[:, :d_dim],
            uv2d[:, d_dim:],
            duv[:, :d_dim],
            duv[:, d_dim:],
            go2d.stride(0),
            uv2d.stride(0),
            uv2d.stride(0),
            duv.stride(0),
            duv.stride(0),
            n_rows,
            d_dim,
            BLOCK_M=block_m,
            BLOCK_Q=block_q,
            BLOCK_D=block_d,
            num_warps=4,
        )
        return duv.view(orig_shape)

    @_quat_swiglu_bwd_op.register_fake
    def _quat_swiglu_bwd_fake(grad_out: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
        _ = grad_out
        return torch.empty_like(uv)

    def _quat_swiglu_setup_ctx(ctx: Any, inputs: Any, output: Any) -> None:
        (uv,) = inputs
        _ = output
        ctx.save_for_backward(uv)

    def _quat_swiglu_autograd_bwd(ctx: Any, grad_out: Any) -> Any:
        (uv,) = ctx.saved_tensors
        return _quat_swiglu_bwd_op(grad_out, uv)

    _quat_swiglu_fwd_op.register_autograd(
        _quat_swiglu_autograd_bwd, setup_context=_quat_swiglu_setup_ctx
    )

    @torch.library.custom_op("model1::swiglu_packed_fwd", mutates_args=())
    def _swiglu_fwd_op(uv: torch.Tensor) -> torch.Tensor:
        orig_shape = uv.shape
        d2 = orig_shape[-1]
        d_dim = d2 // 2
        uv2d = uv.reshape(-1, d2).contiguous()
        n_rows = uv2d.shape[0]
        out = torch.empty((n_rows, d_dim), device=uv.device, dtype=uv.dtype)
        block_d = min(256, max(64, triton.next_power_of_2(d_dim)))
        block_m = 16 if block_d <= 256 else 8
        grid = (triton.cdiv(n_rows, block_m), triton.cdiv(d_dim, block_d))
        _swiglu_coalesced_fwd_kernel[grid](
            uv2d,
            out,
            uv2d.stride(0),
            out.stride(0),
            n_rows,
            d_dim,
            BLOCK_M=block_m,
            BLOCK_D=block_d,
            num_warps=4,
        )
        return out.view(*orig_shape[:-1], d_dim)

    @_swiglu_fwd_op.register_fake
    def _swiglu_fwd_fake(uv: torch.Tensor) -> torch.Tensor:
        d_dim = uv.shape[-1] // 2
        return torch.empty((*uv.shape[:-1], d_dim), device=uv.device, dtype=uv.dtype)

    @torch.library.custom_op("model1::swiglu_packed_bwd", mutates_args=())
    def _swiglu_bwd_op(grad_out: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
        orig_shape = uv.shape
        d2 = orig_shape[-1]
        d_dim = d2 // 2
        uv2d = uv.reshape(-1, d2).contiguous()
        go2d = grad_out.reshape(-1, d_dim).contiguous()
        n_rows = uv2d.shape[0]
        duv = torch.empty_like(uv2d)
        block_d = min(256, max(64, triton.next_power_of_2(d_dim)))
        block_m = 16 if block_d <= 256 else 8
        grid = (triton.cdiv(n_rows, block_m), triton.cdiv(d_dim, block_d))
        _swiglu_coalesced_bwd_kernel[grid](
            go2d,
            uv2d,
            duv,
            go2d.stride(0),
            uv2d.stride(0),
            duv.stride(0),
            n_rows,
            d_dim,
            BLOCK_M=block_m,
            BLOCK_D=block_d,
            num_warps=4,
        )
        return duv.view(orig_shape)

    @_swiglu_bwd_op.register_fake
    def _swiglu_bwd_fake(grad_out: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
        _ = grad_out
        return torch.empty_like(uv)

    def _swiglu_setup_ctx(ctx: Any, inputs: Any, output: Any) -> None:
        (uv,) = inputs
        _ = output
        ctx.save_for_backward(uv)

    def _swiglu_autograd_bwd(ctx: Any, grad_out: Any) -> Any:
        (uv,) = ctx.saved_tensors
        return _swiglu_bwd_op(grad_out, uv)

    _swiglu_fwd_op.register_autograd(_swiglu_autograd_bwd, setup_context=_swiglu_setup_ctx)

    @torch.library.custom_op("model1::rmsnorm_silu_mul_fwd", mutates_args=())
    def _rmsnorm_silu_mul_fwd_op(
        g_in: torch.Tensor, e: torch.Tensor, e_norm_w: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = g_in.shape
        d_dim = orig_shape[-1]
        g2 = g_in.reshape(-1, d_dim).contiguous()
        e2 = e.reshape(-1, d_dim).contiguous()
        w1 = e_norm_w.contiguous()
        n_rows = g2.shape[0]
        out = torch.empty_like(g2)
        rstd = torch.empty((n_rows,), device=g_in.device, dtype=torch.float32)

        block_d = triton.next_power_of_2(d_dim)
        block_m = 32 if block_d <= 64 else (16 if block_d <= 256 else 8)
        _rmsnorm_silu_mul_fwd_kernel[(triton.cdiv(n_rows, block_m),)](
            g2,
            e2,
            w1,
            out,
            rstd,
            g2.stride(0),
            e2.stride(0),
            out.stride(0),
            n_rows,
            d_dim,
            1.0 / float(d_dim),
            float(eps),
            BLOCK_M=block_m,
            BLOCK_D=block_d,
            num_warps=4,
        )
        return out.view(orig_shape), rstd

    @_rmsnorm_silu_mul_fwd_op.register_fake
    def _rmsnorm_silu_mul_fwd_fake(
        g_in: torch.Tensor, e: torch.Tensor, e_norm_w: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _ = (e, e_norm_w, eps)
        n_rows = g_in.numel() // g_in.shape[-1]
        return (
            torch.empty_like(g_in),
            torch.empty((n_rows,), device=g_in.device, dtype=torch.float32),
        )

    @torch.library.custom_op("model1::rmsnorm_silu_mul_bwd", mutates_args=())
    def _rmsnorm_silu_mul_bwd_op(
        grad_out: torch.Tensor,
        g_in: torch.Tensor,
        e: torch.Tensor,
        e_norm_w: torch.Tensor,
        rstd: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = g_in.shape
        d_dim = orig_shape[-1]
        g2 = g_in.reshape(-1, d_dim).contiguous()
        e2 = e.reshape(-1, d_dim).contiguous()
        w1 = e_norm_w.contiguous()
        rstd_c = rstd.contiguous()
        n_rows = g2.shape[0]
        do2 = grad_out.reshape(n_rows, d_dim).contiguous()
        dg = torch.empty_like(g2)
        de = torch.empty_like(e2)
        block_d = triton.next_power_of_2(d_dim)
        block_m = 32 if block_d <= 64 else (16 if block_d <= 256 else 8)
        num_sms = get_num_sms(g2.device)
        n_splits = min(triton.cdiv(n_rows, block_m), max(16, num_sms * 4))
        dw_part = torch.empty((n_splits, d_dim), device=g2.device, dtype=torch.float32)
        _rmsnorm_silu_mul_bwd_kernel[(n_splits,)](
            do2,
            g2,
            e2,
            w1,
            rstd_c,
            dg,
            de,
            dw_part,
            do2.stride(0),
            g2.stride(0),
            e2.stride(0),
            dg.stride(0),
            de.stride(0),
            n_rows,
            d_dim,
            1.0 / float(d_dim),
            n_splits,
            BLOCK_M=block_m,
            BLOCK_D=block_d,
            num_warps=4,
        )
        dw = dw_part.sum(dim=0).to(e_norm_w.dtype)
        return dg.view(orig_shape), de.view(orig_shape), dw

    @_rmsnorm_silu_mul_bwd_op.register_fake
    def _rmsnorm_silu_mul_bwd_fake(
        grad_out: torch.Tensor,
        g_in: torch.Tensor,
        e: torch.Tensor,
        e_norm_w: torch.Tensor,
        rstd: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _ = (grad_out, rstd)
        return torch.empty_like(g_in), torch.empty_like(e), torch.empty_like(e_norm_w)

    def _rmsnorm_silu_mul_setup_ctx(ctx: Any, inputs: Any, output: Any) -> None:
        g_in, e, e_norm_w, _eps = inputs
        _out, rstd = output
        ctx.mark_non_differentiable(rstd)
        ctx.save_for_backward(g_in, e, e_norm_w, rstd)

    def _rmsnorm_silu_mul_autograd_bwd(
        ctx: Any, grad_out: Any, _grad_rstd: Any
    ) -> tuple[Any, Any, Any, None]:
        g_in, e, e_norm_w, rstd = ctx.saved_tensors
        dg, de, dw = _rmsnorm_silu_mul_bwd_op(grad_out, g_in, e, e_norm_w, rstd)
        return dg, de, dw, None

    _rmsnorm_silu_mul_fwd_op.register_autograd(
        _rmsnorm_silu_mul_autograd_bwd, setup_context=_rmsnorm_silu_mul_setup_ctx
    )


def quat_swiglu_packed_triton(uv: Any) -> Any:
    """Blackwell coalesced multi-row Hamilton quaternion SwiGLU with PyTorch fallback."""
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for quat_swiglu_packed_triton")
    d_dim = uv.shape[-1] // 2
    if (
        HAS_TRITON
        and uv.is_cuda
        and d_dim % 4 == 0
        and uv.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return _quat_swiglu_fwd_op(uv)
    return quat_swiglu_packed_torch_ref(uv)


def swiglu_packed_triton(uv: Any) -> Any:
    """Blackwell coalesced multi-row packed SwiGLU with PyTorch fallback."""
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for swiglu_packed_triton")
    if HAS_TRITON and uv.is_cuda and uv.dtype in (torch.bfloat16, torch.float16, torch.float32):
        return _swiglu_fwd_op(uv)
    return swiglu_packed_torch_ref(uv)


def rmsnorm_silu_mul_triton(g_in: Any, e: Any, e_norm_w: Any, eps: float = 1e-6) -> Any:
    """Fused `silu(g_in) * rmsnorm(e, e_norm_w)` Triton kernel with PyTorch fallback."""
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for rmsnorm_silu_mul_triton")
    d_dim = g_in.shape[-1]
    if (
        HAS_TRITON
        and g_in.is_cuda
        and e.is_cuda
        and d_dim <= 1024
        and g_in.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        out, _rstd = _rmsnorm_silu_mul_fwd_op(g_in, e, e_norm_w, float(eps))
        return out
    return rmsnorm_silu_mul_torch_ref(g_in, e, e_norm_w, eps=eps)


if HAS_TRITON:
    register_kernel(
        "quat_swiglu",
        backend=Backend.CUDA,
        framework=Framework.TORCH,
        priority=50,
        dtypes=("fp32", "bf16", "fp16"),
        description="Blackwell 128-bit coalesced multi-row Triton QuatSwiGLU",
    )(quat_swiglu_packed_triton)
