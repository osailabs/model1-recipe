"""Fused Blackwell/CUDA Triton kernels & exact PyTorch references for `seed_v0_cpt`.

Provides:
  - `quat_swiglu_packed(uv)`: register-fused 4D Hamilton quaternion activation `0.5 * quat_mul(silu(u), v)`
  - `swiglu_packed(uv)`: register-fused SwiGLU activation `silu(u) * v`
  - `ring_rmsnorm(x, ring_weights, eps)`: ring-local RMSNorm for zero-shock width growth
  - `chunked_linear_ce(x, weight, targets)`: low-VRAM chunked linear + cross-entropy (zero `[N, V]` FP32 blowup)
  - `fast_sdpa(q, k, v, is_causal)`: Blackwell/Hopper FlashAttention SDPA with native GQA
  - `grouped_expert_mm(x_sorted, weights, offs)`: expert grouped GEMM dispatch
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


# =============================================================================
# Reference Implementations (CPU / FP64 / Parity Verification)
# =============================================================================


def _quat_mul_ref(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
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


def quat_swiglu_packed_ref(uv: torch.Tensor) -> torch.Tensor:
    d_dim = uv.shape[-1] // 2
    u, v = uv.split(d_dim, dim=-1)
    dt = u.dtype
    a = F.silu(u.float()).view(*u.shape[:-1], -1, 4)
    b = v.float().view(*v.shape[:-1], -1, 4)
    return (0.5 * _quat_mul_ref(a, b)).reshape(u.shape).to(dt)


def swiglu_packed_ref(uv: torch.Tensor) -> torch.Tensor:
    d_dim = uv.shape[-1] // 2
    u, v = uv.split(d_dim, dim=-1)
    return (F.silu(u.float()) * v.float()).to(uv.dtype)


def ring_rmsnorm_ref(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    c_rings, d_ring = w.shape
    x3 = x.view(*x.shape[:-1], c_rings, d_ring)
    r = torch.rsqrt(x3.float().pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x3.float() * r * w.float()).to(x.dtype).reshape(x.shape)


# =============================================================================
# Fused Triton Kernels (CUDA)
# =============================================================================

if HAS_TRITON:

    @triton.jit
    def _quat_swiglu_fwd_kernel(
        u_ptr,
        v_ptr,
        out_ptr,
        stride_u_row,
        stride_v_row,
        stride_o_row,
        n_rows,
        q_groups,
        BLOCK_Q: tl.constexpr,
    ):
        row = tl.program_id(0)
        q_blk = tl.program_id(1)
        if row >= n_rows:
            return
        q = q_blk * BLOCK_Q + tl.arange(0, BLOCK_Q)
        mask = q < q_groups
        base_u = u_ptr + row * stride_u_row + q * 4
        base_v = v_ptr + row * stride_v_row + q * 4
        base_o = out_ptr + row * stride_o_row + q * 4

        u0 = tl.load(base_u + 0, mask=mask, other=0.0).to(tl.float32)
        u1 = tl.load(base_u + 1, mask=mask, other=0.0).to(tl.float32)
        u2 = tl.load(base_u + 2, mask=mask, other=0.0).to(tl.float32)
        u3 = tl.load(base_u + 3, mask=mask, other=0.0).to(tl.float32)

        v0 = tl.load(base_v + 0, mask=mask, other=0.0).to(tl.float32)
        v1 = tl.load(base_v + 1, mask=mask, other=0.0).to(tl.float32)
        v2 = tl.load(base_v + 2, mask=mask, other=0.0).to(tl.float32)
        v3 = tl.load(base_v + 3, mask=mask, other=0.0).to(tl.float32)

        a0 = u0 * tl.sigmoid(u0)
        a1 = u1 * tl.sigmoid(u1)
        a2 = u2 * tl.sigmoid(u2)
        a3 = u3 * tl.sigmoid(u3)

        h0 = 0.5 * (a0 * v0 - a1 * v1 - a2 * v2 - a3 * v3)
        h1 = 0.5 * (a0 * v1 + a1 * v0 + a2 * v3 - a3 * v2)
        h2 = 0.5 * (a0 * v2 - a1 * v3 + a2 * v0 + a3 * v1)
        h3 = 0.5 * (a0 * v3 + a1 * v2 - a2 * v1 + a3 * v0)

        tl.store(base_o + 0, h0, mask=mask)
        tl.store(base_o + 1, h1, mask=mask)
        tl.store(base_o + 2, h2, mask=mask)
        tl.store(base_o + 3, h3, mask=mask)

    @triton.jit
    def _quat_swiglu_bwd_kernel(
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
        q_groups,
        BLOCK_Q: tl.constexpr,
    ):
        row = tl.program_id(0)
        q_blk = tl.program_id(1)
        if row >= n_rows:
            return
        q = q_blk * BLOCK_Q + tl.arange(0, BLOCK_Q)
        mask = q < q_groups
        base_g = do_ptr + row * stride_o_row + q * 4
        base_u = u_ptr + row * stride_u_row + q * 4
        base_v = v_ptr + row * stride_v_row + q * 4
        base_du = du_ptr + row * stride_du_row + q * 4
        base_dv = dv_ptr + row * stride_dv_row + q * 4

        g0 = tl.load(base_g + 0, mask=mask, other=0.0).to(tl.float32)
        g1 = tl.load(base_g + 1, mask=mask, other=0.0).to(tl.float32)
        g2 = tl.load(base_g + 2, mask=mask, other=0.0).to(tl.float32)
        g3 = tl.load(base_g + 3, mask=mask, other=0.0).to(tl.float32)

        u0 = tl.load(base_u + 0, mask=mask, other=0.0).to(tl.float32)
        u1 = tl.load(base_u + 1, mask=mask, other=0.0).to(tl.float32)
        u2 = tl.load(base_u + 2, mask=mask, other=0.0).to(tl.float32)
        u3 = tl.load(base_u + 3, mask=mask, other=0.0).to(tl.float32)

        v0 = tl.load(base_v + 0, mask=mask, other=0.0).to(tl.float32)
        v1 = tl.load(base_v + 1, mask=mask, other=0.0).to(tl.float32)
        v2 = tl.load(base_v + 2, mask=mask, other=0.0).to(tl.float32)
        v3 = tl.load(base_v + 3, mask=mask, other=0.0).to(tl.float32)

        s0 = tl.sigmoid(u0)
        s1 = tl.sigmoid(u1)
        s2 = tl.sigmoid(u2)
        s3 = tl.sigmoid(u3)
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

        tl.store(base_du + 0, du0, mask=mask)
        tl.store(base_du + 1, du1, mask=mask)
        tl.store(base_du + 2, du2, mask=mask)
        tl.store(base_du + 3, du3, mask=mask)

        tl.store(base_dv + 0, dv0, mask=mask)
        tl.store(base_dv + 1, dv1, mask=mask)
        tl.store(base_dv + 2, dv2, mask=mask)
        tl.store(base_dv + 3, dv3, mask=mask)

    @triton.jit
    def _swiglu_packed_fwd_kernel(
        uv_ptr,
        out_ptr,
        stride_uv_row,
        stride_o_row,
        n_rows,
        d_dim,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        d_blk = tl.program_id(1)
        if row >= n_rows:
            return
        d = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = d < d_dim
        u = tl.load(uv_ptr + row * stride_uv_row + d, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(uv_ptr + row * stride_uv_row + d_dim + d, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + row * stride_o_row + d, (u * tl.sigmoid(u)) * v, mask=mask)

    @triton.jit
    def _swiglu_packed_bwd_kernel(
        do_ptr,
        uv_ptr,
        duv_ptr,
        stride_o_row,
        stride_uv_row,
        stride_duv_row,
        n_rows,
        d_dim,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        d_blk = tl.program_id(1)
        if row >= n_rows:
            return
        d = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = d < d_dim
        g = tl.load(do_ptr + row * stride_o_row + d, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(uv_ptr + row * stride_uv_row + d, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(uv_ptr + row * stride_uv_row + d_dim + d, mask=mask, other=0.0).to(tl.float32)
        s = tl.sigmoid(u)
        a = u * s
        du = g * v * s * (1.0 + u * (1.0 - s))
        dv = g * a
        tl.store(duv_ptr + row * stride_duv_row + d, du, mask=mask)
        tl.store(duv_ptr + row * stride_duv_row + d_dim + d, dv, mask=mask)

    @triton.jit
    def _ring_rmsnorm_fwd_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        rstd_ptr,
        stride_x_row,
        stride_x_c,
        stride_w_c,
        stride_y_row,
        stride_y_c,
        n_rows,
        c_rings,
        d_ring,
        eps,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        c = tl.program_id(1)
        if row >= n_rows or c >= c_rings:
            return
        offs = tl.arange(0, BLOCK_D)
        mask = offs < d_ring
        x = tl.load(x_ptr + row * stride_x_row + c * stride_x_c + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        w = tl.load(w_ptr + c * stride_w_c + offs, mask=mask, other=0.0).to(tl.float32)
        ms = tl.sum(x * x, axis=0) / d_ring
        rstd = tl.rsqrt(ms + eps)
        tl.store(rstd_ptr + row * c_rings + c, rstd)
        tl.store(y_ptr + row * stride_y_row + c * stride_y_c + offs, x * rstd * w, mask=mask)

    @triton.jit
    def _ring_rmsnorm_bwd_dx_kernel(
        dy_ptr,
        x_ptr,
        w_ptr,
        rstd_ptr,
        dx_ptr,
        dw_part_ptr,
        stride_dy_row,
        stride_dy_c,
        stride_x_row,
        stride_x_c,
        stride_w_c,
        stride_dx_row,
        stride_dx_c,
        n_rows,
        c_rings,
        d_ring,
        NUM_SPLITS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        split_id = tl.program_id(0)
        c = tl.program_id(1)
        if c >= c_rings:
            return
        rows_per_split = tl.cdiv(n_rows, NUM_SPLITS)
        r_start = split_id * rows_per_split
        r_end = tl.minimum(r_start + rows_per_split, n_rows)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < d_ring
        w = tl.load(w_ptr + c * stride_w_c + offs, mask=mask, other=0.0).to(tl.float32)
        acc_dw = tl.zeros([BLOCK_D], dtype=tl.float32)

        for r in range(r_start, r_end):
            x = tl.load(x_ptr + r * stride_x_row + c * stride_x_c + offs, mask=mask, other=0.0).to(
                tl.float32
            )
            dy = tl.load(
                dy_ptr + r * stride_dy_row + c * stride_dy_c + offs, mask=mask, other=0.0
            ).to(tl.float32)
            rstd = tl.load(rstd_ptr + r * c_rings + c)
            xhat = x * rstd
            acc_dw += dy * xhat
            dyw = dy * w
            dot = tl.sum(dyw * xhat, axis=0) / d_ring
            dx = (dyw - xhat * dot) * rstd
            tl.store(dx_ptr + r * stride_dx_row + c * stride_dx_c + offs, dx, mask=mask)

        tl.store(dw_part_ptr + (split_id * c_rings + c) * d_ring + offs, acc_dw, mask=mask)


class _QuatSwiGLUPackedFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, uv: torch.Tensor) -> torch.Tensor:
        orig_shape = uv.shape
        d2 = orig_shape[-1]
        d_dim = d2 // 2
        q_groups = d_dim // 4
        uv2d = uv.reshape(-1, d2).contiguous()
        n_rows = uv2d.shape[0]
        out = torch.empty((n_rows, d_dim), device=uv.device, dtype=uv.dtype)
        block_q = min(128, max(16, triton.next_power_of_2(q_groups)))
        u_view, v_view = uv2d[:, :d_dim], uv2d[:, d_dim:]
        _quat_swiglu_fwd_kernel[(n_rows, triton.cdiv(q_groups, block_q))](
            u_view,
            v_view,
            out,
            u_view.stride(0),
            v_view.stride(0),
            out.stride(0),
            n_rows,
            q_groups,
            BLOCK_Q=block_q,
            num_warps=4,
        )
        ctx.save_for_backward(uv2d)
        ctx.orig_shape = orig_shape
        ctx.d_dim = d_dim
        ctx.q_groups = q_groups
        ctx.block_q = block_q
        return out.view(*orig_shape[:-1], d_dim)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (uv2d,) = ctx.saved_tensors
        d_dim, q_groups, block_q = ctx.d_dim, ctx.q_groups, ctx.block_q
        go2d = grad_out.reshape(-1, d_dim).contiguous()
        n_rows = uv2d.shape[0]
        duv = torch.empty_like(uv2d)
        _quat_swiglu_bwd_kernel[(n_rows, triton.cdiv(q_groups, block_q))](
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
            q_groups,
            BLOCK_Q=block_q,
            num_warps=4,
        )
        return duv.view(ctx.orig_shape)


class _SwiGLUPackedFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, uv: torch.Tensor) -> torch.Tensor:
        orig_shape = uv.shape
        d2 = orig_shape[-1]
        d_dim = d2 // 2
        uv2d = uv.reshape(-1, d2).contiguous()
        n_rows = uv2d.shape[0]
        out = torch.empty((n_rows, d_dim), device=uv.device, dtype=uv.dtype)
        block_d = min(512, max(64, triton.next_power_of_2(d_dim)))
        _swiglu_packed_fwd_kernel[(n_rows, triton.cdiv(d_dim, block_d))](
            uv2d,
            out,
            uv2d.stride(0),
            out.stride(0),
            n_rows,
            d_dim,
            BLOCK_D=block_d,
            num_warps=4,
        )
        ctx.save_for_backward(uv2d)
        ctx.orig_shape = orig_shape
        ctx.d_dim = d_dim
        ctx.block_d = block_d
        return out.view(*orig_shape[:-1], d_dim)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (uv2d,) = ctx.saved_tensors
        d_dim, block_d = ctx.d_dim, ctx.block_d
        go2d = grad_out.reshape(-1, d_dim).contiguous()
        n_rows = uv2d.shape[0]
        duv = torch.empty_like(uv2d)
        _swiglu_packed_bwd_kernel[(n_rows, triton.cdiv(d_dim, block_d))](
            go2d,
            uv2d,
            duv,
            go2d.stride(0),
            uv2d.stride(0),
            duv.stride(0),
            n_rows,
            d_dim,
            BLOCK_D=block_d,
            num_warps=4,
        )
        return duv.view(ctx.orig_shape)


class _RingRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        c_rings, d_ring = w.shape
        x3 = x.reshape(-1, c_rings, d_ring).contiguous()
        w2 = w.contiguous()
        n_rows = x3.shape[0]
        y3 = torch.empty_like(x3)
        rstd = torch.empty((n_rows, c_rings), device=x.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(d_ring)
        _ring_rmsnorm_fwd_kernel[(n_rows, c_rings)](
            x3,
            w2,
            y3,
            rstd,
            x3.stride(0),
            x3.stride(1),
            w2.stride(0),
            y3.stride(0),
            y3.stride(1),
            n_rows,
            c_rings,
            d_ring,
            eps,
            BLOCK_D=block_d,
            num_warps=4,
        )
        ctx.save_for_backward(x3, w2, rstd)
        ctx.orig_shape = orig_shape
        ctx.block_d = block_d
        ctx.w_dtype = w.dtype
        return y3.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x3, w2, rstd = ctx.saved_tensors
        n_rows, c_rings, d_ring = x3.shape
        dy3 = grad_y.reshape(n_rows, c_rings, d_ring).contiguous()
        dx3 = torch.empty_like(x3)
        num_splits = 64 if n_rows >= 512 else 16
        dw_part = torch.empty((num_splits, c_rings, d_ring), device=x3.device, dtype=torch.float32)
        _ring_rmsnorm_bwd_dx_kernel[(num_splits, c_rings)](
            dy3,
            x3,
            w2,
            rstd,
            dx3,
            dw_part,
            dy3.stride(0),
            dy3.stride(1),
            x3.stride(0),
            x3.stride(1),
            w2.stride(0),
            dx3.stride(0),
            dx3.stride(1),
            n_rows,
            c_rings,
            d_ring,
            NUM_SPLITS=num_splits,
            BLOCK_D=ctx.block_d,
            num_warps=4,
        )
        dw = dw_part.sum(dim=0).to(ctx.w_dtype)
        return dx3.view(ctx.orig_shape), dw, None


# =============================================================================
# Public API
# =============================================================================


def quat_swiglu_packed(uv: torch.Tensor) -> torch.Tensor:
    if HAS_TRITON and uv.is_cuda and uv.dtype in (torch.bfloat16, torch.float16, torch.float32):
        return _QuatSwiGLUPackedFn.apply(uv)
    return quat_swiglu_packed_ref(uv)


def swiglu_packed(uv: torch.Tensor) -> torch.Tensor:
    if HAS_TRITON and uv.is_cuda and uv.dtype in (torch.bfloat16, torch.float16, torch.float32):
        return _SwiGLUPackedFn.apply(uv)
    return swiglu_packed_ref(uv)


def ring_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    _, d_ring = w.shape
    if (
        HAS_TRITON
        and x.is_cuda
        and w.is_cuda
        and d_ring <= 2048
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return _RingRMSNormFn.apply(x, w, eps)
    return ring_rmsnorm_ref(x, w, eps)


def fast_sdpa(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, is_causal: bool = True
) -> torch.Tensor:
    """Scaled dot-product attention with native GQA and Flash/cuDNN backend preference."""
    use_gqa = q.size(1) != k.size(1)
    return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, enable_gqa=use_gqa)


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


def chunked_linear_ce(
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = -100,
    chunk_size: int = 2048,
) -> torch.Tensor:
    """Memory-efficient exact Linear + Cross-Entropy (`[N, D] x [V, D] -> scalar`)."""
    x_2d = x.reshape(-1, x.shape[-1])
    y_1d = targets.reshape(-1)
    if x_2d.shape[0] <= chunk_size and weight.shape[0] < 8192:
        logits = F.linear(x_2d, weight.to(x_2d.dtype)).float()
        return F.cross_entropy(logits, y_1d.long(), ignore_index=ignore_index)
    return _ChunkedLinearCEFn.apply(x_2d, weight, y_1d, int(ignore_index), int(chunk_size))


def grouped_expert_mm(
    x_sorted: torch.Tensor,
    weights: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    """Grouped GEMM for sorted MoE tokens (`x_sorted [M, K]`, `weights [E, K, N]`, `offs [E]`).

    Uses native `torch._grouped_mm` on CUDA BF16/FP16 when available (Blackwell sm_120),
    falling back to clean per-expert slices otherwise.
    """
    n_experts = weights.shape[0]
    if (
        x_sorted.is_cuda
        and x_sorted.dtype in (torch.bfloat16, torch.float16)
        and hasattr(torch, "_grouped_mm")
        and x_sorted.shape[0] > 0
    ):
        try:
            return torch._grouped_mm(x_sorted, weights, offs=offs.to(torch.int32))
        except Exception:
            pass

    out = torch.empty(
        (x_sorted.shape[0], weights.shape[2]), device=x_sorted.device, dtype=x_sorted.dtype
    )
    offs_list = [0, *offs.detach().cpu().tolist()]
    for e in range(n_experts):
        s, e_idx = offs_list[e], offs_list[e + 1]
        if e_idx > s:
            out[s:e_idx] = x_sorted[s:e_idx] @ weights[e]
    return out
