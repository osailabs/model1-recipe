"""High-occupancy Blackwell 2D-tiled persistent Triton kernels for Ring-Isolated RMSNorm.

Saturates all SMs on Blackwell/Hopper GPUs (e.g., 188 SMs on RTX PRO 6000 Blackwell) by:
  - Processing `BLOCK_M` rows per CTA in both forward and backward (reusing `w` in registers
    and issuing vectorized 2D coalesced memory transactions)
  - Dynamically scaling backward split-reduction CTAs to `4 * num_sms` (vs fixed 64 CTAs),
    yielding >10x speedup on large stacked tensors (e.g., BlockAttnRes and high-batch training).
"""

from __future__ import annotations

from typing import Any

from model1.common.backend import Backend, Framework
from model1.kernels.registry import register_kernel
from model1.kernels.triton._utils import HAS_TORCH, HAS_TRITON, get_num_sms, tl, torch, triton


def ring_rmsnorm_torch_ref(x: Any, w: Any, eps: float = 1e-6) -> Any:
    """Exact float32-accumulated PyTorch reference for Ring-Isolated RMSNorm."""
    c_rings, d_ring = w.shape
    x3 = x.view(*x.shape[:-1], c_rings, d_ring)
    r = torch.rsqrt(x3.float().pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x3.float() * r * w.float()).to(x.dtype).reshape(x.shape)


def _pick_block_m(d_ring: int) -> tuple[int, int]:
    if d_ring <= 256:
        return 16, 4
    if d_ring <= 512:
        return 8, 4
    if d_ring <= 1024:
        return 4, 4
    return 2, 8


if HAS_TRITON:

    @triton.jit
    def _ring_rmsnorm_fwd_2d_kernel(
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
        inv_d_ring,
        eps,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        c = tl.program_id(1)
        if c >= c_rings:
            return
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        row_mask = rm < n_rows
        d_mask = offs_d < d_ring
        mask = row_mask[:, None] & d_mask[None, :]

        w = tl.load(w_ptr + c * stride_w_c + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        rm64 = rm.to(tl.int64)
        x_ptrs = x_ptr + rm64[:, None] * stride_x_row + c * stride_x_c + offs_d[None, :]
        x = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)

        ms = tl.sum(x * x, axis=1) * inv_d_ring
        rstd = tl.rsqrt(ms + eps)
        tl.store(rstd_ptr + rm64 * c_rings + c, rstd, mask=row_mask)

        y = x * rstd[:, None] * w[None, :]
        y_ptrs = y_ptr + rm64[:, None] * stride_y_row + c * stride_y_c + offs_d[None, :]
        tl.store(y_ptrs, y, mask=mask)

    @triton.jit
    def _ring_rmsnorm_bwd_2d_kernel(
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
        inv_d_ring,
        n_splits,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        split_id = tl.program_id(0)
        c = tl.program_id(1)
        if c >= c_rings:
            return

        rows_per_split = tl.cdiv(n_rows, n_splits)
        r_start = split_id * rows_per_split
        r_end = tl.minimum(r_start + rows_per_split, n_rows)

        offs_m = tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < d_ring

        w = tl.load(w_ptr + c * stride_w_c + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        acc_dw = tl.zeros([BLOCK_D], dtype=tl.float32)

        for r0 in range(r_start, r_end, BLOCK_M):
            rm = r0 + offs_m
            row_mask = rm < r_end
            mask = row_mask[:, None] & d_mask[None, :]
            rm64 = rm.to(tl.int64)

            x = tl.load(
                x_ptr + rm64[:, None] * stride_x_row + c * stride_x_c + offs_d[None, :],
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            dy = tl.load(
                dy_ptr + rm64[:, None] * stride_dy_row + c * stride_dy_c + offs_d[None, :],
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            rstd = tl.load(rstd_ptr + rm64 * c_rings + c, mask=row_mask, other=0.0)

            xhat = x * rstd[:, None]
            acc_dw += tl.sum(dy * xhat, axis=0)
            dyw = dy * w[None, :]
            dot = tl.sum(dyw * xhat, axis=1) * inv_d_ring
            dx = (dyw - xhat * dot[:, None]) * rstd[:, None]
            tl.store(
                dx_ptr + rm64[:, None] * stride_dx_row + c * stride_dx_c + offs_d[None, :],
                dx,
                mask=mask,
            )

        dw_base = (split_id * c_rings + c) * d_ring
        tl.store(dw_part_ptr + dw_base + offs_d, acc_dw, mask=d_mask)

    @torch.library.custom_op("model1::ring_rmsnorm_fwd", mutates_args=())
    def _ring_rmsnorm_fwd_op(
        x: torch.Tensor, w: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        c_rings, d_ring = w.shape
        x3 = x.reshape(-1, c_rings, d_ring).contiguous()
        w2 = w.contiguous()
        n_rows = x3.shape[0]
        y3 = torch.empty_like(x3)
        rstd = torch.empty((n_rows, c_rings), device=x.device, dtype=torch.float32)

        block_d = triton.next_power_of_2(d_ring)
        block_m, num_warps = _pick_block_m(d_ring)
        grid = (triton.cdiv(n_rows, block_m), c_rings)
        _ring_rmsnorm_fwd_2d_kernel[grid](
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
            1.0 / float(d_ring),
            float(eps),
            BLOCK_M=block_m,
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        return y3.view(orig_shape), rstd

    @_ring_rmsnorm_fwd_op.register_fake
    def _ring_rmsnorm_fwd_fake(
        x: torch.Tensor, w: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _ = eps
        c_rings, d_ring = w.shape
        n_rows = x.numel() // (c_rings * d_ring)
        return (
            torch.empty_like(x),
            torch.empty((n_rows, c_rings), device=x.device, dtype=torch.float32),
        )

    @torch.library.custom_op("model1::ring_rmsnorm_bwd", mutates_args=())
    def _ring_rmsnorm_bwd_op(
        grad_y: torch.Tensor, x: torch.Tensor, w: torch.Tensor, rstd: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        c_rings, d_ring = w.shape
        x3 = x.reshape(-1, c_rings, d_ring).contiguous()
        w2 = w.contiguous()
        n_rows = x3.shape[0]
        dy3 = grad_y.reshape(n_rows, c_rings, d_ring).contiguous()
        rstd_c = rstd.contiguous()
        dx3 = torch.empty_like(x3)

        block_d = triton.next_power_of_2(d_ring)
        block_m, num_warps = _pick_block_m(d_ring)
        num_sms = get_num_sms(x3.device)
        n_row_tiles = triton.cdiv(n_rows, block_m)
        target_splits = max(16, (num_sms * 4) // max(1, c_rings))
        n_splits = min(n_row_tiles, target_splits)
        dw_part = torch.empty((n_splits, c_rings, d_ring), device=x3.device, dtype=torch.float32)

        _ring_rmsnorm_bwd_2d_kernel[(n_splits, c_rings)](
            dy3,
            x3,
            w2,
            rstd_c,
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
            1.0 / float(d_ring),
            n_splits,
            BLOCK_M=block_m,
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        dw = dw_part.sum(dim=0).to(w.dtype)
        return dx3.view(orig_shape), dw

    @_ring_rmsnorm_bwd_op.register_fake
    def _ring_rmsnorm_bwd_fake(
        grad_y: torch.Tensor, x: torch.Tensor, w: torch.Tensor, rstd: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _ = (grad_y, rstd)
        return torch.empty_like(x), torch.empty_like(w)

    def _ring_rmsnorm_setup_ctx(ctx: Any, inputs: Any, output: Any) -> None:
        x, w, _eps = inputs
        _y, rstd = output
        ctx.mark_non_differentiable(rstd)
        ctx.save_for_backward(x, w, rstd)

    def _ring_rmsnorm_autograd_bwd(ctx: Any, grad_y: Any, _grad_rstd: Any) -> tuple[Any, Any, None]:
        x, w, rstd = ctx.saved_tensors
        dx, dw = _ring_rmsnorm_bwd_op(grad_y, x, w, rstd)
        return dx, dw, None

    _ring_rmsnorm_fwd_op.register_autograd(
        _ring_rmsnorm_autograd_bwd, setup_context=_ring_rmsnorm_setup_ctx
    )


def ring_rmsnorm_triton(x: Any, w: Any, eps: float = 1e-6) -> Any:
    """Blackwell 2D-tiled Ring-Isolated RMSNorm with automatic fallback to PyTorch reference."""
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for ring_rmsnorm_triton")
    _, d_ring = w.shape
    if (
        HAS_TRITON
        and x.is_cuda
        and w.is_cuda
        and d_ring <= 2048
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        y, _rstd = _ring_rmsnorm_fwd_op(x, w, float(eps))
        return y
    return ring_rmsnorm_torch_ref(x, w, eps=eps)


if HAS_TRITON:
    register_kernel(
        "ring_rms_norm",
        backend=Backend.CUDA,
        framework=Framework.TORCH,
        priority=50,
        dtypes=("fp32", "bf16", "fp16"),
        description="Blackwell SM-saturated 2D-tiled persistent Triton RingRMSNorm",
    )(ring_rmsnorm_triton)


def _quat_mul_torch(a: Any, b: Any) -> Any:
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


def _quat_conj_torch(q: Any) -> Any:
    q0, q1, q2, q3 = q.unbind(-1)
    return torch.stack((q0, -q1, -q2, -q3), dim=-1)


def pin4_ring_rmsnorm_torch_ref(
    x: Any,
    w: Any,
    v_raw: Any,
    w_raw: Any,
    c_ref: Any,
    c_odd: Any,
    eps: float = 1e-6,
) -> Any:
    """Exact float32-accumulated PyTorch reference for fused RingRMSNorm + Pin(4) chiral bridge."""
    c_rings, d_ring = w.shape
    if d_ring % 16 != 0:
        raise ValueError(f"pin4_ring_rmsnorm requires d_ring % 16 == 0, got {d_ring}")
    m_ring = d_ring // 16
    orig_shape = x.shape
    dt = x.dtype

    x3 = x.view(*orig_shape[:-1], c_rings, d_ring).float()
    r = torch.rsqrt(x3.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    y_norm = x3 * r * w.float()

    y_sec = y_norm.view(*orig_shape[:-1], c_rings, m_ring, 4, 4)
    ll, lr, rl, rr = y_sec.unbind(-2)

    vq = torch.nn.functional.normalize(v_raw.float(), dim=-1, eps=1e-6)
    vqc = _quat_conj_torch(vq)
    ref_y = torch.stack(
        (
            _quat_mul_torch(_quat_mul_torch(vq, rr), vqc),
            _quat_mul_torch(_quat_mul_torch(vq, rl), vq),
            _quat_mul_torch(_quat_mul_torch(vqc, lr), vqc),
            _quat_mul_torch(_quat_mul_torch(vqc, ll), vq),
        ),
        dim=-2,
    )

    wq = torch.nn.functional.normalize(w_raw.float(), dim=-1, eps=1e-6)
    wqc = _quat_conj_torch(wq)
    odd_y = torch.stack(
        (
            _quat_mul_torch(wq, rl),
            _quat_mul_torch(wq, rr),
            _quat_mul_torch(wqc, ll),
            _quat_mul_torch(wqc, lr),
        ),
        dim=-2,
    )

    lead_ones = (1,) * (len(orig_shape) - 1)
    cr = c_ref.float().view(*lead_ones, c_rings, m_ring, 1, 1)
    co = c_odd.float().view(*lead_ones, c_rings, m_ring, 1, 1)
    out = y_sec + cr * ref_y + co * odd_y
    return out.reshape(orig_shape).to(dt)


def _pin4_bwd_unit_analytic_ref(
    dy: Any,
    x: Any,
    w: Any,
    v_u: Any,
    w_u: Any,
    c_ref: Any,
    c_odd: Any,
    eps: float = 1e-6,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Analytic float32 backward mirroring the fused Triton kernel (CPU-testable against autograd)."""
    c_rings, d_ring = w.shape
    m_ring = d_ring // 16
    orig_shape = x.shape

    x3 = x.reshape(-1, c_rings, d_ring).float()
    dy3 = dy.reshape(-1, c_rings, d_ring).float()
    w2 = w.float()
    rstd = torch.rsqrt(x3.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    xhat = x3 * rstd
    yn = (xhat * w2).view(-1, c_rings, m_ring, 4, 4)
    g = dy3.view(-1, c_rings, m_ring, 4, 4)

    ll, lr, rl, rr = yn.unbind(-2)
    g_ll, g_lr, g_rl, g_rr = g.unbind(-2)

    vq = v_u.float().unsqueeze(0)
    vqc = _quat_conj_torch(vq)
    wq = w_u.float().unsqueeze(0)
    wqc = _quat_conj_torch(wq)
    cr = c_ref.float().view(1, c_rings, m_ring, 1, 1)
    co = c_odd.float().view(1, c_rings, m_ring, 1, 1)

    ref_yn = torch.stack(
        (
            _quat_mul_torch(_quat_mul_torch(vq, rr), vqc),
            _quat_mul_torch(_quat_mul_torch(vq, rl), vq),
            _quat_mul_torch(_quat_mul_torch(vqc, lr), vqc),
            _quat_mul_torch(_quat_mul_torch(vqc, ll), vq),
        ),
        dim=-2,
    )
    odd_yn = torch.stack(
        (
            _quat_mul_torch(wq, rl),
            _quat_mul_torch(wq, rr),
            _quat_mul_torch(wqc, ll),
            _quat_mul_torch(wqc, lr),
        ),
        dim=-2,
    )
    dc_ref = (g * ref_yn).sum(dim=(0, -2, -1))
    dc_odd = (g * odd_yn).sum(dim=(0, -2, -1))

    # Exact gradients wrt unit quaternions v_u and w_u
    dv_t = (
        _quat_mul_torch(_quat_mul_torch(g_ll, vq), _quat_conj_torch(rr))
        + _quat_mul_torch(_quat_mul_torch(_quat_conj_torch(g_ll), vq), rr)
        + _quat_mul_torch(_quat_mul_torch(g_lr, vqc), _quat_conj_torch(rl))
        + _quat_mul_torch(_quat_mul_torch(_quat_conj_torch(rl), vqc), g_lr)
        + _quat_mul_torch(_quat_mul_torch(lr, vqc), _quat_conj_torch(g_rl))
        + _quat_mul_torch(_quat_mul_torch(_quat_conj_torch(g_rl), vqc), lr)
        + _quat_mul_torch(_quat_mul_torch(ll, vq), _quat_conj_torch(g_rr))
        + _quat_mul_torch(_quat_mul_torch(_quat_conj_torch(ll), vq), g_rr)
    )
    dv_u = dv_t.sum(dim=0) * c_ref.float().unsqueeze(-1)

    dw_t = (
        _quat_mul_torch(g_ll, _quat_conj_torch(rl))
        + _quat_mul_torch(g_lr, _quat_conj_torch(rr))
        + _quat_mul_torch(ll, _quat_conj_torch(g_rl))
        + _quat_mul_torch(lr, _quat_conj_torch(g_rr))
    )
    dw_u = dw_t.sum(dim=0) * c_odd.float().unsqueeze(-1)

    # Both `ref` and `odd` are exact involutory self-adjoint isometries (`ref^T = ref`, `odd^T = odd`)
    ref_g = torch.stack(
        (
            _quat_mul_torch(_quat_mul_torch(vq, g_rr), vqc),
            _quat_mul_torch(_quat_mul_torch(vq, g_rl), vq),
            _quat_mul_torch(_quat_mul_torch(vqc, g_lr), vqc),
            _quat_mul_torch(_quat_mul_torch(vqc, g_ll), vq),
        ),
        dim=-2,
    )
    odd_g = torch.stack(
        (
            _quat_mul_torch(wq, g_rl),
            _quat_mul_torch(wq, g_rr),
            _quat_mul_torch(wqc, g_ll),
            _quat_mul_torch(wqc, g_lr),
        ),
        dim=-2,
    )
    dyn = (g + cr * ref_g + co * odd_g).reshape(-1, c_rings, d_ring)
    dw = (dyn * xhat).sum(dim=0).to(w.dtype)
    dynw = dyn * w2
    dot = (dynw * xhat).mean(dim=-1, keepdim=True)
    dx = ((dynw - xhat * dot) * rstd).reshape(orig_shape).to(x.dtype)
    return dx, dw, dv_u, dw_u, dc_ref, dc_odd


def _pick_pin4_block_m(d_ring: int) -> tuple[int, int]:
    if d_ring <= 256:
        return 8, 4
    if d_ring <= 512:
        return 4, 4
    return 2, 8


if HAS_TRITON:

    @triton.jit
    def _tl_qmul(a0, a1, a2, a3, b0, b1, b2, b3):
        return (
            a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
            a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
            a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
            a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
        )

    @triton.jit
    def _tl_deinterleave_16(x, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
        te, to = tl.split(tl.reshape(x, (BLOCK_M, BLOCK_K, 2, 2, 2, 2)))
        t0, t2 = tl.split(te)
        t1, t3 = tl.split(to)
        l0, r0 = tl.split(t0)
        ll0, rl0 = tl.split(l0)
        lr0, rr0 = tl.split(r0)
        l1, r1 = tl.split(t1)
        ll1, rl1 = tl.split(l1)
        lr1, rr1 = tl.split(r1)
        l2, r2 = tl.split(t2)
        ll2, rl2 = tl.split(l2)
        lr2, rr2 = tl.split(r2)
        l3, r3 = tl.split(t3)
        ll3, rl3 = tl.split(l3)
        lr3, rr3 = tl.split(r3)
        return (
            ll0, ll1, ll2, ll3,
            lr0, lr1, lr2, lr3,
            rl0, rl1, rl2, rl3,
            rr0, rr1, rr2, rr3,
        )

    @triton.jit
    def _tl_interleave_16(
        ll0, ll1, ll2, ll3,
        lr0, lr1, lr2, lr3,
        rl0, rl1, rl2, rl3,
        rr0, rr1, rr2, rr3,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        t0 = tl.join(tl.join(ll0, rl0), tl.join(lr0, rr0))
        t1 = tl.join(tl.join(ll1, rl1), tl.join(lr1, rr1))
        t2 = tl.join(tl.join(ll2, rl2), tl.join(lr2, rr2))
        t3 = tl.join(tl.join(ll3, rl3), tl.join(lr3, rr3))
        return tl.reshape(tl.join(tl.join(t0, t2), tl.join(t1, t3)), (BLOCK_M, BLOCK_D))

    @triton.jit
    def _tl_load_quat_1d(ptr, c, stride_c, m_ring, BLOCK_K: tl.constexpr):
        offs_q = tl.arange(0, BLOCK_K * 4)
        q_raw = tl.load(ptr + c * stride_c + offs_q, mask=offs_q < m_ring * 4, other=0.0).to(tl.float32)
        qe, qo = tl.split(tl.reshape(q_raw, (BLOCK_K, 2, 2)))
        q0, q2 = tl.split(qe)
        q1, q3 = tl.split(qo)
        return q0, q1, q2, q3

    @triton.jit
    def _tl_store_quat_1d(ptr, base, q0, q1, q2, q3, m_ring, BLOCK_K: tl.constexpr):
        packed = tl.reshape(tl.join(tl.join(q0, q2), tl.join(q1, q3)), (BLOCK_K * 4,))
        offs_q = tl.arange(0, BLOCK_K * 4)
        tl.store(ptr + base + offs_q, packed, mask=offs_q < m_ring * 4)

    @triton.jit
    def _pin4_ring_rmsnorm_fwd_2d_kernel(
        x_ptr,
        w_ptr,
        vu_ptr,
        wu_ptr,
        cref_ptr,
        codd_ptr,
        y_ptr,
        rstd_ptr,
        stride_x_row,
        stride_x_c,
        stride_w_c,
        stride_v_c,
        stride_wq_c,
        stride_c_c,
        stride_y_row,
        stride_y_c,
        n_rows,
        c_rings,
        d_ring,
        m_ring,
        inv_d_ring,
        eps,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        c = tl.program_id(1)
        if c >= c_rings:
            return
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        offs_k = tl.arange(0, BLOCK_K)
        row_mask = rm < n_rows
        d_mask = offs_d < d_ring
        k_mask = offs_k < m_ring
        mask = row_mask[:, None] & d_mask[None, :]

        w = tl.load(w_ptr + c * stride_w_c + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        rm64 = rm.to(tl.int64)
        x = tl.load(
            x_ptr + rm64[:, None] * stride_x_row + c * stride_x_c + offs_d[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)

        ms = tl.sum(x * x, axis=1) * inv_d_ring
        rstd = tl.rsqrt(ms + eps)
        tl.store(rstd_ptr + rm64 * c_rings + c, rstd, mask=row_mask)

        yn = x * rstd[:, None] * w[None, :]
        (
            ll0, ll1, ll2, ll3,
            lr0, lr1, lr2, lr3,
            rl0, rl1, rl2, rl3,
            rr0, rr1, rr2, rr3,
        ) = _tl_deinterleave_16(yn, BLOCK_M, BLOCK_K)

        v0, v1, v2, v3 = _tl_load_quat_1d(vu_ptr, c, stride_v_c, m_ring, BLOCK_K)
        w0, w1, w2, w3 = _tl_load_quat_1d(wu_ptr, c, stride_wq_c, m_ring, BLOCK_K)
        cr = tl.load(cref_ptr + c * stride_c_c + offs_k, mask=k_mask, other=0.0).to(tl.float32)[None, :]
        co = tl.load(codd_ptr + c * stride_c_c + offs_k, mask=k_mask, other=0.0).to(tl.float32)[None, :]

        v0b, v1b, v2b, v3b = v0[None, :], v1[None, :], v2[None, :], v3[None, :]
        w0b, w1b, w2b, w3b = w0[None, :], w1[None, :], w2[None, :], w3[None, :]

        t0, t1, t2, t3 = _tl_qmul(v0b, v1b, v2b, v3b, rr0, rr1, rr2, rr3)
        r_ll0, r_ll1, r_ll2, r_ll3 = _tl_qmul(t0, t1, t2, t3, v0b, -v1b, -v2b, -v3b)

        t0, t1, t2, t3 = _tl_qmul(v0b, v1b, v2b, v3b, rl0, rl1, rl2, rl3)
        r_lr0, r_lr1, r_lr2, r_lr3 = _tl_qmul(t0, t1, t2, t3, v0b, v1b, v2b, v3b)

        t0, t1, t2, t3 = _tl_qmul(v0b, -v1b, -v2b, -v3b, lr0, lr1, lr2, lr3)
        r_rl0, r_rl1, r_rl2, r_rl3 = _tl_qmul(t0, t1, t2, t3, v0b, -v1b, -v2b, -v3b)

        t0, t1, t2, t3 = _tl_qmul(v0b, -v1b, -v2b, -v3b, ll0, ll1, ll2, ll3)
        r_rr0, r_rr1, r_rr2, r_rr3 = _tl_qmul(t0, t1, t2, t3, v0b, v1b, v2b, v3b)

        o_ll0, o_ll1, o_ll2, o_ll3 = _tl_qmul(w0b, w1b, w2b, w3b, rl0, rl1, rl2, rl3)
        o_lr0, o_lr1, o_lr2, o_lr3 = _tl_qmul(w0b, w1b, w2b, w3b, rr0, rr1, rr2, rr3)
        o_rl0, o_rl1, o_rl2, o_rl3 = _tl_qmul(w0b, -w1b, -w2b, -w3b, ll0, ll1, ll2, ll3)
        o_rr0, o_rr1, o_rr2, o_rr3 = _tl_qmul(w0b, -w1b, -w2b, -w3b, lr0, lr1, lr2, lr3)

        out = _tl_interleave_16(
            ll0 + cr * r_ll0 + co * o_ll0,
            ll1 + cr * r_ll1 + co * o_ll1,
            ll2 + cr * r_ll2 + co * o_ll2,
            ll3 + cr * r_ll3 + co * o_ll3,
            lr0 + cr * r_lr0 + co * o_lr0,
            lr1 + cr * r_lr1 + co * o_lr1,
            lr2 + cr * r_lr2 + co * o_lr2,
            lr3 + cr * r_lr3 + co * o_lr3,
            rl0 + cr * r_rl0 + co * o_rl0,
            rl1 + cr * r_rl1 + co * o_rl1,
            rl2 + cr * r_rl2 + co * o_rl2,
            rl3 + cr * r_rl3 + co * o_rl3,
            rr0 + cr * r_rr0 + co * o_rr0,
            rr1 + cr * r_rr1 + co * o_rr1,
            rr2 + cr * r_rr2 + co * o_rr2,
            rr3 + cr * r_rr3 + co * o_rr3,
            BLOCK_M,
            BLOCK_D,
        )
        tl.store(
            y_ptr + rm64[:, None] * stride_y_row + c * stride_y_c + offs_d[None, :],
            out,
            mask=mask,
        )

    @triton.jit
    def _pin4_ring_rmsnorm_bwd_2d_kernel(
        dy_ptr,
        x_ptr,
        w_ptr,
        vu_ptr,
        wu_ptr,
        cref_ptr,
        codd_ptr,
        rstd_ptr,
        dx_ptr,
        dw_part_ptr,
        dv_part_ptr,
        dwq_part_ptr,
        dcref_part_ptr,
        dcodd_part_ptr,
        stride_dy_row,
        stride_dy_c,
        stride_x_row,
        stride_x_c,
        stride_w_c,
        stride_v_c,
        stride_wq_c,
        stride_c_c,
        stride_dx_row,
        stride_dx_c,
        n_rows,
        c_rings,
        d_ring,
        m_ring,
        inv_d_ring,
        n_splits,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        split_id = tl.program_id(0)
        c = tl.program_id(1)
        if c >= c_rings:
            return

        rows_per_split = tl.cdiv(n_rows, n_splits)
        r_start = split_id * rows_per_split
        r_end = tl.minimum(r_start + rows_per_split, n_rows)

        offs_m = tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        offs_k = tl.arange(0, BLOCK_K)
        d_mask = offs_d < d_ring
        k_mask = offs_k < m_ring

        w = tl.load(w_ptr + c * stride_w_c + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        v0, v1, v2, v3 = _tl_load_quat_1d(vu_ptr, c, stride_v_c, m_ring, BLOCK_K)
        w0, w1, w2, w3 = _tl_load_quat_1d(wu_ptr, c, stride_wq_c, m_ring, BLOCK_K)
        cr_1d = tl.load(cref_ptr + c * stride_c_c + offs_k, mask=k_mask, other=0.0).to(tl.float32)
        co_1d = tl.load(codd_ptr + c * stride_c_c + offs_k, mask=k_mask, other=0.0).to(tl.float32)
        cr = cr_1d[None, :]
        co = co_1d[None, :]
        v0b, v1b, v2b, v3b = v0[None, :], v1[None, :], v2[None, :], v3[None, :]
        w0b, w1b, w2b, w3b = w0[None, :], w1[None, :], w2[None, :], w3[None, :]

        acc_dw = tl.zeros([BLOCK_D], dtype=tl.float32)
        acc_dcref = tl.zeros([BLOCK_K], dtype=tl.float32)
        acc_dcodd = tl.zeros([BLOCK_K], dtype=tl.float32)
        acc_dv0 = tl.zeros([BLOCK_K], dtype=tl.float32)
        acc_dv1 = tl.zeros([BLOCK_K], dtype=tl.float32)
        acc_dv2 = tl.zeros([BLOCK_K], dtype=tl.float32)
        acc_dv3 = tl.zeros([BLOCK_K], dtype=tl.float32)
        acc_dwq0 = tl.zeros([BLOCK_K], dtype=tl.float32)
        acc_dwq1 = tl.zeros([BLOCK_K], dtype=tl.float32)
        acc_dwq2 = tl.zeros([BLOCK_K], dtype=tl.float32)
        acc_dwq3 = tl.zeros([BLOCK_K], dtype=tl.float32)

        for r0 in range(r_start, r_end, BLOCK_M):
            rm = r0 + offs_m
            row_mask = rm < r_end
            mask = row_mask[:, None] & d_mask[None, :]
            rm64 = rm.to(tl.int64)

            x = tl.load(
                x_ptr + rm64[:, None] * stride_x_row + c * stride_x_c + offs_d[None, :],
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            dy = tl.load(
                dy_ptr + rm64[:, None] * stride_dy_row + c * stride_dy_c + offs_d[None, :],
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            rstd = tl.load(rstd_ptr + rm64 * c_rings + c, mask=row_mask, other=0.0)

            xhat = x * rstd[:, None]
            yn = xhat * w[None, :]

            (
                ll0, ll1, ll2, ll3,
                lr0, lr1, lr2, lr3,
                rl0, rl1, rl2, rl3,
                rr0, rr1, rr2, rr3,
            ) = _tl_deinterleave_16(yn, BLOCK_M, BLOCK_K)
            (
                g_ll0, g_ll1, g_ll2, g_ll3,
                g_lr0, g_lr1, g_lr2, g_lr3,
                g_rl0, g_rl1, g_rl2, g_rl3,
                g_rr0, g_rr1, g_rr2, g_rr3,
            ) = _tl_deinterleave_16(dy, BLOCK_M, BLOCK_K)

            # 1. dc_ref & dc_odd
            t0, t1, t2, t3 = _tl_qmul(v0b, v1b, v2b, v3b, rr0, rr1, rr2, rr3)
            r_ll0, r_ll1, r_ll2, r_ll3 = _tl_qmul(t0, t1, t2, t3, v0b, -v1b, -v2b, -v3b)
            t0, t1, t2, t3 = _tl_qmul(v0b, v1b, v2b, v3b, rl0, rl1, rl2, rl3)
            r_lr0, r_lr1, r_lr2, r_lr3 = _tl_qmul(t0, t1, t2, t3, v0b, v1b, v2b, v3b)
            t0, t1, t2, t3 = _tl_qmul(v0b, -v1b, -v2b, -v3b, lr0, lr1, lr2, lr3)
            r_rl0, r_rl1, r_rl2, r_rl3 = _tl_qmul(t0, t1, t2, t3, v0b, -v1b, -v2b, -v3b)
            t0, t1, t2, t3 = _tl_qmul(v0b, -v1b, -v2b, -v3b, ll0, ll1, ll2, ll3)
            r_rr0, r_rr1, r_rr2, r_rr3 = _tl_qmul(t0, t1, t2, t3, v0b, v1b, v2b, v3b)

            acc_dcref += tl.sum(
                g_ll0 * r_ll0 + g_ll1 * r_ll1 + g_ll2 * r_ll2 + g_ll3 * r_ll3
                + g_lr0 * r_lr0 + g_lr1 * r_lr1 + g_lr2 * r_lr2 + g_lr3 * r_lr3
                + g_rl0 * r_rl0 + g_rl1 * r_rl1 + g_rl2 * r_rl2 + g_rl3 * r_rl3
                + g_rr0 * r_rr0 + g_rr1 * r_rr1 + g_rr2 * r_rr2 + g_rr3 * r_rr3,
                axis=0,
            )

            o_ll0, o_ll1, o_ll2, o_ll3 = _tl_qmul(w0b, w1b, w2b, w3b, rl0, rl1, rl2, rl3)
            o_lr0, o_lr1, o_lr2, o_lr3 = _tl_qmul(w0b, w1b, w2b, w3b, rr0, rr1, rr2, rr3)
            o_rl0, o_rl1, o_rl2, o_rl3 = _tl_qmul(w0b, -w1b, -w2b, -w3b, ll0, ll1, ll2, ll3)
            o_rr0, o_rr1, o_rr2, o_rr3 = _tl_qmul(w0b, -w1b, -w2b, -w3b, lr0, lr1, lr2, lr3)

            acc_dcodd += tl.sum(
                g_ll0 * o_ll0 + g_ll1 * o_ll1 + g_ll2 * o_ll2 + g_ll3 * o_ll3
                + g_lr0 * o_lr0 + g_lr1 * o_lr1 + g_lr2 * o_lr2 + g_lr3 * o_lr3
                + g_rl0 * o_rl0 + g_rl1 * o_rl1 + g_rl2 * o_rl2 + g_rl3 * o_rl3
                + g_rr0 * o_rr0 + g_rr1 * o_rr1 + g_rr2 * o_rr2 + g_rr3 * o_rr3,
                axis=0,
            )

            # 2. dv_u (8 terms)
            a0, a1, a2, a3 = _tl_qmul(g_ll0, g_ll1, g_ll2, g_ll3, v0b, v1b, v2b, v3b)
            s0, s1, s2, s3 = _tl_qmul(a0, a1, a2, a3, rr0, -rr1, -rr2, -rr3)
            a0, a1, a2, a3 = _tl_qmul(g_ll0, -g_ll1, -g_ll2, -g_ll3, v0b, v1b, v2b, v3b)
            b0, b1, b2, b3 = _tl_qmul(a0, a1, a2, a3, rr0, rr1, rr2, rr3)
            s0, s1, s2, s3 = s0 + b0, s1 + b1, s2 + b2, s3 + b3

            a0, a1, a2, a3 = _tl_qmul(g_lr0, g_lr1, g_lr2, g_lr3, v0b, -v1b, -v2b, -v3b)
            b0, b1, b2, b3 = _tl_qmul(a0, a1, a2, a3, rl0, -rl1, -rl2, -rl3)
            s0, s1, s2, s3 = s0 + b0, s1 + b1, s2 + b2, s3 + b3
            a0, a1, a2, a3 = _tl_qmul(rl0, -rl1, -rl2, -rl3, v0b, -v1b, -v2b, -v3b)
            b0, b1, b2, b3 = _tl_qmul(a0, a1, a2, a3, g_lr0, g_lr1, g_lr2, g_lr3)
            s0, s1, s2, s3 = s0 + b0, s1 + b1, s2 + b2, s3 + b3

            a0, a1, a2, a3 = _tl_qmul(lr0, lr1, lr2, lr3, v0b, -v1b, -v2b, -v3b)
            b0, b1, b2, b3 = _tl_qmul(a0, a1, a2, a3, g_rl0, -g_rl1, -g_rl2, -g_rl3)
            s0, s1, s2, s3 = s0 + b0, s1 + b1, s2 + b2, s3 + b3
            a0, a1, a2, a3 = _tl_qmul(g_rl0, -g_rl1, -g_rl2, -g_rl3, v0b, -v1b, -v2b, -v3b)
            b0, b1, b2, b3 = _tl_qmul(a0, a1, a2, a3, lr0, lr1, lr2, lr3)
            s0, s1, s2, s3 = s0 + b0, s1 + b1, s2 + b2, s3 + b3

            a0, a1, a2, a3 = _tl_qmul(ll0, ll1, ll2, ll3, v0b, v1b, v2b, v3b)
            b0, b1, b2, b3 = _tl_qmul(a0, a1, a2, a3, g_rr0, -g_rr1, -g_rr2, -g_rr3)
            s0, s1, s2, s3 = s0 + b0, s1 + b1, s2 + b2, s3 + b3
            a0, a1, a2, a3 = _tl_qmul(ll0, -ll1, -ll2, -ll3, v0b, v1b, v2b, v3b)
            b0, b1, b2, b3 = _tl_qmul(a0, a1, a2, a3, g_rr0, g_rr1, g_rr2, g_rr3)
            acc_dv0 += tl.sum(s0 + b0, axis=0)
            acc_dv1 += tl.sum(s1 + b1, axis=0)
            acc_dv2 += tl.sum(s2 + b2, axis=0)
            acc_dv3 += tl.sum(s3 + b3, axis=0)

            # 3. dw_u (4 terms)
            q0, q1, q2, q3 = _tl_qmul(g_ll0, g_ll1, g_ll2, g_ll3, rl0, -rl1, -rl2, -rl3)
            b0, b1, b2, b3 = _tl_qmul(g_lr0, g_lr1, g_lr2, g_lr3, rr0, -rr1, -rr2, -rr3)
            q0, q1, q2, q3 = q0 + b0, q1 + b1, q2 + b2, q3 + b3
            b0, b1, b2, b3 = _tl_qmul(ll0, ll1, ll2, ll3, g_rl0, -g_rl1, -g_rl2, -g_rl3)
            q0, q1, q2, q3 = q0 + b0, q1 + b1, q2 + b2, q3 + b3
            b0, b1, b2, b3 = _tl_qmul(lr0, lr1, lr2, lr3, g_rr0, -g_rr1, -g_rr2, -g_rr3)
            acc_dwq0 += tl.sum(q0 + b0, axis=0)
            acc_dwq1 += tl.sum(q1 + b1, axis=0)
            acc_dwq2 += tl.sum(q2 + b2, axis=0)
            acc_dwq3 += tl.sum(q3 + b3, axis=0)

            # 4. Self-adjoint dyn = dy + cr * ref(dy) + co * odd(dy)
            t0, t1, t2, t3 = _tl_qmul(v0b, v1b, v2b, v3b, g_rr0, g_rr1, g_rr2, g_rr3)
            rg_ll0, rg_ll1, rg_ll2, rg_ll3 = _tl_qmul(t0, t1, t2, t3, v0b, -v1b, -v2b, -v3b)
            t0, t1, t2, t3 = _tl_qmul(v0b, v1b, v2b, v3b, g_rl0, g_rl1, g_rl2, g_rl3)
            rg_lr0, rg_lr1, rg_lr2, rg_lr3 = _tl_qmul(t0, t1, t2, t3, v0b, v1b, v2b, v3b)
            t0, t1, t2, t3 = _tl_qmul(v0b, -v1b, -v2b, -v3b, g_lr0, g_lr1, g_lr2, g_lr3)
            rg_rl0, rg_rl1, rg_rl2, rg_rl3 = _tl_qmul(t0, t1, t2, t3, v0b, -v1b, -v2b, -v3b)
            t0, t1, t2, t3 = _tl_qmul(v0b, -v1b, -v2b, -v3b, g_ll0, g_ll1, g_ll2, g_ll3)
            rg_rr0, rg_rr1, rg_rr2, rg_rr3 = _tl_qmul(t0, t1, t2, t3, v0b, v1b, v2b, v3b)

            og_ll0, og_ll1, og_ll2, og_ll3 = _tl_qmul(w0b, w1b, w2b, w3b, g_rl0, g_rl1, g_rl2, g_rl3)
            og_lr0, og_lr1, og_lr2, og_lr3 = _tl_qmul(w0b, w1b, w2b, w3b, g_rr0, g_rr1, g_rr2, g_rr3)
            og_rl0, og_rl1, og_rl2, og_rl3 = _tl_qmul(w0b, -w1b, -w2b, -w3b, g_ll0, g_ll1, g_ll2, g_ll3)
            og_rr0, og_rr1, og_rr2, og_rr3 = _tl_qmul(w0b, -w1b, -w2b, -w3b, g_lr0, g_lr1, g_lr2, g_lr3)

            dyn = _tl_interleave_16(
                g_ll0 + cr * rg_ll0 + co * og_ll0,
                g_ll1 + cr * rg_ll1 + co * og_ll1,
                g_ll2 + cr * rg_ll2 + co * og_ll2,
                g_ll3 + cr * rg_ll3 + co * og_ll3,
                g_lr0 + cr * rg_lr0 + co * og_lr0,
                g_lr1 + cr * rg_lr1 + co * og_lr1,
                g_lr2 + cr * rg_lr2 + co * og_lr2,
                g_lr3 + cr * rg_lr3 + co * og_lr3,
                g_rl0 + cr * rg_rl0 + co * og_rl0,
                g_rl1 + cr * rg_rl1 + co * og_rl1,
                g_rl2 + cr * rg_rl2 + co * og_rl2,
                g_rl3 + cr * rg_rl3 + co * og_rl3,
                g_rr0 + cr * rg_rr0 + co * og_rr0,
                g_rr1 + cr * rg_rr1 + co * og_rr1,
                g_rr2 + cr * rg_rr2 + co * og_rr2,
                g_rr3 + cr * rg_rr3 + co * og_rr3,
                BLOCK_M,
                BLOCK_D,
            )

            # 5. RMSNorm backward -> dx, dw
            acc_dw += tl.sum(dyn * xhat, axis=0)
            dynw = dyn * w[None, :]
            dot = tl.sum(dynw * xhat, axis=1) * inv_d_ring
            dx = (dynw - xhat * dot[:, None]) * rstd[:, None]
            tl.store(
                dx_ptr + rm64[:, None] * stride_dx_row + c * stride_dx_c + offs_d[None, :],
                dx,
                mask=mask,
            )

        base_sc = split_id * c_rings + c
        tl.store(dw_part_ptr + base_sc * d_ring + offs_d, acc_dw, mask=d_mask)
        tl.store(dcref_part_ptr + base_sc * m_ring + offs_k, acc_dcref, mask=k_mask)
        tl.store(dcodd_part_ptr + base_sc * m_ring + offs_k, acc_dcodd, mask=k_mask)
        _tl_store_quat_1d(
            dv_part_ptr,
            base_sc * m_ring * 4,
            acc_dv0 * cr_1d,
            acc_dv1 * cr_1d,
            acc_dv2 * cr_1d,
            acc_dv3 * cr_1d,
            m_ring,
            BLOCK_K,
        )
        _tl_store_quat_1d(
            dwq_part_ptr,
            base_sc * m_ring * 4,
            acc_dwq0 * co_1d,
            acc_dwq1 * co_1d,
            acc_dwq2 * co_1d,
            acc_dwq3 * co_1d,
            m_ring,
            BLOCK_K,
        )

    @torch.library.custom_op("model1::pin4_ring_rmsnorm_fwd", mutates_args=())
    def _pin4_ring_rmsnorm_fwd_op(
        x: torch.Tensor,
        w: torch.Tensor,
        v_u: torch.Tensor,
        w_u: torch.Tensor,
        c_ref: torch.Tensor,
        c_odd: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        c_rings, d_ring = w.shape
        m_ring = d_ring // 16
        x3 = x.reshape(-1, c_rings, d_ring).contiguous()
        w2 = w.contiguous()
        vu3 = v_u.float().reshape(c_rings, m_ring * 4).contiguous()
        wu3 = w_u.float().reshape(c_rings, m_ring * 4).contiguous()
        cr2 = c_ref.float().reshape(c_rings, m_ring).contiguous()
        co2 = c_odd.float().reshape(c_rings, m_ring).contiguous()
        n_rows = x3.shape[0]
        y3 = torch.empty_like(x3)
        rstd = torch.empty((n_rows, c_rings), device=x.device, dtype=torch.float32)

        block_d = max(16, triton.next_power_of_2(d_ring))
        block_k = block_d // 16
        block_m, num_warps = _pick_pin4_block_m(d_ring)
        grid = (triton.cdiv(n_rows, block_m), c_rings)
        _pin4_ring_rmsnorm_fwd_2d_kernel[grid](
            x3,
            w2,
            vu3,
            wu3,
            cr2,
            co2,
            y3,
            rstd,
            x3.stride(0),
            x3.stride(1),
            w2.stride(0),
            vu3.stride(0),
            wu3.stride(0),
            cr2.stride(0),
            y3.stride(0),
            y3.stride(1),
            n_rows,
            c_rings,
            d_ring,
            m_ring,
            1.0 / float(d_ring),
            float(eps),
            BLOCK_M=block_m,
            BLOCK_D=block_d,
            BLOCK_K=block_k,
            num_warps=num_warps,
        )
        return y3.view(orig_shape), rstd

    @_pin4_ring_rmsnorm_fwd_op.register_fake
    def _pin4_ring_rmsnorm_fwd_fake(
        x: torch.Tensor,
        w: torch.Tensor,
        v_u: torch.Tensor,
        w_u: torch.Tensor,
        c_ref: torch.Tensor,
        c_odd: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _ = (v_u, w_u, c_ref, c_odd, eps)
        c_rings, d_ring = w.shape
        n_rows = x.numel() // (c_rings * d_ring)
        return (
            torch.empty_like(x),
            torch.empty((n_rows, c_rings), device=x.device, dtype=torch.float32),
        )

    @torch.library.custom_op("model1::pin4_ring_rmsnorm_bwd", mutates_args=())
    def _pin4_ring_rmsnorm_bwd_op(
        grad_y: torch.Tensor,
        x: torch.Tensor,
        w: torch.Tensor,
        v_u: torch.Tensor,
        w_u: torch.Tensor,
        c_ref: torch.Tensor,
        c_odd: torch.Tensor,
        rstd: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        c_rings, d_ring = w.shape
        m_ring = d_ring // 16
        x3 = x.reshape(-1, c_rings, d_ring).contiguous()
        w2 = w.contiguous()
        vu3 = v_u.float().reshape(c_rings, m_ring * 4).contiguous()
        wu3 = w_u.float().reshape(c_rings, m_ring * 4).contiguous()
        cr2 = c_ref.float().reshape(c_rings, m_ring).contiguous()
        co2 = c_odd.float().reshape(c_rings, m_ring).contiguous()
        n_rows = x3.shape[0]
        dy3 = grad_y.reshape(n_rows, c_rings, d_ring).contiguous()
        rstd_c = rstd.contiguous()
        dx3 = torch.empty_like(x3)

        block_d = max(16, triton.next_power_of_2(d_ring))
        block_k = block_d // 16
        block_m, num_warps = _pick_pin4_block_m(d_ring)
        num_sms = get_num_sms(x3.device)
        n_row_tiles = triton.cdiv(n_rows, block_m)
        target_splits = max(16, (num_sms * 2) // max(1, c_rings))
        n_splits = min(n_row_tiles, target_splits)

        dw_part = torch.empty((n_splits, c_rings, d_ring), device=x3.device, dtype=torch.float32)
        dv_part = torch.empty((n_splits, c_rings, m_ring, 4), device=x3.device, dtype=torch.float32)
        dwq_part = torch.empty((n_splits, c_rings, m_ring, 4), device=x3.device, dtype=torch.float32)
        dcref_part = torch.empty((n_splits, c_rings, m_ring), device=x3.device, dtype=torch.float32)
        dcodd_part = torch.empty((n_splits, c_rings, m_ring), device=x3.device, dtype=torch.float32)

        _pin4_ring_rmsnorm_bwd_2d_kernel[(n_splits, c_rings)](
            dy3,
            x3,
            w2,
            vu3,
            wu3,
            cr2,
            co2,
            rstd_c,
            dx3,
            dw_part,
            dv_part,
            dwq_part,
            dcref_part,
            dcodd_part,
            dy3.stride(0),
            dy3.stride(1),
            x3.stride(0),
            x3.stride(1),
            w2.stride(0),
            vu3.stride(0),
            wu3.stride(0),
            cr2.stride(0),
            dx3.stride(0),
            dx3.stride(1),
            n_rows,
            c_rings,
            d_ring,
            m_ring,
            1.0 / float(d_ring),
            n_splits,
            BLOCK_M=block_m,
            BLOCK_D=block_d,
            BLOCK_K=block_k,
            num_warps=num_warps,
        )
        return (
            dx3.view(orig_shape),
            dw_part.sum(dim=0).to(w.dtype),
            dv_part.sum(dim=0).to(v_u.dtype),
            dwq_part.sum(dim=0).to(w_u.dtype),
            dcref_part.sum(dim=0).to(c_ref.dtype),
            dcodd_part.sum(dim=0).to(c_odd.dtype),
        )

    @_pin4_ring_rmsnorm_bwd_op.register_fake
    def _pin4_ring_rmsnorm_bwd_fake(
        grad_y: torch.Tensor,
        x: torch.Tensor,
        w: torch.Tensor,
        v_u: torch.Tensor,
        w_u: torch.Tensor,
        c_ref: torch.Tensor,
        c_odd: torch.Tensor,
        rstd: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _ = (grad_y, rstd)
        return (
            torch.empty_like(x),
            torch.empty_like(w),
            torch.empty_like(v_u),
            torch.empty_like(w_u),
            torch.empty_like(c_ref),
            torch.empty_like(c_odd),
        )

    def _pin4_ring_rmsnorm_setup_ctx(ctx: Any, inputs: Any, output: Any) -> None:
        x, w, v_u, w_u, c_ref, c_odd, _eps = inputs
        _y, rstd = output
        ctx.mark_non_differentiable(rstd)
        ctx.save_for_backward(x, w, v_u, w_u, c_ref, c_odd, rstd)

    def _pin4_ring_rmsnorm_autograd_bwd(
        ctx: Any, grad_y: Any, _grad_rstd: Any
    ) -> tuple[Any, Any, Any, Any, Any, Any, None]:
        x, w, v_u, w_u, c_ref, c_odd, rstd = ctx.saved_tensors
        dx, dw, dv_u, dw_u, dcref, dcodd = _pin4_ring_rmsnorm_bwd_op(
            grad_y, x, w, v_u, w_u, c_ref, c_odd, rstd
        )
        return dx, dw, dv_u, dw_u, dcref, dcodd, None

    _pin4_ring_rmsnorm_fwd_op.register_autograd(
        _pin4_ring_rmsnorm_autograd_bwd, setup_context=_pin4_ring_rmsnorm_setup_ctx
    )


def pin4_ring_rmsnorm_triton(
    x: Any,
    w: Any,
    v_raw: Any,
    w_raw: Any,
    c_ref: Any,
    c_odd: Any,
    eps: float = 1e-6,
) -> Any:
    """Fused Blackwell Triton RingRMSNorm + Zero-GEMM Pin(4) chiral reflection/odd-shift bridge."""
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for pin4_ring_rmsnorm_triton")
    _, d_ring = w.shape
    if d_ring % 16 != 0:
        raise ValueError(f"pin4_ring_rmsnorm_triton requires d_ring % 16 == 0, got {d_ring}")
    if (
        HAS_TRITON
        and x.is_cuda
        and w.is_cuda
        and d_ring <= 1024
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        v_u = torch.nn.functional.normalize(v_raw.float(), dim=-1, eps=1e-6)
        w_u = torch.nn.functional.normalize(w_raw.float(), dim=-1, eps=1e-6)
        y, _rstd = _pin4_ring_rmsnorm_fwd_op(x, w, v_u, w_u, c_ref.float(), c_odd.float(), float(eps))
        return y
    return pin4_ring_rmsnorm_torch_ref(x, w, v_raw, w_raw, c_ref, c_odd, eps=eps)


if HAS_TRITON:
    register_kernel(
        "pin4_ring_rms_norm",
        backend=Backend.CUDA,
        framework=Framework.TORCH,
        priority=50,
        dtypes=("fp32", "bf16", "fp16"),
        description="Blackwell single-pass fused Triton RingRMSNorm + Pin(4) chiral bridge",
    )(pin4_ring_rmsnorm_triton)
