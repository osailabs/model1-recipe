"""Fused Blackwell Triton kernel for non-abelian `Spin(4)` `SU(2)_L x SU(2)_R` head rotations.

Replaces Python `unbind`/`stack`/`repeat_interleave`/`torch.cat` + FP32 intermediate copies
for `Q`, `K`, `V` dynamic left-rotors and `Y` parallel-transport unwind (`D_t^{-1}`):
  - Coalesced 128-bit in-register deinterleave/interleave over packed quaternions (`D // 4`).
  - Zero `torch.cat` copies (RoPE prefix heads `h < h_rope` stream through directly).
  - Zero `repeat_interleave` and zero global atomics in backward (loops over `REP` query heads
    per KV rotor slot in registers).
  - Registered via `torch.library.custom_op` with `@register_fake` and `@register_autograd`
    for zero Dynamo graph breaks and full `reduce-overhead` CUDA Graphs compatibility.
"""

from __future__ import annotations

from typing import Any

from model1.common.backend import Backend, Framework
from model1.kernels.registry import register_kernel
from model1.kernels.triton._utils import HAS_TORCH, HAS_TRITON, tl, torch, triton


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


def spin4_rotate_heads_torch_ref(
    x: Any,
    q_dyn: Any,
    h_rope: int,
    conjugate: bool = False,
) -> Any:
    """Exact float32-accumulated PyTorch reference for `Spin(4)` head rotation / unwind."""
    b_sz, g_cnt, h_tot, t_len, d_head = x.shape
    h_sp = h_tot - int(h_rope)
    h_sp_kv = q_dyn.shape[2]
    rep = h_sp // h_sp_kv
    q_f = q_dyn.float().view(b_sz, g_cnt, h_sp_kv, t_len, d_head // 4, 4)
    if conjugate:
        q_f = _quat_conj_torch(q_f)
    if rep != 1:
        q_f = q_f.repeat_interleave(rep, dim=2)
    x_sp = x[:, :, h_rope:].float().view(b_sz, g_cnt, h_sp, t_len, d_head // 4, 4)
    y_sp = _quat_mul_torch(q_f, x_sp).reshape(b_sz, g_cnt, h_sp, t_len, d_head).to(x.dtype)
    if h_rope == 0:
        return y_sp
    return torch.cat((x[:, :, :h_rope], y_sp), dim=2)


if HAS_TRITON:

    @triton.jit
    def _tl_deinterleave_4(raw, BLOCK_T: tl.constexpr, BLOCK_Q: tl.constexpr):
        qe, qo = tl.split(tl.reshape(raw, (BLOCK_T, BLOCK_Q, 2, 2)))
        q0, q2 = tl.split(qe)
        q1, q3 = tl.split(qo)
        return q0, q1, q2, q3

    @triton.jit
    def _tl_interleave_4(q0, q1, q2, q3, BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr):
        return tl.reshape(tl.join(tl.join(q0, q2), tl.join(q1, q3)), (BLOCK_T, BLOCK_D))

    @triton.jit
    def _spin4_rotate_heads_fwd_kernel(
        x_ptr,
        q_ptr,
        out_ptr,
        stride_x_bg,
        stride_x_h,
        stride_x_t,
        stride_q_bg,
        stride_q_kv,
        stride_q_t,
        stride_o_bg,
        stride_o_h,
        stride_o_t,
        H,
        H_ROPE,
        T,
        D,
        REP: tl.constexpr,
        CONJUGATE: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_Q: tl.constexpr,
    ):
        pid_bgh = tl.program_id(0)
        pid_t = tl.program_id(1)
        bg = pid_bgh // H
        h = pid_bgh - bg * H

        rt = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        rd = tl.arange(0, BLOCK_D)
        mask = (rt < T)[:, None] & (rd < D)[None, :]
        rt64 = rt.to(tl.int64)
        bg64 = bg.to(tl.int64)
        h64 = h.to(tl.int64)

        x_base = x_ptr + bg64 * stride_x_bg + h64 * stride_x_h
        o_base = out_ptr + bg64 * stride_o_bg + h64 * stride_o_h

        if h < H_ROPE:
            xv = tl.load(x_base + rt64[:, None] * stride_x_t + rd[None, :], mask=mask, other=0.0)
            tl.store(o_base + rt64[:, None] * stride_o_t + rd[None, :], xv, mask=mask)
            return

        kv_sp = (h - H_ROPE) // REP
        q_base = q_ptr + bg64 * stride_q_bg + kv_sp.to(tl.int64) * stride_q_kv

        x_raw = tl.load(x_base + rt64[:, None] * stride_x_t + rd[None, :], mask=mask, other=0.0).to(
            tl.float32
        )
        q_raw = tl.load(q_base + rt64[:, None] * stride_q_t + rd[None, :], mask=mask, other=0.0).to(
            tl.float32
        )

        x0, x1, x2, x3 = _tl_deinterleave_4(x_raw, BLOCK_T, BLOCK_Q)
        q0, q1, q2, q3 = _tl_deinterleave_4(q_raw, BLOCK_T, BLOCK_Q)
        if CONJUGATE:
            q1 = -q1
            q2 = -q2
            q3 = -q3

        y0 = q0 * x0 - q1 * x1 - q2 * x2 - q3 * x3
        y1 = q0 * x1 + q1 * x0 + q2 * x3 - q3 * x2
        y2 = q0 * x2 - q1 * x3 + q2 * x0 + q3 * x1
        y3 = q0 * x3 + q1 * x2 - q2 * x1 + q3 * x0

        y_packed = _tl_interleave_4(y0, y1, y2, y3, BLOCK_T, BLOCK_D)
        tl.store(o_base + rt64[:, None] * stride_o_t + rd[None, :], y_packed, mask=mask)

    @triton.jit
    def _spin4_rotate_heads_bwd_kernel(
        dy_ptr,
        x_ptr,
        q_ptr,
        dx_ptr,
        dq_ptr,
        stride_dy_bg,
        stride_dy_h,
        stride_dy_t,
        stride_x_bg,
        stride_x_h,
        stride_x_t,
        stride_q_bg,
        stride_q_kv,
        stride_q_t,
        stride_dx_bg,
        stride_dx_h,
        stride_dx_t,
        stride_dq_bg,
        stride_dq_kv,
        stride_dq_t,
        N_SLOTS,
        H_ROPE,
        T,
        D,
        REP: tl.constexpr,
        CONJUGATE: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_Q: tl.constexpr,
    ):
        """Zero-atomic fused Spin(4) backward computing exact `(dx, dq)` in one pass."""
        pid_bgs = tl.program_id(0)
        pid_t = tl.program_id(1)
        bg = pid_bgs // N_SLOTS
        slot = pid_bgs - bg * N_SLOTS

        rt = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        rd = tl.arange(0, BLOCK_D)
        mask = (rt < T)[:, None] & (rd < D)[None, :]
        rt64 = rt.to(tl.int64)
        bg64 = bg.to(tl.int64)

        if slot < H_ROPE:
            h64 = slot.to(tl.int64)
            dy_v = tl.load(
                dy_ptr + bg64 * stride_dy_bg + h64 * stride_dy_h + rt64[:, None] * stride_dy_t + rd[None, :],
                mask=mask,
                other=0.0,
            )
            tl.store(
                dx_ptr + bg64 * stride_dx_bg + h64 * stride_dx_h + rt64[:, None] * stride_dx_t + rd[None, :],
                dy_v,
                mask=mask,
            )
            return

        kv_sp = slot - H_ROPE
        kv64 = kv_sp.to(tl.int64)
        q_raw = tl.load(
            q_ptr + bg64 * stride_q_bg + kv64 * stride_q_kv + rt64[:, None] * stride_q_t + rd[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        q0, q1, q2, q3 = _tl_deinterleave_4(q_raw, BLOCK_T, BLOCK_Q)

        # For forward y = q * x: dx = conj(q) * dy, dq = sum_r dy * conj(x)
        # For forward y = conj(q) * x: dx = q * dy, dq = sum_r x * conj(dy)
        qx1 = q1 if CONJUGATE else -q1
        qx2 = q2 if CONJUGATE else -q2
        qx3 = q3 if CONJUGATE else -q3

        dq0 = tl.zeros([BLOCK_T, BLOCK_Q], dtype=tl.float32)
        dq1 = tl.zeros([BLOCK_T, BLOCK_Q], dtype=tl.float32)
        dq2 = tl.zeros([BLOCK_T, BLOCK_Q], dtype=tl.float32)
        dq3 = tl.zeros([BLOCK_T, BLOCK_Q], dtype=tl.float32)

        for r in tl.static_range(REP):
            h64 = (H_ROPE + kv_sp * REP + r).to(tl.int64)
            dy_raw = tl.load(
                dy_ptr + bg64 * stride_dy_bg + h64 * stride_dy_h + rt64[:, None] * stride_dy_t + rd[None, :],
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            x_raw = tl.load(
                x_ptr + bg64 * stride_x_bg + h64 * stride_x_h + rt64[:, None] * stride_x_t + rd[None, :],
                mask=mask,
                other=0.0,
            ).to(tl.float32)

            g0, g1, g2, g3 = _tl_deinterleave_4(dy_raw, BLOCK_T, BLOCK_Q)
            x0, x1, x2, x3 = _tl_deinterleave_4(x_raw, BLOCK_T, BLOCK_Q)

            dx0 = q0 * g0 - qx1 * g1 - qx2 * g2 - qx3 * g3
            dx1 = q0 * g1 + qx1 * g0 + qx2 * g3 - qx3 * g2
            dx2 = q0 * g2 - qx1 * g3 + qx2 * g0 + qx3 * g1
            dx3 = q0 * g3 + qx1 * g2 - qx2 * g1 + qx3 * g0
            dx_packed = _tl_interleave_4(dx0, dx1, dx2, dx3, BLOCK_T, BLOCK_D)
            tl.store(
                dx_ptr + bg64 * stride_dx_bg + h64 * stride_dx_h + rt64[:, None] * stride_dx_t + rd[None, :],
                dx_packed,
                mask=mask,
            )

            if CONJUGATE:
                # x * conj(g)
                dq0 += x0 * g0 + x1 * g1 + x2 * g2 + x3 * g3
                dq1 += -x0 * g1 + x1 * g0 - x2 * g3 + x3 * g2
                dq2 += -x0 * g2 + x1 * g3 + x2 * g0 - x3 * g1
                dq3 += -x0 * g3 - x1 * g2 + x2 * g1 + x3 * g0
            else:
                # g * conj(x)
                dq0 += g0 * x0 + g1 * x1 + g2 * x2 + g3 * x3
                dq1 += -g0 * x1 + g1 * x0 - g2 * x3 + g3 * x2
                dq2 += -g0 * x2 + g1 * x3 + g2 * x0 - g3 * x1
                dq3 += -g0 * x3 - g1 * x2 + g2 * x1 + g3 * x0

        dq_packed = _tl_interleave_4(dq0, dq1, dq2, dq3, BLOCK_T, BLOCK_D)
        tl.store(
            dq_ptr + bg64 * stride_dq_bg + kv64 * stride_dq_kv + rt64[:, None] * stride_dq_t + rd[None, :],
            dq_packed,
            mask=mask,
        )

    @torch.library.custom_op("model1::spin4_rotate_heads_fwd", mutates_args=())
    def _spin4_rotate_heads_fwd_op(
        x: torch.Tensor,
        q_dyn: torch.Tensor,
        h_rope: int,
        conjugate: bool,
    ) -> torch.Tensor:
        x_c = x.contiguous()
        q_c = q_dyn.contiguous()
        b_sz, g_cnt, h_tot, t_len, d_head = x_c.shape
        h_sp = h_tot - int(h_rope)
        h_sp_kv = q_c.shape[2]
        rep = h_sp // h_sp_kv

        x4 = x_c.view(b_sz * g_cnt, h_tot, t_len, d_head)
        q4 = q_c.view(b_sz * g_cnt, h_sp_kv, t_len, d_head)
        out4 = torch.empty_like(x4)

        block_d = triton.next_power_of_2(d_head)
        block_q = block_d // 4
        block_t = 32 if block_d <= 128 else 16
        grid = (b_sz * g_cnt * h_tot, triton.cdiv(t_len, block_t))
        _spin4_rotate_heads_fwd_kernel[grid](
            x4,
            q4,
            out4,
            x4.stride(0),
            x4.stride(1),
            x4.stride(2),
            q4.stride(0),
            q4.stride(1),
            q4.stride(2),
            out4.stride(0),
            out4.stride(1),
            out4.stride(2),
            h_tot,
            int(h_rope),
            t_len,
            d_head,
            REP=rep,
            CONJUGATE=bool(conjugate),
            BLOCK_T=block_t,
            BLOCK_D=block_d,
            BLOCK_Q=block_q,
            num_warps=4,
        )
        return out4.view(b_sz, g_cnt, h_tot, t_len, d_head)

    @_spin4_rotate_heads_fwd_op.register_fake
    def _spin4_rotate_heads_fwd_fake(
        x: torch.Tensor,
        q_dyn: torch.Tensor,
        h_rope: int,
        conjugate: bool,
    ) -> torch.Tensor:
        _ = (q_dyn, h_rope, conjugate)
        return torch.empty(x.shape, device=x.device, dtype=x.dtype)

    @torch.library.custom_op("model1::spin4_rotate_heads_bwd", mutates_args=())
    def _spin4_rotate_heads_bwd_op(
        grad_out: torch.Tensor,
        x: torch.Tensor,
        q_dyn: torch.Tensor,
        h_rope: int,
        conjugate: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dy_c = grad_out.contiguous()
        x_c = x.contiguous()
        q_c = q_dyn.contiguous()
        b_sz, g_cnt, h_tot, t_len, d_head = x_c.shape
        h_sp = h_tot - int(h_rope)
        h_sp_kv = q_c.shape[2]
        rep = h_sp // h_sp_kv
        n_slots = int(h_rope) + h_sp_kv

        dy4 = dy_c.view(b_sz * g_cnt, h_tot, t_len, d_head)
        x4 = x_c.view(b_sz * g_cnt, h_tot, t_len, d_head)
        q4 = q_c.view(b_sz * g_cnt, h_sp_kv, t_len, d_head)
        dx4 = torch.empty_like(x4)
        dq4 = torch.empty_like(q4)

        block_d = triton.next_power_of_2(d_head)
        block_q = block_d // 4
        block_t = 32 if block_d <= 128 else 16
        grid = (b_sz * g_cnt * n_slots, triton.cdiv(t_len, block_t))
        _spin4_rotate_heads_bwd_kernel[grid](
            dy4,
            x4,
            q4,
            dx4,
            dq4,
            dy4.stride(0),
            dy4.stride(1),
            dy4.stride(2),
            x4.stride(0),
            x4.stride(1),
            x4.stride(2),
            q4.stride(0),
            q4.stride(1),
            q4.stride(2),
            dx4.stride(0),
            dx4.stride(1),
            dx4.stride(2),
            dq4.stride(0),
            dq4.stride(1),
            dq4.stride(2),
            n_slots,
            int(h_rope),
            t_len,
            d_head,
            REP=rep,
            CONJUGATE=bool(conjugate),
            BLOCK_T=block_t,
            BLOCK_D=block_d,
            BLOCK_Q=block_q,
            num_warps=4,
        )
        return dx4.view(x_c.shape), dq4.view(q_c.shape)

    @_spin4_rotate_heads_bwd_op.register_fake
    def _spin4_rotate_heads_bwd_fake(
        grad_out: torch.Tensor,
        x: torch.Tensor,
        q_dyn: torch.Tensor,
        h_rope: int,
        conjugate: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _ = (grad_out, h_rope, conjugate)
        return (
            torch.empty(x.shape, device=x.device, dtype=x.dtype),
            torch.empty(q_dyn.shape, device=q_dyn.device, dtype=q_dyn.dtype),
        )

    def _spin4_setup_ctx(ctx: Any, inputs: Any, output: Any) -> None:
        x, q_dyn, h_rope, conjugate = inputs
        _ = output
        ctx.save_for_backward(x, q_dyn)
        ctx.h_rope = int(h_rope)
        ctx.conjugate = bool(conjugate)

    def _spin4_autograd_bwd(ctx: Any, grad_out: Any) -> tuple[Any, Any, None, None]:
        x, q_dyn = ctx.saved_tensors
        dx, dq = _spin4_rotate_heads_bwd_op(grad_out, x, q_dyn, ctx.h_rope, ctx.conjugate)
        return dx, dq, None, None

    _spin4_rotate_heads_fwd_op.register_autograd(
        _spin4_autograd_bwd, setup_context=_spin4_setup_ctx
    )


def spin4_rotate_heads_triton(
    x: Any,
    q_dyn: Any,
    h_rope: int,
    *,
    conjugate: bool = False,
) -> Any:
    """Fused Blackwell Triton `Spin(4)` dynamic quaternion head rotation / unwind."""
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for spin4_rotate_heads_triton")
    d_head = x.shape[-1]
    if (
        HAS_TRITON
        and x.is_cuda
        and q_dyn.is_cuda
        and x.ndim == 5
        and q_dyn.ndim == 5
        and d_head % 8 == 0
        and d_head <= 256
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return _spin4_rotate_heads_fwd_op(x, q_dyn, int(h_rope), bool(conjugate))
    return spin4_rotate_heads_torch_ref(x, q_dyn, int(h_rope), conjugate=bool(conjugate))


if HAS_TRITON:
    register_kernel(
        "spin4_rotate_heads",
        backend=Backend.CUDA,
        framework=Framework.TORCH,
        priority=50,
        dtypes=("fp32", "bf16", "fp16"),
        description="Blackwell coalesced zero-copy Triton Spin(4) SU(2)_L x SU(2)_R head rotation",
    )(spin4_rotate_heads_triton)
