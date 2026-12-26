"""Zero-padding, zero-FP32-activation Blackwell Triton 4-tap Causal Depthwise ShortConv + Residual.

Implements the exact Inkling-2 ShortConv primitive:
    y[b, t, c] = (x[b, t, c] + sum_{lag=0..3} w[c, 0, 3 - lag] * x[b, t - lag, c]) / sqrt(5)

Eliminates all `[B, T + 3, C]` FP32 padded saved tensors (`~5.25 GB` at `B=4`, `~10.5 GB` at `B=8`
across 48 looped effective layers!) by loading causal halo lags directly in Triton SRAM/registers
and saving ONLY the BF16 input `x` and `[C, 1, 4]` weight for backward.
"""

from __future__ import annotations

import math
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

_INV_SQRT5 = 5.0**-0.5


def short_conv_4tap_torch_ref(x: Any, weight: Any) -> Any:
    """Exact PyTorch FP32-accumulated reference for 4-tap causal depthwise conv + residual / sqrt(5)."""
    orig_dtype = x.dtype
    hs = x.float()
    w = weight.float()  # [C, 1, 4]
    xp = F.pad(hs, (0, 0, 3, 0))
    y = (
        xp[:, 3:, :] * w[:, 0, 3]
        + xp[:, 2:-1, :] * w[:, 0, 2]
        + xp[:, 1:-2, :] * w[:, 0, 1]
        + xp[:, :-3, :] * w[:, 0, 0]
    )
    return ((y + hs) * _INV_SQRT5).to(dtype=orig_dtype)


if HAS_TRITON:

    @triton.jit
    def _short_conv_4tap_fwd_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        sxb,
        sxt,
        syb,
        syt,
        T,
        C,
        BT: tl.constexpr,
        BC: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_t = tl.program_id(1)
        pid_c = tl.program_id(2)

        rt = pid_t * BT + tl.arange(0, BT)
        rc = pid_c * BC + tl.arange(0, BC)
        t_mask = rt < T
        c_mask = rc < C
        rc64 = rc.to(tl.int64)

        w0 = tl.load(w_ptr + rc64 * 4 + 0, mask=c_mask, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + rc64 * 4 + 1, mask=c_mask, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + rc64 * 4 + 2, mask=c_mask, other=0.0).to(tl.float32)
        w3 = tl.load(w_ptr + rc64 * 4 + 3, mask=c_mask, other=0.0).to(tl.float32) + 1.0

        xb = x_ptr + pid_b.to(tl.int64) * sxb
        yb = y_ptr + pid_b.to(tl.int64) * syb

        rt0 = rt.to(tl.int64)
        x0 = tl.load(xb + rt0[:, None] * sxt + rc64[None, :], mask=t_mask[:, None] & c_mask[None, :], other=0.0).to(tl.float32)

        rt1 = rt - 1
        m1 = (rt1 >= 0) & t_mask
        x1 = tl.load(xb + tl.maximum(rt1, 0).to(tl.int64)[:, None] * sxt + rc64[None, :], mask=m1[:, None] & c_mask[None, :], other=0.0).to(tl.float32)

        rt2 = rt - 2
        m2 = (rt2 >= 0) & t_mask
        x2 = tl.load(xb + tl.maximum(rt2, 0).to(tl.int64)[:, None] * sxt + rc64[None, :], mask=m2[:, None] & c_mask[None, :], other=0.0).to(tl.float32)

        rt3 = rt - 3
        m3 = (rt3 >= 0) & t_mask
        x3 = tl.load(xb + tl.maximum(rt3, 0).to(tl.int64)[:, None] * sxt + rc64[None, :], mask=m3[:, None] & c_mask[None, :], other=0.0).to(tl.float32)

        inv_s5 = 0.4472135954999579
        y = (x0 * w3[None, :] + x1 * w2[None, :] + x2 * w1[None, :] + x3 * w0[None, :]) * inv_s5
        tl.store(
            yb + rt0[:, None] * syt + rc64[None, :],
            y.to(y_ptr.dtype.element_ty),
            mask=t_mask[:, None] & c_mask[None, :],
        )

    @triton.jit
    def _short_conv_4tap_bwd_kernel(
        x_ptr,
        w_ptr,
        dy_ptr,
        dx_ptr,
        dw_part_ptr,
        sxb,
        sxt,
        T,
        C,
        N_BT,
        NEED_DX: tl.constexpr,
        NEED_DW: tl.constexpr,
        BT: tl.constexpr,
        BC: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_t = tl.program_id(1)
        pid_c = tl.program_id(2)

        rt = pid_t * BT + tl.arange(0, BT)
        rc = pid_c * BC + tl.arange(0, BC)
        t_mask = rt < T
        c_mask = rc < C
        rc64 = rc.to(tl.int64)
        rt0 = rt.to(tl.int64)

        xb = x_ptr + pid_b.to(tl.int64) * sxb
        dyb = dy_ptr + pid_b.to(tl.int64) * sxb
        inv_s5 = 0.4472135954999579

        dy0 = tl.load(dyb + rt0[:, None] * sxt + rc64[None, :], mask=t_mask[:, None] & c_mask[None, :], other=0.0).to(tl.float32)

        if NEED_DX:
            w0 = tl.load(w_ptr + rc64 * 4 + 0, mask=c_mask, other=0.0).to(tl.float32)
            w1 = tl.load(w_ptr + rc64 * 4 + 1, mask=c_mask, other=0.0).to(tl.float32)
            w2 = tl.load(w_ptr + rc64 * 4 + 2, mask=c_mask, other=0.0).to(tl.float32)
            w3 = tl.load(w_ptr + rc64 * 4 + 3, mask=c_mask, other=0.0).to(tl.float32) + 1.0

            rp1 = rt + 1
            mp1 = rp1 < T
            dy1 = tl.load(dyb + tl.minimum(rp1, T - 1).to(tl.int64)[:, None] * sxt + rc64[None, :], mask=mp1[:, None] & c_mask[None, :], other=0.0).to(tl.float32)

            rp2 = rt + 2
            mp2 = rp2 < T
            dy2 = tl.load(dyb + tl.minimum(rp2, T - 1).to(tl.int64)[:, None] * sxt + rc64[None, :], mask=mp2[:, None] & c_mask[None, :], other=0.0).to(tl.float32)

            rp3 = rt + 3
            mp3 = rp3 < T
            dy3 = tl.load(dyb + tl.minimum(rp3, T - 1).to(tl.int64)[:, None] * sxt + rc64[None, :], mask=mp3[:, None] & c_mask[None, :], other=0.0).to(tl.float32)

            dx = (dy0 * w3[None, :] + dy1 * w2[None, :] + dy2 * w1[None, :] + dy3 * w0[None, :]) * inv_s5
            dxb = dx_ptr + pid_b.to(tl.int64) * sxb
            tl.store(
                dxb + rt0[:, None] * sxt + rc64[None, :],
                dx.to(dx_ptr.dtype.element_ty),
                mask=t_mask[:, None] & c_mask[None, :],
            )

        if NEED_DW:
            x0 = tl.load(xb + rt0[:, None] * sxt + rc64[None, :], mask=t_mask[:, None] & c_mask[None, :], other=0.0).to(tl.float32)
            rt1 = rt - 1
            m1 = (rt1 >= 0) & t_mask
            x1 = tl.load(xb + tl.maximum(rt1, 0).to(tl.int64)[:, None] * sxt + rc64[None, :], mask=m1[:, None] & c_mask[None, :], other=0.0).to(tl.float32)
            rt2 = rt - 2
            m2 = (rt2 >= 0) & t_mask
            x2 = tl.load(xb + tl.maximum(rt2, 0).to(tl.int64)[:, None] * sxt + rc64[None, :], mask=m2[:, None] & c_mask[None, :], other=0.0).to(tl.float32)
            rt3 = rt - 3
            m3 = (rt3 >= 0) & t_mask
            x3 = tl.load(xb + tl.maximum(rt3, 0).to(tl.int64)[:, None] * sxt + rc64[None, :], mask=m3[:, None] & c_mask[None, :], other=0.0).to(tl.float32)

            g3 = tl.sum(dy0 * x0, axis=0) * inv_s5
            g2 = tl.sum(dy0 * x1, axis=0) * inv_s5
            g1 = tl.sum(dy0 * x2, axis=0) * inv_s5
            g0 = tl.sum(dy0 * x3, axis=0) * inv_s5

            blk_id = pid_b.to(tl.int64) * N_BT + pid_t.to(tl.int64)
            base_dw = dw_part_ptr + blk_id * (C * 4) + rc64 * 4
            tl.store(base_dw + 0, g0, mask=c_mask)
            tl.store(base_dw + 1, g1, mask=c_mask)
            tl.store(base_dw + 2, g2, mask=c_mask)
            tl.store(base_dw + 3, g3, mask=c_mask)

    @torch.library.custom_op("model1::short_conv_4tap_fwd", mutates_args=())
    def _short_conv_4tap_fwd_op(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        x_c = x.contiguous()
        w_c = weight.contiguous()
        bsz, seq_len, c_dim = x_c.shape
        out = torch.empty((bsz, seq_len, c_dim), device=x_c.device, dtype=x_c.dtype)
        bt, bc = 64, 64
        _short_conv_4tap_fwd_kernel[(bsz, triton.cdiv(seq_len, bt), triton.cdiv(c_dim, bc))](
            x_c,
            w_c,
            out,
            x_c.stride(0),
            x_c.stride(1),
            out.stride(0),
            out.stride(1),
            seq_len,
            c_dim,
            BT=bt,
            BC=bc,
            num_warps=4,
        )
        return out

    @_short_conv_4tap_fwd_op.register_fake
    def _short_conv_4tap_fwd_fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        _ = weight
        return torch.empty(x.shape, device=x.device, dtype=x.dtype)

    @torch.library.custom_op("model1::short_conv_4tap_bwd", mutates_args=())
    def _short_conv_4tap_bwd_op(
        grad_out: torch.Tensor,
        x: torch.Tensor,
        weight: torch.Tensor,
        need_dx: bool,
        need_dw: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_c = x.contiguous()
        w_c = weight.contiguous()
        dy_c = grad_out.to(x_c.dtype).contiguous()
        bsz, seq_len, c_dim = x_c.shape
        bt, bc = 64, 64
        n_bt = triton.cdiv(seq_len, bt)
        dx = torch.empty((bsz, seq_len, c_dim), device=x_c.device, dtype=x_c.dtype) if need_dx else torch.empty((0,), device=x_c.device, dtype=x_c.dtype)
        dw_part = torch.empty((bsz * n_bt, c_dim, 4), device=x_c.device, dtype=torch.float32) if need_dw else torch.empty((0,), device=x_c.device, dtype=torch.float32)

        _short_conv_4tap_bwd_kernel[(bsz, n_bt, triton.cdiv(c_dim, bc))](
            x_c,
            w_c,
            dy_c,
            dx,
            dw_part,
            x_c.stride(0),
            x_c.stride(1),
            seq_len,
            c_dim,
            n_bt,
            NEED_DX=bool(need_dx),
            NEED_DW=bool(need_dw),
            BT=bt,
            BC=bc,
            num_warps=4,
        )
        if need_dw:
            dw = dw_part.sum(dim=0).view(c_dim, 1, 4).to(weight.dtype).contiguous()
        else:
            dw = torch.empty((0,), device=weight.device, dtype=weight.dtype)
        return dx, dw

    @_short_conv_4tap_bwd_op.register_fake
    def _short_conv_4tap_bwd_fake(
        grad_out: torch.Tensor,
        x: torch.Tensor,
        weight: torch.Tensor,
        need_dx: bool,
        need_dw: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _ = grad_out
        dx = torch.empty(x.shape, device=x.device, dtype=x.dtype) if need_dx else torch.empty((0,), device=x.device, dtype=x.dtype)
        dw = torch.empty(weight.shape, device=weight.device, dtype=weight.dtype) if need_dw else torch.empty((0,), device=weight.device, dtype=weight.dtype)
        return dx, dw

    def _short_conv_4tap_setup_ctx(ctx: Any, inputs: Any, output: Any) -> None:
        x, weight = inputs
        _ = output
        ctx.save_for_backward(x, weight)

    def _short_conv_4tap_autograd_bwd(ctx: Any, grad_out: Any) -> tuple[Any, Any]:
        x, weight = ctx.saved_tensors
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        dx, dw = _short_conv_4tap_bwd_op(grad_out, x, weight, need_dx, need_dw)
        return (dx if need_dx else None), (dw if need_dw else None)

    _short_conv_4tap_fwd_op.register_autograd(
        _short_conv_4tap_autograd_bwd, setup_context=_short_conv_4tap_setup_ctx
    )


def short_conv_4tap_triton(x: Any, weight: Any) -> Any:
    """Zero-padding Blackwell Triton 4-tap causal depthwise conv + residual / sqrt(5)."""
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for short_conv_4tap_triton")
    if (
        HAS_TRITON
        and x.is_cuda
        and weight.is_cuda
        and x.ndim == 3
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and int(weight.shape[-1]) == 4
    ):
        return _short_conv_4tap_fwd_op(x, weight)
    return short_conv_4tap_torch_ref(x, weight)


if HAS_TRITON:
    register_kernel(
        "short_conv_4tap",
        backend=Backend.CUDA,
        framework=Framework.TORCH,
        priority=50,
        dtypes=("bf16", "fp16", "fp32"),
        description="Zero-padding Blackwell Triton 4-tap causal depthwise ShortConv + residual / sqrt(5)",
    )(short_conv_4tap_triton)

_ = math.sqrt
