"""Fused Blackwell Triton Interleaved 1D & 2D-Axial QK-RoPE kernel.

Rotates both `Q [B, H_q, T, D_h]` and `K [B, H_kv, T, D_h]` in a single kernel launch,
reading directly from non-contiguous QKV-split views and emitting contiguous SDPA-ready
outputs using 128-bit coalesced loads + in-register `tl.split`/`tl.join` (zero strided
`::2 / 1::2` copies and zero per-layer `arange/outer/cos/sin` recomputation).

Works identically for 2D axial ViT RoPE by passing `cos = cat([cos_row, cos_col], -1)`
and `sin = cat([sin_row, sin_col], -1)`.
"""

from __future__ import annotations

from typing import Any

from model1.common.backend import Backend, Framework
from model1.kernels.registry import register_kernel
from model1.kernels.triton._utils import HAS_TORCH, HAS_TRITON, tl, torch, triton


def interleaved_rope_torch_ref(x: Any, cos: Any, sin: Any) -> Any:
    """Exact PyTorch reference for interleaved (even/odd) RoPE on `[B, H, T, D_h]`."""
    c = cos.to(x.dtype).view(1, 1, x.shape[2], -1)
    s = sin.to(x.dtype).view(1, 1, x.shape[2], -1)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


def rope_qk_interleaved_torch_ref(q: Any, k: Any, cos: Any, sin: Any) -> tuple[Any, Any]:
    """Exact PyTorch reference rotating both Q and K."""
    return interleaved_rope_torch_ref(q, cos, sin), interleaved_rope_torch_ref(k, cos, sin)


if HAS_TRITON:

    @triton.jit
    def _rope_qk_interleaved_kernel(
        q_ptr,
        k_ptr,
        cos_ptr,
        sin_ptr,
        qo_ptr,
        ko_ptr,
        stride_qb,
        stride_qh,
        stride_qt,
        stride_kb,
        stride_kh,
        stride_kt,
        stride_qob,
        stride_qoh,
        stride_qot,
        stride_kob,
        stride_koh,
        stride_kot,
        stride_ct,
        B,
        H_Q,
        H_KV,
        T,
        D_H: tl.constexpr,
        D_HALF: tl.constexpr,
        D_PAD: tl.constexpr,
        D_HALF_PAD: tl.constexpr,
        BLOCK_T: tl.constexpr,
        IS_BWD: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_bh = tl.program_id(1)

        rt = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        t_mask = rt < T
        rt64 = rt.to(tl.int64)

        rd = tl.arange(0, D_PAD)
        d_mask = rd < D_H
        rh = tl.arange(0, D_HALF_PAD)
        h_mask = rh < D_HALF

        c = tl.load(
            cos_ptr + rt64[:, None] * stride_ct + rh[None, :],
            mask=t_mask[:, None] & h_mask[None, :],
            other=1.0,
        ).to(tl.float32)
        s = tl.load(
            sin_ptr + rt64[:, None] * stride_ct + rh[None, :],
            mask=t_mask[:, None] & h_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        if IS_BWD:
            s = -s

        total_q = B * H_Q
        if pid_bh < total_q:
            b = pid_bh // H_Q
            h = pid_bh - b * H_Q
            in_base = q_ptr + b * stride_qb + h * stride_qh
            out_base = qo_ptr + b * stride_qob + h * stride_qoh
            s_in_t = stride_qt
            s_out_t = stride_qot
        else:
            kh = pid_bh - total_q
            b = kh // H_KV
            h = kh - b * H_KV
            in_base = k_ptr + b * stride_kb + h * stride_kh
            out_base = ko_ptr + b * stride_kob + h * stride_koh
            s_in_t = stride_kt
            s_out_t = stride_kot

        x_raw = tl.load(
            in_base + rt64[:, None] * s_in_t + rd[None, :],
            mask=t_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        x1, x2 = tl.split(tl.reshape(x_raw, (BLOCK_T, D_HALF_PAD, 2)))
        y1 = x1 * c - x2 * s
        y2 = x1 * s + x2 * c
        y_raw = tl.reshape(tl.join(y1, y2), (BLOCK_T, D_PAD))
        tl.store(
            out_base + rt64[:, None] * s_out_t + rd[None, :],
            y_raw,
            mask=t_mask[:, None] & d_mask[None, :],
        )

    @torch.library.custom_op("model1::rope_qk_interleaved_fwd", mutates_args=())
    def _rope_qk_fwd_op(
        q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, h_q, t_len, d_h = q.shape
        h_kv = k.shape[1]
        q_in = q if q.stride(-1) == 1 else q.contiguous()
        k_in = k if k.stride(-1) == 1 else k.contiguous()
        c_in = cos.contiguous()
        s_in = sin.contiguous()

        qo = torch.empty((b, h_q, t_len, d_h), device=q.device, dtype=q.dtype)
        ko = torch.empty((b, h_kv, t_len, d_h), device=k.device, dtype=k.dtype)

        d_half = d_h // 2
        d_half_pad = max(16, triton.next_power_of_2(d_half))
        d_pad = 2 * d_half_pad
        block_t = 32 if d_pad <= 128 else 16

        grid = (triton.cdiv(t_len, block_t), b * (h_q + h_kv))
        _rope_qk_interleaved_kernel[grid](
            q_in,
            k_in,
            c_in,
            s_in,
            qo,
            ko,
            q_in.stride(0),
            q_in.stride(1),
            q_in.stride(2),
            k_in.stride(0),
            k_in.stride(1),
            k_in.stride(2),
            qo.stride(0),
            qo.stride(1),
            qo.stride(2),
            ko.stride(0),
            ko.stride(1),
            ko.stride(2),
            c_in.stride(0),
            b,
            h_q,
            h_kv,
            t_len,
            D_H=d_h,
            D_HALF=d_half,
            D_PAD=d_pad,
            D_HALF_PAD=d_half_pad,
            BLOCK_T=block_t,
            IS_BWD=False,
            num_warps=4,
        )
        return qo, ko

    @_rope_qk_fwd_op.register_fake
    def _rope_qk_fwd_fake(
        q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _ = (cos, sin)
        return (
            torch.empty(q.shape, device=q.device, dtype=q.dtype),
            torch.empty(k.shape, device=k.device, dtype=k.dtype),
        )

    @torch.library.custom_op("model1::rope_qk_interleaved_bwd", mutates_args=())
    def _rope_qk_bwd_op(
        grad_q: torch.Tensor, grad_k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, h_q, t_len, d_h = grad_q.shape
        h_kv = grad_k.shape[1]
        gq_in = grad_q if grad_q.stride(-1) == 1 else grad_q.contiguous()
        gk_in = grad_k if grad_k.stride(-1) == 1 else grad_k.contiguous()
        c_in = cos.contiguous()
        s_in = sin.contiguous()
        dq = torch.empty((b, h_q, t_len, d_h), device=grad_q.device, dtype=grad_q.dtype)
        dk = torch.empty((b, h_kv, t_len, d_h), device=grad_k.device, dtype=grad_k.dtype)

        d_half = d_h // 2
        d_half_pad = max(16, triton.next_power_of_2(d_half))
        d_pad = 2 * d_half_pad
        block_t = 32 if d_pad <= 128 else 16

        grid = (triton.cdiv(t_len, block_t), b * (h_q + h_kv))
        _rope_qk_interleaved_kernel[grid](
            gq_in,
            gk_in,
            c_in,
            s_in,
            dq,
            dk,
            gq_in.stride(0),
            gq_in.stride(1),
            gq_in.stride(2),
            gk_in.stride(0),
            gk_in.stride(1),
            gk_in.stride(2),
            dq.stride(0),
            dq.stride(1),
            dq.stride(2),
            dk.stride(0),
            dk.stride(1),
            dk.stride(2),
            c_in.stride(0),
            b,
            h_q,
            h_kv,
            t_len,
            D_H=d_h,
            D_HALF=d_half,
            D_PAD=d_pad,
            D_HALF_PAD=d_half_pad,
            BLOCK_T=block_t,
            IS_BWD=True,
            num_warps=4,
        )
        return dq, dk

    @_rope_qk_bwd_op.register_fake
    def _rope_qk_bwd_fake(
        grad_q: torch.Tensor, grad_k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _ = (cos, sin)
        return (
            torch.empty(grad_q.shape, device=grad_q.device, dtype=grad_q.dtype),
            torch.empty(grad_k.shape, device=grad_k.device, dtype=grad_k.dtype),
        )

    def _rope_qk_setup_ctx(ctx: Any, inputs: Any, output: Any) -> None:
        q, k, cos, sin = inputs
        _ = output
        ctx.save_for_backward(cos, sin)
        ctx.q_shape = q.shape
        ctx.k_shape = k.shape
        ctx.dtype = q.dtype
        ctx.device = q.device

    def _rope_qk_autograd_bwd(
        ctx: Any, grad_q: Any, grad_k: Any
    ) -> tuple[Any, Any, None, None]:
        cos, sin = ctx.saved_tensors
        gq = (
            grad_q
            if grad_q is not None
            else torch.zeros(ctx.q_shape, device=ctx.device, dtype=ctx.dtype)
        )
        gk = (
            grad_k
            if grad_k is not None
            else torch.zeros(ctx.k_shape, device=ctx.device, dtype=ctx.dtype)
        )
        dq, dk = _rope_qk_bwd_op(gq, gk, cos, sin)
        return dq, dk, None, None

    _rope_qk_fwd_op.register_autograd(_rope_qk_autograd_bwd, setup_context=_rope_qk_setup_ctx)


def rope_qk_interleaved_triton(q: Any, k: Any, cos: Any, sin: Any) -> tuple[Any, Any]:
    """Fused Blackwell Triton interleaved QK-RoPE with exact PyTorch fallback."""
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for rope_qk_interleaved_triton")
    d_h = q.shape[-1]
    if (
        HAS_TRITON
        and q.is_cuda
        and k.is_cuda
        and d_h % 2 == 0
        and d_h <= 256
        and q.dtype == k.dtype
        and q.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return _rope_qk_fwd_op(q, k, cos, sin)
    return rope_qk_interleaved_torch_ref(q, k, cos, sin)


if HAS_TRITON:
    register_kernel(
        "interleaved_rope",
        backend=Backend.CUDA,
        framework=Framework.TORCH,
        priority=50,
        dtypes=("fp32", "bf16", "fp16"),
        description="Blackwell single-launch coalesced Triton QK interleaved RoPE",
    )(rope_qk_interleaved_triton)
