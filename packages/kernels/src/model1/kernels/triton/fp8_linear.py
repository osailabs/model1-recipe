"""Blackwell `sm_120` native rowwise FP8 Linear (`torch._scaled_mm`, 795 TFLOPS peak).

Uses fused Triton single-pass rowwise quantization (`float8_e4m3fn`) and coalesced 2D tiled
quantize-transpose kernels so all three training GEMMs (`Y = X @ W^T`, `dX = dY @ W`,
`dW = dY^T @ X`) run on native Blackwell FP8 Tensor Cores with per-row dynamic scaling:
  - Rowwise dynamic scaling preserves outlier-heavy transformer activations far better than
    per-tensor scaling (DeepSeek-V3 / Blackwell recipe).
  - Registered via `torch.library.custom_op` + `@register_fake` + `@register_autograd` for
    zero Dynamo graph breaks and full `reduce-overhead` CUDA Graphs compatibility.
  - Automatically falls back to exact BF16/FP32 `F.linear` on CPU or non-16-aligned shapes.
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

    _FP8_E4M3_MAX = tl.constexpr(448.0)


def fp8_linear_torch_ref(x: Any, weight: Any, bias: Any = None) -> Any:
    """Exact PyTorch linear reference (`F.linear`)."""
    return F.linear(x, weight.to(x.dtype), None if bias is None else bias.to(x.dtype))


if HAS_TRITON:

    @triton.jit
    def _fp8_quant_rowwise_single_pass_kernel(
        x_ptr,
        q_ptr,
        scale_ptr,
        stride_xm,
        stride_qm,
        M,
        K,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """True single-HBM-read register-hoisted rowwise FP8 quantizer (`K <= 2048`)."""
        pid_m = tl.program_id(0)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rk = tl.arange(0, BLOCK_K)
        m_mask = rm < M
        k_mask = rk < K
        rm64 = rm.to(tl.int64)
        mask = m_mask[:, None] & k_mask[None, :]

        vals = tl.load(x_ptr + rm64[:, None] * stride_xm + rk[None, :], mask=mask, other=0.0).to(
            tl.float32
        )
        amax = tl.max(tl.abs(vals), axis=1)
        scale = tl.maximum(amax / _FP8_E4M3_MAX, 1e-12)
        tl.store(scale_ptr + rm64, scale, mask=m_mask)

        q_val = tl.clamp(vals * (1.0 / scale)[:, None], -_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(
            tl.float8e4nv
        )
        tl.store(q_ptr + rm64[:, None] * stride_qm + rk[None, :], q_val, mask=mask)

    @triton.jit
    def _fp8_quant_rowwise_kernel(
        x_ptr,
        q_ptr,
        scale_ptr,
        stride_xm,
        stride_qm,
        M,
        K,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Single-pass rowwise dynamic FP8 E4M3 quantization (`[M, K] -> (q, scale [M, 1])`)."""
        pid_m = tl.program_id(0)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = rm < M
        rm64 = rm.to(tl.int64)

        amax = tl.zeros([BLOCK_M], dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            rk = k0 + tl.arange(0, BLOCK_K)
            k_mask = rk < K
            vals = tl.load(
                x_ptr + rm64[:, None] * stride_xm + rk[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(vals), axis=1))

        scale = tl.maximum(amax / _FP8_E4M3_MAX, 1e-12)
        inv_scale = 1.0 / scale
        tl.store(scale_ptr + rm64, scale, mask=m_mask)

        for k0 in range(0, K, BLOCK_K):
            rk = k0 + tl.arange(0, BLOCK_K)
            k_mask = rk < K
            vals = tl.load(
                x_ptr + rm64[:, None] * stride_xm + rk[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            q_val = tl.clamp(vals * inv_scale[:, None], -_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(
                tl.float8e4nv
            )
            tl.store(
                q_ptr + rm64[:, None] * stride_qm + rk[None, :],
                q_val,
                mask=m_mask[:, None] & k_mask[None, :],
            )

    @triton.jit
    def _fp8_col_amax_split_kernel(
        x_ptr,
        part_ptr,
        stride_xr,
        R,
        C,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Split-row column amax reduction (`[R, C] -> [n_splits, C]`)."""
        pid_r = tl.program_id(0)
        pid_c = tl.program_id(1)
        rr = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        rc = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        r_mask = rr < R
        c_mask = rc < C
        rr64 = rr.to(tl.int64)
        vals = tl.load(
            x_ptr + rr64[:, None] * stride_xr + rc[None, :],
            mask=r_mask[:, None] & c_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        amax = tl.max(tl.abs(vals), axis=0)
        tl.store(part_ptr + pid_r.to(tl.int64) * C + rc, amax, mask=c_mask)

    @triton.jit
    def _fp8_quant_transpose_2d_kernel(
        x_ptr,
        scale_ptr,
        qt_ptr,
        stride_xr,
        stride_qtc,
        R,
        C,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Coalesced 2D tiled quantize + transpose (`[R, C] -> [C, R]` FP8 E4M3 with scale `[C]`)."""
        pid_r = tl.program_id(0)
        pid_c = tl.program_id(1)
        rr = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        rc = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        r_mask = rr < R
        c_mask = rc < C
        rr64 = rr.to(tl.int64)
        rc64 = rc.to(tl.int64)

        inv_scale = 1.0 / tl.load(scale_ptr + rc64, mask=c_mask, other=1.0)
        vals = tl.load(
            x_ptr + rr64[:, None] * stride_xr + rc64[None, :],
            mask=r_mask[:, None] & c_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        q_tile = tl.clamp(vals * inv_scale[None, :], -_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(
            tl.float8e4nv
        )
        tl.store(
            qt_ptr + rc64[:, None] * stride_qtc + rr64[None, :],
            tl.trans(q_tile),
            mask=c_mask[:, None] & r_mask[None, :],
        )

    def _quantize_rowwise_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize 2D `[M, K]` tensor rowwise into `(q [M, K] fp8, scale [M, 1] fp32)`."""
        x_c = x.contiguous()
        m_dim, k_dim = x_c.shape
        q = torch.empty((m_dim, k_dim), device=x_c.device, dtype=torch.float8_e4m3fn)
        scale = torch.empty((m_dim, 1), device=x_c.device, dtype=torch.float32)
        if k_dim <= 2048:
            block_k = max(64, triton.next_power_of_2(k_dim))
            block_m = 16 if block_k <= 256 else (8 if block_k <= 1024 else 4)
            num_warps = 4 if block_k <= 1024 else 8
            _fp8_quant_rowwise_single_pass_kernel[(triton.cdiv(m_dim, block_m),)](
                x_c,
                q,
                scale,
                x_c.stride(0),
                q.stride(0),
                m_dim,
                k_dim,
                BLOCK_M=block_m,
                BLOCK_K=block_k,
                num_warps=num_warps,
            )
        else:
            block_k = 512
            block_m = 8
            _fp8_quant_rowwise_kernel[(triton.cdiv(m_dim, block_m),)](
                x_c,
                q,
                scale,
                x_c.stride(0),
                q.stride(0),
                m_dim,
                k_dim,
                BLOCK_M=block_m,
                BLOCK_K=block_k,
                num_warps=4,
            )
        return q, scale

    def _quantize_transpose_rowwise_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize + transpose 2D `[R, C]` into `(q_t [C, R] fp8 row-major, scale [C, 1] fp32)`."""
        x_c = x.contiguous()
        r_dim, c_dim = x_c.shape
        block_r_amax = 256
        block_c_amax = 64
        n_splits = triton.cdiv(r_dim, block_r_amax)
        part = torch.empty((n_splits, c_dim), device=x_c.device, dtype=torch.float32)
        _fp8_col_amax_split_kernel[(n_splits, triton.cdiv(c_dim, block_c_amax))](
            x_c,
            part,
            x_c.stride(0),
            r_dim,
            c_dim,
            BLOCK_R=block_r_amax,
            BLOCK_C=block_c_amax,
            num_warps=4,
        )
        scale = (part.amax(dim=0) / 448.0).clamp_min(1e-12).contiguous()

        q_t = torch.empty((c_dim, r_dim), device=x_c.device, dtype=torch.float8_e4m3fn)
        block_r = 64
        block_c = 64
        _fp8_quant_transpose_2d_kernel[(triton.cdiv(r_dim, block_r), triton.cdiv(c_dim, block_c))](
            x_c,
            scale,
            q_t,
            x_c.stride(0),
            q_t.stride(0),
            r_dim,
            c_dim,
            BLOCK_R=block_r,
            BLOCK_C=block_c,
            num_warps=4,
        )
        return q_t, scale.unsqueeze(1)

    @torch.library.custom_op("model1::fp8_linear_fwd", mutates_args=())
    def _fp8_linear_fwd_op(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        k_dim = orig_shape[-1]
        x_2d = x.reshape(-1, k_dim)
        w_c = weight.to(x.dtype)
        xq, sx = _quantize_rowwise_fp8(x_2d)
        wq, sw = _quantize_rowwise_fp8(w_c)
        out = torch._scaled_mm(
            xq,
            wq.t(),
            scale_a=sx,
            scale_b=sw.t(),
            out_dtype=x.dtype,
            use_fast_accum=True,
        )
        return out.view(*orig_shape[:-1], weight.shape[0])

    @_fp8_linear_fwd_op.register_fake
    def _fp8_linear_fwd_fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return torch.empty((*x.shape[:-1], weight.shape[0]), device=x.device, dtype=x.dtype)

    @torch.library.custom_op("model1::fp8_linear_bwd", mutates_args=())
    def _fp8_linear_bwd_op(
        grad_out: torch.Tensor,
        x: torch.Tensor,
        weight: torch.Tensor,
        need_dx: bool,
        need_dw: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        k_dim = orig_shape[-1]
        n_dim = weight.shape[0]
        x_2d = x.reshape(-1, k_dim)
        dy_2d = grad_out.to(x.dtype).reshape(-1, n_dim)
        w_c = weight.to(x.dtype)

        if need_dx:
            dy_q, s_dy = _quantize_rowwise_fp8(dy_2d)
            wt_q, s_wt = _quantize_transpose_rowwise_fp8(w_c)
            dx_2d = torch._scaled_mm(
                dy_q,
                wt_q.t(),
                scale_a=s_dy,
                scale_b=s_wt.t(),
                out_dtype=x.dtype,
                use_fast_accum=False,
            )
            dx = dx_2d.view(orig_shape)
        else:
            dx = torch.empty((0,), device=x.device, dtype=x.dtype)

        if need_dw:
            dyt_q, s_dyt = _quantize_transpose_rowwise_fp8(dy_2d)
            xt_q, s_xt = _quantize_transpose_rowwise_fp8(x_2d)
            dw = torch._scaled_mm(
                dyt_q,
                xt_q.t(),
                scale_a=s_dyt,
                scale_b=s_xt.t(),
                out_dtype=weight.dtype if weight.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16,
                use_fast_accum=False,
            ).to(weight.dtype)
        else:
            dw = torch.empty((0,), device=weight.device, dtype=weight.dtype)

        return dx, dw

    @_fp8_linear_bwd_op.register_fake
    def _fp8_linear_bwd_fake(
        grad_out: torch.Tensor,
        x: torch.Tensor,
        weight: torch.Tensor,
        need_dx: bool,
        need_dw: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _ = grad_out
        dx = (
            torch.empty_like(x)
            if need_dx
            else torch.empty((0,), device=x.device, dtype=x.dtype)
        )
        dw = (
            torch.empty_like(weight)
            if need_dw
            else torch.empty((0,), device=weight.device, dtype=weight.dtype)
        )
        return dx, dw

    def _fp8_linear_setup_ctx(ctx: Any, inputs: Any, output: Any) -> None:
        x, weight = inputs
        _ = output
        ctx.save_for_backward(x, weight)

    def _fp8_linear_autograd_bwd(ctx: Any, grad_out: Any) -> tuple[Any, Any]:
        x, weight = ctx.saved_tensors
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        dx, dw = _fp8_linear_bwd_op(grad_out, x, weight, need_dx, need_dw)
        return (dx if need_dx else None), (dw if need_dw else None)

    _fp8_linear_fwd_op.register_autograd(
        _fp8_linear_autograd_bwd, setup_context=_fp8_linear_setup_ctx
    )


def fp8_linear_triton(x: Any, weight: Any, bias: Any = None) -> Any:
    """Blackwell `sm_120` rowwise FP8 Linear (`torch._scaled_mm`) with exact BF16/FP32 fallback."""
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for fp8_linear_triton")
    k_dim = x.shape[-1]
    n_dim = weight.shape[0]
    m_dim = int(x.numel()) // max(1, k_dim)
    if (
        HAS_TRITON
        and x.is_cuda
        and weight.is_cuda
        and hasattr(torch, "float8_e4m3fn")
        and hasattr(torch, "_scaled_mm")
        and x.dtype in (torch.bfloat16, torch.float16)
        and m_dim >= 64
        and m_dim % 16 == 0
        and k_dim >= 64
        and k_dim % 16 == 0
        and n_dim >= 64
        and n_dim % 16 == 0
    ):
        out = _fp8_linear_fwd_op(x, weight)
        if bias is not None:
            out = out + bias.to(out.dtype)
        return out
    return fp8_linear_torch_ref(x, weight, bias=bias)


if HAS_TRITON:
    register_kernel(
        "fp8_linear",
        backend=Backend.CUDA,
        framework=Framework.TORCH,
        priority=50,
        dtypes=("bf16", "fp16"),
        description="Blackwell sm_120 rowwise FP8 Linear via Triton quantize + torch._scaled_mm",
    )(fp8_linear_triton)
