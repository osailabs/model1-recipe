"""Blackwell Triton kernels for Sparse MoE permutation, gating, and residual scatter.

Provides:
  - `moe_scatter_scale_add_triton(shared_out, y_s, sw, st)`:
    Single-pass zero-atomic fused `out[st[i]] = shared_out[st[i]] + y_s[i] * sw[i]` for
    top-1 routed MoE (`active_k == 1` bijection), eliminating `zeros_like`, `y_s * sw`
    materialization, atomic `index_add_`, and the separate `shared_out + routed` pass.
"""

from __future__ import annotations

from typing import Any

from model1.kernels.triton._utils import HAS_TORCH, HAS_TRITON, tl, torch, triton


def moe_scatter_scale_add_torch_ref(
    shared_out: Any,
    y_s: Any,
    sw: Any,
    st: Any,
) -> Any:
    """Exact PyTorch reference for `shared_out + scatter(st, y_s * sw[:, None])`."""
    routed = torch.zeros_like(shared_out)
    routed.index_add_(0, st, (y_s * sw.unsqueeze(-1)).to(routed.dtype))
    return shared_out + routed


if HAS_TRITON:

    @triton.jit
    def _moe_scatter_scale_add_fwd_kernel(
        shared_ptr,
        ys_ptr,
        sw_ptr,
        st_ptr,
        out_ptr,
        stride_sh,
        stride_ys,
        stride_o,
        N,
        D,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_d = tl.program_id(1)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rd = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        m_mask = rm < N
        d_mask = rd < D
        mask = m_mask[:, None] & d_mask[None, :]
        rm64 = rm.to(tl.int64)

        tok = tl.load(st_ptr + rm64, mask=m_mask, other=0).to(tl.int64)
        w = tl.load(sw_ptr + rm64, mask=m_mask, other=0.0).to(tl.float32)

        y = tl.load(ys_ptr + rm64[:, None] * stride_ys + rd[None, :], mask=mask, other=0.0).to(
            tl.float32
        )
        sh = tl.load(shared_ptr + tok[:, None] * stride_sh + rd[None, :], mask=mask, other=0.0).to(
            tl.float32
        )
        tl.store(out_ptr + tok[:, None] * stride_o + rd[None, :], sh + y * w[:, None], mask=mask)

    @triton.jit
    def _moe_scatter_scale_add_bwd_kernel(
        go_ptr,
        ys_ptr,
        sw_ptr,
        st_ptr,
        dys_ptr,
        dsw_ptr,
        stride_go,
        stride_ys,
        stride_dys,
        N,
        D,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused backward computing `dy_s[i] = go[st[i]] * sw[i]` and `dsw[i] = <go[st[i]], y_s[i]>`."""
        pid_m = tl.program_id(0)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rd = tl.arange(0, BLOCK_D)
        m_mask = rm < N
        d_mask = rd < D
        mask = m_mask[:, None] & d_mask[None, :]
        rm64 = rm.to(tl.int64)

        tok = tl.load(st_ptr + rm64, mask=m_mask, other=0).to(tl.int64)
        w = tl.load(sw_ptr + rm64, mask=m_mask, other=0.0).to(tl.float32)

        go = tl.load(go_ptr + tok[:, None] * stride_go + rd[None, :], mask=mask, other=0.0).to(
            tl.float32
        )
        y = tl.load(ys_ptr + rm64[:, None] * stride_ys + rd[None, :], mask=mask, other=0.0).to(
            tl.float32
        )
        tl.store(
            dys_ptr + rm64[:, None] * stride_dys + rd[None, :], go * w[:, None], mask=mask
        )
        dsw = tl.sum(go * y, axis=1)
        tl.store(dsw_ptr + rm64, dsw, mask=m_mask)

    @torch.library.custom_op("model1::moe_scatter_scale_add_fwd", mutates_args=())
    def _moe_scatter_scale_add_fwd_op(
        shared_out: torch.Tensor,
        y_s: torch.Tensor,
        sw: torch.Tensor,
        st: torch.Tensor,
    ) -> torch.Tensor:
        sh_c = shared_out.contiguous()
        ys_c = y_s.contiguous()
        sw_c = sw.contiguous()
        st_c = st.contiguous()
        n_tok, d_dim = sh_c.shape
        out = torch.empty_like(sh_c)

        block_d = min(256, max(64, triton.next_power_of_2(d_dim)))
        block_m = 16 if block_d <= 256 else 8
        grid = (triton.cdiv(n_tok, block_m), triton.cdiv(d_dim, block_d))
        _moe_scatter_scale_add_fwd_kernel[grid](
            sh_c,
            ys_c,
            sw_c,
            st_c,
            out,
            sh_c.stride(0),
            ys_c.stride(0),
            out.stride(0),
            n_tok,
            d_dim,
            BLOCK_M=block_m,
            BLOCK_D=block_d,
            num_warps=4,
        )
        return out

    @_moe_scatter_scale_add_fwd_op.register_fake
    def _moe_scatter_scale_add_fwd_fake(
        shared_out: torch.Tensor,
        y_s: torch.Tensor,
        sw: torch.Tensor,
        st: torch.Tensor,
    ) -> torch.Tensor:
        _ = (y_s, sw, st)
        return torch.empty_like(shared_out)

    @torch.library.custom_op("model1::moe_scatter_scale_add_bwd", mutates_args=())
    def _moe_scatter_scale_add_bwd_op(
        grad_out: torch.Tensor,
        y_s: torch.Tensor,
        sw: torch.Tensor,
        st: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ys_c = y_s.contiguous()
        sw_c = sw.contiguous()
        st_c = st.contiguous()
        n_tok, d_dim = ys_c.shape
        go_c = grad_out.contiguous()
        dy_s = torch.empty_like(ys_c)
        dsw = torch.empty((n_tok,), device=ys_c.device, dtype=torch.float32)

        block_d = max(64, triton.next_power_of_2(d_dim))
        block_m = 16 if block_d <= 256 else (8 if block_d <= 512 else 4)
        _moe_scatter_scale_add_bwd_kernel[(triton.cdiv(n_tok, block_m),)](
            go_c,
            ys_c,
            sw_c,
            st_c,
            dy_s,
            dsw,
            go_c.stride(0),
            ys_c.stride(0),
            dy_s.stride(0),
            n_tok,
            d_dim,
            BLOCK_M=block_m,
            BLOCK_D=block_d,
            num_warps=4,
        )
        return dy_s, dsw.to(sw.dtype)

    @_moe_scatter_scale_add_bwd_op.register_fake
    def _moe_scatter_scale_add_bwd_fake(
        grad_out: torch.Tensor,
        y_s: torch.Tensor,
        sw: torch.Tensor,
        st: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _ = (grad_out, st)
        return torch.empty_like(y_s), torch.empty_like(sw)

    def _moe_scatter_scale_add_setup_ctx(ctx: Any, inputs: Any, output: Any) -> None:
        _shared_out, y_s, sw, st = inputs
        _ = output
        ctx.save_for_backward(y_s, sw, st)

    def _moe_scatter_scale_add_autograd_bwd(
        ctx: Any, grad_out: Any
    ) -> tuple[Any, Any, Any, None]:
        y_s, sw, st = ctx.saved_tensors
        dy_s, dsw = _moe_scatter_scale_add_bwd_op(grad_out, y_s, sw, st)
        # d_shared_out is identically grad_out (zero copy!)
        return grad_out, dy_s, dsw, None

    _moe_scatter_scale_add_fwd_op.register_autograd(
        _moe_scatter_scale_add_autograd_bwd,
        setup_context=_moe_scatter_scale_add_setup_ctx,
    )


def moe_scatter_scale_add_triton(
    shared_out: Any,
    y_s: Any,
    sw: Any,
    st: Any,
) -> Any:
    """Zero-atomic fused top-1 MoE `shared_out + scatter(st, y_s * sw)` with PyTorch fallback."""
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for moe_scatter_scale_add_triton")
    d_dim = shared_out.shape[-1]
    if (
        HAS_TRITON
        and shared_out.is_cuda
        and y_s.is_cuda
        and shared_out.shape == y_s.shape
        and st.numel() == shared_out.shape[0]
        and d_dim <= 2048
        and shared_out.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return _moe_scatter_scale_add_fwd_op(shared_out, y_s, sw, st)
    return moe_scatter_scale_add_torch_ref(shared_out, y_s, sw, st)
