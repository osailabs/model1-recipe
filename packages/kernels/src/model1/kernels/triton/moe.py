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


# =============================================================================
# General Top-K Zero-Atomic Fused MoE Unpermute + Weighted Sum (FP32 accum)
# =============================================================================


def moe_topk_unpermute_torch_ref(
    down_out: Any,
    weights: Any,
    perm: Any,
    inv_perm: Any,
) -> Any:
    """Exact FP32-accumulated PyTorch reference for top-K MoE unpermute + weighted sum.

    Args:
        down_out: `[M, D]` expert outputs in sorted expert order (`M = N_tok * K_top`).
        weights: `[N_tok, K_top]` routing weights per token/slot.
        perm: `[M]` permutation indices (`perm[sorted_idx] = flat_idx`).
        inv_perm: `[N_tok, K_top]` inverse permutation (`inv_perm[tok, k] = sorted_idx`).
    """
    _ = perm
    n_tok, k_top = weights.shape
    d_dim = down_out.shape[-1]
    gathered = down_out[inv_perm.reshape(-1)].float().view(n_tok, k_top, d_dim)
    return (gathered * weights.float().unsqueeze(-1)).sum(dim=1).to(down_out.dtype)


if HAS_TRITON:

    @triton.jit
    def _moe_topk_unpermute_fwd_kernel(
        down_ptr,
        weights_ptr,
        inv_perm_ptr,
        out_ptr,
        stride_dm,
        stride_om,
        D,
        K_TOP: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Zero-atomic top-K gather + FP32 weighted sum (`out[t] = sum_k down[inv_perm[t, k]] * w[t, k]`)."""
        pid_t = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1)
        rd = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = rd < D
        rd64 = rd.to(tl.int64)

        acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        base_tk = pid_t * K_TOP
        for k in tl.static_range(K_TOP):
            src = tl.load(inv_perm_ptr + base_tk + k).to(tl.int64)
            w = tl.load(weights_ptr + base_tk + k).to(tl.float32)
            v = tl.load(down_ptr + src * stride_dm + rd64, mask=d_mask, other=0.0).to(tl.float32)
            acc += v * w

        tl.store(
            out_ptr + pid_t * stride_om + rd64,
            acc.to(out_ptr.dtype.element_ty),
            mask=d_mask,
        )

    @triton.jit
    def _moe_topk_unpermute_bwd_kernel(
        go_ptr,
        down_ptr,
        weights_ptr,
        perm_ptr,
        ddown_ptr,
        dw_ptr,
        stride_gom,
        stride_dm,
        stride_ddm,
        D,
        K_TOP: tl.constexpr,
        NEED_DDOWN: tl.constexpr,
        NEED_DW: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Single-pass race-free backward computing `d_down[s] = go[tok] * w` and `d_w[flat] = <go[tok], down[s]>`."""
        pid_s = tl.program_id(0).to(tl.int64)
        flat = tl.load(perm_ptr + pid_s).to(tl.int64)
        tok = flat // K_TOP
        w = tl.load(weights_ptr + flat).to(tl.float32)

        dw_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        for d0 in range(0, D, BLOCK_D):
            rd = d0 + tl.arange(0, BLOCK_D)
            d_mask = rd < D
            rd64 = rd.to(tl.int64)
            go = tl.load(go_ptr + tok * stride_gom + rd64, mask=d_mask, other=0.0).to(tl.float32)
            if NEED_DDOWN:
                tl.store(
                    ddown_ptr + pid_s * stride_ddm + rd64,
                    (go * w).to(ddown_ptr.dtype.element_ty),
                    mask=d_mask,
                )
            if NEED_DW:
                yv = tl.load(down_ptr + pid_s * stride_dm + rd64, mask=d_mask, other=0.0).to(tl.float32)
                dw_acc += go * yv

        if NEED_DW:
            tl.store(dw_ptr + flat, tl.sum(dw_acc, axis=0).to(dw_ptr.dtype.element_ty))

    @torch.library.custom_op("model1::moe_topk_unpermute_fwd", mutates_args=())
    def _moe_topk_unpermute_fwd_op(
        down_out: torch.Tensor,
        weights: torch.Tensor,
        perm: torch.Tensor,
        inv_perm: torch.Tensor,
    ) -> torch.Tensor:
        _ = perm
        down_c = down_out.contiguous()
        w_c = weights.contiguous()
        ip_c = inv_perm.contiguous()
        n_tok, k_top = int(w_c.shape[0]), int(w_c.shape[1])
        d_dim = int(down_c.shape[-1])
        out = torch.empty((n_tok, d_dim), device=down_c.device, dtype=down_c.dtype)
        if n_tok == 0:
            return out

        block_d = 512 if d_dim >= 512 else max(64, triton.next_power_of_2(d_dim))
        grid = (n_tok, triton.cdiv(d_dim, block_d))
        _moe_topk_unpermute_fwd_kernel[grid](
            down_c,
            w_c,
            ip_c,
            out,
            down_c.stride(0),
            out.stride(0),
            d_dim,
            K_TOP=k_top,
            BLOCK_D=block_d,
            num_warps=8 if block_d >= 512 else 4,
        )
        return out

    @_moe_topk_unpermute_fwd_op.register_fake
    def _moe_topk_unpermute_fwd_fake(
        down_out: torch.Tensor,
        weights: torch.Tensor,
        perm: torch.Tensor,
        inv_perm: torch.Tensor,
    ) -> torch.Tensor:
        _ = (perm, inv_perm)
        return torch.empty(
            (weights.shape[0], down_out.shape[-1]),
            device=down_out.device,
            dtype=down_out.dtype,
        )

    @torch.library.custom_op("model1::moe_topk_unpermute_bwd", mutates_args=())
    def _moe_topk_unpermute_bwd_op(
        grad_out: torch.Tensor,
        down_out: torch.Tensor,
        weights: torch.Tensor,
        perm: torch.Tensor,
        need_ddown: bool,
        need_dw: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        go_c = grad_out.contiguous()
        down_c = down_out.contiguous()
        w_c = weights.contiguous()
        perm_c = perm.contiguous()
        m_tot, d_dim = int(down_c.shape[0]), int(down_c.shape[1])
        k_top = int(w_c.shape[1])

        d_down = (
            torch.empty((m_tot, d_dim), device=down_c.device, dtype=down_c.dtype)
            if need_ddown
            else torch.empty((0,), device=down_c.device, dtype=down_c.dtype)
        )
        d_w = (
            torch.empty(w_c.shape, device=w_c.device, dtype=w_c.dtype)
            if need_dw
            else torch.empty((0,), device=w_c.device, dtype=w_c.dtype)
        )
        if m_tot > 0 and (need_ddown or need_dw):
            block_d = 512 if d_dim >= 512 else max(64, triton.next_power_of_2(d_dim))
            _moe_topk_unpermute_bwd_kernel[(m_tot,)](
                go_c,
                down_c,
                w_c,
                perm_c,
                d_down,
                d_w,
                go_c.stride(0),
                down_c.stride(0),
                d_down.stride(0) if need_ddown else 0,
                d_dim,
                K_TOP=k_top,
                NEED_DDOWN=bool(need_ddown),
                NEED_DW=bool(need_dw),
                BLOCK_D=block_d,
                num_warps=4,
            )
        return d_down, d_w

    @_moe_topk_unpermute_bwd_op.register_fake
    def _moe_topk_unpermute_bwd_fake(
        grad_out: torch.Tensor,
        down_out: torch.Tensor,
        weights: torch.Tensor,
        perm: torch.Tensor,
        need_ddown: bool,
        need_dw: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _ = (grad_out, perm)
        d_down = (
            torch.empty(down_out.shape, device=down_out.device, dtype=down_out.dtype)
            if need_ddown
            else torch.empty((0,), device=down_out.device, dtype=down_out.dtype)
        )
        d_w = (
            torch.empty(weights.shape, device=weights.device, dtype=weights.dtype)
            if need_dw
            else torch.empty((0,), device=weights.device, dtype=weights.dtype)
        )
        return d_down, d_w

    def _moe_topk_unpermute_setup_ctx(ctx: Any, inputs: Any, output: Any) -> None:
        down_out, weights, perm, _inv_perm = inputs
        _ = output
        ctx.save_for_backward(down_out, weights, perm)

    def _moe_topk_unpermute_autograd_bwd(
        ctx: Any, grad_out: Any
    ) -> tuple[Any, Any, None, None]:
        down_out, weights, perm = ctx.saved_tensors
        need_ddown = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        d_down, d_w = _moe_topk_unpermute_bwd_op(
            grad_out, down_out, weights, perm, need_ddown, need_dw
        )
        return (d_down if need_ddown else None), (d_w if need_dw else None), None, None

    _moe_topk_unpermute_fwd_op.register_autograd(
        _moe_topk_unpermute_autograd_bwd,
        setup_context=_moe_topk_unpermute_setup_ctx,
    )


def moe_topk_unpermute_triton(
    down_out: Any,
    weights: Any,
    perm: Any,
    inv_perm: Any,
) -> Any:
    """Zero-atomic fused top-K MoE unpermute + FP32-accumulated weighted sum with PyTorch fallback."""
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for moe_topk_unpermute_triton")
    if (
        HAS_TRITON
        and down_out.is_cuda
        and weights.is_cuda
        and perm.is_cuda
        and inv_perm.is_cuda
        and down_out.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and weights.ndim == 2
        and 1 <= weights.shape[1] <= 16
    ):
        return _moe_topk_unpermute_fwd_op(down_out, weights, perm, inv_perm)
    return moe_topk_unpermute_torch_ref(down_out, weights, perm, inv_perm)
