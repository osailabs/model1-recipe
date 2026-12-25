"""Blackwell zero-host-sync persistent Triton Grouped GEMM (`x_sorted [M, K] x w [E, K, N]`).

Designed specifically for `SparseQuatMoE` and `torch.compile(mode="reduce-overhead")` CUDA Graphs:
  - Reads cumulative `int32` expert offsets `offs [E]` strictly on GPU (zero CPU-CUDA staging copies
    or host syncs, unlike PyTorch's CUTLASS `_grouped_mm` wrapper during CUDA graph capture).
  - Persistent SM-saturated forward & `dX` Tensor Core kernel with O(E) monotonic expert pointer
    tracking (zero wasted CTAs, handles empty experts and unaligned token counts cleanly).
  - Zero-atomic `dW` Tensor Core kernel parallelized across `(E, K_tiles, N_tiles)`.
  - Registered via `torch.library.custom_op` with `@register_fake` and `@register_autograd`.
"""

from __future__ import annotations

from typing import Any

from model1.common.backend import Backend, Framework
from model1.kernels.registry import register_kernel
from model1.kernels.triton._utils import HAS_TORCH, HAS_TRITON, get_num_sms

if HAS_TORCH:
    import torch

if HAS_TRITON:
    import triton
    import triton.language as tl


def grouped_gemm_torch_ref(
    x_sorted: Any,
    weights: Any,
    offs: Any,
) -> Any:
    """Exact PyTorch grouped GEMM reference (`x_sorted [M, K]`, `weights [E, K, N]`, `offs [E]`)."""
    n_experts = weights.shape[0]
    out = torch.empty(
        (x_sorted.shape[0], weights.shape[2]),
        device=x_sorted.device,
        dtype=x_sorted.dtype,
    )
    offs_list = [0, *offs.detach().cpu().tolist()]
    for e in range(n_experts):
        s, e_idx = offs_list[e], offs_list[e + 1]
        if e_idx > s:
            out[s:e_idx] = (x_sorted[s:e_idx].float() @ weights[e].float()).to(x_sorted.dtype)
    return out


if HAS_TRITON:

    _FP8_E4M3_MAX = tl.constexpr(448.0)

    @triton.jit
    def _grouped_gemm_persistent_kernel(
        a_ptr,
        b_ptr,
        offs_ptr,
        c_ptr,
        stride_am,
        stride_ak,
        stride_be,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        E,
        K,
        N,
        num_ctas,
        IS_FP8: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Persistent zero-host-sync grouped GEMM (`C[s:e] = A[s:e] @ B[e]`, BF16/FP16 or 1x64 FP8)."""
        pid = tl.program_id(0)
        n_tiles = tl.cdiv(N, BLOCK_N)

        cur_e = 0
        prev_off = 0
        cur_end = tl.load(offs_ptr)
        cur_m_tiles = tl.cdiv(tl.maximum(cur_end - prev_off, 0), BLOCK_M)
        cur_tile_base = 0
        cur_tile_end = cur_m_tiles * n_tiles

        tile_id = pid
        offs_k_init = tl.arange(0, BLOCK_K)

        while cur_e < E:
            while (cur_e < E) & (tile_id >= cur_tile_end):
                cur_e += 1
                if cur_e < E:
                    prev_off = cur_end
                    cur_end = tl.load(offs_ptr + cur_e)
                    cur_m_tiles = tl.cdiv(tl.maximum(cur_end - prev_off, 0), BLOCK_M)
                    cur_tile_base = cur_tile_end
                    cur_tile_end = cur_tile_base + cur_m_tiles * n_tiles

            if cur_e < E:
                local_tile = tile_id - cur_tile_base
                tile_m = local_tile // n_tiles
                tile_n = local_tile - tile_m * n_tiles

                rm = prev_off + tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
                rn = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
                m_mask = rm < cur_end
                n_mask = rn < N
                rm64 = rm.to(tl.int64)
                rn64 = rn.to(tl.int64)
                b_e_ptr = b_ptr + cur_e.to(tl.int64) * stride_be  # type: ignore[attr-defined]

                acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
                for k0 in range(0, K, BLOCK_K):
                    rk = k0 + offs_k_init
                    k_mask = rk < K
                    rk64 = rk.to(tl.int64)
                    a_tile = tl.load(
                        a_ptr + rm64[:, None] * stride_am + rk64[None, :] * stride_ak,
                        mask=m_mask[:, None] & k_mask[None, :],
                        other=0.0,
                    )
                    b_tile = tl.load(
                        b_e_ptr + rk64[:, None] * stride_bk + rn64[None, :] * stride_bn,
                        mask=k_mask[:, None] & n_mask[None, :],
                        other=0.0,
                    )
                    if IS_FP8:
                        af = a_tile.to(tl.float32)
                        bf = b_tile.to(tl.float32)
                        sa = tl.maximum(tl.max(tl.abs(af), axis=1) / _FP8_E4M3_MAX, 1e-12)
                        sb = tl.maximum(tl.max(tl.abs(bf), axis=0) / _FP8_E4M3_MAX, 1e-12)
                        aq = tl.clamp(af * (1.0 / sa)[:, None], -_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(
                            tl.float8e4nv
                        )
                        bq = tl.clamp(bf * (1.0 / sb)[None, :], -_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(
                            tl.float8e4nv
                        )
                        acc += tl.dot(aq, bq) * (sa[:, None] * sb[None, :])
                    else:
                        acc = tl.dot(a_tile, b_tile, acc)

                tl.store(
                    c_ptr + rm64[:, None] * stride_cm + rn64[None, :] * stride_cn,
                    acc.to(c_ptr.dtype.element_ty),
                    mask=m_mask[:, None] & n_mask[None, :],
                )
                tile_id += num_ctas

    @triton.jit
    def _grouped_gemm_bwd_dw_split_kernel(
        x_ptr,
        dy_ptr,
        offs_ptr,
        dw_part_ptr,
        stride_xm,
        stride_xk,
        stride_dym,
        stride_dyn,
        stride_ps,
        stride_pe,
        stride_pk,
        stride_pn,
        E,
        K,
        N,
        IS_FP8: tl.constexpr,
        SPLIT_M: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Zero-atomic split-M grouped weight-gradient GEMM (`dW[s, e] = X[m0:m1]^T @ dY[m0:m1]`).

        Splitting each expert's token range across `SPLIT_M` CTAs eliminates straggler tails when
        MoE routing is skewed toward hot experts, saturating all SMs without global atomics.
        When `IS_FP8=True`, performs in-register `1x128` blockwise FP8 E4M3 quantization with
        exact FP32 cross-tile accumulation (zero extra HBM traffic, zero fast-accum bias).
        """
        pid_se = tl.program_id(0)
        pid_k = tl.program_id(1)
        pid_n = tl.program_id(2)

        pid_s = pid_se // E
        pid_e = pid_se - pid_s * E

        start = tl.load(offs_ptr + pid_e - 1) if pid_e > 0 else 0
        end = tl.load(offs_ptr + pid_e)
        n_rows_e = tl.maximum(end - start, 0)
        chunk = tl.cdiv(n_rows_e, SPLIT_M)
        m_start = start + pid_s * chunk
        m_end = tl.minimum(m_start + chunk, end)

        rk = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        k_mask = rk < K
        n_mask = rn < N
        rk64 = rk.to(tl.int64)
        rn64 = rn.to(tl.int64)

        acc = tl.zeros([BLOCK_K, BLOCK_N], dtype=tl.float32)
        m0 = m_start
        while m0 < m_end:
            rm = m0 + tl.arange(0, BLOCK_M)
            m_mask = rm < m_end
            rm64 = rm.to(tl.int64)
            x_tile = tl.load(
                x_ptr + rm64[:, None] * stride_xm + rk64[None, :] * stride_xk,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            dy_tile = tl.load(
                dy_ptr + rm64[:, None] * stride_dym + rn64[None, :] * stride_dyn,
                mask=m_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            if IS_FP8:
                xf = x_tile.to(tl.float32)
                dyf = dy_tile.to(tl.float32)
                sx = tl.maximum(tl.max(tl.abs(xf), axis=0) / _FP8_E4M3_MAX, 1e-12)
                sdy = tl.maximum(tl.max(tl.abs(dyf), axis=0) / _FP8_E4M3_MAX, 1e-12)
                xq = tl.clamp(xf * (1.0 / sx)[None, :], -_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(
                    tl.float8e4nv
                )
                dyq = tl.clamp(dyf * (1.0 / sdy)[None, :], -_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(
                    tl.float8e4nv
                )
                acc += tl.dot(tl.trans(xq), dyq) * (sx[:, None] * sdy[None, :])
            else:
                acc = tl.dot(tl.trans(x_tile), dy_tile, acc)
            m0 += BLOCK_M

        out_ptr = (
            dw_part_ptr
            + pid_s.to(tl.int64) * stride_ps
            + pid_e.to(tl.int64) * stride_pe
        )
        tl.store(
            out_ptr + rk64[:, None] * stride_pk + rn64[None, :] * stride_pn,
            acc,
            mask=k_mask[:, None] & n_mask[None, :],
        )

    @triton.jit
    def _grouped_gemm_bwd_dw_direct_kernel(
        x_ptr,
        dy_ptr,
        offs_ptr,
        dw_ptr,
        stride_xm,
        stride_xk,
        stride_dym,
        stride_dyn,
        stride_dwe,
        stride_dwk,
        stride_dwn,
        K,
        N,
        IS_FP8: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Zero-atomic direct grouped weight-gradient GEMM (`dW[e] = X[s:e]^T @ dY[s:e]`, zero temp HBM)."""
        pid_e = tl.program_id(0)
        pid_k = tl.program_id(1)
        pid_n = tl.program_id(2)

        start = tl.load(offs_ptr + pid_e - 1) if pid_e > 0 else 0
        end = tl.load(offs_ptr + pid_e)

        rk = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        k_mask = rk < K
        n_mask = rn < N
        rk64 = rk.to(tl.int64)
        rn64 = rn.to(tl.int64)

        acc = tl.zeros([BLOCK_K, BLOCK_N], dtype=tl.float32)
        m0 = start
        while m0 < end:
            rm = m0 + tl.arange(0, BLOCK_M)
            m_mask = rm < end
            rm64 = rm.to(tl.int64)
            x_tile = tl.load(
                x_ptr + rm64[:, None] * stride_xm + rk64[None, :] * stride_xk,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            dy_tile = tl.load(
                dy_ptr + rm64[:, None] * stride_dym + rn64[None, :] * stride_dyn,
                mask=m_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            if IS_FP8:
                xf = x_tile.to(tl.float32)
                dyf = dy_tile.to(tl.float32)
                sx = tl.maximum(tl.max(tl.abs(xf), axis=0) / _FP8_E4M3_MAX, 1e-12)
                sdy = tl.maximum(tl.max(tl.abs(dyf), axis=0) / _FP8_E4M3_MAX, 1e-12)
                xq = tl.clamp(xf * (1.0 / sx)[None, :], -_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(
                    tl.float8e4nv
                )
                dyq = tl.clamp(dyf * (1.0 / sdy)[None, :], -_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(
                    tl.float8e4nv
                )
                acc += tl.dot(tl.trans(xq), dyq) * (sx[:, None] * sdy[None, :])
            else:
                acc = tl.dot(tl.trans(x_tile), dy_tile, acc)
            m0 += BLOCK_M

        out_ptr = dw_ptr + pid_e.to(tl.int64) * stride_dwe
        tl.store(
            out_ptr + rk64[:, None] * stride_dwk + rn64[None, :] * stride_dwn,
            acc.to(dw_ptr.dtype.element_ty),
            mask=k_mask[:, None] & n_mask[None, :],
        )

    def _pick_gg_blocks(
        m_tot: int, e_cnt: int, k_dim: int, n_dim: int, *, use_fp8: bool = False
    ) -> tuple[int, int, int, int, int]:
        avg_m = m_tot // max(1, e_cnt)
        if use_fp8:
            # In-register FP8 quant uses extra smem; stay inside Blackwell's 101 KB/CTA budget.
            block_n = 128 if n_dim >= 128 else 64
            return 64, block_n, 64, 4, 3
        if avg_m >= 256 and k_dim >= 384 and n_dim >= 384:
            return 128, 128, 64, 8, 4
        block_m = 64
        block_n = 128 if n_dim >= 128 else 64
        block_k = 64
        return block_m, block_n, block_k, 4, 3

    @torch.library.custom_op("model1::grouped_gemm_fwd", mutates_args=())
    def _grouped_gemm_fwd_op(
        x_sorted: torch.Tensor,
        weights: torch.Tensor,
        offs: torch.Tensor,
        use_fp8: bool = False,
    ) -> torch.Tensor:
        x_c = x_sorted.contiguous()
        # Preserve transposed [E, K, N] views zero-copy (kernel uses stride_be/bk/bn directly!)
        w_c = weights if weights.dtype == x_c.dtype else weights.to(x_c.dtype)
        offs_c = offs.to(torch.int32).contiguous()
        m_tot, k_dim = x_c.shape
        e_cnt, _, n_dim = w_c.shape
        out = torch.empty((m_tot, n_dim), device=x_c.device, dtype=x_c.dtype)
        if m_tot == 0:
            return out

        block_m, block_n, block_k, num_warps, num_stages = _pick_gg_blocks(
            m_tot, e_cnt, k_dim, n_dim, use_fp8=bool(use_fp8)
        )
        num_sms = get_num_sms(x_c.device)
        max_tiles = (triton.cdiv(m_tot, block_m) + e_cnt) * triton.cdiv(n_dim, block_n)
        num_ctas = min(max(1, max_tiles), num_sms * 2)

        _grouped_gemm_persistent_kernel[(num_ctas,)](
            x_c,
            w_c,
            offs_c,
            out,
            x_c.stride(0),
            x_c.stride(1),
            w_c.stride(0),
            w_c.stride(1),
            w_c.stride(2),
            out.stride(0),
            out.stride(1),
            e_cnt,
            k_dim,
            n_dim,
            num_ctas,
            IS_FP8=bool(use_fp8),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        return out

    @_grouped_gemm_fwd_op.register_fake
    def _grouped_gemm_fwd_fake(
        x_sorted: torch.Tensor,
        weights: torch.Tensor,
        offs: torch.Tensor,
        use_fp8: bool = False,
    ) -> torch.Tensor:
        _ = (offs, use_fp8)
        return torch.empty(
            (x_sorted.shape[0], weights.shape[2]),
            device=x_sorted.device,
            dtype=x_sorted.dtype,
        )

    @torch.library.custom_op("model1::grouped_gemm_bwd", mutates_args=())
    def _grouped_gemm_bwd_op(
        grad_out: torch.Tensor,
        x_sorted: torch.Tensor,
        weights: torch.Tensor,
        offs: torch.Tensor,
        need_dx: bool,
        need_dw: bool,
        use_fp8: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_c = x_sorted.contiguous()
        w_c = weights if weights.dtype == x_c.dtype else weights.to(x_c.dtype)
        dy_c = grad_out.to(x_c.dtype).contiguous()
        offs_c = offs.to(torch.int32).contiguous()
        m_tot, k_dim = x_c.shape
        e_cnt, _, n_dim = w_c.shape
        num_sms = get_num_sms(x_c.device)

        if need_dx:
            dx = torch.empty_like(x_c)
            if m_tot > 0:
                block_m, block_n_dx, block_k_dx, nw_dx, ns_dx = _pick_gg_blocks(
                    m_tot, e_cnt, n_dim, k_dim, use_fp8=bool(use_fp8)
                )
                max_tiles = (triton.cdiv(m_tot, block_m) + e_cnt) * triton.cdiv(k_dim, block_n_dx)
                num_ctas = min(max(1, max_tiles), num_sms * 2)
                # dX[s:e] = dY[s:e] @ W[e]^T  (swap K/N strides of W!)
                _grouped_gemm_persistent_kernel[(num_ctas,)](
                    dy_c,
                    w_c,
                    offs_c,
                    dx,
                    dy_c.stride(0),
                    dy_c.stride(1),
                    w_c.stride(0),
                    w_c.stride(2),
                    w_c.stride(1),
                    dx.stride(0),
                    dx.stride(1),
                    e_cnt,
                    n_dim,
                    k_dim,
                    num_ctas,
                    IS_FP8=bool(use_fp8),
                    BLOCK_M=block_m,
                    BLOCK_N=block_n_dx,
                    BLOCK_K=block_k_dx,
                    num_warps=nw_dx,
                    num_stages=ns_dx,
                )
        else:
            dx = torch.empty((0,), device=x_c.device, dtype=x_c.dtype)

        if need_dw:
            direct_bk = 128 if k_dim >= 384 else 64
            direct_bn = 128 if n_dim >= 384 else 64
            direct_ctas = e_cnt * triton.cdiv(k_dim, direct_bk) * triton.cdiv(n_dim, direct_bn)
            if direct_ctas >= num_sms * 2:
                # Preserve weights strides (e.g. transposed MoE [E, K, N]) so autograd transpose-backward is zero-copy!
                dw = torch.empty_like(weights)
                grid_d = (e_cnt, triton.cdiv(k_dim, direct_bk), triton.cdiv(n_dim, direct_bn))
                _grouped_gemm_bwd_dw_direct_kernel[grid_d](
                    x_c,
                    dy_c,
                    offs_c,
                    dw,
                    x_c.stride(0),
                    x_c.stride(1),
                    dy_c.stride(0),
                    dy_c.stride(1),
                    dw.stride(0),
                    dw.stride(1),
                    dw.stride(2),
                    k_dim,
                    n_dim,
                    IS_FP8=bool(use_fp8),
                    BLOCK_M=64,
                    BLOCK_K=direct_bk,
                    BLOCK_N=direct_bn,
                    num_warps=8 if (direct_bk == 128 and direct_bn == 128) else 4,
                    num_stages=4 if (direct_bk == 128 and direct_bn == 128) else 3,
                )
            else:
                block_k = 64
                block_n = 64
                block_m = 128
                split_m = 8 if m_tot >= 4096 else 1
                dw_part = torch.empty(
                    (split_m, e_cnt, k_dim, n_dim), device=x_c.device, dtype=torch.float32
                )
                grid = (split_m * e_cnt, triton.cdiv(k_dim, block_k), triton.cdiv(n_dim, block_n))
                _grouped_gemm_bwd_dw_split_kernel[grid](
                    x_c,
                    dy_c,
                    offs_c,
                    dw_part,
                    x_c.stride(0),
                    x_c.stride(1),
                    dy_c.stride(0),
                    dy_c.stride(1),
                    dw_part.stride(0),
                    dw_part.stride(1),
                    dw_part.stride(2),
                    dw_part.stride(3),
                    e_cnt,
                    k_dim,
                    n_dim,
                    IS_FP8=bool(use_fp8),
                    SPLIT_M=split_m,
                    BLOCK_M=block_m,
                    BLOCK_K=block_k,
                    BLOCK_N=block_n,
                    num_warps=4,
                    num_stages=3,
                )
                dw = torch.empty_like(weights)
                dw.copy_(dw_part[0] if split_m == 1 else dw_part.sum(dim=0))
        else:
            dw = torch.empty((0,), device=x_c.device, dtype=weights.dtype)

        return dx, dw

    @_grouped_gemm_bwd_op.register_fake
    def _grouped_gemm_bwd_fake(
        grad_out: torch.Tensor,
        x_sorted: torch.Tensor,
        weights: torch.Tensor,
        offs: torch.Tensor,
        need_dx: bool,
        need_dw: bool,
        use_fp8: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _ = (grad_out, offs, use_fp8)
        dx = (
            torch.empty(x_sorted.shape, device=x_sorted.device, dtype=x_sorted.dtype)
            if need_dx
            else torch.empty((0,), device=x_sorted.device, dtype=x_sorted.dtype)
        )
        dw = (
            torch.empty_like(weights)
            if need_dw
            else torch.empty((0,), device=weights.device, dtype=weights.dtype)
        )
        return dx, dw

    def _grouped_gemm_setup_ctx(ctx: Any, inputs: Any, output: Any) -> None:
        x_sorted, weights, offs, use_fp8 = inputs
        _ = output
        ctx.save_for_backward(x_sorted, weights, offs)
        ctx.use_fp8 = bool(use_fp8)

    def _grouped_gemm_autograd_bwd(ctx: Any, grad_out: Any) -> tuple[Any, Any, None, None]:
        x_sorted, weights, offs = ctx.saved_tensors
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        dx, dw = _grouped_gemm_bwd_op(
            grad_out, x_sorted, weights, offs, need_dx, need_dw, ctx.use_fp8
        )
        return (dx if need_dx else None), (dw if need_dw else None), None, None

    _grouped_gemm_fwd_op.register_autograd(
        _grouped_gemm_autograd_bwd, setup_context=_grouped_gemm_setup_ctx
    )


def grouped_gemm_triton(
    x_sorted: Any,
    weights: Any,
    offs: Any,
    *,
    use_fp8: bool = False,
) -> Any:
    """Zero-host-sync persistent Blackwell Triton Grouped GEMM (BF16/FP16 or 1x64 Blockwise FP8)."""
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for grouped_gemm_triton")
    if (
        HAS_TRITON
        and x_sorted.is_cuda
        and weights.is_cuda
        and offs.is_cuda
        and x_sorted.dtype in (torch.bfloat16, torch.float16)
        and x_sorted.shape[-1] >= 16
        and weights.shape[-1] >= 16
    ):
        fp8_ok = (
            bool(use_fp8)
            and hasattr(torch, "float8_e4m3fn")
            and x_sorted.shape[-1] >= 64
            and weights.shape[-1] >= 64
        )
        return _grouped_gemm_fwd_op(x_sorted, weights, offs, fp8_ok)
    return grouped_gemm_torch_ref(x_sorted, weights, offs)


if HAS_TRITON:
    register_kernel(
        "grouped_gemm",
        backend=Backend.CUDA,
        framework=Framework.TORCH,
        priority=50,
        dtypes=("bf16", "fp16"),
        description="Blackwell zero-host-sync persistent Triton Grouped GEMM (CUDA-Graph safe)",
    )(grouped_gemm_triton)
