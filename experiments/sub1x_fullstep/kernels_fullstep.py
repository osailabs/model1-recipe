"""Custom Blackwell (sm_120a) Triton kernels for EXP-0130 Sub-1x Full-Step.

100% CPU-importable in Phase 1 (zero CUDA calls, lazy torch/triton stubs when
absent). Ready to run directly on RTX 5070 (sm_120a, torch 2.11 + triton 3.6)
in Phase 2!

Implements:
  Wall 1 — Native Blackwell NVFP4 Forward:
    - M1: ResRound-SAR (two-sided mean-centered Sparse Activation Residuals +
          fused sparse BF16 residual scatter-add matmul)
    - M2: ResRound-SAR+AWR (16x16 activation Gram + coordinate-descent E2M1
          rounding with native 1x16 E4M3FN block scales UNCHANGED)
    - M3: RHT16-NVFP4 (16x16 Walsh-Hadamard + Rademacher sign rotation fused
          directly into the 64x64 Blackwell NVFP4 quantizer)
    - M4: ReLU^2 Forward W2 zero-skipping CSR / CSC / packed-NVFP4 CSR
  Wall 2 — Sub-1x Attention Backward:
    - A1: BlockSkip-FlashAttn forward (exact row_max -> bitmask) & backward
    - A2: FP8-FlashAttn-Bwd (e4m3fn Q/K/V/P + e4m3fn/e5m2 scaled dO/dS MMA)
    - A3: Combined BlockSkip + FP8 FlashAttn backward + exact zero-skipping
          ReLU^2 causal attention forward/backward
"""

from __future__ import annotations

import math
from typing import Any

try:
    import torch
except ImportError:  # pragma: no cover - CPU dev venv without torch
    torch = None  # type: ignore[assignment]


class _TritonStub:
    """Minimal no-op Triton stub so kernel definitions parse/import on CPU."""

    @staticmethod
    def jit(fn: Any = None, **_kwargs: Any) -> Any:
        if fn is None:
            return lambda inner: inner
        return fn

    @staticmethod
    def next_power_of_2(n: int) -> int:
        p = 1
        while p < n:
            p <<= 1
        return p


class _TLStub:
    constexpr: Any = Any


try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU dev venv without triton
    triton = _TritonStub()  # type: ignore[assignment]
    tl = _TLStub()  # type: ignore[assignment]
    HAS_TRITON = False

HAS_TORCH = torch is not None
LOG2_E = 1.4426950408889634


def _require_gpu_stack() -> None:
    if not HAS_TORCH or not HAS_TRITON:
        raise RuntimeError(
            "Phase 2 GPU kernel execution requires torch + triton on Blackwell sm_120a. "
            "Use reference_math.py for Phase 1 pure-CPU verification."
        )


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def padded_scale_dims(rows: int, k_blocks: int) -> tuple[int, int]:
    """cuBLASLt 128x4 blocked scale layout padded dimensions."""
    return ceil_div(rows, 128) * 128, ceil_div(k_blocks, 4) * 4


# ---------------------------------------------------------------------------
# Shared Blackwell NVFP4 inline helpers (matching EXP-0128 bit-for-bit)
# ---------------------------------------------------------------------------

@triton.jit
def _swizzled_scale_offset(r, c, n_c_tiles):
    """Inline cuBLASLt 128x4 swizzled scale byte offset for (row r, col_block c)."""
    r_tile = r >> 7
    r_rem = r & 127
    r_sub4 = r_rem >> 5
    r_32 = r_rem & 31
    c_tile = c >> 2
    c_4 = c & 3
    return (((r_tile * n_c_tiles + c_tile) * 32 + r_32) * 4 + r_sub4) * 4 + c_4


@triton.jit
def _encode_e2m1_rtn(xs):
    """Encode float32 values in [-6, 6] to 4-bit E2M1 codes (uint8 0..15, RTN)."""
    sign = tl.where(xs < 0.0, 8, 0).to(tl.uint8)
    ax = tl.minimum(tl.abs(xs), 6.0)
    code = tl.zeros(ax.shape, dtype=tl.uint8)
    code = tl.where(ax >= 0.25, 1, code)
    code = tl.where(ax >= 0.75, 2, code)
    code = tl.where(ax >= 1.25, 3, code)
    code = tl.where(ax >= 1.75, 4, code)
    code = tl.where(ax >= 2.50, 5, code)
    code = tl.where(ax >= 3.50, 6, code)
    code = tl.where(ax >= 5.00, 7, code)
    return sign | code


@triton.jit
def _decode_e2m1_nibble(nibble):
    """Branchless decode 4-bit E2M1 code (0..15) to float32."""
    mag = nibble & 7
    val = tl.zeros(mag.shape, dtype=tl.float32)
    val = tl.where(mag == 1, 0.5, val)
    val = tl.where(mag == 2, 1.0, val)
    val = tl.where(mag == 3, 1.5, val)
    val = tl.where(mag == 4, 2.0, val)
    val = tl.where(mag == 5, 3.0, val)
    val = tl.where(mag == 6, 4.0, val)
    val = tl.where(mag == 7, 6.0, val)
    return tl.where((nibble & 8) != 0, -val, val)


@triton.jit
def _e2m1_round_up_down_levels(xs):
    """Return bracketing E2M1 float32 levels (lo, hi) with lo <= clip(xs) <= hi."""
    ax = tl.minimum(tl.abs(xs), 6.0)
    sgn = tl.where(xs < 0.0, -1.0, 1.0)
    lo_m = tl.zeros(ax.shape, dtype=tl.float32)
    hi_m = tl.zeros(ax.shape, dtype=tl.float32)
    lo_m = tl.where(ax >= 0.5, 0.5, lo_m)
    lo_m = tl.where(ax >= 1.0, 1.0, lo_m)
    lo_m = tl.where(ax >= 1.5, 1.5, lo_m)
    lo_m = tl.where(ax >= 2.0, 2.0, lo_m)
    lo_m = tl.where(ax >= 3.0, 3.0, lo_m)
    lo_m = tl.where(ax >= 4.0, 4.0, lo_m)
    lo_m = tl.where(ax >= 6.0, 6.0, lo_m)

    hi_m = tl.where(ax > 0.0, 0.5, hi_m)
    hi_m = tl.where(ax > 0.5, 1.0, hi_m)
    hi_m = tl.where(ax > 1.0, 1.5, hi_m)
    hi_m = tl.where(ax > 1.5, 2.0, hi_m)
    hi_m = tl.where(ax > 2.0, 3.0, hi_m)
    hi_m = tl.where(ax > 3.0, 4.0, hi_m)
    hi_m = tl.where(ax > 4.0, 6.0, hi_m)
    a = sgn * lo_m
    b = sgn * hi_m
    return tl.minimum(a, b), tl.maximum(a, b)


# ---------------------------------------------------------------------------
# Fast Dynamic Tensor Scale (gscale) Helper
# ---------------------------------------------------------------------------

@triton.jit
def _sample_amax_gscale_kernel(
    x_ptr,
    out_i32_ptr,
    M,
    K,
    stride_xm,
    inv_div,
    BLOCK_K: tl.constexpr,
    N_SAMP: tl.constexpr,
):
    """Sample N_SAMP evenly-spaced rows contiguously -> monotonic atomic max gscale."""
    pid = tl.program_id(0)
    row = (pid * M) // N_SAMP
    base = x_ptr + row * stride_xm
    rmax = 0.0
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        v = tl.load(base + offs, mask=offs < K, other=0.0).to(tl.float32)
        rmax = tl.maximum(rmax, tl.max(tl.abs(v), axis=0))
    gs = tl.maximum(rmax, 1e-30) * inv_div
    tl.atomic_max(out_i32_ptr, gs.to(tl.int32, bitcast=True))


def fast_nvfp4_gscale(x: Any, headroom: float = 2.0) -> Any:
    """Fast sampled FP32 global scale for NVFP4 forward tensors."""
    _require_gpu_stack()
    m_rows, k_dim = x.shape
    out_i32 = torch.zeros((1,), device=x.device, dtype=torch.int32)
    n_samp = 64 if m_rows >= 64 else m_rows
    block_k = 512 if k_dim >= 512 else 256
    inv_div = headroom / (6.0 * 448.0)
    _sample_amax_gscale_kernel[(n_samp,)](
        x, out_i32, m_rows, k_dim, x.stride(0), inv_div,
        BLOCK_K=block_k, N_SAMP=n_samp, num_warps=4,
    )
    return out_i32.view(torch.float32)


def nvfp4_mm_fused(
    a_q: Any,
    a_s: Any,
    b_q: Any,
    b_s: Any,
    gscale_a: Any,
    gscale_b: Any,
    out_dtype: Any = None,
) -> Any:
    """Blackwell sm_120a F.scaled_mm with fused 2-level [BlockWise1x16, TensorWise] epilogue."""
    _require_gpu_stack()
    if out_dtype is None:
        out_dtype = torch.bfloat16
    st = torch.nn.functional.ScalingType
    sw = torch.nn.functional.SwizzleType
    return torch.nn.functional.scaled_mm(
        a_q, b_q.t(),
        scale_a=[a_s, gscale_a.view(1)],
        scale_recipe_a=[st.BlockWise1x16, st.TensorWise],
        scale_b=[b_s, gscale_b.view(1)],
        scale_recipe_b=[st.BlockWise1x16, st.TensorWise],
        swizzle_a=[sw.SWIZZLE_32_4_4, sw.NO_SWIZZLE],
        swizzle_b=[sw.SWIZZLE_32_4_4, sw.NO_SWIZZLE],
        output_dtype=out_dtype,
    )


# ---------------------------------------------------------------------------
# M1: ResRound-SAR (Two-Sided Mean-Centered Sparse Activation Residuals)
# ---------------------------------------------------------------------------

@triton.jit
def _quant_nvfp4_sar_row_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    gscale_ptr,
    sp_row_ptr,
    sp_col_ptr,
    sp_val_ptr,
    sp_cnt_ptr,
    M,
    K,
    stride_xm,
    stride_xk,
    n_c_tiles,
    k_sigma,
    max_sp,
    MEAN_CENTER: tl.constexpr,
    BLOCK_K: tl.constexpr,  # must be multiple of 16 (e.g. 64 or 128)
):
    """Fused 2-pass per-row ResRound-SAR outlier extraction + NVFP4 (1x16) pack.

    Pass 1: Exact row mean (mu) and std (sigma) -> sorting-free threshold tau = k_sigma * sigma.
    Pass 2: Extract |x - mu| > tau into bounded BF16 COO buffer (sp_row, sp_col, sp_val),
            replace outlier with mu (strictly shrinking 1x16 block amax!), and quantize
            x_res into packed E2M1 + swizzled E4M3FN scales.
    """
    row = tl.program_id(0)
    if row >= M:
        return
    inv_gscale = 1.0 / tl.maximum(tl.load(gscale_ptr).to(tl.float32), 1e-30)
    row_base = x_ptr + row * stride_xm

    # Pass 1: exact row mean & variance
    sum_x = 0.0
    sum_x2 = 0.0
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mk = offs_k < K
        xv = tl.load(row_base + offs_k * stride_xk, mask=mk, other=0.0).to(tl.float32)
        if MEAN_CENTER:
            sum_x += tl.sum(xv, axis=0)
        sum_x2 += tl.sum(xv * xv, axis=0)
    inv_k = 1.0 / K.to(tl.float32)
    mu = (sum_x * inv_k) if MEAN_CENTER else 0.0
    var = tl.maximum(sum_x2 * inv_k - mu * mu, 1e-24)
    tau = k_sigma * tl.sqrt(var)

    # Pass 2: outlier extract + 1x16 NVFP4 pack
    n_kb_tile: tl.constexpr = BLOCK_K // 16
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mk = offs_k < K
        xv = tl.load(row_base + offs_k * stride_xk, mask=mk, other=0.0).to(tl.float32)
        xc = xv - mu
        is_out = (tl.abs(xc) > tau) & mk
        out_cnt = tl.sum(is_out.to(tl.int32), axis=0)
        if out_cnt > 0:
            base_idx = tl.atomic_add(sp_cnt_ptr, out_cnt, sem="relaxed")
            # Compact outlier positions inside the tile via prefix sum
            rank = tl.cumsum(is_out.to(tl.int32), axis=0) - 1
            dst = base_idx + rank
            valid_dst = is_out & (dst < max_sp)
            tl.store(sp_row_ptr + dst, row, mask=valid_dst)
            tl.store(sp_col_ptr + dst, offs_k, mask=valid_dst)
            tl.store(sp_val_ptr + dst, xc.to(tl.bfloat16), mask=valid_dst)
        # Replace outliers with mu so 1x16 block scale only covers inliers!
        x_res = tl.where(is_out, mu, xv) * inv_gscale

        x_blk = tl.reshape(x_res, (n_kb_tile, 8, 2))
        x0, x1 = tl.split(x_blk)
        amax = tl.max(tl.maximum(tl.abs(x0), tl.abs(x1)), axis=1)
        scale_raw = tl.minimum(tl.maximum(amax, 1e-12) * (1.0 / 6.0), 448.0)
        s_fp8 = scale_raw.to(tl.float8e4nv)
        inv_s = 1.0 / tl.maximum(s_fp8.to(tl.float32), 1e-12)
        c0 = _encode_e2m1_rtn(x0 * inv_s[:, None])
        c1 = _encode_e2m1_rtn(x1 * inv_s[:, None])
        packed = tl.reshape(c0 | (c1 << 4), (BLOCK_K // 2,))
        qk_offs = (k0 >> 1) + tl.arange(0, BLOCK_K // 2)
        tl.store(q_ptr + row * (K >> 1) + qk_offs, packed, mask=qk_offs < (K >> 1))

        kb_offs = (k0 >> 4) + tl.arange(0, n_kb_tile)
        s_offs = _swizzled_scale_offset(row, kb_offs, n_c_tiles)
        tl.store(s_ptr + s_offs, s_fp8.to(tl.uint8, bitcast=True), mask=kb_offs < (K >> 4))


@triton.jit
def _sar_sparse_residual_mm_kernel(
    sp_row_ptr,
    sp_col_ptr,
    sp_val_ptr,
    sp_cnt_ptr,
    w_ptr,
    y_ptr,
    N,
    stride_wn,
    stride_wk,
    stride_ym,
    max_sp,
    CHUNK: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Add sparse BF16 residual X_sp @ W^T directly onto Y (zero cuSPARSE, zero sync!)."""
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    n_sp = tl.minimum(tl.load(sp_cnt_ptr), max_sp)
    start = pid_c * CHUNK
    if start >= n_sp:
        return
    end = tl.minimum(start + CHUNK, n_sp)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mn = offs_n < N
    for idx in range(start, end):
        r = tl.load(sp_row_ptr + idx).to(tl.int64)
        c = tl.load(sp_col_ptr + idx).to(tl.int64)
        v = tl.load(sp_val_ptr + idx).to(tl.float32)
        w_col = tl.load(w_ptr + offs_n * stride_wn + c * stride_wk, mask=mn, other=0.0).to(tl.float32)
        tl.atomic_add(y_ptr + r * stride_ym + offs_n, (v * w_col).to(tl.bfloat16), mask=mn, sem="relaxed")


def quant_nvfp4_sar_row(
    x: Any,
    k_sigma: float = 2.8,
    max_sp_frac: float = 0.04,
    gscale: Any | None = None,
    mean_center: bool = True,
) -> tuple[Any, Any, Any, Any, Any, Any, Any, int]:
    """Quantize (M, K) with two-sided mean-centered ResRound-SAR into NVFP4 + BF16 COO."""
    _require_gpu_stack()
    m_rows, k_dim = x.shape
    assert k_dim % 16 == 0
    n_kb = k_dim // 16
    rr, cc = padded_scale_dims(m_rows, n_kb)
    if gscale is None:
        gscale = fast_nvfp4_gscale(x, headroom=2.0)
    q_u8 = torch.empty((m_rows, k_dim // 2), device=x.device, dtype=torch.uint8)
    s_u8 = (
        torch.empty((rr * cc,), device=x.device, dtype=torch.uint8)
        if (rr == m_rows and cc == n_kb)
        else torch.zeros((rr * cc,), device=x.device, dtype=torch.uint8)
    )
    max_sp = max(256, int(m_rows * k_dim * max_sp_frac))
    sp_row = torch.empty((max_sp,), device=x.device, dtype=torch.int32)
    sp_col = torch.empty((max_sp,), device=x.device, dtype=torch.int32)
    sp_val = torch.empty((max_sp,), device=x.device, dtype=torch.bfloat16)
    sp_cnt = torch.zeros((1,), device=x.device, dtype=torch.int32)
    block_k = 128 if (k_dim % 128 == 0) else (64 if (k_dim % 64 == 0) else 32)
    _quant_nvfp4_sar_row_kernel[(m_rows,)](
        x, q_u8, s_u8, gscale, sp_row, sp_col, sp_val, sp_cnt,
        m_rows, k_dim, x.stride(0), x.stride(1), cc // 4,
        float(k_sigma), max_sp, MEAN_CENTER=mean_center, BLOCK_K=block_k, num_warps=4,
    )
    return (
        q_u8.view(torch.float4_e2m1fn_x2),
        s_u8.view(torch.float8_e4m3fn),
        gscale,
        sp_row,
        sp_col,
        sp_val,
        sp_cnt,
        max_sp,
    )


def apply_sar_sparse_residual(
    y: Any,
    w: Any,
    sp_row: Any,
    sp_col: Any,
    sp_val: Any,
    sp_cnt: Any,
    max_sp: int,
) -> Any:
    """In-place Y += X_sp @ W^T using bounded GPU COO buffer (zero host sync!)."""
    _require_gpu_stack()
    n_out = w.shape[0]
    block_n = 256 if n_out >= 256 else 128
    chunk = 64
    grid = (ceil_div(n_out, block_n), ceil_div(max_sp, chunk))
    _sar_sparse_residual_mm_kernel[grid](
        sp_row, sp_col, sp_val, sp_cnt, w, y,
        n_out, w.stride(0), w.stride(1), y.stride(0),
        max_sp, CHUNK=chunk, BLOCK_N=block_n, num_warps=4,
    )
    return y


# ---------------------------------------------------------------------------
# M2: ResRound-AWR (16x16 Activation Gram + Coordinate-Descent E2M1 Rounding)
# ---------------------------------------------------------------------------

@triton.jit
def _awr_block_gram_kernel(
    x_ptr,
    h_ptr,
    M,
    K,
    stride_xm,
    stride_xk,
    shrink,
    ridge,
    N_SAMP: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """Compute shrunk 16x16 Gram matrix H_kb = (1/N_SAMP) X_b^T X_b for each 16-col block kb."""
    kb = tl.program_id(0)
    offs_16 = tl.arange(0, 16)
    cols = kb * 16 + offs_16
    acc = tl.zeros((16, 16), dtype=tl.float32)
    for s0 in range(0, N_SAMP, BLOCK_S):
        offs_s = s0 + tl.arange(0, BLOCK_S)
        ms = offs_s < N_SAMP
        rows = (offs_s * M) // N_SAMP
        xb = tl.load(
            x_ptr + rows[:, None] * stride_xm + cols[None, :] * stride_xk,
            mask=ms[:, None],
            other=0.0,
        ).to(tl.float32)
        acc += tl.dot(tl.trans(xb), xb, input_precision="tf32")
    h_mat = acc * (1.0 / float(N_SAMP))
    eye = (offs_16[:, None] == offs_16[None, :]).to(tl.float32)
    diag_mean = tl.sum(h_mat * eye) * (1.0 / 16.0)
    h_shrunk = (1.0 - shrink) * h_mat + shrink * (h_mat * eye) + (ridge * tl.maximum(diag_mean, 1.0)) * eye
    h_base = h_ptr + kb * 256
    tl.store(h_base + offs_16[:, None] * 16 + offs_16[None, :], h_shrunk)


@triton.jit
def _quant_nvfp4_awr_row_kernel(
    w_ptr,
    h_ptr,
    q_ptr,
    s_ptr,
    gscale_ptr,
    N,
    K,
    stride_wn,
    stride_wk,
    n_c_tiles,
    N_SWEEPS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Activation-Aware Weight Rounding (AWR) keeping native 1x16 E4M3FN scales unchanged."""
    pid_n = tl.program_id(0)
    kb = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_16 = tl.arange(0, 16)
    mask_n = offs_n < N
    inv_g = 1.0 / tl.maximum(tl.load(gscale_ptr).to(tl.float32), 1e-30)

    w = tl.load(
        w_ptr + offs_n[:, None] * stride_wn + (kb * 16 + offs_16[None, :]) * stride_wk,
        mask=mask_n[:, None],
        other=0.0,
    ).to(tl.float32) * inv_g
    amax = tl.max(tl.abs(w), axis=1)
    s_fp8 = tl.minimum(tl.maximum(amax, 1e-12) * (1.0 / 6.0), 448.0).to(tl.float8e4nv)
    inv_s = 1.0 / tl.maximum(s_fp8.to(tl.float32), 1e-12)
    ws = w * inv_s[:, None]

    # Native RTN quantization + bracketing alternate E2M1 level
    q_code = _encode_e2m1_rtn(ws)
    q = _decode_e2m1_nibble(q_code)
    w_lo, w_hi = _e2m1_round_up_down_levels(ws)
    alt = tl.where(tl.abs(q - w_lo) < tl.abs(w_hi - q), w_hi, w_lo)
    r = q - ws  # (BLOCK_N, 16)

    h_base = h_ptr + kb * 256
    h_mat = tl.load(h_base + offs_16[:, None] * 16 + offs_16[None, :]).to(tl.float32)
    # Initial gradient g = r @ H (BLOCK_N, 16)
    g = tl.dot(r, h_mat, input_precision="tf32")

    # Coordinate-descent sweeps in register space (no dynamic scalar indexing)
    for _sw in range(N_SWEEPS):
        for j in range(16):
            ej = (offs_16 == j)[None, :]
            qj = tl.sum(tl.where(ej, q, 0.0), axis=1)
            aj = tl.sum(tl.where(ej, alt, 0.0), axis=1)
            gj = tl.sum(tl.where(ej, g, 0.0), axis=1)
            h_col = tl.load(h_base + offs_16 * 16 + j).to(tl.float32)
            h_jj = tl.load(h_base + j * 16 + j).to(tl.float32)
            step = aj - qj
            d_e = 2.0 * step * gj + step * step * h_jj
            flip = (step != 0.0) & (d_e < -1e-12)
            delta = tl.where(flip, step, 0.0)
            q = tl.where(ej & flip[:, None], aj[:, None], q)
            alt = tl.where(ej & flip[:, None], qj[:, None], alt)
            g += delta[:, None] * h_col[None, :]

    # Re-encode final adjusted E2M1 levels and pack pairs into uint8
    final_code = _encode_e2m1_rtn(q)
    c0, c1 = tl.split(tl.reshape(final_code, (BLOCK_N, 8, 2)))
    packed = c0 | (c1 << 4)
    offs_p = kb * 8 + tl.arange(0, 8)
    tl.store(q_ptr + offs_n[:, None] * (K >> 1) + offs_p[None, :], packed, mask=mask_n[:, None])
    s_offs = _swizzled_scale_offset(offs_n, kb, n_c_tiles)
    tl.store(s_ptr + s_offs, s_fp8.to(tl.uint8, bitcast=True), mask=mask_n)


def compute_awr_block_gram(
    x: Any,
    n_samples: int = 256,
    shrink: float = 0.05,
    ridge: float = 1e-6,
) -> Any:
    """Compute (K//16, 16, 16) shrunk activation Gram tensor for ResRound-AWR."""
    _require_gpu_stack()
    m_rows, k_dim = x.shape
    assert k_dim % 16 == 0
    n_kb = k_dim // 16
    n_samp = min(m_rows, n_samples)
    h_buf = torch.empty((n_kb, 16, 16), device=x.device, dtype=torch.float32)
    block_s = 64 if n_samp >= 64 else 32
    _awr_block_gram_kernel[(n_kb,)](
        x, h_buf, m_rows, k_dim, x.stride(0), x.stride(1),
        float(shrink), float(ridge), N_SAMP=n_samp, BLOCK_S=block_s, num_warps=4,
    )
    return h_buf


def quant_nvfp4_awr_row(
    w: Any,
    h_gram: Any,
    gscale: Any | None = None,
    n_sweeps: int = 2,
) -> tuple[Any, Any, Any]:
    """Quantize weight (N, K) with Activation-Aware Weight Rounding (scales unchanged)."""
    _require_gpu_stack()
    n_out, k_dim = w.shape
    assert k_dim % 16 == 0
    n_kb = k_dim // 16
    rr, cc = padded_scale_dims(n_out, n_kb)
    if gscale is None:
        gscale = fast_nvfp4_gscale(w, headroom=2.0)
    q_u8 = torch.empty((n_out, k_dim // 2), device=w.device, dtype=torch.uint8)
    s_u8 = (
        torch.empty((rr * cc,), device=w.device, dtype=torch.uint8)
        if (rr == n_out and cc == n_kb)
        else torch.zeros((rr * cc,), device=w.device, dtype=torch.uint8)
    )
    block_n = 32 if n_out >= 32 else 16
    _quant_nvfp4_awr_row_kernel[(ceil_div(n_out, block_n), n_kb)](
        w, h_gram, q_u8, s_u8, gscale, n_out, k_dim, w.stride(0), w.stride(1),
        cc // 4, N_SWEEPS=n_sweeps, BLOCK_N=block_n, num_warps=4,
    )
    return q_u8.view(torch.float4_e2m1fn_x2), s_u8.view(torch.float8_e4m3fn), gscale


# ---------------------------------------------------------------------------
# M3: RHT16-NVFP4 (Fused 16x16 Walsh-Hadamard + Rademacher in 64x64 Quantizer)
# ---------------------------------------------------------------------------

@triton.jit
def _quant_nvfp4_rht16_row_kernel(
    x_ptr,
    h16_ptr,
    sign_ptr,
    q_ptr,
    s_ptr,
    gscale_ptr,
    M,
    K,
    stride_xm,
    stride_xk,
    n_c_tiles,
    BM: tl.constexpr = 64,
    BK: tl.constexpr = 64,
):
    """Fused 64x64 Blackwell NVFP4 quantizer with block-diagonal RHT16 (D * H_16)."""
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    n_kb_t: tl.constexpr = BK // 16
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = pid_k * BK + tl.arange(0, BK)
    offs_16 = tl.arange(0, 16)
    mask_m = offs_m < M
    mask_k = offs_k < K
    inv_g = 1.0 / tl.maximum(tl.load(gscale_ptr).to(tl.float32), 1e-30)

    x = tl.load(
        x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
        mask=mask_m[:, None] & mask_k[None, :],
        other=0.0,
    ).to(tl.float32) * inv_g
    s_vec = tl.load(sign_ptr + offs_k, mask=mask_k, other=1.0).to(tl.float32)
    x_s = x * s_vec[None, :]

    # Apply normalized H_16 orthogonally to every 1x16 block via Tensor Core tl.dot
    h16 = tl.load(h16_ptr + offs_16[:, None] * 16 + offs_16[None, :]).to(tl.float32)
    x_rot = tl.reshape(
        tl.dot(tl.reshape(x_s, (BM * n_kb_t, 16)), h16, input_precision="tf32"),
        (BM, n_kb_t, 8, 2),
    )
    x0, x1 = tl.split(x_rot)
    amax = tl.max(tl.maximum(tl.abs(x0), tl.abs(x1)), axis=2)
    s_fp8 = tl.minimum(tl.maximum(amax, 1e-12) * (1.0 / 6.0), 448.0).to(tl.float8e4nv)
    inv_s = 1.0 / tl.maximum(s_fp8.to(tl.float32), 1e-12)
    packed = tl.reshape(
        _encode_e2m1_rtn(x0 * inv_s[:, :, None]) | (_encode_e2m1_rtn(x1 * inv_s[:, :, None]) << 4),
        (BM, BK // 2),
    )
    qk_offs = pid_k * (BK // 2) + tl.arange(0, BK // 2)
    tl.store(
        q_ptr + offs_m[:, None] * (K >> 1) + qk_offs[None, :],
        packed,
        mask=mask_m[:, None] & (qk_offs[None, :] < (K >> 1)),
    )
    kb_offs = pid_k * n_kb_t + tl.arange(0, n_kb_t)
    tl.store(
        s_ptr + _swizzled_scale_offset(offs_m[:, None], kb_offs[None, :], n_c_tiles),
        s_fp8.to(tl.uint8, bitcast=True),
        mask=mask_m[:, None] & (kb_offs[None, :] < (K >> 4)),
    )


_H16_CACHE: dict[str, Any] = {}
_SIGN_CACHE: dict[tuple[str, int, int], Any] = {}


def get_h16_and_signs(device: Any, k_dim: int, seed: int = 2026) -> tuple[Any, Any]:
    _require_gpu_stack()
    dev_key = str(device)
    h16 = _H16_CACHE.get(dev_key)
    if h16 is None:
        h = torch.tensor([[1.0]], device=device, dtype=torch.float32)
        while h.shape[0] < 16:
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        h16 = (h * 0.25).contiguous()
        _H16_CACHE[dev_key] = h16
    skey = (dev_key, k_dim, seed)
    signs = _SIGN_CACHE.get(skey)
    if signs is None:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        s_cpu = torch.where(torch.randint(0, 2, (k_dim,), generator=gen) == 0, -1.0, 1.0)
        signs = s_cpu.to(device=device, dtype=torch.float32).contiguous()
        _SIGN_CACHE[skey] = signs
    return h16, signs


def quant_nvfp4_rht16_row(
    x: Any,
    gscale: Any | None = None,
    seed: int = 2026,
) -> tuple[Any, Any, Any]:
    """Quantize (M, K) with fused 64x64 RHT16 (D * H_16) -> Blackwell NVFP4."""
    _require_gpu_stack()
    m_rows, k_dim = x.shape
    assert k_dim % 64 == 0 and m_rows % 16 == 0
    n_kb = k_dim // 16
    rr, cc = padded_scale_dims(m_rows, n_kb)
    if gscale is None:
        gscale = fast_nvfp4_gscale(x, headroom=2.0)
    h16, signs = get_h16_and_signs(x.device, k_dim, seed=seed)
    q_u8 = torch.empty((m_rows, k_dim // 2), device=x.device, dtype=torch.uint8)
    s_u8 = (
        torch.empty((rr * cc,), device=x.device, dtype=torch.uint8)
        if (rr == m_rows and cc == n_kb)
        else torch.zeros((rr * cc,), device=x.device, dtype=torch.uint8)
    )
    bm = 64 if (m_rows % 64 == 0) else 32
    bk = 64
    _quant_nvfp4_rht16_row_kernel[(ceil_div(m_rows, bm), ceil_div(k_dim, bk))](
        x, h16, signs, q_u8, s_u8, gscale,
        m_rows, k_dim, x.stride(0), x.stride(1), cc // 4,
        BM=bm, BK=bk, num_warps=4,
    )
    return q_u8.view(torch.float4_e2m1fn_x2), s_u8.view(torch.float8_e4m3fn), gscale


# ---------------------------------------------------------------------------
# M4: ReLU^2 Forward W2 Zero-Skipping (CSR, CSC, and Packed NVFP4-W2 CSR)
# ---------------------------------------------------------------------------

@triton.jit
def _relu2_fwd_w2_csr_kernel(
    h_ptr,
    w2t_ptr,
    rmask_ptr,
    y_ptr,
    S,
    F,
    D,
    BLOCK_D: tl.constexpr,
    n_words,
    stride_hm,
    stride_w2tf,
    stride_ym,
):
    """Row-parallel exact/e99 zero-skipping forward y = h @ W2^T (zero atomics!)."""
    t = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    y_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    rm_base = rmask_ptr + t * n_words
    for wid in range(n_words):
        bits = tl.load(rm_base + wid).to(tl.int32)
        while bits != 0:
            bit_idx = tl.extra.cuda.libdevice.ffs(bits) - 1
            c = wid * 32 + bit_idx
            h_tc = tl.load(h_ptr + t * stride_hm + c).to(tl.float32)
            w2_c = tl.load(w2t_ptr + c * stride_w2tf + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            y_acc += h_tc * w2_c
            bits = bits & (bits - 1)
    tl.store(y_ptr + t * stride_ym + offs_d, y_acc.to(tl.bfloat16), mask=mask_d)


@triton.jit
def _relu2_fwd_w2_csc_kernel(
    h_ptr,
    w2t_ptr,
    cmask_ptr,
    y_ptr,
    S,
    F,
    D,
    BLOCK_D: tl.constexpr,
    n_words,
    stride_hm,
    stride_w2tf,
    stride_ym,
    BLOCK_W: tl.constexpr,
):
    """Column-parallel BLOCK_W zero-skipping forward y = h @ W2^T (load-balances hot channels)."""
    c = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    w_start = pid_s * BLOCK_W
    w_end = tl.minimum(w_start + BLOCK_W, n_words)
    mask_base = cmask_ptr + c * n_words
    w2_c = tl.zeros((BLOCK_D,), dtype=tl.float32)
    loaded = 0
    for wid in range(w_start, w_end):
        bits = tl.load(mask_base + wid).to(tl.int32)
        while bits != 0:
            if loaded == 0:
                w2_c = tl.load(w2t_ptr + c * stride_w2tf + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                loaded = 1
            bit_idx = tl.extra.cuda.libdevice.ffs(bits) - 1
            t = wid * 32 + bit_idx
            h_tc = tl.load(h_ptr + t * stride_hm + c).to(tl.float32)
            tl.atomic_add(y_ptr + t * stride_ym + offs_d, (h_tc * w2_c).to(tl.bfloat16), mask=mask_d, sem="relaxed")
            bits = bits & (bits - 1)


@triton.jit
def _relu2_fwd_w2_csr_nvfp4_kernel(
    h_ptr,
    w2t_q_ptr,
    w2t_s_ptr,
    gscale_w_ptr,
    rmask_ptr,
    y_ptr,
    S,
    F,
    D,
    BLOCK_D: tl.constexpr,
    n_words,
    stride_hm,
    stride_ym,
):
    """CSR zero-skipping W2 forward reading packed NVFP4 W2^T (3.5x lower HBM traffic!)."""
    t = tl.program_id(0)
    offs_pair = tl.arange(0, BLOCK_D // 2)
    mask_p = offs_pair < (D >> 1)
    gscale_w = tl.load(gscale_w_ptr).to(tl.float32)
    y0_acc = tl.zeros((BLOCK_D // 2,), dtype=tl.float32)
    y1_acc = tl.zeros((BLOCK_D // 2,), dtype=tl.float32)
    rm_base = rmask_ptr + t * n_words
    n_db = D >> 4
    d_pair_blk = offs_pair >> 3
    for wid in range(n_words):
        bits = tl.load(rm_base + wid).to(tl.int32)
        while bits != 0:
            bit_idx = tl.extra.cuda.libdevice.ffs(bits) - 1
            c = wid * 32 + bit_idx
            h_tc = tl.load(h_ptr + t * stride_hm + c).to(tl.float32) * gscale_w
            packed = tl.load(w2t_q_ptr + c * (D >> 1) + offs_pair, mask=mask_p, other=0)
            s_fp8 = tl.load(w2t_s_ptr + c * n_db + d_pair_blk, mask=mask_p, other=0).to(tl.float8e4nv, bitcast=True)
            sc = s_fp8.to(tl.float32) * h_tc
            w0 = _decode_e2m1_nibble(packed & 0xF) * sc
            w1 = _decode_e2m1_nibble((packed >> 4) & 0xF) * sc
            y0_acc += w0
            y1_acc += w1
            bits = bits & (bits - 1)
    tl.store(y_ptr + t * stride_ym + offs_pair * 2, y0_acc.to(tl.bfloat16), mask=mask_p)
    tl.store(y_ptr + t * stride_ym + offs_pair * 2 + 1, y1_acc.to(tl.bfloat16), mask=mask_p)


def relu2_fwd_w2_csr(
    h: Any,
    w2: Any,
    rmask: Any,
    num_warps: int = 2,
) -> Any:
    """Exact/e99 zero-skipping CSR forward projection y = h @ W2^T."""
    _require_gpu_stack()
    s_len, f_dim = h.shape
    d_out = w2.shape[0]
    w2t = w2.t().contiguous()
    y = torch.empty((s_len, d_out), device=h.device, dtype=h.dtype)
    block_d = triton.next_power_of_2(d_out)
    nw = 2 if block_d <= 512 else max(num_warps, 4)
    _relu2_fwd_w2_csr_kernel[(s_len,)](
        h, w2t, rmask, y, s_len, f_dim, d_out,
        BLOCK_D=block_d, n_words=f_dim // 32,
        stride_hm=h.stride(0), stride_w2tf=w2t.stride(0), stride_ym=y.stride(0),
        num_warps=nw,
    )
    return y


def relu2_fwd_w2_csc(
    h: Any,
    w2: Any,
    cmask: Any,
    block_w: int = 8,
) -> Any:
    """Exact/e99 zero-skipping CSC forward projection y = h @ W2^T (load-balanced)."""
    _require_gpu_stack()
    s_len, f_dim = h.shape
    d_out = w2.shape[0]
    w2t = w2.t().contiguous()
    y = torch.zeros((s_len, d_out), device=h.device, dtype=h.dtype)
    n_words = s_len // 32
    block_d = triton.next_power_of_2(d_out)
    nw = 1 if block_d <= 512 else 2
    _relu2_fwd_w2_csc_kernel[(f_dim, ceil_div(n_words, block_w))](
        h, w2t, cmask, y, s_len, f_dim, d_out,
        BLOCK_D=block_d, n_words=n_words,
        stride_hm=h.stride(0), stride_w2tf=w2t.stride(0), stride_ym=y.stride(0),
        BLOCK_W=block_w, num_warps=nw,
    )
    return y


# ---------------------------------------------------------------------------
# Wall 2 — A1/A2/A3: BlockSkip + FP8 Causal FlashAttention-2 Forward/Backward
# ---------------------------------------------------------------------------

@triton.jit
def _blockskip_fa_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
    lse_ptr,
    row_m_scratch_ptr,
    row_mask_ptr,
    col_mask_ptr,
    T,
    n_qb,
    n_kb,
    n_kw,
    n_qw,
    stride_bh_q,
    stride_t_q,
    stride_bh_l,
    stride_rm_bh,
    stride_rm_t,
    stride_mask_bh,
    sm_scale_log2,
    log_tau,
    RECORD_MASK: tl.constexpr,
    FORCE_DIAG: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    DH: tl.constexpr,
):
    """Causal FlashAttention-2 forward that emits exact (qb, kb) bitmasks (zero O(T^2)!).

    Records row_m[t, kb] = max_{j in kb} S_{t, j} (tiny [B*H, T, T/BN] buffer), then
    at the end of qb once final LSE is exact, emits BOTH row_mask[bh, qb, kw] and
    atomic-OR col_mask[bh, kb, qw] (zero separate transpose kernel!).
    """
    qb = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = qb * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, DH)
    mask_m = offs_m < T

    q_base = q_ptr + bh * stride_bh_q
    k_base = k_ptr + bh * stride_bh_q
    v_base = v_ptr + bh * stride_bh_q

    q = tl.load(q_base + offs_m[:, None] * stride_t_q + offs_d[None, :], mask=mask_m[:, None], other=0.0)
    m_i = tl.full((BM,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, DH), dtype=tl.float32)

    q_end_pos = tl.minimum((qb + 1) * BM, T)
    kb_end = (q_end_pos + BN - 1) // BN

    for kb in range(0, kb_end):
        offs_n = kb * BN + tl.arange(0, BN)
        mask_n = offs_n < T
        k = tl.load(k_base + offs_n[:, None] * stride_t_q + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale_log2
        causal = offs_n[None, :] <= offs_m[:, None]
        qk = tl.where(causal & mask_m[:, None] & mask_n[None, :], qk, -float("inf"))

        m_ij = tl.max(qk, axis=1)
        if RECORD_MASK:
            tl.store(
                row_m_scratch_ptr + bh * stride_rm_bh + offs_m * stride_rm_t + kb,
                m_ij,
                mask=mask_m,
            )
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        v = tl.load(v_base + offs_n[:, None] * stride_t_q + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        acc += tl.dot(p.to(v.dtype), v)
        m_i = m_new

    inv_l = 1.0 / tl.maximum(l_i, 1e-30)
    out = acc * inv_l[:, None]
    lse_log2 = m_i + tl.math.log2(tl.maximum(l_i, 1e-30))
    tl.store(out_ptr + bh * stride_bh_q + offs_m[:, None] * stride_t_q + offs_d[None, :], out.to(q.dtype), mask=mask_m[:, None])
    tl.store(lse_ptr + bh * stride_bh_l + offs_m, lse_log2, mask=mask_m)

    if RECORD_MASK:
        # Finalize exact row_mask and atomic-OR col_mask for all causal tiles kb < kb_end
        q_start_pos = qb * BM
        one_u32 = tl.full((), 1, dtype=tl.uint32)
        q_bit = one_u32 << (qb & 31).to(tl.uint32)
        for kw in range(0, n_kw):
            word = tl.zeros((), dtype=tl.uint32)
            for b_i in range(32):
                kb = kw * 32 + b_i
                if kb < kb_end:
                    rm_ij = tl.load(
                        row_m_scratch_ptr + bh * stride_rm_bh + offs_m * stride_rm_t + kb,
                        mask=mask_m,
                        other=-float("inf"),
                    )
                    max_log2_p = tl.max(rm_ij - lse_log2, axis=0)
                    is_diag = ((kb + 1) * BN > q_start_pos) & (kb * BN < q_end_pos)
                    active = (max_log2_p > log_tau) | (is_diag & (FORCE_DIAG != 0))
                    if active:
                        word = word | (one_u32 << b_i)
                        tl.atomic_or(
                            col_mask_ptr + bh * n_kb * n_qw + kb * n_qw + (qb >> 5),
                            q_bit,
                            sem="relaxed",
                        )
            tl.store(row_mask_ptr + bh * stride_mask_bh + qb * n_kw + kw, word)


@triton.jit
def _attn_bwd_preprocess_delta_kernel(
    out_ptr,
    do_ptr,
    delta_ptr,
    T,
    stride_bh_q,
    stride_t_q,
    stride_bh_l,
    BM: tl.constexpr,
    DH: tl.constexpr,
):
    """Precompute D[bh, i] = sum_d O[bh, i, d] * dO[bh, i, d] in FP32."""
    qb = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = qb * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, DH)
    mask_m = offs_m < T
    o = tl.load(out_ptr + bh * stride_bh_q + offs_m[:, None] * stride_t_q + offs_d[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
    do = tl.load(do_ptr + bh * stride_bh_q + offs_m[:, None] * stride_t_q + offs_d[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
    d = tl.sum(o * do, axis=1)
    tl.store(delta_ptr + bh * stride_bh_l + offs_m, d, mask=mask_m)


@triton.jit
def _sub1x_fa_bwd_tile_step(
    q_t, k_t, v_t, do_t, lse_t, d_t, causal, valid_mask,
    sm_scale_log2, sm_scale,
    USE_FP8: tl.constexpr,
    FP8_GRAD_E5M2: tl.constexpr,
    USE_FP8_QK: tl.constexpr = False,
    USE_FP8_DP: tl.constexpr = False,
):
    """Shared tile math for dV/dK/dQ in BF16 or sink-safe Blackwell FP8 MMA.

    Default (USE_FP8=True, USE_FP8_QK=False, USE_FP8_DP=False): keeps QK^T recompute
    AND dP = dO @ V^T in BF16/FP32 to eliminate BOTH (1) exponential LSE drift
    (cos dQ 0.009 -> 0.882) AND (2) attention-sink cancellation in dP - D_i
    (cos dQ 0.882 -> 0.993, dK=0.9995, dV=0.9995!), while running dV, dK, and dQ
    (3 of 5 backward GEMMs) in scaled FP8 Tensor Cores.
    """
    grad_fp8_ty = tl.float8e5 if FP8_GRAD_E5M2 else tl.float8e4nv
    grad_fmax: tl.constexpr = 57344.0 if FP8_GRAD_E5M2 else 448.0
    if USE_FP8:
        sq = tl.maximum(tl.max(tl.abs(q_t)), 1e-12) * (1.0 / 448.0)
        sk = tl.maximum(tl.max(tl.abs(k_t)), 1e-12) * (1.0 / 448.0)
        sdo = tl.maximum(tl.max(tl.abs(do_t)), 1e-12) * (1.0 / grad_fmax)
        q8 = (q_t / sq).to(tl.float8e4nv)
        k8 = (k_t / sk).to(tl.float8e4nv)
        do8 = (do_t / sdo).to(grad_fp8_ty)
        if USE_FP8_QK:
            qk = tl.dot(q8, tl.trans(k8)).to(tl.float32) * (sq * sk * sm_scale_log2)
        else:
            qk = tl.dot(q_t, tl.trans(k_t)).to(tl.float32) * sm_scale_log2
        qk = tl.where(causal & valid_mask, qk, -float("inf"))
        p = tl.math.exp2(qk - lse_t[:, None])
        p = tl.where(causal & valid_mask, p, 0.0)
        # P in [0, 1] -> scale by 256.0 to use full e4m3fn mantissa/exponent range!
        p8 = (p * 256.0).to(tl.float8e4nv)
        dv_inc = tl.dot(tl.trans(p8), do8).to(tl.float32) * (sdo * (1.0 / 256.0))
        if USE_FP8_DP:
            sv = tl.maximum(tl.max(tl.abs(v_t)), 1e-12) * (1.0 / 448.0)
            v8 = (v_t / sv).to(tl.float8e4nv)
            dp = tl.dot(do8, tl.trans(v8)).to(tl.float32) * (sdo * sv)
        else:
            dp = tl.dot(do_t, tl.trans(v_t)).to(tl.float32)
        ds = p * (dp - d_t[:, None])
        sds = tl.maximum(tl.max(tl.abs(ds)), 1e-12) * (1.0 / grad_fmax)
        ds8 = (ds / sds).to(grad_fp8_ty)
        dk_inc = tl.dot(tl.trans(ds8), q8).to(tl.float32) * (sds * sq * sm_scale)
        dq_inc = tl.dot(ds8, k8).to(tl.float32) * (sds * sk * sm_scale)
        return dq_inc, dk_inc, dv_inc
    qk = tl.dot(q_t, tl.trans(k_t)).to(tl.float32) * sm_scale_log2
    qk = tl.where(causal & valid_mask, qk, -float("inf"))
    p = tl.math.exp2(qk - lse_t[:, None])
    p = tl.where(causal & valid_mask, p, 0.0)
    dv_inc = tl.dot(tl.trans(p.to(do_t.dtype)), do_t).to(tl.float32)
    dp = tl.dot(do_t, tl.trans(v_t)).to(tl.float32)
    ds = (p * (dp - d_t[:, None])).to(q_t.dtype)
    dk_inc = tl.dot(tl.trans(ds), q_t).to(tl.float32) * sm_scale
    dq_inc = tl.dot(ds, k_t).to(tl.float32) * sm_scale
    return dq_inc, dk_inc, dv_inc


@triton.jit
def _sub1x_fa_bwd_dkdv_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    do_ptr,
    lse_ptr,
    delta_ptr,
    col_mask_ptr,
    dk_ptr,
    dv_ptr,
    T,
    n_qb,
    n_kb,
    n_qw,
    stride_bh_q,
    stride_t_q,
    stride_bh_l,
    sm_scale_log2,
    sm_scale,
    USE_BLOCK_SKIP: tl.constexpr,
    USE_FP8: tl.constexpr,
    FP8_GRAD_E5M2: tl.constexpr,
    USE_FP8_QK: tl.constexpr,
    USE_FP8_DP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    DH: tl.constexpr,
):
    """Sub-1x FlashAttention-2 dK/dV backward (BlockSkip and/or Blackwell FP8 MMA, zero atomics!)."""
    kb = tl.program_id(0)
    bh = tl.program_id(1)
    offs_n = kb * BN + tl.arange(0, BN)
    offs_d = tl.arange(0, DH)
    mask_n = offs_n < T

    k_t = tl.load(k_ptr + bh * stride_bh_q + offs_n[:, None] * stride_t_q + offs_d[None, :], mask=mask_n[:, None], other=0.0)
    v_t = tl.load(v_ptr + bh * stride_bh_q + offs_n[:, None] * stride_t_q + offs_d[None, :], mask=mask_n[:, None], other=0.0)
    dk_acc = tl.zeros((BN, DH), dtype=tl.float32)
    dv_acc = tl.zeros((BN, DH), dtype=tl.float32)

    if USE_BLOCK_SKIP:
        cm_base = col_mask_ptr + bh * n_kb * n_qw + kb * n_qw
        for qw in range(0, n_qw):
            bits = tl.load(cm_base + qw).to(tl.int32)
            while bits != 0:
                bit_idx = tl.extra.cuda.libdevice.ffs(bits) - 1
                qb = qw * 32 + bit_idx
                offs_m = qb * BM + tl.arange(0, BM)
                mask_m = offs_m < T
                q_t = tl.load(q_ptr + bh * stride_bh_q + offs_m[:, None] * stride_t_q + offs_d[None, :], mask=mask_m[:, None], other=0.0)
                do_t = tl.load(do_ptr + bh * stride_bh_q + offs_m[:, None] * stride_t_q + offs_d[None, :], mask=mask_m[:, None], other=0.0)
                lse_t = tl.load(lse_ptr + bh * stride_bh_l + offs_m, mask=mask_m, other=0.0).to(tl.float32)
                d_t = tl.load(delta_ptr + bh * stride_bh_l + offs_m, mask=mask_m, other=0.0).to(tl.float32)
                causal = offs_n[None, :] <= offs_m[:, None]
                _, dk_inc, dv_inc = _sub1x_fa_bwd_tile_step(
                    q_t, k_t, v_t, do_t, lse_t, d_t, causal, mask_m[:, None] & mask_n[None, :],
                    sm_scale_log2, sm_scale, USE_FP8=USE_FP8, FP8_GRAD_E5M2=FP8_GRAD_E5M2,
                    USE_FP8_QK=USE_FP8_QK, USE_FP8_DP=USE_FP8_DP,
                )
                dk_acc += dk_inc
                dv_acc += dv_inc
                bits = bits & (bits - 1)
    else:
        qb_start = (kb * BN) // BM
        for qb in range(qb_start, n_qb):
            offs_m = qb * BM + tl.arange(0, BM)
            mask_m = offs_m < T
            q_t = tl.load(q_ptr + bh * stride_bh_q + offs_m[:, None] * stride_t_q + offs_d[None, :], mask=mask_m[:, None], other=0.0)
            do_t = tl.load(do_ptr + bh * stride_bh_q + offs_m[:, None] * stride_t_q + offs_d[None, :], mask=mask_m[:, None], other=0.0)
            lse_t = tl.load(lse_ptr + bh * stride_bh_l + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            d_t = tl.load(delta_ptr + bh * stride_bh_l + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            causal = offs_n[None, :] <= offs_m[:, None]
            _, dk_inc, dv_inc = _sub1x_fa_bwd_tile_step(
                q_t, k_t, v_t, do_t, lse_t, d_t, causal, mask_m[:, None] & mask_n[None, :],
                sm_scale_log2, sm_scale, USE_FP8=USE_FP8, FP8_GRAD_E5M2=FP8_GRAD_E5M2,
                USE_FP8_QK=USE_FP8_QK, USE_FP8_DP=USE_FP8_DP,
            )
            dk_acc += dk_inc
            dv_acc += dv_inc

    tl.store(dk_ptr + bh * stride_bh_q + offs_n[:, None] * stride_t_q + offs_d[None, :], dk_acc.to(k_t.dtype), mask=mask_n[:, None])
    tl.store(dv_ptr + bh * stride_bh_q + offs_n[:, None] * stride_t_q + offs_d[None, :], dv_acc.to(v_t.dtype), mask=mask_n[:, None])


@triton.jit
def _sub1x_fa_bwd_dq_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    do_ptr,
    lse_ptr,
    delta_ptr,
    row_mask_ptr,
    dq_ptr,
    T,
    n_qb,
    n_kw,
    stride_bh_q,
    stride_t_q,
    stride_bh_l,
    sm_scale_log2,
    sm_scale,
    USE_BLOCK_SKIP: tl.constexpr,
    USE_FP8: tl.constexpr,
    FP8_GRAD_E5M2: tl.constexpr,
    USE_FP8_QK: tl.constexpr,
    USE_FP8_DP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    DH: tl.constexpr,
):
    """Sub-1x FlashAttention-2 dQ backward (BlockSkip and/or Blackwell FP8 MMA, zero atomics!)."""
    qb = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = qb * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, DH)
    mask_m = offs_m < T

    q_t = tl.load(q_ptr + bh * stride_bh_q + offs_m[:, None] * stride_t_q + offs_d[None, :], mask=mask_m[:, None], other=0.0)
    do_t = tl.load(do_ptr + bh * stride_bh_q + offs_m[:, None] * stride_t_q + offs_d[None, :], mask=mask_m[:, None], other=0.0)
    lse_t = tl.load(lse_ptr + bh * stride_bh_l + offs_m, mask=mask_m, other=0.0).to(tl.float32)
    d_t = tl.load(delta_ptr + bh * stride_bh_l + offs_m, mask=mask_m, other=0.0).to(tl.float32)
    dq_acc = tl.zeros((BM, DH), dtype=tl.float32)

    if USE_BLOCK_SKIP:
        rm_base = row_mask_ptr + bh * n_qb * n_kw + qb * n_kw
        for kw in range(0, n_kw):
            bits = tl.load(rm_base + kw).to(tl.int32)
            while bits != 0:
                bit_idx = tl.extra.cuda.libdevice.ffs(bits) - 1
                kb = kw * 32 + bit_idx
                offs_n = kb * BN + tl.arange(0, BN)
                mask_n = offs_n < T
                k_t = tl.load(k_ptr + bh * stride_bh_q + offs_n[:, None] * stride_t_q + offs_d[None, :], mask=mask_n[:, None], other=0.0)
                v_t = tl.load(v_ptr + bh * stride_bh_q + offs_n[:, None] * stride_t_q + offs_d[None, :], mask=mask_n[:, None], other=0.0)
                causal = offs_n[None, :] <= offs_m[:, None]
                dq_inc, _, _ = _sub1x_fa_bwd_tile_step(
                    q_t, k_t, v_t, do_t, lse_t, d_t, causal, mask_m[:, None] & mask_n[None, :],
                    sm_scale_log2, sm_scale, USE_FP8=USE_FP8, FP8_GRAD_E5M2=FP8_GRAD_E5M2,
                    USE_FP8_QK=USE_FP8_QK, USE_FP8_DP=USE_FP8_DP,
                )
                dq_acc += dq_inc
                bits = bits & (bits - 1)
    else:
        q_end_pos = tl.minimum((qb + 1) * BM, T)
        kb_end = (q_end_pos + BN - 1) // BN
        for kb in range(0, kb_end):
            offs_n = kb * BN + tl.arange(0, BN)
            mask_n = offs_n < T
            k_t = tl.load(k_ptr + bh * stride_bh_q + offs_n[:, None] * stride_t_q + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            v_t = tl.load(v_ptr + bh * stride_bh_q + offs_n[:, None] * stride_t_q + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            causal = offs_n[None, :] <= offs_m[:, None]
            dq_inc, _, _ = _sub1x_fa_bwd_tile_step(
                q_t, k_t, v_t, do_t, lse_t, d_t, causal, mask_m[:, None] & mask_n[None, :],
                sm_scale_log2, sm_scale, USE_FP8=USE_FP8, FP8_GRAD_E5M2=FP8_GRAD_E5M2,
                USE_FP8_QK=USE_FP8_QK, USE_FP8_DP=USE_FP8_DP,
            )
            dq_acc += dq_inc

    tl.store(dq_ptr + bh * stride_bh_q + offs_m[:, None] * stride_t_q + offs_d[None, :], dq_acc.to(q_t.dtype), mask=mask_m[:, None])


def blockskip_fa_fwd(
    q: Any,
    k: Any,
    v: Any,
    tau: float = 1e-3,
    record_mask: bool = True,
    force_diag: bool = True,
    bm: int = 64,
    bn: int = 32,
) -> tuple[Any, Any, Any | None, Any | None]:
    """Run causal FlashAttention-2 forward returning (out, lse_log2, row_mask, col_mask)."""
    _require_gpu_stack()
    bsz, n_h, t_len, dh = q.shape
    bh = bsz * n_h
    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    out = torch.empty_like(q_c)
    lse = torch.empty((bsz, n_h, t_len), device=q.device, dtype=torch.float32)
    n_qb = ceil_div(t_len, bm)
    n_kb = ceil_div(t_len, bn)
    n_kw = ceil_div(n_kb, 32)
    n_qw = ceil_div(n_qb, 32)
    if record_mask:
        rm_scratch = torch.empty((bh, t_len, n_kb), device=q.device, dtype=torch.float32)
        row_mask = torch.empty((bsz, n_h, n_qb, n_kw), device=q.device, dtype=torch.uint32)
        col_mask = torch.zeros((bsz, n_h, n_kb, n_qw), device=q.device, dtype=torch.uint32)
    else:
        rm_scratch = lse
        row_mask = None
        col_mask = None
    sm_scale_log2 = (1.0 / math.sqrt(float(dh))) * LOG2_E
    log_tau = math.log2(max(tau, 1e-30))
    _blockskip_fa_fwd_kernel[(n_qb, bh)](
        q_c, k_c, v_c, out, lse, rm_scratch,
        (row_mask if row_mask is not None else lse),
        (col_mask if col_mask is not None else lse),
        t_len, n_qb, n_kb, n_kw, n_qw,
        t_len * dh, dh, t_len,
        t_len * n_kb, n_kb, n_qb * n_kw,
        sm_scale_log2, log_tau,
        RECORD_MASK=record_mask, FORCE_DIAG=force_diag,
        BM=bm, BN=bn, DH=dh, num_warps=4,
    )
    return out, lse, row_mask, col_mask


def sub1x_fa_bwd(
    q: Any,
    k: Any,
    v: Any,
    out: Any,
    lse_log2: Any,
    do: Any,
    row_mask: Any | None = None,
    col_mask: Any | None = None,
    use_block_skip: bool = True,
    use_fp8: bool = False,
    fp8_grad_e5m2: bool = False,
    use_fp8_qk: bool = False,
    use_fp8_dp: bool = False,
    compute_dkdv: bool = True,
    bm: int = 64,
    bn: int = 32,
) -> tuple[Any, Any | None, Any | None]:
    """Run unified A1 (BlockSkip) / A2 (FP8) / A3 (BlockSkip+FP8) FlashAttn-2 backward."""
    _require_gpu_stack()
    bsz, n_h, t_len, dh = q.shape
    bh = bsz * n_h
    n_qb = ceil_div(t_len, bm)
    n_kb = ceil_div(t_len, bn)
    n_kw = ceil_div(n_kb, 32)
    n_qw = ceil_div(n_qb, 32)
    sm_scale = 1.0 / math.sqrt(float(dh))
    sm_scale_log2 = sm_scale * LOG2_E

    delta = torch.empty((bsz, n_h, t_len), device=q.device, dtype=torch.float32)
    _attn_bwd_preprocess_delta_kernel[(n_qb, bh)](
        out, do, delta, t_len, t_len * dh, dh, t_len, BM=bm, DH=dh, num_warps=4,
    )
    skip = use_block_skip and (row_mask is not None) and (col_mask is not None)
    dq = torch.empty_like(q)
    _sub1x_fa_bwd_dq_kernel[(n_qb, bh)](
        q, k, v, do, lse_log2, delta, (row_mask if skip else delta), dq,
        t_len, n_qb, n_kw, t_len * dh, dh, t_len, sm_scale_log2, sm_scale,
        USE_BLOCK_SKIP=skip, USE_FP8=use_fp8, FP8_GRAD_E5M2=fp8_grad_e5m2,
        USE_FP8_QK=use_fp8_qk, USE_FP8_DP=use_fp8_dp, BM=bm, BN=bn, DH=dh, num_warps=4,
    )
    if not compute_dkdv:
        return dq, None, None
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    _sub1x_fa_bwd_dkdv_kernel[(n_kb, bh)](
        q, k, v, do, lse_log2, delta, (col_mask if skip else delta), dk, dv,
        t_len, n_qb, n_kb, n_qw, t_len * dh, dh, t_len, sm_scale_log2, sm_scale,
        USE_BLOCK_SKIP=skip, USE_FP8=use_fp8, FP8_GRAD_E5M2=fp8_grad_e5m2,
        USE_FP8_QK=use_fp8_qk, USE_FP8_DP=use_fp8_dp, BM=bm, BN=bn, DH=dh, num_warps=4,
    )
    return dq, dk, dv


# ---------------------------------------------------------------------------
# A3b: Exact Zero-Skipping ReLU^2 Causal Attention (Zero Exp / Zero LSE / Zero D_i!)
# ---------------------------------------------------------------------------

@triton.jit
def _relu2_causal_attn_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
    row_mask_ptr,
    col_mask_ptr,
    T,
    n_qb,
    n_kb,
    n_kw,
    n_qw,
    stride_bh_q,
    stride_t_q,
    stride_mask_bh,
    sm_scale,
    bias,
    RECORD_MASK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    DH: tl.constexpr,
):
    """Exact ReLU^2 causal attention fwd: P_ij = relu(s*(q_i.k_j)+b)^2 / (i+1)."""
    qb = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = qb * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, DH)
    mask_m = offs_m < T
    inv_c = 1.0 / (offs_m.to(tl.float32) + 1.0)
    q_t = tl.load(q_ptr + bh * stride_bh_q + offs_m[:, None] * stride_t_q + offs_d[None, :], mask=mask_m[:, None], other=0.0)
    acc = tl.zeros((BM, DH), dtype=tl.float32)
    q_end_pos = tl.minimum((qb + 1) * BM, T)
    kb_end = (q_end_pos + BN - 1) // BN

    one_u32 = tl.full((), 1, dtype=tl.uint32)
    q_bit = one_u32 << (qb & 31).to(tl.uint32)
    for kw in range(0, n_kw):
        word = tl.zeros((), dtype=tl.uint32)
        for b_i in range(32):
            kb = kw * 32 + b_i
            if kb < kb_end:
                offs_n = kb * BN + tl.arange(0, BN)
                mask_n = offs_n < T
                k_t = tl.load(k_ptr + bh * stride_bh_q + offs_n[:, None] * stride_t_q + offs_d[None, :], mask=mask_n[:, None], other=0.0)
                s = tl.dot(q_t, tl.trans(k_t)).to(tl.float32) * sm_scale + bias
                causal = offs_n[None, :] <= offs_m[:, None]
                r = tl.where(causal & mask_m[:, None] & mask_n[None, :], tl.maximum(s, 0.0), 0.0)
                if tl.max(r) > 0.0:
                    p = (r * r) * inv_c[:, None]
                    v_t = tl.load(v_ptr + bh * stride_bh_q + offs_n[:, None] * stride_t_q + offs_d[None, :], mask=mask_n[:, None], other=0.0)
                    acc += tl.dot(p.to(v_t.dtype), v_t)
                    if RECORD_MASK:
                        word = word | (one_u32 << b_i)
                        tl.atomic_or(
                            col_mask_ptr + bh * n_kb * n_qw + kb * n_qw + (qb >> 5),
                            q_bit,
                            sem="relaxed",
                        )
        if RECORD_MASK:
            tl.store(row_mask_ptr + bh * stride_mask_bh + qb * n_kw + kw, word)

    tl.store(out_ptr + bh * stride_bh_q + offs_m[:, None] * stride_t_q + offs_d[None, :], acc.to(q_t.dtype), mask=mask_m[:, None])


@triton.jit
def _relu2_causal_attn_bwd_dq_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    do_ptr,
    row_mask_ptr,
    dq_ptr,
    T,
    n_qb,
    n_kw,
    stride_bh_q,
    stride_t_q,
    sm_scale,
    bias,
    BM: tl.constexpr,
    BN: tl.constexpr,
    DH: tl.constexpr,
):
    """Exact zero-skipping ReLU^2 causal attention dQ backward (no exp/lse/delta!)."""
    qb = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = qb * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, DH)
    mask_m = offs_m < T
    inv_c = 1.0 / (offs_m.to(tl.float32) + 1.0)
    q_t = tl.load(q_ptr + bh * stride_bh_q + offs_m[:, None] * stride_t_q + offs_d[None, :], mask=mask_m[:, None], other=0.0)
    do_t = tl.load(do_ptr + bh * stride_bh_q + offs_m[:, None] * stride_t_q + offs_d[None, :], mask=mask_m[:, None], other=0.0)
    dq_acc = tl.zeros((BM, DH), dtype=tl.float32)
    rm_base = row_mask_ptr + bh * n_qb * n_kw + qb * n_kw
    for kw in range(0, n_kw):
        bits = tl.load(rm_base + kw).to(tl.int32)
        while bits != 0:
            bit_idx = tl.extra.cuda.libdevice.ffs(bits) - 1
            kb = kw * 32 + bit_idx
            offs_n = kb * BN + tl.arange(0, BN)
            mask_n = offs_n < T
            k_t = tl.load(k_ptr + bh * stride_bh_q + offs_n[:, None] * stride_t_q + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            v_t = tl.load(v_ptr + bh * stride_bh_q + offs_n[:, None] * stride_t_q + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            s = tl.dot(q_t, tl.trans(k_t)).to(tl.float32) * sm_scale + bias
            causal = offs_n[None, :] <= offs_m[:, None]
            r = tl.where(causal & mask_m[:, None] & mask_n[None, :], tl.maximum(s, 0.0), 0.0)
            dp = tl.dot(do_t, tl.trans(v_t)).to(tl.float32)
            ds = ((2.0 * r * inv_c[:, None]) * dp).to(q_t.dtype)
            dq_acc += tl.dot(ds, k_t).to(tl.float32) * sm_scale
            bits = bits & (bits - 1)
    tl.store(dq_ptr + bh * stride_bh_q + offs_m[:, None] * stride_t_q + offs_d[None, :], dq_acc.to(q_t.dtype), mask=mask_m[:, None])


@triton.jit
def _relu2_causal_attn_bwd_dkdv_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    do_ptr,
    col_mask_ptr,
    dk_ptr,
    dv_ptr,
    T,
    n_kb,
    n_qw,
    stride_bh_q,
    stride_t_q,
    sm_scale,
    bias,
    BM: tl.constexpr,
    BN: tl.constexpr,
    DH: tl.constexpr,
):
    """Exact zero-skipping ReLU^2 causal attention dK/dV backward (no exp/lse/delta!)."""
    kb = tl.program_id(0)
    bh = tl.program_id(1)
    offs_n = kb * BN + tl.arange(0, BN)
    offs_d = tl.arange(0, DH)
    mask_n = offs_n < T
    k_t = tl.load(k_ptr + bh * stride_bh_q + offs_n[:, None] * stride_t_q + offs_d[None, :], mask=mask_n[:, None], other=0.0)
    v_t = tl.load(v_ptr + bh * stride_bh_q + offs_n[:, None] * stride_t_q + offs_d[None, :], mask=mask_n[:, None], other=0.0)
    dk_acc = tl.zeros((BN, DH), dtype=tl.float32)
    dv_acc = tl.zeros((BN, DH), dtype=tl.float32)
    cm_base = col_mask_ptr + bh * n_kb * n_qw + kb * n_qw
    for qw in range(0, n_qw):
        bits = tl.load(cm_base + qw).to(tl.int32)
        while bits != 0:
            bit_idx = tl.extra.cuda.libdevice.ffs(bits) - 1
            qb = qw * 32 + bit_idx
            offs_m = qb * BM + tl.arange(0, BM)
            mask_m = offs_m < T
            inv_c = 1.0 / (offs_m.to(tl.float32) + 1.0)
            q_t = tl.load(q_ptr + bh * stride_bh_q + offs_m[:, None] * stride_t_q + offs_d[None, :], mask=mask_m[:, None], other=0.0)
            do_t = tl.load(do_ptr + bh * stride_bh_q + offs_m[:, None] * stride_t_q + offs_d[None, :], mask=mask_m[:, None], other=0.0)
            s = tl.dot(q_t, tl.trans(k_t)).to(tl.float32) * sm_scale + bias
            causal = offs_n[None, :] <= offs_m[:, None]
            r = tl.where(causal & mask_m[:, None] & mask_n[None, :], tl.maximum(s, 0.0), 0.0)
            p = ((r * r) * inv_c[:, None]).to(do_t.dtype)
            dv_acc += tl.dot(tl.trans(p), do_t).to(tl.float32)
            dp = tl.dot(do_t, tl.trans(v_t)).to(tl.float32)
            ds = ((2.0 * r * inv_c[:, None]) * dp).to(q_t.dtype)
            dk_acc += tl.dot(tl.trans(ds), q_t).to(tl.float32) * sm_scale
            bits = bits & (bits - 1)
    tl.store(dk_ptr + bh * stride_bh_q + offs_n[:, None] * stride_t_q + offs_d[None, :], dk_acc.to(k_t.dtype), mask=mask_n[:, None])
    tl.store(dv_ptr + bh * stride_bh_q + offs_n[:, None] * stride_t_q + offs_d[None, :], dv_acc.to(v_t.dtype), mask=mask_n[:, None])


def relu2_fwd_w2_csr_nvfp4(
    h: Any,
    w2t_q_u8: Any,
    w2t_s_u8: Any,
    gscale_w: Any,
    rmask: Any,
    d_out: int,
    num_warps: int = 2,
) -> Any:
    """CSR zero-skipping W2 forward reading flat packed NVFP4 W2^T (3.5x less HBM read!)."""
    _require_gpu_stack()
    s_len, f_dim = h.shape
    y = torch.empty((s_len, d_out), device=h.device, dtype=h.dtype)
    block_d = triton.next_power_of_2(d_out)
    nw = 2 if block_d <= 512 else max(num_warps, 4)
    _relu2_fwd_w2_csr_nvfp4_kernel[(s_len,)](
        h, w2t_q_u8, w2t_s_u8, gscale_w, rmask, y,
        s_len, f_dim, d_out, BLOCK_D=block_d, n_words=f_dim // 32,
        stride_hm=h.stride(0), stride_ym=y.stride(0), num_warps=nw,
    )
    return y


def relu2_causal_attn_fwd(
    q: Any,
    k: Any,
    v: Any,
    bias: float = 0.0,
    record_mask: bool = True,
    bm: int = 64,
    bn: int = 32,
) -> tuple[Any, Any | None, Any | None]:
    """Exact ReLU^2 causal attention forward returning (out, row_mask, col_mask)."""
    _require_gpu_stack()
    bsz, n_h, t_len, dh = q.shape
    bh = bsz * n_h
    q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()
    out = torch.empty_like(q_c)
    n_qb = ceil_div(t_len, bm)
    n_kb = ceil_div(t_len, bn)
    n_kw = ceil_div(n_kb, 32)
    n_qw = ceil_div(n_qb, 32)
    if record_mask:
        row_mask = torch.empty((bsz, n_h, n_qb, n_kw), device=q.device, dtype=torch.uint32)
        col_mask = torch.zeros((bsz, n_h, n_kb, n_qw), device=q.device, dtype=torch.uint32)
    else:
        row_mask = None
        col_mask = None
    sm_scale = 1.0 / math.sqrt(float(dh))
    _relu2_causal_attn_fwd_kernel[(n_qb, bh)](
        q_c, k_c, v_c, out,
        (row_mask if row_mask is not None else out),
        (col_mask if col_mask is not None else out),
        t_len, n_qb, n_kb, n_kw, n_qw,
        t_len * dh, dh, n_qb * n_kw, sm_scale, float(bias),
        RECORD_MASK=record_mask, BM=bm, BN=bn, DH=dh, num_warps=4,
    )
    return out, row_mask, col_mask


def relu2_causal_attn_bwd(
    q: Any,
    k: Any,
    v: Any,
    do: Any,
    row_mask: Any,
    col_mask: Any,
    bias: float = 0.0,
    bm: int = 64,
    bn: int = 32,
) -> tuple[Any, Any, Any]:
    """Exact zero-skipping ReLU^2 causal attention backward (zero exp/lse/delta!)."""
    _require_gpu_stack()
    bsz, n_h, t_len, dh = q.shape
    bh = bsz * n_h
    n_qb = ceil_div(t_len, bm)
    n_kb = ceil_div(t_len, bn)
    n_kw = ceil_div(n_kb, 32)
    n_qw = ceil_div(n_qb, 32)
    sm_scale = 1.0 / math.sqrt(float(dh))
    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    _relu2_causal_attn_bwd_dq_kernel[(n_qb, bh)](
        q, k, v, do, row_mask, dq, t_len, n_qb, n_kw,
        t_len * dh, dh, sm_scale, float(bias), BM=bm, BN=bn, DH=dh, num_warps=4,
    )
    _relu2_causal_attn_bwd_dkdv_kernel[(n_kb, bh)](
        q, k, v, do, col_mask, dk, dv, t_len, n_kb, n_qw,
        t_len * dh, dh, sm_scale, float(bias), BM=bm, BN=bn, DH=dh, num_warps=4,
    )
    return dq, dk, dv


# ---------------------------------------------------------------------------
# Phase 2 V2 Turbocharged Blackwell sm_120 Kernels (Real Hardware Winners!)
# ---------------------------------------------------------------------------

@triton.jit
def _quant_nvfp4_row_64_kernel(
    x_ptr, q_ptr, s_ptr, gscale_ptr,
    M, K, stride_xm, stride_xk, n_c_tiles,
    BM: tl.constexpr = 64,
    BK: tl.constexpr = 64,
):
    """Vectorized 64x64 NVFP4 (1x16 E2M1 + swizzled E4M3FN) row quantizer (replaces BM=8!)."""
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    n_kb_t: tl.constexpr = BK // 16
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = pid_k * BK + tl.arange(0, BK)
    mask_m = offs_m < M
    mask_k = offs_k < K
    inv_g = 1.0 / tl.maximum(tl.load(gscale_ptr).to(tl.float32), 1e-30)

    x = tl.load(
        x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
        mask=mask_m[:, None] & mask_k[None, :], other=0.0,
    ).to(tl.float32) * inv_g
    x0, x1 = tl.split(tl.reshape(x, (BM, n_kb_t, 8, 2)))
    amax = tl.max(tl.maximum(tl.abs(x0), tl.abs(x1)), axis=2)
    s_fp8 = tl.minimum(tl.maximum(amax, 1e-12) * (1.0 / 6.0), 448.0).to(tl.float8e4nv)
    inv_s = 1.0 / tl.maximum(s_fp8.to(tl.float32), 1e-12)
    packed = tl.reshape(
        _encode_e2m1_rtn(x0 * inv_s[:, :, None]) | (_encode_e2m1_rtn(x1 * inv_s[:, :, None]) << 4),
        (BM, BK // 2),
    )
    qk_offs = pid_k * (BK // 2) + tl.arange(0, BK // 2)
    tl.store(q_ptr + offs_m[:, None] * (K >> 1) + qk_offs[None, :], packed, mask=mask_m[:, None] & (qk_offs[None, :] < (K >> 1)))
    kb_offs = pid_k * n_kb_t + tl.arange(0, n_kb_t)
    tl.store(s_ptr + _swizzled_scale_offset(offs_m[:, None], kb_offs[None, :], n_c_tiles), s_fp8.to(tl.uint8, bitcast=True), mask=mask_m[:, None] & (kb_offs[None, :] < (K >> 4)))


def quant_nvfp4_row_64(x: Any, gscale: Any | None = None) -> tuple[Any, Any, Any]:
    """Fast 64x64 NVFP4 row-major quantization (no dynamic sync, constant act scale=1.0)."""
    _require_gpu_stack()
    m_rows, k_dim = x.shape
    assert k_dim % 32 == 0
    n_kb = k_dim // 16
    rr, cc = padded_scale_dims(m_rows, n_kb)
    if gscale is None:
        gscale = torch.ones((1,), device=x.device, dtype=torch.float32)
    q_u8 = torch.empty((m_rows, k_dim // 2), device=x.device, dtype=torch.uint8)
    s_u8 = (
        torch.empty((rr * cc,), device=x.device, dtype=torch.uint8)
        if (rr == m_rows and cc == n_kb)
        else torch.zeros((rr * cc,), device=x.device, dtype=torch.uint8)
    )
    bm = 64 if m_rows >= 64 else 32
    bk = 64 if (k_dim % 64 == 0) else 32
    _quant_nvfp4_row_64_kernel[(ceil_div(m_rows, bm), ceil_div(k_dim, bk))](
        x, q_u8, s_u8, gscale, m_rows, k_dim, x.stride(0), x.stride(1), cc // 4,
        BM=bm, BK=bk, num_warps=4,
    )
    return q_u8.view(torch.float4_e2m1fn_x2), s_u8.view(torch.float8_e4m3fn), gscale


@triton.jit
def _fa_bwd_dq_fast_kernel(
    q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr, row_mask_ptr, dq_ptr,
    T, n_qb, n_kb, n_kw, stride_bh_q, stride_t_q, stride_bh_l,
    sm_scale_log2, sm_scale, lse_to_log2_mul,
    SKIP_MODE: tl.constexpr,  # 0=dense, 1=bitmask, 2=swa_sink
    SWA_BLKS: tl.constexpr,
    USE_FP8: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    DH: tl.constexpr,
):
    """Atomic-free fast sm_120 FlashAttn-2 dQ bwd with fused ln->log2(LSE) & SWA+Sink."""
    qb = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = qb * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, DH)
    mask_m = offs_m < T

    q_t = tl.load(q_ptr + bh * stride_bh_q + offs_m[:, None] * stride_t_q + offs_d[None, :], mask=mask_m[:, None], other=0.0)
    do_t = tl.load(do_ptr + bh * stride_bh_q + offs_m[:, None] * stride_t_q + offs_d[None, :], mask=mask_m[:, None], other=0.0)
    lse_t = tl.load(lse_ptr + bh * stride_bh_l + offs_m, mask=mask_m, other=0.0).to(tl.float32) * lse_to_log2_mul
    d_t = tl.load(delta_ptr + bh * stride_bh_l + offs_m, mask=mask_m, other=0.0).to(tl.float32)
    dq_acc = tl.zeros((BM, DH), dtype=tl.float32)

    q_end_pos = tl.minimum((qb + 1) * BM, T)
    kb_end = (q_end_pos + BN - 1) // BN
    q_lo_kb = (qb * BM) // BN

    if SKIP_MODE == 1:
        rm_base = row_mask_ptr + bh * n_qb * n_kw + qb * n_kw
        for kw in range(0, n_kw):
            bits = tl.load(rm_base + kw).to(tl.int32)
            while bits != 0:
                bit_idx = tl.extra.cuda.libdevice.ffs(bits) - 1
                kb = kw * 32 + bit_idx
                offs_n = kb * BN + tl.arange(0, BN)
                mask_n = offs_n < T
                k_t = tl.load(k_ptr + bh * stride_bh_q + offs_n[:, None] * stride_t_q + offs_d[None, :], mask=mask_n[:, None], other=0.0)
                v_t = tl.load(v_ptr + bh * stride_bh_q + offs_n[:, None] * stride_t_q + offs_d[None, :], mask=mask_n[:, None], other=0.0)
                causal = offs_n[None, :] <= offs_m[:, None]
                qk = tl.dot(q_t, tl.trans(k_t)).to(tl.float32) * sm_scale_log2
                qk = tl.where(causal & mask_m[:, None] & mask_n[None, :], qk, -float("inf"))
                p = tl.math.exp2(qk - lse_t[:, None])
                dp = tl.dot(do_t, tl.trans(v_t)).to(tl.float32)
                ds = p * (dp - d_t[:, None])
                if USE_FP8:
                    sk = tl.maximum(tl.max(tl.abs(k_t)), 1e-12) * (1.0 / 448.0)
                    sds = tl.maximum(tl.max(tl.abs(ds)), 1e-12) * (1.0 / 448.0)
                    dq_acc += tl.dot((ds / sds).to(tl.float8e4nv), (k_t / sk).to(tl.float8e4nv)).to(tl.float32) * (sds * sk * sm_scale)
                else:
                    dq_acc += tl.dot(ds.to(q_t.dtype), k_t).to(tl.float32) * sm_scale
                bits = bits & (bits - 1)
    else:
        for kb in range(0, kb_end):
            run_tile = True
            if SKIP_MODE == 2:
                run_tile = (kb == 0) | (kb >= q_lo_kb - SWA_BLKS)
            if run_tile:
                offs_n = kb * BN + tl.arange(0, BN)
                mask_n = offs_n < T
                k_t = tl.load(k_ptr + bh * stride_bh_q + offs_n[:, None] * stride_t_q + offs_d[None, :], mask=mask_n[:, None], other=0.0)
                v_t = tl.load(v_ptr + bh * stride_bh_q + offs_n[:, None] * stride_t_q + offs_d[None, :], mask=mask_n[:, None], other=0.0)
                causal = offs_n[None, :] <= offs_m[:, None]
                qk = tl.dot(q_t, tl.trans(k_t)).to(tl.float32) * sm_scale_log2
                qk = tl.where(causal & mask_m[:, None] & mask_n[None, :], qk, -float("inf"))
                p = tl.math.exp2(qk - lse_t[:, None])
                dp = tl.dot(do_t, tl.trans(v_t)).to(tl.float32)
                ds = p * (dp - d_t[:, None])
                if USE_FP8:
                    sk = tl.maximum(tl.max(tl.abs(k_t)), 1e-12) * (1.0 / 448.0)
                    sds = tl.maximum(tl.max(tl.abs(ds)), 1e-12) * (1.0 / 448.0)
                    dq_acc += tl.dot((ds / sds).to(tl.float8e4nv), (k_t / sk).to(tl.float8e4nv)).to(tl.float32) * (sds * sk * sm_scale)
                else:
                    dq_acc += tl.dot(ds.to(q_t.dtype), k_t).to(tl.float32) * sm_scale

    tl.store(dq_ptr + bh * stride_bh_q + offs_m[:, None] * stride_t_q + offs_d[None, :], dq_acc.to(q_t.dtype), mask=mask_m[:, None])


@triton.jit
def _fa_bwd_dkdv_fast_kernel(
    q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr, col_mask_ptr, dk_ptr, dv_ptr,
    T, n_qb, n_kb, n_qw, stride_bh_q, stride_t_q, stride_bh_l,
    sm_scale_log2, sm_scale, lse_to_log2_mul,
    SKIP_MODE: tl.constexpr,
    SWA_BLKS: tl.constexpr,
    USE_FP8: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    DH: tl.constexpr,
):
    """Atomic-free fast sm_120 FlashAttn-2 dK/dV bwd with fused ln->log2(LSE) & SWA+Sink."""
    kb = tl.program_id(0)
    bh = tl.program_id(1)
    offs_n = kb * BN + tl.arange(0, BN)
    offs_d = tl.arange(0, DH)
    mask_n = offs_n < T

    k_t = tl.load(k_ptr + bh * stride_bh_q + offs_n[:, None] * stride_t_q + offs_d[None, :], mask=mask_n[:, None], other=0.0)
    v_t = tl.load(v_ptr + bh * stride_bh_q + offs_n[:, None] * stride_t_q + offs_d[None, :], mask=mask_n[:, None], other=0.0)
    dk_acc = tl.zeros((BN, DH), dtype=tl.float32)
    dv_acc = tl.zeros((BN, DH), dtype=tl.float32)

    if SKIP_MODE == 1:
        cm_base = col_mask_ptr + bh * n_kb * n_qw + kb * n_qw
        for qw in range(0, n_qw):
            bits = tl.load(cm_base + qw).to(tl.int32)
            while bits != 0:
                bit_idx = tl.extra.cuda.libdevice.ffs(bits) - 1
                qb = qw * 32 + bit_idx
                offs_m = qb * BM + tl.arange(0, BM)
                mask_m = offs_m < T
                q_t = tl.load(q_ptr + bh * stride_bh_q + offs_m[:, None] * stride_t_q + offs_d[None, :], mask=mask_m[:, None], other=0.0)
                do_t = tl.load(do_ptr + bh * stride_bh_q + offs_m[:, None] * stride_t_q + offs_d[None, :], mask=mask_m[:, None], other=0.0)
                lse_t = tl.load(lse_ptr + bh * stride_bh_l + offs_m, mask=mask_m, other=0.0).to(tl.float32) * lse_to_log2_mul
                d_t = tl.load(delta_ptr + bh * stride_bh_l + offs_m, mask=mask_m, other=0.0).to(tl.float32)
                causal = offs_n[None, :] <= offs_m[:, None]
                qk = tl.dot(q_t, tl.trans(k_t)).to(tl.float32) * sm_scale_log2
                qk = tl.where(causal & mask_m[:, None] & mask_n[None, :], qk, -float("inf"))
                p = tl.math.exp2(qk - lse_t[:, None])
                dp = tl.dot(do_t, tl.trans(v_t)).to(tl.float32)
                ds = p * (dp - d_t[:, None])
                if USE_FP8:
                    sq = tl.maximum(tl.max(tl.abs(q_t)), 1e-12) * (1.0 / 448.0)
                    sdo = tl.maximum(tl.max(tl.abs(do_t)), 1e-12) * (1.0 / 448.0)
                    sds = tl.maximum(tl.max(tl.abs(ds)), 1e-12) * (1.0 / 448.0)
                    dv_acc += tl.dot(tl.trans((p * 256.0).to(tl.float8e4nv)), (do_t / sdo).to(tl.float8e4nv)).to(tl.float32) * (sdo * (1.0 / 256.0))
                    dk_acc += tl.dot(tl.trans((ds / sds).to(tl.float8e4nv)), (q_t / sq).to(tl.float8e4nv)).to(tl.float32) * (sds * sq * sm_scale)
                else:
                    dv_acc += tl.dot(tl.trans(p.to(do_t.dtype)), do_t).to(tl.float32)
                    dk_acc += tl.dot(tl.trans(ds.to(q_t.dtype)), q_t).to(tl.float32) * sm_scale
                bits = bits & (bits - 1)
    else:
        qb_start = (kb * BN) // BM
        qb_stop = n_qb
        if SKIP_MODE == 2 and kb > 0:
            # Exact mirror of dQ predicate: kb >= (qb * BM) // BN - SWA_BLKS
            qb_stop = tl.minimum(n_qb, ((kb + SWA_BLKS + 1) * BN - 1) // BM + 1)
        for qb in range(qb_start, qb_stop):
            offs_m = qb * BM + tl.arange(0, BM)
            mask_m = offs_m < T
            q_t = tl.load(q_ptr + bh * stride_bh_q + offs_m[:, None] * stride_t_q + offs_d[None, :], mask=mask_m[:, None], other=0.0)
            do_t = tl.load(do_ptr + bh * stride_bh_q + offs_m[:, None] * stride_t_q + offs_d[None, :], mask=mask_m[:, None], other=0.0)
            lse_t = tl.load(lse_ptr + bh * stride_bh_l + offs_m, mask=mask_m, other=0.0).to(tl.float32) * lse_to_log2_mul
            d_t = tl.load(delta_ptr + bh * stride_bh_l + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            causal = offs_n[None, :] <= offs_m[:, None]
            qk = tl.dot(q_t, tl.trans(k_t)).to(tl.float32) * sm_scale_log2
            qk = tl.where(causal & mask_m[:, None] & mask_n[None, :], qk, -float("inf"))
            p = tl.math.exp2(qk - lse_t[:, None])
            dp = tl.dot(do_t, tl.trans(v_t)).to(tl.float32)
            ds = p * (dp - d_t[:, None])
            if USE_FP8:
                sq = tl.maximum(tl.max(tl.abs(q_t)), 1e-12) * (1.0 / 448.0)
                sdo = tl.maximum(tl.max(tl.abs(do_t)), 1e-12) * (1.0 / 448.0)
                sds = tl.maximum(tl.max(tl.abs(ds)), 1e-12) * (1.0 / 448.0)
                dv_acc += tl.dot(tl.trans((p * 256.0).to(tl.float8e4nv)), (do_t / sdo).to(tl.float8e4nv)).to(tl.float32) * (sdo * (1.0 / 256.0))
                dk_acc += tl.dot(tl.trans((ds / sds).to(tl.float8e4nv)), (q_t / sq).to(tl.float8e4nv)).to(tl.float32) * (sds * sq * sm_scale)
            else:
                dv_acc += tl.dot(tl.trans(p.to(do_t.dtype)), do_t).to(tl.float32)
                dk_acc += tl.dot(tl.trans(ds.to(q_t.dtype)), q_t).to(tl.float32) * sm_scale

    tl.store(dk_ptr + bh * stride_bh_q + offs_n[:, None] * stride_t_q + offs_d[None, :], dk_acc.to(k_t.dtype), mask=mask_n[:, None])
    tl.store(dv_ptr + bh * stride_bh_q + offs_n[:, None] * stride_t_q + offs_d[None, :], dv_acc.to(v_t.dtype), mask=mask_n[:, None])


def fa_bwd_fast(
    q: Any,
    k: Any,
    v: Any,
    out: Any,
    lse: Any,
    do: Any,
    lse_is_natural: bool = True,
    skip_mode: int = 0,
    swa_blks: int = 2,
    use_fp8: bool = False,
    bm: int = 64,
    bn: int = 32,
    row_mask: Any | None = None,
    col_mask: Any | None = None,
    num_warps: int = 4,
    num_stages: int = 2,
) -> tuple[Any, Any, Any]:
    """Fast sm_120 FlashAttn-2 backward paired directly with PyTorch SDPA_FLASH forward!"""
    _require_gpu_stack()
    bsz, n_h, t_len, dh = q.shape
    bh = bsz * n_h
    n_qb = ceil_div(t_len, bm)
    n_kb = ceil_div(t_len, bn)
    n_kw = ceil_div(n_kb, 32)
    n_qw = ceil_div(n_qb, 32)
    sm_scale = 1.0 / math.sqrt(float(dh))
    sm_scale_log2 = sm_scale * LOG2_E
    lse_mul = LOG2_E if lse_is_natural else 1.0

    delta = torch.empty((bsz, n_h, t_len), device=q.device, dtype=torch.float32)
    _attn_bwd_preprocess_delta_kernel[(n_qb, bh)](
        out, do, delta, t_len, t_len * dh, dh, t_len, BM=bm, DH=dh, num_warps=4,
    )
    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    _fa_bwd_dq_fast_kernel[(n_qb, bh)](
        q, k, v, do, lse, delta, (row_mask if row_mask is not None else delta), dq,
        t_len, n_qb, n_kb, n_kw, t_len * dh, dh, t_len, sm_scale_log2, sm_scale, lse_mul,
        SKIP_MODE=skip_mode, SWA_BLKS=swa_blks, USE_FP8=use_fp8,
        BM=bm, BN=bn, DH=dh, num_warps=num_warps, num_stages=num_stages,
    )
    _fa_bwd_dkdv_fast_kernel[(n_kb, bh)](
        q, k, v, do, lse, delta, (col_mask if col_mask is not None else delta), dk, dv,
        t_len, n_qb, n_kb, n_qw, t_len * dh, dh, t_len, sm_scale_log2, sm_scale, lse_mul,
        SKIP_MODE=skip_mode, SWA_BLKS=swa_blks, USE_FP8=use_fp8,
        BM=bm, BN=bn, DH=dh, num_warps=num_warps, num_stages=num_stages,
    )
    return dq, dk, dv


def relu2_fwd_w2_csr_cached(h: Any, w2t_c: Any, rmask: Any) -> Any:
    """Zero-copy CSR forward W2 using cached w2t_c (F, D) & nw=1 (beats MX8 & NV4 at D=1024!)."""
    _require_gpu_stack()
    s_len, f_dim = h.shape
    d_out = w2t_c.shape[1]
    y = torch.empty((s_len, d_out), device=h.device, dtype=h.dtype)
    block_d = triton.next_power_of_2(d_out)
    _relu2_fwd_w2_csr_kernel[(s_len,)](
        h, w2t_c, rmask, y, s_len, f_dim, d_out,
        BLOCK_D=block_d, n_words=f_dim // 32,
        stride_hm=h.stride(0), stride_w2tf=w2t_c.stride(0), stride_ym=y.stride(0),
        num_warps=1,
    )
    return y
