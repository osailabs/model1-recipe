"""Pure-NumPy FP64 mathematical references for EXP-0130 (Zero GPU / Zero Torch).

Covers:
1. Exact Blackwell numeric formats:
   - E2M1 (4-bit floating-point, codes 0..15, representable mags 0..6)
   - E4M3FN (8-bit scale/data, max finite 448.0, 3 mantissa bits, bias 7, subnormal 2^-9)
   - E5M2 (8-bit gradient float, max finite 57344.0, 2 mantissa bits, bias 15)
   - E8M0 (unsigned power-of-two MX scale exponent, bias 127)
   - BF16 round-to-nearest-even
   - NVFP4 (1x16 E2M1 + E4M3FN block scale + FP32 global tensor scale)
   - MXFP8 (1x32 E4M3FN + E8M0 block scale)
2. Wall 1 — Native Blackwell NVFP4 Forward mechanisms:
   - M1: ResRound-SAR (two-sided mean-centered Sparse Activation Residuals)
   - M2: ResRound-SAR+AWR (Activation-Aware Weight Rounding via 16x16 Gram CD)
   - M3: RHT16-NVFP4 (normalized 16x16 Walsh-Hadamard + Rademacher sign rotation)
   - M4: ReLU^2 Forward W2 zero-skipping (exact alpha=0.0 & alpha=0.02..0.05)
3. Wall 2 — Sub-1x Attention Backward mechanisms:
   - A1: BlockSkip-FlashAttn-Bwd (exact per-tile max(P_ij) > tau bitmask skipping)
   - A2: FP8-FlashAttn-Bwd (e4m3fn Q/K/V/P + e4m3fn/e5m2 scaled dO/dS)
   - A3: BlockSkip + FP8 combined & exact ReLU^2 causal attention fwd/bwd
"""

from __future__ import annotations

import math

import numpy as np

# ---------------------------------------------------------------------------
# 1. Exact IEEE-style Quantization Format Primitives (FP64)
# ---------------------------------------------------------------------------

E2M1_POS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
E2M1_MID = np.array([0.25, 0.75, 1.25, 1.75, 2.50, 3.50, 5.00], dtype=np.float64)
E2M1_MAX = 6.0
E4M3FN_MAX = 448.0
E5M2_MAX = 57344.0
LOG2_E = 1.4426950408889634


def _build_e4m3fn_table() -> np.ndarray:
    """All 127 finite non-negative E4M3FN magnitudes (exp 15, mant 7 is NaN)."""
    vals: list[float] = []
    for e in range(16):
        for m in range(8):
            if e == 15 and m == 7:
                continue  # NaN
            if e == 0:
                vals.append((m / 8.0) * (2.0**-6))
            else:
                vals.append((1.0 + m / 8.0) * (2.0 ** (e - 7)))
    return np.array(vals, dtype=np.float64)


def _build_e5m2_table() -> np.ndarray:
    """All finite non-negative E5M2 magnitudes (exp 31 is Inf/NaN)."""
    vals: list[float] = []
    for e in range(31):
        for m in range(4):
            if e == 0:
                vals.append((m / 4.0) * (2.0**-14))
            else:
                vals.append((1.0 + m / 4.0) * (2.0 ** (e - 15)))
    return np.array(vals, dtype=np.float64)


E4M3FN_POS = _build_e4m3fn_table()
E5M2_POS = _build_e5m2_table()


def _rtn_table_quant(x: np.ndarray, pos_table: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even symmetric quantization onto a sorted non-negative table."""
    x = np.asarray(x, dtype=np.float64)
    sgn = np.sign(x)
    ax = np.clip(np.abs(x), 0.0, pos_table[-1])
    idx = np.searchsorted(pos_table, ax, side="left")
    hi = np.clip(idx, 0, len(pos_table) - 1)
    lo = np.clip(idx - 1, 0, len(pos_table) - 1)
    d_lo = ax - pos_table[lo]
    d_hi = pos_table[hi] - ax
    # Ties-to-even: odd index rounds to even index
    use_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((lo & 1) == 1))
    mag = np.where(use_hi, pos_table[hi], pos_table[lo])
    return sgn * mag


def quant_dequant_e4m3fn(x: np.ndarray) -> np.ndarray:
    return _rtn_table_quant(x, E4M3FN_POS)


def quant_dequant_e5m2(x: np.ndarray) -> np.ndarray:
    return _rtn_table_quant(x, E5M2_POS)


def quant_dequant_e2m1(
    x: np.ndarray,
    use_sr: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Quantize and dequantize float64 array onto E2M1 levels in [-6, 6]."""
    x = np.asarray(x, dtype=np.float64)
    sgn = np.where(x < 0.0, -1.0, 1.0)
    ax = np.clip(np.abs(x), 0.0, E2M1_MAX)
    if use_sr:
        if rng is None:
            rng = np.random.default_rng(0)
        u = rng.random(ax.shape, dtype=np.float64)
        code = np.zeros(ax.shape, dtype=np.int64)
        code = np.where(ax > (0.0 + 0.5 * u), 1, code)
        code = np.where(ax > (0.5 + 0.5 * u), 2, code)
        code = np.where(ax > (1.0 + 0.5 * u), 3, code)
        code = np.where(ax > (1.5 + 0.5 * u), 4, code)
        code = np.where(ax > (2.0 + 1.0 * u), 5, code)
        code = np.where(ax > (3.0 + 1.0 * u), 6, code)
        code = np.where(ax > (4.0 + 2.0 * u), 7, code)
    else:
        code = np.zeros(ax.shape, dtype=np.int64)
        for lvl, mid in enumerate(E2M1_MID, start=1):
            code = np.where(ax >= mid, lvl, code)
    return sgn * E2M1_POS[code]


def e2m1_encode_codes(x: np.ndarray) -> np.ndarray:
    """Encode float64 values in [-6, 6] to uint8 E2M1 codes (0..15)."""
    ax = np.clip(np.abs(x), 0.0, E2M1_MAX)
    sign = np.where(x < 0.0, 8, 0).astype(np.uint8)
    code = np.zeros(ax.shape, dtype=np.uint8)
    for lvl, mid in enumerate(E2M1_MID, start=1):
        code = np.where(ax >= mid, np.uint8(lvl), code)
    return sign | code


def e2m1_decode_codes(codes: np.ndarray) -> np.ndarray:
    """Decode uint8 E2M1 codes (0..15) to exact float64 values."""
    codes = np.asarray(codes, dtype=np.uint8)
    sgn = np.where((codes & 8) != 0, -1.0, 1.0)
    return sgn * E2M1_POS[codes & 7]


def round_bf16(x: np.ndarray) -> np.ndarray:
    """Exact BF16 round-to-nearest-even via IEEE-754 float32 bit rounding."""
    f32 = np.asarray(x, dtype=np.float32)
    u32 = f32.view(np.uint32)
    lsb = (u32 >> 16) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    bf = (rounded & np.uint32(0xFFFF0000)).view(np.float32)
    return bf.astype(np.float64)


def compute_nvfp4_gscale(x: np.ndarray, headroom: float = 1.0) -> float:
    """Dynamic global FP32 scale for Blackwell NVFP4: amax / (E2M1_MAX * E4M3FN_MAX / headroom)."""
    amax = float(np.max(np.abs(x))) if x.size else 0.0
    divisor = (E2M1_MAX * E4M3FN_MAX) / headroom
    return max(amax, 1e-30) / divisor


def quant_dequant_nvfp4(
    x: np.ndarray,
    gscale: float | None = None,
    use_sr: bool = False,
    rng: np.random.Generator | None = None,
    block_size: int = 16,
) -> tuple[np.ndarray, np.ndarray, float]:
    """NVFP4 (1x16 E2M1 + E4M3FN block scale + FP32 global scale) quant-dequant.

    Returns (x_hat, s_fp8_2d, gscale).
    """
    x = np.asarray(x, dtype=np.float64)
    assert x.ndim == 2 and x.shape[1] % block_size == 0
    m, k = x.shape
    n_blk = k // block_size
    if gscale is None:
        gscale = compute_nvfp4_gscale(x, headroom=1.0)
    gscale = max(float(gscale), 1e-30)
    xb = (x / gscale).reshape(m, n_blk, block_size)
    amax = np.max(np.abs(xb), axis=2)
    scale_raw = np.clip(np.maximum(amax, 1e-12) / E2M1_MAX, 0.0, E4M3FN_MAX)
    s_fp8 = np.maximum(quant_dequant_e4m3fn(scale_raw), 1e-12)
    xs = xb / s_fp8[:, :, None]
    q = quant_dequant_e2m1(xs, use_sr=use_sr, rng=rng)
    x_hat = (q * s_fp8[:, :, None] * gscale).reshape(m, k)
    return x_hat, s_fp8, gscale


def quant_dequant_mxfp8(x: np.ndarray, block_size: int = 32) -> np.ndarray:
    """MXFP8 (1x32 E4M3FN + E8M0 power-of-two scale) quant-dequant."""
    x = np.asarray(x, dtype=np.float64)
    assert x.ndim == 2 and x.shape[1] % block_size == 0
    m, k = x.shape
    n_blk = k // block_size
    xb = x.reshape(m, n_blk, block_size)
    amax = np.max(np.abs(xb), axis=2)
    ratio = np.maximum(amax, 1e-12) / E4M3FN_MAX
    exp = np.clip(np.ceil(np.log2(ratio)), -127.0, 127.0)
    scale = np.exp2(exp)
    q = quant_dequant_e4m3fn(xb / scale[:, :, None])
    return (q * scale[:, :, None]).reshape(m, k)


def quant_dequant_fp8_tensor(
    x: np.ndarray,
    fmt: str = "e4m3fn",
    per_row: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Scaled FP8 quantization (e4m3fn or e5m2) returning (x_hat, scale)."""
    x = np.asarray(x, dtype=np.float64)
    fmax = E4M3FN_MAX if fmt == "e4m3fn" else E5M2_MAX
    if per_row:
        amax = np.max(np.abs(x), axis=-1, keepdims=True)
    else:
        amax = np.array(float(np.max(np.abs(x))) if x.size else 0.0, dtype=np.float64)
    scale = np.maximum(amax, 1e-12) / fmax
    xs = x / scale
    q = quant_dequant_e4m3fn(xs) if fmt == "e4m3fn" else quant_dequant_e5m2(xs)
    return q * scale, scale


# ---------------------------------------------------------------------------
# 2. Quality Metrics (SQNR, Cosine, Relative MSE, Norm Ratio)
# ---------------------------------------------------------------------------

def sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    ref = np.asarray(ref, dtype=np.float64)
    err = ref - np.asarray(approx, dtype=np.float64)
    sig = float(np.sum(ref * ref))
    noise = float(np.sum(err * err))
    if noise == 0.0:
        return float("inf")
    if sig == 0.0:
        return float("-inf")
    return 10.0 * math.log10(sig / noise)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def rel_mse(ref: np.ndarray, approx: np.ndarray) -> float:
    ref = np.asarray(ref, dtype=np.float64)
    err = ref - np.asarray(approx, dtype=np.float64)
    denom = float(np.sum(ref * ref))
    if denom == 0.0:
        return 0.0 if float(np.sum(err * err)) == 0.0 else float("inf")
    return float(np.sum(err * err) / denom)


def norm_ratio(ref: np.ndarray, approx: np.ndarray) -> float:
    nr = float(np.linalg.norm(np.asarray(ref, dtype=np.float64).ravel()))
    na = float(np.linalg.norm(np.asarray(approx, dtype=np.float64).ravel()))
    if nr == 0.0:
        return 1.0 if na == 0.0 else float("inf")
    return na / nr


def excess_kurtosis(x: np.ndarray) -> float:
    flat = np.asarray(x, dtype=np.float64).ravel()
    mu = float(np.mean(flat))
    c = flat - mu
    var = float(np.mean(c * c))
    if var < 1e-30:
        return 0.0
    m4 = float(np.mean(c**4))
    return m4 / (var * var)


# ---------------------------------------------------------------------------
# 3. Wall 1 — M1: ResRound-SAR (Two-Sided Mean-Centered Sparse Residuals)
# ---------------------------------------------------------------------------

def calibrate_sar_k_sigma(
    x: np.ndarray,
    target_density: float,
    mean_center: bool = True,
    n_iter: int = 32,
) -> float:
    """Find sorting-free k_sigma so |x - mu| > k_sigma * sigma hits ~target_density."""
    assert 0.0 < target_density < 0.5
    x = np.asarray(x, dtype=np.float64)
    if mean_center:
        mu = np.mean(x, axis=1, keepdims=True)
        xc = x - mu
    else:
        xc = x
    sigma = np.maximum(np.std(xc, axis=1, keepdims=True), 1e-12)
    z = np.abs(xc) / sigma
    lo, hi = 0.0, float(np.max(z)) + 1e-6
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        frac = float(np.mean(z > mid))
        if frac > target_density:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def resround_sar_split(
    x: np.ndarray,
    k_sigma: float,
    mean_center: bool = True,
    mode: str = "remove",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two-sided mean-centered Sparse Activation Residual split (sorting-free).

    Args:
        x: (M, K) float64 activation tensor.
        k_sigma: outlier threshold in row standard deviations.
        mean_center: if True, centers each row by mu_m before outlier detection.
        mode:
          - 'remove': x_res = mu_m (or 0) at outlier slots, x_sp = x - x_res.
            Strictly shrinks the 1x16 block scale amax for the remaining 15 inliers!
          - 'clamp': x_res = clip(x, mu_m - tau, mu_m + tau), x_sp = x - x_res.

    Returns (x_res, x_sp, outlier_mask).
    """
    x = np.asarray(x, dtype=np.float64)
    if mean_center:
        mu = np.mean(x, axis=1, keepdims=True)
        xc = x - mu
    else:
        mu = np.zeros((x.shape[0], 1), dtype=np.float64)
        xc = x
    sigma = np.maximum(np.std(xc, axis=1, keepdims=True), 1e-12)
    tau = k_sigma * sigma
    mask = np.abs(xc) > tau
    if mode == "remove":
        x_res = np.where(mask, mu, x)
        x_sp = np.where(mask, x - mu, 0.0)
    elif mode == "clamp":
        x_res = np.clip(x, mu - tau, mu + tau)
        x_sp = x - x_res
    else:
        raise ValueError(f"Unknown SAR mode: {mode}")
    return x_res, x_sp, mask


def resround_sar_linear_fwd(
    x: np.ndarray,
    w: np.ndarray,
    target_density: float = 0.01,
    k_sigma: float | None = None,
    mean_center: bool = True,
    mode: str = "remove",
    awr: bool = False,
    n_awr_samples: int = 256,
    awr_sweeps: int = 2,
    awr_shrink: float = 0.05,
    awr_ridge: float = 1e-6,
    use_bf16_residual: bool = True,
) -> tuple[np.ndarray, dict[str, float]]:
    """Reference forward: Y = NVFP4_MM(X_res_q, W_q) + X_sp @ W^T.

    Optional M2 AWR biases E2M1 up/down rounding on W using sampled X_res_q while
    leaving native 1x16 E4M3FN block scales 100% unchanged!
    """
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    if k_sigma is None:
        k_sigma = calibrate_sar_k_sigma(x, target_density=target_density, mean_center=mean_center)
    x_res, x_sp, mask = resround_sar_split(x, k_sigma=k_sigma, mean_center=mean_center, mode=mode)
    x_res_q, _sx, gx = quant_dequant_nvfp4(x_res)
    if awr:
        m = x_res_q.shape[0]
        n_s = min(m, n_awr_samples)
        idx = np.linspace(0, m - 1, num=n_s, dtype=np.int64)
        x_samp = x_res_q[idx]
        w_q, _sw, gw = quant_dequant_nvfp4_awr(
            w, x_samp, n_sweeps=awr_sweeps, shrink=awr_shrink, ridge=awr_ridge
        )
    else:
        w_q, _sw, gw = quant_dequant_nvfp4(w)
    x_sp_eff = round_bf16(x_sp) if use_bf16_residual else x_sp
    w_sp_eff = round_bf16(w) if use_bf16_residual else w
    y = x_res_q @ w_q.T + x_sp_eff @ w_sp_eff.T
    stats = {
        "k_sigma": float(k_sigma),
        "density": float(np.mean(mask)),
        "gscale_x": float(gx),
        "gscale_w": float(gw),
        "x_hat_sqnr_db": sqnr_db(x, x_res_q + x_sp_eff),
        "w_hat_sqnr_db": sqnr_db(w, w_q),
    }
    return y, stats


# ---------------------------------------------------------------------------
# 4. Wall 1 — M2: Activation-Aware Weight Rounding (AWR, 1x16 scales fixed!)
# ---------------------------------------------------------------------------

def _e2m1_brackets(xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return elementwise bracketing E2M1 levels (w_lo, w_hi) with w_lo <= clip(xs) <= w_hi."""
    ax = np.clip(np.abs(xs), 0.0, E2M1_MAX)
    sgn = np.where(xs < 0.0, -1.0, 1.0)
    idx_hi = np.searchsorted(E2M1_POS, ax, side="left")
    idx_hi = np.clip(idx_hi, 0, len(E2M1_POS) - 1)
    idx_lo = np.clip(idx_hi - 1, 0, len(E2M1_POS) - 1)
    # If ax lands exactly on a level, both brackets equal ax.
    exact = E2M1_POS[idx_hi] == ax
    idx_lo = np.where(exact, idx_hi, idx_lo)
    a = sgn * E2M1_POS[idx_lo]
    b = sgn * E2M1_POS[idx_hi]
    return np.minimum(a, b), np.maximum(a, b)


def quant_dequant_nvfp4_awr(
    w: np.ndarray,
    x_samp: np.ndarray,
    gscale: float | None = None,
    n_sweeps: int = 2,
    shrink: float = 0.05,
    ridge: float = 1e-6,
    block_size: int = 16,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Activation-Aware Weight Rounding for NVFP4 (1x16 E4M3FN scales UNCHANGED!).

    For each 1x16 block b, forms the shrunk activation Gram matrix:
        H_b = (1 - shrink) * (X_b^T X_b / M_s) + shrink * diag(X_b^T X_b / M_s) + ridge * I
    and runs coordinate descent flipping each weight w_j between its two bracketing
    E2M1 levels {w_lo_j, w_hi_j} iff the exact quadratic output MSE delta is < 0:
        dE = 2 * step_j * (H_b @ r)_j + step_j^2 * H_b[j, j] < 0
    where r = q - w_scaled is the rounding error in E2M1 space.
    """
    w = np.asarray(w, dtype=np.float64)
    x_samp = np.asarray(x_samp, dtype=np.float64)
    assert w.ndim == 2 and x_samp.ndim == 2 and w.shape[1] == x_samp.shape[1]
    n_out, k = w.shape
    m_s = max(1, x_samp.shape[0])
    assert k % block_size == 0
    n_blk = k // block_size

    if gscale is None:
        gscale = compute_nvfp4_gscale(w, headroom=1.0)
    gscale = max(float(gscale), 1e-30)

    wb = (w / gscale).reshape(n_out, n_blk, block_size)
    amax = np.max(np.abs(wb), axis=2)
    scale_raw = np.clip(np.maximum(amax, 1e-12) / E2M1_MAX, 0.0, E4M3FN_MAX)
    # Native 1x16 E4M3FN block scales — strictly unchanged by AWR!
    s_fp8 = np.maximum(quant_dequant_e4m3fn(scale_raw), 1e-12)
    ws = wb / s_fp8[:, :, None]

    q = quant_dequant_e2m1(ws, use_sr=False)
    w_lo, w_hi = _e2m1_brackets(ws)
    alt = np.where(np.abs(q - w_lo) < np.abs(w_hi - q), w_hi, w_lo)
    r = q - ws  # (N, n_blk, 16)

    xb = x_samp.reshape(m_s, n_blk, block_size)
    eye = np.eye(block_size, dtype=np.float64)
    # Compute Gram per block: H[b] = (1/M_s) X_b^T X_b
    for b in range(n_blk):
        xs_b = xb[:, b, :]  # (M_s, 16)
        h_raw = (xs_b.T @ xs_b) / float(m_s)
        diag_vals = np.diag(h_raw)
        diag_mean = float(np.mean(diag_vals))
        h_b = (1.0 - shrink) * h_raw + shrink * np.diag(diag_vals) + (ridge * max(diag_mean, 1.0)) * eye
        h_diag = np.diag(h_b)  # (16,)

        r_b = r[:, b, :]  # (N, 16)
        q_b = q[:, b, :]
        alt_b = alt[:, b, :]
        g_b = r_b @ h_b  # (N, 16) since H is symmetric

        # Order columns descending by diagonal activation energy for maximum error drop first
        col_order = np.argsort(-h_diag)
        for _ in range(n_sweeps):
            for j in col_order:
                step = alt_b[:, j] - q_b[:, j]  # (N,)
                d_e = 2.0 * step * g_b[:, j] + (step * step) * h_diag[j]
                flip = (step != 0.0) & (d_e < -1e-15)
                if not np.any(flip):
                    continue
                delta = np.where(flip, step, 0.0)
                old_q = q_b[:, j].copy()
                q_b[:, j] = np.where(flip, alt_b[:, j], old_q)
                alt_b[:, j] = np.where(flip, old_q, alt_b[:, j])
                r_b[:, j] += delta
                g_b += delta[:, None] * h_b[j][None, :]

    w_hat = (q * s_fp8[:, :, None] * gscale).reshape(n_out, k)
    return w_hat, s_fp8, gscale


# ---------------------------------------------------------------------------
# 5. Wall 1 — M3: RHT16-NVFP4 (Normalized 16x16 Walsh-Hadamard + Rademacher)
# ---------------------------------------------------------------------------

def build_hadamard_matrix(n: int = 16) -> np.ndarray:
    """Normalized Sylvester-Hadamard matrix H_n (H_n = H_n^T, H_n @ H_n = I_n)."""
    assert n > 0 and (n & (n - 1)) == 0
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(float(n))


def build_rademacher_signs(k: int, seed: int = 2026) -> np.ndarray:
    """Deterministic +/-1 Rademacher sign vector of length k."""
    rng = np.random.default_rng(seed)
    return np.where(rng.integers(0, 2, size=k) == 0, -1.0, 1.0).astype(np.float64)


def fwht16_lastdim(x: np.ndarray) -> np.ndarray:
    """Exact 4-stage butterfly FWHT-16 along the last dimension (matches H_16 matmul)."""
    x = np.asarray(x, dtype=np.float64)
    orig = x.shape
    assert orig[-1] == 16
    y = x.reshape(-1, 16).copy()
    # Stage 0: stride 1
    y = y.reshape(-1, 8, 2)
    a, b = y[..., 0], y[..., 1]
    y = np.stack([a + b, a - b], axis=-1).reshape(-1, 16)
    # Stage 1: stride 2
    y = y.reshape(-1, 4, 2, 2)
    a, b = y[:, :, 0, :], y[:, :, 1, :]
    y = np.stack([a + b, a - b], axis=2).reshape(-1, 16)
    # Stage 2: stride 4
    y = y.reshape(-1, 2, 2, 4)
    a, b = y[:, :, 0, :], y[:, :, 1, :]
    y = np.stack([a + b, a - b], axis=2).reshape(-1, 16)
    # Stage 3: stride 8
    y = y.reshape(-1, 2, 8)
    a, b = y[:, 0, :], y[:, 1, :]
    y = np.stack([a + b, a - b], axis=1).reshape(-1, 16)
    return (y * 0.25).reshape(orig)


def rht16_rotate(x: np.ndarray, signs: np.ndarray | None = None) -> np.ndarray:
    """Apply block-diagonal D H_16 along the last axis (orthogonal involution per block)."""
    x = np.asarray(x, dtype=np.float64)
    assert x.shape[-1] % 16 == 0
    if signs is not None:
        s = np.asarray(signs, dtype=np.float64)
        if s.shape == (16,):
            xs = x.reshape(*x.shape[:-1], x.shape[-1] // 16, 16) * s
        else:
            assert s.shape == (x.shape[-1],)
            xs = (x * s).reshape(*x.shape[:-1], x.shape[-1] // 16, 16)
    else:
        xs = x.reshape(*x.shape[:-1], x.shape[-1] // 16, 16)
    return fwht16_lastdim(xs).reshape(x.shape)


def rht16_nvfp4_linear_fwd(
    x: np.ndarray,
    w: np.ndarray,
    signs: np.ndarray | None = None,
    use_sar: bool = False,
    sar_density: float = 0.01,
    mean_center: bool = True,
) -> tuple[np.ndarray, dict[str, float]]:
    """Reference forward for M3 RHT16-NVFP4 (and optional RHT16+SAR hybrid)."""
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    if signs is None:
        signs = build_rademacher_signs(x.shape[1], seed=2026)
    if use_sar:
        k_sig = calibrate_sar_k_sigma(x, target_density=sar_density, mean_center=mean_center)
        x_res, x_sp, mask = resround_sar_split(x, k_sigma=k_sig, mean_center=mean_center, mode="remove")
        xr = rht16_rotate(x_res, signs)
        wr = rht16_rotate(w, signs)
        xr_q, _, gx = quant_dequant_nvfp4(xr)
        wr_q, _, gw = quant_dequant_nvfp4(wr)
        y = xr_q @ wr_q.T + round_bf16(x_sp) @ round_bf16(w).T
        stats = {
            "x_rot_kurtosis_before": excess_kurtosis(x_res),
            "x_rot_kurtosis_after": excess_kurtosis(xr),
            "density": float(np.mean(mask)),
            "gscale_x": float(gx),
            "gscale_w": float(gw),
            "x_hat_sqnr_db": sqnr_db(xr, xr_q),
            "w_hat_sqnr_db": sqnr_db(wr, wr_q),
        }
        return y, stats
    xr = rht16_rotate(x, signs)
    wr = rht16_rotate(w, signs)
    xr_q, _, gx = quant_dequant_nvfp4(xr)
    wr_q, _, gw = quant_dequant_nvfp4(wr)
    y = xr_q @ wr_q.T
    stats = {
        "x_rot_kurtosis_before": excess_kurtosis(x),
        "x_rot_kurtosis_after": excess_kurtosis(xr),
        "gscale_x": float(gx),
        "gscale_w": float(gw),
        "x_hat_sqnr_db": sqnr_db(xr, xr_q),
        "w_hat_sqnr_db": sqnr_db(wr, wr_q),
    }
    return y, stats


# ---------------------------------------------------------------------------
# 6. Wall 1 — M4: ReLU^2 Forward W2 Zero-Skipping (+ optional NVFP4 W2)
# ---------------------------------------------------------------------------

def relu2_fwd_w2_sparse_ref(
    h: np.ndarray,
    w2: np.ndarray,
    alpha_tok: float = 0.0,
    quant_w2_nvfp4: bool = False,
) -> tuple[np.ndarray, float]:
    """CSR/CSC zero-skipping forward projection y = h_masked @ W2^T.

    Returns (y, nnz_frac). At alpha_tok=0.0 and quant_w2_nvfp4=False, matches
    dense h @ W2^T identically (cos = 1.000000).
    """
    h = np.asarray(h, dtype=np.float64)
    w2 = np.asarray(w2, dtype=np.float64)
    if alpha_tok > 0.0:
        rmax = np.max(h, axis=1, keepdims=True)
        mask = h > (rmax * alpha_tok)
    else:
        mask = h > 0.0
    w2_eff = quant_dequant_nvfp4(w2)[0] if quant_w2_nvfp4 else w2
    s_len, _f_dim = h.shape
    d_out = w2.shape[0]
    y = np.zeros((s_len, d_out), dtype=np.float64)
    # Explicit CSR nonzero accumulation mirroring the Triton kernel
    for t in range(s_len):
        nz = np.flatnonzero(mask[t])
        if nz.size:
            y[t] = h[t, nz] @ w2_eff[:, nz].T
    return y, float(np.mean(mask))


# ---------------------------------------------------------------------------
# 7. Wall 2 — A1/A2/A3: Sub-1x Causal Attention Backward References
# ---------------------------------------------------------------------------

def causal_softmax_attn_fwd_ref(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact FP64 causal softmax attention forward for (B, H, T, Dh).

    Returns (out, probs, lse).
    """
    q = np.asarray(q, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    _b, _h, t_len, dh = q.shape
    if scale is None:
        scale = 1.0 / math.sqrt(float(dh))
    scores = np.matmul(q, np.swapaxes(k, -1, -2)) * scale
    causal_mask = np.triu(np.ones((t_len, t_len), dtype=bool), k=1)
    scores_masked = np.where(causal_mask[None, None, :, :], -1e30, scores)
    m = np.max(scores_masked, axis=-1, keepdims=True)
    ex = np.exp(scores_masked - m)
    ex = np.where(causal_mask[None, None, :, :], 0.0, ex)
    s_ex = np.sum(ex, axis=-1, keepdims=True)
    lse = (m + np.log(s_ex))[..., 0]
    probs = ex / s_ex
    out = np.matmul(probs, v)
    return out, probs, lse


def causal_softmax_attn_bwd_ref(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    out: np.ndarray,
    probs: np.ndarray,
    do: np.ndarray,
    scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact FP64 causal softmax attention backward returning (dq, dk, dv)."""
    _b, _h, _t, dh = q.shape
    if scale is None:
        scale = 1.0 / math.sqrt(float(dh))
    d_row = np.sum(out * do, axis=-1, keepdims=True)
    dv = np.matmul(np.swapaxes(probs, -1, -2), do)
    dp = np.matmul(do, np.swapaxes(v, -1, -2))
    ds = probs * (dp - d_row)
    dq = scale * np.matmul(ds, k)
    dk = scale * np.matmul(np.swapaxes(ds, -1, -2), q)
    return dq, dk, dv


def build_attn_block_mask(
    probs: np.ndarray,
    tau: float,
    bm: int = 64,
    bn: int = 64,
    force_causal_diag: bool = True,
) -> np.ndarray:
    """Exact per-head (Q_block, K_block) active mask: max_{i,j in tile} P_ij > tau.

    Returns bool array of shape (B, H, ceil(T/bm), ceil(T/bn)).
    """
    b, h, t_len, _ = probs.shape
    n_qb = (t_len + bm - 1) // bm
    n_kb = (t_len + bn - 1) // bn
    mask = np.zeros((b, h, n_qb, n_kb), dtype=bool)
    for qb in range(n_qb):
        i0, i1 = qb * bm, min(t_len, (qb + 1) * bm)
        for kb in range(n_kb):
            j0, j1 = kb * bn, min(t_len, (kb + 1) * bn)
            if j0 >= i1:
                continue  # strictly above causal diagonal
            is_diag = (j1 > i0) and (j0 < i1)
            tile_max = np.max(probs[:, :, i0:i1, j0:j1], axis=(2, 3))
            if force_causal_diag and is_diag:
                mask[:, :, qb, kb] = True
            else:
                mask[:, :, qb, kb] = tile_max > tau
    return mask


def blockskip_causal_attn_bwd_ref(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    out: np.ndarray,
    lse: np.ndarray,
    do: np.ndarray,
    tau: float = 1e-3,
    bm: int = 64,
    bn: int = 64,
    use_fp8: bool = False,
    fp8_grad_fmt: str = "e4m3fn",
    use_fp8_qk: bool = False,
    use_fp8_dp: bool = False,
    force_causal_diag: bool = True,
    block_mask: np.ndarray | None = None,
    scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Reference A1 (BlockSkip), A2 (FP8), and A3 (BlockSkip + FP8) FlashAttn backward.

    Mirrors the exact Triton kernels tile-for-tile with zero O(T^2) matrix materialization.
    When use_fp8=True with default use_fp8_qk=False and use_fp8_dp=False, keeps BOTH
    QK^T recompute AND dP = dO @ V^T in BF16/FP32 to eliminate exponential LSE drift and
    attention-sink cancellation in dP - D_i, while running dV, dK, and dQ in scaled FP8 MMA!
    """
    q = np.asarray(q, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    out = np.asarray(out, dtype=np.float64)
    lse = np.asarray(lse, dtype=np.float64)
    do = np.asarray(do, dtype=np.float64)
    b, h, t_len, dh = q.shape
    if scale is None:
        scale = 1.0 / math.sqrt(float(dh))
    n_qb = (t_len + bm - 1) // bm
    n_kb = (t_len + bn - 1) // bn
    d_row = np.sum(out * do, axis=-1)  # (B, H, T)

    dq = np.zeros_like(q)
    dk = np.zeros_like(k)
    dv = np.zeros_like(v)

    causal_tiles = 0
    active_tiles = 0
    skipped_prob_mass = 0.0
    total_prob_mass = float(b * h * t_len)

    if block_mask is None:
        # Compute exact row_m <= max_{i,j in tile} P_ij > tau from lse without full probs
        block_mask = np.zeros((b, h, n_qb, n_kb), dtype=bool)
        for qb in range(n_qb):
            i0, i1 = qb * bm, min(t_len, (qb + 1) * bm)
            ii = np.arange(i0, i1)[:, None]
            for kb in range(n_kb):
                j0, j1 = kb * bn, min(t_len, (kb + 1) * bn)
                if j0 >= i1:
                    continue
                is_diag = (j1 > i0) and (j0 < i1)
                if force_causal_diag and is_diag and tau < float("inf"):
                    block_mask[:, :, qb, kb] = True
                    continue
                jj = np.arange(j0, j1)[None, :]
                c_mask = jj <= ii
                qk = np.matmul(q[:, :, i0:i1, :], np.swapaxes(k[:, :, j0:j1, :], -1, -2)) * scale
                qk = np.where(c_mask[None, None, :, :], qk, -1e30)
                p_tile = np.exp(qk - lse[:, :, i0:i1, None])
                p_tile = np.where(c_mask[None, None, :, :], p_tile, 0.0)
                block_mask[:, :, qb, kb] = np.max(p_tile, axis=(2, 3)) > tau

    for bi in range(b):
        for hi in range(h):
            for qb in range(n_qb):
                i0, i1 = qb * bm, min(t_len, (qb + 1) * bm)
                ii = np.arange(i0, i1)[:, None]
                q_tile = q[bi, hi, i0:i1, :]
                do_tile = do[bi, hi, i0:i1, :]
                lse_tile = lse[bi, hi, i0:i1, None]
                d_tile = d_row[bi, hi, i0:i1, None]

                if use_fp8:
                    q_f8, s_q = quant_dequant_fp8_tensor(q_tile, fmt="e4m3fn")
                    do_f8, s_do = quant_dequant_fp8_tensor(do_tile, fmt=fp8_grad_fmt)
                    _ = (s_q, s_do)
                else:
                    q_f8 = q_tile
                    do_f8 = do_tile

                for kb in range(n_kb):
                    j0, j1 = kb * bn, min(t_len, (kb + 1) * bn)
                    if j0 >= i1:
                        continue
                    causal_tiles += 1
                    k_tile = k[bi, hi, j0:j1, :]
                    v_tile = v[bi, hi, j0:j1, :]
                    jj = np.arange(j0, j1)[None, :]
                    c_mask = jj <= ii

                    if not block_mask[bi, hi, qb, kb]:
                        # Measure exact skipped probability mass for honest diagnostics
                        qk_chk = (q_tile @ k_tile.T) * scale
                        p_chk = np.where(c_mask, np.exp(qk_chk - lse_tile), 0.0)
                        skipped_prob_mass += float(np.sum(p_chk))
                        continue

                    active_tiles += 1
                    if use_fp8:
                        k_f8, _ = quant_dequant_fp8_tensor(k_tile, fmt="e4m3fn")
                        v_f8, _ = quant_dequant_fp8_tensor(v_tile, fmt="e4m3fn")
                        qk = ((q_f8 @ k_f8.T) if use_fp8_qk else (q_tile @ k_tile.T)) * scale
                        p_tile = np.where(c_mask, np.exp(qk - lse_tile), 0.0)
                        # Scale P in [0, 1] up to 256.0 before e4m3fn quantization
                        p_f8 = quant_dequant_e4m3fn(p_tile * 256.0) / 256.0
                        dv[bi, hi, j0:j1, :] += p_f8.T @ do_f8
                        dp = (do_f8 @ v_f8.T) if use_fp8_dp else (do_tile @ v_tile.T)
                        ds = p_tile * (dp - d_tile)
                        ds_f8, _ = quant_dequant_fp8_tensor(ds, fmt=fp8_grad_fmt)
                        dq[bi, hi, i0:i1, :] += scale * (ds_f8 @ k_f8)
                        dk[bi, hi, j0:j1, :] += scale * (ds_f8.T @ q_f8)
                    else:
                        qk = (q_tile @ k_tile.T) * scale
                        p_tile = np.where(c_mask, np.exp(qk - lse_tile), 0.0)
                        dv[bi, hi, j0:j1, :] += p_tile.T @ do_tile
                        dp = do_tile @ v_tile.T
                        ds = p_tile * (dp - d_tile)
                        dq[bi, hi, i0:i1, :] += scale * (ds @ k_tile)
                        dk[bi, hi, j0:j1, :] += scale * (ds.T @ q_tile)

    skip_rate = 1.0 - (active_tiles / max(1, causal_tiles))
    stats = {
        "causal_tiles": float(causal_tiles),
        "active_tiles": float(active_tiles),
        "block_skip_rate": float(skip_rate),
        "skipped_prob_mass_frac": skipped_prob_mass / max(1.0, total_prob_mass),
        "retained_prob_mass_frac": 1.0 - skipped_prob_mass / max(1.0, total_prob_mass),
    }
    return dq, dk, dv, stats


def make_spiky_causal_qkv(
    b: int,
    h: int,
    t_len: int,
    dh: int,
    seed: int = 42,
    head_mix: str = "realistic_llm",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate realistic Q, K, V yielding spiky causal LLM attention (95%-99% P_ij < 1e-3).

    Head archetypes (in `realistic_llm` mode, cycled across heads):
      - Head 0: Sharp local sliding window + attention sink (j=0..1)
      - Head 1: Sparse induction/retrieval (1-2 sharp target keys per query)
      - Head 2: Attention-sink dominated head (heavy mass at j=0..3 + local edge)
      - Head 3: Medium-sharp local + sparse anchor (exercises softer sparsity tail)
    """
    rng = np.random.default_rng(seed)
    q = np.zeros((b, h, t_len, dh), dtype=np.float64)
    k = np.zeros((b, h, t_len, dh), dtype=np.float64)
    v = rng.normal(0.0, 0.5, size=(b, h, t_len, dh))
    pos = np.arange(t_len, dtype=np.float64)
    for bi in range(b):
        for hi in range(h):
            kind = hi % 4 if head_mix == "realistic_llm" else 0
            qb = rng.normal(0.0, 0.15, size=(t_len, dh))
            kb = rng.normal(0.0, 0.15, size=(t_len, dh))
            if kind == 0:
                # Local sliding window via multi-band RoPE-like phase + weak sink
                kb[:2, 0] = 2.4
                qb[:, 0] = 1.6
                for fi, omega in enumerate([0.004, 0.011, 0.025]):
                    c0 = 2 + 2 * fi
                    qb[:, c0] = 2.8 * np.cos(pos * omega)
                    qb[:, c0 + 1] = 2.8 * np.sin(pos * omega)
                    kb[:, c0] = 2.8 * np.cos(pos * omega)
                    kb[:, c0 + 1] = 2.8 * np.sin(pos * omega)
                gain = 7.0
            elif kind == 1:
                # Sparse induction/retrieval: queries match a rare anchor key
                n_anchors = max(2, t_len // 256)
                anchor_pos = rng.choice(t_len, size=n_anchors, replace=False)
                kb[:, 0] = -1.2
                kb[anchor_pos, 0] = 3.2
                qb[:, 0] = 2.8
                # Plus tight local recency
                qb[:, 2] = 2.4 * np.cos(pos * 0.008)
                qb[:, 3] = 2.4 * np.sin(pos * 0.008)
                kb[:, 2] = 2.4 * np.cos(pos * 0.008)
                kb[:, 3] = 2.4 * np.sin(pos * 0.008)
                gain = 7.5
            elif kind == 2:
                # Strong attention-sink head (j=0..3 absorbs ~85-95% of mass!)
                kb[:, 0] = -0.5
                kb[:4, 0] = 3.8
                qb[:, 0] = 3.4
                qb[:, 2] = 1.2 * np.cos(pos * 0.012)
                qb[:, 3] = 1.2 * np.sin(pos * 0.012)
                kb[:, 2] = 1.2 * np.cos(pos * 0.012)
                kb[:, 3] = 1.2 * np.sin(pos * 0.012)
                gain = 7.2
            else:
                # Broader local + sink head (tests tail retention)
                kb[:4, 0] = 2.6
                qb[:, 0] = 2.1
                for fi, omega in enumerate([0.003, 0.008]):
                    c0 = 2 + 2 * fi
                    qb[:, c0] = 2.5 * np.cos(pos * omega)
                    qb[:, c0 + 1] = 2.5 * np.sin(pos * omega)
                    kb[:, c0] = 2.5 * np.cos(pos * omega)
                    kb[:, c0 + 1] = 2.5 * np.sin(pos * omega)
                gain = 6.2
            # QK-RMSNorm normalization scaled by trained head gain
            q_rms = np.sqrt(np.mean(qb * qb, axis=-1, keepdims=True) + 1e-6)
            k_rms = np.sqrt(np.mean(kb * kb, axis=-1, keepdims=True) + 1e-6)
            q[bi, hi] = (qb / q_rms) * gain
            k[bi, hi] = (kb / k_rms) * gain
    return q, k, v


# ---------------------------------------------------------------------------
# 8. Wall 2 — A3b: Exact Zero-Skipping ReLU^2 Causal Attention (Zero Exp/LSE!)
# ---------------------------------------------------------------------------

def relu2_causal_attn_fwd_ref(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    scale: float | None = None,
    bias: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact ReLU^2 causal attention forward (zero exp, zero logsumexp).

    For j <= i:
        S_ij = scale * (q_i . k_j) + bias
        P_ij = relu(S_ij)^2 / (i + 1)
    Returns (out, p_mat, active_mask_elem).
    """
    q = np.asarray(q, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    _b, _h, t_len, dh = q.shape
    if scale is None:
        scale = 1.0 / math.sqrt(float(dh))
    scores = np.matmul(q, np.swapaxes(k, -1, -2)) * scale + bias
    causal_mask = np.triu(np.ones((t_len, t_len), dtype=bool), k=1)
    r = np.where(causal_mask[None, None, :, :], 0.0, np.maximum(scores, 0.0))
    c_i = (np.arange(t_len, dtype=np.float64) + 1.0)[None, None, :, None]
    p_mat = (r * r) / c_i
    out = np.matmul(p_mat, v)
    return out, p_mat, r > 0.0


def relu2_causal_attn_bwd_ref(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    do: np.ndarray,
    scale: float | None = None,
    bias: float = 0.0,
    bm: int = 64,
    bn: int = 64,
    block_skip: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Exact ReLU^2 causal attention backward with optional exact zero-tile skipping.

    Because d/dS (relu(S)^2 / (i+1)) = 2 * relu(S) / (i+1), any tile with max r_ij == 0
    contributes LITERALLY 0.0 to (dQ, dK, dV) — cos = 1.000000!
    """
    q = np.asarray(q, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    do = np.asarray(do, dtype=np.float64)
    b, h, t_len, dh = q.shape
    if scale is None:
        scale = 1.0 / math.sqrt(float(dh))
    n_qb = (t_len + bm - 1) // bm
    n_kb = (t_len + bn - 1) // bn
    dq = np.zeros_like(q)
    dk = np.zeros_like(k)
    dv = np.zeros_like(v)

    causal_tiles = 0
    skipped_tiles = 0
    for bi in range(b):
        for hi in range(h):
            for qb in range(n_qb):
                i0, i1 = qb * bm, min(t_len, (qb + 1) * bm)
                ii = np.arange(i0, i1)[:, None]
                inv_c = 1.0 / (ii.astype(np.float64) + 1.0)
                q_tile = q[bi, hi, i0:i1, :]
                do_tile = do[bi, hi, i0:i1, :]
                for kb in range(n_kb):
                    j0, j1 = kb * bn, min(t_len, (kb + 1) * bn)
                    if j0 >= i1:
                        continue
                    causal_tiles += 1
                    k_tile = k[bi, hi, j0:j1, :]
                    v_tile = v[bi, hi, j0:j1, :]
                    jj = np.arange(j0, j1)[None, :]
                    c_mask = jj <= ii
                    s_tile = (q_tile @ k_tile.T) * scale + bias
                    r_tile = np.where(c_mask, np.maximum(s_tile, 0.0), 0.0)
                    if block_skip and float(np.max(r_tile)) == 0.0:
                        skipped_tiles += 1
                        continue
                    p_tile = (r_tile * r_tile) * inv_c
                    dv[bi, hi, j0:j1, :] += p_tile.T @ do_tile
                    dp = do_tile @ v_tile.T
                    ds = (2.0 * r_tile * inv_c) * dp
                    dq[bi, hi, i0:i1, :] += scale * (ds @ k_tile)
                    dk[bi, hi, j0:j1, :] += scale * (ds.T @ q_tile)
    skip_rate = skipped_tiles / max(1, causal_tiles)
    return dq, dk, dv, float(skip_rate)


# ---------------------------------------------------------------------------
# 9. Synthetic Heavy-Tailed LLM Activation / Weight Generators
# ---------------------------------------------------------------------------

def make_heavy_tailed_llm_pair(
    m: int,
    k: int,
    n_out: int,
    kurtosis_mode: str = "kurt30",
    seed: int = 1337,
    correlated: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate realistic heavy-tailed LLM (X_train, X_eval, W) tensors.

    Produces activation tensors with measurable excess kurtosis in [10, 100],
    massive outlier channels + nonzero mean drift (matching pre-norm LLM layers),
    and separate X_eval for honest out-of-sample AWR testing.
    """
    rng = np.random.default_rng(seed)

    def _gen_x(rows: int) -> np.ndarray:
        if kurtosis_mode == "kurt12":
            # Student-t(df=4.6) + mild channel outlier scaling
            base = rng.standard_t(df=4.6, size=(rows, k))
            ch_scale = np.ones(k)
            ch_scale[rng.choice(k, size=max(1, k // 128), replace=False)] = 4.0
        elif kurtosis_mode == "kurt30":
            # Sparse heavy-tailed spikes mimicking post-RMSNorm/residual LLM outliers
            base = rng.normal(0.0, 1.0, size=(rows, k))
            ch_scale = np.ones(k)
            hot = rng.choice(k, size=max(1, k // 64), replace=False)
            ch_scale[hot] = 6.5
            # Rare per-element spikes (0.2% of entries)
            sp = rng.random((rows, k)) < 0.002
            base = np.where(sp, base * 9.0, base)
        elif kurtosis_mode == "kurt80":
            # Extreme outlier regime (deep-layer massive activations)
            base = rng.normal(0.0, 1.0, size=(rows, k))
            ch_scale = np.ones(k)
            hot = rng.choice(k, size=max(1, k // 64), replace=False)
            ch_scale[hot] = 10.0
            sp = rng.random((rows, k)) < 0.0015
            base = np.where(sp, rng.choice([-1.0, 1.0], size=(rows, k)) * 18.0, base)
        else:
            raise ValueError(f"Unknown kurtosis_mode: {kurtosis_mode}")

        x = base * ch_scale[None, :]
        if correlated:
            # Inject shared low-rank residual correlation + nonzero channel means
            r_dim = min(32, k // 8)
            u = rng.normal(0.0, 1.0, size=(rows, r_dim))
            v = rng.normal(0.0, 1.0 / math.sqrt(float(r_dim)), size=(r_dim, k))
            mean_shift = rng.normal(0.0, 0.35, size=(1, k))
            x = x + 0.9 * (u @ v) + mean_shift
        # Normalize global RMS to ~1.0
        rms = float(np.sqrt(np.mean(x * x)))
        return x / max(rms, 1e-12)

    x_train = _gen_x(m)
    x_eval = _gen_x(m)
    w = rng.normal(0.0, 1.0 / math.sqrt(float(k)), size=(n_out, k))
    # Add mild heavy-tail to weights as seen in trained linear layers
    w_hot = rng.random((n_out, k)) < 0.003
    w = np.where(w_hot, w * 3.5, w)
    return x_train, x_eval, w
