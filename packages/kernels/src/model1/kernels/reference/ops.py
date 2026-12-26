"""Pure float64-capable NumPy reference kernels for core model1 transformer primitives.

Every backend kernel (CUDA/CUTLASS, Triton, Pallas TPU, TT-Metalium, JAX, PyTorch)
is numerically tested against these definitions via `model1.kernels.parity`.
"""

from __future__ import annotations

import math

import numpy as np

from model1.common.backend import Backend, Framework
from model1.kernels.registry import register_kernel


@register_kernel(
    "rms_norm",
    backend=Backend.CPU,
    framework=Framework.NUMPY,
    priority=-100,
    dtypes=("fp64", "fp32", "bf16"),
    description="Reference float64-accumulated RMSNorm",
)
def rms_norm_ref(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Root Mean Square Layer Normalization over the last axis."""
    orig_dtype = x.dtype
    x64 = x.astype(np.float64)
    w64 = weight.astype(np.float64)
    rms = np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps)
    out = (x64 / rms) * w64
    return out.astype(orig_dtype)


@register_kernel(
    "swiglu",
    backend=Backend.CPU,
    framework=Framework.NUMPY,
    priority=-100,
    dtypes=("fp64", "fp32", "bf16"),
    description="Reference SiLU(gate) * up activation",
)
def swiglu_ref(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Elementwise SwiGLU gating: SiLU(gate) * up."""
    orig_dtype = gate.dtype
    g = gate.astype(np.float64)
    u = up.astype(np.float64)
    sigmoid = 1.0 / (1.0 + np.exp(-g))
    out = (g * sigmoid) * u
    return out.astype(orig_dtype)


@register_kernel(
    "apply_rope",
    backend=Backend.CPU,
    framework=Framework.NUMPY,
    priority=-100,
    dtypes=("fp64", "fp32", "bf16"),
    description="Reference half-split Rotary Position Embedding (RoPE)",
)
def apply_rope_ref(
    q: np.ndarray,
    k: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply half-split RoPE to Q and K of shape [B, T, H, D].

    `cos` and `sin` have shape [T, D // 2] or broadcastable to [1, T, 1, D // 2].
    """
    orig_q_dtype, orig_k_dtype = q.dtype, k.dtype
    q64 = q.astype(np.float64)
    k64 = k.astype(np.float64)
    c = cos.astype(np.float64)
    s = sin.astype(np.float64)

    if c.ndim == 2:
        c = c[None, :, None, :]
        s = s[None, :, None, :]

    def _rotate(x: np.ndarray) -> np.ndarray:
        half = x.shape[-1] // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        return np.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1)

    return _rotate(q64).astype(orig_q_dtype), _rotate(k64).astype(orig_k_dtype)


@register_kernel(
    "causal_sdpa",
    backend=Backend.CPU,
    framework=Framework.NUMPY,
    priority=-100,
    dtypes=("fp64", "fp32", "bf16"),
    description="Reference causal scaled dot-product attention with GQA/MQA support",
)
def causal_sdpa_ref(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    scale: float | None = None,
) -> np.ndarray:
    """Reference causal attention for Q:[B, H_q, T_q, D], K/V:[B, H_kv, T_k, D]."""
    orig_dtype = q.dtype
    q64 = q.astype(np.float64)
    k64 = k.astype(np.float64)
    v64 = v.astype(np.float64)

    _, h_q, t_q, head_dim = q64.shape
    _, h_kv, t_k, _ = k64.shape
    if h_q % h_kv != 0:
        raise ValueError(f"h_q ({h_q}) must be divisible by h_kv ({h_kv})")

    if h_q != h_kv:
        repeats = h_q // h_kv
        k64 = np.repeat(k64, repeats, axis=1)
        v64 = np.repeat(v64, repeats, axis=1)

    inv_scale = (1.0 / math.sqrt(head_dim)) if scale is None else scale
    scores = np.matmul(q64, np.swapaxes(k64, -1, -2)) * inv_scale

    # Causal mask (supports prefill t_q == t_k and KV-cache decode t_q <= t_k)
    q_pos = np.arange(t_k - t_q, t_k)[:, None]
    k_pos = np.arange(t_k)[None, :]
    mask = k_pos <= q_pos
    scores = np.where(mask[None, None, :, :], scores, -np.inf)

    scores_max = np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores - scores_max)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    out = np.matmul(probs, v64)
    return out.astype(orig_dtype)


@register_kernel(
    "ring_rms_norm",
    backend=Backend.CPU,
    framework=Framework.NUMPY,
    priority=-100,
    dtypes=("fp64", "fp32", "bf16"),
    description="Reference float64-accumulated Ring-isolated RMSNorm",
)
def ring_rms_norm_ref(
    x: np.ndarray,
    ring_weights: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Ring-local RMSNorm for `x [..., C * D_ring]` with `ring_weights [C, D_ring]`."""
    orig_dtype = x.dtype
    c_rings, d_ring = ring_weights.shape
    x64 = x.reshape(*x.shape[:-1], c_rings, d_ring).astype(np.float64)
    w64 = ring_weights.astype(np.float64)
    inv_rms = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps)
    out = (x64 * inv_rms) * w64
    return out.reshape(x.shape).astype(orig_dtype)


@register_kernel(
    "quat_swiglu",
    backend=Backend.CPU,
    framework=Framework.NUMPY,
    priority=-100,
    dtypes=("fp64", "fp32", "bf16"),
    description="Reference float64-accumulated 4D Hamilton quaternion SwiGLU (0.5 * silu(u) *H v)",
)
def quat_swiglu_ref(uv: np.ndarray) -> np.ndarray:
    """Variance-preserving Hamilton quaternion activation on packed `uv [..., 2 * D]`."""
    orig_dtype = uv.dtype
    d_dim = uv.shape[-1] // 2
    if d_dim % 4 != 0:
        raise ValueError(f"quat_swiglu_ref requires D divisible by 4, got {d_dim}")
    u = uv[..., :d_dim].astype(np.float64)
    v = uv[..., d_dim:].astype(np.float64)
    a = (u / (1.0 + np.exp(-u))).reshape(*u.shape[:-1], d_dim // 4, 4)
    b = v.reshape(*v.shape[:-1], d_dim // 4, 4)
    a0, a1, a2, a3 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    b0, b1, b2, b3 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    out = 0.5 * np.stack(
        [
            a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
            a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
            a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
            a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
        ],
        axis=-1,
    )
    return out.reshape(*uv.shape[:-1], d_dim).astype(orig_dtype)


@register_kernel(
    "block_attn_res",
    backend=Backend.CPU,
    framework=Framework.NUMPY,
    priority=-100,
    dtypes=("fp64", "fp32", "bf16"),
    description="Reference float64-accumulated ring-isolated Block Attention Residual mix",
)
def block_attn_res_ref(
    sources: np.ndarray,
    q_weights: np.ndarray,
    gamma: np.ndarray,
    norm_weights: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Depth-wise attention over `sources [S, ..., C * D_ring]`.

    `q_weights`: `[C, D_ring]`, `gamma`: `[C]`, `norm_weights`: `[C, D_ring]`.
    """
    orig_dtype = sources.dtype
    c_rings, d_ring = norm_weights.shape
    v64 = sources.astype(np.float64)
    vr = v64.reshape(v64.shape[0], -1, c_rings, d_ring)
    inv_rms = 1.0 / np.sqrt(np.mean(vr * vr, axis=-1, keepdims=True) + eps)
    kr = vr * inv_rms * norm_weights.astype(np.float64)[None, None, :, :]
    q_eff = (q_weights.astype(np.float64) * gamma.astype(np.float64)[:, None])[None, None, :, :]
    logits = np.sum(kr * q_eff, axis=(-2, -1)) / math.sqrt(float(d_ring))
    logits = logits - np.max(logits, axis=0, keepdims=True)
    probs = np.exp(logits)
    probs = probs / np.sum(probs, axis=0, keepdims=True)
    out = np.sum(probs[:, :, None] * v64.reshape(v64.shape[0], -1, c_rings * d_ring), axis=0)
    return out.reshape(sources.shape[1:]).astype(orig_dtype)


@register_kernel(
    "interleaved_rope",
    backend=Backend.CPU,
    framework=Framework.NUMPY,
    priority=-100,
    dtypes=("fp64", "fp32", "bf16"),
    description="Reference float64-accumulated interleaved even/odd RoPE",
)
def interleaved_rope_ref(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Apply interleaved (even/odd) rotary embedding to `x [..., T, D]` with `cos/sin [T, D//2]`."""
    orig_dtype = x.dtype
    x64 = x.astype(np.float64)
    c = cos.astype(np.float64)
    s = sin.astype(np.float64)
    while c.ndim < x64.ndim:
        c = np.expand_dims(c, axis=0)
        s = np.expand_dims(s, axis=0)
    x1 = x64[..., ::2]
    x2 = x64[..., 1::2]
    out = np.empty_like(x64)
    out[..., ::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out.astype(orig_dtype)


@register_kernel(
    "linear_cross_entropy",
    backend=Backend.CPU,
    framework=Framework.NUMPY,
    priority=-100,
    dtypes=("fp64", "fp32", "bf16"),
    description="Reference float64-accumulated Linear + Cross-Entropy loss",
)
def linear_cross_entropy_ref(
    x: np.ndarray,
    weight: np.ndarray,
    targets: np.ndarray,
    ignore_index: int = -100,
) -> np.ndarray:
    """Compute mean cross-entropy loss of `x @ weight.T` against `targets`."""
    x2 = x.reshape(-1, x.shape[-1]).astype(np.float64)
    w2 = weight.astype(np.float64)
    y = targets.reshape(-1).astype(np.int64)
    valid = y != ignore_index
    if not np.any(valid):
        return np.asarray(0.0, dtype=np.float32)
    logits = x2[valid] @ w2.T
    m = np.max(logits, axis=-1, keepdims=True)
    lse = m.squeeze(-1) + np.log(np.sum(np.exp(logits - m), axis=-1))
    yv = y[valid]
    tgt_logits = logits[np.arange(yv.shape[0]), yv]
    return np.asarray(np.mean(lse - tgt_logits), dtype=np.float32)


@register_kernel(
    "sigreg_char_fn",
    backend=Backend.CPU,
    framework=Framework.NUMPY,
    priority=-100,
    dtypes=("fp64", "fp32"),
    description="Reference float64-accumulated characteristic-function isotropic Gaussian regularizer",
)
def sigreg_char_fn_ref(
    u: np.ndarray,
    t: np.ndarray,
    phi: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Compute isotropic Gaussian characteristic-function loss on projected `u [G, M, P]`."""
    u64 = u.astype(np.float64)
    x_t = u64[..., None] * t.astype(np.float64)
    c_err = np.mean(np.cos(x_t), axis=-3) - phi.astype(np.float64)
    s_mean = np.mean(np.sin(x_t), axis=-3)
    err = c_err * c_err + s_mean * s_mean
    return np.asarray(np.mean((err @ weights.astype(np.float64)) * float(u64.shape[-2])), dtype=np.float32)


@register_kernel(
    "grouped_gemm",
    backend=Backend.CPU,
    framework=Framework.NUMPY,
    priority=-100,
    dtypes=("fp64", "fp32", "bf16"),
    description="Reference float64-accumulated MoE grouped GEMM (X[s:e] @ W[e])",
)
def grouped_gemm_ref(
    x_sorted: np.ndarray,
    weights: np.ndarray,
    offs: np.ndarray,
) -> np.ndarray:
    """Compute grouped matrix multiplication `out[s:e] = x_sorted[s:e] @ weights[e]`."""
    orig_dtype = x_sorted.dtype
    m_tot, _k = x_sorted.shape
    e_cnt, _, n_dim = weights.shape
    out = np.zeros((m_tot, n_dim), dtype=np.float64)
    prev = 0
    for e in range(e_cnt):
        end = int(offs[e])
        if end > prev:
            out[prev:end] = x_sorted[prev:end].astype(np.float64) @ weights[e].astype(np.float64)
        prev = end
    return out.astype(orig_dtype)


@register_kernel(
    "fp8_linear",
    backend=Backend.CPU,
    framework=Framework.NUMPY,
    priority=-100,
    dtypes=("fp64", "fp32", "bf16"),
    description="Reference float64-accumulated Linear projection (X @ W^T)",
)
def fp8_linear_ref(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
) -> np.ndarray:
    """Reference linear projection `x @ weight.T (+ bias)` in float64."""
    orig_dtype = x.dtype
    out = x.astype(np.float64) @ weight.astype(np.float64).T
    if bias is not None:
        out = out + bias.astype(np.float64)
    return out.astype(orig_dtype)


@register_kernel(
    "symm_xxt",
    backend=Backend.CPU,
    framework=Framework.NUMPY,
    priority=-100,
    dtypes=("fp64", "fp32", "bf16"),
    description="Reference float64-accumulated batched symmetric Gram matrix (X @ X^T)",
)
def symm_xxt_ref(x: np.ndarray) -> np.ndarray:
    """Compute batched symmetric Gram matrix `X @ X^T` for `X [B, M, K]`."""
    orig_dtype = x.dtype
    x64 = x.astype(np.float64)
    out = np.matmul(x64, np.swapaxes(x64, -1, -2))
    return out.astype(orig_dtype)


@register_kernel(
    "polar_express",
    backend=Backend.CPU,
    framework=Framework.NUMPY,
    priority=-100,
    dtypes=("fp64", "fp32", "bf16"),
    description="Reference float64 Polar Express minimax polynomial matrix orthogonalization",
)
def polar_express_ref(
    grad_batch: np.ndarray,
    *,
    n_steps: int = 5,
    safety_factor: float = 1.01,
) -> np.ndarray:
    """Reference Polar Express (Amsel et al. 2025) orthogonalization on `[B, M, N]`."""
    raw = (
        (8.28721201814563, -23.595886519098837, 17.300387312530933),
        (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
        (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
        (3.3184196573706015, -2.488488024314874, 0.51004894012372),
        (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
        (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
        (1.8750014808534479, -1.2500016453999487, 0.3750001645474248),
    )
    orig_dtype = grad_batch.dtype
    transpose = grad_batch.shape[1] > grad_batch.shape[2]
    x = grad_batch.astype(np.float64)
    if transpose:
        x = np.swapaxes(x, 1, 2)
    norms = np.maximum(np.sqrt(np.sum(x * x, axis=(1, 2), keepdims=True)), 1e-7)
    x = x / (norms * float(safety_factor))
    n = max(1, min(int(n_steps), len(raw)))
    for i, (a_c, b_c, c_c) in enumerate(raw[:n]):
        if i < n - 1 and safety_factor != 1.0:
            a_c, b_c, c_c = a_c / safety_factor, b_c / (safety_factor**3), c_c / (safety_factor**5)
        a = np.matmul(x, np.swapaxes(x, 1, 2))
        b = b_c * a + c_c * np.matmul(a, a)
        x = a_c * x + np.matmul(b, x)
    if transpose:
        x = np.swapaxes(x, 1, 2)
    return x.astype(orig_dtype)


def _quat_mul_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a0, a1, a2, a3 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    b0, b1, b2, b3 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
            a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
            a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
            a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
        ],
        axis=-1,
    )


def _quat_conj_np(q: np.ndarray) -> np.ndarray:
    return np.stack([q[..., 0], -q[..., 1], -q[..., 2], -q[..., 3]], axis=-1)


@register_kernel(
    "pin4_ring_rms_norm",
    backend=Backend.CPU,
    framework=Framework.NUMPY,
    priority=-100,
    dtypes=("fp64", "fp32", "bf16"),
    description="Reference float64 RingRMSNorm fused with zero-GEMM Pin(4) chiral reflection + odd shift",
)
def pin4_ring_rms_norm_ref(
    x: np.ndarray,
    ring_weights: np.ndarray,
    v_raw: np.ndarray,
    w_raw: np.ndarray,
    c_ref: np.ndarray,
    c_odd: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Ring-local RMSNorm fused with exact `Pin(4)` chiral `M_2(H)` reflection + odd shift.

    Args:
        x: `[..., C * D_ring]` with `D_ring % 16 == 0` (`M_ring = D_ring // 16`).
        ring_weights: `[C, D_ring]`.
        v_raw: `[C, M_ring, 4]` reflection quaternion directions (unit-normalized internally).
        w_raw: `[C, M_ring, 4]` odd-shift quaternion directions (unit-normalized internally).
        c_ref: `[C, M_ring]` zero-init residual reflection gates.
        c_odd: `[C, M_ring]` zero-init residual odd-shift gates.
    """
    orig_dtype = x.dtype
    c_rings, d_ring = ring_weights.shape
    if d_ring % 16 != 0:
        raise ValueError(f"pin4_ring_rms_norm_ref requires d_ring % 16 == 0, got {d_ring}")
    m_ring = d_ring // 16

    x64 = x.reshape(*x.shape[:-1], c_rings, d_ring).astype(np.float64)
    w64 = ring_weights.astype(np.float64)
    inv_rms = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + float(eps))
    y64 = (x64 * inv_rms) * w64

    # Reshape into M_2(H) chiral sectors: [..., C, M_ring, 4_sectors(LL, LR, RL, RR), 4]
    y_sec = y64.reshape(*x.shape[:-1], c_rings, m_ring, 4, 4)
    ll, lr, rl, rr = y_sec[..., 0, :], y_sec[..., 1, :], y_sec[..., 2, :], y_sec[..., 3, :]

    v64 = v_raw.astype(np.float64)
    v_u = v64 / np.maximum(np.linalg.norm(v64, axis=-1, keepdims=True), 1e-6)
    v_c = _quat_conj_np(v_u)

    w_q64 = w_raw.astype(np.float64)
    w_u = w_q64 / np.maximum(np.linalg.norm(w_q64, axis=-1, keepdims=True), 1e-6)
    w_c = _quat_conj_np(w_u)

    ref_ll = _quat_mul_np(_quat_mul_np(v_u, rr), v_c)
    ref_lr = _quat_mul_np(_quat_mul_np(v_u, rl), v_u)
    ref_rl = _quat_mul_np(_quat_mul_np(v_c, lr), v_c)
    ref_rr = _quat_mul_np(_quat_mul_np(v_c, ll), v_u)
    ref_y = np.stack([ref_ll, ref_lr, ref_rl, ref_rr], axis=-2)

    odd_ll = _quat_mul_np(w_u, rl)
    odd_lr = _quat_mul_np(w_u, rr)
    odd_rl = _quat_mul_np(w_c, ll)
    odd_rr = _quat_mul_np(w_c, lr)
    odd_y = np.stack([odd_ll, odd_lr, odd_rl, odd_rr], axis=-2)

    cr = c_ref.astype(np.float64)[..., None, None]
    co = c_odd.astype(np.float64)[..., None, None]
    out = y_sec + cr * ref_y + co * odd_y
    return out.reshape(x.shape).astype(orig_dtype)


@register_kernel(
    "canon_dwconv1d_silu_add",
    backend=Backend.CPU,
    framework=Framework.NUMPY,
    priority=-100,
    dtypes=("fp64", "fp32", "bf16"),
    description="Reference float64 causal depthwise short-conv with SiLU + per-ring residual gate",
)
def canon_dwconv1d_silu_add_ref(
    x: np.ndarray,
    cw: np.ndarray,
    conv_alpha: np.ndarray,
    d_ring: int,
) -> np.ndarray:
    """Reference `x + conv_alpha * SiLU(CausalDWConv1d(x, cw))` on `[B, T, C*D_ring]`."""
    orig_dtype = x.dtype
    b_size, t_len, d_tot = x.shape
    c_rings = d_tot // int(d_ring)
    k_sz = cw.shape[-1]
    x64 = x.astype(np.float64)
    w64 = cw.reshape(d_tot, k_sz).astype(np.float64)
    ca64 = conv_alpha.reshape(c_rings).astype(np.float64)
    ca_d = np.repeat(ca64, int(d_ring))

    conv = np.zeros((b_size, t_len, d_tot), dtype=np.float64)
    for k in range(k_sz):
        lag = k_sz - 1 - k
        if lag == 0:
            conv += x64 * w64[:, k]
        elif lag < t_len:
            conv[:, lag:, :] += x64[:, :-lag, :] * w64[:, k]
    silu_c = conv / (1.0 + np.exp(-conv))
    out = x64 + silu_c * ca_d[None, None, :]
    return out.astype(orig_dtype)


@register_kernel(
    "spin4_rotate_heads",
    backend=Backend.CPU,
    framework=Framework.NUMPY,
    priority=-100,
    dtypes=("fp64", "fp32", "bf16"),
    description="Reference float64 Spin(4) SU(2)_L x SU(2)_R dynamic quaternion head rotation",
)
def spin4_rotate_heads_ref(
    x: np.ndarray,
    q_dyn: np.ndarray,
    h_rope: int,
    conjugate: bool = False,
) -> np.ndarray:
    """Apply `SU(2)_L x SU(2)_R` quaternion rotation to trailing heads `[h_rope:]` of `x`.

    Args:
        x: `[B, G, H, T, D]` where `D % 8 == 0` (`D // 4` packed quaternions per head).
        q_dyn: `[B, G, H_sp_kv, T, D]` packed unit quaternions (`(H - h_rope) % H_sp_kv == 0`).
        h_rope: Number of leading RoPE heads left unmodified.
        conjugate: If `True`, apply inverse `conj(q_dyn) * x` (parallel-transport unwind).
    """
    orig_dtype = x.dtype
    b_sz, g_cnt, h_tot, t_len, d_head = x.shape
    h_sp = h_tot - int(h_rope)
    h_sp_kv = q_dyn.shape[2]
    rep = h_sp // h_sp_kv
    out = x.astype(np.float64).copy()
    q64 = q_dyn.astype(np.float64).reshape(b_sz, g_cnt, h_sp_kv, t_len, d_head // 4, 4)
    if conjugate:
        q64 = _quat_conj_np(q64)
    if rep != 1:
        q64 = np.repeat(q64, rep, axis=2)
    x_sp = out[:, :, h_rope:].reshape(b_sz, g_cnt, h_sp, t_len, d_head // 4, 4)
    out[:, :, h_rope:] = _quat_mul_np(q64, x_sp).reshape(b_sz, g_cnt, h_sp, t_len, d_head)
    return out.astype(orig_dtype)


@register_kernel(
    "quat_prefix_scan",
    backend=Backend.CPU,
    framework=Framework.NUMPY,
    priority=-100,
    dtypes=("fp64", "fp32", "bf16"),
    description="Reference float64 non-abelian SU(2) left-accumulated quaternion prefix product",
)
def quat_prefix_scan_ref(d: np.ndarray) -> np.ndarray:
    """Compute exact path-ordered product `P[..., t, :, :] = d[..., t] * ... * d[..., 0]`.

    Args:
        d: `[..., T, M, 4]` unit quaternions `(w, x, y, z)`.
    """
    orig_dtype = d.dtype
    d64 = d.astype(np.float64)
    t_len = d64.shape[-3]
    out = np.empty_like(d64)
    if t_len == 0:
        return out.astype(orig_dtype)
    out[..., 0, :, :] = d64[..., 0, :, :]
    for t in range(1, t_len):
        out[..., t, :, :] = _quat_mul_np(d64[..., t, :, :], out[..., t - 1, :, :])
    return out.astype(orig_dtype)


def _apply_rotor_np(r: np.ndarray, x: np.ndarray, *, conjugate: bool = False) -> np.ndarray:
    """Left-multiply quaternion blocks of `x [..., D]` by rotors `r [..., R, 4]`."""
    d_dim = x.shape[-1]
    n_q = d_dim // 4
    n_r = r.shape[-2]
    if n_q % n_r != 0:
        raise ValueError(f"d_dim//4 ({n_q}) must be divisible by n_rotors ({n_r})")
    rep = n_q // n_r
    rq = _quat_conj_np(r) if conjugate else r
    if rep != 1:
        rq = np.repeat(rq, rep, axis=-2)
    xq = x.reshape(*x.shape[:-1], n_q, 4)
    return _quat_mul_np(rq, xq).reshape(*x.shape)


@register_kernel(
    "spin_delta_rule",
    backend=Backend.CPU,
    framework=Framework.NUMPY,
    priority=-100,
    dtypes=("fp64", "fp32", "bf16"),
    description="Reference float64 Bi-Covariant Gauge Spin(4)-DeltaNet recurrence",
)
def spin_delta_rule_ref(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    g: np.ndarray,
    beta: np.ndarray,
    d_rot: np.ndarray | None = None,
    c_rot: np.ndarray | None = None,
) -> np.ndarray:
    """Exact step-by-step float64 recurrence for Bi-Covariant Gauge `Spin(4)`-DeltaNet.

    State `S_t` (`[B, H, D_k, D_v]`, row-vector convention `y_t^T = q_t^T S_t`) evolves as:
        S_t = exp(g_t) * L(C_t) * (I - beta_t * k_t k_t^T) * S_{t-1} * L(D_t)^T
              + beta_t * k_t v_t^T
    Equivalently in column-vector state `M_t = S_t^T`:
        M_t = exp(g_t) * L(D_t) * M_{t-1} * L(C_t)^T * (I - beta_t * k_t k_t^T)
              + beta_t * v_t k_t^T

    Wait: notice the exact ordering of `(I - beta k k^T)` and `L(C_t)`:
    In row convention with `S_tilde_t = L(Q_t)^T S_t L(P_t)` where `Q_t = C_t Q_{t-1}` and
    `P_t = D_t P_{t-1}`, the recurrence is:
        S_t = exp(g_t) * (I - beta_t * k_t k_t^T) * L(C_t) * S_{t-1} * L(D_t)^T
              + beta_t * k_t v_t^T
        y_t = q_t^T S_t
    """
    orig_dtype = q.dtype
    q64 = q.astype(np.float64)
    k64 = k.astype(np.float64)
    v64 = v.astype(np.float64)
    g64 = g.astype(np.float64)
    b64 = beta.astype(np.float64)
    c64 = None if c_rot is None else c_rot.astype(np.float64)
    d64 = None if d_rot is None else d_rot.astype(np.float64)

    b_sz, h_cnt, t_len, d_k = q64.shape
    d_v = v64.shape[-1]
    state = np.zeros((b_sz, h_cnt, d_k, d_v), dtype=np.float64)
    out = np.empty((b_sz, h_cnt, t_len, d_v), dtype=np.float64)

    for t in range(t_len):
        s_rot = state
        # Left-rotate row (key) dimension of S_{t-1} by L(C_t)
        if c64 is not None:
            # S has shape [B, H, D_k, D_v]; apply L(C_t) along D_k (transpose -> last dim -> transpose back)
            s_rot = np.swapaxes(
                _apply_rotor_np(c64[:, :, t, :, :][:, :, None, :, :], np.swapaxes(s_rot, -1, -2)),
                -1,
                -2,
            )
        # Right-rotate col (value) dimension of S_{t-1} by L(D_t)^T (i.e. row-vectors rotated by L(D_t))
        if d64 is not None:
            s_rot = _apply_rotor_np(d64[:, :, t, :, :][:, :, None, :, :], s_rot)

        alpha_t = np.exp(g64[:, :, t])[:, :, None, None]
        s_dec = alpha_t * s_rot
        kt = k64[:, :, t, :]  # [B, H, D_k]
        vt = v64[:, :, t, :]  # [B, H, D_v]
        bt = b64[:, :, t][:, :, None]  # [B, H, 1]
        # Retrieve current prediction k_t^T S_dec -> [B, H, D_v]
        v_pred = np.einsum("bhk,bhkv->bhv", kt, s_dec)
        err = bt * (vt - v_pred)
        state = s_dec + np.einsum("bhk,bhv->bhkv", kt, err)
        out[:, :, t, :] = np.einsum("bhk,bhkv->bhv", q64[:, :, t, :], state)

    return out.astype(orig_dtype)


@register_kernel(
    "convnext1d_gated_norm",
    backend=Backend.CPU,
    framework=Framework.NUMPY,
    priority=-100,
    dtypes=("fp64", "fp32", "bf16"),
    description="Reference float64 Dual-Scale Strictly Causal ConvNeXt-1D + Cross-Pass Carry + RMSNorm + SiLU Gate",
)
def convnext1d_gated_norm_ref(
    uv: np.ndarray,
    w_fine: np.ndarray,
    w_med: np.ndarray,
    norm_w: np.ndarray,
    prev_h: np.ndarray | None = None,
    alpha_loop: float | np.ndarray = 0.0,
    *,
    med_dilation: int = 4,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact float64 reference for Dual-Scale Causal ConvNeXt-1D + Cross-Pass Carry + RMSNorm + SiLU.

    Args:
        uv: `[B, T, 2 * D]` packed `[u_gate, u_val]`.
        w_fine: `[D_fine, 1, K]` or `[D_fine, K]` causal depthwise filter (dilation 1).
        w_med: `[D_med, 1, K]` or `[D_med, K]` causal depthwise filter (dilation `med_dilation`).
        norm_w: `[D]` RMSNorm weights.
        prev_h: optional `[B, T, D]` prior-pass convolved state.
        alpha_loop: scalar gate (`tanh(alpha_loop) * prev_h`).
    Returns:
        `(y [B, T, D], h_conv [B, T, D])`.
    """
    orig_dtype = uv.dtype
    uv64 = uv.astype(np.float64)
    b_sz, t_len, two_d = uv64.shape
    d_mix = two_d // 2
    u_gate = uv64[..., :d_mix]
    u_val = uv64[..., d_mix:]

    d_fine = w_fine.shape[0]
    d_med = w_med.shape[0]
    k_sz = w_fine.shape[-1]
    wf = w_fine.reshape(d_fine, k_sz).astype(np.float64)
    wm = w_med.reshape(d_med, k_sz).astype(np.float64)
    nw = norm_w.astype(np.float64)

    h_conv = np.zeros((b_sz, t_len, d_mix), dtype=np.float64)
    for k in range(k_sz):
        tap = k_sz - 1 - k
        if k == 0:
            h_conv[:, :, :d_fine] += u_val[:, :, :d_fine] * wf[:, tap]
            h_conv[:, :, d_fine:] += u_val[:, :, d_fine:] * wm[:, tap]
        else:
            if k < t_len:
                h_conv[:, k:, :d_fine] += u_val[:, : t_len - k, :d_fine] * wf[:, tap]
            lag_m = k * int(med_dilation)
            if lag_m < t_len:
                h_conv[:, lag_m:, d_fine:] += u_val[:, : t_len - lag_m, d_fine:] * wm[:, tap]

    if prev_h is not None:
        gamma = float(np.tanh(np.asarray(alpha_loop, dtype=np.float64)).reshape(()))
        h_conv = h_conv + gamma * prev_h.astype(np.float64)

    rstd = 1.0 / np.sqrt(np.mean(h_conv * h_conv, axis=-1, keepdims=True) + float(eps))
    h_norm = h_conv * rstd * nw
    sg = 1.0 / (1.0 + np.exp(-u_gate))
    y = (u_gate * sg) * h_norm
    return y.astype(orig_dtype), h_conv.astype(orig_dtype)


@register_kernel(
    "flash_rpb_sink",
    backend=Backend.CPU,
    framework=Framework.NUMPY,
    priority=-100,
    dtypes=("fp64", "fp32", "bf16"),
    description="Reference float64 Causal GQA Attention + Rank-R Relative Position Bias + Sink Gate",
)
def flash_rpb_sink_ref(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    rs: np.ndarray,
    rpb_proj: np.ndarray,
    sinks: np.ndarray,
    *,
    sm_scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure NumPy reference for Causal GQA Attention + Rank-R Relative Position Bias + Sink Gate.

    Args:
        q: `[B, H, T, D]` query states.
        k: `[B, G, T, D]` key states (`H % G == 0`).
        v: `[B, G, T, D]` value states.
        rs: `[B, H, T, R]` per-head RPB query features.
        rpb_proj: `[R, max_rel]` relative-distance basis matrix (`T <= max_rel`).
        sinks: `[B, H, T]` attention sink logits (`out = attn_out * sigmoid(lse - sinks)`).
        sm_scale: softmax scale (defaults to `D ** -0.5`).
    """
    orig_dtype = q.dtype
    qf = np.asarray(q, dtype=np.float64)
    kf = np.asarray(k, dtype=np.float64)
    vf = np.asarray(v, dtype=np.float64)
    rsf = np.asarray(rs, dtype=np.float64)
    pf = np.asarray(rpb_proj, dtype=np.float64)
    sf = np.asarray(sinks, dtype=np.float64)

    _bsz, n_heads, seq_len, head_dim = qf.shape
    n_kv = kf.shape[1]
    gqa = n_heads // n_kv
    scale = (head_dim**-0.5) if sm_scale is None else float(sm_scale)

    k_rep = np.repeat(kf, gqa, axis=1)
    v_rep = np.repeat(vf, gqa, axis=1)
    rel = np.einsum("bhtr,rd->bhtd", rsf, pf)
    max_d = rel.shape[-1] - 1

    pos = np.arange(seq_len)
    dist = np.clip(pos[:, None] - pos[None, :], 0, max_d)
    causal = pos[:, None] >= pos[None, :]

    scores = np.matmul(qf, np.swapaxes(k_rep, -2, -1)) * scale
    scores = scores + rel[:, :, pos[:, None], dist]
    scores = np.where(causal[None, None, :, :], scores, -1e30)

    m_max = np.max(scores, axis=-1, keepdims=True)
    exp_s = np.where(causal[None, None, :, :], np.exp(scores - m_max), 0.0)
    sum_e = np.sum(exp_s, axis=-1, keepdims=True)
    lse = (m_max + np.log(np.maximum(sum_e, 1e-30))).squeeze(-1)
    probs = exp_s / np.maximum(sum_e, 1e-30)
    out_raw = np.matmul(probs, v_rep)
    gate = 1.0 / (1.0 + np.exp(-np.clip(lse - sf, -60.0, 60.0)))
    out = out_raw * gate[..., None]
    return out.astype(orig_dtype), lse.astype(np.float32)


@register_kernel(
    "short_conv_4tap",
    backend=Backend.CPU,
    framework=Framework.NUMPY,
    priority=-100,
    dtypes=("fp64", "fp32", "bf16"),
    description="Reference float64 4-tap causal depthwise ShortConv + residual / sqrt(5)",
)
def short_conv_4tap_ref(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Pure NumPy float64 reference for 4-tap causal depthwise conv + residual / sqrt(5)."""
    orig_dtype = x.dtype
    xf = np.asarray(x, dtype=np.float64)
    wf = np.asarray(weight, dtype=np.float64)  # [C, 1, 4]
    bsz, seq_len, c_dim = xf.shape
    xp = np.zeros((bsz, seq_len + 3, c_dim), dtype=np.float64)
    xp[:, 3:, :] = xf
    y = (
        xp[:, 3:, :] * wf[:, 0, 3]
        + xp[:, 2:-1, :] * wf[:, 0, 2]
        + xp[:, 1:-2, :] * wf[:, 0, 1]
        + xp[:, :-3, :] * wf[:, 0, 0]
        + xf
    ) * (5.0**-0.5)
    return y.astype(orig_dtype)


@register_kernel(
    "multi_query_block_attn_res",
    backend=Backend.CPU,
    framework=Framework.NUMPY,
    priority=-100,
    dtypes=("fp64", "fp32", "bf16"),
    description="Reference float64 Multi-Query Block/Message Attention Residual over pre-normalized blocks + partial",
)
def multi_query_block_attn_res_ref(
    normed_blocks: np.ndarray,
    partial: np.ndarray,
    query: np.ndarray,
    *,
    eps: float = 1e-6,
) -> np.ndarray:
    """Pure NumPy float64 reference for multi-query Block/Message Attention Residual."""
    orig_dtype = normed_blocks.dtype
    nb = np.asarray(normed_blocks, dtype=np.float64)
    ph = np.asarray(partial, dtype=np.float64)
    q = np.asarray(query, dtype=np.float64).reshape(-1, nb.shape[-1])
    d_dim = nb.shape[-1]
    p_norm = ph / np.sqrt(np.mean(ph * ph, axis=-1, keepdims=True) + float(eps))
    k = np.concatenate([nb, p_norm[..., None, :]], axis=-2)
    scores = np.einsum("...sd,qd->...qs", k, q) * (d_dim**-0.5)
    m = np.max(scores, axis=-1, keepdims=True)
    ex = np.exp(scores - m)
    w = ex / np.sum(ex, axis=-1, keepdims=True)
    out = np.einsum("...qs,...sd->...qd", w, k)
    return out.astype(orig_dtype)


@register_kernel(
    "nvfp4_linear",
    backend=Backend.CPU,
    framework=Framework.NUMPY,
    priority=-100,
    dtypes=("fp64", "fp32", "bf16"),
    description="Reference float64 linear projection (`x @ weight^T + bias`) for Blackwell sm_120 NVFP4 parity",
)
def nvfp4_linear_ref(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
) -> np.ndarray:
    """Exact float64 linear reference for `nvfp4_linear` (`x @ weight^T + bias`)."""
    return fp8_linear_ref(x, weight, bias)


@register_kernel(
    "grouped_gemm_nvfp4_gather",
    backend=Backend.CPU,
    framework=Framework.NUMPY,
    priority=-100,
    dtypes=("fp64", "fp32", "bf16"),
    description="Reference float64 gather grouped GEMM (`x_unique[gather_idx] @ weights[e]`) for NVFP4 MoE parity",
)
def grouped_gemm_nvfp4_gather_ref(
    x_unique: np.ndarray,
    gather_idx: np.ndarray,
    _inv_perm_2d: np.ndarray,
    weights: np.ndarray,
    offs: np.ndarray,
) -> np.ndarray:
    """Exact float64 gather grouped GEMM reference for `grouped_gemm_nvfp4_gather`."""
    x_sorted = np.asarray(x_unique)[np.asarray(gather_idx, dtype=np.int64)]
    return grouped_gemm_ref(x_sorted, weights, offs)


@register_kernel(
    "softcap_lse_gather",
    backend=Backend.CPU,
    framework=Framework.NUMPY,
    priority=-100,
    dtypes=("fp64", "fp32", "bf16"),
    description="Reference float64 Softcapped LogSumExp + Target Logit Gather over optional padded vocab/seq",
)
def softcap_lse_gather_ref(
    logits: np.ndarray,
    targets: np.ndarray,
    *,
    softcap: float = 30.0,
    n_valid_vocab: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure NumPy float64 reference returning `(logz_v [B, T_real], z_y [B, T_real])`."""
    t_real = int(targets.shape[1])
    v_pad = int(logits.shape[-1])
    v_valid = v_pad if (n_valid_vocab is None or n_valid_vocab <= 0) else min(int(n_valid_vocab), v_pad)
    x = np.asarray(logits[:, :t_real, :v_valid], dtype=np.float64)
    u = float(softcap) * np.tanh(x / float(softcap)) if float(softcap) > 0.0 else x
    m = np.max(u, axis=-1, keepdims=True)
    logz_v = (m.squeeze(-1) + np.log(np.sum(np.exp(u - m), axis=-1))).astype(np.float32)
    y = np.asarray(targets, dtype=np.int64)
    y_valid = (y >= 0) & (y < v_valid)
    y_safe = np.where(y_valid, y, 0)
    z_y = np.take_along_axis(u, y_safe[..., None], axis=-1).squeeze(-1)
    z_y = np.where(y_valid, z_y, 0.0).astype(np.float32)
    return logz_v, z_y
