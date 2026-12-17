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
