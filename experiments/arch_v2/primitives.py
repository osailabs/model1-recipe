"""Core JAX math primitives for `arch_v2` (Ring RMSNorm, p-RoPE, Block AttnRes, QuatGP)."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

Array = jax.Array


def rms_norm(x: Array, weight: Array | None = None, eps: float = 1e-6) -> Array:
    """Standard RMSNorm computed in FP32 and cast back to input dtype."""
    orig_dtype = x.dtype
    xf = x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
    y = xf * inv_rms
    if weight is not None:
        y = y * weight.astype(jnp.float32)
    return y.astype(orig_dtype)


def layer_norm(
    x: Array,
    weight: Array | None = None,
    bias: Array | None = None,
    eps: float = 1e-6,
) -> Array:
    """FP32-accumulated LayerNorm for JEPA latent space normalization."""
    orig_dtype = x.dtype
    xf = x.astype(jnp.float32)
    mean = jnp.mean(xf, axis=-1, keepdims=True)
    var = jnp.mean((xf - mean) ** 2, axis=-1, keepdims=True)
    y = (xf - mean) * jax.lax.rsqrt(var + eps)
    if weight is not None:
        y = y * weight.astype(jnp.float32)
    if bias is not None:
        y = y + bias.astype(jnp.float32)
    return y.astype(orig_dtype)


def ring_rms_norm(x: Array, weight: Array, eps: float = 1e-6) -> Array:
    """Ring-isolated RMSNorm over `x [..., n_rings * d_ring]` with `weight [n_rings, d_ring]`."""
    n_rings, d_ring = weight.shape
    orig_shape = x.shape
    orig_dtype = x.dtype
    xr = x.reshape(*orig_shape[:-1], n_rings, d_ring).astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(xr * xr, axis=-1, keepdims=True) + eps)
    yr = xr * inv_rms * weight.astype(jnp.float32)
    return yr.reshape(orig_shape).astype(orig_dtype)


def softcap_logits(logits: Array, cap: float | None) -> Array:
    """Smooth tanh logit soft-capping."""
    if cap is None or cap <= 0.0:
        return logits
    c = jnp.asarray(cap, dtype=jnp.float32)
    return (jnp.tanh(logits.astype(jnp.float32) / c) * c).astype(logits.dtype)


def apply_partial_rope(
    x: Array,
    positions: Array,
    *,
    theta: float,
    rotary_factor: float = 1.0,
) -> Array:
    """Apply standard RoPE (`rotary_factor=1.0`) or Proportional RoPE (`p-RoPE`, e.g. `0.25`).

    `x`: `[B, T, H, D]`, `positions`: `[T]` (or `[B, T]`).
    """
    head_dim = x.shape[-1]
    rot_dim = round(head_dim * rotary_factor)
    rot_dim = max(0, min(head_dim, rot_dim - (rot_dim % 2)))
    if rot_dim == 0:
        return x

    half = rot_dim // 2
    inv_freq = 1.0 / (theta ** (jnp.arange(0, rot_dim, 2, dtype=jnp.float32) / float(rot_dim)))
    pos = positions.astype(jnp.float32)
    if pos.ndim == 1:
        angles = pos[None, :, None, None] * inv_freq[None, None, None, :]
    else:
        angles = pos[:, :, None, None] * inv_freq[None, None, None, :]

    cos = jnp.cos(angles).astype(x.dtype)
    sin = jnp.sin(angles).astype(x.dtype)

    x_rot = x[..., :rot_dim]
    x1 = x_rot[..., :half]
    x2 = x_rot[..., half:]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    y_rot = jnp.concatenate([y1, y2], axis=-1)

    if rot_dim == head_dim:
        return y_rot
    return jnp.concatenate([y_rot, x[..., rot_dim:]], axis=-1)


def init_block_attn_res_params(n_rings: int, d_ring: int) -> dict[str, Array]:
    """Zero-initialized ring-isolated Block Attention Residuals pseudo-query & norm."""
    return {
        "query": jnp.zeros((n_rings, d_ring), dtype=jnp.float32),
        "norm_weight": jnp.ones((n_rings, d_ring), dtype=jnp.float32),
    }


def apply_block_attn_res(
    candidates: list[Array],
    params: dict[str, Array],
    eps: float = 1e-6,
) -> Array:
    """Depth-wise softmax attention over completed block states + active partial sum."""
    if len(candidates) == 1:
        return candidates[0]

    q = params["query"]  # [n_rings, d_ring]
    nw = params["norm_weight"]  # [n_rings, d_ring]
    n_rings, d_ring = q.shape
    orig_dtype = candidates[0].dtype

    v = jnp.stack(candidates, axis=0)  # [N, B, T, D]
    n_cands, b_size, t_len, d_model = v.shape
    vr = v.reshape(n_cands, b_size, t_len, n_rings, d_ring).astype(jnp.float32)

    inv_rms = jax.lax.rsqrt(jnp.mean(vr * vr, axis=-1, keepdims=True) + eps)
    kr = vr * inv_rms * nw.astype(jnp.float32)[None, None, None, :, :]

    logits = jnp.einsum("cd,nbtcd->nbtc", q.astype(jnp.float32), kr)
    weights = jax.nn.softmax(logits, axis=0)
    out_r = jnp.einsum("nbtc,nbtcd->btcd", weights, vr)
    return out_r.reshape(b_size, t_len, d_model).astype(orig_dtype)


def quat_gp_gate(gate: Array, up: Array) -> Array:
    """Variance-preserving Hamilton quaternion gating (`0.5 * quat_mul(silu(gate), up)`)."""
    if gate.shape[-1] % 4 != 0:
        raise ValueError(f"quat_gp_gate requires last dim divisible by 4, got {gate.shape[-1]}")

    a = jax.nn.silu(gate.astype(jnp.float32))
    b = up.astype(jnp.float32)
    ar, ai, aj, ak = jnp.split(a, 4, axis=-1)
    br, bi, bj, bk = jnp.split(b, 4, axis=-1)

    yr = ar * br - ai * bi - aj * bj - ak * bk
    yi = ar * bi + ai * br + aj * bk - ak * bj
    yj = ar * bj - ai * bk + aj * br + ak * bi
    yk = ar * bk + ai * bj - aj * bi + ak * br
    return (0.5 * jnp.concatenate([yr, yi, yj, yk], axis=-1)).astype(gate.dtype)


def gated_mlp_act(gate: Array, up: Array, mode: str) -> Array:
    """Unified gated MLP nonlinearity (`quat_gp` or `swiglu`)."""
    if mode == "quat_gp":
        return quat_gp_gate(gate, up)
    if mode == "swiglu":
        return (jax.nn.silu(gate.astype(jnp.float32)) * up.astype(jnp.float32)).astype(gate.dtype)
    raise ValueError(f"Unknown mlp_mode={mode!r}")


def tree_zeros_like(tree: Any) -> Any:
    return jax.tree_util.tree_map(jnp.zeros_like, tree)
