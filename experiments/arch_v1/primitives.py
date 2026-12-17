"""Core JAX mathematical primitives for `arch_v1`.

Includes:
  - Ring-isolated RMSNorm (`ring_rms_norm`) guaranteeing exact 0.0 drift under width growth
  - Hamilton quaternion geometric-product gating (`quat_mul`, `quat_swiglu`) + `swiglu`
  - Standard RoPE & Proportional RoPE (`p-RoPE` with unrotated NoPE tail)
  - Block Attention Residuals (`block_attn_res`) with ring-isolated depth-attention queries
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp

Array = jax.Array


def rms_norm(x: Array, weight: Array | None, eps: float = 1e-6) -> Array:
    """Standard RMSNorm computed in float32 for numerical stability."""
    orig_dtype = x.dtype
    xf = x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
    y = xf * inv_rms
    if weight is not None:
        y = y * weight.astype(jnp.float32)
    return y.astype(orig_dtype)


def ring_rms_norm(x: Array, ring_weights: Array, eps: float = 1e-6) -> Array:
    """Ring-local RMSNorm: each width ring `c` normalizes strictly over its own `d_ring` channels.

    Args:
        x: Tensor of shape `[..., n_rings * d_ring]`.
        ring_weights: Scale parameters of shape `[n_rings, d_ring]`.
    """
    n_rings, d_ring = ring_weights.shape
    orig_shape = x.shape
    orig_dtype = x.dtype
    xr = x.reshape(*orig_shape[:-1], n_rings, d_ring).astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(xr * xr, axis=-1, keepdims=True) + eps)
    yr = xr * inv_rms * ring_weights.astype(jnp.float32)
    return yr.reshape(orig_shape).astype(orig_dtype)


def quat_mul(a: Array, b: Array) -> Array:
    """Exact Hamilton quaternion product over trailing 4-channel groups `[..., 4]`."""
    a0, a1, a2, a3 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    b0, b1, b2, b3 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return jnp.stack(
        (
            a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
            a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
            a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
            a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
        ),
        axis=-1,
    )


def quat_swiglu(gate: Array, up: Array) -> Array:
    """Variance-preserving quaternion-gated activation: `0.5 * quat_mul(silu(gate), up)`.

    Costs 0 extra parameters and 0 extra GEMMs relative to SwiGLU while introducing
    non-commutative 4-channel rotational coupling.
    """
    orig_shape = gate.shape
    orig_dtype = gate.dtype
    a = jax.nn.silu(gate.astype(jnp.float32)).reshape(*orig_shape[:-1], -1, 4)
    b = up.astype(jnp.float32).reshape(*orig_shape[:-1], -1, 4)
    out = 0.5 * quat_mul(a, b)
    return out.reshape(orig_shape).astype(orig_dtype)


def swiglu(gate: Array, up: Array) -> Array:
    """Standard elementwise SwiGLU activation: `silu(gate) * up`."""
    orig_dtype = gate.dtype
    out = jax.nn.silu(gate.astype(jnp.float32)) * up.astype(jnp.float32)
    return out.astype(orig_dtype)


def apply_gated_activation(gate: Array, up: Array, mlp_mode: str) -> Array:
    if mlp_mode == "quat_gp":
        return quat_swiglu(gate, up)
    if mlp_mode == "swiglu":
        return swiglu(gate, up)
    raise ValueError(f"Unsupported mlp_mode={mlp_mode!r}")


def rotary_cos_sin(
    positions: Array,
    head_dim: int,
    theta: float,
    partial_rotary_factor: float = 1.0,
) -> tuple[Array, Array]:
    """Compute `(cos, sin)` of shape `[..., T, rotary_dim // 2]` for RoPE or p-RoPE."""
    rotary_dim = int(head_dim * partial_rotary_factor)
    rotary_dim = max(2, rotary_dim - (rotary_dim % 2))
    idx = jnp.arange(0, rotary_dim, 2, dtype=jnp.float32)
    inv_freq = 1.0 / (theta ** (idx / float(rotary_dim)))
    angles = positions.astype(jnp.float32)[..., None] * inv_freq
    return jnp.cos(angles), jnp.sin(angles)


def apply_partial_rope(x: Array, cos: Array, sin: Array) -> Array:
    """Apply half-split rotary embedding to the leading `rotary_dim` slice; keep tail as NoPE.

    Args:
        x: `[B, H, T, D]` tensor.
        cos, sin: `[T, rotary_dim // 2]` or `[B, T, rotary_dim // 2]` tensors.
    """
    orig_dtype = x.dtype
    half = cos.shape[-1]
    rotary_dim = half * 2
    x_rot = x[..., :rotary_dim].astype(jnp.float32)
    x_pass = x[..., rotary_dim:]

    c = cos.astype(jnp.float32)
    s = sin.astype(jnp.float32)
    if c.ndim == 2:
        c = c[None, None, :, :]
        s = s[None, None, :, :]
    elif c.ndim == 3:
        c = c[:, None, :, :]
        s = s[:, None, :, :]

    x1 = x_rot[..., :half]
    x2 = x_rot[..., half:]
    rotated = jnp.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1).astype(orig_dtype)
    if rotary_dim == x.shape[-1]:
        return rotated
    return jnp.concatenate([rotated, x_pass], axis=-1)


def init_block_attn_res_params(n_rings: int, d_ring: int) -> dict[str, Array]:
    """Initialize a ring-isolated depth-wise Attention Residual gate."""
    return {
        # Zero-init pseudo-query so initial depth weights are strictly uniform
        "query": jnp.zeros((n_rings, d_ring), dtype=jnp.float32),
        "key_norm": jnp.ones((n_rings, d_ring), dtype=jnp.float32),
        # Ring importance scale: 1.0 for active rings, 0.0 when appending grown rings
        "ring_gamma": jnp.ones((n_rings,), dtype=jnp.float32),
    }


def apply_block_attn_res(
    states: list[Array],
    params: dict[str, Array],
    eps: float = 1e-6,
) -> Array:
    """Compute depth-wise softmax aggregation over preceding block representations.

    Ring-isolated score:
        logit_i = sum_c ring_gamma[c] * <query[c], RingRMSNorm(v_i)[c]> / sqrt(d_ring)
        alpha_i = softmax_i(logit_i)
        out     = sum_i alpha_i * v_i

    Guarantees exact 0.0 drift on existing rings when new width rings are added with
    `ring_gamma[new] == 0`.
    """
    if len(states) == 1:
        return states[0]

    values = jnp.stack(states, axis=0)  # [N, B, T, n_rings * d_ring]
    n_rings, d_ring = params["query"].shape
    keys = ring_rms_norm(values, params["key_norm"], eps=eps)
    keys_r = keys.reshape(values.shape[0], values.shape[1], values.shape[2], n_rings, d_ring)

    q_weighted = params["query"].astype(jnp.float32) * params["ring_gamma"].astype(jnp.float32)[:, None]
    logits = jnp.einsum("cd,nbtcd->nbt", q_weighted, keys_r.astype(jnp.float32)) / math.sqrt(float(d_ring))
    weights = jax.nn.softmax(logits, axis=0).astype(values.dtype)
    return jnp.einsum("nbt,nbtd->btd", weights, values)


def softcap_logits(logits: Array, cap: float | None) -> Array:
    if cap is None:
        return logits
    c = float(cap)
    return jnp.tanh(logits / c) * c


def ring_weighted_linear_in(
    x: Array,
    weight_per_ring: Array,
    in_alpha: Array,
) -> Array:
    """Project ring-factored trunk `[..., n_rings * d_ring]` -> `[..., d_out]` with per-ring gates.

    Args:
        x: `[..., n_rings * d_ring]`
        weight_per_ring: `[n_rings, d_ring, d_out]`
        in_alpha: `[n_rings]` (0.0 for newly grown rings -> exact 0.0 Step-0 drift)
    """
    n_rings, d_ring, _ = weight_per_ring.shape
    xr = x.reshape(*x.shape[:-1], n_rings, d_ring)
    w_eff = weight_per_ring * in_alpha.astype(weight_per_ring.dtype)[:, None, None]
    return jnp.einsum("...cd,cdo->...o", xr, w_eff)


def ring_weighted_linear_out(
    h: Array,
    weight_per_ring: Array,
    out_alpha: Array,
) -> Array:
    """Project `[..., d_in]` -> ring-factored trunk `[..., n_rings * d_ring]` with per-ring gates."""
    n_rings, _, d_ring = weight_per_ring.shape
    w_eff = weight_per_ring * out_alpha.astype(weight_per_ring.dtype)[:, None, None]
    yr = jnp.einsum("...i,cid->...cd", h, w_eff)
    return yr.reshape(*h.shape[:-1], n_rings * d_ring)


def count_params(tree: Any) -> int:
    """Count total scalar elements in any JAX pytree."""
    return int(sum(int(leaf.size) for leaf in jax.tree_util.tree_leaves(tree)))
