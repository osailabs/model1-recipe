"""Hybrid Local Sliding-Window / Global Full Attention with p-RoPE, QK/V-Norm & Global K=V.

Supports:
  - Local sliding-window layers (full standard RoPE, separate K/V projections)
  - Global full-attention layers (Proportional RoPE / p-RoPE with NoPE tail, wider head_dim,
    optional K=V sharing reusing pre-RoPE K as V with scale-free V-Norm)
  - Optional Layer-0 Value Residual (`v0` blend on local layers)
  - Ring-isolated I/O and growable GQA head groups for exact 0.0 zero-shock progressive growth
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp

from experiments.arch_v1.config import ArchV1Config
from experiments.arch_v1.primitives import apply_partial_rope, rms_norm, rotary_cos_sin

Array = jax.Array
KVCache = tuple[Array, Array]  # (k, v) each [B, n_head_groups, kv_heads_per_group, T, head_dim]


def build_causal_attn_mask(
    q_len: int,
    kv_len: int,
    *,
    sliding_window: int | None = None,
    past_len: int = 0,
) -> Array:
    """Return boolean mask `[1, 1, q_len, kv_len]` where True permits attention."""
    q_pos = jnp.arange(past_len, past_len + q_len)[:, None]
    k_pos = jnp.arange(kv_len)[None, :]
    mask = k_pos <= q_pos
    if sliding_window is not None:
        mask = mask & ((q_pos - k_pos) < sliding_window)
    return mask[None, None, :, :]


def init_attention_params(
    key: Array,
    cfg: ArchV1Config,
    *,
    is_global: bool,
    layer_scale: float = 1.0,
) -> dict[str, Any]:
    """Initialize hybrid attention parameters for a single decoder layer."""
    k_q, k_k, k_v, k_o = jax.random.split(key, 4)

    n_hg = cfg.n_head_groups
    n_rings = cfg.n_rings
    d_ring = cfg.d_ring
    h_per_g = cfg.n_heads_per_group
    kv_per_g = cfg.global_kv_heads_per_group if is_global else cfg.n_kv_heads_per_group
    head_dim = cfg.global_head_dim if is_global else cfg.head_dim
    k_eq_v = is_global and cfg.global_k_eq_v

    q_out = h_per_g * head_dim
    kv_out = kv_per_g * head_dim
    in_std = 0.02
    out_std = 0.02 * layer_scale

    params: dict[str, Any] = {
        "q_w": jax.random.normal(k_q, (n_hg, n_rings, d_ring, q_out), dtype=jnp.float32) * in_std,
        "k_w": jax.random.normal(k_k, (n_hg, n_rings, d_ring, kv_out), dtype=jnp.float32) * in_std,
        "o_w": jax.random.normal(k_o, (n_hg, q_out, n_rings, d_ring), dtype=jnp.float32) * out_std,
        "in_alpha": jnp.ones((n_rings,), dtype=jnp.float32),
        "out_alpha": jnp.ones((n_rings,), dtype=jnp.float32),
        "group_alpha": jnp.ones((n_hg,), dtype=jnp.float32),
    }
    if not k_eq_v:
        params["v_w"] = (
            jax.random.normal(k_v, (n_hg, n_rings, d_ring, kv_out), dtype=jnp.float32) * in_std
        )
    if cfg.qk_norm:
        params["q_norm"] = jnp.ones((head_dim,), dtype=jnp.float32)
        params["k_norm"] = jnp.ones((head_dim,), dtype=jnp.float32)
    if cfg.use_value_residual and not is_global:
        # Initialized around sigmoid(-2.2) ~= 0.10 so v0 residual starts gentle
        params["v_res_logit"] = jnp.array(-2.2, dtype=jnp.float32)

    return params


def apply_hybrid_attention(
    x: Array,
    params: dict[str, Any],
    cfg: ArchV1Config,
    *,
    is_global: bool,
    past_kv: KVCache | None = None,
    v0_ref: Array | None = None,
) -> tuple[Array, KVCache, Array]:
    """Run hybrid local/global GQA with p-RoPE, QK/V-Norm, optional K=V sharing & v0 skip.

    Returns:
        out: `[B, T, n_rings * d_ring]`
        present_kv: `(k, v)` each `[B, n_head_groups, kv_heads_per_group, kv_len, head_dim]`
        v_cur: current step's normalized V `[B, n_head_groups, kv_heads_per_group, T, head_dim]`
    """
    b_size, t_len, _ = x.shape
    orig_dtype = x.dtype

    n_hg, n_rings, d_ring, _ = params["q_w"].shape
    h_per_g = cfg.n_heads_per_group
    kv_per_g = cfg.global_kv_heads_per_group if is_global else cfg.n_kv_heads_per_group
    head_dim = cfg.global_head_dim if is_global else cfg.head_dim
    k_eq_v = is_global and cfg.global_k_eq_v
    sliding_window = None if is_global else cfg.sliding_window_size

    # Apply per-ring input gate (0.0 for newly grown width rings -> exact 0.0 Step-0 drift)
    xr = x.reshape(b_size, t_len, n_rings, d_ring) * params["in_alpha"].astype(orig_dtype)[
        None, None, :, None
    ]

    q_flat = jnp.einsum("btcd,gcdo->btgo", xr, params["q_w"].astype(orig_dtype))
    k_flat = jnp.einsum("btcd,gcdo->btgo", xr, params["k_w"].astype(orig_dtype))
    if k_eq_v:
        # Global K=V sharing: reuse pre-norm, pre-RoPE K projection as V
        v_flat = k_flat
    else:
        v_flat = jnp.einsum("btcd,gcdo->btgo", xr, params["v_w"].astype(orig_dtype))

    # Reshape to [B, n_hg, heads_per_g, T, head_dim]
    q = q_flat.reshape(b_size, t_len, n_hg, h_per_g, head_dim).transpose(0, 2, 3, 1, 4)
    k = k_flat.reshape(b_size, t_len, n_hg, kv_per_g, head_dim).transpose(0, 2, 3, 1, 4)
    v = v_flat.reshape(b_size, t_len, n_hg, kv_per_g, head_dim).transpose(0, 2, 3, 1, 4)

    if cfg.qk_norm:
        q = rms_norm(q, params["q_norm"], eps=cfg.rms_norm_eps)
        k = rms_norm(k, params["k_norm"], eps=cfg.rms_norm_eps)
        # Scale-free V-Norm (no learned affine weight)
        v = rms_norm(v, None, eps=cfg.rms_norm_eps)
        attn_scale = 1.0
    else:
        attn_scale = 1.0 / math.sqrt(float(head_dim))

    # Optional Layer-0 Value Residual on local layers with matching head geometry
    v_cur = v
    if (
        cfg.use_value_residual
        and not is_global
        and v0_ref is not None
        and "v_res_logit" in params
        and v0_ref.shape == v.shape
    ):
        lam = jax.nn.sigmoid(params["v_res_logit"].astype(jnp.float32)).astype(orig_dtype)
        v = (1.0 - lam) * v + lam * v0_ref.astype(orig_dtype)

    past_len = past_kv[0].shape[3] if past_kv is not None else 0
    positions = jnp.arange(past_len, past_len + t_len, dtype=jnp.int32)
    cos, sin = rotary_cos_sin(
        positions,
        head_dim=head_dim,
        theta=cfg.global_rope_theta if is_global else cfg.local_rope_theta,
        partial_rotary_factor=cfg.global_partial_rotary_factor if is_global else 1.0,
    )

    # Flatten (n_hg, heads) -> H for RoPE and attention
    q_h = apply_partial_rope(q.reshape(b_size, n_hg * h_per_g, t_len, head_dim), cos, sin)
    k_h = apply_partial_rope(k.reshape(b_size, n_hg * kv_per_g, t_len, head_dim), cos, sin)
    k = k_h.reshape(b_size, n_hg, kv_per_g, t_len, head_dim)

    if past_kv is not None:
        k = jnp.concatenate([past_kv[0], k], axis=3)
        v = jnp.concatenate([past_kv[1], v], axis=3)
    present_kv: KVCache = (k, v)

    kv_len = k.shape[3]
    repeats = h_per_g // kv_per_g
    k_rep = jnp.repeat(k, repeats, axis=2).reshape(b_size, n_hg * h_per_g, kv_len, head_dim)
    v_rep = jnp.repeat(v, repeats, axis=2).reshape(b_size, n_hg * h_per_g, kv_len, head_dim)

    # Scaled dot-product attention computed in float32 softmax for cross-backend numerical parity
    scores = jnp.einsum("bhtd,bhsd->bhts", q_h.astype(jnp.float32), k_rep.astype(jnp.float32))
    scores = scores * attn_scale
    mask = build_causal_attn_mask(t_len, kv_len, sliding_window=sliding_window, past_len=past_len)
    scores = jnp.where(mask, scores, jnp.float32(-1e30))
    probs = jax.nn.softmax(scores, axis=-1)
    ctx = jnp.einsum("bhts,bhsd->bhtd", probs, v_rep.astype(jnp.float32)).astype(orig_dtype)

    # [B, n_hg, h_per_g, T, head_dim] -> [B, T, n_hg, h_per_g * head_dim]
    ctx_g = ctx.reshape(b_size, n_hg, h_per_g, t_len, head_dim).transpose(0, 3, 1, 2, 4)
    ctx_g = ctx_g.reshape(b_size, t_len, n_hg, h_per_g * head_dim)

    # Apply per-head-group gate and per-ring output gate
    ctx_g = ctx_g * params["group_alpha"].astype(orig_dtype)[None, None, :, None]
    out_r = jnp.einsum("btgi,gicd->btcd", ctx_g, params["o_w"].astype(orig_dtype))
    out_r = out_r * params["out_alpha"].astype(orig_dtype)[None, None, :, None]
    return out_r.reshape(b_size, t_len, n_rings * d_ring), present_kv, v_cur
