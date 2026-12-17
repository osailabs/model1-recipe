"""Causal Hybrid Encoder Attention, Decoder Local Self-Attention & Shared Cross-KV Memory for `arch_v2`."""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from experiments.arch_v2.config import ArchV2Config
from experiments.arch_v2.primitives import apply_partial_rope, rms_norm

Array = jax.Array


@dataclass
class KVCache:
    """Per-layer incremental KV cache `[B, T_cache, H_kv, D]`."""

    k: Array
    v: Array


@dataclass
class CausalMemoryCache:
    """Shared Encoder -> Decoder Cross-Attention KV Memory (projected once from Causal Encoder).

    Slot 0 is always a learnable Causal Null/Sink KV with `end_pos = -1`, guaranteeing
    strict causality and zero NaNs even for `memory_stride > 1` at early positions `t < S - 1`.
    """

    k: Array  # [B, 1 + M, H_kv_g, D_g]
    v: Array  # [B, 1 + M, H_kv_g, D_g]
    end_pos: Array  # [1 + M] int32 causal visibility boundary


def _repeat_kv(x: Array, n_rep: int) -> Array:
    if n_rep == 1:
        return x
    return jnp.repeat(x, n_rep, axis=2)


def _scaled_dot_product_attention(
    q: Array,
    k: Array,
    v: Array,
    *,
    mask: Array,
    scale: float,
) -> Array:
    """Explicit static-shape SDPA (`q:[B,Tq,H,D]`, `k,v:[B,Tk,H,D]`, `mask:[Tq,Tk]`)."""
    scores = jnp.einsum("bthd,bshd->bhts", q.astype(jnp.float32), k.astype(jnp.float32)) * scale
    neg_inf = jnp.asarray(-1e9, dtype=jnp.float32)
    scores = jnp.where(mask[None, None, :, :], scores, neg_inf)
    probs = jax.nn.softmax(scores, axis=-1)
    out = jnp.einsum("bhts,bshd->bthd", probs, v.astype(jnp.float32))
    return out.astype(q.dtype)


def init_self_attention_params(
    key: Array,
    cfg: ArchV2Config,
    *,
    is_global: bool,
    layer_scale: float,
) -> dict[str, Array]:
    """Initialize Encoder (local or global) or Decoder (local) GQA self-attention parameters."""
    k_q, k_k, k_v, k_o = jax.random.split(key, 4)
    n_groups = cfg.n_head_groups
    h_per_g = cfg.n_heads_per_group
    kv_per_g = cfg.global_kv_heads_per_group if is_global else cfg.n_kv_heads_per_group
    h_dim = cfg.global_head_dim if is_global else cfg.head_dim
    d_in = float(cfg.d_model)
    d_out = float(n_groups * h_per_g * h_dim)

    params: dict[str, Array] = {
        "w_q": jax.random.normal(k_q, (cfg.n_rings, cfg.d_ring, n_groups, h_per_g, h_dim), dtype=jnp.float32)
        / math.sqrt(d_in),
        "w_k": jax.random.normal(k_k, (cfg.n_rings, cfg.d_ring, n_groups, kv_per_g, h_dim), dtype=jnp.float32)
        / math.sqrt(d_in),
        "w_o": jax.random.normal(k_o, (n_groups, h_per_g, h_dim, cfg.n_rings, cfg.d_ring), dtype=jnp.float32)
        * (layer_scale / math.sqrt(d_out)),
        "q_norm": jnp.ones((h_dim,), dtype=jnp.float32),
        "k_norm": jnp.ones((h_dim,), dtype=jnp.float32),
    }
    if not (is_global and cfg.global_k_eq_v):
        params["w_v"] = (
            jax.random.normal(k_v, (cfg.n_rings, cfg.d_ring, n_groups, kv_per_g, h_dim), dtype=jnp.float32)
            / math.sqrt(d_in)
        )
    if (not is_global) and cfg.use_value_residual:
        params["v_res_lambda"] = jnp.array(0.0, dtype=jnp.float32)
    return params


def apply_causal_self_attention(
    x: Array,
    params: dict[str, Array],
    cfg: ArchV2Config,
    *,
    is_global: bool,
    sliding_window: int,
    past_kv: KVCache | None = None,
    v0_ref: Array | None = None,
) -> tuple[Array, KVCache, Array]:
    """Strictly causal GQA self-attention with QK-Norm, scale-free V-Norm, RoPE/p-RoPE."""
    b_size, t_len, _ = x.shape
    xr = x.reshape(b_size, t_len, cfg.n_rings, cfg.d_ring)

    q = jnp.einsum("btcr,crghd->btghd", xr, params["w_q"].astype(x.dtype))
    k = jnp.einsum("btcr,crgkd->btgkd", xr, params["w_k"].astype(x.dtype))
    if is_global and cfg.global_k_eq_v:
        v = k
    else:
        v = jnp.einsum("btcr,crgkd->btgkd", xr, params["w_v"].astype(x.dtype))

    n_groups = q.shape[2]
    h_per_g = q.shape[3]
    kv_per_g = k.shape[3]
    h_dim = q.shape[4]

    q = q.reshape(b_size, t_len, n_groups * h_per_g, h_dim)
    k = k.reshape(b_size, t_len, n_groups * kv_per_g, h_dim)
    v = v.reshape(b_size, t_len, n_groups * kv_per_g, h_dim)

    v_raw = v
    if (not is_global) and (v0_ref is not None) and ("v_res_lambda" in params):
        lam = jax.nn.sigmoid(params["v_res_lambda"]).astype(v.dtype)
        v = (1.0 - lam) * v + lam * v0_ref.astype(v.dtype)

    if cfg.qk_norm:
        q = rms_norm(q, params["q_norm"], eps=cfg.rms_norm_eps)
        k = rms_norm(k, params["k_norm"], eps=cfg.rms_norm_eps)
        v = rms_norm(v, None, eps=cfg.rms_norm_eps)

    past_len = 0 if past_kv is None else past_kv.k.shape[1]
    positions = jnp.arange(past_len, past_len + t_len, dtype=jnp.int32)
    if is_global:
        q = apply_partial_rope(
            q, positions, theta=cfg.global_rope_theta, rotary_factor=cfg.global_partial_rotary_factor
        )
        k = apply_partial_rope(
            k, positions, theta=cfg.global_rope_theta, rotary_factor=cfg.global_partial_rotary_factor
        )
    else:
        q = apply_partial_rope(q, positions, theta=cfg.local_rope_theta, rotary_factor=1.0)
        k = apply_partial_rope(k, positions, theta=cfg.local_rope_theta, rotary_factor=1.0)

    if past_kv is not None:
        k_full = jnp.concatenate([past_kv.k, k], axis=1)
        v_full = jnp.concatenate([past_kv.v, v], axis=1)
    else:
        k_full = k
        v_full = v

    present_kv = KVCache(k=k_full, v=v_full)
    t_total = k_full.shape[1]

    n_rep = h_per_g // kv_per_g
    k_rep = _repeat_kv(k_full, n_rep)
    v_rep = _repeat_kv(v_full, n_rep)

    q_pos = jnp.arange(past_len, past_len + t_len, dtype=jnp.int32)[:, None]
    k_pos = jnp.arange(0, t_total, dtype=jnp.int32)[None, :]
    mask = k_pos <= q_pos
    if not is_global:
        mask = mask & ((q_pos - k_pos) < sliding_window)

    scale = 1.0 if cfg.qk_norm else (1.0 / math.sqrt(float(h_dim)))
    attn_out = _scaled_dot_product_attention(q, k_rep, v_rep, mask=mask, scale=scale)
    attn_out_g = attn_out.reshape(b_size, t_len, n_groups, h_per_g, h_dim)
    out_r = jnp.einsum("btghd,ghdcr->btcr", attn_out_g, params["w_o"].astype(x.dtype))
    return out_r.reshape(b_size, t_len, cfg.d_model), present_kv, v_raw


def init_memory_projector_params(key: Array, cfg: ArchV2Config) -> dict[str, Array]:
    """Initialize Shared Encoder -> Decoder Cross-KV Memory projector + Causal Null/Sink slot."""
    k_k, k_v, k_pool, k_nk = jax.random.split(key, 4)
    n_groups = cfg.n_head_groups
    kv_per_g = cfg.global_kv_heads_per_group
    h_dim = cfg.global_head_dim
    d_in = float(cfg.d_model)

    params: dict[str, Array] = {
        "w_k": jax.random.normal(k_k, (cfg.n_rings, cfg.d_ring, n_groups, kv_per_g, h_dim), dtype=jnp.float32)
        / math.sqrt(d_in),
        "k_norm": jnp.ones((h_dim,), dtype=jnp.float32),
        # Learnable Causal Null/Sink memory slot (end_pos = -1, always valid -> zero NaNs for stride > 1)
        "null_k": jax.random.normal(k_nk, (1, 1, n_groups * kv_per_g, h_dim), dtype=jnp.float32) * 0.02,
        "null_v": jnp.zeros((1, 1, n_groups * kv_per_g, h_dim), dtype=jnp.float32),
    }
    if not cfg.cross_kv_k_eq_v:
        params["w_v"] = (
            jax.random.normal(k_v, (cfg.n_rings, cfg.d_ring, n_groups, kv_per_g, h_dim), dtype=jnp.float32)
            / math.sqrt(d_in)
        )
    if cfg.memory_stride > 1:
        params["chunk_pool_query"] = (
            jax.random.normal(k_pool, (cfg.d_model,), dtype=jnp.float32) / math.sqrt(d_in)
        )
    return params


def project_encoder_cross_kv(
    enc_hidden: Array,
    params: dict[str, Array],
    cfg: ArchV2Config,
) -> CausalMemoryCache:
    """Project Causal Encoder output ONCE into Shared Cross-KV Memory (`[B, 1+M, H_kv_g, D_g]`).

    If `cfg.memory_stride == 1`: token-aligned slots (`end_pos = [0, 1, ..., T-1]`).
    If `cfg.memory_stride = S > 1`: causal attentive chunk pooling over complete blocks
    `[m*S, (m+1)*S)` with `end_pos[m] = (m+1)*S - 1` (strictly causal, zero future leakage!).
    """
    b_size, t_enc, d_model = enc_hidden.shape
    stride = cfg.memory_stride
    dtype = enc_hidden.dtype

    if stride == 1:
        pooled = enc_hidden
        chunk_end_pos = jnp.arange(t_enc, dtype=jnp.int32)
    else:
        n_chunks = t_enc // stride
        if n_chunks > 0:
            usable = enc_hidden[:, : n_chunks * stride, :].reshape(b_size, n_chunks, stride, d_model)
            u_norm = rms_norm(usable, None, eps=cfg.rms_norm_eps).astype(jnp.float32)
            q_pool = params["chunk_pool_query"].astype(jnp.float32)
            logits = jnp.einsum("bmsd,d->bms", u_norm, q_pool)
            weights = jax.nn.softmax(logits, axis=2)
            pooled = jnp.einsum("bms,bmsd->bmd", weights, usable.astype(jnp.float32)).astype(dtype)
            chunk_end_pos = (jnp.arange(n_chunks, dtype=jnp.int32) + 1) * stride - 1
        else:
            pooled = jnp.zeros((b_size, 0, d_model), dtype=dtype)
            chunk_end_pos = jnp.zeros((0,), dtype=jnp.int32)

    m_len = pooled.shape[1]
    n_groups = cfg.n_head_groups
    kv_per_g = cfg.global_kv_heads_per_group
    h_dim = cfg.global_head_dim
    h_kv = n_groups * kv_per_g

    null_k = jnp.broadcast_to(params["null_k"].astype(dtype), (b_size, 1, h_kv, h_dim))
    null_v = jnp.broadcast_to(params["null_v"].astype(dtype), (b_size, 1, h_kv, h_dim))
    if cfg.qk_norm:
        null_k = rms_norm(null_k, params["k_norm"], eps=cfg.rms_norm_eps)
    null_pos = jnp.array([-1], dtype=jnp.int32)

    if m_len == 0:
        return CausalMemoryCache(k=null_k, v=null_v, end_pos=null_pos)

    pr = pooled.reshape(b_size, m_len, cfg.n_rings, cfg.d_ring)
    k = jnp.einsum("bmcr,crgkd->bmgkd", pr, params["w_k"].astype(dtype)).reshape(b_size, m_len, h_kv, h_dim)
    if cfg.cross_kv_k_eq_v:
        v = k
    else:
        v = jnp.einsum("bmcr,crgkd->bmgkd", pr, params["w_v"].astype(dtype)).reshape(b_size, m_len, h_kv, h_dim)

    if cfg.qk_norm:
        k = rms_norm(k, params["k_norm"], eps=cfg.rms_norm_eps)
        v = rms_norm(v, None, eps=cfg.rms_norm_eps)

    # Apply p-RoPE to chunk keys at their causal boundary position (null sink stays unrotated)
    k = apply_partial_rope(
        k, chunk_end_pos, theta=cfg.global_rope_theta, rotary_factor=cfg.global_partial_rotary_factor
    )
    k_all = jnp.concatenate([null_k, k], axis=1)
    v_all = jnp.concatenate([null_v, v], axis=1)
    pos_all = jnp.concatenate([null_pos, chunk_end_pos], axis=0)
    return CausalMemoryCache(k=k_all, v=v_all, end_pos=pos_all)


def init_cross_attention_params(
    key: Array,
    cfg: ArchV2Config,
    *,
    layer_scale: float,
) -> dict[str, Array]:
    """Initialize lightweight Decoder Cross-Attention (Q & O only — K/V come from Shared Memory!)."""
    k_q, k_o = jax.random.split(key, 2)
    n_groups = cfg.n_head_groups
    h_per_g = cfg.n_heads_per_group
    h_dim = cfg.global_head_dim
    d_in = float(cfg.d_model)
    d_out = float(n_groups * h_per_g * h_dim)
    return {
        "w_q": jax.random.normal(k_q, (cfg.n_rings, cfg.d_ring, n_groups, h_per_g, h_dim), dtype=jnp.float32)
        / math.sqrt(d_in),
        "w_o": jax.random.normal(k_o, (n_groups, h_per_g, h_dim, cfg.n_rings, cfg.d_ring), dtype=jnp.float32)
        * (layer_scale / math.sqrt(d_out)),
        "q_norm": jnp.ones((h_dim,), dtype=jnp.float32),
    }


def apply_causal_cross_attention(
    x: Array,
    memory: CausalMemoryCache,
    params: dict[str, Array],
    cfg: ArchV2Config,
    *,
    q_positions: Array,
    causal_cross: bool = True,
) -> Array:
    """Strictly-causal (or full-prompt seq2seq) Cross-Attention to Shared Encoder Memory."""
    b_size, t_dec, _ = x.shape
    xr = x.reshape(b_size, t_dec, cfg.n_rings, cfg.d_ring)

    q = jnp.einsum("btcr,crghd->btghd", xr, params["w_q"].astype(x.dtype))
    n_groups = q.shape[2]
    h_per_g = q.shape[3]
    h_dim = q.shape[4]
    q = q.reshape(b_size, t_dec, n_groups * h_per_g, h_dim)

    if cfg.qk_norm:
        q = rms_norm(q, params["q_norm"], eps=cfg.rms_norm_eps)

    q = apply_partial_rope(
        q, q_positions, theta=cfg.global_rope_theta, rotary_factor=cfg.global_partial_rotary_factor
    )

    kv_per_g = cfg.global_kv_heads_per_group
    n_rep = h_per_g // kv_per_g
    k_rep = _repeat_kv(memory.k.astype(x.dtype), n_rep)
    v_rep = _repeat_kv(memory.v.astype(x.dtype), n_rep)

    if causal_cross:
        # Strict causal visibility: decoder token at q_pos may only read encoder slots with end_pos <= q_pos.
        # Slot 0 has end_pos = -1, so it is ALWAYS visible (zero NaNs guaranteed!).
        mask = memory.end_pos[None, :] <= q_positions[:, None]
    else:
        # Conditional seq2seq mode: prompt encoding is already complete; all prompt memory slots visible.
        mask = jnp.ones((t_dec, memory.end_pos.shape[0]), dtype=jnp.bool_)

    scale = 1.0 if cfg.qk_norm else (1.0 / math.sqrt(float(h_dim)))
    out = _scaled_dot_product_attention(q, k_rep, v_rep, mask=mask, scale=scale)
    out_g = out.reshape(b_size, t_dec, n_groups, h_per_g, h_dim)
    out_r = jnp.einsum("btghd,ghdcr->btcr", out_g, params["w_o"].astype(x.dtype))
    return out_r.reshape(b_size, t_dec, cfg.d_model)
