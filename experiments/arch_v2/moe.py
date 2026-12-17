"""QuatGP / SwiGLU Sparse MoE + Shared Expert + Aux-Free Router Bias + Host-RAM Offload for `arch_v2`."""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp

from experiments.arch_v2.config import ArchV2Config
from experiments.arch_v2.primitives import gated_mlp_act
from model1.runtime.offload import ExpertOffloadStore

Array = jax.Array


def init_moe_params(key: Array, cfg: ArchV2Config, *, layer_scale: float) -> dict[str, Any]:
    """Initialize routed experts, always-active shared expert, and cosine ring router."""
    k_r, k_eg, k_eu, k_ed, k_sg, k_su, k_sd = jax.random.split(key, 7)
    d_in = float(cfg.d_model)
    d_e = cfg.moe_intermediate_dim
    d_s = cfg.shared_intermediate_dim
    e_cnt = cfg.num_experts

    params: dict[str, Any] = {
        "router_w": jax.random.normal(k_r, (cfg.n_rings, cfg.d_ring, e_cnt), dtype=jnp.float32)
        / math.sqrt(float(cfg.d_ring)),
        "router_beta": jnp.full((cfg.n_rings,), 1.0 / float(cfg.n_rings), dtype=jnp.float32),
        "router_bias": jnp.zeros((e_cnt,), dtype=jnp.float32),
        "w_gate": jax.random.normal(k_eg, (e_cnt, cfg.n_rings, cfg.d_ring, d_e), dtype=jnp.float32)
        / math.sqrt(d_in),
        "w_up": jax.random.normal(k_eu, (e_cnt, cfg.n_rings, cfg.d_ring, d_e), dtype=jnp.float32)
        / math.sqrt(d_in),
        "w_down": jax.random.normal(k_ed, (e_cnt, d_e, cfg.n_rings, cfg.d_ring), dtype=jnp.float32)
        * (layer_scale / math.sqrt(float(d_e))),
    }
    if cfg.use_shared_expert:
        params["shared_w_gate"] = (
            jax.random.normal(k_sg, (cfg.n_rings, cfg.d_ring, d_s), dtype=jnp.float32) / math.sqrt(d_in)
        )
        params["shared_w_up"] = (
            jax.random.normal(k_su, (cfg.n_rings, cfg.d_ring, d_s), dtype=jnp.float32) / math.sqrt(d_in)
        )
        params["shared_w_down"] = (
            jax.random.normal(k_sd, (d_s, cfg.n_rings, cfg.d_ring), dtype=jnp.float32)
            * (layer_scale / math.sqrt(float(d_s)))
        )
    return params


def _cosine_ring_router_logits(x: Array, params: dict[str, Any], cfg: ArchV2Config) -> Array:
    b_size, t_len, _ = x.shape
    xr = x.reshape(b_size, t_len, cfg.n_rings, cfg.d_ring).astype(jnp.float32)
    rw = params["router_w"].astype(jnp.float32)

    xr_u = xr * jax.lax.rsqrt(jnp.sum(xr * xr, axis=-1, keepdims=True) + 1e-8)
    rw_u = rw * jax.lax.rsqrt(jnp.sum(rw * rw, axis=1, keepdims=True) + 1e-8)

    ring_cos = jnp.einsum("btcr,cre->btce", xr_u, rw_u)
    beta = params["router_beta"].astype(jnp.float32)
    beta_norm = jnp.sum(jnp.abs(beta))
    scale = jnp.minimum(1.0, cfg.router_temp_cap / (beta_norm + 1e-8))
    beta_bounded = beta * scale
    return jnp.einsum("btce,c->bte", ring_cos, beta_bounded)


def _route_tokens(
    x: Array, params: dict[str, Any], cfg: ArchV2Config
) -> tuple[Array, Array, Array]:
    logits = _cosine_ring_router_logits(x, params, cfg)
    probs = jax.nn.softmax(logits, axis=-1)
    biased = probs + params["router_bias"].astype(jnp.float32)[None, None, :]
    _, topk_idx = jax.lax.top_k(biased, cfg.num_experts_per_tok)
    topk_w = jnp.take_along_axis(probs, topk_idx, axis=-1)
    if cfg.norm_topk_prob:
        topk_w = topk_w / (jnp.sum(topk_w, axis=-1, keepdims=True) + 1e-8)

    one_hot = jax.nn.one_hot(topk_idx, cfg.num_experts, dtype=jnp.float32)
    load = jnp.mean(jnp.sum(one_hot, axis=-2), axis=(0, 1))
    return topk_idx, topk_w.astype(x.dtype), load


def _apply_shared_expert(x: Array, params: dict[str, Any], cfg: ArchV2Config) -> Array:
    if not cfg.use_shared_expert:
        return jnp.zeros_like(x)
    b_size, t_len, _ = x.shape
    xr = x.reshape(b_size, t_len, cfg.n_rings, cfg.d_ring)
    gate = jnp.einsum("btcr,crd->btd", xr, params["shared_w_gate"].astype(x.dtype))
    up = jnp.einsum("btcr,crd->btd", xr, params["shared_w_up"].astype(x.dtype))
    act = gated_mlp_act(gate, up, cfg.mlp_mode)
    out_r = jnp.einsum("btd,dcr->btcr", act, params["shared_w_down"].astype(x.dtype))
    return out_r.reshape(b_size, t_len, cfg.d_model)


def _apply_routed_ragged_dot(
    x_flat: Array,
    topk_idx_flat: Array,
    topk_w_flat: Array,
    params: dict[str, Any],
    cfg: ArchV2Config,
) -> Array:
    n_tok, d_model = x_flat.shape
    k = cfg.num_experts_per_tok
    e_cnt = cfg.num_experts
    d_e = cfg.moe_intermediate_dim
    dtype = x_flat.dtype

    w_gate = params["w_gate"].reshape(e_cnt, d_model, d_e).astype(dtype)
    w_up = params["w_up"].reshape(e_cnt, d_model, d_e).astype(dtype)
    w_down = params["w_down"].reshape(e_cnt, d_e, d_model).astype(dtype)

    flat_e = topk_idx_flat.reshape(-1)
    flat_w = topk_w_flat.reshape(-1)
    flat_tok = jnp.repeat(jnp.arange(n_tok, dtype=jnp.int32), k)

    order = jnp.argsort(flat_e, stable=True)
    sorted_e = flat_e[order]
    sorted_tok = flat_tok[order]
    sorted_w = flat_w[order]
    x_sorted = x_flat[sorted_tok]

    group_sizes = jnp.bincount(sorted_e, length=e_cnt).astype(jnp.int32)
    gate = jax.lax.ragged_dot(x_sorted, w_gate, group_sizes)
    up = jax.lax.ragged_dot(x_sorted, w_up, group_sizes)
    act = gated_mlp_act(gate, up, cfg.mlp_mode)
    y_sorted = jax.lax.ragged_dot(act, w_down, group_sizes) * sorted_w[:, None]

    out = jnp.zeros((n_tok, d_model), dtype=jnp.float32)
    out = out.at[sorted_tok].add(y_sorted.astype(jnp.float32))
    return out.astype(dtype)


def _apply_routed_dense_einsum(
    x_flat: Array,
    topk_idx_flat: Array,
    topk_w_flat: Array,
    params: dict[str, Any],
    cfg: ArchV2Config,
) -> Array:
    d_model = x_flat.shape[1]
    e_cnt = cfg.num_experts
    d_e = cfg.moe_intermediate_dim
    dtype = x_flat.dtype

    w_gate = params["w_gate"].reshape(e_cnt, d_model, d_e).astype(dtype)
    w_up = params["w_up"].reshape(e_cnt, d_model, d_e).astype(dtype)
    w_down = params["w_down"].reshape(e_cnt, d_e, d_model).astype(dtype)

    gate_all = jnp.einsum("nd,edk->nek", x_flat, w_gate)
    up_all = jnp.einsum("nd,edk->nek", x_flat, w_up)
    act_all = gated_mlp_act(gate_all, up_all, cfg.mlp_mode)
    y_all = jnp.einsum("nek,ekd->ned", act_all, w_down)

    one_hot = jax.nn.one_hot(topk_idx_flat, e_cnt, dtype=jnp.float32)
    weights = jnp.einsum("nk,nke->ne", topk_w_flat.astype(jnp.float32), one_hot)
    out = jnp.einsum("ned,ne->nd", y_all.astype(jnp.float32), weights)
    return out.astype(dtype)


def apply_sparse_moe(x: Array, params: dict[str, Any], cfg: ArchV2Config) -> tuple[Array, Array]:
    """Run Sparse MoE + Shared Expert, returning `(output [B, T, D], expert_load [E])`."""
    b_size, t_len, d_model = x.shape
    topk_idx, topk_w, load = _route_tokens(x, params, cfg)

    x_flat = x.reshape(b_size * t_len, d_model)
    idx_flat = topk_idx.reshape(b_size * t_len, cfg.num_experts_per_tok)
    w_flat = topk_w.reshape(b_size * t_len, cfg.num_experts_per_tok)

    if cfg.moe_dispatch == "ragged_dot":
        routed = _apply_routed_ragged_dot(x_flat, idx_flat, w_flat, params, cfg)
    else:
        routed = _apply_routed_dense_einsum(x_flat, idx_flat, w_flat, params, cfg)

    routed = routed.reshape(b_size, t_len, d_model)
    shared = _apply_shared_expert(x, params, cfg)
    return routed + shared, load


def apply_offloaded_sparse_moe(
    x: Array,
    layer_id: str,
    router_and_shared_params: dict[str, Any],
    store: ExpertOffloadStore,
    cfg: ArchV2Config,
) -> tuple[Array, Array]:
    """Execute Sparse MoE by staging only active routed experts from host-RAM LRU cache."""
    b_size, t_len, d_model = x.shape
    topk_idx, topk_w, load = _route_tokens(x, router_and_shared_params, cfg)
    x_flat = x.reshape(b_size * t_len, d_model)
    idx_flat = topk_idx.reshape(b_size * t_len, cfg.num_experts_per_tok)
    w_flat = topk_w.reshape(b_size * t_len, cfg.num_experts_per_tok)

    active_ids = sorted({int(e) for e in jax.device_get(idx_flat).ravel().tolist()})
    staged = store.fetch_experts(layer_id, active_ids)

    out_flat = jnp.zeros((b_size * t_len, d_model), dtype=jnp.float32)
    for eid in active_ids:
        ep = staged[eid]
        wg = jnp.asarray(ep["w_gate"], dtype=x.dtype).reshape(d_model, cfg.moe_intermediate_dim)
        wu = jnp.asarray(ep["w_up"], dtype=x.dtype).reshape(d_model, cfg.moe_intermediate_dim)
        wd = jnp.asarray(ep["w_down"], dtype=x.dtype).reshape(cfg.moe_intermediate_dim, d_model)
        mask = idx_flat == eid
        token_weights = jnp.sum(jnp.where(mask, w_flat, 0.0), axis=-1)
        act = gated_mlp_act(x_flat @ wg, x_flat @ wu, cfg.mlp_mode)
        out_flat = out_flat + ((act @ wd) * token_weights[:, None]).astype(jnp.float32)

    routed = out_flat.astype(x.dtype).reshape(b_size, t_len, d_model)
    shared = _apply_shared_expert(x, router_and_shared_params, cfg)
    return routed + shared, load


def update_router_bias(
    router_bias: Array,
    expert_load: Array,
    cfg: ArchV2Config,
) -> Array:
    """Auxiliary-free load-balancing update (post-step, zero LM gradient distortion)."""
    target = float(cfg.num_experts_per_tok) / float(cfg.num_experts)
    delta = jnp.sign(target - expert_load.astype(jnp.float32)) * float(cfg.router_bias_update_rate)
    return jnp.clip(router_bias.astype(jnp.float32) + delta, -cfg.router_bias_clamp, cfg.router_bias_clamp)
