"""Sparse MoE with Quaternion-Gated Experts (QuatGP), Shared Expert & Auxiliary-Free Balancing.

Features:
  - Bounded cosine-normalized ring router (`sum(|beta_c|) <= router_temp_cap`)
  - Auxiliary-free load balancing via stop-grad `router_bias` (zero LM gradient distortion)
  - Static-shape `jax.lax.ragged_dot` grouped dispatch (plus `dense_einsum` parity backend)
  - Variance-preserving Hamilton quaternion gating (`quat_gp`) or `swiglu` ablation toggle
  - Always-active shared expert + ring-isolated I/O for exact 0.0 zero-shock width growth
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from experiments.arch_v1.config import ArchV1Config
from experiments.arch_v1.primitives import apply_gated_activation
from model1.runtime.offload import ExpertOffloadStore

Array = jax.Array


def init_moe_params(
    key: Array,
    cfg: ArchV1Config,
    *,
    layer_scale: float = 1.0,
) -> dict[str, Any]:
    """Initialize Sparse MoE + shared expert parameters for one decoder layer."""
    k_r, k_gu, k_d, k_sgu, k_sd = jax.random.split(key, 5)
    n_rings = cfg.n_rings
    d_ring = cfg.d_ring
    e_num = cfg.num_experts
    d_exp = cfg.moe_intermediate_dim
    in_std = 0.02
    out_std = 0.02 * layer_scale

    params: dict[str, Any] = {
        "router_w": jax.random.normal(k_r, (n_rings, d_ring, e_num), dtype=jnp.float32) * in_std,
        "router_beta": jnp.ones((n_rings,), dtype=jnp.float32),
        # Updated outside gradient descent via auxiliary-free load balancing
        "router_bias": jnp.zeros((e_num,), dtype=jnp.float32),
        # Routed experts: packed gate+up [E, n_rings, d_ring, 2 * d_exp], down [E, d_exp, n_rings, d_ring]
        "w_gate_up": jax.random.normal(k_gu, (e_num, n_rings, d_ring, 2 * d_exp), dtype=jnp.float32)
        * in_std,
        "w_down": jax.random.normal(k_d, (e_num, d_exp, n_rings, d_ring), dtype=jnp.float32)
        * out_std,
        "in_alpha": jnp.ones((n_rings,), dtype=jnp.float32),
        "out_alpha": jnp.ones((n_rings,), dtype=jnp.float32),
    }

    if cfg.use_shared_expert:
        d_sh = cfg.shared_intermediate_dim
        params["shared_gate_up"] = (
            jax.random.normal(k_sgu, (n_rings, d_ring, 2 * d_sh), dtype=jnp.float32) * in_std
        )
        params["shared_down"] = (
            jax.random.normal(k_sd, (d_sh, n_rings, d_ring), dtype=jnp.float32) * out_std
        )
        params["shared_alpha"] = jnp.array(1.0, dtype=jnp.float32)

    return params


def _bounded_router_beta(router_beta: Array, cap: float) -> Array:
    """Cap sum(|beta_c|) <= cap so multi-ring routing never overwhelms router_bias."""
    total = jnp.sum(jnp.abs(router_beta.astype(jnp.float32)))
    scale = jnp.minimum(1.0, float(cap) / jnp.maximum(total, 1e-6))
    return router_beta.astype(jnp.float32) * scale


def compute_router_scores(
    x_flat: Array,
    params: dict[str, Any],
    cfg: ArchV1Config,
) -> tuple[Array, Array, Array, Array]:
    """Compute cosine-normalized ring router logits, top-k indices, weights, and expert load."""
    n_tok = x_flat.shape[0]
    n_rings, d_ring, e_num = params["router_w"].shape
    xr = x_flat.reshape(n_tok, n_rings, d_ring).astype(jnp.float32)
    rw = params["router_w"].astype(jnp.float32)

    xr_norm = xr * jax.lax.rsqrt(jnp.sum(xr * xr, axis=-1, keepdims=True) + 1e-6)
    rw_norm = rw * jax.lax.rsqrt(jnp.sum(rw * rw, axis=1, keepdims=True) + 1e-6)

    cos_per_ring = jnp.einsum("ncd,cde->nce", xr_norm, rw_norm)
    beta_eff = _bounded_router_beta(params["router_beta"], cfg.router_temp_cap)
    router_logits = jnp.einsum("nce,c->ne", cos_per_ring, beta_eff)

    # Auxiliary-free load balancing: stop_gradient(router_bias) influences selection ONLY
    bias = jax.lax.stop_gradient(params["router_bias"].astype(jnp.float32))
    selection_scores = router_logits + bias[None, :]
    _, topk_idx = jax.lax.top_k(selection_scores, cfg.num_experts_per_tok)

    # Gather routing weights from unbiased softmax probabilities at the selected experts
    probs = jax.nn.softmax(router_logits, axis=-1)
    topk_w = jnp.take_along_axis(probs, topk_idx, axis=-1)
    if cfg.norm_topk_prob:
        topk_w = topk_w / (jnp.sum(topk_w, axis=-1, keepdims=True) + 1e-9)

    # Empirical expert utilization fraction per expert (mean slots per token -> sums to top_k)
    one_hot = jax.nn.one_hot(topk_idx, num_classes=e_num, dtype=jnp.float32)
    expert_load = jnp.mean(jnp.sum(one_hot, axis=1), axis=0)  # [E], target = top_k / E
    return router_logits, topk_idx, topk_w.astype(x_flat.dtype), expert_load


def apply_sparse_moe(
    x: Array,
    params: dict[str, Any],
    cfg: ArchV1Config,
) -> tuple[Array, Array]:
    """Run Sparse MoE + shared expert; returns `(out [B, T, D], expert_load [E])`."""
    b_size, t_len, d_model = x.shape
    orig_dtype = x.dtype
    n_tok = b_size * t_len
    e_num, n_rings, d_ring, two_d_exp = params["w_gate_up"].shape
    d_exp = two_d_exp // 2

    x_flat = x.reshape(n_tok, d_model)
    _, topk_idx, topk_w, expert_load = compute_router_scores(x_flat, params, cfg)

    # Apply per-ring input gate once before expert dispatch
    in_alpha = params["in_alpha"].astype(orig_dtype)
    out_alpha = params["out_alpha"].astype(orig_dtype)
    x_gated = (x_flat.reshape(n_tok, n_rings, d_ring) * in_alpha[None, :, None]).reshape(
        n_tok, d_model
    )

    w_gu_flat = params["w_gate_up"].astype(orig_dtype).reshape(e_num, d_model, two_d_exp)
    w_d_eff = (
        params["w_down"].astype(orig_dtype) * out_alpha[None, None, :, None]
    ).reshape(e_num, d_exp, d_model)

    if cfg.moe_dispatch == "ragged_dot":
        k_act = cfg.num_experts_per_tok
        flat_experts = topk_idx.reshape(-1)  # [N * K]
        flat_tokens = jnp.repeat(jnp.arange(n_tok, dtype=jnp.int32), k_act)
        flat_w = topk_w.reshape(-1)

        order = jnp.argsort(flat_experts)
        sorted_experts = flat_experts[order]
        sorted_tokens = flat_tokens[order]
        sorted_w = flat_w[order]

        group_sizes = jnp.bincount(sorted_experts, length=e_num).astype(jnp.int32)
        x_sorted = x_gated[sorted_tokens]

        gu_sorted = jax.lax.ragged_dot(x_sorted, w_gu_flat, group_sizes)
        gate_s, up_s = jnp.split(gu_sorted, 2, axis=-1)
        mid_s = apply_gated_activation(gate_s, up_s, cfg.mlp_mode)
        out_sorted = jax.lax.ragged_dot(mid_s, w_d_eff, group_sizes)
        out_sorted = out_sorted * sorted_w[:, None]

        routed_flat = jnp.zeros((n_tok, d_model), dtype=orig_dtype).at[sorted_tokens].add(
            out_sorted
        )
    else:
        # Pure dense einsum fallback (bit-clean alternative for backends without ragged_dot)
        gu_all = jnp.einsum("nd,edo->neo", x_gated, w_gu_flat)
        gate_all, up_all = jnp.split(gu_all, 2, axis=-1)
        mid_all = apply_gated_activation(gate_all, up_all, cfg.mlp_mode)
        out_all = jnp.einsum("ned,edo->neo", mid_all, w_d_eff)

        # Gather weights for selected experts via sparse scatter mask [N, E]
        tok_idx = jnp.arange(n_tok)[:, None]
        weight_mat = jnp.zeros((n_tok, e_num), dtype=orig_dtype).at[tok_idx, topk_idx].add(topk_w)
        routed_flat = jnp.einsum("ne,ned->nd", weight_mat, out_all)

    out = routed_flat.reshape(b_size, t_len, d_model)

    if cfg.use_shared_expert and "shared_gate_up" in params:
        xr = x_gated.reshape(b_size, t_len, n_rings, d_ring)
        s_gu = jnp.einsum("btcd,cdo->bto", xr, params["shared_gate_up"].astype(orig_dtype))
        s_gate, s_up = jnp.split(s_gu, 2, axis=-1)
        s_mid = apply_gated_activation(s_gate, s_up, cfg.mlp_mode)
        s_out_r = jnp.einsum("bti,icd->btcd", s_mid, params["shared_down"].astype(orig_dtype))
        s_out_r = s_out_r * out_alpha[None, None, :, None]
        out = out + s_out_r.reshape(b_size, t_len, d_model) * params["shared_alpha"].astype(
            orig_dtype
        )

    return out, expert_load


def update_router_bias_aux_free(
    router_bias: Array,
    expert_load: Array,
    cfg: ArchV1Config,
) -> Array:
    """Update per-expert router_bias toward uniform load without touching LM gradients."""
    target_load = float(cfg.num_experts_per_tok) / float(cfg.num_experts)
    delta = jnp.sign(target_load - expert_load.astype(jnp.float32)) * float(
        cfg.router_bias_update_rate
    )
    updated = router_bias.astype(jnp.float32) + delta
    return jnp.clip(updated, -float(cfg.router_bias_clamp), float(cfg.router_bias_clamp))


def _single_expert_forward(
    x_e: Array,
    w_gate_up_e: Array,
    w_down_e: Array,
    out_alpha: Array,
    mlp_mode: str,
) -> Array:
    """Compute one routed expert `[M, n_rings * d_ring] -> [M, n_rings * d_ring]`."""
    orig_dtype = x_e.dtype
    n_rings, d_ring, two_d_exp = w_gate_up_e.shape
    d_exp = two_d_exp // 2
    d_model = n_rings * d_ring
    gu = x_e @ w_gate_up_e.astype(orig_dtype).reshape(d_model, two_d_exp)
    gate, up = jnp.split(gu, 2, axis=-1)
    mid = apply_gated_activation(gate, up, mlp_mode)
    w_d_eff = (w_down_e.astype(orig_dtype) * out_alpha[None, :, None]).reshape(d_exp, d_model)
    return mid @ w_d_eff


def apply_offloaded_sparse_moe(
    x: Array,
    trunk_moe_params: dict[str, Any],
    expert_store: ExpertOffloadStore,
    cfg: ArchV1Config,
) -> tuple[Array, Array]:
    """Run Sparse MoE streaming active experts on-demand through `ExpertOffloadStore`.

    Produces numerically identical outputs to `apply_sparse_moe` while keeping only
    `expert_store.device_cache_slots` experts resident on device at any instant.
    """
    b_size, t_len, d_model = x.shape
    orig_dtype = x.dtype
    n_tok = b_size * t_len
    n_rings, d_ring, _ = trunk_moe_params["router_w"].shape

    x_flat = x.reshape(n_tok, d_model)
    _, topk_idx, topk_w, expert_load = compute_router_scores(x_flat, trunk_moe_params, cfg)

    in_alpha = trunk_moe_params["in_alpha"].astype(orig_dtype)
    out_alpha = trunk_moe_params["out_alpha"].astype(orig_dtype)
    x_gated = (x_flat.reshape(n_tok, n_rings, d_ring) * in_alpha[None, :, None]).reshape(
        n_tok, d_model
    )

    # Compute device-resident shared expert immediately (overlaps with PCIe prefetch on GPU)
    out = jnp.zeros((b_size, t_len, d_model), dtype=orig_dtype)
    if cfg.use_shared_expert and "shared_gate_up" in trunk_moe_params:
        xr = x_gated.reshape(b_size, t_len, n_rings, d_ring)
        s_gu = jnp.einsum("btcd,cdo->bto", xr, trunk_moe_params["shared_gate_up"].astype(orig_dtype))
        s_gate, s_up = jnp.split(s_gu, 2, axis=-1)
        s_mid = apply_gated_activation(s_gate, s_up, cfg.mlp_mode)
        s_out_r = jnp.einsum("bti,icd->btcd", s_mid, trunk_moe_params["shared_down"].astype(orig_dtype))
        s_out_r = s_out_r * out_alpha[None, None, :, None]
        out = out + s_out_r.reshape(b_size, t_len, d_model) * trunk_moe_params["shared_alpha"].astype(
            orig_dtype
        )

    # Group tokens by expert ID and stream only active experts through the bounded LRU cache
    idx_np = np.asarray(topk_idx)
    routed_flat = jnp.zeros((n_tok, d_model), dtype=orig_dtype)
    for eid in np.unique(idx_np):
        tok_pos, slot_pos = np.where(idx_np == eid)
        tok_j = jnp.asarray(tok_pos, dtype=jnp.int32)
        slot_j = jnp.asarray(slot_pos, dtype=jnp.int32)
        exp_w = expert_store.fetch(int(eid))
        y_e = _single_expert_forward(
            x_gated[tok_j],
            exp_w["w_gate_up"],
            exp_w["w_down"],
            out_alpha,
            cfg.mlp_mode,
        )
        w_e = topk_w[tok_j, slot_j][:, None]
        routed_flat = routed_flat.at[tok_j].add(y_e * w_e)

    return out + routed_flat.reshape(b_size, t_len, d_model), expert_load


def offloaded_sparse_moe_fwd_and_bwd(
    x: Array,
    grad_out: Array,
    trunk_moe_params: dict[str, Any],
    expert_store: ExpertOffloadStore,
    cfg: ArchV1Config,
) -> tuple[Array, Array, dict[int, dict[str, np.ndarray]]]:
    """Streaming forward + backward over host-offloaded experts with per-expert D2H grad offload.

    Returns `(out, dx_routed, host_expert_grads)` where `host_expert_grads` maps each active
    `expert_id -> {"w_gate_up": np.ndarray, "w_down": np.ndarray}` in host RAM.
    """
    b_size, t_len, d_model = x.shape
    orig_dtype = x.dtype
    n_tok = b_size * t_len
    n_rings, d_ring, _ = trunk_moe_params["router_w"].shape

    x_flat = x.reshape(n_tok, d_model)
    dy_flat = grad_out.reshape(n_tok, d_model)
    _, topk_idx, topk_w, _ = compute_router_scores(x_flat, trunk_moe_params, cfg)

    in_alpha = trunk_moe_params["in_alpha"].astype(orig_dtype)
    out_alpha = trunk_moe_params["out_alpha"].astype(orig_dtype)
    x_gated = (x_flat.reshape(n_tok, n_rings, d_ring) * in_alpha[None, :, None]).reshape(
        n_tok, d_model
    )

    idx_np = np.asarray(topk_idx)
    routed_flat = jnp.zeros((n_tok, d_model), dtype=orig_dtype)
    dx_gated_flat = jnp.zeros((n_tok, d_model), dtype=orig_dtype)
    host_grads: dict[int, dict[str, np.ndarray]] = {}

    for eid in np.unique(idx_np):
        tok_pos, slot_pos = np.where(idx_np == eid)
        tok_j = jnp.asarray(tok_pos, dtype=jnp.int32)
        slot_j = jnp.asarray(slot_pos, dtype=jnp.int32)
        exp_w = expert_store.fetch(int(eid))
        w_e = topk_w[tok_j, slot_j][:, None]

        def _expert_fn(xe: Array, wgu: Array, wd: Array) -> Array:
            return _single_expert_forward(xe, wgu, wd, out_alpha, cfg.mlp_mode)

        y_e, vjp_fn = jax.vjp(_expert_fn, x_gated[tok_j], exp_w["w_gate_up"], exp_w["w_down"])
        routed_flat = routed_flat.at[tok_j].add(y_e * w_e)

        # Streaming backward: pull expert gradient immediately and offload D2H to host RAM
        dx_e, dw_gu, dw_d = vjp_fn(dy_flat[tok_j] * w_e)
        dx_gated_flat = dx_gated_flat.at[tok_j].add(dx_e)
        host_grads[int(eid)] = expert_store.offload_gradients(
            int(eid), {"w_gate_up": dw_gu, "w_down": dw_d}
        )

    dx_routed = (
        dx_gated_flat.reshape(b_size, t_len, n_rings, d_ring) * in_alpha[None, None, :, None]
    ).reshape(b_size, t_len, d_model)
    return routed_flat.reshape(b_size, t_len, d_model), dx_routed, host_grads
