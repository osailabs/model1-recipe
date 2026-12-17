"""Full `Model1ArchV1` functional JAX model.

Supports both:
  1. Fixed-depth hybrid backbone (`5:1` local sliding-window / global p-RoPE + K=V)
  2. Looped-core backbone (`Preamble -> Core x R -> Coda` with per-pass Block AttnRes
     adapters, Layer-0 value residual, and fixed-point extrapolation guard for `R > R_trained`)

All major subsystems (Engram banks, Cross-KV MTP drafter, Hierarchical Latent Auxiliary Head,
and Looped Core) are cleanly config-gated for controlled A/B ablations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from experiments.arch_v1.attention import KVCache, apply_hybrid_attention, init_attention_params
from experiments.arch_v1.config import ArchV1Config
from experiments.arch_v1.engram import (
    apply_engram_site_gate,
    build_engram_layout,
    init_engram_bank_params,
    lookup_engram_bank,
)
from experiments.arch_v1.latent_head import compute_latent_auxiliary_loss, init_latent_head_params
from experiments.arch_v1.moe import apply_sparse_moe, init_moe_params
from experiments.arch_v1.mtp import apply_mtp_train, init_mtp_params, speculative_draft_mtp
from experiments.arch_v1.primitives import (
    apply_block_attn_res,
    init_block_attn_res_params,
    ring_rms_norm,
    softcap_logits,
)

Array = jax.Array


@dataclass
class ArchV1Output:
    """Structured forward output for training, evaluation, and speculative drafting."""

    logits: Array
    hidden_states: Array
    present_kvs: list[KVCache]
    expert_loads: list[Array]
    mtp_logits: Array | None = None


def _init_decoder_layer(
    key: Array,
    cfg: ArchV1Config,
    *,
    is_global: bool,
    layer_scale: float,
    attn_gate_init: float = 1.0,
    moe_gate_init: float = 1.0,
) -> dict[str, Any]:
    k_attn, k_moe = jax.random.split(key, 2)
    return {
        "attn_res": init_block_attn_res_params(cfg.n_rings, cfg.d_ring),
        "pre_attn_norm": jnp.ones((cfg.n_rings, cfg.d_ring), dtype=jnp.float32),
        "attn": init_attention_params(k_attn, cfg, is_global=is_global, layer_scale=layer_scale),
        "post_attn_norm": jnp.ones((cfg.n_rings, cfg.d_ring), dtype=jnp.float32),
        "attn_gate": jnp.array(attn_gate_init, dtype=jnp.float32),
        "moe_res": init_block_attn_res_params(cfg.n_rings, cfg.d_ring),
        "pre_moe_norm": jnp.ones((cfg.n_rings, cfg.d_ring), dtype=jnp.float32),
        "moe": init_moe_params(k_moe, cfg, layer_scale=layer_scale),
        "post_moe_norm": jnp.ones((cfg.n_rings, cfg.d_ring), dtype=jnp.float32),
        "moe_gate": jnp.array(moe_gate_init, dtype=jnp.float32),
        # Optional step bias populated on loop passes / preserved identically by unroll_loops
        "step_bias": jnp.zeros((cfg.n_rings, cfg.d_ring), dtype=jnp.float32),
    }


def _init_loop_pass_adapter(cfg: ArchV1Config) -> dict[str, Any]:
    """Per-loop-pass Block AttnRes queries, step bias, and residual contraction scales."""
    return {
        "attn_res_list": [
            init_block_attn_res_params(cfg.n_rings, cfg.d_ring) for _ in range(cfg.n_core)
        ],
        "moe_res_list": [
            init_block_attn_res_params(cfg.n_rings, cfg.d_ring) for _ in range(cfg.n_core)
        ],
        "attn_scales": jnp.ones((cfg.n_core,), dtype=jnp.float32),
        "moe_scales": jnp.ones((cfg.n_core,), dtype=jnp.float32),
        "step_bias": jnp.zeros((cfg.n_rings, cfg.d_ring), dtype=jnp.float32),
    }


def init_arch_v1_params(key: Array, cfg: ArchV1Config) -> dict[str, Any]:
    """Initialize all `Model1ArchV1` parameters as a clean, sharding-friendly JAX pytree."""
    keys = jax.random.split(key, 10)
    eff_layers = max(1, cfg.effective_layer_count())
    layer_scale = 1.0 / math.sqrt(2.0 * float(eff_layers))

    # Ring-factored vocabulary tables & trunk<->vocab projections (zero-shock vocab rank growth!)
    k_vt, k_vin, k_vout, k_lm = jax.random.split(keys[0], 4)
    vocab_tables = (
        jax.random.normal(k_vt, (cfg.n_vocab_rings, cfg.vocab_size, cfg.d_vocab), dtype=jnp.float32)
        * 0.02
    )
    vocab_to_trunk = (
        jax.random.normal(
            k_vin,
            (cfg.n_vocab_rings, cfg.d_vocab, cfg.n_rings, cfg.d_ring),
            dtype=jnp.float32,
        )
        / math.sqrt(float(cfg.d_vocab))
    )
    trunk_to_vocab = (
        jax.random.normal(
            k_vout,
            (cfg.n_rings, cfg.d_ring, cfg.n_vocab_rings, cfg.d_vocab),
            dtype=jnp.float32,
        )
        / math.sqrt(float(cfg.d_ring))
    )

    params: dict[str, Any] = {
        "vocab_tables": vocab_tables,
        "vocab_to_trunk": vocab_to_trunk,
        "trunk_to_vocab": trunk_to_vocab,
        "vocab_in_alpha": jnp.ones((cfg.n_vocab_rings,), dtype=jnp.float32),
        "vocab_out_alpha": jnp.ones((cfg.n_vocab_rings,), dtype=jnp.float32),
        "embed_ring_alpha": jnp.ones((cfg.n_rings,), dtype=jnp.float32),
        "lm_ring_alpha": jnp.ones((cfg.n_rings,), dtype=jnp.float32),
        "final_attn_res": init_block_attn_res_params(cfg.n_rings, cfg.d_ring),
        "final_norm": jnp.ones((cfg.n_rings, cfg.d_ring), dtype=jnp.float32),
    }
    if not cfg.tie_word_embeddings:
        params["lm_head_tables"] = (
            jax.random.normal(
                k_lm, (cfg.n_vocab_rings, cfg.vocab_size, cfg.d_vocab), dtype=jnp.float32
            )
            * 0.02
        )

    if cfg.is_looped:
        pre_keys = jax.random.split(keys[1], max(1, cfg.n_preamble))
        core_keys = jax.random.split(keys[2], cfg.n_core)
        coda_keys = jax.random.split(keys[3], max(1, cfg.n_coda))
        params["preamble_layers"] = [
            _init_decoder_layer(
                pre_keys[i],
                cfg,
                is_global=cfg.is_global_looped_layer("preamble", i),
                layer_scale=layer_scale,
            )
            for i in range(cfg.n_preamble)
        ]
        params["core_layers"] = [
            _init_decoder_layer(
                core_keys[i],
                cfg,
                is_global=cfg.is_global_looped_layer("core", i),
                layer_scale=layer_scale,
            )
            for i in range(cfg.n_core)
        ]
        params["coda_layers"] = [
            _init_decoder_layer(
                coda_keys[i],
                cfg,
                is_global=cfg.is_global_looped_layer("coda", i),
                layer_scale=layer_scale,
            )
            for i in range(cfg.n_coda)
        ]
        params["loop_adapters"] = [
            _init_loop_pass_adapter(cfg) for _ in range(cfg.max_loop_adapters)
        ]
    else:
        l_keys = jax.random.split(keys[1], cfg.n_layers)
        params["layers"] = [
            _init_decoder_layer(
                l_keys[i],
                cfg,
                is_global=cfg.is_global_fixed_layer(i),
                layer_scale=layer_scale,
            )
            for i in range(cfg.n_layers)
        ]

    # Separable Engram Conditional Memory banks (tables isolated in `engram_tables`)
    if cfg.use_engram and cfg.engram_banks:
        n_sites = len(cfg.engram_sites)
        e_keys = jax.random.split(keys[4], len(cfg.engram_banks))
        tables: dict[str, Array] = {}
        gates: dict[str, list[dict[str, Array]]] = {}
        for bk, spec in zip(e_keys, cfg.engram_banks, strict=True):
            tab, s_gates = init_engram_bank_params(bk, spec, cfg.n_rings, cfg.d_ring, n_sites)
            tables[spec.name] = tab
            gates[spec.name] = s_gates
        params["engram_tables"] = tables
        params["engram_site_gates"] = gates

    if cfg.use_mtp:
        params["mtp"] = init_mtp_params(keys[5], cfg)

    if cfg.use_latent_head:
        params["latent_head"] = init_latent_head_params(keys[6], cfg)

    return params


def _embed_tokens(token_ids: Array, params: dict[str, Any], cfg: ArchV1Config) -> Array:
    """Factorized ring-vocab embedding `[B, T] -> [B, T, n_rings * d_ring]`."""
    # Gather from each vocab ring: [n_vr, B, T, d_vocab] -> [B, T, n_vr, d_vocab]
    emb_vr = jnp.transpose(params["vocab_tables"][:, token_ids, :], (1, 2, 0, 3))
    emb_vr = emb_vr * params["vocab_in_alpha"][None, None, :, None]
    h_r = jnp.einsum("btvd,vdcr->btcr", emb_vr, params["vocab_to_trunk"])
    h_r = h_r * params["embed_ring_alpha"][None, None, :, None]
    scale = math.sqrt(float(cfg.d_ring))
    return (h_r * scale).reshape(token_ids.shape[0], token_ids.shape[1], cfg.d_model)


def _lm_head(hidden_states: Array, params: dict[str, Any], cfg: ArchV1Config) -> Array:
    """Factorized ring-vocab output projection `[B, T, n_rings * d_ring] -> [B, T, vocab_size]`."""
    b_size, t_len, _ = hidden_states.shape
    h_r = hidden_states.reshape(b_size, t_len, cfg.n_rings, cfg.d_ring)
    h_r = h_r * params["lm_ring_alpha"].astype(hidden_states.dtype)[None, None, :, None]
    v_lat = jnp.einsum("btcr,crvd->btvd", h_r, params["trunk_to_vocab"].astype(hidden_states.dtype))
    v_lat = v_lat * params["vocab_out_alpha"].astype(hidden_states.dtype)[None, None, :, None]
    tables = (
        params["vocab_tables"]
        if cfg.tie_word_embeddings
        else params["lm_head_tables"]
    ).astype(hidden_states.dtype)
    logits = jnp.einsum("btvd,vod->bto", v_lat, tables)
    return softcap_logits(logits, cfg.final_logit_softcap)


def _run_decoder_layer(
    blocks: list[Array],
    partial_sum: Array | None,
    layer: dict[str, Any],
    cfg: ArchV1Config,
    *,
    is_global: bool,
    past_kv: KVCache | None = None,
    v0_ref: Array | None = None,
    attn_res_override: dict[str, Array] | None = None,
    moe_res_override: dict[str, Array] | None = None,
    attn_scale: Array | float = 1.0,
    moe_scale: Array | float = 1.0,
    step_bias_override: Array | None = None,
) -> tuple[Array, KVCache, Array, Array]:
    """Execute one decoder layer (Block AttnRes -> Sandwich Norm -> Attention + MoE)."""
    attn_res_p = layer["attn_res"] if attn_res_override is None else attn_res_override
    moe_res_p = layer["moe_res"] if moe_res_override is None else moe_res_override

    # 1. Attention sublayer
    cands = blocks if partial_sum is None else [*blocks, partial_sum]
    h_attn = apply_block_attn_res(cands, attn_res_p, eps=cfg.rms_norm_eps)
    bias = layer["step_bias"] if step_bias_override is None else step_bias_override
    h_attn = h_attn + bias.reshape(1, 1, cfg.d_model).astype(h_attn.dtype)

    h_attn_in = ring_rms_norm(h_attn, layer["pre_attn_norm"], eps=cfg.rms_norm_eps)
    attn_raw, present_kv, v_cur = apply_hybrid_attention(
        h_attn_in,
        layer["attn"],
        cfg,
        is_global=is_global,
        past_kv=past_kv,
        v0_ref=v0_ref,
    )
    attn_delta = (
        ring_rms_norm(attn_raw, layer["post_attn_norm"], eps=cfg.rms_norm_eps)
        * layer["attn_gate"].astype(attn_raw.dtype)
        * jnp.asarray(attn_scale, dtype=attn_raw.dtype)
    )
    partial_sum = attn_delta if partial_sum is None else (partial_sum + attn_delta)

    # 2. Sparse MoE sublayer
    cands_moe = [*blocks, partial_sum]
    h_moe = apply_block_attn_res(cands_moe, moe_res_p, eps=cfg.rms_norm_eps)
    h_moe_in = ring_rms_norm(h_moe, layer["pre_moe_norm"], eps=cfg.rms_norm_eps)
    moe_raw, expert_load = apply_sparse_moe(h_moe_in, layer["moe"], cfg)
    moe_delta = (
        ring_rms_norm(moe_raw, layer["post_moe_norm"], eps=cfg.rms_norm_eps)
        * layer["moe_gate"].astype(moe_raw.dtype)
        * jnp.asarray(moe_scale, dtype=moe_raw.dtype)
    )
    partial_sum = partial_sum + moe_delta

    return partial_sum, present_kv, expert_load, v_cur


def _apply_engram_injection(
    state: Array,
    site_idx: int,
    bank_embeddings: dict[str, Array],
    params: dict[str, Any],
    cfg: ArchV1Config,
    bank_gates: Array | None,
) -> Array:
    if not bank_embeddings or "engram_site_gates" not in params:
        return state
    delta = jnp.zeros_like(state)
    for b_i, spec in enumerate(cfg.engram_banks):
        g_scale = (
            jnp.array(1.0, dtype=jnp.float32)
            if bank_gates is None
            else bank_gates[b_i]
        )
        sg = params["engram_site_gates"][spec.name][site_idx]
        delta = delta + apply_engram_site_gate(
            state,
            bank_embeddings[spec.name],
            sg,
            g_scale,
            eps=cfg.rms_norm_eps,
        )
    return state + delta


def forward_arch_v1(
    params: dict[str, Any],
    token_ids: Array,
    cfg: ArchV1Config,
    *,
    n_loops: int | None = None,
    past_kvs: list[KVCache | None] | None = None,
    bank_gates: Array | None = None,
    precomputed_engram_embeds: dict[str, Array] | None = None,
    mtp_next_tokens: Array | None = None,
) -> ArchV1Output:
    """Run forward pass of `Model1ArchV1` (fixed-depth or looped-core)."""
    h0 = _embed_tokens(token_ids, params, cfg)

    # Precompute separable Engram embeddings once per forward pass (or use host-offloaded inputs)
    bank_embeddings: dict[str, Array] = {}
    if cfg.use_engram and cfg.engram_banks:
        if precomputed_engram_embeds is not None:
            bank_embeddings = precomputed_engram_embeds
        else:
            for spec in cfg.engram_banks:
                layout = build_engram_layout(spec)
                bank_embeddings[spec.name] = lookup_engram_bank(
                    token_ids, params["engram_tables"][spec.name], layout
                )

    site_map = {pos: s_idx for s_idx, pos in enumerate(cfg.engram_sites)}
    blocks: list[Array] = [h0]
    partial_sum: Array | None = None
    present_kvs: list[KVCache] = []
    expert_loads: list[Array] = []
    v0_ref: Array | None = None

    if not cfg.is_looped:
        block_ids = cfg.resolved_fixed_block_ids()
        for i, layer in enumerate(params["layers"]):
            is_global = cfg.is_global_fixed_layer(i)
            past_kv = past_kvs[i] if past_kvs is not None else None
            partial_sum, kv, load, v_cur = _run_decoder_layer(
                blocks,
                partial_sum,
                layer,
                cfg,
                is_global=is_global,
                past_kv=past_kv,
                v0_ref=v0_ref,
            )
            if i == 0 and not is_global:
                v0_ref = v_cur
            present_kvs.append(kv)
            expert_loads.append(load)

            # Engram injection at configured layer boundary
            if i in site_map:
                partial_sum = _apply_engram_injection(
                    partial_sum, site_map[i], bank_embeddings, params, cfg, bank_gates
                )

            # Close block when the next layer belongs to a new block (or at final layer)
            is_block_end = (i == len(params["layers"]) - 1) or (block_ids[i + 1] != block_ids[i])
            if is_block_end:
                blocks.append(partial_sum)
                partial_sum = None
    else:
        loops = cfg.n_loops if n_loops is None else int(n_loops)
        kv_cursor = 0

        # 1. Preamble (Block 1)
        for i, layer in enumerate(params["preamble_layers"]):
            is_global = cfg.is_global_looped_layer("preamble", i)
            past_kv = past_kvs[kv_cursor] if past_kvs is not None else None
            partial_sum, kv, load, v_cur = _run_decoder_layer(
                blocks, partial_sum, layer, cfg, is_global=is_global, past_kv=past_kv, v0_ref=v0_ref
            )
            if kv_cursor == 0 and not is_global:
                v0_ref = v_cur
            present_kvs.append(kv)
            expert_loads.append(load)
            kv_cursor += 1
        if partial_sum is not None:
            if 0 in site_map:
                partial_sum = _apply_engram_injection(
                    partial_sum, site_map[0], bank_embeddings, params, cfg, bank_gates
                )
            blocks.append(partial_sum)
            partial_sum = None

        # 2. Looped Core x R (with fixed-point extrapolation guard for R > trained_loop_passes)
        active_limit = max(1, min(cfg.trained_loop_passes, len(params["loop_adapters"])))
        ref_rms: Array | None = None

        for r in range(loops):
            is_extrap = r >= active_limit
            adapter_idx = (active_limit - 1) if is_extrap else r
            adapter = params["loop_adapters"][adapter_idx]
            extrap_pow = max(0, r - (active_limit - 1))
            decay = (cfg.loop_extrap_decay**extrap_pow) if is_extrap else 1.0

            pass_partial: Array | None = None
            for j, layer in enumerate(params["core_layers"]):
                is_global = cfg.is_global_looped_layer("core", j)
                past_kv = past_kvs[kv_cursor] if past_kvs is not None else None
                use_bias = (
                    jnp.zeros_like(adapter["step_bias"])
                    if (is_extrap and cfg.loop_extrap_skip_step_bias) or j != 0
                    else adapter["step_bias"]
                )
                pass_partial, kv, load, v_cur = _run_decoder_layer(
                    blocks,
                    pass_partial,
                    layer,
                    cfg,
                    is_global=is_global,
                    past_kv=past_kv,
                    v0_ref=v0_ref,
                    attn_res_override=adapter["attn_res_list"][j],
                    moe_res_override=adapter["moe_res_list"][j],
                    attn_scale=adapter["attn_scales"][j] * decay,
                    moe_scale=adapter["moe_scales"][j] * decay,
                    step_bias_override=use_bias,
                )
                if kv_cursor == 0 and not is_global:
                    v0_ref = v_cur
                present_kvs.append(kv)
                expert_loads.append(load)
                kv_cursor += 1

            assert pass_partial is not None
            # Engram site 1 injects after Core pass 0
            if r == 0 and 1 in site_map:
                pass_partial = _apply_engram_injection(
                    pass_partial, site_map[1], bank_embeddings, params, cfg, bank_gates
                )

            # Soft RMS norm ceiling strictly on extrapolated passes
            cur_rms = jnp.sqrt(jnp.mean(pass_partial.astype(jnp.float32) ** 2, axis=-1, keepdims=True) + 1e-6)
            if not is_extrap:
                ref_rms = cur_rms
                blocks.append(pass_partial)
            else:
                if cfg.loop_extrap_norm_cap > 0.0 and ref_rms is not None:
                    cap_rms = ref_rms * float(cfg.loop_extrap_norm_cap)
                    scale_down = jnp.minimum(1.0, cap_rms / jnp.maximum(cur_rms, 1e-6))
                    pass_partial = pass_partial * scale_down.astype(pass_partial.dtype)
                if cfg.loop_extrap_replace_hist:
                    blocks[-1] = pass_partial
                else:
                    blocks.append(pass_partial)

        # 3. Coda (Final Block)
        for i, layer in enumerate(params["coda_layers"]):
            is_global = cfg.is_global_looped_layer("coda", i)
            past_kv = past_kvs[kv_cursor] if past_kvs is not None else None
            partial_sum, kv, load, v_cur = _run_decoder_layer(
                blocks, partial_sum, layer, cfg, is_global=is_global, past_kv=past_kv, v0_ref=v0_ref
            )
            present_kvs.append(kv)
            expert_loads.append(load)
            kv_cursor += 1
        if partial_sum is not None:
            blocks.append(partial_sum)
            partial_sum = None

    # Final depth-wise Attention Residual + RingRMSNorm + Factorized LM Head
    final_cands = blocks if partial_sum is None else [*blocks, partial_sum]
    h_agg = apply_block_attn_res(final_cands, params["final_attn_res"], eps=cfg.rms_norm_eps)
    hidden_states = ring_rms_norm(h_agg, params["final_norm"], eps=cfg.rms_norm_eps)
    logits = _lm_head(hidden_states, params, cfg)

    mtp_logits: Array | None = None
    if cfg.use_mtp and mtp_next_tokens is not None and "mtp" in params and hidden_states.shape[1] > 1:
        last_k, last_v = present_kvs[-1]
        mtp_main_kv = (last_k[:, :, :, :-1, :], last_v[:, :, :, :-1, :])
        mtp_logits = apply_mtp_train(
            main_hidden=hidden_states[:, :-1, :],
            next_token_ids=mtp_next_tokens[:, :-1],
            main_last_kv=mtp_main_kv,
            params=params["mtp"],
            cfg=cfg,
        )

    return ArchV1Output(
        logits=logits,
        hidden_states=hidden_states,
        present_kvs=present_kvs,
        expert_loads=expert_loads,
        mtp_logits=mtp_logits,
    )


def _cross_entropy(logits: Array, targets: Array, ignore_index: int = -100) -> Array:
    log_probs = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
    safe_targets = jnp.where(targets == ignore_index, 0, targets)
    nll = -jnp.take_along_axis(log_probs, safe_targets[..., None], axis=-1)[..., 0]
    mask = (targets != ignore_index).astype(jnp.float32)
    return jnp.sum(nll * mask) / jnp.maximum(jnp.sum(mask), 1.0)


def compute_arch_v1_loss(
    params: dict[str, Any],
    input_ids: Array,
    targets: Array,
    cfg: ArchV1Config,
    rng_key: Array,
    *,
    n_loops: int | None = None,
    apply_engram_dropout: bool = True,
) -> tuple[Array, dict[str, Any]]:
    """Compute joint LM + optional MTP + optional Latent Future Predictor loss + metrics."""
    k_drop, k_lat = jax.random.split(rng_key, 2)

    bank_gates: Array | None = None
    if cfg.use_engram and cfg.engram_banks:
        if apply_engram_dropout:
            u = jax.random.uniform(k_drop, (len(cfg.engram_banks),))
            ps = jnp.array([b.dropout_p for b in cfg.engram_banks], dtype=jnp.float32)
            bank_gates = (u >= ps).astype(jnp.float32)
        else:
            bank_gates = jnp.ones((len(cfg.engram_banks),), dtype=jnp.float32)

    mtp_next = jnp.maximum(targets, 0) if cfg.use_mtp else None
    out = forward_arch_v1(
        params,
        input_ids,
        cfg,
        n_loops=n_loops,
        bank_gates=bank_gates,
        mtp_next_tokens=mtp_next,
    )

    lm_loss = _cross_entropy(out.logits, targets)
    total_loss = lm_loss
    metrics: dict[str, Any] = {
        "lm_loss": lm_loss,
        "expert_loads": out.expert_loads,
    }

    if cfg.use_mtp and out.mtp_logits is not None and targets.shape[1] > 1:
        mtp_targets = targets[:, 1:]
        mtp_loss = _cross_entropy(out.mtp_logits, mtp_targets)
        total_loss = total_loss + float(cfg.mtp_loss_weight) * mtp_loss
        metrics["mtp_loss"] = mtp_loss

    if cfg.use_latent_head and "latent_head" in params:
        lat_loss, lat_metrics = compute_latent_auxiliary_loss(
            out.hidden_states, params["latent_head"], cfg, k_lat
        )
        total_loss = total_loss + lat_loss
        metrics.update(lat_metrics)

    metrics["total_loss"] = total_loss
    return total_loss, metrics


def speculative_draft(
    params: dict[str, Any],
    prompt_ids: Array,
    cfg: ArchV1Config,
    *,
    draft_len: int = 4,
    n_loops: int | None = None,
) -> tuple[Array, Array]:
    """Run main prefill once and draft `draft_len` future tokens via the Cross-KV MTP head."""
    if not cfg.use_mtp or "mtp" not in params:
        raise RuntimeError("MTP drafter is disabled in ArchV1Config (use_mtp=False).")
    out = forward_arch_v1(params, prompt_ids, cfg, n_loops=n_loops)
    first_token = jnp.argmax(out.logits[:, -1:, :], axis=-1)
    last_hidden = out.hidden_states[:, -1:, :]
    draft_tokens = speculative_draft_mtp(
        last_hidden=last_hidden,
        first_token=first_token,
        main_last_kv=out.present_kvs[-1],
        params=params["mtp"],
        cfg=cfg,
        draft_len=draft_len,
    )
    return first_token, draft_tokens
