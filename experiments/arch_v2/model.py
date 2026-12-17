"""Full `Model1ArchV2` functional JAX model: Causal Encoder-Decoder + Looped Core Depth + First-Class JEPA.

Supports:
  1. Fixed-depth or Looped-Core Causal Encoder (`Preamble -> Core x R -> Coda` with per-pass
     Block AttnRes adapters, test-time depth extrapolation guard, and 0.0-drift `unroll_encoder_loops`).
  2. Unified Causal LM Mode (`forward_arch_v2`, strictly causal cross-attention `mem_end <= t`,
     exact 0.0 future leakage) and Conditional Seq2Seq Mode (`forward_arch_v2_seq2seq`).
  3. Optional Looped Causal Decoder (`n_decoder_loops > 1`) for deeper token deliberation.
  4. First-Class EMA-JEPA World Model (stop-grad EMA Target Encoder, Causal Transformer Predictor,
     optional Span-Masked JEPA, isotropic anti-collapse regularizer, and Zero-Init Latent Plan Bridge).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import jax
import jax.numpy as jnp

from experiments.arch_v2.attention import (
    CausalMemoryCache,
    KVCache,
    apply_causal_cross_attention,
    apply_causal_self_attention,
    init_cross_attention_params,
    init_memory_projector_params,
    init_self_attention_params,
    project_encoder_cross_kv,
)
from experiments.arch_v2.config import ArchV2Config
from experiments.arch_v2.engram import (
    apply_engram_site_gate,
    build_engram_layout,
    init_engram_bank_params,
    lookup_engram_bank,
)
from experiments.arch_v2.jepa import (
    apply_latent_plan_bridge,
    compute_jepa_loss,
    init_jepa_params,
    predict_jepa_horizons,
    project_to_jepa_latent,
    sample_contiguous_span_mask,
)
from experiments.arch_v2.moe import apply_sparse_moe, init_moe_params
from experiments.arch_v2.primitives import (
    apply_block_attn_res,
    init_block_attn_res_params,
    ring_rms_norm,
    softcap_logits,
)

Array = jax.Array


@dataclass
class EncoderOutput:
    """Outputs of the Strictly-Causal Encoder."""

    hidden_states: Array  # [B, T, d_model]
    memory: CausalMemoryCache  # Shared Cross-KV Memory [B, 1+M, H_kv_g, D_g]
    present_kvs: list[KVCache]
    expert_loads: list[Array]
    jepa_latents: Array | None = None  # [B, T, jepa_dim]


@dataclass
class ArchV2Output:
    """Structured forward output for Causal LM, Seq2Seq, and JEPA latent planning."""

    logits: Array
    encoder_hidden: Array
    decoder_hidden: Array
    memory: CausalMemoryCache
    encoder_kvs: list[KVCache]
    decoder_kvs: list[KVCache]
    encoder_expert_loads: list[Array]
    decoder_expert_loads: list[Array]
    jepa_latents: Array | None = None
    jepa_horizon_preds: list[Array] | None = None


def _init_encoder_layer(
    key: Array,
    cfg: ArchV2Config,
    *,
    is_global: bool,
    layer_scale: float,
) -> dict[str, Any]:
    k_attn, k_moe = jax.random.split(key, 2)
    return {
        "attn_res": init_block_attn_res_params(cfg.n_rings, cfg.d_ring),
        "pre_attn_norm": jnp.ones((cfg.n_rings, cfg.d_ring), dtype=jnp.float32),
        "attn": init_self_attention_params(k_attn, cfg, is_global=is_global, layer_scale=layer_scale),
        "post_attn_norm": jnp.ones((cfg.n_rings, cfg.d_ring), dtype=jnp.float32),
        "attn_gate": jnp.array(1.0, dtype=jnp.float32),
        "moe_res": init_block_attn_res_params(cfg.n_rings, cfg.d_ring),
        "pre_moe_norm": jnp.ones((cfg.n_rings, cfg.d_ring), dtype=jnp.float32),
        "moe": init_moe_params(k_moe, cfg, layer_scale=layer_scale),
        "post_moe_norm": jnp.ones((cfg.n_rings, cfg.d_ring), dtype=jnp.float32),
        "moe_gate": jnp.array(1.0, dtype=jnp.float32),
        "step_bias": jnp.zeros((cfg.n_rings, cfg.d_ring), dtype=jnp.float32),
    }


def _init_encoder_loop_adapter(cfg: ArchV2Config) -> dict[str, Any]:
    """Per-pass Block AttnRes queries, contraction scales, and step bias for Looped Encoder Core."""
    return {
        "attn_res_list": [
            init_block_attn_res_params(cfg.n_rings, cfg.d_ring) for _ in range(cfg.n_encoder_core)
        ],
        "moe_res_list": [
            init_block_attn_res_params(cfg.n_rings, cfg.d_ring) for _ in range(cfg.n_encoder_core)
        ],
        "attn_scales": jnp.ones((cfg.n_encoder_core,), dtype=jnp.float32),
        "moe_scales": jnp.ones((cfg.n_encoder_core,), dtype=jnp.float32),
        "step_bias": jnp.zeros((cfg.n_rings, cfg.d_ring), dtype=jnp.float32),
    }


def _init_decoder_layer(
    key: Array,
    cfg: ArchV2Config,
    *,
    layer_scale: float,
) -> dict[str, Any]:
    k_self, k_cross, k_moe = jax.random.split(key, 3)
    return {
        "self_attn_res": init_block_attn_res_params(cfg.n_rings, cfg.d_ring),
        "pre_self_attn_norm": jnp.ones((cfg.n_rings, cfg.d_ring), dtype=jnp.float32),
        "self_attn": init_self_attention_params(k_self, cfg, is_global=False, layer_scale=layer_scale),
        "post_self_attn_norm": jnp.ones((cfg.n_rings, cfg.d_ring), dtype=jnp.float32),
        "self_attn_gate": jnp.array(1.0, dtype=jnp.float32),
        "cross_attn_res": init_block_attn_res_params(cfg.n_rings, cfg.d_ring),
        "pre_cross_attn_norm": jnp.ones((cfg.n_rings, cfg.d_ring), dtype=jnp.float32),
        "cross_attn": init_cross_attention_params(k_cross, cfg, layer_scale=layer_scale),
        "post_cross_attn_norm": jnp.ones((cfg.n_rings, cfg.d_ring), dtype=jnp.float32),
        "cross_attn_gate": jnp.array(1.0, dtype=jnp.float32),
        "moe_res": init_block_attn_res_params(cfg.n_rings, cfg.d_ring),
        "pre_moe_norm": jnp.ones((cfg.n_rings, cfg.d_ring), dtype=jnp.float32),
        "moe": init_moe_params(k_moe, cfg, layer_scale=layer_scale),
        "post_moe_norm": jnp.ones((cfg.n_rings, cfg.d_ring), dtype=jnp.float32),
        "moe_gate": jnp.array(1.0, dtype=jnp.float32),
        "step_bias": jnp.zeros((cfg.n_rings, cfg.d_ring), dtype=jnp.float32),
    }


def _init_decoder_loop_adapter(cfg: ArchV2Config) -> dict[str, Any]:
    """Per-pass Block AttnRes queries, contraction scales, and step bias for Looped Decoder."""
    n = cfg.n_decoder_layers
    return {
        "self_attn_res_list": [init_block_attn_res_params(cfg.n_rings, cfg.d_ring) for _ in range(n)],
        "cross_attn_res_list": [init_block_attn_res_params(cfg.n_rings, cfg.d_ring) for _ in range(n)],
        "moe_res_list": [init_block_attn_res_params(cfg.n_rings, cfg.d_ring) for _ in range(n)],
        "self_scales": jnp.ones((n,), dtype=jnp.float32),
        "cross_scales": jnp.ones((n,), dtype=jnp.float32),
        "moe_scales": jnp.ones((n,), dtype=jnp.float32),
        "step_bias": jnp.zeros((cfg.n_rings, cfg.d_ring), dtype=jnp.float32),
    }


def init_arch_v2_params(key: Array, cfg: ArchV2Config) -> dict[str, Any]:
    """Initialize all `Model1ArchV2` parameters (Fixed or Looped Causal Encoder, Decoder, Memory, JEPA)."""
    keys = jax.random.split(key, 12)
    eff_enc = max(1, cfg.effective_encoder_layers())
    eff_dec = max(1, cfg.effective_decoder_layers())
    enc_scale = 1.0 / math.sqrt(2.0 * float(eff_enc))
    dec_scale = 1.0 / math.sqrt(3.0 * float(eff_dec))

    k_vt, k_vin, k_vout, k_lm = jax.random.split(keys[0], 4)
    vocab_tables = (
        jax.random.normal(k_vt, (cfg.n_vocab_rings, cfg.vocab_size, cfg.d_vocab), dtype=jnp.float32) * 0.02
    )
    vocab_to_trunk = (
        jax.random.normal(k_vin, (cfg.n_vocab_rings, cfg.d_vocab, cfg.n_rings, cfg.d_ring), dtype=jnp.float32)
        / math.sqrt(float(cfg.d_vocab))
    )
    trunk_to_vocab = (
        jax.random.normal(k_vout, (cfg.n_rings, cfg.d_ring, cfg.n_vocab_rings, cfg.d_vocab), dtype=jnp.float32)
        / math.sqrt(float(cfg.d_ring))
    )

    params: dict[str, Any] = {
        "vocab_tables": vocab_tables,
        "vocab_to_trunk": vocab_to_trunk,
        "trunk_to_vocab": trunk_to_vocab,
        "encoder_final_attn_res": init_block_attn_res_params(cfg.n_rings, cfg.d_ring),
        "encoder_final_norm": jnp.ones((cfg.n_rings, cfg.d_ring), dtype=jnp.float32),
        "memory_projector": init_memory_projector_params(keys[3], cfg),
        "decoder_final_attn_res": init_block_attn_res_params(cfg.n_rings, cfg.d_ring),
        "decoder_final_norm": jnp.ones((cfg.n_rings, cfg.d_ring), dtype=jnp.float32),
    }

    if cfg.is_encoder_looped:
        pre_keys = jax.random.split(keys[1], max(1, cfg.n_encoder_preamble))
        core_keys = jax.random.split(keys[6], cfg.n_encoder_core)
        coda_keys = jax.random.split(keys[7], max(1, cfg.n_encoder_coda))
        params["encoder_preamble_layers"] = [
            _init_encoder_layer(
                pre_keys[i],
                cfg,
                is_global=cfg.is_global_looped_encoder_layer("preamble", i),
                layer_scale=enc_scale,
            )
            for i in range(cfg.n_encoder_preamble)
        ]
        params["encoder_core_layers"] = [
            _init_encoder_layer(
                core_keys[i],
                cfg,
                is_global=cfg.is_global_looped_encoder_layer("core", i),
                layer_scale=enc_scale,
            )
            for i in range(cfg.n_encoder_core)
        ]
        params["encoder_coda_layers"] = [
            _init_encoder_layer(
                coda_keys[i],
                cfg,
                is_global=cfg.is_global_looped_encoder_layer("coda", i),
                layer_scale=enc_scale,
            )
            for i in range(cfg.n_encoder_coda)
        ]
        n_adapters = max(cfg.max_loop_adapters, cfg.n_encoder_loops, cfg.trained_loop_passes)
        params["encoder_loop_adapters"] = [_init_encoder_loop_adapter(cfg) for _ in range(n_adapters)]
    else:
        enc_keys = jax.random.split(keys[1], cfg.n_encoder_layers)
        params["encoder_layers"] = [
            _init_encoder_layer(
                enc_keys[i], cfg, is_global=cfg.is_global_encoder_layer(i), layer_scale=enc_scale
            )
            for i in range(cfg.n_encoder_layers)
        ]

    dec_keys = jax.random.split(keys[2], cfg.n_decoder_layers)
    params["decoder_layers"] = [
        _init_decoder_layer(dec_keys[i], cfg, layer_scale=dec_scale) for i in range(cfg.n_decoder_layers)
    ]
    if cfg.is_decoder_looped:
        n_dec_adapters = max(cfg.max_loop_adapters, cfg.n_decoder_loops)
        params["decoder_loop_adapters"] = [_init_decoder_loop_adapter(cfg) for _ in range(n_dec_adapters)]

    if not cfg.tie_word_embeddings:
        params["lm_head_tables"] = (
            jax.random.normal(k_lm, (cfg.n_vocab_rings, cfg.vocab_size, cfg.d_vocab), dtype=jnp.float32)
            * 0.02
        )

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

    if cfg.use_jepa:
        params["jepa"] = init_jepa_params(keys[5], cfg)
        if cfg.jepa_target_mode == "ema_encoder":
            ema_keys = [
                "vocab_tables",
                "vocab_to_trunk",
                "encoder_final_attn_res",
                "encoder_final_norm",
            ]
            if cfg.is_encoder_looped:
                ema_keys.extend(
                    [
                        "encoder_preamble_layers",
                        "encoder_core_layers",
                        "encoder_coda_layers",
                        "encoder_loop_adapters",
                    ]
                )
            else:
                ema_keys.append("encoder_layers")
            online_copy = {k: params[k] for k in ema_keys}
            params["jepa_ema_encoder"] = jax.tree_util.tree_map(jnp.array, online_copy)

    return params


def _embed_tokens(
    token_ids: Array,
    vocab_tables: Array,
    vocab_to_trunk: Array,
    cfg: ArchV2Config,
) -> Array:
    emb_vr = jnp.transpose(vocab_tables[:, token_ids, :], (1, 2, 0, 3))
    h_r = jnp.einsum("btvd,vdcr->btcr", emb_vr, vocab_to_trunk)
    scale = math.sqrt(float(cfg.d_ring))
    return (h_r * scale).reshape(token_ids.shape[0], token_ids.shape[1], cfg.d_model)


def _lm_head(hidden_states: Array, params: dict[str, Any], cfg: ArchV2Config) -> Array:
    b_size, t_len, _ = hidden_states.shape
    h_r = hidden_states.reshape(b_size, t_len, cfg.n_rings, cfg.d_ring)
    v_lat = jnp.einsum("btcr,crvd->btvd", h_r, params["trunk_to_vocab"].astype(hidden_states.dtype))
    tables = (
        params["vocab_tables"] if cfg.tie_word_embeddings else params["lm_head_tables"]
    ).astype(hidden_states.dtype)
    logits = jnp.einsum("btvd,vod->bto", v_lat, tables)
    return softcap_logits(logits, cfg.final_logit_softcap)


def _apply_engram_site(
    state: Array,
    site_idx: int,
    engram_embeddings: dict[str, Array] | None,
    engram_site_gates: dict[str, list[dict[str, Array]]] | None,
    cfg: ArchV2Config,
    bank_gates: Array | None,
) -> Array:
    if not engram_embeddings or engram_site_gates is None:
        return state
    delta_e = jnp.zeros_like(state)
    for b_i, spec in enumerate(cfg.engram_banks):
        g_scale = jnp.array(1.0, dtype=jnp.float32) if bank_gates is None else bank_gates[b_i]
        delta_e = delta_e + apply_engram_site_gate(
            state,
            engram_embeddings[spec.name],
            engram_site_gates[spec.name][site_idx],
            g_scale,
            eps=cfg.rms_norm_eps,
        )
    return state + delta_e


def _run_single_encoder_layer(
    blocks: list[Array],
    partial_sum: Array | None,
    layer: dict[str, Any],
    cfg: ArchV2Config,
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
    """Execute one Causal Encoder layer (Block AttnRes -> Hybrid GQA -> QuatGP Sparse MoE)."""
    attn_res_p = layer["attn_res"] if attn_res_override is None else attn_res_override
    moe_res_p = layer["moe_res"] if moe_res_override is None else moe_res_override

    cands = blocks if partial_sum is None else [*blocks, partial_sum]
    h_attn = apply_block_attn_res(cands, attn_res_p, eps=cfg.rms_norm_eps)
    bias = layer["step_bias"] if step_bias_override is None else step_bias_override
    h_attn = h_attn + bias.reshape(1, 1, cfg.d_model).astype(h_attn.dtype)

    h_attn_in = ring_rms_norm(h_attn, layer["pre_attn_norm"], eps=cfg.rms_norm_eps)
    attn_raw, kv, v_cur = apply_causal_self_attention(
        h_attn_in,
        layer["attn"],
        cfg,
        is_global=is_global,
        sliding_window=cfg.encoder_sliding_window,
        past_kv=past_kv,
        v0_ref=v0_ref,
    )
    attn_delta = (
        ring_rms_norm(attn_raw, layer["post_attn_norm"], eps=cfg.rms_norm_eps)
        * layer["attn_gate"].astype(attn_raw.dtype)
        * jnp.asarray(attn_scale, dtype=attn_raw.dtype)
    )
    partial_sum = attn_delta if partial_sum is None else (partial_sum + attn_delta)

    cands_moe = [*blocks, partial_sum]
    h_moe = apply_block_attn_res(cands_moe, moe_res_p, eps=cfg.rms_norm_eps)
    h_moe_in = ring_rms_norm(h_moe, layer["pre_moe_norm"], eps=cfg.rms_norm_eps)
    moe_raw, load = apply_sparse_moe(h_moe_in, layer["moe"], cfg)
    moe_delta = (
        ring_rms_norm(moe_raw, layer["post_moe_norm"], eps=cfg.rms_norm_eps)
        * layer["moe_gate"].astype(moe_raw.dtype)
        * jnp.asarray(moe_scale, dtype=moe_raw.dtype)
    )
    partial_sum = partial_sum + moe_delta
    return partial_sum, kv, load, v_cur


def _run_encoder_stack(
    h0: Array,
    enc_params: dict[str, Any],
    cfg: ArchV2Config,
    *,
    n_loops: int | None = None,
    past_kvs: list[KVCache | None] | None = None,
    engram_embeddings: dict[str, Array] | None = None,
    engram_site_gates: dict[str, list[dict[str, Array]]] | None = None,
    bank_gates: Array | None = None,
) -> tuple[Array, list[KVCache], list[Array]]:
    """Run strictly-causal Encoder (fixed-depth or looped Preamble -> Core x R -> Coda)."""
    blocks: list[Array] = [h0]
    partial_sum: Array | None = None
    present_kvs: list[KVCache] = []
    expert_loads: list[Array] = []
    v0_ref: Array | None = None
    site_map = {pos: s_idx for s_idx, pos in enumerate(cfg.engram_sites)}

    if not cfg.is_encoder_looped:
        block_ids = cfg.encoder_block_ids()
        layers = enc_params["encoder_layers"]
        for i, layer in enumerate(layers):
            is_global = cfg.is_global_encoder_layer(i)
            past_kv = past_kvs[i] if past_kvs is not None else None
            partial_sum, kv, load, v_cur = _run_single_encoder_layer(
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

            if i in site_map:
                partial_sum = _apply_engram_site(
                    partial_sum, site_map[i], engram_embeddings, engram_site_gates, cfg, bank_gates
                )

            is_block_end = (i == len(layers) - 1) or (block_ids[i + 1] != block_ids[i])
            if is_block_end:
                blocks.append(partial_sum)
                partial_sum = None
    else:
        loops = cfg.n_encoder_loops if n_loops is None else int(n_loops)
        kv_cursor = 0

        # 1. Preamble
        for i, layer in enumerate(enc_params["encoder_preamble_layers"]):
            is_global = cfg.is_global_looped_encoder_layer("preamble", i)
            past_kv = past_kvs[kv_cursor] if past_kvs is not None else None
            partial_sum, kv, load, v_cur = _run_single_encoder_layer(
                blocks, partial_sum, layer, cfg, is_global=is_global, past_kv=past_kv, v0_ref=v0_ref
            )
            if kv_cursor == 0 and not is_global:
                v0_ref = v_cur
            present_kvs.append(kv)
            expert_loads.append(load)
            kv_cursor += 1
        if partial_sum is not None:
            if 0 in site_map:
                partial_sum = _apply_engram_site(
                    partial_sum, site_map[0], engram_embeddings, engram_site_gates, cfg, bank_gates
                )
            blocks.append(partial_sum)
            partial_sum = None

        # 2. Looped Core x R (with fixed-point test-time extrapolation guard for R > trained_loop_passes)
        adapters = enc_params["encoder_loop_adapters"]
        active_limit = max(1, min(cfg.trained_loop_passes, len(adapters)))
        ref_rms: Array | None = None

        for r in range(loops):
            is_extrap = r >= active_limit
            adapter_idx = (active_limit - 1) if is_extrap else r
            adapter = adapters[adapter_idx]
            extrap_pow = max(0, r - (active_limit - 1))
            decay = (cfg.loop_extrap_decay**extrap_pow) if is_extrap else 1.0

            pass_partial: Array | None = None
            for j, layer in enumerate(enc_params["encoder_core_layers"]):
                is_global = cfg.is_global_looped_encoder_layer("core", j)
                past_kv = past_kvs[kv_cursor] if past_kvs is not None else None
                use_bias = (j == 0) and not (is_extrap and cfg.loop_extrap_skip_step_bias)
                step_b = adapter["step_bias"] if use_bias else jnp.zeros_like(adapter["step_bias"])
                pass_partial, kv, load, v_cur = _run_single_encoder_layer(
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
                    step_bias_override=step_b,
                )
                if kv_cursor == 0 and not is_global:
                    v0_ref = v_cur
                present_kvs.append(kv)
                expert_loads.append(load)
                kv_cursor += 1

            assert pass_partial is not None
            if r == 0 and 1 in site_map:
                pass_partial = _apply_engram_site(
                    pass_partial, site_map[1], engram_embeddings, engram_site_gates, cfg, bank_gates
                )

            cur_rms = jnp.sqrt(jnp.mean(pass_partial.astype(jnp.float32) ** 2, axis=-1, keepdims=True) + 1e-8)
            if r == active_limit - 1:
                ref_rms = cur_rms
            elif is_extrap and ref_rms is not None:
                cap = ref_rms * float(cfg.loop_extrap_norm_cap)
                scale_back = jnp.minimum(1.0, cap / (cur_rms + 1e-8)).astype(pass_partial.dtype)
                pass_partial = pass_partial * scale_back

            if is_extrap and cfg.loop_extrap_replace_hist and len(blocks) > 1:
                blocks[-1] = pass_partial
            else:
                blocks.append(pass_partial)

        # 3. Coda
        for i, layer in enumerate(enc_params["encoder_coda_layers"]):
            is_global = cfg.is_global_looped_encoder_layer("coda", i)
            past_kv = past_kvs[kv_cursor] if past_kvs is not None else None
            partial_sum, kv, load, v_cur = _run_single_encoder_layer(
                blocks, partial_sum, layer, cfg, is_global=is_global, past_kv=past_kv, v0_ref=v0_ref
            )
            present_kvs.append(kv)
            expert_loads.append(load)
            kv_cursor += 1
        if partial_sum is not None:
            blocks.append(partial_sum)
            partial_sum = None

    final_cands = blocks if partial_sum is None else [*blocks, partial_sum]
    h_final = apply_block_attn_res(final_cands, enc_params["encoder_final_attn_res"], eps=cfg.rms_norm_eps)
    h_final = ring_rms_norm(h_final, enc_params["encoder_final_norm"], eps=cfg.rms_norm_eps)
    return h_final, present_kvs, expert_loads


def encode_causal(
    params: dict[str, Any],
    token_ids: Array,
    cfg: ArchV2Config,
    *,
    n_encoder_loops: int | None = None,
    past_kvs: list[KVCache | None] | None = None,
    bank_gates: Array | None = None,
    precomputed_engram_embeds: dict[str, Array] | None = None,
    span_mask: Array | None = None,
) -> EncoderOutput:
    """Run the Online Causal Encoder -> Shared Cross-KV Memory + JEPA Context Latents."""
    h0 = _embed_tokens(token_ids, params["vocab_tables"], params["vocab_to_trunk"], cfg)

    use_engram_here = cfg.use_engram and ("engram_tables" in params) and (span_mask is None)
    if span_mask is not None and "jepa" in params:
        mask_emb = params["jepa"]["mask_token_embed"].astype(h0.dtype)[None, None, :]
        h0 = jnp.where(span_mask[:, :, None], mask_emb, h0)

    engram_embeds: dict[str, Array] | None = None
    if use_engram_here and cfg.engram_banks:
        if precomputed_engram_embeds is not None:
            engram_embeds = precomputed_engram_embeds
        else:
            engram_embeds = {}
            for spec in cfg.engram_banks:
                layout = build_engram_layout(spec)
                engram_embeds[spec.name] = lookup_engram_bank(
                    token_ids, params["engram_tables"][spec.name], layout
                )

    enc_hidden, enc_kvs, enc_loads = _run_encoder_stack(
        h0,
        params,
        cfg,
        n_loops=n_encoder_loops,
        past_kvs=past_kvs,
        engram_embeddings=engram_embeds,
        engram_site_gates=params.get("engram_site_gates"),
        bank_gates=bank_gates,
    )
    memory = project_encoder_cross_kv(enc_hidden, params["memory_projector"], cfg)

    s_ctx: Array | None = None
    if cfg.use_jepa and "jepa" in params:
        jp = params["jepa"]
        s_ctx = project_to_jepa_latent(
            enc_hidden, jp["online_proj_w"], jp["online_ln_w"], jp["online_ln_b"], eps=cfg.rms_norm_eps
        )

    return EncoderOutput(
        hidden_states=enc_hidden,
        memory=memory,
        present_kvs=enc_kvs,
        expert_loads=enc_loads,
        jepa_latents=s_ctx,
    )


def _encode_ema_target(
    params: dict[str, Any],
    token_ids: Array,
    cfg: ArchV2Config,
    *,
    n_encoder_loops: int | None = None,
) -> Array:
    """Forward-only, strictly stop-gradient EMA Target Encoder `E_xi`."""
    ema_p = jax.lax.stop_gradient(params["jepa_ema_encoder"])
    h0 = _embed_tokens(token_ids, ema_p["vocab_tables"], ema_p["vocab_to_trunk"], cfg)
    target_h, _, _ = _run_encoder_stack(h0, ema_p, cfg, n_loops=n_encoder_loops)
    return jax.lax.stop_gradient(target_h)


def decode_causal(
    params: dict[str, Any],
    decoder_ids: Array,
    memory: CausalMemoryCache,
    cfg: ArchV2Config,
    *,
    causal_cross: bool = True,
    q_pos_offset: int = 0,
    n_decoder_loops: int | None = None,
    past_kvs: list[KVCache | None] | None = None,
    latent_plan: Array | None = None,
) -> tuple[Array, Array, list[KVCache], list[Array]]:
    """Run the Causal Decoder (Local Self-Attn -> Causal/Seq2Seq Cross-Attn -> QuatGP MoE -> LM Head)."""
    h0 = _embed_tokens(decoder_ids, params["vocab_tables"], params["vocab_to_trunk"], cfg)
    t_dec = decoder_ids.shape[1]
    past_len = 0 if (past_kvs is None or past_kvs[0] is None) else past_kvs[0].k.shape[1]
    q_positions = jnp.arange(q_pos_offset + past_len, q_pos_offset + past_len + t_dec, dtype=jnp.int32)

    blocks: list[Array] = [h0]
    partial_sum: Array | None = None
    present_kvs: list[KVCache] = []
    expert_loads: list[Array] = []
    v0_ref: Array | None = None
    block_ids = cfg.decoder_block_ids()
    dec_loops = cfg.n_decoder_loops if n_decoder_loops is None else int(n_decoder_loops)
    dec_adapters = params.get("decoder_loop_adapters")
    kv_cursor = 0

    for r in range(dec_loops):
        use_adapter = (dec_loops > 1) and (dec_adapters is not None)
        adapter = dec_adapters[min(r, len(dec_adapters) - 1)] if use_adapter else None
        for i, layer in enumerate(params["decoder_layers"]):
            past_kv = past_kvs[kv_cursor] if past_kvs is not None else None
            kv_cursor += 1

            self_res_p = adapter["self_attn_res_list"][i] if adapter is not None else layer["self_attn_res"]
            cross_res_p = adapter["cross_attn_res_list"][i] if adapter is not None else layer["cross_attn_res"]
            moe_res_p = adapter["moe_res_list"][i] if adapter is not None else layer["moe_res"]
            s_scale = adapter["self_scales"][i] if adapter is not None else 1.0
            c_scale = adapter["cross_scales"][i] if adapter is not None else 1.0
            m_scale = adapter["moe_scales"][i] if adapter is not None else 1.0
            step_b = adapter["step_bias"] if (adapter is not None and i == 0) else layer["step_bias"]

            # 1. Fast Local Causal Self-Attention
            cands_s = blocks if partial_sum is None else [*blocks, partial_sum]
            h_s = apply_block_attn_res(cands_s, self_res_p, eps=cfg.rms_norm_eps)
            h_s = h_s + step_b.reshape(1, 1, cfg.d_model).astype(h_s.dtype)
            h_s_in = ring_rms_norm(h_s, layer["pre_self_attn_norm"], eps=cfg.rms_norm_eps)
            s_raw, kv, v_cur = apply_causal_self_attention(
                h_s_in,
                layer["self_attn"],
                cfg,
                is_global=False,
                sliding_window=cfg.decoder_sliding_window,
                past_kv=past_kv,
                v0_ref=v0_ref,
            )
            if r == 0 and i == 0:
                v0_ref = v_cur
            present_kvs.append(kv)
            s_delta = (
                ring_rms_norm(s_raw, layer["post_self_attn_norm"], eps=cfg.rms_norm_eps)
                * layer["self_attn_gate"].astype(s_raw.dtype)
                * jnp.asarray(s_scale, dtype=s_raw.dtype)
            )
            partial_sum = s_delta if partial_sum is None else (partial_sum + s_delta)

            # 2. Strictly-Causal (or Prompt-Conditioned) Cross-Attention to Shared Encoder Memory
            cands_c = [*blocks, partial_sum]
            h_c = apply_block_attn_res(cands_c, cross_res_p, eps=cfg.rms_norm_eps)
            h_c_in = ring_rms_norm(h_c, layer["pre_cross_attn_norm"], eps=cfg.rms_norm_eps)
            c_raw = apply_causal_cross_attention(
                h_c_in,
                memory,
                layer["cross_attn"],
                cfg,
                q_positions=q_positions,
                causal_cross=causal_cross,
            )
            c_delta = (
                ring_rms_norm(c_raw, layer["post_cross_attn_norm"], eps=cfg.rms_norm_eps)
                * layer["cross_attn_gate"].astype(c_raw.dtype)
                * jnp.asarray(c_scale, dtype=c_raw.dtype)
            )
            partial_sum = partial_sum + c_delta

            # 3. Sparse MoE + Shared Expert
            cands_m = [*blocks, partial_sum]
            h_m = apply_block_attn_res(cands_m, moe_res_p, eps=cfg.rms_norm_eps)
            h_m_in = ring_rms_norm(h_m, layer["pre_moe_norm"], eps=cfg.rms_norm_eps)
            m_raw, load = apply_sparse_moe(h_m_in, layer["moe"], cfg)
            expert_loads.append(load)
            m_delta = (
                ring_rms_norm(m_raw, layer["post_moe_norm"], eps=cfg.rms_norm_eps)
                * layer["moe_gate"].astype(m_raw.dtype)
                * jnp.asarray(m_scale, dtype=m_raw.dtype)
            )
            partial_sum = partial_sum + m_delta

            is_block_end = (i == len(params["decoder_layers"]) - 1) or (
                dec_loops == 1 and block_ids[i + 1] != block_ids[i]
            )
            if is_block_end:
                blocks.append(partial_sum)
                partial_sum = None

    final_cands = blocks if partial_sum is None else [*blocks, partial_sum]
    h_dec = apply_block_attn_res(final_cands, params["decoder_final_attn_res"], eps=cfg.rms_norm_eps)
    h_dec = ring_rms_norm(h_dec, params["decoder_final_norm"], eps=cfg.rms_norm_eps)

    if latent_plan is not None and "jepa" in params:
        h_dec = apply_latent_plan_bridge(h_dec, latent_plan, params["jepa"], cfg)

    logits = _lm_head(h_dec, params, cfg)
    return logits, h_dec, present_kvs, expert_loads


def forward_arch_v2(
    params: dict[str, Any],
    token_ids: Array,
    cfg: ArchV2Config,
    *,
    n_encoder_loops: int | None = None,
    n_decoder_loops: int | None = None,
    bank_gates: Array | None = None,
    precomputed_engram_embeds: dict[str, Array] | None = None,
    return_jepa_preds: bool = False,
) -> ArchV2Output:
    """Unified Causal Autoregressive LM forward pass (strictly causal Encoder -> Memory -> Decoder)."""
    enc = encode_causal(
        params,
        token_ids,
        cfg,
        n_encoder_loops=n_encoder_loops,
        bank_gates=bank_gates,
        precomputed_engram_embeds=precomputed_engram_embeds,
    )

    horizon_preds: list[Array] | None = None
    latent_plan: Array | None = None
    need_preds = (
        cfg.use_jepa
        and ("jepa" in params)
        and (return_jepa_preds or cfg.use_latent_plan_bridge)
        and (enc.jepa_latents is not None)
    )
    if need_preds and enc.jepa_latents is not None:
        horizon_preds = predict_jepa_horizons(enc.jepa_latents, params["jepa"], cfg)
        if cfg.use_latent_plan_bridge and horizon_preds:
            latent_plan = horizon_preds[0]

    logits, dec_h, dec_kvs, dec_loads = decode_causal(
        params,
        token_ids,
        enc.memory,
        cfg,
        causal_cross=True,
        q_pos_offset=0,
        n_decoder_loops=n_decoder_loops,
        latent_plan=latent_plan,
    )

    return ArchV2Output(
        logits=logits,
        encoder_hidden=enc.hidden_states,
        decoder_hidden=dec_h,
        memory=enc.memory,
        encoder_kvs=enc.present_kvs,
        decoder_kvs=dec_kvs,
        encoder_expert_loads=enc.expert_loads,
        decoder_expert_loads=dec_loads,
        jepa_latents=enc.jepa_latents,
        jepa_horizon_preds=horizon_preds,
    )


def forward_arch_v2_seq2seq(
    params: dict[str, Any],
    encoder_ids: Array | None,
    decoder_ids: Array,
    cfg: ArchV2Config,
    *,
    n_encoder_loops: int | None = None,
    n_decoder_loops: int | None = None,
    cached_memory: CausalMemoryCache | None = None,
    prompt_len: int | None = None,
    past_decoder_kvs: list[KVCache | None] | None = None,
) -> ArchV2Output:
    """Conditional Encoder-Decoder Seq2Seq mode (encode prompt once, decode target incrementally)."""
    if cached_memory is None:
        if encoder_ids is None:
            raise ValueError("Must supply either encoder_ids or cached_memory")
        enc = encode_causal(params, encoder_ids, cfg, n_encoder_loops=n_encoder_loops)
        memory = enc.memory
        enc_h = enc.hidden_states
        enc_kvs = enc.present_kvs
        enc_loads = enc.expert_loads
        s_ctx = enc.jepa_latents
        p_len = encoder_ids.shape[1]
    else:
        memory = cached_memory
        enc_h = jnp.zeros((decoder_ids.shape[0], 0, cfg.d_model), dtype=jnp.float32)
        enc_kvs = []
        enc_loads = []
        s_ctx = None
        p_len = int(prompt_len) if prompt_len is not None else max(0, int(memory.end_pos[-1]) + 1)

    logits, dec_h, dec_kvs, dec_loads = decode_causal(
        params,
        decoder_ids,
        memory,
        cfg,
        causal_cross=False,
        q_pos_offset=p_len,
        n_decoder_loops=n_decoder_loops,
        past_kvs=past_decoder_kvs,
        latent_plan=None,
    )

    return ArchV2Output(
        logits=logits,
        encoder_hidden=enc_h,
        decoder_hidden=dec_h,
        memory=memory,
        encoder_kvs=enc_kvs,
        decoder_kvs=dec_kvs,
        encoder_expert_loads=enc_loads,
        decoder_expert_loads=dec_loads,
        jepa_latents=s_ctx,
        jepa_horizon_preds=None,
    )


def _cross_entropy_loss(logits: Array, targets: Array) -> Array:
    log_probs = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
    nll = -jnp.take_along_axis(log_probs, targets[..., None], axis=-1)[..., 0]
    return jnp.mean(nll)


def forward_arch_v2_train_loss(
    params: dict[str, Any],
    token_ids: Array,
    cfg: ArchV2Config,
    rng_key: Array,
    *,
    bank_gates: Array | None = None,
) -> tuple[Array, dict[str, Array], list[Array], list[Array]]:
    """Compute joint Causal LM + Multi-Horizon JEPA + optional Span-Masked JEPA training loss."""
    k_reg, k_mask = jax.random.split(rng_key, 2)
    out = forward_arch_v2(
        params,
        token_ids,
        cfg,
        bank_gates=bank_gates,
        return_jepa_preds=cfg.use_jepa,
    )

    lm_loss = _cross_entropy_loss(out.logits[:, :-1, :], token_ids[:, 1:])
    total_loss = lm_loss
    metrics: dict[str, Array] = {"lm_loss": lm_loss}

    if cfg.use_jepa and ("jepa" in params) and (out.jepa_latents is not None):
        if cfg.jepa_target_mode == "ema_encoder" and "jepa_ema_encoder" in params:
            target_h = _encode_ema_target(params, token_ids, cfg)
        else:
            target_h = jax.lax.stop_gradient(out.encoder_hidden)

        masked_s_ctx: Array | None = None
        span_mask: Array | None = None
        if cfg.jepa_span_mask_ratio > 0.0:
            span_mask = sample_contiguous_span_mask(
                k_mask,
                token_ids.shape[0],
                token_ids.shape[1],
                mask_ratio=cfg.jepa_span_mask_ratio,
                block_size=cfg.jepa_span_block_size,
            )
            masked_enc = encode_causal(params, token_ids, cfg, span_mask=span_mask)
            masked_s_ctx = masked_enc.jepa_latents

        jepa_loss, jepa_metrics = compute_jepa_loss(
            out.jepa_latents,
            target_h,
            params["jepa"],
            cfg,
            k_reg,
            horizon_preds=out.jepa_horizon_preds,
            masked_online_s_ctx=masked_s_ctx,
            span_mask=span_mask,
        )
        total_loss = total_loss + jepa_loss
        metrics.update(jepa_metrics)

    metrics["total_loss"] = total_loss
    return total_loss, metrics, out.encoder_expert_loads, out.decoder_expert_loads


def _unroll_encoder_branch(
    branch: dict[str, Any],
    cfg: ArchV2Config,
    loops: int,
) -> tuple[list[dict[str, Any]], list[bool], list[int]]:
    """Unroll one encoder branch (`Preamble + Core x R + Coda`) into fixed-depth layers."""
    unrolled: list[dict[str, Any]] = []
    is_global_flags: list[bool] = []
    block_ids: list[int] = []
    block_cursor = 0

    for i, layer in enumerate(branch["encoder_preamble_layers"]):
        unrolled.append(jax.tree_util.tree_map(jnp.array, layer))
        is_global_flags.append(cfg.is_global_looped_encoder_layer("preamble", i))
        block_ids.append(block_cursor)
    if branch["encoder_preamble_layers"]:
        block_cursor += 1

    adapters = branch["encoder_loop_adapters"]
    active_limit = max(1, min(cfg.trained_loop_passes, len(adapters)))
    for r in range(loops):
        adapter = adapters[min(r, active_limit - 1)]
        for j, layer in enumerate(branch["encoder_core_layers"]):
            cloned = jax.tree_util.tree_map(jnp.array, layer)
            cloned["attn_res"] = jax.tree_util.tree_map(jnp.array, adapter["attn_res_list"][j])
            cloned["moe_res"] = jax.tree_util.tree_map(jnp.array, adapter["moe_res_list"][j])
            cloned["attn_gate"] = cloned["attn_gate"] * adapter["attn_scales"][j]
            cloned["moe_gate"] = cloned["moe_gate"] * adapter["moe_scales"][j]
            cloned["step_bias"] = (
                jnp.array(adapter["step_bias"]) if j == 0 else jnp.zeros_like(adapter["step_bias"])
            )
            unrolled.append(cloned)
            is_global_flags.append(cfg.is_global_looped_encoder_layer("core", j))
            block_ids.append(block_cursor)
        block_cursor += 1

    for i, layer in enumerate(branch["encoder_coda_layers"]):
        unrolled.append(jax.tree_util.tree_map(jnp.array, layer))
        is_global_flags.append(cfg.is_global_looped_encoder_layer("coda", i))
        block_ids.append(block_cursor)

    return unrolled, is_global_flags, block_ids


def unroll_encoder_loops(
    params: dict[str, Any],
    cfg: ArchV2Config,
    *,
    n_loops: int | None = None,
) -> tuple[dict[str, Any], ArchV2Config]:
    """Zero-shock unrolling of Looped Causal Encoder (and EMA Target Encoder) into fixed depth.

    Guarantees exact 0.0 Step-0 logit drift for `n_loops <= trained_loop_passes` while giving
    every unrolled pass independent parameters to specialize further.
    """
    if not cfg.is_encoder_looped:
        raise ValueError("unroll_encoder_loops requires a looped encoder config (n_encoder_core > 0)")
    loops = cfg.n_encoder_loops if n_loops is None else int(n_loops)

    unrolled_layers, is_global_flags, block_ids = _unroll_encoder_branch(params, cfg, loops)
    new_params = {
        k: v
        for k, v in params.items()
        if k
        not in (
            "encoder_preamble_layers",
            "encoder_core_layers",
            "encoder_coda_layers",
            "encoder_loop_adapters",
        )
    }
    new_params["encoder_layers"] = unrolled_layers

    if "jepa_ema_encoder" in params:
        ema_unrolled, _, _ = _unroll_encoder_branch(params["jepa_ema_encoder"], cfg, loops)
        new_ema = {
            k: v
            for k, v in params["jepa_ema_encoder"].items()
            if k
            not in (
                "encoder_preamble_layers",
                "encoder_core_layers",
                "encoder_coda_layers",
                "encoder_loop_adapters",
            )
        }
        new_ema["encoder_layers"] = ema_unrolled
        new_params["jepa_ema_encoder"] = new_ema

    # Map looped Engram sites (0 = preamble end, 1 = pass-0 core end) onto exact unrolled layer indices
    mapped_sites: list[int] = []
    for s in cfg.engram_sites:
        if s == 0 and cfg.n_encoder_preamble > 0:
            mapped_sites.append(cfg.n_encoder_preamble - 1)
        elif s == 1:
            mapped_sites.append(cfg.n_encoder_preamble + cfg.n_encoder_core - 1)
        else:
            mapped_sites.append(min(s, len(unrolled_layers) - 1))

    new_cfg = replace(
        cfg,
        n_encoder_layers=len(unrolled_layers),
        n_encoder_preamble=0,
        n_encoder_core=0,
        n_encoder_coda=0,
        n_encoder_loops=1,
        trained_loop_passes=1,
        encoder_layer_is_global=tuple(is_global_flags),
        encoder_layer_block_ids=tuple(block_ids),
        engram_sites=tuple(mapped_sites),
    )
    return new_params, new_cfg


def detach_jepa_for_inference(params: dict[str, Any], cfg: ArchV2Config) -> dict[str, Any]:
    """Strip stop-grad EMA Target Encoder and training-only JEPA leaves for minimal serving footprint."""
    out = {k: v for k, v in params.items() if k != "jepa_ema_encoder"}
    if not cfg.use_latent_plan_bridge:
        out.pop("jepa", None)
    elif "jepa" in out:
        strip_keys = {"ema_proj_w", "ema_ln_w", "ema_ln_b", "span_mask_query", "mask_token_embed"}
        out["jepa"] = {k: v for k, v in out["jepa"].items() if k not in strip_keys}
    return out
