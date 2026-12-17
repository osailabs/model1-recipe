"""Full `Model1ArchV2` functional JAX model: Causal Encoder-Decoder + First-Class JEPA.

Supports two unified operating modes using the exact same weights:
  1. Unified Causal LM Mode (`forward_arch_v2`):
     Single sequence `token_ids [B, T]` -> Strictly-Causal Encoder -> Shared Cross-KV Memory
     (stride `S >= 1`, causal boundary `end_pos <= t`) -> Strictly-Causal Decoder + optional
     Zero-Init JEPA Latent Plan Bridge. Every token predicts `t+1` with exact 0.0 future leakage.
  2. Conditional Seq2Seq Mode (`forward_arch_v2_seq2seq`):
     Encode prompt `encoder_ids` ONCE into Shared Cross-KV Memory -> stream decode `decoder_ids`
     with full prompt cross-attention + fast O(W) local decoder self-attention.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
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
    }


def _init_decoder_layer(
    key: Array,
    cfg: ArchV2Config,
    *,
    layer_scale: float,
) -> dict[str, Any]:
    k_self, k_cross, k_moe = jax.random.split(key, 3)
    return {
        # 1. Local Causal Self-Attention
        "self_attn_res": init_block_attn_res_params(cfg.n_rings, cfg.d_ring),
        "pre_self_attn_norm": jnp.ones((cfg.n_rings, cfg.d_ring), dtype=jnp.float32),
        "self_attn": init_self_attention_params(k_self, cfg, is_global=False, layer_scale=layer_scale),
        "post_self_attn_norm": jnp.ones((cfg.n_rings, cfg.d_ring), dtype=jnp.float32),
        "self_attn_gate": jnp.array(1.0, dtype=jnp.float32),
        # 2. Strictly-Causal Cross-Attention to Shared Encoder Memory
        "cross_attn_res": init_block_attn_res_params(cfg.n_rings, cfg.d_ring),
        "pre_cross_attn_norm": jnp.ones((cfg.n_rings, cfg.d_ring), dtype=jnp.float32),
        "cross_attn": init_cross_attention_params(k_cross, cfg, layer_scale=layer_scale),
        "post_cross_attn_norm": jnp.ones((cfg.n_rings, cfg.d_ring), dtype=jnp.float32),
        "cross_attn_gate": jnp.array(1.0, dtype=jnp.float32),
        # 3. Sparse MoE + Shared Expert
        "moe_res": init_block_attn_res_params(cfg.n_rings, cfg.d_ring),
        "pre_moe_norm": jnp.ones((cfg.n_rings, cfg.d_ring), dtype=jnp.float32),
        "moe": init_moe_params(k_moe, cfg, layer_scale=layer_scale),
        "post_moe_norm": jnp.ones((cfg.n_rings, cfg.d_ring), dtype=jnp.float32),
        "moe_gate": jnp.array(1.0, dtype=jnp.float32),
    }


def init_arch_v2_params(key: Array, cfg: ArchV2Config) -> dict[str, Any]:
    """Initialize all `Model1ArchV2` parameters (Causal Encoder, Decoder, Cross-KV Memory, JEPA)."""
    keys = jax.random.split(key, 10)
    enc_scale = 1.0 / math.sqrt(2.0 * float(max(1, cfg.n_encoder_layers)))
    dec_scale = 1.0 / math.sqrt(3.0 * float(max(1, cfg.n_decoder_layers)))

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

    enc_keys = jax.random.split(keys[1], cfg.n_encoder_layers)
    encoder_layers = [
        _init_encoder_layer(
            enc_keys[i], cfg, is_global=cfg.is_global_encoder_layer(i), layer_scale=enc_scale
        )
        for i in range(cfg.n_encoder_layers)
    ]

    dec_keys = jax.random.split(keys[2], cfg.n_decoder_layers)
    decoder_layers = [
        _init_decoder_layer(dec_keys[i], cfg, layer_scale=dec_scale) for i in range(cfg.n_decoder_layers)
    ]

    params: dict[str, Any] = {
        "vocab_tables": vocab_tables,
        "vocab_to_trunk": vocab_to_trunk,
        "trunk_to_vocab": trunk_to_vocab,
        "encoder_layers": encoder_layers,
        "encoder_final_attn_res": init_block_attn_res_params(cfg.n_rings, cfg.d_ring),
        "encoder_final_norm": jnp.ones((cfg.n_rings, cfg.d_ring), dtype=jnp.float32),
        "memory_projector": init_memory_projector_params(keys[3], cfg),
        "decoder_layers": decoder_layers,
        "decoder_final_attn_res": init_block_attn_res_params(cfg.n_rings, cfg.d_ring),
        "decoder_final_norm": jnp.ones((cfg.n_rings, cfg.d_ring), dtype=jnp.float32),
    }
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
            # Deep stop-gradient EMA copy of the Causal Encoder trunk (pure semantic target branch)
            online_copy = {
                "vocab_tables": params["vocab_tables"],
                "vocab_to_trunk": params["vocab_to_trunk"],
                "encoder_layers": params["encoder_layers"],
                "encoder_final_attn_res": params["encoder_final_attn_res"],
                "encoder_final_norm": params["encoder_final_norm"],
            }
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


def _run_encoder_stack(
    h0: Array,
    encoder_layers: list[dict[str, Any]],
    final_attn_res: dict[str, Array],
    final_norm: Array,
    cfg: ArchV2Config,
    *,
    past_kvs: list[KVCache | None] | None = None,
    engram_embeddings: dict[str, Array] | None = None,
    engram_site_gates: dict[str, list[dict[str, Array]]] | None = None,
    bank_gates: Array | None = None,
) -> tuple[Array, list[KVCache], list[Array]]:
    """Run strictly-causal Encoder layers with Block AttnRes, Hybrid GQA, QuatGP MoE & optional Engram."""
    blocks: list[Array] = [h0]
    partial_sum: Array | None = None
    present_kvs: list[KVCache] = []
    expert_loads: list[Array] = []
    v0_ref: Array | None = None
    block_ids = cfg.encoder_block_ids()
    site_map = {pos: s_idx for s_idx, pos in enumerate(cfg.engram_sites)}

    for i, layer in enumerate(encoder_layers):
        is_global = cfg.is_global_encoder_layer(i)
        past_kv = past_kvs[i] if past_kvs is not None else None

        # 1. Causal Hybrid Attention sublayer
        cands = blocks if partial_sum is None else [*blocks, partial_sum]
        h_attn = apply_block_attn_res(cands, layer["attn_res"], eps=cfg.rms_norm_eps)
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
        if i == 0 and not is_global:
            v0_ref = v_cur
        present_kvs.append(kv)
        attn_delta = (
            ring_rms_norm(attn_raw, layer["post_attn_norm"], eps=cfg.rms_norm_eps)
            * layer["attn_gate"].astype(attn_raw.dtype)
        )
        partial_sum = attn_delta if partial_sum is None else (partial_sum + attn_delta)

        # 2. Sparse MoE sublayer
        cands_moe = [*blocks, partial_sum]
        h_moe = apply_block_attn_res(cands_moe, layer["moe_res"], eps=cfg.rms_norm_eps)
        h_moe_in = ring_rms_norm(h_moe, layer["pre_moe_norm"], eps=cfg.rms_norm_eps)
        moe_raw, load = apply_sparse_moe(h_moe_in, layer["moe"], cfg)
        expert_loads.append(load)
        moe_delta = (
            ring_rms_norm(moe_raw, layer["post_moe_norm"], eps=cfg.rms_norm_eps)
            * layer["moe_gate"].astype(moe_raw.dtype)
        )
        partial_sum = partial_sum + moe_delta

        # 3. Optional Causal Engram site injection
        if (
            engram_embeddings
            and engram_site_gates is not None
            and i in site_map
        ):
            s_idx = site_map[i]
            delta_e = jnp.zeros_like(partial_sum)
            for b_i, spec in enumerate(cfg.engram_banks):
                g_scale = jnp.array(1.0, dtype=jnp.float32) if bank_gates is None else bank_gates[b_i]
                delta_e = delta_e + apply_engram_site_gate(
                    partial_sum,
                    engram_embeddings[spec.name],
                    engram_site_gates[spec.name][s_idx],
                    g_scale,
                    eps=cfg.rms_norm_eps,
                )
            partial_sum = partial_sum + delta_e

        is_block_end = (i == len(encoder_layers) - 1) or (block_ids[i + 1] != block_ids[i])
        if is_block_end:
            blocks.append(partial_sum)
            partial_sum = None

    final_cands = blocks if partial_sum is None else [*blocks, partial_sum]
    h_final = apply_block_attn_res(final_cands, final_attn_res, eps=cfg.rms_norm_eps)
    h_final = ring_rms_norm(h_final, final_norm, eps=cfg.rms_norm_eps)
    return h_final, present_kvs, expert_loads


def encode_causal(
    params: dict[str, Any],
    token_ids: Array,
    cfg: ArchV2Config,
    *,
    past_kvs: list[KVCache | None] | None = None,
    bank_gates: Array | None = None,
    precomputed_engram_embeds: dict[str, Array] | None = None,
    span_mask: Array | None = None,
) -> EncoderOutput:
    """Run the Online Causal Encoder -> Shared Cross-KV Memory + JEPA Context Latents."""
    h0 = _embed_tokens(token_ids, params["vocab_tables"], params["vocab_to_trunk"], cfg)

    # Optional Span-Masked JEPA input substitution (replaces masked positions with [JEPA_MASK])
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
        params["encoder_layers"],
        params["encoder_final_attn_res"],
        params["encoder_final_norm"],
        cfg,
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
) -> Array:
    """Forward-only, strictly stop-gradient EMA Target Encoder `E_xi`."""
    ema_p = jax.lax.stop_gradient(params["jepa_ema_encoder"])
    h0 = _embed_tokens(token_ids, ema_p["vocab_tables"], ema_p["vocab_to_trunk"], cfg)
    target_h, _, _ = _run_encoder_stack(
        h0,
        ema_p["encoder_layers"],
        ema_p["encoder_final_attn_res"],
        ema_p["encoder_final_norm"],
        cfg,
    )
    return jax.lax.stop_gradient(target_h)


def decode_causal(
    params: dict[str, Any],
    decoder_ids: Array,
    memory: CausalMemoryCache,
    cfg: ArchV2Config,
    *,
    causal_cross: bool = True,
    q_pos_offset: int = 0,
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

    for i, layer in enumerate(params["decoder_layers"]):
        past_kv = past_kvs[i] if past_kvs is not None else None

        # 1. Fast Local Causal Self-Attention
        cands_s = blocks if partial_sum is None else [*blocks, partial_sum]
        h_s = apply_block_attn_res(cands_s, layer["self_attn_res"], eps=cfg.rms_norm_eps)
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
        if i == 0:
            v0_ref = v_cur
        present_kvs.append(kv)
        s_delta = (
            ring_rms_norm(s_raw, layer["post_self_attn_norm"], eps=cfg.rms_norm_eps)
            * layer["self_attn_gate"].astype(s_raw.dtype)
        )
        partial_sum = s_delta if partial_sum is None else (partial_sum + s_delta)

        # 2. Strictly-Causal (or Prompt-Conditioned) Cross-Attention to Shared Encoder Memory
        cands_c = [*blocks, partial_sum]
        h_c = apply_block_attn_res(cands_c, layer["cross_attn_res"], eps=cfg.rms_norm_eps)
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
        )
        partial_sum = partial_sum + c_delta

        # 3. Sparse MoE + Shared Expert
        cands_m = [*blocks, partial_sum]
        h_m = apply_block_attn_res(cands_m, layer["moe_res"], eps=cfg.rms_norm_eps)
        h_m_in = ring_rms_norm(h_m, layer["pre_moe_norm"], eps=cfg.rms_norm_eps)
        m_raw, load = apply_sparse_moe(h_m_in, layer["moe"], cfg)
        expert_loads.append(load)
        m_delta = (
            ring_rms_norm(m_raw, layer["post_moe_norm"], eps=cfg.rms_norm_eps)
            * layer["moe_gate"].astype(m_raw.dtype)
        )
        partial_sum = partial_sum + m_delta

        is_block_end = (i == len(params["decoder_layers"]) - 1) or (block_ids[i + 1] != block_ids[i])
        if is_block_end:
            blocks.append(partial_sum)
            partial_sum = None

    final_cands = blocks if partial_sum is None else [*blocks, partial_sum]
    h_dec = apply_block_attn_res(final_cands, params["decoder_final_attn_res"], eps=cfg.rms_norm_eps)
    h_dec = ring_rms_norm(h_dec, params["decoder_final_norm"], eps=cfg.rms_norm_eps)

    # Optional Zero-Init JEPA Latent Plan Bridge (strictly causal when latent_plan comes from <= t)
    if latent_plan is not None and "jepa" in params:
        h_dec = apply_latent_plan_bridge(h_dec, latent_plan, params["jepa"], cfg)

    logits = _lm_head(h_dec, params, cfg)
    return logits, h_dec, present_kvs, expert_loads


def forward_arch_v2(
    params: dict[str, Any],
    token_ids: Array,
    cfg: ArchV2Config,
    *,
    bank_gates: Array | None = None,
    precomputed_engram_embeds: dict[str, Array] | None = None,
    return_jepa_preds: bool = False,
) -> ArchV2Output:
    """Unified Causal Autoregressive LM forward pass (strictly causal Encoder -> Memory -> Decoder)."""
    enc = encode_causal(
        params,
        token_ids,
        cfg,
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
    cached_memory: CausalMemoryCache | None = None,
    prompt_len: int | None = None,
    past_decoder_kvs: list[KVCache | None] | None = None,
) -> ArchV2Output:
    """Conditional Encoder-Decoder Seq2Seq mode (encode prompt once, decode target incrementally)."""
    if cached_memory is None:
        if encoder_ids is None:
            raise ValueError("Must supply either encoder_ids or cached_memory")
        enc = encode_causal(params, encoder_ids, cfg)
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


def detach_jepa_for_inference(params: dict[str, Any], cfg: ArchV2Config) -> dict[str, Any]:
    """Strip stop-grad EMA Target Encoder and training-only JEPA leaves for minimal serving footprint.

    - If `use_latent_plan_bridge=False`: strips ALL JEPA weights (0 extra inference params / FLOPs).
    - If `use_latent_plan_bridge=True`: strips `jepa_ema_encoder`, `ema_*`, and span-mask leaves while
      keeping the strictly-causal Online Projector, Predictor, and Latent Plan Bridge active.
    """
    out = {k: v for k, v in params.items() if k != "jepa_ema_encoder"}
    if not cfg.use_latent_plan_bridge:
        out.pop("jepa", None)
    elif "jepa" in out:
        strip_keys = {"ema_proj_w", "ema_ln_w", "ema_ln_b", "span_mask_query", "mask_token_embed"}
        out["jepa"] = {k: v for k, v in out["jepa"].items() if k not in strip_keys}
    return out
