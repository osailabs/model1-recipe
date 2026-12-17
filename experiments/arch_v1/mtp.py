"""Cross-KV Multi-Token Prediction (MTP) Drafter with optional Clustered Top-K Vocab Head.

Design:
  - Separate lightweight token embedder fused with the main backbone's final hidden states.
  - Stack of `mtp_depth` lightweight transformer blocks (local sliding-window + final global)
    that cross-attend directly to the main model's final global KV cache (zero MTP prefill,
    arbitrary draft length).
  - Optional two-stage Clustered Top-K Vocab Head for fast speculative decoding.
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp

from experiments.arch_v1.attention import build_causal_attn_mask
from experiments.arch_v1.config import ArchV1Config
from experiments.arch_v1.primitives import (
    apply_gated_activation,
    apply_partial_rope,
    rms_norm,
    rotary_cos_sin,
    softcap_logits,
)

Array = jax.Array


def _init_mtp_block(
    key: Array,
    cfg: ArchV1Config,
    *,
    main_kv_dim: int,
) -> dict[str, Array]:
    keys = jax.random.split(key, 10)
    d = cfg.mtp_dim
    h_dim = cfg.mtp_head_dim
    q_dim = cfg.mtp_num_heads * h_dim
    kv_dim = cfg.mtp_num_kv_heads * h_dim
    ff_dim = cfg.mtp_intermediate_dim
    s = 0.02

    block: dict[str, Array] = {
        "pre_self_norm": jnp.ones((d,), dtype=jnp.float32),
        "post_self_norm": jnp.ones((d,), dtype=jnp.float32),
        "q_w": jax.random.normal(keys[0], (d, q_dim), dtype=jnp.float32) * s,
        "k_w": jax.random.normal(keys[1], (d, kv_dim), dtype=jnp.float32) * s,
        "v_w": jax.random.normal(keys[2], (d, kv_dim), dtype=jnp.float32) * s,
        "o_w": jax.random.normal(keys[3], (q_dim, d), dtype=jnp.float32) * s,
        "pre_cross_norm": jnp.ones((d,), dtype=jnp.float32),
        "post_cross_norm": jnp.ones((d,), dtype=jnp.float32),
        "cross_q_w": jax.random.normal(keys[4], (d, q_dim), dtype=jnp.float32) * s,
        "cross_k_w": jax.random.normal(keys[5], (main_kv_dim, kv_dim), dtype=jnp.float32) * s,
        "cross_v_w": jax.random.normal(keys[6], (main_kv_dim, kv_dim), dtype=jnp.float32) * s,
        "cross_o_w": jax.random.normal(keys[7], (q_dim, d), dtype=jnp.float32) * s,
        "pre_ffn_norm": jnp.ones((d,), dtype=jnp.float32),
        "post_ffn_norm": jnp.ones((d,), dtype=jnp.float32),
        "ffn_gate_up": jax.random.normal(keys[8], (d, 2 * ff_dim), dtype=jnp.float32) * s,
        "ffn_down": jax.random.normal(keys[9], (ff_dim, d), dtype=jnp.float32) * s,
    }
    if cfg.qk_norm:
        block["q_norm"] = jnp.ones((h_dim,), dtype=jnp.float32)
        block["k_norm"] = jnp.ones((h_dim,), dtype=jnp.float32)
        block["cross_q_norm"] = jnp.ones((h_dim,), dtype=jnp.float32)
        block["cross_k_norm"] = jnp.ones((h_dim,), dtype=jnp.float32)
    return block


def init_mtp_params(key: Array, cfg: ArchV1Config) -> dict[str, Any]:
    """Initialize the Cross-KV Multi-Token Prediction drafter pytree."""
    k_emb, k_hp, k_fp, k_head, k_cl, *block_keys = jax.random.split(key, cfg.mtp_depth + 5)
    d = cfg.mtp_dim
    main_kv_dim = cfg.num_global_kv_heads * cfg.global_head_dim

    params: dict[str, Any] = {
        "embed_tokens": jax.random.normal(k_emb, (cfg.vocab_size, d), dtype=jnp.float32) * 0.02,
        # Ring-factored hidden projection so trunk width growth leaves MTP exact 0.0 drift!
        "hidden_proj": jax.random.normal(k_hp, (cfg.n_rings, cfg.d_ring, d), dtype=jnp.float32)
        * 0.02,
        "hidden_in_alpha": jnp.ones((cfg.n_rings,), dtype=jnp.float32),
        "embed_norm": jnp.ones((d,), dtype=jnp.float32),
        "hidden_norm": jnp.ones((d,), dtype=jnp.float32),
        "fusion_proj": jax.random.normal(k_fp, (2 * d, d), dtype=jnp.float32) * 0.02,
        "blocks": [
            _init_mtp_block(bk, cfg, main_kv_dim=main_kv_dim) for bk in block_keys
        ],
        "final_norm": jnp.ones((d,), dtype=jnp.float32),
    }

    if cfg.mtp_use_clustered_head:
        n_clusters = min(cfg.mtp_num_clusters, cfg.vocab_size)
        cluster_size = math.ceil(cfg.vocab_size / n_clusters)
        padded_vocab = n_clusters * cluster_size
        params["cluster_proj"] = jax.random.normal(k_cl, (d, n_clusters), dtype=jnp.float32) * 0.02
        params["token_weight"] = (
            jax.random.normal(k_head, (padded_vocab, d), dtype=jnp.float32) / math.sqrt(float(d))
        )
    else:
        params["lm_head"] = jax.random.normal(k_head, (d, cfg.vocab_size), dtype=jnp.float32) * 0.02

    return params


def _fuse_mtp_inputs(
    main_hidden: Array,
    token_ids: Array,
    params: dict[str, Any],
    cfg: ArchV1Config,
) -> Array:
    b_size, t_len, _ = main_hidden.shape
    orig_dtype = main_hidden.dtype
    n_rings, d_ring, _ = params["hidden_proj"].shape

    tok_emb = rms_norm(
        params["embed_tokens"][token_ids].astype(orig_dtype),
        params["embed_norm"],
        eps=cfg.rms_norm_eps,
    )
    hr = main_hidden.reshape(b_size, t_len, n_rings, d_ring) * params["hidden_in_alpha"].astype(
        orig_dtype
    )[None, None, :, None]
    h_proj = jnp.einsum("btcd,cdo->bto", hr, params["hidden_proj"].astype(orig_dtype))
    h_proj = rms_norm(h_proj, params["hidden_norm"], eps=cfg.rms_norm_eps)
    return jnp.einsum(
        "bti,io->bto",
        jnp.concatenate([tok_emb, h_proj], axis=-1),
        params["fusion_proj"].astype(orig_dtype),
    )


def _apply_mtp_block(
    x: Array,
    main_kv_flat: tuple[Array, Array],
    block: dict[str, Array],
    cfg: ArchV1Config,
    *,
    is_global: bool,
    past_self_kv: tuple[Array, Array] | None = None,
    cross_mask: Array | None = None,
) -> tuple[Array, tuple[Array, Array]]:
    b_size, t_len, _ = x.shape
    orig_dtype = x.dtype
    n_h = cfg.mtp_num_heads
    n_kv = cfg.mtp_num_kv_heads
    h_dim = cfg.mtp_head_dim
    repeats = n_h // n_kv
    scale = 1.0 if cfg.qk_norm else (1.0 / math.sqrt(float(h_dim)))
    sliding = None if is_global else cfg.mtp_sliding_window_size

    # 1. Causal self-attention
    h = rms_norm(x, block["pre_self_norm"], eps=cfg.rms_norm_eps)
    q = (h @ block["q_w"].astype(orig_dtype)).reshape(b_size, t_len, n_h, h_dim).transpose(0, 2, 1, 3)
    k = (h @ block["k_w"].astype(orig_dtype)).reshape(b_size, t_len, n_kv, h_dim).transpose(0, 2, 1, 3)
    v = (h @ block["v_w"].astype(orig_dtype)).reshape(b_size, t_len, n_kv, h_dim).transpose(0, 2, 1, 3)

    if cfg.qk_norm:
        q = rms_norm(q, block["q_norm"], eps=cfg.rms_norm_eps)
        k = rms_norm(k, block["k_norm"], eps=cfg.rms_norm_eps)
        v = rms_norm(v, None, eps=cfg.rms_norm_eps)

    past_len = past_self_kv[0].shape[2] if past_self_kv is not None else 0
    pos = jnp.arange(past_len, past_len + t_len, dtype=jnp.int32)
    cos, sin = rotary_cos_sin(
        pos,
        head_dim=h_dim,
        theta=cfg.global_rope_theta if is_global else cfg.local_rope_theta,
        partial_rotary_factor=cfg.global_partial_rotary_factor if is_global else 1.0,
    )
    q = apply_partial_rope(q, cos, sin)
    k = apply_partial_rope(k, cos, sin)

    if past_self_kv is not None:
        k = jnp.concatenate([past_self_kv[0], k], axis=2)
        v = jnp.concatenate([past_self_kv[1], v], axis=2)
    present_self_kv = (k, v)

    k_rep = jnp.repeat(k, repeats, axis=1)
    v_rep = jnp.repeat(v, repeats, axis=1)
    scores = jnp.einsum("bhtd,bhsd->bhts", q.astype(jnp.float32), k_rep.astype(jnp.float32)) * scale
    s_mask = build_causal_attn_mask(t_len, k.shape[2], sliding_window=sliding, past_len=past_len)
    probs = jax.nn.softmax(jnp.where(s_mask, scores, jnp.float32(-1e30)), axis=-1)
    self_ctx = jnp.einsum("bhts,bhsd->bhtd", probs, v_rep.astype(jnp.float32)).astype(orig_dtype)
    self_out = self_ctx.transpose(0, 2, 1, 3).reshape(b_size, t_len, n_h * h_dim) @ block["o_w"].astype(orig_dtype)
    x = x + rms_norm(self_out, block["post_self_norm"], eps=cfg.rms_norm_eps)

    # 2. Cross-attention to main model's final global KV cache
    hc = rms_norm(x, block["pre_cross_norm"], eps=cfg.rms_norm_eps)
    main_k_flat, main_v_flat = main_kv_flat
    s_len = main_k_flat.shape[1]
    cq = (hc @ block["cross_q_w"].astype(orig_dtype)).reshape(b_size, t_len, n_h, h_dim).transpose(0, 2, 1, 3)
    ck = (main_k_flat @ block["cross_k_w"].astype(orig_dtype)).reshape(b_size, s_len, n_kv, h_dim).transpose(0, 2, 1, 3)
    cv = (main_v_flat @ block["cross_v_w"].astype(orig_dtype)).reshape(b_size, s_len, n_kv, h_dim).transpose(0, 2, 1, 3)

    if cfg.qk_norm:
        cq = rms_norm(cq, block["cross_q_norm"], eps=cfg.rms_norm_eps)
        ck = rms_norm(ck, block["cross_k_norm"], eps=cfg.rms_norm_eps)

    ck_rep = jnp.repeat(ck, repeats, axis=1)
    cv_rep = jnp.repeat(cv, repeats, axis=1)
    c_scores = jnp.einsum("bhtd,bhsd->bhts", cq.astype(jnp.float32), ck_rep.astype(jnp.float32)) * scale
    if cross_mask is not None:
        c_scores = jnp.where(cross_mask, c_scores, jnp.float32(-1e30))
    c_probs = jax.nn.softmax(c_scores, axis=-1)
    c_ctx = jnp.einsum("bhts,bhsd->bhtd", c_probs, cv_rep.astype(jnp.float32)).astype(orig_dtype)
    c_out = c_ctx.transpose(0, 2, 1, 3).reshape(b_size, t_len, n_h * h_dim) @ block["cross_o_w"].astype(orig_dtype)
    x = x + rms_norm(c_out, block["post_cross_norm"], eps=cfg.rms_norm_eps)

    # 3. Gated FFN (QuatGP or SwiGLU)
    hf = rms_norm(x, block["pre_ffn_norm"], eps=cfg.rms_norm_eps)
    gu = hf @ block["ffn_gate_up"].astype(orig_dtype)
    gate, up = jnp.split(gu, 2, axis=-1)
    mid = apply_gated_activation(gate, up, cfg.mlp_mode)
    ffn_out = mid @ block["ffn_down"].astype(orig_dtype)
    x = x + rms_norm(ffn_out, block["post_ffn_norm"], eps=cfg.rms_norm_eps)
    return x, present_self_kv


def _flatten_main_kv(main_last_kv: tuple[Array, Array]) -> tuple[Array, Array]:
    mk, mv = main_last_kv  # [B, n_hg, kv_g, S, head_dim]
    b_size, _, _, s_len, _ = mk.shape
    mk_flat = mk.transpose(0, 3, 1, 2, 4).reshape(b_size, s_len, -1)
    mv_flat = mv.transpose(0, 3, 1, 2, 4).reshape(b_size, s_len, -1)
    return mk_flat, mv_flat


def apply_mtp_train(
    main_hidden: Array,
    next_token_ids: Array,
    main_last_kv: tuple[Array, Array],
    params: dict[str, Any],
    cfg: ArchV1Config,
) -> Array:
    """Training forward pass predicting token t+2 from `(h_t, token_{t+1}, main_KV_{<=t})`."""
    t_len = main_hidden.shape[1]
    x = _fuse_mtp_inputs(main_hidden, next_token_ids, params, cfg)
    main_kv_flat = _flatten_main_kv(main_last_kv)
    cross_mask = build_causal_attn_mask(t_len, main_kv_flat[0].shape[1])

    for i, block in enumerate(params["blocks"]):
        x, _ = _apply_mtp_block(
            x,
            main_kv_flat=main_kv_flat,
            block=block,
            cfg=cfg,
            is_global=(i == len(params["blocks"]) - 1),
            past_self_kv=None,
            cross_mask=cross_mask,
        )

    x = rms_norm(x, params["final_norm"], eps=cfg.rms_norm_eps)
    if cfg.mtp_use_clustered_head:
        w_vocab = params["token_weight"][: cfg.vocab_size].astype(x.dtype)
        logits = jnp.einsum("btd,vd->btv", x, w_vocab)
    else:
        logits = x @ params["lm_head"].astype(x.dtype)
    return softcap_logits(logits, cfg.final_logit_softcap)


def speculative_draft_mtp(
    last_hidden: Array,
    first_token: Array,
    main_last_kv: tuple[Array, Array],
    params: dict[str, Any],
    cfg: ArchV1Config,
    *,
    draft_len: int = 4,
) -> Array:
    """Autoregressively draft `draft_len` tokens with zero MTP prefill.

    Uses Clustered Top-K Vocab Head when `cfg.mtp_use_clustered_head` is enabled.
    """
    main_kv_flat = _flatten_main_kv(main_last_kv)
    past_self_kvs: list[tuple[Array, Array] | None] = [None] * len(params["blocks"])
    cur_token = first_token  # [B, 1]
    drafted: list[Array] = []

    for _ in range(draft_len):
        x = _fuse_mtp_inputs(last_hidden, cur_token, params, cfg)
        for i, block in enumerate(params["blocks"]):
            x, past_self_kvs[i] = _apply_mtp_block(
                x,
                main_kv_flat=main_kv_flat,
                block=block,
                cfg=cfg,
                is_global=(i == len(params["blocks"]) - 1),
                past_self_kv=past_self_kvs[i],
                cross_mask=None,  # Full access to prefix main KV cache
            )
        x_norm = rms_norm(x, params["final_norm"], eps=cfg.rms_norm_eps)

        if cfg.mtp_use_clustered_head:
            n_clusters = params["cluster_proj"].shape[1]
            top_k = min(cfg.mtp_cluster_top_k, n_clusters)
            cluster_size = params["token_weight"].shape[0] // n_clusters
            c_scores = x_norm @ params["cluster_proj"].astype(x_norm.dtype)  # [B, 1, C]
            _, top_c = jax.lax.top_k(c_scores, top_k)  # [B, 1, K]
            offsets = jnp.arange(cluster_size, dtype=jnp.int32)
            cand_ids = (top_c[..., None] * cluster_size + offsets).reshape(x_norm.shape[0], 1, -1)
            cand_w = params["token_weight"][cand_ids].astype(x_norm.dtype)  # [B, 1, K*CS, D]
            cand_logits = jnp.einsum("btd,btcd->btc", x_norm, cand_w)
            cand_logits = softcap_logits(cand_logits, cfg.final_logit_softcap)
            cand_logits = jnp.where(cand_ids < cfg.vocab_size, cand_logits, jnp.float32(-1e30))
            best_idx = jnp.argmax(cand_logits, axis=-1, keepdims=True)
            next_tok = jnp.take_along_axis(cand_ids, best_idx, axis=-1)[..., 0]
        else:
            logits = softcap_logits(
                x_norm @ params["lm_head"].astype(x_norm.dtype),
                cfg.final_logit_softcap,
            )
            next_tok = jnp.argmax(logits, axis=-1)

        drafted.append(next_tok)
        cur_token = next_tok

    return jnp.concatenate(drafted, axis=1)
