"""First-Class Causal Joint-Embedding Predictive Architecture (JEPA) for `arch_v2`.

Core components:
  1. Online Context Projector (`E_theta -> s_ctx`) & Stop-Gradient EMA Target Branch
     (`E_xi` full EMA Causal Encoder or fast EMA projector mode).
  2. Causal Transformer JEPA Predictor (`P_phi`) with AdaLN-Zero horizon conditioning,
     strictly causal local self-attention, and QuatGP / SwiGLU FFN.
  3. Multi-Horizon Causal Future Semantic Span Prediction (`[t + start_k, t + end_k)`)
     + optional Contiguous Span-Masked JEPA latent infilling objective.
  4. FP32 17-knot characteristic-function isotropic Gaussian anti-collapse regularizer
     + Shannon effective-rank diagnostic.
  5. Zero-Init Latent Plan Bridge (`plan_gate = 0.0` at Step 0 -> exact 0.0 drift, strictly causal)
     feeding short-horizon predicted latent plans `S_hat_next[t]` into the Causal Decoder.
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp

from experiments.arch_v2.config import ArchV2Config
from experiments.arch_v2.primitives import (
    apply_partial_rope,
    gated_mlp_act,
    layer_norm,
    rms_norm,
)

Array = jax.Array


def init_jepa_params(key: Array, cfg: ArchV2Config) -> dict[str, Any]:
    """Initialize Online/EMA latent projectors, Causal Transformer Predictor `P_phi`, and Plan Bridge."""
    n_h = len(cfg.jepa_horizons)
    d = cfg.jepa_dim
    h_cnt = cfg.jepa_predictor_heads
    h_dim = cfg.jepa_predictor_head_dim
    d_ff = cfg.jepa_predictor_ffn_dim

    n_layer_keys = 8 * cfg.jepa_predictor_depth
    keys = jax.random.split(key, 8 + n_layer_keys)

    proj_w = jax.random.normal(keys[0], (cfg.n_rings, cfg.d_ring, d), dtype=jnp.float32) / math.sqrt(
        float(cfg.d_model)
    )
    proj_ln_w = jnp.ones((d,), dtype=jnp.float32)
    proj_ln_b = jnp.zeros((d,), dtype=jnp.float32)

    pred_layers: list[dict[str, Array]] = []
    k_ptr = 8
    layer_scale = 1.0 / math.sqrt(2.0 * float(max(1, cfg.jepa_predictor_depth)))
    for _ in range(cfg.jepa_predictor_depth):
        pred_layers.append(
            {
                # AdaLN-Zero conditioning: 6 vectors (shift1, scale1, gate1, shift2, scale2, gate2)
                "ada_w": jnp.zeros((d, 6 * d), dtype=jnp.float32),
                "ada_b": jnp.zeros((6 * d,), dtype=jnp.float32),
                # Causal local self-attention over latent trajectory
                "w_q": jax.random.normal(keys[k_ptr], (d, h_cnt, h_dim), dtype=jnp.float32)
                / math.sqrt(float(d)),
                "w_k": jax.random.normal(keys[k_ptr + 1], (d, h_cnt, h_dim), dtype=jnp.float32)
                / math.sqrt(float(d)),
                "w_v": jax.random.normal(keys[k_ptr + 2], (d, h_cnt, h_dim), dtype=jnp.float32)
                / math.sqrt(float(d)),
                "w_o": jax.random.normal(keys[k_ptr + 3], (h_cnt, h_dim, d), dtype=jnp.float32)
                * (layer_scale / math.sqrt(float(h_cnt * h_dim))),
                "q_norm": jnp.ones((h_dim,), dtype=jnp.float32),
                "k_norm": jnp.ones((h_dim,), dtype=jnp.float32),
                # Gated FFN (QuatGP or SwiGLU)
                "w_gate": jax.random.normal(keys[k_ptr + 4], (d, d_ff), dtype=jnp.float32)
                / math.sqrt(float(d)),
                "w_up": jax.random.normal(keys[k_ptr + 5], (d, d_ff), dtype=jnp.float32)
                / math.sqrt(float(d)),
                "w_down": jax.random.normal(keys[k_ptr + 6], (d_ff, d), dtype=jnp.float32)
                * (layer_scale / math.sqrt(float(d_ff))),
            }
        )
        k_ptr += 8

    params: dict[str, Any] = {
        "online_proj_w": proj_w,
        "online_ln_w": proj_ln_w,
        "online_ln_b": proj_ln_b,
        # Stop-gradient EMA target projector
        "ema_proj_w": proj_w.copy(),
        "ema_ln_w": proj_ln_w.copy(),
        "ema_ln_b": proj_ln_b.copy(),
        # Horizon & span-mask conditioning queries
        "horizon_queries": jax.random.normal(keys[1], (n_h, d), dtype=jnp.float32) * 0.02,
        "span_mask_query": jax.random.normal(keys[2], (d,), dtype=jnp.float32) * 0.02,
        # Learnable [JEPA_MASK] trunk embedding for optional span-masked JEPA view
        "mask_token_embed": jax.random.normal(keys[3], (cfg.d_model,), dtype=jnp.float32) * 0.02,
        # Predictor stack
        "pred_in_ln_w": jnp.ones((d,), dtype=jnp.float32),
        "pred_in_ln_b": jnp.zeros((d,), dtype=jnp.float32),
        "pred_layers": pred_layers,
        "pred_out_ln_w": jnp.ones((d,), dtype=jnp.float32),
        "pred_out_ln_b": jnp.zeros((d,), dtype=jnp.float32),
        "pred_out_w": jax.random.normal(keys[4], (d, d), dtype=jnp.float32) / math.sqrt(float(d)),
        "pred_out_b": jnp.zeros((d,), dtype=jnp.float32),
    }

    if cfg.use_latent_plan_bridge:
        # Zero-init residual bridge: exact 0.0 Step-0 logit drift, strictly causal!
        params["plan_ln_w"] = jnp.ones((d,), dtype=jnp.float32)
        params["plan_ln_b"] = jnp.zeros((d,), dtype=jnp.float32)
        params["plan_to_trunk"] = (
            jax.random.normal(keys[5], (d, cfg.n_rings, cfg.d_ring), dtype=jnp.float32)
            / math.sqrt(float(d))
        )
        params["plan_gate"] = jnp.array(0.0, dtype=jnp.float32)

    return params


def project_to_jepa_latent(
    enc_hidden: Array,
    proj_w: Array,
    ln_w: Array,
    ln_b: Array,
    *,
    eps: float = 1e-6,
) -> Array:
    """Project Causal Encoder hidden states `[B, T, D_model]` into JEPA latent space `[B, T, D_jepa]`."""
    b_size, t_len, _ = enc_hidden.shape
    n_rings, d_ring, _ = proj_w.shape
    hr = enc_hidden.reshape(b_size, t_len, n_rings, d_ring)
    z = jnp.einsum("btcr,crd->btd", hr, proj_w.astype(enc_hidden.dtype))
    return layer_norm(z, ln_w, ln_b, eps=eps)


def _run_jepa_predictor_single(
    s_ctx: Array,
    query_vec: Array,
    jepa_params: dict[str, Any],
    cfg: ArchV2Config,
) -> Array:
    """Run strictly-causal AdaLN-Zero Transformer Predictor `P_phi(s_ctx, query_vec)`."""
    t_len = s_ctx.shape[1]
    dtype = s_ctx.dtype

    q_cond = query_vec.astype(dtype)[None, None, :]  # [1, 1, D]
    h = layer_norm(s_ctx, jepa_params["pred_in_ln_w"], jepa_params["pred_in_ln_b"], eps=cfg.rms_norm_eps) + q_cond
    c_act = jax.nn.silu(q_cond.astype(jnp.float32)).astype(dtype)

    positions = jnp.arange(t_len, dtype=jnp.int32)
    q_pos = positions[:, None]
    k_pos = positions[None, :]
    mask = (k_pos <= q_pos) & ((q_pos - k_pos) < cfg.jepa_predictor_window)
    neg_inf = jnp.asarray(-1e9, dtype=jnp.float32)

    for layer in jepa_params["pred_layers"]:
        mod = c_act @ layer["ada_w"].astype(dtype) + layer["ada_b"].astype(dtype)
        s1, sc1, g1, s2, sc2, g2 = jnp.split(mod, 6, axis=-1)

        # 1. Strictly-causal local self-attention over latent trajectory
        hn1 = layer_norm(h, eps=cfg.rms_norm_eps) * (1.0 + sc1) + s1
        q = jnp.einsum("btd,dhe->bthe", hn1, layer["w_q"].astype(dtype))
        k = jnp.einsum("btd,dhe->bthe", hn1, layer["w_k"].astype(dtype))
        v = jnp.einsum("btd,dhe->bthe", hn1, layer["w_v"].astype(dtype))

        q = rms_norm(q, layer["q_norm"], eps=cfg.rms_norm_eps)
        k = rms_norm(k, layer["k_norm"], eps=cfg.rms_norm_eps)
        v = rms_norm(v, None, eps=cfg.rms_norm_eps)

        q = apply_partial_rope(q, positions, theta=cfg.local_rope_theta, rotary_factor=1.0)
        k = apply_partial_rope(k, positions, theta=cfg.local_rope_theta, rotary_factor=1.0)

        scores = jnp.einsum("bthe,bshe->bhts", q.astype(jnp.float32), k.astype(jnp.float32))
        scores = jnp.where(mask[None, None, :, :], scores, neg_inf)
        probs = jax.nn.softmax(scores, axis=-1)
        attn_out = jnp.einsum("bhts,bshe->bthe", probs, v.astype(jnp.float32)).astype(dtype)
        attn_proj = jnp.einsum("bthe,hed->btd", attn_out, layer["w_o"].astype(dtype))
        h = h + g1 * attn_proj

        # 2. AdaLN-Zero Gated FFN
        hn2 = layer_norm(h, eps=cfg.rms_norm_eps) * (1.0 + sc2) + s2
        ff_gate = hn2 @ layer["w_gate"].astype(dtype)
        ff_up = hn2 @ layer["w_up"].astype(dtype)
        ff_act = gated_mlp_act(ff_gate, ff_up, cfg.mlp_mode)
        ff_out = ff_act @ layer["w_down"].astype(dtype)
        h = h + g2 * ff_out

    delta = (
        layer_norm(h, jepa_params["pred_out_ln_w"], jepa_params["pred_out_ln_b"], eps=cfg.rms_norm_eps)
        @ jepa_params["pred_out_w"].astype(dtype)
        + jepa_params["pred_out_b"].astype(dtype)
    )
    return s_ctx + delta


def predict_jepa_horizons(
    s_ctx: Array,
    jepa_params: dict[str, Any],
    cfg: ArchV2Config,
) -> list[Array]:
    """Predict future latent semantic states for every configured horizon strictly from `s_ctx[<= t]`."""
    return [
        _run_jepa_predictor_single(s_ctx, jepa_params["horizon_queries"][h_idx], jepa_params, cfg)
        for h_idx in range(len(cfg.jepa_horizons))
    ]


def apply_latent_plan_bridge(
    decoder_hidden: Array,
    s_plan: Array,
    jepa_params: dict[str, Any],
    cfg: ArchV2Config,
) -> Array:
    """Zero-Init Latent Plan Bridge: conditions Causal Decoder on strictly-causal predicted latent `s_plan`."""
    if not cfg.use_latent_plan_bridge or "plan_gate" not in jepa_params:
        return decoder_hidden
    dtype = decoder_hidden.dtype
    s_norm = layer_norm(
        s_plan, jepa_params["plan_ln_w"], jepa_params["plan_ln_b"], eps=cfg.rms_norm_eps
    ).astype(dtype)
    delta_r = jnp.einsum("btd,dcr->btcr", s_norm, jepa_params["plan_to_trunk"].astype(dtype))
    delta = delta_r.reshape(decoder_hidden.shape)
    return decoder_hidden + jepa_params["plan_gate"].astype(dtype) * delta


def isotropic_gaussian_regularizer(
    z: Array,
    rng_key: Array,
    *,
    num_knots: int = 17,
    num_projections: int = 128,
) -> Array:
    """FP32 characteristic-function anti-collapse test against isotropic N(0, I)."""
    z32 = z.astype(jnp.float32)
    z_flat = z32.reshape(-1, z32.shape[-1])
    n_samples, dim = z_flat.shape

    t = jnp.linspace(0.0, 3.0, num_knots, dtype=jnp.float32)
    dt = 3.0 / float(max(1, num_knots - 1))
    trap_w = jnp.full((num_knots,), 2.0 * dt, dtype=jnp.float32)
    trap_w = trap_w.at[0].set(dt).at[-1].set(dt)
    phi = jnp.exp(-0.5 * t * t)
    weights = trap_w * phi

    dirs = jax.random.normal(rng_key, (dim, num_projections), dtype=jnp.float32)
    dirs = dirs * jax.lax.rsqrt(jnp.sum(dirs * dirs, axis=0, keepdims=True) + 1e-8)

    proj = z_flat @ dirs
    x_t = proj[..., None] * t[None, None, :]
    cos_mean = jnp.mean(jnp.cos(x_t), axis=0)
    sin_mean = jnp.mean(jnp.sin(x_t), axis=0)
    err = (cos_mean - phi[None, :]) ** 2 + sin_mean**2
    stat = (err @ weights) * float(n_samples)
    return jnp.mean(stat)


def effective_rank_metric(z: Array) -> Array:
    """Shannon effective rank of centered latent representations `[..., D]` (collapse diagnostic)."""
    zf = z.astype(jnp.float32).reshape(-1, z.shape[-1])
    zc = zf - jnp.mean(zf, axis=0, keepdims=True)
    sv = jnp.linalg.svd(zc, compute_uv=False)
    p = sv / (jnp.sum(sv) + 1e-12)
    ent = -jnp.sum(jnp.where(p > 1e-12, p * jnp.log(jnp.maximum(p, 1e-12)), 0.0))
    return jnp.exp(ent)


def sample_contiguous_span_mask(
    rng_key: Array,
    batch_size: int,
    seq_len: int,
    *,
    mask_ratio: float,
    block_size: int,
) -> Array:
    """Sample a boolean contiguous span mask `[B, T]` (position 0 is never masked)."""
    if mask_ratio <= 0.0 or seq_len <= 1:
        return jnp.zeros((batch_size, seq_len), dtype=jnp.bool_)
    n_blocks = max(1, (seq_len + block_size - 1) // block_size)
    block_mask = jax.random.bernoulli(rng_key, p=mask_ratio, shape=(batch_size, n_blocks))
    tok_mask = jnp.repeat(block_mask, block_size, axis=1)[:, :seq_len]
    return tok_mask.at[:, 0].set(False)


def _latent_alignment_loss(pred: Array, target: Array, cosine_weight: float) -> Array:
    pred_n = layer_norm(pred).astype(jnp.float32)
    targ_n = jax.lax.stop_gradient(layer_norm(target).astype(jnp.float32))
    diff = pred_n - targ_n
    abs_d = jnp.abs(diff)
    smooth_l1 = jnp.mean(jnp.where(abs_d < 1.0, 0.5 * diff * diff, abs_d - 0.5))

    p_u = pred_n * jax.lax.rsqrt(jnp.sum(pred_n * pred_n, axis=-1, keepdims=True) + 1e-8)
    t_u = targ_n * jax.lax.rsqrt(jnp.sum(targ_n * targ_n, axis=-1, keepdims=True) + 1e-8)
    cos_loss = jnp.mean(1.0 - jnp.sum(p_u * t_u, axis=-1))
    return smooth_l1 + float(cosine_weight) * cos_loss


def compute_jepa_loss(
    s_ctx: Array,
    target_enc_hidden: Array,
    jepa_params: dict[str, Any],
    cfg: ArchV2Config,
    rng_key: Array,
    *,
    horizon_preds: list[Array] | None = None,
    masked_online_s_ctx: Array | None = None,
    span_mask: Array | None = None,
) -> tuple[Array, dict[str, Array]]:
    """Compute Multi-Horizon Causal JEPA loss + optional Span-Masked JEPA + Isotropic Regularizer.

    Strict gradient contract:
      - Online encoder (`s_ctx`) and JEPA predictor (`P_phi`) receive gradients.
      - Target branch (`target_enc_hidden` + `ema_proj_*`) is strictly stop-gradient isolated!
    """
    t_len = s_ctx.shape[1]
    y_target = jax.lax.stop_gradient(
        project_to_jepa_latent(
            jax.lax.stop_gradient(target_enc_hidden),
            jepa_params["ema_proj_w"],
            jepa_params["ema_ln_w"],
            jepa_params["ema_ln_b"],
            eps=cfg.rms_norm_eps,
        )
    )

    preds = predict_jepa_horizons(s_ctx, jepa_params, cfg) if horizon_preds is None else horizon_preds

    horizon_losses: list[Array] = []
    for k, (start_off, end_off) in enumerate(cfg.jepa_horizons):
        if end_off > t_len:
            continue
        valid_len = t_len - end_off + 1
        span = end_off - start_off
        z_slices = [y_target[:, start_off + o : start_off + o + valid_len, :] for o in range(span)]
        target_pool = sum(z_slices) / float(span)
        pred_k = preds[k][:, :valid_len, :]
        horizon_losses.append(_latent_alignment_loss(pred_k, target_pool, cfg.jepa_cosine_weight))

    pred_loss = (
        sum(horizon_losses) / float(len(horizon_losses))
        if horizon_losses
        else jnp.array(0.0, dtype=jnp.float32)
    )

    # Optional Span-Masked JEPA loss (predicting masked target latents from unmasked online context)
    span_loss = jnp.array(0.0, dtype=jnp.float32)
    if masked_online_s_ctx is not None and span_mask is not None:
        pred_masked = _run_jepa_predictor_single(
            masked_online_s_ctx, jepa_params["span_mask_query"], jepa_params, cfg
        )
        pred_n = layer_norm(pred_masked).astype(jnp.float32)
        targ_n = jax.lax.stop_gradient(layer_norm(y_target).astype(jnp.float32))
        diff = pred_n - targ_n
        abs_d = jnp.abs(diff)
        elem_sl1 = jnp.mean(jnp.where(abs_d < 1.0, 0.5 * diff * diff, abs_d - 0.5), axis=-1)
        p_u = pred_n * jax.lax.rsqrt(jnp.sum(pred_n * pred_n, axis=-1, keepdims=True) + 1e-8)
        t_u = targ_n * jax.lax.rsqrt(jnp.sum(targ_n * targ_n, axis=-1, keepdims=True) + 1e-8)
        elem_cos = 1.0 - jnp.sum(p_u * t_u, axis=-1)
        elem_loss = elem_sl1 + float(cfg.jepa_cosine_weight) * elem_cos
        m_f = span_mask.astype(jnp.float32)
        denom = jnp.maximum(jnp.sum(m_f), 1.0)
        span_loss = jnp.sum(elem_loss * m_f) / denom

    reg_loss = isotropic_gaussian_regularizer(
        s_ctx,
        rng_key,
        num_knots=cfg.jepa_reg_knots,
        num_projections=cfg.jepa_reg_projections,
    )
    eff_rank = effective_rank_metric(jax.lax.stop_gradient(s_ctx))

    total = (
        float(cfg.jepa_loss_weight) * pred_loss
        + float(cfg.jepa_span_loss_weight) * span_loss
        + float(cfg.jepa_reg_weight) * reg_loss
    )
    return total, {
        "jepa_pred_loss": pred_loss,
        "jepa_span_loss": span_loss,
        "jepa_reg_loss": reg_loss,
        "jepa_total_loss": total,
        "jepa_eff_rank": eff_rank,
    }


def jepa_ema_schedule(step: int, cfg: ArchV2Config) -> float:
    """Cosine-ramped EMA momentum from `jepa_ema_decay_start` to `jepa_ema_decay_end`."""
    progress = min(1.0, max(0.0, float(step) / float(max(1, cfg.max_steps))))
    cos_factor = 0.5 * (1.0 - math.cos(math.pi * progress))
    return float(cfg.jepa_ema_decay_start + (cfg.jepa_ema_decay_end - cfg.jepa_ema_decay_start) * cos_factor)


def ema_update_jepa(params: dict[str, Any], decay: float) -> dict[str, Any]:
    """Update stop-gradient EMA Target Encoder & EMA Target Projector weights via `xi <- tau*xi + (1-tau)*theta`."""
    out = dict(params)
    d = float(decay)
    if "jepa" in params:
        jp = dict(params["jepa"])
        for key_on, key_ema in (
            ("online_proj_w", "ema_proj_w"),
            ("online_ln_w", "ema_ln_w"),
            ("online_ln_b", "ema_ln_b"),
        ):
            jp[key_ema] = d * jp[key_ema] + (1.0 - d) * jax.lax.stop_gradient(jp[key_on])
        out["jepa"] = jp

    if "jepa_ema_encoder" in params:
        online_branch = {
            "vocab_tables": params["vocab_tables"],
            "vocab_to_trunk": params["vocab_to_trunk"],
            "encoder_layers": params["encoder_layers"],
            "encoder_final_attn_res": params["encoder_final_attn_res"],
            "encoder_final_norm": params["encoder_final_norm"],
        }
        out["jepa_ema_encoder"] = jax.tree_util.tree_map(
            lambda ema_w, on_w: d * ema_w + (1.0 - d) * jax.lax.stop_gradient(on_w),
            params["jepa_ema_encoder"],
            online_branch,
        )
    return out
