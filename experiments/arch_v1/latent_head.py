"""Hierarchical Multi-Block Future Latent Auxiliary Head + Isotropic Anti-Collapse Regularizer.

Zero inference cost when detached:
  1. Projects strictly causal trunk states `h_t` into a compact latent space `z_t`.
  2. Multi-block action-free future predictor predicts LayerNorm-normalized pooled future
     semantic blocks `[t + start_k, t + end_k)` from `z_t` alone (no future tokens leaked).
  3. Targets are produced by a stop-gradient EMA target projector (`ema_update_latent_head`).
  4. Characteristic-function isotropic Gaussian regularizer (17-knot trapezoidal spectral test
     in FP32 along random unit projections) prevents representation collapse and lifts effective rank.
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp

from experiments.arch_v1.config import ArchV1Config

Array = jax.Array


def _layer_norm(x: Array, weight: Array | None = None, bias: Array | None = None, eps: float = 1e-6) -> Array:
    orig_dtype = x.dtype
    xf = x.astype(jnp.float32)
    mean = jnp.mean(xf, axis=-1, keepdims=True)
    var = jnp.mean((xf - mean) ** 2, axis=-1, keepdims=True)
    y = (xf - mean) * jax.lax.rsqrt(var + eps)
    if weight is not None:
        y = y * weight.astype(jnp.float32)
    if bias is not None:
        y = y + bias.astype(jnp.float32)
    return y.astype(orig_dtype)


def init_latent_head_params(key: Array, cfg: ArchV1Config) -> dict[str, Any]:
    """Initialize the separable Hierarchical Latent Auxiliary Head (online + EMA target branch)."""
    n_h = len(cfg.latent_horizons)
    d = cfg.latent_dim
    dh = cfg.latent_hidden_dim
    keys = jax.random.split(key, 4 + 3 * cfg.latent_depth)

    # Ring-factored trunk -> latent projector (supports 0.0-drift width growth)
    proj_w = jax.random.normal(keys[0], (cfg.n_rings, cfg.d_ring, d), dtype=jnp.float32) / math.sqrt(
        float(cfg.d_model)
    )
    proj_ln_w = jnp.ones((d,), dtype=jnp.float32)
    proj_ln_b = jnp.zeros((d,), dtype=jnp.float32)

    pred_layers: list[dict[str, Array]] = []
    k_ptr = 4
    for _ in range(cfg.latent_depth):
        pred_layers.append(
            {
                "mod_w1": jax.random.normal(keys[k_ptr], (d, 3 * d), dtype=jnp.float32) * 0.0,
                "mod_b1": jnp.zeros((3 * d,), dtype=jnp.float32),
                "ffn_w1": jax.random.normal(keys[k_ptr + 1], (d, dh), dtype=jnp.float32) * 0.02,
                "ffn_b1": jnp.zeros((dh,), dtype=jnp.float32),
                "ffn_w2": jax.random.normal(keys[k_ptr + 2], (dh, d), dtype=jnp.float32) * 0.02,
                "ffn_b2": jnp.zeros((d,), dtype=jnp.float32),
            }
        )
        k_ptr += 3

    return {
        "online_proj_w": proj_w,
        "online_proj_in_alpha": jnp.ones((cfg.n_rings,), dtype=jnp.float32),
        "online_ln_w": proj_ln_w,
        "online_ln_b": proj_ln_b,
        # Stop-gradient EMA target projector (initialized identical to online projector)
        "ema_proj_w": proj_w.copy(),
        "ema_proj_in_alpha": jnp.ones((cfg.n_rings,), dtype=jnp.float32),
        "ema_ln_w": proj_ln_w.copy(),
        "ema_ln_b": proj_ln_b.copy(),
        # Multi-block predictor
        "block_queries": jax.random.normal(keys[1], (n_h, d), dtype=jnp.float32) * 0.02,
        "pred_in_ln_w": jnp.ones((d,), dtype=jnp.float32),
        "pred_in_ln_b": jnp.zeros((d,), dtype=jnp.float32),
        "pred_layers": pred_layers,
        "pred_out_ln_w": jnp.ones((d,), dtype=jnp.float32),
        "pred_out_ln_b": jnp.zeros((d,), dtype=jnp.float32),
        "pred_out_w": jax.random.normal(keys[2], (d, d), dtype=jnp.float32) * 0.02,
        "pred_out_b": jnp.zeros((d,), dtype=jnp.float32),
    }


def _project_trunk_to_latent(
    h: Array,
    proj_w: Array,
    in_alpha: Array,
    ln_w: Array,
    ln_b: Array,
) -> Array:
    b_size, t_len, _ = h.shape
    n_rings, d_ring, _ = proj_w.shape
    hr = h.reshape(b_size, t_len, n_rings, d_ring) * in_alpha.astype(h.dtype)[None, None, :, None]
    z = jnp.einsum("btcd,cdo->bto", hr, proj_w.astype(h.dtype))
    return _layer_norm(z, ln_w, ln_b)


def predict_future_block(
    z_ctx: Array,
    block_idx: int,
    params: dict[str, Any],
) -> Array:
    """Predict future semantic block `block_idx` strictly from causal latent `z_ctx [B, T, D]`."""
    q = params["block_queries"][block_idx].astype(z_ctx.dtype)[None, None, :]
    h = _layer_norm(z_ctx, params["pred_in_ln_w"], params["pred_in_ln_b"]) + q
    q_act = jax.nn.silu(q.astype(jnp.float32)).astype(z_ctx.dtype)

    for layer in params["pred_layers"]:
        mod = q_act @ layer["mod_w1"].astype(z_ctx.dtype) + layer["mod_b1"].astype(z_ctx.dtype)
        shift, scale, gate = jnp.split(mod, 3, axis=-1)
        hn = _layer_norm(h) * (1.0 + scale) + shift
        ff = jax.nn.gelu(hn @ layer["ffn_w1"].astype(z_ctx.dtype) + layer["ffn_b1"].astype(z_ctx.dtype))
        ff = ff @ layer["ffn_w2"].astype(z_ctx.dtype) + layer["ffn_b2"].astype(z_ctx.dtype)
        h = h + gate * ff

    delta = _layer_norm(h, params["pred_out_ln_w"], params["pred_out_ln_b"]) @ params["pred_out_w"].astype(
        z_ctx.dtype
    ) + params["pred_out_b"].astype(z_ctx.dtype)
    return z_ctx + delta


def isotropic_gaussian_regularizer(
    z: Array,
    rng_key: Array,
    *,
    num_knots: int = 17,
    num_projections: int = 128,
) -> Array:
    """FP32 characteristic-function anti-collapse test against isotropic N(0, I).

    Returns a non-negative scalar that vanishes for isotropic unit Gaussian latents
    and grows sharply (>15x-50x) under rank/variance collapse.
    """
    z32 = z.astype(jnp.float32)
    z_flat = z32.reshape(-1, z32.shape[-1])  # [N, D]
    n_samples, dim = z_flat.shape

    t = jnp.linspace(0.0, 3.0, num_knots, dtype=jnp.float32)
    dt = 3.0 / float(max(1, num_knots - 1))
    trap_w = jnp.full((num_knots,), 2.0 * dt, dtype=jnp.float32)
    trap_w = trap_w.at[0].set(dt).at[-1].set(dt)
    phi = jnp.exp(-0.5 * t * t)
    weights = trap_w * phi

    dirs = jax.random.normal(rng_key, (dim, num_projections), dtype=jnp.float32)
    dirs = dirs * jax.lax.rsqrt(jnp.sum(dirs * dirs, axis=0, keepdims=True) + 1e-8)

    proj = z_flat @ dirs  # [N, P]
    x_t = proj[..., None] * t[None, None, :]  # [N, P, K]
    cos_mean = jnp.mean(jnp.cos(x_t), axis=0)  # [P, K]
    sin_mean = jnp.mean(jnp.sin(x_t), axis=0)  # [P, K]
    err = (cos_mean - phi[None, :]) ** 2 + sin_mean**2
    stat = (err @ weights) * float(n_samples)
    return jnp.mean(stat)


def compute_latent_auxiliary_loss(
    trunk_hidden: Array,
    params: dict[str, Any],
    cfg: ArchV1Config,
    rng_key: Array,
) -> tuple[Array, dict[str, Array]]:
    """Compute multi-block future latent prediction loss + isotropic anti-collapse regularizer.

    Strict gradient contract:
      - Online branch gradients flow into `trunk_hidden` and predictor parameters.
      - Target branch (`ema_*` + pooled future blocks) is strictly stop-gradient isolated.
    """
    t_len = trunk_hidden.shape[1]
    z_online = _project_trunk_to_latent(
        trunk_hidden,
        params["online_proj_w"],
        params["online_proj_in_alpha"],
        params["online_ln_w"],
        params["online_ln_b"],
    )
    z_target = jax.lax.stop_gradient(
        _project_trunk_to_latent(
            jax.lax.stop_gradient(trunk_hidden),
            params["ema_proj_w"],
            params["ema_proj_in_alpha"],
            params["ema_ln_w"],
            params["ema_ln_b"],
        )
    )

    block_losses: list[Array] = []
    for k, (start_off, end_off) in enumerate(cfg.latent_horizons):
        if end_off > t_len:
            continue
        valid_len = t_len - end_off + 1
        pred_k = predict_future_block(z_online[:, :valid_len, :], k, params)

        # Pool target latents over [t + start_off, t + end_off) using cumulative sums
        span = end_off - start_off
        z_slices = [z_target[:, start_off + o : start_off + o + valid_len, :] for o in range(span)]
        target_pool = sum(z_slices) / float(span)
        target_norm = jax.lax.stop_gradient(_layer_norm(target_pool))
        pred_norm = _layer_norm(pred_k)

        diff = pred_norm.astype(jnp.float32) - target_norm.astype(jnp.float32)
        abs_d = jnp.abs(diff)
        smooth_l1 = jnp.where(abs_d < 1.0, 0.5 * diff * diff, abs_d - 0.5)
        block_losses.append(jnp.mean(smooth_l1))

    pred_loss = (
        sum(block_losses) / float(len(block_losses))
        if block_losses
        else jnp.array(0.0, dtype=jnp.float32)
    )
    reg_loss = isotropic_gaussian_regularizer(
        z_online,
        rng_key,
        num_knots=cfg.latent_reg_knots,
        num_projections=cfg.latent_reg_projections,
    )
    total = float(cfg.latent_loss_weight) * pred_loss + float(cfg.latent_reg_weight) * reg_loss
    return total, {
        "latent_pred_loss": pred_loss,
        "latent_reg_loss": reg_loss,
        "latent_total_loss": total,
    }


def ema_update_latent_head(params: dict[str, Any], decay: float) -> dict[str, Any]:
    """Exponential moving average update of stop-gradient target projector weights."""
    out = dict(params)
    d = float(decay)
    for key_on, key_ema in (
        ("online_proj_w", "ema_proj_w"),
        ("online_proj_in_alpha", "ema_proj_in_alpha"),
        ("online_ln_w", "ema_ln_w"),
        ("online_ln_b", "ema_ln_b"),
    ):
        out[key_ema] = d * params[key_ema] + (1.0 - d) * jax.lax.stop_gradient(params[key_on])
    return out
