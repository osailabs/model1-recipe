"""Batched Muon (Newton-Schulz orthogonalized) + AdamW Optimizer with WSD Schedule in JAX/Optax.

Parameter routing:
  - `"muon"`:   2D+ trunk attention & MoE/FFN matrices (Newton-Schulz 5-step orthogonalized + decoupled WD)
  - `"engram"`: Separable Engram lookup tables (dedicated high-LR AdamW, zero weight decay)
  - `"gate"`:   Zero-shock progressive growth gates & site alphas (elevated LR AdamW, zero weight decay)
  - `"adamw"`:  Embeddings, routers, MTP/latent matrices, depthwise convs (standard AdamW with WD)
  - `"nodecay"`: RMSNorm / LayerNorm weights, biases, pseudo-queries, v_res_logit (AdamW, zero WD)
  - `"frozen"`: Auxiliary-free `router_bias` & stop-gradient EMA target weights (zero gradient update;
                updated cleanly via `apply_post_step_updates`)
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import optax

from experiments.arch_v1.config import ArchV1Config
from experiments.arch_v1.latent_head import ema_update_latent_head
from experiments.arch_v1.moe import update_router_bias_aux_free

Array = jax.Array


def wsd_schedule(
    peak_lr: float,
    *,
    warmup_steps: int,
    decay_steps: int,
    max_steps: int,
    min_lr_ratio: float = 0.1,
) -> optax.Schedule:
    """Warmup -> Stable Plateau -> Cosine Decay (WSD) learning-rate schedule."""
    stable_end = max(warmup_steps, max_steps - decay_steps)

    def schedule_fn(step: Array | int) -> Array:
        s = jnp.asarray(step, dtype=jnp.float32)
        # Warmup phase
        w_steps = float(max(1, warmup_steps))
        warm = peak_lr * jnp.minimum(1.0, (s + 1.0) / w_steps)
        # Decay phase
        d_steps = float(max(1, decay_steps))
        progress = jnp.clip((s - float(stable_end)) / d_steps, 0.0, 1.0)
        cosine = 0.5 * (1.0 + jnp.cos(math.pi * progress))
        decayed = peak_lr * (float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * cosine)
        return jnp.where(
            s < float(warmup_steps),
            warm,
            jnp.where(s < float(stable_end), jnp.asarray(peak_lr, dtype=jnp.float32), decayed),
        )

    return schedule_fn


def newton_schulz_orthogonalize(g: Array, *, steps: int = 5, eps: float = 1e-7) -> Array:
    """Quintic Newton-Schulz matrix orthogonalization supporting batched `[..., M, N]` tensors."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.astype(jnp.float32)
    transposed = x.shape[-2] > x.shape[-1]
    if transposed:
        x = jnp.swapaxes(x, -1, -2)

    norm = jnp.sqrt(jnp.sum(x * x, axis=(-2, -1), keepdims=True) + eps)
    x = x / norm

    for _ in range(steps):
        gram = jnp.matmul(x, jnp.swapaxes(x, -1, -2))
        b_mat = b * gram + c * jnp.matmul(gram, gram)
        x = a * x + jnp.matmul(b_mat, x)

    if transposed:
        x = jnp.swapaxes(x, -1, -2)
    # Spectral scale adjustment matching Muon aspect-ratio scaling
    scale = math.sqrt(max(1.0, float(g.shape[-2]) / float(g.shape[-1])))
    return (x * scale).astype(g.dtype)


def _scale_by_muon(
    momentum: float = 0.95,
    ns_steps: int = 5,
    nesterov: bool = True,
) -> optax.GradientTransformation:
    """Optax GradientTransformation applying Nesterov momentum + Newton-Schulz orthogonalization."""

    def init_fn(params: Any) -> Any:
        return jax.tree_util.tree_map(jnp.zeros_like, params)

    def update_fn(updates: Any, state: Any, params: Any = None) -> tuple[Any, Any]:
        del params
        new_buf = jax.tree_util.tree_map(
            lambda m, g: momentum * m + g, state, updates
        )
        eff = (
            jax.tree_util.tree_map(lambda m, g: momentum * m + g, new_buf, updates)
            if nesterov
            else new_buf
        )

        def _orth_leaf(arr: Array) -> Array:
            if arr.ndim < 2:
                return arr
            # Flatten leading batch/expert/head-group dims into batch dim, keep last two as (M, N)
            if arr.ndim == 2:
                return newton_schulz_orthogonalize(arr, steps=ns_steps)
            if arr.ndim == 3:
                return newton_schulz_orthogonalize(arr, steps=ns_steps)
            # 4D e.g. [E, n_rings, d_ring, 2*d_exp] -> view as [E, n_rings * d_ring, 2*d_exp]
            lead = arr.shape[0]
            rows = arr.shape[1] * arr.shape[2]
            cols = arr.shape[3]
            if arr.shape[-1] == arr.shape[-2]:
                rows, cols = arr.shape[1], arr.shape[2] * arr.shape[3]
            orth = newton_schulz_orthogonalize(arr.reshape(lead, rows, cols), steps=ns_steps)
            return orth.reshape(arr.shape)

        new_updates = jax.tree_util.tree_map(_orth_leaf, eff)
        return new_updates, new_buf

    return optax.GradientTransformation(init_fn, update_fn)


def classify_param_labels(params: dict[str, Any]) -> Any:
    """Assign each parameter leaf in `Model1ArchV1` to its optimizer group."""

    def _label_from_path(path: tuple[Any, ...], leaf: Array) -> str:
        names = [
            str(getattr(k, "key", getattr(k, "idx", k)))
            for k in path
        ]
        leaf_name = names[-1]
        joined = ".".join(names)

        if leaf_name == "router_bias" or leaf_name.startswith("ema_"):
            return "frozen"
        if "engram_tables" in names:
            return "engram"
        if any(
            tok in leaf_name
            for tok in ("alpha", "gate", "gamma", "router_beta", "attn_scales", "moe_scales")
        ):
            return "gate"
        if (
            leaf.ndim < 2
            or "norm" in leaf_name
            or "bias" in leaf_name
            or leaf_name in ("query", "v_res_logit", "block_queries")
        ):
            return "nodecay"
        if any(
            k in joined
            for k in ("vocab_tables", "lm_head", "embed_tokens", "router_w", "dwconv", "cluster_proj", "token_weight")
        ):
            return "adamw"
        if leaf.ndim >= 2:
            return "muon"
        return "nodecay"

    return jax.tree_util.tree_map_with_path(_label_from_path, params)


def build_muon_adamw_optimizer(
    params: dict[str, Any],
    cfg: ArchV1Config,
) -> optax.GradientTransformation:
    """Build partitioned Muon + AdamW optimizer with WSD schedule & global grad clipping."""
    labels = classify_param_labels(params)

    def _sched(lr: float) -> optax.Schedule:
        return wsd_schedule(
            lr,
            warmup_steps=cfg.warmup_steps,
            decay_steps=cfg.decay_steps,
            max_steps=cfg.max_steps,
            min_lr_ratio=cfg.min_lr_ratio,
        )

    muon_tx = optax.chain(
        _scale_by_muon(momentum=cfg.muon_momentum, ns_steps=cfg.muon_ns_steps),
        optax.add_decayed_weights(cfg.weight_decay),
        optax.scale_by_learning_rate(_sched(cfg.lr_muon)),
    )
    adamw_tx = optax.adamw(
        learning_rate=_sched(cfg.lr_adamw),
        b1=0.9,
        b2=0.95,
        eps=1e-8,
        weight_decay=cfg.weight_decay,
    )
    engram_tx = optax.adamw(
        learning_rate=_sched(cfg.lr_engram),
        b1=0.9,
        b2=0.95,
        eps=1e-8,
        weight_decay=0.0,
    )
    gate_tx = optax.adamw(
        learning_rate=_sched(cfg.lr_gate),
        b1=0.9,
        b2=0.95,
        eps=1e-8,
        weight_decay=0.0,
    )
    nodecay_tx = optax.adamw(
        learning_rate=_sched(cfg.lr_adamw),
        b1=0.9,
        b2=0.95,
        eps=1e-8,
        weight_decay=0.0,
    )
    frozen_tx = optax.set_to_zero()

    partitioned = optax.multi_transform(
        {
            "muon": muon_tx,
            "adamw": adamw_tx,
            "engram": engram_tx,
            "gate": gate_tx,
            "nodecay": nodecay_tx,
            "frozen": frozen_tx,
        },
        labels,
    )
    return optax.chain(
        optax.clip_by_global_norm(cfg.grad_clip_norm),
        partitioned,
    )


def apply_post_step_updates(
    params: dict[str, Any],
    expert_loads: list[Array],
    cfg: ArchV1Config,
) -> dict[str, Any]:
    """Apply auxiliary-free `router_bias` balancing & Latent Head EMA updates after an optimizer step."""
    updated = dict(params)

    if not cfg.is_looped:
        new_layers = []
        for ly, load in zip(params["layers"], expert_loads, strict=True):
            ly_new = dict(ly)
            moe_new = dict(ly["moe"])
            moe_new["router_bias"] = update_router_bias_aux_free(moe_new["router_bias"], load, cfg)
            ly_new["moe"] = moe_new
            new_layers.append(ly_new)
        updated["layers"] = new_layers
    else:
        cursor = 0
        # Preamble
        new_pre = []
        for ly in params["preamble_layers"]:
            ly_new = dict(ly)
            moe_new = dict(ly["moe"])
            moe_new["router_bias"] = update_router_bias_aux_free(
                moe_new["router_bias"], expert_loads[cursor], cfg
            )
            ly_new["moe"] = moe_new
            new_pre.append(ly_new)
            cursor += 1
        updated["preamble_layers"] = new_pre

        # Core: average loads across all loop passes for each unique core layer
        n_core = len(params["core_layers"])
        n_coda = len(params["coda_layers"])
        core_total = len(expert_loads) - cursor - n_coda
        loops = max(1, core_total // max(1, n_core))
        new_core = []
        for j, ly in enumerate(params["core_layers"]):
            pass_loads = [expert_loads[cursor + r * n_core + j] for r in range(loops)]
            mean_load = sum(pass_loads) / float(len(pass_loads))
            ly_new = dict(ly)
            moe_new = dict(ly["moe"])
            moe_new["router_bias"] = update_router_bias_aux_free(
                moe_new["router_bias"], mean_load, cfg
            )
            ly_new["moe"] = moe_new
            new_core.append(ly_new)
        updated["core_layers"] = new_core
        cursor += core_total

        # Coda
        new_coda = []
        for ly in params["coda_layers"]:
            ly_new = dict(ly)
            moe_new = dict(ly["moe"])
            moe_new["router_bias"] = update_router_bias_aux_free(
                moe_new["router_bias"], expert_loads[cursor], cfg
            )
            ly_new["moe"] = moe_new
            new_coda.append(ly_new)
            cursor += 1
        updated["coda_layers"] = new_coda

    if cfg.use_latent_head and "latent_head" in params:
        updated["latent_head"] = ema_update_latent_head(params["latent_head"], cfg.latent_ema_decay)

    return updated
