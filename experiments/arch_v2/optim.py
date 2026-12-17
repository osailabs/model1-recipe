"""Partitioned Muon + AdamW + WSD optimizer + EMA JEPA & Aux-Free Router Bias updates for `arch_v2`."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import optax

from experiments.arch_v2.config import ArchV2Config
from experiments.arch_v2.jepa import ema_update_jepa, jepa_ema_schedule
from experiments.arch_v2.moe import update_router_bias

Array = jax.Array


def make_wsd_schedule(
    peak_lr: float,
    warmup_steps: int,
    decay_steps: int,
    max_steps: int,
    min_lr_ratio: float = 0.1,
) -> optax.Schedule:
    """Warmup -> Stable -> Linear/Cosine Decay schedule."""
    stable_end = max(warmup_steps, max_steps - decay_steps)
    min_lr = peak_lr * min_lr_ratio

    def schedule(step: Array) -> Array:
        s = step.astype(jnp.float32)
        w = float(max(1, warmup_steps))
        d = float(max(1, decay_steps))
        warmup_lr = peak_lr * jnp.minimum(1.0, (s + 1.0) / w)
        decay_prog = jnp.clip((s - float(stable_end)) / d, 0.0, 1.0)
        decay_lr = peak_lr - (peak_lr - min_lr) * decay_prog
        return jnp.where(s < float(warmup_steps), warmup_lr, jnp.where(s < float(stable_end), peak_lr, decay_lr))

    return schedule


def _newton_schulz_5(g: Array, steps: int = 5) -> Array:
    """5-step quintic Newton-Schulz orthogonalization for Muon updates."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.astype(jnp.float32)
    transposed = x.shape[-2] > x.shape[-1]
    if transposed:
        x = jnp.swapaxes(x, -1, -2)
    norm = jnp.sqrt(jnp.sum(x * x, axis=(-2, -1), keepdims=True)) + 1e-7
    x = x / norm
    for _ in range(steps):
        a_mat = x @ jnp.swapaxes(x, -1, -2)
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = jnp.swapaxes(x, -1, -2)
    scale = jnp.sqrt(jnp.maximum(1.0, float(x.shape[-2]) / float(x.shape[-1])))
    return (x * scale).astype(g.dtype)


def _muon_transform(
    lr_schedule: optax.Schedule,
    *,
    momentum: float = 0.95,
    ns_steps: int = 5,
    weight_decay: float = 0.1,
) -> optax.GradientTransformation:
    """Batched Muon optimizer supporting arbitrary 2D+ matrix / expert tensors."""

    def init_fn(params: Any) -> Any:
        return {"momentum": jax.tree_util.tree_map(jnp.zeros_like, params), "step": jnp.array(0, dtype=jnp.int32)}

    def update_fn(updates: Any, state: Any, params: Any = None) -> tuple[Any, Any]:
        step = state["step"]
        lr = lr_schedule(step)
        new_mom = jax.tree_util.tree_map(
            lambda m, g: momentum * m + g, state["momentum"], updates
        )
        nesterov = jax.tree_util.tree_map(
            lambda m, g: g + momentum * m, new_mom, updates
        )

        def _ortho_update(g: Array, p: Array | None) -> Array:
            if g.ndim < 2:
                return -lr * g
            if g.ndim == 2:
                o = _newton_schulz_5(g, steps=ns_steps)
            else:
                mat = g.reshape(g.shape[0], -1) if g.ndim == 3 else g.reshape(-1, g.shape[-1])
                o = _newton_schulz_5(mat, steps=ns_steps).reshape(g.shape)
            upd = -lr * o
            if p is not None and weight_decay > 0.0:
                upd = upd - lr * weight_decay * p
            return upd

        if params is None:
            new_updates = jax.tree_util.tree_map(lambda g: _ortho_update(g, None), nesterov)
        else:
            new_updates = jax.tree_util.tree_map(_ortho_update, nesterov, params)
        return new_updates, {"momentum": new_mom, "step": step + 1}

    return optax.GradientTransformation(init_fn, update_fn)


def _classify_param_path(path: tuple[Any, ...], leaf: Array) -> str:
    keys = [str(getattr(k, "key", k)) for k in path]
    joined = "/".join(keys)
    # Stop-gradient EMA target encoder & EMA target projector are NEVER updated by gradient descent!
    if "jepa_ema_encoder" in keys or any(k.startswith("ema_") for k in keys):
        return "frozen_ema"
    if "router_bias" in keys:
        return "frozen_ema"
    if "engram_tables" in keys:
        return "engram"
    if any(
        tok in joined
        for tok in (
            "_gate",
            "plan_gate",
            "site_alpha",
            "v_res_lambda",
            "router_beta",
            "ada_",
            "_scales",
            "step_bias",
        )
    ):
        return "gate"
    if any(tok in joined for tok in ("vocab_tables", "lm_head_tables", "norm", "ln_", "null_", "mask_token", "query", "queries")):
        return "adamw"
    if leaf.ndim >= 2 and min(leaf.shape) >= 2:
        return "muon"
    return "adamw"


def build_arch_v2_optimizer(cfg: ArchV2Config) -> optax.GradientTransformation:
    """Build partitioned Muon + AdamW + Engram + Gate + Frozen-EMA optimizer with WSD schedule."""
    sched_muon = make_wsd_schedule(cfg.lr_muon, cfg.warmup_steps, cfg.decay_steps, cfg.max_steps, cfg.min_lr_ratio)
    sched_adamw = make_wsd_schedule(cfg.lr_adamw, cfg.warmup_steps, cfg.decay_steps, cfg.max_steps, cfg.min_lr_ratio)
    sched_engram = make_wsd_schedule(cfg.lr_engram, cfg.warmup_steps, cfg.decay_steps, cfg.max_steps, cfg.min_lr_ratio)
    sched_gate = make_wsd_schedule(cfg.lr_gate, cfg.warmup_steps, cfg.decay_steps, cfg.max_steps, cfg.min_lr_ratio)

    def label_fn(params: Any) -> Any:
        return jax.tree_util.tree_map_with_path(_classify_param_path, params)

    tx = optax.multi_transform(
        {
            "muon": _muon_transform(
                sched_muon,
                momentum=cfg.muon_momentum,
                ns_steps=cfg.muon_ns_steps,
                weight_decay=cfg.weight_decay,
            ),
            "adamw": optax.adamw(learning_rate=sched_adamw, weight_decay=cfg.weight_decay),
            "engram": optax.adamw(learning_rate=sched_engram, weight_decay=0.0),
            "gate": optax.adamw(learning_rate=sched_gate, weight_decay=0.0),
            "frozen_ema": optax.set_to_zero(),
        },
        label_fn,
    )
    return optax.chain(optax.clip_by_global_norm(cfg.grad_clip_norm), tx)


def _update_layer_list_biases(
    layers: list[dict[str, Any]],
    loads: list[Array],
    cfg: ArchV2Config,
) -> list[dict[str, Any]]:
    out = []
    for layer, load in zip(layers, loads, strict=True):
        l_copy = dict(layer)
        moe_copy = dict(layer["moe"])
        moe_copy["router_bias"] = update_router_bias(moe_copy["router_bias"], load, cfg)
        l_copy["moe"] = moe_copy
        out.append(l_copy)
    return out


def apply_post_step_updates(
    params: dict[str, Any],
    enc_loads: list[Array],
    dec_loads: list[Array],
    step: int,
    cfg: ArchV2Config,
) -> tuple[dict[str, Any], float]:
    """Apply auxiliary-free MoE `router_bias` updates (fixed or looped) and cosine-scheduled JEPA EMA update."""
    updated = dict(params)

    if not cfg.is_encoder_looped:
        updated["encoder_layers"] = _update_layer_list_biases(params["encoder_layers"], enc_loads, cfg)
    else:
        n_pre = len(params["encoder_preamble_layers"])
        n_core = len(params["encoder_core_layers"])
        n_coda = len(params["encoder_coda_layers"])
        loops = cfg.n_encoder_loops

        pre_loads = enc_loads[:n_pre]
        core_flat = enc_loads[n_pre : n_pre + n_core * loops]
        coda_loads = enc_loads[n_pre + n_core * loops : n_pre + n_core * loops + n_coda]

        # Average expert loads across all R loop passes sharing each physical core layer
        core_avg = [
            sum(core_flat[r * n_core + j] for r in range(loops)) / float(loops)
            for j in range(n_core)
        ]
        updated["encoder_preamble_layers"] = _update_layer_list_biases(
            params["encoder_preamble_layers"], pre_loads, cfg
        )
        updated["encoder_core_layers"] = _update_layer_list_biases(
            params["encoder_core_layers"], core_avg, cfg
        )
        updated["encoder_coda_layers"] = _update_layer_list_biases(
            params["encoder_coda_layers"], coda_loads, cfg
        )

    n_dec = len(params["decoder_layers"])
    dec_loops = max(1, len(dec_loads) // max(1, n_dec))
    dec_avg = [
        sum(dec_loads[r * n_dec + j] for r in range(dec_loops)) / float(dec_loops)
        for j in range(n_dec)
    ]
    updated["decoder_layers"] = _update_layer_list_biases(params["decoder_layers"], dec_avg, cfg)

    tau = jepa_ema_schedule(step, cfg)
    if cfg.use_jepa:
        updated = ema_update_jepa(updated, decay=tau)
    return updated, tau
