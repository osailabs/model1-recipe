"""Minimal JAX smoke trainer for `experiments/arch_v2` (Causal Encoder-Decoder + JEPA)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import optax

from experiments.arch_v2.config import ArchV2Config
from experiments.arch_v2.model import forward_arch_v2_train_loss, init_arch_v2_params
from experiments.arch_v2.optim import apply_post_step_updates, build_arch_v2_optimizer


def make_synthetic_batch(
    key: jax.Array,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
) -> jax.Array:
    """Repeating modular pattern + local noise so joint LM + JEPA loss decreases smoothly in smoke runs."""
    base = jax.random.randint(key, (batch_size, 8), 0, vocab_size, dtype=jnp.int32)
    reps = (seq_len + 7) // 8
    return jnp.tile(base, (1, reps))[:, :seq_len]


def run_smoke_train(
    cfg: ArchV2Config,
    *,
    steps: int = 12,
    batch_size: int = 2,
    seq_len: int = 24,
    seed: int = 42,
) -> list[dict[str, float]]:
    key = jax.random.PRNGKey(seed)
    k_init, k_data = jax.random.split(key)
    params = init_arch_v2_params(k_init, cfg)
    tx = build_arch_v2_optimizer(cfg)
    opt_state = tx.init(params)

    def _loss_with_aux(p: dict[str, Any], toks: jax.Array, step_key: jax.Array):
        total, metrics, enc_loads, dec_loads = forward_arch_v2_train_loss(p, toks, cfg, step_key)
        return total, (metrics, enc_loads, dec_loads)

    value_and_grad = jax.jit(jax.value_and_grad(_loss_with_aux, has_aux=True))
    tokens = make_synthetic_batch(k_data, batch_size, seq_len, cfg.vocab_size)

    history: list[dict[str, float]] = []
    for step in range(steps):
        step_key = jax.random.fold_in(key, step + 100)
        (_, (metrics, enc_loads, dec_loads)), grads = value_and_grad(params, tokens, step_key)
        updates, opt_state = tx.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        params, tau = apply_post_step_updates(params, enc_loads, dec_loads, step, cfg)

        rec = {k: float(v) for k, v in metrics.items()}
        rec["ema_tau"] = tau
        history.append(rec)
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-train Model 1 arch_v2 (Causal Encoder-Decoder + JEPA)")
    parser.add_argument("--config", type=Path, default=None, help="Path to ArchV2Config YAML")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=24)
    args = parser.parse_args()

    cfg = ArchV2Config.from_yaml(args.config) if args.config is not None else ArchV2Config.tiny()
    history = run_smoke_train(cfg, steps=args.steps, batch_size=args.batch_size, seq_len=args.seq_len)
    for idx, rec in enumerate(history):
        print(
            f"step={idx:03d} total={rec['total_loss']:.4f} lm={rec['lm_loss']:.4f} "
            f"jepa_pred={rec.get('jepa_pred_loss', 0.0):.4f} "
            f"jepa_reg={rec.get('jepa_reg_loss', 0.0):.4f} "
            f"rank={rec.get('jepa_eff_rank', 0.0):.2f} tau={rec['ema_tau']:.4f}"
        )


if __name__ == "__main__":
    main()
