"""Runnable end-to-end JAX smoke trainer & ablation runner for `experiments/arch_v1`.

Usage:
    uv run python -m experiments.arch_v1.train_smoke --config experiments/arch_v1/configs/tiny_cpu.yaml --steps 15
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import optax

from experiments.arch_v1.config import ArchV1Config
from experiments.arch_v1.model import compute_arch_v1_loss, init_arch_v1_params
from experiments.arch_v1.optim import apply_post_step_updates, build_muon_adamw_optimizer
from experiments.arch_v1.primitives import count_params


def run_smoke_training(
    cfg: ArchV1Config,
    *,
    steps: int = 12,
    batch_size: int = 2,
    seq_len: int = 32,
    seed: int = 42,
) -> list[dict[str, float]]:
    """Train on a structured synthetic copy/pattern stream to verify loss convergence & speed."""
    key = jax.random.PRNGKey(seed)
    k_init, k_data, k_loop = jax.random.split(key, 3)

    params = init_arch_v1_params(k_init, cfg)
    optimizer = build_muon_adamw_optimizer(params, cfg)
    opt_state = optimizer.init(params)

    # Structured repeating-motif synthetic batch (verifies real learning & induction quickly)
    motif = jax.random.randint(k_data, (batch_size, max(4, seq_len // 4)), 1, cfg.vocab_size)
    seq = jnp.tile(motif, (1, 5))[:, : seq_len + 1]
    input_ids = seq[:, :-1]
    targets = seq[:, 1:]

    @jax.jit
    def train_step(
        p: dict[str, Any],
        st: optax.OptState,
        x: jax.Array,
        y: jax.Array,
        step_key: jax.Array,
    ) -> tuple[dict[str, Any], optax.OptState, dict[str, Any]]:
        (_, metrics), grads = jax.value_and_grad(compute_arch_v1_loss, has_aux=True)(
            p, x, y, cfg, step_key, apply_engram_dropout=True
        )
        updates, new_st = optimizer.update(grads, st, p)
        new_p = optax.apply_updates(p, updates)
        new_p = apply_post_step_updates(new_p, metrics["expert_loads"], cfg)
        return new_p, new_st, metrics

    history: list[dict[str, float]] = []
    for step in range(steps):
        t0 = time.perf_counter()
        step_key = jax.random.fold_in(k_loop, step)
        params, opt_state, metrics = train_step(params, opt_state, input_ids, targets, step_key)
        lm_loss = float(metrics["lm_loss"])
        total_loss = float(metrics["total_loss"])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rec = {"step": float(step), "lm_loss": lm_loss, "total_loss": total_loss, "ms": elapsed_ms}
        if "mtp_loss" in metrics:
            rec["mtp_loss"] = float(metrics["mtp_loss"])
        if "latent_total_loss" in metrics:
            rec["latent_loss"] = float(metrics["latent_total_loss"])
        history.append(rec)
    return history


def main() -> int:
    parser = argparse.ArgumentParser(description="Run arch_v1 JAX smoke training.")
    parser.add_argument("--config", type=Path, default=None, help="Path to ArchV1Config YAML.")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=32)
    args = parser.parse_args()

    cfg = ArchV1Config.from_yaml(args.config) if args.config else ArchV1Config.tiny()
    params = init_arch_v1_params(jax.random.PRNGKey(0), cfg)
    print(
        f"arch_v1 ({cfg.run_name}) | params={count_params(params):,} | "
        f"d_model={cfg.d_model} | eff_layers={cfg.effective_layer_count()} | "
        f"mlp={cfg.mlp_mode} | engram={cfg.use_engram} | mtp={cfg.use_mtp} | latent={cfg.use_latent_head}"
    )

    hist = run_smoke_training(
        cfg, steps=args.steps, batch_size=args.batch_size, seq_len=args.seq_len
    )
    for row in hist:
        print(
            f"step={int(row['step']):03d} | total={row['total_loss']:.4f} | "
            f"lm={row['lm_loss']:.4f} | {row['ms']:.1f} ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
