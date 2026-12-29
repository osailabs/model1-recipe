"""Render a 2x2 publication-grade Grokking Phase-Transition chart for EXP-0125."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out-png", required=True)
    args = ap.parse_args()

    rdir = Path(args.run_dir)
    q_add_null = load_jsonl(rdir / "quartz_null_mod_add.jsonl")
    q_add_relu = load_jsonl(rdir / "quartz_relu2_mod_add.jsonl")
    t_add = load_jsonl(rdir / "transformer_2L_mod_add.jsonl")

    q_sub_null = load_jsonl(rdir / "quartz_null_mod_sub.jsonl")
    q_sub_relu = load_jsonl(rdir / "quartz_relu2_mod_sub.jsonl")
    t_sub = load_jsonl(rdir / "transformer_2L_mod_sub.jsonl")

    plt.rcParams.update(
        {
            "figure.facecolor": "#0f1117",
            "axes.facecolor": "#161b22",
            "axes.edgecolor": "#30363d",
            "axes.labelcolor": "#e6edf3",
            "xtick.color": "#c9d1d9",
            "ytick.color": "#c9d1d9",
            "text.color": "#e6edf3",
            "grid.color": "#21262d",
            "legend.facecolor": "#161b22",
            "legend.edgecolor": "#30363d",
            "font.size": 10,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=160)
    fig.suptitle(
        "EXP-0125: Does Project Quartz v0.7 Grok? (p=97, 40% Train / 60% Val, B=512 AdamW wd=1.0, Iso-Param 1.672M)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Modular Addition (a + b) mod 97
    ax = axes[0, 0]
    ax.set_title("(a + b) mod 97 — Memorization vs. Grokking", fontweight="bold")
    for rows, label, color in [
        (q_add_null, "Quartz v0.7 (null_softmax)", "#3fb950"),
        (q_add_relu, "Quartz v0.7 (relu2, 0-softmax)", "#58a6ff"),
        (t_add, "2L Standard Transformer (iso-param)", "#f78166"),
    ]:
        if not rows:
            continue
        xs = [r["step"] for r in rows]
        ax.plot(xs, [r["val_acc"] * 100 for r in rows], color=color, lw=2.3, label=f"{label} [Val]")
        ax.plot(xs, [r["train_acc"] * 100 for r in rows], color=color, lw=1.2, ls="--", alpha=0.55, label=f"{label} [Train]")
    ax.set_xlabel("Optimization Step")
    ax.set_ylabel("Exact Answer Accuracy (%)")
    ax.set_ylim(-3, 105)
    ax.grid(True, alpha=0.6)
    ax.legend(fontsize=8, loc="lower right")

    # Panel 2: Non-Commutative Modular Subtraction (a - b) mod 97
    ax = axes[0, 1]
    ax.set_title("(a - b) mod 97 — Non-Commutative Grokking (1% -> 99%+)", fontweight="bold")
    for rows, label, color in [
        (q_sub_null, "Quartz v0.7 (null_softmax)", "#3fb950"),
        (q_sub_relu, "Quartz v0.7 (relu2, 0-softmax)", "#58a6ff"),
        (t_sub, "2L Standard Transformer (iso-param)", "#f78166"),
    ]:
        if not rows:
            continue
        xs = [r["step"] for r in rows]
        ax.plot(xs, [r["val_acc"] * 100 for r in rows], color=color, lw=2.3, label=f"{label} [Val]")
        ax.plot(xs, [r["train_acc"] * 100 for r in rows], color=color, lw=1.2, ls="--", alpha=0.55, label=f"{label} [Train]")
    ax.set_xlabel("Optimization Step")
    ax.set_ylabel("Exact Answer Accuracy (%)")
    ax.set_ylim(-3, 105)
    ax.grid(True, alpha=0.6)
    ax.legend(fontsize=8, loc="lower right")

    # Panel 3: Quartz Internal Phase Transition (Val Acc vs Ticks & LTM Effort)
    ax = axes[1, 0]
    ax.set_title("Quartz v0.7 Internal Dynamics During (a + b) mod 97", fontweight="bold")
    if q_add_null:
        xs = [r["step"] for r in q_add_null]
        l1 = ax.plot(xs, [r["val_acc"] * 100 for r in q_add_null], color="#3fb950", lw=2.4, label="Val Accuracy (%)")
        ax.set_xlabel("Optimization Step")
        ax.set_ylabel("Val Accuracy (%)", color="#3fb950")
        ax.set_ylim(-3, 105)
        ax.grid(True, alpha=0.6)
        ax2 = ax.twinx()
        l2 = ax2.plot(xs, [r["val_ticks"] for r in q_add_null], color="#d2a8ff", lw=2.0, label="Mean Thought Ticks E[K]")
        l3 = ax2.plot(xs, [r["val_effort"] for r in q_add_null], color="#ffa657", lw=2.0, ls="-.", label="LTM Effort Gate E[eff]")
        ax2.set_ylabel("Ticks E[K] / Effort E[eff]", color="#d2a8ff")
        ax2.tick_params(axis="y", colors="#d2a8ff")
        lines = l1 + l2 + l3
        ax.legend(lines, [ln.get_label() for ln in lines], fontsize=8.5, loc="center right")

    # Panel 4: Weight Norm Compression Across Phase Transition
    ax = axes[1, 1]
    ax.set_title("Quartz v0.7 Component Weight Norms ||W||₂ During (a + b) mod 97", fontweight="bold")
    if q_add_null:
        xs = [r["step"] for r in q_add_null]
        ax.plot(xs, [r["norm_total"] for r in q_add_null], color="#f0f6fc", lw=2.2, label="Total ||W||₂")
        ax.plot(xs, [r["norm_moe"] for r in q_add_null], color="#58a6ff", lw=1.9, label="Routed Experts ||W_moe||₂")
        ax.plot(xs, [r["norm_ltm"] for r in q_add_null], color="#ffa657", lw=1.9, label="Dormant PKM LTM ||W_ltm||₂")
        ax.plot(xs, [r["norm_embed"] for r in q_add_null], color="#3fb950", lw=1.9, label="Embeddings ||W_emb||₂")
        ax.plot(xs, [r["norm_loop"] for r in q_add_null], color="#d2a8ff", lw=1.6, ls="--", label="Core Loop/Mem ||W_loop||₂")
    ax.set_xlabel("Optimization Step")
    ax.set_ylabel("L2 Norm")
    ax.grid(True, alpha=0.6)
    ax.legend(fontsize=8.5, loc="upper right")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_p = Path(args.out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_p, dpi=160)
    print(f"Saved plot to {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
