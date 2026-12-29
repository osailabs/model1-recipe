#!/usr/bin/env python3
"""Render 4-panel publication-grade diagnostic chart for EXP-0126
(Byte-Level Project Quartz v0.7 vs Byte-Level 6L WSD Transformers & BPE Baselines)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np


def render_chart(summary_json: Path, probe_json: Path, out_png: Path) -> None:
    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    probe = json.loads(probe_json.read_text(encoding="utf-8"))

    plt.rcParams.update(
        {
            "figure.facecolor": "#0d1117",
            "axes.facecolor": "#161b22",
            "axes.edgecolor": "#30363d",
            "axes.labelcolor": "#e6edf3",
            "xtick.color": "#c9d1d9",
            "ytick.color": "#c9d1d9",
            "text.color": "#e6edf3",
            "grid.color": "#21262d",
            "grid.alpha": 0.85,
            "font.family": "DejaVu Sans",
            "font.size": 10,
        }
    )

    fig = plt.figure(figsize=(16.5, 11.2), dpi=170)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.08], hspace=0.32, wspace=0.22)

    # ------------------------------------------------------------------
    # Panel 1: Exact Val BPB vs Inference FLOPs/Byte (Pareto Frontier)
    # ------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 0])
    arms = summary["arms"]
    palette = {
        "transformer_dense": "#f97583",
        "transformer_moe": "#ffab70",
        "quartz_null": "#56d364",
        "quartz_relu2": "#79c0ff",
    }
    markers = {
        "transformer_dense": "s",
        "transformer_moe": "D",
        "quartz_null": "o",
        "quartz_relu2": "^",
    }
    for arm in arms:
        kind = arm["kind"]
        ax1.scatter(
            arm["infer_mflops"],
            arm["val_bpb"],
            s=150 if "quartz" in kind else 125,
            color=palette.get(kind, "#d2a8ff"),
            marker=markers.get(kind, "o"),
            edgecolors="#ffffff",
            linewidths=1.1,
            zorder=5,
        )
        dx = arm.get("label_dx", 0.45)
        dy = arm.get("label_dy", 0.002)
        ax1.annotate(
            f"{arm['label']}\n({arm['val_bpb']:.4f} BPB, {arm['infer_mflops']:.1f}M)",
            (arm["infer_mflops"], arm["val_bpb"]),
            xytext=(arm["infer_mflops"] + dx, arm["val_bpb"] + dy),
            fontsize=8.3,
            color=palette.get(kind, "#e6edf3"),
            fontweight="bold" if "quartz" in kind else "normal",
            arrowprops={"arrowstyle": "-", "color": "#484f58", "lw": 0.8},
        )

    ax1.set_xlim(9.5, 27.5)
    ax1.set_ylim(0.64, 1.06)
    if "bpe_ref_bpb" in summary:
        bpe_bpb = summary["bpe_ref_bpb"]
        ax1.axhline(bpe_bpb, color="#d2a8ff", ls="--", lw=1.4, alpha=0.85)
        ax1.text(
            27.1,
            bpe_bpb + 0.005,
            f"BPE (V=4096) 6L Transformer = {bpe_bpb:.4f} BPB",
            color="#d2a8ff",
            fontsize=8.5,
            ha="right",
            va="bottom",
        )

    ax1.set_xlabel("Inference Forward FLOPs / Byte (MFLOP/byte, lower = faster)")
    ax1.set_ylabel("Exact Held-Out Val BPB (bits / story UTF-8 byte, lower = better)")
    ax1.set_title(summary.get("panel1_title", "1. Byte-Level Pareto: Exact Val BPB vs. FLOPs/Byte (V=256, T=2048)"), fontsize=11, fontweight="bold")
    ax1.grid(True)

    # ------------------------------------------------------------------
    # Panel 2: Spontaneous Word-Boundary Discovery (Ticks & BPB vs Word Pos)
    # ------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    wpos_keys = ["0", "1", "2", "3", "4", "5", "6", "7+"]
    wpos_data = probe["by_word_pos"]
    xs = np.arange(len(wpos_keys))
    disc_tk = [wpos_data[k]["disc_ticks"] for k in wpos_keys]
    e_tk = [wpos_data[k]["e_ticks"] for k in wpos_keys]
    bpbs = [wpos_data[k]["bpb_disc"] for k in wpos_keys]

    ax2.plot(xs, disc_tk, "-o", color="#56d364", lw=2.4, ms=7, label="Discrete Pop Ticks")
    ax2.plot(xs, e_tk, "--s", color="#79c0ff", lw=1.8, ms=5.5, alpha=0.85, label="Expected Ticks E[K]")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(["0\n(Word Start)", "1", "2", "3", "4", "5", "6", "7+"])
    ax2.set_xlabel("Target Byte Index Inside Word (0 = first letter of new word)")
    ax2.set_ylabel("Mean Thought Ticks", color="#56d364")
    ax2.tick_params(axis="y", labelcolor="#56d364")
    ax2.grid(True)

    ax2_r = ax2.twinx()
    ax2_r.bar(xs, bpbs, width=0.42, color="#f97583", alpha=0.28, label="Exact Entropy (BPB)")
    ax2_r.set_ylabel("Val Cross-Entropy (bits/byte)", color="#f97583")
    ax2_r.tick_params(axis="y", labelcolor="#f97583")
    ax2_r.spines["top"].set_visible(False)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper right", facecolor="#0d1117", edgecolor="#30363d", fontsize=8.5)
    ax2.set_title("2. Spontaneous Word-Boundary Discovery (Zero Tokenizer)", fontsize=11, fontweight="bold")

    # ------------------------------------------------------------------
    # Panel 3: Per-Byte-Class Adaptive Compute & LTM Effort
    # ------------------------------------------------------------------
    ax3 = fig.add_subplot(gs[1, 0])
    cls_order = [
        ("capital_mid_sent", "Capital\nEntity"),
        ("word_start", "Word\nStart"),
        ("punctuation", "Punct"),
        ("space_word_end", "Space\n(End)"),
        ("mid_word", "Mid-\nWord"),
        ("eos", "Story\nEOS"),
    ]
    c_labels = [lbl for _, lbl in cls_order]
    c_ticks = [probe["by_class"][k]["disc_ticks"] for k, _ in cls_order]
    c_bpb = [probe["by_class"][k]["bpb_disc"] for k, _ in cls_order]
    c_eff = [probe["by_class"][k]["effort"] for k, _ in cls_order]
    cx = np.arange(len(cls_order))
    w = 0.36
    bars1 = ax3.bar(cx - w / 2, c_ticks, width=w, color="#56d364", edgecolor="#ffffff", lw=0.6, label="Discrete Pop Ticks")
    bars2 = ax3.bar(cx + w / 2, c_bpb, width=w, color="#f97583", edgecolor="#ffffff", lw=0.6, alpha=0.85, label="Exact Val BPB (bits/byte)")

    for b, val in zip(bars1, c_ticks, strict=True):
        ax3.text(b.get_x() + b.get_width() / 2, val + 0.08, f"{val:.2f}", ha="center", va="bottom", fontsize=8, color="#56d364", fontweight="bold")
    for b, val in zip(bars2, c_bpb, strict=True):
        ax3.text(b.get_x() + b.get_width() / 2, val + 0.08, f"{val:.2f}", ha="center", va="bottom", fontsize=8, color="#f97583")

    ax3.set_xticks(cx)
    ax3.set_xticklabels(c_labels)
    ax3.set_ylabel("Thought Ticks  /  Bits per Byte")
    ax3.set_ylim(0, max(max(c_ticks), max(c_bpb)) * 1.22)
    ax3.legend(loc="upper right", facecolor="#0d1117", edgecolor="#30363d", fontsize=8.5)
    ax3.set_title("3. Compute Allocation by Predicted Byte Class (4.1M Val Bytes)", fontsize=11, fontweight="bold")
    ax3.grid(True, axis="y")

    # Add LTM effort annotation
    eff_str = "LTM Effort E[eff]: " + " | ".join(
        f"{lbl.replace(chr(10), ' ')}={ef:.2f}" for (_, lbl), ef in zip(cls_order[:5], c_eff[:5], strict=True)
    )
    ax3.text(0.5, -0.17, eff_str, transform=ax3.transAxes, ha="center", va="top", fontsize=7.8, color="#8b949e")

    # ------------------------------------------------------------------
    # Panel 4: Byte-by-Byte Thought-Tick Heatmap on Held-Out Story #0
    # ------------------------------------------------------------------
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_facecolor("#0d1117")
    ax4.axis("off")

    trace = probe["trace"][:210]
    k_max = int(probe["k_max"])
    halt_min = int(probe["halt_k0"]) + 1
    cmap = plt.get_cmap("turbo")

    cols = 35
    rows = int(np.ceil(len(trace) / cols))
    ax4.set_xlim(0, cols)
    ax4.set_ylim(0, rows + 1.15)
    ax4.invert_yaxis()

    for idx, item in enumerate(trace):
        r = idx // cols
        c = idx % cols
        # Use target byte glyph colored by how many ticks Quartz spent predicting it!
        tk = float(item["pop_tick"])
        norm_tk = (tk - halt_min) / max(1.0, float(k_max - halt_min))
        rgba = cmap(np.clip(0.12 + 0.80 * norm_tk, 0.0, 1.0))
        rect = mpatches.FancyBboxPatch(
            (c + 0.06, r + 0.08),
            0.88,
            0.84,
            boxstyle="round,pad=0.02,rounding_size=0.14",
            facecolor=rgba,
            edgecolor="#0d1117",
            linewidth=0.6,
            alpha=0.88,
        )
        ax4.add_patch(rect)
        ch = item["tgt_s"]
        if ch == " ":
            ch = "·"
        elif ch == "\\n":
            ch = "↵"
        elif len(ch) > 1:
            ch = "§"
        lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
        fg = "#0d1117" if lum > 0.55 else "#ffffff"
        ax4.text(c + 0.5, r + 0.44, ch, ha="center", va="center", fontsize=8.8, fontweight="bold", color=fg, family="DejaVu Sans Mono")
        ax4.text(c + 0.5, r + 0.80, f"{int(tk)}", ha="center", va="center", fontsize=6.0, color=fg, alpha=0.9)

    # Legend bar at bottom of panel 4
    leg_y = rows + 0.45
    ax4.text(0.1, leg_y, f"Ticks spent predicting each byte (k={halt_min}..{k_max}):", fontsize=8.3, color="#c9d1d9", va="center")
    for k in range(halt_min, k_max + 1):
        norm_k = (k - halt_min) / max(1.0, float(k_max - halt_min))
        rgba = cmap(np.clip(0.12 + 0.80 * norm_k, 0.0, 1.0))
        bx = 16.5 + (k - halt_min) * 2.5
        rect = mpatches.FancyBboxPatch(
            (bx, leg_y - 0.30),
            2.1,
            0.60,
            boxstyle="round,pad=0.02,rounding_size=0.12",
            facecolor=rgba,
            edgecolor="#ffffff",
            linewidth=0.5,
        )
        ax4.add_patch(rect)
        lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
        ax4.text(bx + 1.05, leg_y, f"k={k}", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#0d1117" if lum > 0.55 else "#ffffff")

    ax4.set_title("4. Live Per-Byte Thought-Tick Heatmap (Held-Out Val Story #0: Lily)", fontsize=11, fontweight="bold", pad=6)

    fig.suptitle(
        summary.get("suptitle", "EXP-0126: Byte-Level Project Quartz v0.7 (V=256 Raw UTF-8, T=2048) vs. Byte-6L WSD Transformers"),
        fontsize=13.5,
        fontweight="bold",
        y=0.975,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=170, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved chart -> {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-json", type=Path, required=True)
    parser.add_argument("--probe-json", type=Path, required=True)
    parser.add_argument("--out-png", type=Path, required=True)
    args = parser.parse_args()
    render_chart(args.summary_json, args.probe_json, args.out_png)


if __name__ == "__main__":
    main()
