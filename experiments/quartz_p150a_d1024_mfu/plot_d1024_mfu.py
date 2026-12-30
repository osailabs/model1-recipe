"""Generate the 4-panel EXP-0134 dashboard for Blackhole p150a D=1024 MFU & DualBudget-B."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = Path(__file__).resolve().parent
    data = json.loads((root / "results.json").read_text(encoding="utf-8"))

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6), dpi=160)
    fig.patch.set_facecolor("white")

    # --- Panel 1: D=1024 B=16 HiFi2 [PROF] Breakdown (Baseline vs Final W2e) ---
    ax = axes[0, 0]
    prof_cats = data["prof_b16_hifi2"]["categories"]
    base_vals = [prof_cats[k]["base_ms"] for k in prof_cats]
    final_vals = [prof_cats[k]["final_ms"] for k in prof_cats]
    labels = [prof_cats[k]["label"] for k in prof_cats]

    y = np.arange(len(labels))
    h = 0.36
    ax.barh(y + h / 2, base_vals, height=h, color="#94a3b8", edgecolor="#475569", label="EXP-0134 Base (439.3 ms)")
    ax.barh(y - h / 2, final_vals, height=h, color="#0284c7", edgecolor="#0c4a6e", label="Final W2e + P1 Fix (329.6 ms)")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Time per step (ms, trace=0 [PROF])")
    ax.set_title("A. D=1024 (90.23M) B=16 HiFi2 Bottleneck Cuts")
    ax.set_xlim(0, max(base_vals) * 1.28)
    for i, (bv, fv) in enumerate(zip(base_vals, final_vals, strict=True)):
        sp = bv / fv if fv > 0 else 1.0
        txt = f"{bv:.1f} -> {fv:.1f} ms ({sp:.2f}x)" if sp >= 1.05 else f"{bv:.1f} -> {fv:.1f} ms"
        ax.text(max(bv, fv) + 1.8, i, txt, va="center", fontsize=7.6, color="#0f172a")
    ax.legend(loc="lower right", framealpha=0.92)

    # --- Panel 2: D=1024 Batch Scaling (HiFi2 vs LoFi, Linear Fit & MFU) ---
    ax = axes[0, 1]
    scaling = data["d1024_scaling_trace1"]
    bs = np.array([r["batch"] for r in scaling["hifi2"]], dtype=float)
    ms_h2 = np.array([r["step_last_ms"] for r in scaling["hifi2"]], dtype=float)
    ms_lo = np.array([r["step_last_ms"] for r in scaling["lofi"]], dtype=float)
    mfu_h2 = np.array([r["mfu_last_pct"] for r in scaling["hifi2"]], dtype=float)
    mfu_lo = np.array([r["mfu_last_pct"] for r in scaling["lofi"]], dtype=float)

    slope, intercept = np.polyfit(bs, ms_h2, 1)
    x_line = np.linspace(0, 36, 100)
    ax.plot(x_line, slope * x_line + intercept, ":", color="#0369a1", alpha=0.85,
            label=f"HiFi2 fit: {intercept:.1f} ms + {slope:.2f} ms/batch")
    ax.plot(bs, ms_h2, "o-", color="#0284c7", linewidth=2.2, markersize=8, label="HiFi2 (304.1 TF peak)")
    ax.plot(bs, ms_lo, "s--", color="#ea580c", linewidth=2.0, markersize=7, label="LoFi (608.3 TF peak)")
    ax.axvline(48, color="#dc2626", linestyle="-.", linewidth=1.3, alpha=0.85, label="B=48: L1 > 1.5 MiB (+2.5 KiB)")
    ax.text(47.2, 330, "B=48: TT_THROW\n1,575,424 B >\n1,572,864 B L1\n(ttnn::matmul)",
            fontsize=7.3, color="#b91c1c", ha="right", va="center",
            bbox={"boxstyle": "round,pad=0.3", "fc": "#fef2f2", "ec": "#dc2626", "lw": 0.8})

    for b, m, mf in zip(bs, ms_h2, mfu_h2, strict=True):
        ax.text(b - 0.5, m + 20, f"{m:.1f} ms\n({mf:.2f}%)", ha="center", va="bottom",
                fontsize=7.5, color="#0c4a6e", fontweight="bold")
    for b, m, mf in zip(bs, ms_lo, mfu_lo, strict=True):
        ax.text(b + 0.5, m - 24, f"{m:.1f} ms\n({mf:.2f}%)", ha="center", va="top",
                fontsize=7.3, color="#9a3412")

    ax.set_xlabel("Batch size B (T=512, D=1024, 90.23M total / 84.46M active)")
    ax.set_ylabel("Step time (ms, trace=1, step 30)")
    ax.set_title("B. Fixed-Overhead & Bandwidth-Bound Scaling (LoFi ~ HiFi2)")
    ax.set_xlim(0, 52)
    ax.set_ylim(0, 690)
    ax.legend(loc="upper left", framealpha=0.92)

    # --- Panel 3: D=1024 Same-Precision Dual-Budget Compaction Showdown ---
    ax = axes[1, 0]
    sd = data["d1024_showdown"]
    modes = [r["label"] for r in sd["b16"]]
    b16_bf = [r["bwd_over_fwd_ms"] for r in sd["b16"]]
    b32_bf = [r["bwd_over_fwd_ms"] for r in sd["b32"]]
    b16_tps = [r["tok_s"] / 1000.0 for r in sd["b16"]]
    b32_tps = [r["tok_s"] / 1000.0 for r in sd["b32"]]

    x = np.arange(len(modes))
    w = 0.36
    bars1 = ax.bar(x - w / 2, b16_bf, width=w, color="#0ea5e9", edgecolor="#0369a1", label="B=16 (same-prec BFP8_B/HiFi2)")
    bars2 = ax.bar(x + w / 2, b32_bf, width=w, color="#14b8a6", edgecolor="#0f766e", label="B=32 (same-prec BFP8_B/HiFi2)")
    ax.axhline(1.0, color="#dc2626", linestyle="--", linewidth=1.3, label="1.00x bwd/fwd Parity")
    for bar, tps in zip(bars1, b16_tps, strict=True):
        bh = bar.get_height()
        ty = 1.05 if 0.72 <= bh < 1.03 else bh + 0.08
        ax.text(bar.get_x() + bar.get_width() / 2, ty,
                f"{bh:.2f}x\n{tps:.1f}k", ha="center", va="bottom", fontsize=6.9, color="#0c4a6e")
    for bar, tps in zip(bars2, b32_tps, strict=True):
        bh = bar.get_height()
        ty = 1.05 if 0.72 <= bh < 1.03 else bh + 0.08
        ax.text(bar.get_x() + bar.get_width() / 2, ty,
                f"{bh:.2f}x\n{tps:.1f}k", ha="center", va="bottom", fontsize=6.9, color="#115e59")

    ax.set_xticks(x)
    ax.set_xticklabels(modes, rotation=16, ha="right")
    ax.set_ylabel("Same-precision bwd_ms / fwd_ms")
    ax.set_title("C. D=1024 Dual-Budget Showdown (bwd/fwd & k tok/s)")
    ax.set_ylim(0, 4.45)
    ax.legend(loc="upper left", framealpha=0.92)

    # --- Panel 4: Part 1 DualBudget-B (Delta-CE) 300-Step Stability Map ---
    ax = axes[1, 1]
    probes = data["part1_dbb_probes_300"]
    plabels = [p["label"] for p in probes]
    pbpbs = [p["val_bpb"] if p["val_bpb"] is not None else 3.25 for p in probes]
    pset = [p["settle_end"] if p["settle_end"] is not None else 0.0 for p in probes]
    pcols = ["#16a34a" if p["stable"] else "#dc2626" for p in probes]

    xp = np.arange(len(plabels))
    bars = ax.bar(xp, pbpbs, width=0.58, color=pcols, edgecolor="#1e293b", alpha=0.88)
    ax.set_xticks(xp)
    ax.set_xticklabels(plabels, rotation=18, ha="right", fontsize=7.8)
    ax.set_ylabel("Step-300 val_bpb (lower is better; green=stable, red=diverged)")
    ax.set_title("D. Part 1: Post-Fix DualBudget-B Stability Map (Hero 8.11M)")
    ax.set_ylim(0, 3.85)
    for i, (bar, p, sv) in enumerate(zip(bars, probes, pset, strict=True)):
        top = bar.get_height()
        lbl = "NaN\n(g=inf)" if p["val_bpb"] is None else f"{top:.3f}\nset={sv:.2f}\ng={p['g_end_str']}"
        ax.text(bar.get_x() + bar.get_width() / 2, top + 0.07, lbl, ha="center", va="bottom",
                fontsize=6.8, color="#7f1d1d" if not p["stable"] else "#14532d",
                fontweight="bold" if i == 0 or not p["stable"] else "normal")

    fig.suptitle(
        "EXP-0134: Tenstorrent Blackhole p150a — D=1024 (90.23M) MFU Optimization & DualBudget-B Root-Cause Audit",
        fontsize=13.2,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.962), h_pad=2.8, w_pad=2.4)
    out = root / "quartz_p150a_d1024_mfu_pareto.png"
    fig.savefig(out, dpi=160)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
