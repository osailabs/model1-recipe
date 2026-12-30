"""Generate the 4-panel EXP-0135 dashboard for Project Quartz v0.8 on Blackhole p150a."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def spread_y(targets: list[float], min_gap: float) -> list[float]:
    """Deterministically enforce a minimum vertical separation while preserving order."""
    if not targets:
        return []
    ys = list(targets)
    for _ in range(40):
        moved = False
        for i in range(1, len(ys)):
            if ys[i] - ys[i - 1] < min_gap:
                mid = 0.5 * (ys[i] + ys[i - 1])
                ys[i - 1] = mid - 0.5 * min_gap
                ys[i] = mid + 0.5 * min_gap
                moved = True
        if not moved:
            break
    return ys


def main() -> None:
    root = Path(__file__).resolve().parent
    data = json.loads((root / "results.json").read_text(encoding="utf-8"))

    plt.rcParams.update(
        {
            "font.size": 9.2,
            "axes.titlesize": 10.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.3,
            "legend.fontsize": 7.7,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(16.4, 11.0), dpi=175)
    fig.patch.set_facecolor("white")

    # --- Panel A: Same-Precision bwd_ms / fwd_ms Across Precisions & Model Scales ---
    ax = axes[0, 0]
    p_a = data["dashboard"]["panel_a_same_prec"]
    groups = [g["label"] for g in p_a["groups"]]
    bfp8_vals = [g["d256_bfp8_bf_ms"] for g in p_a["groups"]]
    bf16_vals = [g["d256_bf16_bf_ms"] for g in p_a["groups"]]
    d1024_vals = [g["d1024_b32_bfp8_bf_ms"] for g in p_a["groups"]]

    x = np.arange(len(groups))
    w = 0.26
    b1 = ax.bar(
        x - w,
        bfp8_vals,
        width=w,
        color="#0072B2",
        edgecolor="#08306B",
        label="D=256 (8.11M) BFP8_B/HiFi2",
    )
    b2 = ax.bar(
        x,
        bf16_vals,
        width=w,
        color="#009E73",
        edgecolor="#00441B",
        label="D=256 (8.11M) BF16/HiFi4",
    )
    b3 = ax.bar(
        x + w,
        d1024_vals,
        width=w,
        color="#E69F00",
        edgecolor="#7F3B08",
        label="D=1024 (90.23M, B=32) BFP8_B/HiFi2",
    )
    ax.axhline(
        1.0,
        color="#D55E00",
        linestyle="--",
        linewidth=1.5,
        label="1.00x Same-Precision bwd/fwd Gate",
    )

    for bars, col, x_nudge in ((b1, "#08306B", -0.01), (b2, "#00441B", 0.0), (b3, "#7F3B08", 0.01)):
        for bar in bars:
            vh = bar.get_height()
            y_txt = vh + 0.032 if (vh >= 1.04 or vh < 0.90) else 1.032
            ax.text(
                bar.get_x() + bar.get_width() / 2.0 + x_nudge,
                y_txt,
                f"{vh:.2f}x",
                ha="center",
                va="bottom",
                fontsize=6.8,
                color=col,
                fontweight="bold" if vh < 1.0 else "normal",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(groups, rotation=10, ha="right")
    ax.set_ylabel("Same-Precision bwd_ms / fwd_ms (incl. anchors)")
    ax.set_title("A. Strict Same-Precision Sub-1.0x Backward Across Precisions & Scales")
    ax.set_ylim(0, max(max(bfp8_vals), max(d1024_vals)) * 1.24)
    ax.legend(loc="upper right", framealpha=0.94)

    # --- Panel B: Cleanly Isolated Track A / Track B / Track C Ablation Ladder ---
    ax = axes[0, 1]
    ladder = data["dashboard"]["panel_b_ablation_ladder"]
    y_pos = np.arange(len(ladder))
    bpbs = [r["val_bpb"] for r in ladder]
    colors = [r["color"] for r in ladder]
    labels_b = [r["label"] for r in ladder]

    x_min = min(bpbs) - 0.008
    x_max = max(bpbs) + 0.026
    ax.barh(y_pos, bpbs, height=0.62, color=colors, edgecolor="#1e293b", alpha=0.92)
    ax.axvline(
        0.65456,
        color="#64748b",
        linestyle=":",
        linewidth=1.3,
        label="EXP-0133 K=8 Gentle 1.0ep (0.65456)",
    )
    ax.axvline(
        0.63319,
        color="#D55E00",
        linestyle="--",
        linewidth=1.3,
        label="EXP-0133 K=4 Steelman Iso-WC (0.63319)",
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_b)
    ax.invert_yaxis()
    ax.set_xlim(x_min, x_max)
    ax.set_xlabel("Held-Out Validation Discrete-Pop BPB (1,048,575 tokens; lower is better)")
    ax.set_title("B. Cleanly Isolated Track A / B / C Ablation Ladder (TinyStories-50M)")
    for i, r in enumerate(ladder):
        q_str = f"Q4-Q1={r['q4_minus_q1']:+.3f}" if r.get("q4_minus_q1") is not None else "no ticks"
        note = f"{r['val_bpb']:.5f} ({q_str})"
        ax.text(
            r["val_bpb"] + 0.00055,
            i,
            note,
            va="center",
            ha="left",
            fontsize=7.2,
            color="#0f172a",
            fontweight="bold" if r.get("highlight") else "normal",
        )
    ax.legend(loc="lower right", framealpha=0.94)

    # --- Panel C: Wallclock vs Held-Out Validation BPB Pareto Frontier ---
    ax = axes[1, 0]
    pts = data["dashboard"]["panel_c_pareto_points"]
    ax.axvspan(475.0, 496.0, color="#fef3c7", alpha=0.45, label="Iso-Wallclock Window (~483-495s)")

    if "frontier_xy" in data["dashboard"]:
        fx = [pt[0] for pt in data["dashboard"]["frontier_xy"]]
        fy = [pt[1] for pt in data["dashboard"]["frontier_xy"]]
        ax.plot(fx, fy, "-", color="#0072B2", linewidth=1.9, alpha=0.78, label="Pareto Frontier")

    for p in pts:
        ax.scatter(
            p["wallclock_s"],
            p["val_bpb"],
            s=p.get("size", 78),
            color=p["color"],
            marker=p.get("marker", "o"),
            edgecolors="#0f172a",
            linewidths=1.0,
            zorder=4,
        )

    # Split points into left (<410s) and right (>=410s) margin callout columns for 0 collisions
    early_pts = sorted([p for p in pts if p["wallclock_s"] < 410.0], key=lambda d: d["val_bpb"])
    late_pts = sorted([p for p in pts if p["wallclock_s"] >= 410.0], key=lambda d: d["val_bpb"])

    pbs = [p["val_bpb"] for p in pts]
    y_span = max(pbs) - min(pbs)
    min_gap = max(0.0042, y_span * 0.088)

    for grp, x_anchor, ha_align in (
        (early_pts, 262.0, "right"),
        (late_pts, 546.0, "left"),
    ):
        if not grp:
            continue
        raw_ys = [p["val_bpb"] for p in grp]
        adj_ys = spread_y(raw_ys, min_gap)
        for p, ty in zip(grp, adj_ys, strict=True):
            lbl = p["label"].replace("\n", " ")
            ax.annotate(
                lbl,
                xy=(p["wallclock_s"], p["val_bpb"]),
                xytext=(x_anchor, ty),
                textcoords="data",
                ha=ha_align,
                va="center",
                fontsize=7.0,
                fontweight="bold" if p.get("highlight") else "normal",
                color="#0f172a",
                arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.75, "shrinkA": 2, "shrinkB": 4},
            )

    ax.set_xlabel("Training Wallclock on Blackhole p150a (seconds, trace=1)")
    ax.set_ylabel("Held-Out Validation Discrete-Pop BPB (1,048,575 tokens)")
    ax.set_title("C. Training Wallclock vs. Quality Pareto Frontier (Hero 8.110M)")
    ax.set_xlim(125.0, 775.0)
    ax.set_ylim(min(pbs) - 0.007, max(pbs) + 0.009)
    ax.legend(loc="lower left", framealpha=0.94)

    # --- Panel D: Per-Tick Trajectory & Adaptive Depth (Q4 - Q1 >= +0.50 Gate + ORACLE Gap) ---
    ax = axes[1, 1]
    p_d = data["dashboard"]["panel_d_tick_curves"]
    for curve in p_d["curves"]:
        ks = curve["ticks"]
        vals = curve["bpb_by_tick"]
        ax.plot(
            ks,
            vals,
            marker=curve.get("marker", "o"),
            linestyle=curve.get("ls", "-"),
            linewidth=2.1 if curve.get("highlight") else 1.5,
            color=curve["color"],
            label=curve["label"],
        )
    if "oracle_lines" in p_d:
        for ol in p_d["oracle_lines"]:
            ax.axhline(
                ol["bpb"],
                color=ol["color"],
                linestyle=ol.get("ls", ":"),
                linewidth=1.25,
                alpha=0.88,
                label=ol["label"],
            )
    ax.set_xlabel("Recurrent Cognitive Tick k (1-indexed: k=3..8)")
    ax.set_ylabel("Per-Tick Uniform Readout BPB (Table A)")
    ax.set_title("D. Per-Tick Contractive Refinement, Q4-Q1 Depth & Oracle Gap Closure")
    if p_d.get("summary_box"):
        ax.text(
            0.97,
            0.585,
            p_d["summary_box"],
            transform=ax.transAxes,
            fontsize=6.8,
            va="center",
            ha="right",
            bbox={"boxstyle": "round,pad=0.30", "fc": "#f8fafc", "ec": "#94a3b8", "lw": 0.9},
        )
    ax.legend(loc="upper right", framealpha=0.94)

    fig.suptitle(
        "EXP-0135: Project Quartz v0.8 on Blackhole p150a — Contractive CarbonJFB (<1.0x Bwd) & Zero-Param Trajectory Readout",
        fontsize=12.8,
        fontweight="bold",
        y=0.986,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.962), h_pad=2.5, w_pad=2.2)
    out = root / "quartz_carbon_selbwd_pareto.png"
    fig.savefig(out, dpi=175)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
