#!/usr/bin/env python3
"""Generate publication-grade 4-panel dashboard for EXP-0136 (Quartz-on-Inkling-2-3.6B)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS_PATH = HERE / "results.json"
OUT_PNG = HERE / "inkling2_quartz_graft_pareto.png"

# Colorblind-safe Okabe-Ito palette
C_BASE = "#4D4D4D"
C_FULL = "#0072B2"
C_ADAPT = "#D55E00"
C_SEL = "#009E73"
C_ISOWC = "#E69F00"
C_K4 = "#CC79A7"
C_GRID = "#DCDCDC"


def _style_ax(ax: plt.Axes) -> None:
    ax.grid(True, linestyle="--", alpha=0.55, color=C_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _plot_panel_a(ax: plt.Axes, arms: dict[str, Any]) -> None:
    _style_ax(ax)
    specs = [
        ("base_ctrl_10m", "Arm 0: Base R=3 (1312s)", C_BASE, "o", "-", "mean_bpb"),
        ("quartz_graft_full_10m", "Arm 1: Quartz-Full Pass 3 (1736s)", C_FULL, "s", "-", "pass3_bpb"),
        ("quartz_graft_full_10m", "Arm 1: Quartz-Full Pass 2", C_FULL, "^", "--", "pass2_bpb"),
        ("quartz_graft_selbwd_10m", "Arm 2: Quartz-SelBwd Pass 3 (1113s)", C_SEL, "D", "-", "pass3_bpb"),
    ]
    for key, label, color, mk, ls, metric in specs:
        run = arms.get(key)
        if not run:
            continue
        xs: list[float] = []
        ys: list[float] = []
        for h in run.get("eval_history", []):
            if metric == "mean_bpb":
                val = h.get("mean_bpb")
            elif metric == "pass3_bpb":
                val = h.get("by_pass", {}).get("k3", {}).get("mean_bpb", h.get("mean_bpb"))
            else:
                val = h.get("by_pass", {}).get("k2", {}).get("mean_bpb")
            if val is not None:
                xs.append(float(h.get("tokens", 0)) / 1e6)
                ys.append(float(val))
        if xs:
            ax.plot(xs, ys, marker=mk, linestyle=ls, color=color, lw=2.0, ms=5.5, label=label)
    ax.annotate(
        "Step 0 Δ = +0.06 mNat (p3)\nFinal: 0.70412 vs 0.70399\n(code & sci win!)",
        xy=(10.49, 0.70412),
        xytext=(0.35, 0.706),
        fontsize=6.9,
        color="#222222",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#F7F9FB", "ec": "#CCCCCC", "lw": 0.7},
        arrowprops={"arrowstyle": "->", "color": C_FULL, "lw": 0.85, "connectionstyle": "arc3,rad=0.08"},
    )
    ax.set_xlabel("Training Tokens Seen (M, 1.00 ep, Wave-2 Goldilocks+ICLM)")
    ax.set_ylabel("4-Domain Held-Out BPB (lower = better)")
    ax.set_ylim(0.692, 0.935)
    ax.set_title("A. 4-Domain CPT Convergence (262K Holdout)", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(fontsize=7.0, loc="upper right", frameon=True, framealpha=0.94)


def _plot_panel_b(ax: plt.Axes, arms: dict[str, Any], followups: dict[str, Any]) -> None:
    _style_ax(ax)
    base = arms.get("base_ctrl_10m")
    if base:
        bf = base["eval_final"]["by_pass"]["k3"]["inf_gflops_tok"]
        bb = base["eval_final"]["by_pass"]["k3"]["mean_bpb"]
        ax.scatter([bf], [bb], s=95, marker="X", color=C_BASE, zorder=8, label="Arm 0 Base (fixed R=3)")
        ax.annotate(f"Base R=3\n{bb:.4f}", (bf, bb), xytext=(10, -14), textcoords="offset points", fontsize=6.5, ha="left", color=C_BASE)

    full = arms.get("quartz_graft_full_10m")
    if full:
        ev = full.get("eval_k4_probe") or full["eval_final"]
        by_p = ev["by_pass"]
        p_keys = sorted(by_p.keys(), key=lambda z: int(z[1:]))
        px = [by_p[k]["inf_gflops_tok"] for k in p_keys]
        py = [by_p[k]["mean_bpb"] for k in p_keys]
        ax.plot(px[:3], py[:3], marker="o", color=C_FULL, lw=2.0, ms=6.2, label="Arm 1 Fixed Exit (k=1..3)")
        ax.plot(px[2:], py[2:], marker="^", ls="--", color=C_K4, lw=1.6, ms=6.0, label="Zero-Shot k=4 (60L)")
        for pk, x_v, y_v, off in zip(
            p_keys, px, py, [(6, 5), (6, 5), (-4, 12), (-10, 9)], strict=True
        ):
            ax.annotate(f"{pk}\n{y_v:.4f}", (x_v, y_v), xytext=off, textcoords="offset points", fontsize=6.4, color=C_K4 if pk == "k4" else C_FULL, ha="left" if off[0] > 0 else "right")

        oy = full["eval_final"]["mean_oracle_bpb"]
        ax.axhline(oy, color=C_FULL, ls=":", lw=1.3, alpha=0.85, label=f"Arm 1 ORACLE ({oy:.4f}, -58.6 mBPB)")

    # Overlay dense adaptive halting Pareto points (1a + 1a-dense, unique beta)
    pts: list[tuple[float, float, float, float]] = []
    seen_b: set[str] = set()
    for grp_name in ("halt_pareto_dense_10pt", "halt_pareto_frozen_trunk"):
        sw = followups.get(grp_name, {}).get("sweep", {})
        for bk, sv in sw.items():
            if bk in seen_b:
                continue
            seen_b.add(bk)
            dp = float(sv["mean_disc_passes"])
            if 1.05 < dp < 2.95:
                pts.append((float(sv["mean_disc_gflops_tok"]), float(sv["mean_disc_bpb"]), dp, float(bk)))
    if pts:
        pts.sort(key=lambda t: t[0])
        ax.plot(
            [p[0] for p in pts],
            [p[1] for p in pts],
            marker="*",
            color=C_ADAPT,
            lw=2.1,
            ms=9.5,
            mec="black",
            mew=0.45,
            zorder=9,
            label="Adaptive Halt Pareto (β=0.075..0.105)",
        )
        # Annotate winning β=0.075 point clearly below curve
        best_p = max(pts, key=lambda t: t[0])
        ax.annotate(
            f"β={best_p[3]:.3f} ({best_p[2]:.2f}p)\n{best_p[1]:.4f} BPB\n-20.2 mBPB vs k=2!",
            xy=(best_p[0], best_p[1]),
            xytext=(-52, -72),
            textcoords="offset points",
            fontsize=6.5,
            fontweight="bold",
            color=C_ADAPT,
            ha="center",
            bbox={"boxstyle": "round,pad=0.25", "fc": "#FFF8F3", "ec": C_ADAPT, "lw": 0.7},
            arrowprops={"arrowstyle": "->", "color": C_ADAPT, "lw": 0.9},
        )
        # Also mark β=0.105
        lo_p = min(pts, key=lambda t: t[0])
        ax.annotate(
            f"β={lo_p[3]:.3f}\n{lo_p[2]:.2f}p",
            xy=(lo_p[0], lo_p[1]),
            xytext=(-30, -24),
            textcoords="offset points",
            fontsize=6.2,
            color=C_ADAPT,
        )

    ax.set_xlabel("Inference Compute (GFLOPs / token)")
    ax.set_ylabel("4-Domain Held-Out BPB (lower = better)")
    ax.set_xlim(3.15, 7.55)
    ax.set_ylim(0.633, 0.796)
    ax.set_title("B. Anytime Exit & Adaptive Halting Pareto", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(fontsize=6.7, loc="upper right", frameon=True, framealpha=0.94)


def _plot_panel_c(ax: plt.Axes, followups: dict[str, Any]) -> None:
    _style_ax(ax)
    sw = followups.get("halt_pareto_dense_10pt", {}).get("sweep", {})
    sv = sw.get("0.075") or followups.get("halt_pareto_frozen_trunk", {}).get("sweep", {}).get("0.090")
    if not sv:
        ax.text(0.5, 0.5, "No adaptive halting data", ha="center", va="center")
        return
    labels = ["Q1\n(easy)", "Q2", "Q3", "Q4\n(hard)", "code", "web", "math", "science"]
    q_disc = sv["quartiles_by_pass1_nll"]["disc_passes"]
    q_exp = sv["quartiles_by_pass1_nll"]["exp_passes"]
    by_d = sv["by_domain"]

    disc_vals = [
        q_disc["Q1"], q_disc["Q2"], q_disc["Q3"], q_disc["Q4"],
        by_d["code"]["disc_passes"], by_d["web"]["disc_passes"], by_d["math"]["disc_passes"], by_d["science"]["disc_passes"],
    ]
    exp_vals = [
        q_exp["Q1"], q_exp["Q2"], q_exp["Q3"], q_exp["Q4"],
        by_d["code"]["exp_passes"], by_d["web"]["exp_passes"], by_d["math"]["exp_passes"], by_d["science"]["exp_passes"],
    ]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, disc_vals, w, color=C_FULL, edgecolor="white", lw=0.6, label="Discrete exit passes")
    b2 = ax.bar(x + w / 2, exp_vals, w, color=C_SEL, edgecolor="white", lw=0.6, label="Expected passes E[k]")
    ax.axvline(3.5, color="#888888", ls="--", lw=1.0)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.04, f"{h:.2f}", ha="center", va="bottom", fontsize=6.0, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylim(0.0, 3.38)
    ax.text(
        0.02,
        0.95,
        f"β={sv['beta_tick']:.3f} | mean={sv['mean_disc_passes']:.2f}p | Q4-Q1(c1)={q_disc['Q4_minus_Q1']:+.3f} (c3={sv['quartiles_by_final_nll']['disc_passes']['Q4_minus_Q1']:+.3f})",
        transform=ax.transAxes,
        fontsize=6.9,
        fontweight="bold",
        va="top",
        color=C_ADAPT,
        bbox={"boxstyle": "round,pad=0.22", "fc": "#FFF8F3", "ec": "#E5C2A8", "lw": 0.6},
    )
    ax.set_ylabel("Mean Core Passes Executed")
    ax.set_title("C. Adaptive Depth: Quartiles (by c1) & Domains", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(fontsize=6.9, loc="upper right", frameon=True, framealpha=0.94, bbox_to_anchor=(0.99, 0.87))


def _plot_panel_d(ax_top: plt.Axes, ax_bot: plt.Axes, arms: dict[str, Any], knockout: dict[str, Any]) -> None:
    _style_ax(ax_top)
    bar_labels: list[str] = []
    ratios: list[float] = []
    colors: list[str] = []
    for key, nm, col in [
        ("base_ctrl_10m", "Base R=3\n(1312s)", C_BASE),
        ("quartz_graft_full_10m", "Quartz Full\n(1736s)", C_FULL),
    ]:
        tm = arms.get(key, {}).get("timing_bf16_bf16", {})
        if tm.get("anchor_bwd_over_fwd"):
            bar_labels.append(nm)
            ratios.append(float(tm["anchor_bwd_over_fwd"]))
            colors.append(col)
    sel_tm = arms.get("quartz_graft_selbwd_10m", {}).get("timing_bf16_bf16", {})
    if sel_tm.get("sel_bwd_over_fwd"):
        bar_labels.append("SelBwd 3/4\n(2.6x bwd)")
        ratios.append(float(sel_tm["sel_bwd_over_fwd"]))
        colors.append(C_SEL)
    if sel_tm.get("weighted_bwd_over_fwd"):
        bar_labels.append("SelBwd wtd\n(1113s)")
        ratios.append(float(sel_tm["weighted_bwd_over_fwd"]))
        colors.append(C_ISOWC)

    xb = np.arange(len(bar_labels))
    bars = ax_top.bar(xb, ratios, width=0.58, color=colors, edgecolor="white", lw=0.6)
    ax_top.axhline(1.0, color="#B22222", ls="--", lw=1.2, label="1.00x BF16 wall")
    for bar in bars:
        h = bar.get_height()
        ax_top.text(bar.get_x() + bar.get_width() / 2.0, h + 0.06, f"{h:.2f}x", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax_top.set_xticks(xb)
    ax_top.set_xticklabels(bar_labels, fontsize=7.2)
    ax_top.set_ylim(0.0, max(ratios or [3.2]) + 0.65)
    ax_top.set_ylabel("bwd / fwd")
    ax_top.set_title("D. Strict BF16/BF16 bwd/fwd & Component Knockout", fontsize=10.5, fontweight="bold", pad=8)
    ax_top.legend(fontsize=6.6, loc="upper right", frameon=True)

    _style_ax(ax_bot)
    ko_order = [
        ("no_crystal_film", "Crystal-FiLM (4/4)"),
        ("no_echo_binder", "EchoBinder (4/4)"),
        ("no_ode_gate", "ODE Gate"),
        ("no_engram_pre", "Engram-PRE (2e-4)"),
        ("no_episodic_tape", "Episodic Tape"),
    ]
    ko_labels = [lbl for k, lbl in ko_order if k in knockout]
    ko_mnat = [float(knockout[k]["delta_pass3_nll"]) * 1000.0 for k, _ in ko_order if k in knockout]
    if ko_labels:
        yk = np.arange(len(ko_labels))
        ax_bot.barh(yk, ko_mnat, color=C_ADAPT, height=0.62, edgecolor="white", lw=0.6)
        ax_bot.axvline(0.0, color="#333333", lw=0.9)
        span = max(max(abs(v) for v in ko_mnat), 0.5)
        for yi, v in zip(yk, ko_mnat, strict=True):
            ax_bot.text(v + span * 0.03, yi, f"{v:+.2f} mNat", va="center", ha="left", fontsize=6.7, fontweight="bold")
        ax_bot.set_xlim(0.0, max(ko_mnat) + span * 0.36)
        ax_bot.set_yticks(yk)
        ax_bot.set_yticklabels(ko_labels, fontsize=7.3)
        ax_bot.invert_yaxis()
    ax_bot.set_xlabel("Knockout ΔNLL on Pass 3 (mNat; + = component helps)")


def main() -> None:
    if not RESULTS_PATH.exists():
        raise FileNotFoundError(f"Missing {RESULTS_PATH}")
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    arms = data.get("arms", {})
    knockout = data.get("knockout", {})
    followups = data.get("followups", {})

    fig = plt.figure(figsize=(13.6, 8.8), dpi=180, facecolor="white")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.26, left=0.065, right=0.975, top=0.885, bottom=0.075)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    gs_d = gs[1, 1].subgridspec(2, 1, height_ratios=[1.0, 1.05], hspace=0.46)
    ax_d_top = fig.add_subplot(gs_d[0])
    ax_d_bot = fig.add_subplot(gs_d[1])

    _plot_panel_a(ax_a, arms)
    _plot_panel_b(ax_b, arms, followups)
    _plot_panel_c(ax_c, followups)
    _plot_panel_d(ax_d_top, ax_d_bot, arms, knockout)

    fig.suptitle(
        "EXP-0136: Zero-Shock Project Quartz Graft on Inkling-2-3.6B-Base (Pure BF16/BF16, H200 NVL)",
        fontsize=12.6,
        fontweight="bold",
        y=0.955,
    )
    fig.text(
        0.5,
        0.922,
        "3.640B -> 3.658B (+18.14M Quartz) | Wave-2 Goldilocks+ICLM (10.49M train / 262K val) | Step-0 Δ=+0.06 mNat | Frozen Tape Skew=0.00e0",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )
    fig.savefig(OUT_PNG, dpi=180, facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
