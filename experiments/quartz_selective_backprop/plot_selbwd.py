#!/usr/bin/env python3
"""Generate 4-panel EXP-0131 Quartz True Same-Precision Selective Backprop dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS_PATH = HERE / "results.json"
OUT_PNG = HERE / "quartz_selbwd_pareto.png"

# Colorblind-safe Okabe-Ito palette
C_BASE = "#4D4D4D"
C_FP8 = "#0072B2"
C_BF16 = "#E69F00"
C_FG = "#009E73"
C_SKEP = "#D55E00"
C_ACC = "#CC79A7"
C_GRID = "#D9D9D9"


def _find_profile(profiles: list[dict], label: str) -> dict:
    for p in profiles:
        if p.get("label") == label:
            return p
    raise KeyError(f"Missing profile: {label}")


def _find_run(rows: list[dict], name: str) -> dict:
    for r in rows:
        if r.get("name") == name:
            return r
    raise KeyError(f"Missing run: {name}")


def _panel_a_same_prec(ax: plt.Axes, profiles: list[dict]) -> None:
    specs = [
        ("Full-BPTT\n(K=8)", "hero_fp8_g1_baseline", "hero_bf16_g1_baseline", "fg_fp8_g1_baseline"),
        ("S1 k=3 Head\n{0,1,2}", "hero_fp8_g1_s1_k3_head", "hero_bf16_g1_s1_k3_head", "fg_fp8_g1_s1_k3_head"),
        ("S1 k=2 Tail\n+Bridge", "hero_fp8_g1_S1_k2_br", "hero_bf16_g1_S1_k2_br", "fg_fp8_g1_S1_k2_br"),
        ("S2 RR\n(unbiased)", "hero_fp8_g1_S2_rr_k1_p15", "hero_bf16_g1_S2_rr_k1_p15", "fg_fp8_g1_S2_rr_k1_p15"),
        ("S1 k=2 Lanc\n{0,2}", "hero_fp8_g1_s1_k2_lanc", "hero_bf16_g1_s1_k2_lanc", "fg_fp8_g1_s1_k2_lanc"),
        ("S5 k=3+p25\n(stacked)", "hero_fp8_g1_S5_k3_tail_p25", "hero_bf16_g1_S5_k3_p25", "fg_fp8_g1_S5_k3_p25"),
    ]
    x = np.arange(len(specs))
    w = 0.26

    fp8_vals = [_find_profile(profiles, s[1])["bwd_over_fwd"] for s in specs]
    bf16_vals = [_find_profile(profiles, s[2])["bwd_over_fwd"] for s in specs]
    fg_vals = [_find_profile(profiles, s[3])["bwd_over_fwd"] for s in specs]

    b1 = ax.bar(x - w, fp8_vals, w, color=C_FP8, label="Hero 6.61M FP8/FP8", edgecolor="white", lw=0.6)
    b2 = ax.bar(x, bf16_vals, w, color=C_BF16, label="Hero 6.61M BF16/BF16", edgecolor="white", lw=0.6)
    b3 = ax.bar(x + w, fg_vals, w, color=C_FG, label="FG 19.96M FP8/FP8", edgecolor="white", lw=0.6)

    ax.axhline(1.0, color="#B22222", ls="--", lw=1.4, zorder=4)
    ax.text(len(specs) - 0.48, 1.035, "1.00\u00d7 same-precision wall", color="#B22222", fontsize=8, ha="right", fontweight="bold")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.03,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.0,
                rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in specs], fontsize=7.5)
    ax.set_ylabel("bwd_ms / fwd_ms (identical fwd & bwd prec)")
    ax.set_ylim(0.0, 2.80)
    ax.grid(axis="y", color=C_GRID, lw=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    ax.set_title("A. True Same-Precision bwd/fwd Ratio (CUDA Graph ON)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.2, loc="upper right", frameon=True, framealpha=0.9)


def _panel_b_pareto(ax: plt.Axes, data: dict) -> None:
    h52 = data["confirm_hero_52m"]
    hiso = data["confirm_hero_iso"]
    fg52 = data["confirm_fg_52m"]
    skep = data["skeptic_kmax_controls"]

    hero_1ep = [
        ("Full K=8", _find_run(h52, "hero_base_none_52m"), (4, -12)),
        ("S4 pop1e-3", _find_run(h52, "hero_s4_eps1e3_52m"), (-22, 8)),
        ("S5 k5+pop", _find_run(h52, "hero_s5_k5_head_pop1e2_52m"), (-8, 8)),
        ("S1 k4 Head", _find_run(h52, "hero_s1_k4_head_raw_52m"), (-22, 8)),
        ("S1 k3 Head", _find_run(h52, "hero_s1_k3_head_ren_52m"), (-22, 8)),
        ("S1 k2 Lanc", _find_run(h52, "hero_s1_k2_lanc_ren_52m"), (-26, 7)),
    ]
    hero_iso = [
        ("S5 k5+pop\n(1.25ep)", _find_run(hiso, "hero_s5_k5_pop1e2_isoWC"), (-10, -21)),
        ("S1 k4\n(1.51ep)", _find_run(hiso, "hero_s1_k4_head_isoWC"), (-14, 8)),
        ("S1 k3\n(1.77ep)", _find_run(hiso, "hero_s1_k3_head_isoWC"), (6, 4)),
    ]
    fg_pts = [
        ("FG Full K=8", _find_run(fg52, "fg_base_none_52m"), (-12, -14)),
        ("FG S5 k5+pop", _find_run(fg52, "fg_s5_k5_pop1e2_52m"), (-22, 8)),
        ("FG S1 k4 (isoWC)", _find_run(fg52, "fg_s1_k4_head_isoWC"), (-34, -14)),
        ("FG S1 k3 (isoWC)", _find_run(fg52, "fg_s1_k3_head_isoWC"), (6, -4)),
    ]
    sk_pts = [
        ("K=5 Full\n(1.00ep)", _find_run(skep, "hero_kmax5_full_52m"), (6, -15)),
        ("K=5 Full\n(isoWC)", _find_run(skep, "hero_kmax5_full_isoWC"), (6, -8)),
        ("K=4 Full\n(1.00ep)", _find_run(skep, "hero_kmax4_full_52m"), (-28, 7)),
        ("K=4 Full\n(isoWC)", _find_run(skep, "hero_kmax4_full_isoWC"), (-48, -14)),
    ]

    for lbl, r, off in hero_1ep:
        x, y = r["tok_s"] / 1000.0, r["final_val"]["val_bpb_disc"]
        ax.scatter(x, y, s=55, color=C_FP8, marker="o", zorder=4, edgecolors="white", lw=0.6)
        ax.annotate(lbl, (x, y), xytext=off, textcoords="offset points", fontsize=6.6, color="#1a4e73")

    for lbl, r, off in hero_iso:
        x, y = r["tok_s"] / 1000.0, r["final_val"]["val_bpb_disc"]
        ax.scatter(x, y, s=68, color=C_FP8, marker="*", zorder=5, edgecolors="#0b2f47", lw=0.4)
        ax.annotate(lbl, (x, y), xytext=off, textcoords="offset points", fontsize=6.3, color="#0b2f47")

    for lbl, r, off in fg_pts:
        x, y = r["tok_s"] / 1000.0, r["final_val"]["val_bpb_disc"]
        ax.scatter(x, y, s=58, color=C_FG, marker="s", zorder=4, edgecolors="white", lw=0.6)
        ax.annotate(lbl, (x, y), xytext=off, textcoords="offset points", fontsize=6.5, color="#005a42")

    for lbl, r, off in sk_pts:
        x, y = r["tok_s"] / 1000.0, r["final_val"]["val_bpb_disc"]
        ax.scatter(x, y, s=58, color=C_SKEP, marker="^", zorder=5, edgecolors="white", lw=0.6)
        ax.annotate(lbl, (x, y), xytext=off, textcoords="offset points", fontsize=6.4, color="#8c3b00")

    ax.axhline(0.6694, color=C_BASE, ls=":", lw=1.2)
    ax.text(846, 0.6662, "Std 6L 6.62M (0.6694)", fontsize=6.6, color=C_BASE, ha="right")

    # Legend proxies
    ax.scatter([], [], s=48, color=C_FP8, marker="o", label="Hero 6.61M (1.00ep)")
    ax.scatter([], [], s=62, color=C_FP8, marker="*", label="Hero 6.61M (isoWC ~132s)")
    ax.scatter([], [], s=48, color=C_FG, marker="s", label="FG 19.96M (1.00ep & isoWC)")
    ax.scatter([], [], s=48, color=C_SKEP, marker="^", label="Skeptic K_max={4,5} Full-BPTT")

    ax.set_xlabel("RTX 5070 Throughput (k tok/s, FP8/FP8, graph=1)")
    ax.set_ylabel("Held-Out val_bpb_disc (1.049M tok, lower is better)")
    ax.set_xlim(315, 855)
    ax.set_ylim(0.620, 0.716)
    ax.grid(color=C_GRID, lw=0.6, alpha=0.8)
    ax.set_title("B. TinyStories 52.43M Pareto (1.00ep, Iso-WC & Skeptic Controls)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=6.8, loc="upper left", frameon=True, framealpha=0.92)


def _panel_c_iso_curves(ax: plt.Axes, data: dict) -> None:
    h52 = data["confirm_hero_52m"]
    hiso = data["confirm_hero_iso"]
    skep = data["skeptic_kmax_controls"]

    curves = [
        ("K=8 Full-BPTT (1.00ep)", _find_run(h52, "hero_base_none_52m"), C_BASE, "-", "o"),
        ("S5 k5+pop1e-2 (isoWC)", _find_run(hiso, "hero_s5_k5_pop1e2_isoWC"), C_FG, "-", "s"),
        ("S1 k4 Head (isoF)", _find_run(hiso, "hero_s1_k4_head_isoF"), C_ACC, "--", "D"),
        ("S1 k3 Head (isoF, b/f=0.86\u00d7)", _find_run(hiso, "hero_s1_k3_head_isoF"), C_FP8, "-", "^"),
        ("K=4 Full-BPTT (isoWC, b/f=2.19\u00d7)", _find_run(skep, "hero_kmax4_full_isoWC"), C_SKEP, "-.", "v"),
    ]
    for lbl, r, col, ls, mk in curves:
        ms = r["ms_per_step"] / 1000.0
        xs = [v["step"] * ms for v in r["val_curve"]]
        ys = [v["val_bpb_disc"] for v in r["val_curve"]]
        ax.plot(xs, ys, color=col, ls=ls, marker=mk, markersize=4.5, lw=1.7, label=lbl)

    ax.axhline(0.6694, color=C_BASE, ls=":", lw=1.0, alpha=0.8)
    ax.set_xlabel("Cumulative Training Wallclock (s, excl. evals)")
    ax.set_ylabel("Held-Out val_bpb_disc (1.049M tok)")
    ax.set_xlim(18, 160)
    ax.set_ylim(0.625, 0.785)
    ax.grid(color=C_GRID, lw=0.6, alpha=0.8)
    ax.set_title("C. Hero 6.61M Convergence vs. Wallclock (FP8/FP8)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=6.9, loc="upper right", frameon=True, framealpha=0.92)


def _panel_d_ablations(ax: plt.Axes, data: dict) -> None:
    s1 = data["screen_hero_800"]
    s2 = data["screen_hero_v2_800"]
    items = [
        ("Echo only (no Tape Bridge)", _find_run(s1, "s1_k2_tail_notape"), "#C44E52"),
        ("Phantom k=2 (no Bridge)", _find_run(s1, "s1_k2_tail_phantom"), "#C44E52"),
        ("Tape only (no Echo Bridge)", _find_run(s1, "s1_k2_tail_noecho"), "#DD8452"),
        ("S1 k=2 Tail {6,7}+Bridge", _find_run(s1, "s1_k2_tail_br"), C_BF16),
        ("S1 k=2 Tail (alpha=0.5)", _find_run(s1, "s1_k2_tail_a05"), C_BF16),
        ("S2 2-Bucket k=3 (unbiased)", _find_run(s1, "s2_2bkt_k3"), C_ACC),
        ("S1 k=2 Center {4,5}+Bridge", _find_run(s1, "s1_k2_center_br"), C_BF16),
        ("S1 k=3 Anchor {2,5,7}+Bridge", _find_run(s1, "s1_k3_anchor_br"), C_BF16),
        ("S3 p=0.50 strat_HT (k>=3)", _find_run(s1, "s3_p50_ht"), C_ACC),
        ("S1 k=3 LiveAnc {0,2,4}", _find_run(s2, "s1_k3_lanc_raw"), C_FP8),
        ("S3 p=0.50 topk (k>=3)", _find_run(s2, "s3_p50_topk_fix"), C_FP8),
        ("S1 k=3 Head {0,1,2}+ren", _find_run(s2, "s1_k3_head_ren"), C_FP8),
        ("S1 k=4 Head {0..3}", _find_run(s2, "s1_k4_head_raw"), C_FP8),
        ("S4 Pop-Mask (ε=1e-3)", _find_run(s2, "s4_eps1e3_fix"), C_FG),
        ("Full-BPTT Baseline (K=8)", _find_run(s1, "base_none"), C_BASE),
        ("S5 k=5 Head+Pop (ε=1e-2)", _find_run(s2, "s5_k5_head_pop1e2"), C_FG),
    ]
    y = np.arange(len(items))
    vals = [it[1]["final_val"]["val_bpb_disc"] for it in items]
    cols = [it[2] for it in items]

    bars = ax.barh(y, vals, color=cols, edgecolor="white", lw=0.5, height=0.72)
    ax.axvline(0.8007, color=C_BASE, ls="--", lw=1.0, alpha=0.8)
    for bar, v in zip(bars, vals, strict=True):
        ax.text(v + 0.012, bar.get_y() + bar.get_height() / 2.0, f"{v:.4f}", va="center", fontsize=6.4)

    ax.set_yticks(y)
    ax.set_yticklabels([it[0] for it in items], fontsize=6.9)
    ax.set_xlabel("val_bpb_disc @ 800 steps (13.11M tok, lower is better)")
    ax.set_xlim(0.70, 1.56)
    ax.grid(axis="x", color=C_GRID, lw=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    ax.set_title("D. Bridge & Tick-Window Ablation (Hero 6.61M Screen)", fontsize=10, fontweight="bold")


def main() -> None:
    with open(RESULTS_PATH, encoding="utf-8") as f:
        data = json.load(f)

    plt.rcParams.update({
        "font.size": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
    })
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.6))
    fig.suptitle(
        "EXP-0131: Project Quartz True Same-Precision Selective Backprop (RTX 5070 sm_120a, TinyStories 52.43M)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )

    _panel_a_same_prec(axes[0, 0], data["profiles"])
    _panel_b_pareto(axes[0, 1], data)
    _panel_c_iso_curves(axes[1, 0], data)
    _panel_d_ablations(axes[1, 1], data)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.962), h_pad=2.4, w_pad=2.0)
    fig.savefig(OUT_PNG, dpi=180, bbox_inches="tight")
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
