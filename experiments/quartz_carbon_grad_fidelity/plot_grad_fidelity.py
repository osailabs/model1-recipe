"""Generate the 4-panel EXP-0138 gradient-fidelity & Pareto dashboard for Project Quartz v0.8 on Blackhole p150a."""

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
    for _ in range(60):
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
            "font.size": 9.0,
            "axes.titlesize": 10.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.1,
            "legend.fontsize": 7.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )

    fig = plt.figure(figsize=(17.6, 11.6), dpi=175)
    fig.patch.set_facecolor("white")
    gs_main = fig.add_gridspec(2, 2, hspace=0.31, wspace=0.22, left=0.112, right=0.980, top=0.922, bottom=0.075)

    # =========================================================================
    # Panel A: Per-Parameter-Family Gradient Fidelity cos(g_s, g_f) Before vs After
    # =========================================================================
    ax_a = fig.add_subplot(gs_main[0, 0])
    pa = data["dashboard"]["panel_a_grad_fidelity"]
    fams = pa["families"]
    y = np.arange(len(fams))
    h = 0.25

    term3_vals = pa["term3_orig_cycle_cos"]
    base_vals = pa["exp0135_triad085_hm1_cycle_cos"]
    after_vals = pa["exp0138_fidelity_bm18_cycle_cos"]

    ax_a.barh(
        y + h,
        term3_vals,
        height=h,
        color="#94a3b8",
        edgecolor="#475569",
        label="Unbridged term3 (causal_mass=0)",
    )
    ax_a.barh(
        y,
        base_vals,
        height=h,
        color="#56B4E9",
        edgecolor="#08306B",
        label="EXP-0135 CarbonJFB 0x85 (hm=1, bm=1.0)",
    )
    b_after = ax_a.barh(
        y - h,
        after_vals,
        height=h,
        color="#009E73",
        edgecolor="#00441B",
        label="EXP-0138 CarbonJFB-Fidelity (hm=0, bm=1.8, causal=1)",
    )
    ax_a.axvline(0.85, color="#D55E00", linestyle="--", linewidth=1.2, label="0.85 High-Fidelity Reference")

    for i, bar in enumerate(b_after):
        vw = bar.get_width()
        delta = vw - base_vals[i]
        nr = pa["exp0138_norm_ratio"][i]
        lbl = f"{vw:.3f} ({delta:+.2f}, ||gs||/||gf||={nr:.2f})"
        ax_a.text(
            vw + 0.012,
            bar.get_y() + bar.get_height() / 2.0 - 0.02,
            lbl,
            va="center",
            ha="left",
            fontsize=6.6,
            color="#00441B",
            fontweight="bold",
        )

    ax_a.set_yticks(y)
    ax_a.set_yticklabels(fams)
    ax_a.set_ylim(-0.65, len(fams) + 1.55)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0.0, 1.48)
    ax_a.set_xlabel("Matched Trajectory-Mean Cycle Cosine cos(g_s, g_f) (Steps 1, 800, 2400, 3200)")
    ax_a.set_title("A. Forensic 10-Family Gradient Fidelity cos(g_s, g_f) & Norm Equalization")
    ax_a.legend(loc="lower right", ncol=2, fontsize=7.0, framealpha=0.96)

    # =========================================================================
    # Panel B: Fixed-Accounting Same-Precision bwd/fwd (ms & FLOPs) + train/infer Ratio
    # =========================================================================
    ax_b = fig.add_subplot(gs_main[0, 1])
    pb = data["dashboard"]["panel_b_fixed_accounting"]
    cfgs = [c["label"] for c in pb["configs"]]
    bf_ms = [c["bwd_over_fwd_ms"] for c in pb["configs"]]
    bf_fl_tr = [c["bwd_over_fwd_flops_train"] for c in pb["configs"]]
    bf_fl_pr = [c["bwd_over_fwd_flops_profile"] for c in pb["configs"]]
    ti_tr = [c["train_over_infer_flops_train"] for c in pb["configs"]]

    xb = np.arange(len(cfgs))
    wb = 0.20
    bars_ms = ax_b.bar(xb - 1.5 * wb, bf_ms, width=wb, color="#0072B2", edgecolor="#08306B", label="bwd_ms / fwd_ms (zg excl.)")
    bars_ft = ax_b.bar(xb - 0.5 * wb, bf_fl_tr, width=wb, color="#009E73", edgecolor="#00441B", label="bwd/fwd FLOPs (train save_dl=1)")
    bars_fp = ax_b.bar(xb + 0.5 * wb, bf_fl_pr, width=wb, color="#56B4E9", edgecolor="#08519c", label="bwd/fwd FLOPs (profile recompute)")
    bars_ti = ax_b.bar(xb + 1.5 * wb, ti_tr, width=wb, color="#E69F00", edgecolor="#7F3B08", label="train / adapt_infer FLOPs")

    ax_b.axhline(1.0, color="#D55E00", linestyle="--", linewidth=1.4, label="1.00x Sub-Forward Backward Gate")
    ax_b.axhline(2.5, color="#9333ea", linestyle=":", linewidth=1.25, label="2.50x Train/Infer Target Gate")

    for bset, col in (
        (bars_ms, "#08306B"),
        (bars_ft, "#00441B"),
        (bars_fp, "#08519c"),
        (bars_ti, "#7F3B08"),
    ):
        for bar in bset:
            vh = bar.get_height()
            y_lbl = vh + 0.06
            if 0.86 <= vh <= 1.01:
                y_lbl = 1.05
            elif 2.15 <= vh <= 2.48:
                y_lbl = 2.55
            ax_b.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_lbl,
                f"{vh:.2f}x",
                ha="center",
                va="bottom",
                fontsize=6.2,
                rotation=90,
                color=col,
                fontweight="bold" if vh < 1.0 else "normal",
            )

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(cfgs, rotation=11, ha="right")
    ax_b.set_ylabel("Exact Fixed-Accounting Ratio (x)")
    ax_b.set_ylim(0.0, max(max(ti_tr), max(bf_fl_pr)) * 1.24)
    ax_b.set_title("B. Fixed-Accounting bwd/fwd (ms, Train FLOPs, Profile FLOPs) & Train/Infer Ratio")
    ax_b.legend(loc="upper right", ncol=2, framealpha=0.94)

    # =========================================================================
    # Panel C: TinyStories-50M (8.110M Hero) Iso-Wallclock & 1.00ep Pareto Frontier
    # =========================================================================
    ax_c = fig.add_subplot(gs_main[1, 0])
    pc = data["dashboard"]["panel_c_tinystories_pareto"]
    pts = pc["points"]

    ax_c.axvspan(475.0, 495.0, color="#fef3c7", alpha=0.50, label="Iso-Wallclock Target Window (~485s)")

    if pc.get("frontier_xy"):
        fx = [pt[0] for pt in pc["frontier_xy"]]
        fy = [pt[1] for pt in pc["frontier_xy"]]
        ax_c.plot(fx, fy, "-", color="#009E73", linewidth=1.9, alpha=0.82, label="EXP-0138 Selective-Bwd Frontier")

    for p in pts:
        ax_c.scatter(
            p["wallclock_s"],
            p["val_bpb"],
            s=p.get("size", 82),
            color=p["color"],
            marker=p.get("marker", "o"),
            edgecolors="#0f172a",
            linewidths=1.0,
            zorder=4,
        )

    left_pts = sorted([p for p in pts if p["wallclock_s"] < 420.0], key=lambda d: d["val_bpb"])
    right_pts = sorted([p for p in pts if p["wallclock_s"] >= 420.0], key=lambda d: d["val_bpb"])

    pbs = [p["val_bpb"] for p in pts]
    y_span = max(max(pbs) - min(pbs), 0.025)
    min_gap = max(0.0034, y_span * 0.095)

    for grp, x_anchor, ha_align in (
        (left_pts, 326.0, "right"),
        (right_pts, 536.0, "left"),
    ):
        if not grp:
            continue
        raw_ys = [p["val_bpb"] for p in grp]
        adj_ys = spread_y(raw_ys, min_gap)
        for p, ty in zip(grp, adj_ys, strict=True):
            ax_c.annotate(
                p["label"],
                xy=(p["wallclock_s"], p["val_bpb"]),
                xytext=(x_anchor, ty),
                textcoords="data",
                ha=ha_align,
                va="center",
                fontsize=6.6,
                fontweight="bold" if p.get("highlight") else "normal",
                color="#0f172a",
                arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.75, "shrinkA": 2, "shrinkB": 4},
            )

    ax_c.set_xlabel("Steady-State Training Wallclock on Blackhole p150a (seconds, trace=1)")
    ax_c.set_ylabel("Held-Out Validation Discrete-Pop Exact BPB (1,048,575 tokens)")
    ax_c.set_title("C. TinyStories-50M (8.110M Hero) 1.00ep & Iso-Wallclock (~485s) Pareto")
    ax_c.set_xlim(-40.0, 940.0)
    ax_c.set_xticks([100, 200, 300, 400, 500, 600, 700, 800])
    ax_c.set_ylim(min(pbs) - 0.006, max(pbs) + 0.008)
    ax_c.legend(loc="lower left", framealpha=0.94)

    # =========================================================================
    # Panel D: Split Sub-Panels — (Left) D=1024 90.230M Sustained Convergence & (Right) stem4dom V=32k Iso-WC
    # =========================================================================
    gs_d = gs_main[1, 1].subgridspec(1, 2, wspace=0.31)
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    ax_d2 = fig.add_subplot(gs_d[0, 1])

    pd_data = data["dashboard"]["panel_d_scaling_and_stem"]

    # Sub-panel D1: D=1024 (90.230M) Sustained Convergence vs Wallclock
    for curve in pd_data["d1024_curves"]:
        ax_d1.plot(
            curve["wallclock_s"],
            curve["val_bpb"],
            marker=curve.get("marker", "o"),
            linestyle=curve.get("ls", "-"),
            linewidth=2.1 if curve.get("highlight") else 1.6,
            color=curve["color"],
            label=curve["label"],
        )
    finals = pd_data["d1024_final_points"]
    f_sorted = sorted(finals, key=lambda r: r["val_bpb"])
    f_ys = spread_y([r["val_bpb"] for r in f_sorted], 0.016)
    for r, ty in zip(f_sorted, f_ys, strict=True):
        ax_d1.scatter(r["wallclock_s"], r["val_bpb"], s=85, color=r["color"], edgecolors="#0f172a", zorder=5)
        ax_d1.annotate(
            f"{r['short']}: {r['val_bpb']:.4f}",
            xy=(r["wallclock_s"], r["val_bpb"]),
            xytext=(r["wallclock_s"] - 10.0, ty),
            ha="right",
            va="center",
            fontsize=6.7,
            fontweight="bold" if r.get("highlight") else "normal",
            bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": r["color"], "alpha": 0.9},
        )
    ax_d1.set_xlabel("Wallclock on p150a (s, D=1024 B=32)")
    ax_d1.set_ylabel("TinyStories Held-Out Val BPB")
    ax_d1.set_title("D1. D=1024 (90.23M) Convergence")
    ax_d1.legend(loc="upper right", fontsize=6.7, framealpha=0.94)

    # Sub-panel D2: stem4dom V=32,000 4-Domain Iso-Wallclock (~936.6s) Rematch
    doms = ["code", "math", "science", "web", "MACRO"]
    xd = np.arange(len(doms))
    wd = 0.25
    k4_stem = pd_data["stem_k4_full_isoWC"]
    e135_stem = pd_data["stem_exp0135_isoWC"]
    e138_stem = pd_data["stem_exp0138_skiplm2_isoWC"]

    ax_d2.bar(xd - wd, e135_stem, width=wd, color="#94a3b8", edgecolor="#475569", label="EXP-0135 K=8 Iso-WC (6 LM)")
    b_k4 = ax_d2.bar(xd, k4_stem, width=wd, color="#E69F00", edgecolor="#7F3B08", label="K=4 Full Iso-WC (936.6s)")
    b_138 = ax_d2.bar(xd + wd, e138_stem, width=wd, color="#009E73", edgecolor="#00441B", label="EXP-0138 K=8 SkipLM-2 Iso-WC")

    for i in range(len(doms)):
        diff_mbpb = (e138_stem[i] - k4_stem[i]) * 1000.0
        ax_d2.text(
            b_138[i].get_x() + b_138[i].get_width() / 2.0,
            e138_stem[i] + 0.014,
            f"{e138_stem[i]:.3f}\n({diff_mbpb:+.0f}m)",
            ha="center",
            va="bottom",
            fontsize=6.1,
            color="#00441B",
            fontweight="bold",
        )
        ax_d2.text(
            b_k4[i].get_x() + b_k4[i].get_width() / 2.0,
            k4_stem[i] + 0.014,
            f"{k4_stem[i]:.3f}",
            ha="center",
            va="bottom",
            fontsize=5.9,
            color="#7F3B08",
        )

    ax_d2.set_xticks(xd)
    ax_d2.set_xticklabels(doms)
    ymin_s = min(min(e138_stem), min(k4_stem)) - 0.10
    ymax_s = max(max(e135_stem), max(k4_stem)) + 0.16
    ax_d2.set_ylim(max(1.15, ymin_s), ymax_s)
    ax_d2.set_ylabel("Held-Out Domain BPB (V=32,000)")
    ax_d2.set_title("D2. STEM V=32k Iso-WC (~937s)")
    ax_d2.legend(loc="upper left", fontsize=6.5, framealpha=0.94)

    fig.suptitle(
        "EXP-0138: Project Quartz v0.8 on Blackhole p150a — Forensic Gradient Fidelity, Fixed Accounting (<1.0x Bwd) & SkipLM Scaling",
        fontsize=12.6,
        fontweight="bold",
        y=0.972,
    )
    out = root / "quartz_carbon_grad_fidelity_pareto.png"
    fig.savefig(out, dpi=175)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
