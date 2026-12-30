#!/usr/bin/env python3
"""Generate 4-panel EXP-0133 Blackhole p150a Dual-Budget Quartz v0.8 dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS_PATH = HERE / "results.json"
OUT_PNG = HERE / "quartz_p150a_dual_budget_pareto.png"

# Colorblind-safe Okabe-Ito palette
C_BASE = "#4D4D4D"
C_BFP8 = "#0072B2"
C_BF16 = "#E69F00"
C_DB = "#009E73"
C_SKEP = "#D55E00"
C_ACC = "#CC79A7"
C_GRID = "#D9D9D9"


def _find_profile(rows: list[dict], name: str, prec_substr: str) -> dict | None:
    for r in rows:
        if r.get("name") == name and prec_substr in r.get("data", {}).get("precision", ""):
            return r["data"]
    return None


def _find_run(runs: list[dict], name: str) -> dict | None:
    for r in runs:
        if r.get("name") == name:
            return r
    return None


def _panel_a_same_prec(ax: plt.Axes, init_rows: list[dict], post_rows: list[dict]) -> None:
    # Prefer post-patch DBB entries when present
    def get_p(nm: str, prec: str) -> dict | None:
        if nm.startswith("dbb_"):
            p = _find_profile([r for r in post_rows if r.get("state") == "init_postpatch"], nm, prec)
            if p is not None:
                return p
        return _find_profile(init_rows, nm, prec)

    specs = [
        ("K=8 Full\n(none)", "k8_none"),
        ("S1 k=3\nHead", "s1_k3_head"),
        ("S1 k=4\nHead", "s1_k4_head"),
        ("S1 k=5\nHead", "s1_k5_head"),
        ("S5 k=5\n+Pop", "s5_k5_pop1e2"),
        ("DB-A\nanc=4", "dba_anc4"),
        ("DB-B\ndCE=0.50", "dbb_dce50_anc4"),
    ]
    x = np.arange(len(specs))
    w = 0.36
    bfp8_vals = [(get_p(nm, "bfp8") or {}).get("bwd_over_fwd_ms", 0.0) for _, nm in specs]
    bf16_vals = [(get_p(nm, "bf16") or {}).get("bwd_over_fwd_ms", 0.0) for _, nm in specs]

    b1 = ax.bar(x - w / 2, bfp8_vals, w, color=C_BFP8, label="BFP8_B / HiFi2 (same f/b)", edgecolor="white", lw=0.6)
    b2 = ax.bar(x + w / 2, bf16_vals, w, color=C_BF16, label="BF16 / HiFi4 (same f/b)", edgecolor="white", lw=0.6)

    ax.axhline(1.0, color="#B22222", ls="--", lw=1.3, zorder=4, label="1.00x same-prec wall")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 0.05,
                    f"{h:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.2,
                    rotation=90,
                    zorder=5,
                    bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 0.6},
                )

    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in specs], fontsize=7.2)
    ax.set_ylabel("bwd_ms / fwd_ms (init, identical prec)")
    ax.set_ylim(0.0, max(max(bfp8_vals + bf16_vals, default=2.0) * 1.18, 2.3))
    ax.grid(axis="y", color=C_GRID, lw=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    ax.set_title("A. Same-Precision bwd/fwd Ratio (Blackhole p150a)", fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=7.0, loc="upper left", frameon=True, framealpha=0.94)


def _panel_b_pareto(ax: plt.Axes, runs: list[dict]) -> None:
    style_map = {
        "baseline_default": (C_BASE, "o", 68, "K=8 Full-BPTT"),
        "skeptic_default": (C_SKEP, "^", 62, "K={4,5} Full (1.00ep)"),
        "skeptic_isoWC": (C_SKEP, "v", 70, "K={4,5} Full (Iso-WC)"),
        "sub1x_default": (C_BFP8, "s", 58, "S1 k=3 (1.00ep)"),
        "sub1x_isoWC": (C_BFP8, "*", 86, "S1 k=3 (Iso-WC)"),
        "isolation_default": (C_ACC, "D", 54, "S1/S5 k=5 (1.00ep)"),
        "isolation_isoWC": (C_ACC, "*", 84, "S1/S5 k=5 (Iso-WC)"),
        "dual_budget_default": (C_DB, "o", 64, "Dual-Budget (1.00ep)"),
        "dual_budget_isoWC": (C_DB, "*", 92, "Dual-Budget (Iso-WC)"),
        "gentle_depth": ("#56B4E9", "P", 68, "Gentle Linear Ramp"),
    }
    label_short: dict[str, tuple[str, tuple[float, float], bool]] = {
        "k8_full_1ep": ("K=8 Full (1ep)", (-30, 19), True),
        "k4_full_1ep": ("K=4 (1ep)", (-14, 9), False),
        "k4_full_isoWC": ("K=4 IsoWC\n(0.6332)", (-14, -22), False),
        "k5_full_1ep": ("K=5 (1ep)", (6, -3), False),
        "k5_full_isoWC": ("K=5 IsoWC\n(0.6396)", (7, -8), False),
        "s1_k3_head_1ep": ("S1 k=3 (1ep)", (-6, 8), False),
        "s1_k3_head_isoWC": ("S1 k=3 IsoWC", (-30, 9), True),
        "s1_k5_head_1ep": ("S1 k=5 (1ep)", (6, 5), False),
        "s1_k5_head_isoWC": ("S1 k=5 IsoWC", (7, -3), False),
        "s5_k5_pop1e2_1ep": ("S5 k=5 (1ep)", (-18, -22), True),
        "dba_anc4_1ep": ("DB-A a4", (2, 27), True),
        "dba_anc8_1ep": ("DB-A a8", (14, 15), True),
        "k8_full_gentle_1ep": ("K=8 / DB-A gentle\n(0.6546, Q4-Q1=+0.51)", (-26, -29), True),
        "s5_k5_pop1e2_gentle_1ep": ("S5 k=5 gentle", (14, -14), True),
        "dba_anc4_gentle_1ep": ("", (0, 0), False),
    }
    used_lbls: set[str] = set()
    xs_all, ys_all = [], []
    for r in runs:
        bpb = r.get("eval", {}).get("discrete_pop", {}).get("val_bpb")
        tps = r.get("train", {}).get("tok_s")
        if bpb is None or tps is None:
            continue
        x = tps / 1000.0
        xs_all.append(x)
        ys_all.append(bpb)
        col, mk, sz, lg = style_map.get(r["group"], (C_BASE, "o", 50, r["group"]))
        lbl = lg if lg not in used_lbls else None
        if lbl:
            used_lbls.add(lg)
        ax.scatter(x, bpb, s=sz, color=col, marker=mk, zorder=4, edgecolors="white", lw=0.5, label=lbl)
        txt, off, use_arrow = label_short.get(r["name"], (r["name"], (4, 4), False))
        if txt:
            kw = {"arrowprops": {"arrowstyle": "-", "color": "#888888", "lw": 0.65}} if use_arrow else {}
            ax.annotate(txt, (x, bpb), xytext=off, textcoords="offset points", fontsize=5.8, color="#222222", ha="left", **kw)

    ax.axhline(0.6694, color=C_BASE, ls=":", lw=1.2)
    if xs_all:
        ax.text(207.0, 0.6703, "Std 6L Transformer (0.6694)", fontsize=6.4, color=C_BASE, ha="right")
        ax.set_xlim(92, 209)
        ax.set_ylim(0.623, 0.683)
    ax.set_xlabel("Blackhole p150a Throughput (k tok/s, BFP8_B/HiFi2, trace=1)")
    ax.set_ylabel("Held-Out val_bpb_discrete (1.049M tok, lower better)")
    ax.grid(color=C_GRID, lw=0.6, alpha=0.8)
    ax.set_title("B. TinyStories 52.43M & Iso-WC (~488s) Pareto", fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=6.0, loc="lower left", frameon=True, framealpha=0.94, ncol=2)


def _panel_c_adaptive_depth(ax: plt.Axes, runs: list[dict]) -> None:
    order = [
        ("K=8\nFull", "k8_full_1ep"),
        ("K=4\nFull", "k4_full_1ep"),
        ("K=5\nFull", "k5_full_1ep"),
        ("S1 k=3\nHead", "s1_k3_head_1ep"),
        ("S1 k=5\nHead", "s1_k5_head_1ep"),
        ("S5 k=5\n+Pop", "s5_k5_pop1e2_1ep"),
        ("DB-A\nanc=4", "dba_anc4_1ep"),
        ("DB-A\nanc=8", "dba_anc8_1ep"),
        ("DB-B\ndCE=.5", "dbb_dce50_anc4_1ep"),
        ("K=8\ngentle", "k8_full_gentle_1ep"),
        ("S5 k=5\ngentle", "s5_k5_pop1e2_gentle_1ep"),
        ("DB-A\ngentle", "dba_anc4_gentle_1ep"),
        ("DB-B\ngentle", "dbb_dce50_anc4_gentle_1ep"),
    ]
    labels, q1s, q4s = [], [], []
    for lbl, nm in order:
        r = _find_run(runs, nm)
        if not r:
            continue
        ev = r.get("eval", {})
        if ev.get("discrete_pop", {}).get("val_bpb") is None:
            continue
        if "q1_pop_tk" in ev and "q4_pop_tk" in ev:
            labels.append(lbl)
            q1s.append(ev["q1_pop_tk"])
            q4s.append(ev["q4_pop_tk"])
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, q1s, w, color=C_BFP8, label="Q1 (Top 25% Freq)", edgecolor="white", lw=0.5)
    ax.bar(x + w / 2, q4s, w, color=C_SKEP, label="Q4 (Rarest 25%)", edgecolor="white", lw=0.5)
    for i, (q1, q4) in enumerate(zip(q1s, q4s, strict=True)):
        d = q4 - q1
        top = max(q1, q4) + 0.08
        col = "#006B3C" if d >= 0.55 else ("#222222" if d >= 0 else "#B22222")
        ax.text(i, top, f"{d:+.2f}", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=col)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.4)
    ax.set_ylabel("Avg Discrete-Pop Ticks (Q4-Q1 labeled)")
    ax.set_ylim(0.0, max(max(q1s + q4s, default=6.0) + 1.1, 6.2))
    ax.grid(axis="y", color=C_GRID, lw=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    ax.set_title("C. Adaptive Depth Separation: Q1 vs Q4 Ticks", fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=7.0, loc="lower left", frameon=True, framealpha=0.92)


def _panel_d_compaction(ax: plt.Axes, post_rows: list[dict], runs: list[dict]) -> None:
    ticks = np.arange(8)
    # Show trained-checkpoint real compaction profile AND full-run average for DBA/DBB
    plotted = False
    for nm, lbl, col, ls, mk in [
        ("dba_anc4", "DB-A anc=4 (trained bkt_fwd%)", C_DB, "-", "o"),
        ("dba_anc8", "DB-A anc=8 (trained bkt_fwd%)", C_BFP8, "--", "s"),
        ("dbb_dce50_anc4", "DB-B dCE=.50 (trained bkt_bwd%)", C_SKEP, "-.", "^"),
        ("dbb_dce35_anc4", "DB-B dCE=.35 (trained bkt_bwd%)", C_ACC, ":", "D"),
    ]:
        p = _find_profile([r for r in post_rows if r.get("state") == "trained_postpatch"], nm, "bfp8")
        if p:
            key = "bkt_bwd" if nm.startswith("dbb_") else "bkt_fwd"
            if key in p:
                ys = [p[key][k] * 100.0 for k in range(8)]
                ax.plot(ticks, ys, color=col, ls=ls, marker=mk, markersize=4.5, lw=1.8, label=lbl)
                plotted = True
    if not plotted:
        for nm, lbl, col, ls, mk in [
            ("dba_anc4_1ep", "DB-A anc=4 (avg bkt_fwd%)", C_DB, "-", "o"),
            ("dba_anc8_1ep", "DB-A anc=8 (avg bkt_fwd%)", C_BFP8, "--", "s"),
            ("dbb_dce50_anc4_1ep", "DB-B dCE=.50 (avg bkt_bwd%, NaN run)", C_SKEP, "-.", "^"),
            ("s5_k5_pop1e2_1ep", "S5 k=5 (avg bkt_bwd%)", C_ACC, ":", "D"),
        ]:
            r = _find_run(runs, nm)
            ss = r.get("train", {}).get("sel_stats", {}) if r else {}
            dct = ss.get("avg_bkt_bwd_pct" if (nm.startswith("dbb_") or nm.startswith("s5_")) else "avg_bkt_fwd_pct", {})
            if dct:
                ys = [dct.get(f"k{k}", 100.0) for k in range(8)]
                ax.plot(ticks, ys, color=col, ls=ls, marker=mk, markersize=4.5, lw=1.8, label=lbl)
    # Also overlay alive_fwd% for trained dba_anc4
    r_tr = _find_run(runs, "dba_anc4_1ep")
    if r_tr:
        dct = r_tr.get("train", {}).get("sel_stats", {}).get("avg_alive_fwd_pct", {})
        if dct:
            ys = [dct.get(f"k{k}", 100.0) for k in range(8)]
            ax.plot(ticks, ys, color=C_BASE, ls="-", marker="v", markersize=4.2, lw=1.5, label="DB-A anc=4 (1ep avg alive_fwd%)")
    ax.axvline(2.5, color="#555555", ls=":", lw=1.1)
    ax.text(2.40, 48.0, "post-tape\n(k>=3) →", fontsize=6.5, color="#444444", va="center", ha="right")
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"k={k}" for k in ticks], fontsize=7.5)
    ax.set_ylabel("Active / Tile-Bucket Fraction (%)")
    ax.set_ylim(0.0, 108.0)
    ax.grid(color=C_GRID, lw=0.6, alpha=0.8)
    ax.set_title("D. Dynamic Token & Tile-Bucket Compaction (k=0..7)", fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=6.6, loc="lower left", frameon=True, framealpha=0.92)


def main() -> None:
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), dpi=180)
    _panel_a_same_prec(axes[0, 0], data.get("timing_matrix_init", []), data.get("timing_postpatch_dbb", []))
    _panel_b_pareto(axes[0, 1], data.get("runs", []))
    _panel_c_adaptive_depth(axes[1, 0], data.get("runs", []))
    _panel_d_compaction(axes[1, 1], data.get("timing_postpatch_dbb", []), data.get("runs", []))
    fig.suptitle(
        "EXP-0133: Project Quartz v0.8 (8.110M / 5.489M active) Dual-Budget Selective Compute on Tenstorrent Blackhole p150a",
        fontsize=11.6,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.962))
    fig.savefig(OUT_PNG, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
