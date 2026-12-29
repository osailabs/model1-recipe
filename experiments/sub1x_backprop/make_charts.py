r"""Generate consolidated results.json and sub1x_backprop_pareto.png for EXP-0128.

Run on Windows Python (has matplotlib 3.11.2):
  python Z:\model1-recipe\experiments\sub1x_backprop\make_charts.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent


def load_json(name: str):
    p = OUT_DIR / name
    if not p.exists():
        return []
    return json.loads(p.read_text())


def main():
    r0 = load_json("results_round0.json")
    r1 = load_json("results_round1.json")
    r1b = load_json("results_round1b.json")
    r2 = load_json("results_round2.json")
    r3 = load_json("results_round3.json")
    r35 = load_json("results_round35.json")
    r38 = load_json("results_round38.json")
    r4_full = load_json("results_round4_full50m.json")
    r4_wide = load_json("results_round4_wide.json")
    r5 = load_json("results_round5.json")
    r6 = load_json("results_round6.json")
    r7 = load_json("results_round7.json")
    r9 = load_json("results_round9.json")
    r10 = load_json("results_round10.json")
    r10_wide = load_json("results_round10_wide.json")
    r11 = load_json("results_round11.json")
    r11_full = load_json("results_round11_full50m.json")
    r12 = load_json("results_round12.json")
    r12b = load_json("results_round12b.json")
    r12c = load_json("results_round12c.json")
    r12_full = load_json("results_round12_full50m.json")
    r12_wide = load_json("results_round12_wide.json")
    r8_full = load_json("results_round8_full50m.json")
    r8_wide = load_json("results_round8_wide.json")

    by_name = {}
    for lst in [r0, r1, r1b, r2, r3, r35, r38, r4_full, r5, r6, r7, r9, r10, r11, r12, r12b, r12c, r8_full, r11_full, r12_full]:
        for r in lst:
            if isinstance(r, dict) and "name" in r:
                by_name[r["name"]] = r

    # Build figure: 2x2 publication-style dashboard
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=160)
    fig.suptitle(
        "EXP-0128: Sub-1x Backprop on TinyStories (RTX 5070 sm_120a, Full 1.05M-Token BF16 Val)",
        fontsize=13.5, fontweight="bold", y=0.985,
    )

    # Panel A: Full 52.43M-token val_bpb vs Cumulative Training FLOPs
    ax = axes[0, 0]
    curves_a = [
        ("F50_base_compiled_bf16", "Steelman BF16 (2.04x b/f)", "#1f2937", "-", 2.3),
        ("F50_base_mxfp8all_fused", "Steelman MXFP8-All (2.05x b/f)", "#4b5563", "--", 2.0),
        ("F50_T3_ew10_smart_1.00F", "T3 Unbal (0.90x b/f, ew10)", "#dc2626", "-", 1.9),
        ("F50_T5_ew10_smart_1.00F", "T5 Unbal (0.75x b/f, ew10)", "#ea580c", ":", 1.8),
        ("F50_T3_ew0_mxbwd_1.00F", "T3 MXFP8-Bwd (0.82x b/f)", "#f59e0b", "-.", 1.6),
    ]
    # Include any Round 8 / Round 11 full 52.43M winners automatically
    win_cols = ["#059669", "#0284c7", "#7c3aed", "#0d9488", "#db2777", "#be123c", "#16a34a"]
    wi = 0
    for r in (r8_full + r11_full + r12_full):
        nm = r["name"]
        if ("1.00F" in nm or "isoFLOP" in nm) and r.get("curve"):
            short_nm = (
                nm.replace("F50_", "")
                .replace("_1.00F", "")
                .replace("k_a010_fb25_", "K_fb25_")
                .replace("k_a010_mxnv4_sr", "K_a10_mx4")
                .replace("k_a005_mxnv4_sr", "K_a05_mx4")
                .replace("k_a010_", "K_a10_")
                .replace("_mxnv4sr_d4", "_mx4_d4")
                .replace("_nv4sr_d4", "_nv4_d4")
            )
            curves_a.append((nm, f"{short_nm} ({r['bwd_flops_over_fwd_flops_avg']:.2f}x b/f)", win_cols[wi % len(win_cols)], "-", 2.3))
            wi += 1

    for key, label, col, ls, lw in curves_a:
        r = by_name.get(key)
        if not r or not r.get("curve"):
            continue
        xs = [pt["cum_flops"] / 1e15 for pt in r["curve"]]
        ys = [pt["val_bpb"] for pt in r["curve"]]
        ax.plot(xs, ys, label=label, color=col, linestyle=ls, linewidth=lw, marker="o", markersize=3)
    # Plot cooldown-matched reduced-budget (<1.00F / isoWC) endpoints as ★ stars!
    star_off_a = {
        "F50_k_a010_fb25_mxnv4sr_0.75F": (-102, 2),
        "F50_k_a005_mxnv4_sr_isoWC_mx": (-118, -16),
        "F50_k_a010_mxnv4_sr_isoWC_mx": (-108, -36),
        "F50_k_a010_mxnv4_sr_isoWC_mx_ec10": (-24, -44),
        "F50_k_a010_fb25_mxnv4sr_isoWC_mx": (28, -26),
        "F50_k_a010_str050_mxnv4sr_d4_isoWC_mx": (-124, 18),
    }
    for r in r12_full:
        nm = r["name"]
        if ("1.00F" not in nm) and r.get("final_val_bpb") is not None:
            short = (
                nm.replace("F50_k_a010_fb25_", "K_fb25_")
                .replace("F50_k_a010_mxnv4_sr_", "K_a10_")
                .replace("F50_k_a005_mxnv4_sr_", "K_a05_")
                .replace("F50_k_a010_str050_mxnv4sr_d4_", "K_str50_")
                .replace("_lm1", "")
                .replace("_lm8", "")
            )
            ox, oy = star_off_a.get(nm, (-48, -22))
            ax.scatter([r["cum_flops"] / 1e15], [r["final_val_bpb"]], marker="*", s=160, color="#047857", edgecolor="white", linewidth=0.7, zorder=6)
            ax.annotate(f"{short}\n({r['final_val_bpb']:.4f})", (r["cum_flops"] / 1e15, r["final_val_bpb"]), xytext=(ox, oy), textcoords="offset points", fontsize=6.0, color="#047857", arrowprops=dict(arrowstyle="-", color="#047857", lw=0.45, alpha=0.6))
    ax.set_xlabel("Cumulative Training FLOPs (PetaFLOPs, honest accounting)")
    ax.set_ylabel("Held-Out val_bpb (lower is better)")
    ax.set_title("A. Full 52.43M-Token Scale: val_bpb vs FLOPs")
    ax.set_ylim(0.515, 0.855)
    ax.legend(fontsize=5.9, loc="upper right")

    # Panel B: Full 52.43M-token val_bpb vs Cumulative GPU Wallclock (s)
    ax = axes[0, 1]
    for key, label, col, ls, lw in curves_a:
        r = by_name.get(key)
        if not r or not r.get("curve"):
            continue
        xs = [pt["cum_wallclock_sec"] for pt in r["curve"]]
        ys = [pt["val_bpb"] for pt in r["curve"]]
        ax.plot(xs, ys, label=label, color=col, linestyle=ls, linewidth=lw, marker="o", markersize=3)
    star_off_b = {
        "F50_k_a010_fb25_mxnv4sr_0.75F": (-102, 2),
        "F50_k_a005_mxnv4_sr_isoWC_mx": (-118, -16),
        "F50_k_a010_mxnv4_sr_isoWC_mx": (-108, -36),
        "F50_k_a010_mxnv4_sr_isoWC_mx_ec10": (-24, -44),
        "F50_k_a010_fb25_mxnv4sr_isoWC_mx": (28, -26),
        "F50_k_a010_str050_mxnv4sr_d4_isoWC_mx": (-124, 18),
    }
    for r in r12_full:
        nm = r["name"]
        if ("1.00F" not in nm) and r.get("final_val_bpb") is not None:
            short = (
                nm.replace("F50_k_a010_fb25_", "K_fb25_")
                .replace("F50_k_a010_mxnv4_sr_", "K_a10_")
                .replace("F50_k_a005_mxnv4_sr_", "K_a05_")
                .replace("F50_k_a010_str050_mxnv4sr_d4_", "K_str50_")
                .replace("_lm1", "")
                .replace("_lm8", "")
            )
            ox, oy = star_off_b.get(nm, (-48, -22))
            ax.scatter([r["cum_wallclock_sec"]], [r["final_val_bpb"]], marker="*", s=160, color="#047857", edgecolor="white", linewidth=0.7, zorder=6)
            ax.annotate(f"{short}\n({r['final_val_bpb']:.4f})", (r["cum_wallclock_sec"], r["final_val_bpb"]), xytext=(ox, oy), textcoords="offset points", fontsize=6.0, color="#047857", arrowprops=dict(arrowstyle="-", color="#047857", lw=0.45, alpha=0.6))
    ax.set_xlabel("Cumulative GPU Wallclock (seconds, CUDA Events)")
    ax.set_ylabel("Held-Out val_bpb (lower is better)")
    ax.set_title("B. Full 52.43M-Token Scale: val_bpb vs Wallclock")
    ax.set_ylim(0.515, 0.855)
    ax.legend(fontsize=5.9, loc="upper right")

    # Panel C: 26.21M-token (zero-repeat) Mechanism Comparison (delta BPB vs BF16 vs bwd/fwd FLOP)
    ax = axes[1, 0]
    ref26 = by_name.get("R5_base_compiled_bf16", {}).get("final_val_bpb", 0.6359)
    fam_pts = [
        ("R5_base_compiled_bf16", "BF16 / MXFP8\nbaselines", "#1f2937", "s", (-58, 8)),
        ("R5_base_mxfp8all_fused", "", "#4b5563", "s", (0, 0)),
        ("R5_ns_ONLY_0.25_topk", "NS-only 0.25", "#2563eb", "o", (-24, -13)),
        ("R5_hs_ONLY_0.50_bal", "HS-only bal", "#7c3aed", "^", (5, 4)),
        ("R5_T3_unbal_ew10_ctrl", "T3 unbal", "#dc2626", "o", (5, 4)),
        ("R5_T3_bal_g6_ew0", "T3 bal", "#ef4444", "v", (-32, 6)),
        ("R5_T3_ema_ew0_ec10", "T3 ema", "#f97316", "v", (5, 4)),
        ("R6_T3_every8_nomwd", "T3 every-8", "#b91c1c", "X", (-42, 7)),
        ("R6_tok_ht_0.35_qkv", "TokSparse HT", "#d97706", "D", (-15, 8)),
        ("R6_ns0.35_tok0.55_ec10", "NS+TokSparse", "#0891b2", "P", (5, 4)),
    ]
    custom_off = {
        "R5_base_compiled_bf16": (-34, -22),
        "R5_ns_ONLY_0.25_topk": (-42, -14),
        "R5_hs_ONLY_0.50_bal": (-42, 6),
        "R5_T3_unbal_ew10_ctrl": (6, 4),
        "R5_T3_bal_g6_ew0": (-14, 7),
        "R5_T3_ema_ew0_ec10": (6, 4),
        "R6_T3_every8_nomwd": (-48, 8),
        "R6_tok_ht_0.35_qkv": (-12, 8),
        "R6_ns0.35_tok0.55_ec10": (6, 4),
        "K1_e99_a005_only_mxall": None,
        "K2_e99_a010_only_mxall": None,
        "K3_str050_only_mxall": (-42, 12),
        "K4_a010_str050_mxall": None,
        "R11_K2_a010_csr_mxall": None,
        "R11_K7_a000_exact_auto_mx": (-76, -10),
        "R11_K2_a010_bw8_auto_mx": None,
        "R12_mxnv4_det_base": (-56, 26),
        "R12_mxnv4_sr_base": (-56, 9),
        "R12_K_a010_mxnv4": (8, 12),
        "R12b_mxnv4sr_lm8_base": None,
        "R12b_K_a010_mxnv4sr_lm8": (-70, -28),
        "R12b_NS25_mxnv4sr_lm8": (10, 6),
        "R12c_K_fb25_mxnv4sr_lm8": (18, -22),
        "R12c_K_a010_str033_nv4sr": (-76, 26),
        "R12c_K_fb25_str033_nv4sr": (-66, -20),
        "R12c_K_fb25_str050_mxnv4sr": (-92, -36),
        "S7_head2_s1_mxall": (6, 4),
        "S7_hn2_sG_mxall": (6, -12),
        "L2_ns0.25_ec10_mxall": (6, 10),
    }
    for r in r7:
        nm = r["name"]
        if r.get("final_val_bpb") is not None:
            fam_pts.append((nm, nm.replace("S7_", ""), "#9333ea", "d", custom_off.get(nm, (5, 4))))
    for r in r9:
        nm = r["name"]
        if r.get("final_val_bpb") is not None:
            fam_pts.append((nm, nm, "#0284c7", "P", custom_off.get(nm, (5, 4))))
    for r in r10:
        nm = r["name"]
        if r.get("final_val_bpb") is not None:
            fam_pts.append((nm, nm.replace("_mxall", "").replace("_only", ""), "#0d9488", "D", custom_off.get(nm, (5, 4))))
    for r in r11:
        nm = r["name"]
        if r.get("final_val_bpb") is not None:
            fam_pts.append((nm, nm.replace("R11_", "").replace("_auto", ""), "#059669", "*", custom_off.get(nm, (5, 6))))
    for r in r12:
        nm = r["name"]
        if r.get("final_val_bpb") is not None:
            fam_pts.append((nm, nm.replace("R12_", "").replace("_lm1", ""), "#be123c", "*", custom_off.get(nm, (5, -10))))
    for r in r12b:
        nm = r["name"]
        if r.get("final_val_bpb") is not None:
            fam_pts.append((nm, nm.replace("R12b_", "").replace("_lm8", ""), "#047857", "*", custom_off.get(nm, (5, -12))))
    for r in r12c:
        nm = r["name"]
        if r.get("final_val_bpb") is not None:
            fam_pts.append((nm, nm.replace("R12c_", ""), "#0f766e", "*", custom_off.get(nm, (6, -16))))

    for key, short, col, mk, off in fam_pts:
        r = by_name.get(key)
        if not r or r.get("final_val_bpb") is None:
            continue
        x = r["bwd_flops_over_fwd_flops_avg"]
        y = (r["final_val_bpb"] - ref26) * 1000.0
        if key in custom_off:
            off = custom_off[key]
        sz = 140 if mk == "*" else 65
        ax.scatter([x], [y], color=col, marker=mk, s=sz, zorder=4, edgecolor="white", linewidth=0.6)
        if short and off is not None:
            ox, oy = off
            ax.annotate(
                short, (x, y), xytext=(ox, oy), textcoords="offset points",
                fontsize=6.3, color=col,
                arrowprops=dict(arrowstyle="-", color=col, lw=0.45, alpha=0.55) if (abs(ox) > 15 or abs(oy) > 12) else None,
            )
    ax.axvline(1.0, color="#059669", linestyle="--", linewidth=1.2, alpha=0.8, label="Sub-1x FLOP limit")
    ax.axhline(0.0, color="#1f2937", linestyle=":", linewidth=1.1, alpha=0.8, label="BF16 baseline")
    ax.set_xlabel("Avg bwd_flops / fwd_flops")
    ax.set_ylabel("Δval_bpb vs BF16 Baseline (mBPB, <0 = WIN)")
    ax.set_title("C. 26.21M-Token (0-Repeat) Mechanism Screen")
    ax.set_xlim(0.64, 2.22)
    ax.set_ylim(-55, 105)
    ax.legend(fontsize=7.5, loc="upper right")

    # Panel D: Real GPU bwd_ms / fwd_ms across model widths (D=512, 768, 1024)
    ax = axes[1, 1]
    wide_all = r4_wide + r8_wide + r10_wide + r12_wide
    w_by_name = {r["name"]: r for r in wide_all if isinstance(r, dict) and "name" in r}
    widths = ["D512_8L", "D768_12L", "D1024_12L"]
    x_pos = np.arange(len(widths))
    series = [
        ("compiled_bf16", "Compiled BF16", "#1f2937"),
        ("mxfp8all_fused", "MXFP8-All Fused", "#4b5563"),
        ("mx_nvfp4sr_lm8_dense", "MX8+NV4SR Dense", "#0284c7"),
        ("nvfp4sr_lm8_dense", "BF16+NV4SR Dense", "#7c3aed"),
    ]
    if not any(f"{w}_mx_nvfp4sr_lm8_dense" in w_by_name for w in widths):
        series[2] = ("mx_nvfp4_bwd_dense", "MX8+NVFP4 Dense", "#0284c7")
        series[3] = ("nvfp4_bwd_dense", "BF16+NVFP4 Dense", "#7c3aed")
    # Add any R10 / R12b wide series
    r10_sufs = [s for s in ("K_a010_fb25_mxnv4sr", "K_a010_fb25_nv4sr", "K_a010_fb25_str050_nv4sr_d4", "K_a010_fb25_str033_nv4sr_d4", "K_a010_fb25_str033_nv4sr", "K_a010_auto_mxall") if any(f"{w}_{s}" in w_by_name for w in widths)]
    r10_cols = ["#0d9488", "#059669", "#f59e0b", "#be123c", "#10b981", "#e11d48"]
    for idx, suf in enumerate(r10_sufs[:4]):
        series.append((suf, suf.replace("K_a010_", "K_").replace("_auto", "").replace("_lm1", "").replace("_lm8", ""), r10_cols[idx % len(r10_cols)]))

    bar_w = 0.82 / max(1, len(series))
    for i, (suf, lbl, col) in enumerate(series):
        vals = []
        for w in widths:
            entry = w_by_name.get(f"{w}_{suf}", {})
            vals.append(entry.get("bwd_ms_over_fwd_ms_avg", entry.get("bwd_ms_over_fwd_ms", np.nan)))
        xs_b = x_pos + (i - (len(series) - 1) / 2.0) * bar_w
        bars = ax.bar(xs_b, vals, width=bar_w, label=lbl, color=col, alpha=0.9)
        for bx, v in zip(bars, vals, strict=True):
            if np.isfinite(v):
                if v < 1.03:
                    ax.text(bx.get_x() + bx.get_width() / 2.0, v - 0.03, f"{v:.2f}", ha="center", va="top", fontsize=5.3, rotation=90, color="white", fontweight="bold")
                else:
                    ax.text(bx.get_x() + bx.get_width() / 2.0, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=5.2, rotation=90, color="#111827")
    ax.axhline(1.0, color="#059669", linestyle="--", linewidth=1.3, label="Sub-1x Wallclock limit")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["D=512, 8L\n(23.1M, B=32)", "D=768, 12L\n(73.9M, B=16)", "D=1024, 12L\n(130.1M, B=8)"])
    ax.set_ylabel("Real GPU bwd_ms / fwd_ms (CUDA Events)")
    ax.set_title("D. Wide LLM Scale: Real Blackwell bwd/fwd Latency")
    ax.set_ylim(0, 3.08)
    ax.legend(fontsize=6.4, ncol=3, loc="upper center")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig_path = OUT_DIR / "sub1x_backprop_pareto.png"
    fig.savefig(fig_path, dpi=160)
    print(f"Saved {fig_path}")


if __name__ == "__main__":
    main()
