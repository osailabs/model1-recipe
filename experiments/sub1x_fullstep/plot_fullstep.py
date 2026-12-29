"""Generate the clean 4-panel EXP-0130 Pareto & Breakdown chart (CPU-only)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
EXP128_DIR = SCRIPT_DIR.parent / "sub1x_backprop"

# Exact measured RTX 5070 (sm_120) attention backward/forward scaling from task-195 (Dh=64)
ATTN_SCALING = {
    "T": [512, 1024, 2048],
    "SDPA_FLASH": [3.52, 2.67, 2.74],
    "SWA 64x64 w=2": [2.74, 1.77, 1.09],
    "SWA 64x64 w=1": [2.39, 1.57, 0.98],
    "SWA 64x32 w=2": [2.06, 1.24, 0.76],
    "SWA 64x32 w=1": [1.92, 1.13, 0.69],
}


def main() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 10.2), dpi=200)
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel (a): Full 52.43M TinyStories Convergence (val_bpb vs Wallclock)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    r4 = json.loads((EXP128_DIR / "results_round4_full50m.json").read_text())
    r12 = json.loads((EXP128_DIR / "results_round12_full50m.json").read_text())
    r130_path = SCRIPT_DIR / "results_exp130_full50m.json"
    r130 = json.loads(r130_path.read_text()) if r130_path.exists() else []

    def _plot_curve(rec: dict, label: str, color: str, ls: str = "-", lw: float = 2.0, marker: str = "o") -> None:
        pts = [p for p in rec["curve"] if p["cum_wallclock_sec"] >= 20.0]
        if not pts:
            return
        xs = [p["cum_wallclock_sec"] for p in pts]
        ys = [p["val_bpb"] for p in pts]
        ax.plot(xs, ys, label=label, color=color, linestyle=ls, linewidth=lw, marker=marker, markersize=3.5)

    _plot_curve(r4[0], f"EXP-0128 BF16 ({r4[0]['final_val_bpb']:.4f} @ {r4[0]['cum_wallclock_sec']:.0f}s)", "#6B7280", "--", 1.8, "s")
    _plot_curve(r4[1], f"EXP-0128 MXFP8-All ({r4[1]['final_val_bpb']:.4f} @ {r4[1]['cum_wallclock_sec']:.0f}s)", "#3B82F6", "--", 1.8, "s")
    for rec in r12:
        if rec["name"] == "F50_k_a010_mxnv4_sr_isoWC_mx":
            _plot_curve(rec, f"EXP-0128 k_a010_mxnv4_sr ({rec['final_val_bpb']:.4f})", "#8B5CF6", "-.", 1.9, "^")
        elif rec["name"] == "F50_k_a010_str050_mxnv4sr_d4_1.00F":
            _plot_curve(rec, f"EXP-0128 str050 1.00F ({rec['final_val_bpb']:.4f})", "#A855F7", ":", 1.8, "v")

    palette_130 = [
        ("F130_fs_v2_nv4c_isoWC_mx", "NVFP4-All isoWC", "#0EA5E9", "-", "o"),
        ("F130_fs_v2_mx8_swa32_w2_isoWC_mx", "MX8+SWA32 isoWC", "#14B8A6", "-", "D"),
        ("F130_fs_v2_nv4c_swa64_w2_isoWC_mx", "NV4c+SWA64w2 isoWC", "#F59E0B", "-", "P"),
        ("F130_fs_v2_nv4c_swa32_w2_isoWC_mx", "NV4c+SWA32w2 isoWC", "#DC2626", "-", "o"),
        ("F130_fs_v2_full_nv4c_w2a10_swa32_isoWC_mx", "Full V2 (W2+SWA32) isoWC", "#16A34A", "-", "*"),
        ("F130_fs_v2_full_nv4c_w2a10_swa32_1.00F", "Full V2 1.00F", "#059669", "--", "*"),
        ("F130_fs_v2_nv4c_swa32_w2_1.00F", "NV4c+SWA32w2 1.00F", "#B91C1C", "--", "o"),
    ]
    r130_map = {r["name"]: r for r in r130}
    for key, short, col, ls, mk in palette_130:
        if key in r130_map:
            rec = r130_map[key]
            _plot_curve(rec, f"{short} ({rec['final_val_bpb']:.4f})", col, ls, 2.2, mk)

    ax.axvline(140.0, color="#3B82F6", linestyle=":", linewidth=1.1, alpha=0.7)
    ax.text(141.5, 0.77, "isoWC_mx\n(140s)", fontsize=7.5, color="#2563EB", va="top")
    ax.set_xlabel("Cumulative Step Wallclock (s)")
    ax.set_ylabel("Exact BF16 Held-Out Val BPB (1.048M tok)")
    ax.set_title("(a) Full 52.43M-Token TinyStories Convergence")
    ax.set_ylim(0.54, 0.80)
    ax.set_xlim(25, 202)
    ax.grid(True)
    ax.legend(fontsize=7.3, loc="upper right", frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel (b): Component Stacked Bar Breakdown (D512_8L / D768_12L / D1024_12L)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    wide = json.loads((SCRIPT_DIR / "results_exp130_wide.json").read_text())
    scales = ["D512_8L", "D768_12L", "D1024_12L"]
    pick = [
        ("compiled_bf16", "BF16"),
        ("mxfp8all_fused", "MX8"),
        ("k_a010_str050_mxnv4sr_d4", "E128"),
        ("fs_v2_full_nv4c_w2a10_swa32", "E130"),
    ]
    w_map = {(r["scale"], r["preset"]): r for r in wide}

    x_pos = []
    x_lbls = []
    cur = 0.0
    segs = {"attn_fwd": [], "attn_bwd": [], "mlp_fwd": [], "mlp_bwd": [], "other_fb": [], "opt": []}
    fb_totals = []
    bf_fb_by_scale = {s: w_map[(s, "compiled_bf16")]["fwd_plus_bwd_ms"] for s in scales}
    scales_of_bar = []
    for s in scales:
        for pk, sh in pick:
            r = w_map[(s, pk)]
            af, ab = r["attn_fwd_ms"], r["attn_bwd_ms"]
            mf, mb = r["mlp_fwd_ms"], r["mlp_bwd_ms"]
            fb = r["fwd_plus_bwd_ms"]
            oth = max(0.0, fb - (af + ab + mf + mb))
            opt = r["opt_ms"]
            segs["attn_fwd"].append(af)
            segs["attn_bwd"].append(ab)
            segs["mlp_fwd"].append(mf)
            segs["mlp_bwd"].append(mb)
            segs["other_fb"].append(oth)
            segs["opt"].append(opt)
            fb_totals.append(fb)
            scales_of_bar.append(s)
            x_pos.append(cur)
            x_lbls.append(sh)
            cur += 1.0
        cur += 0.65

    xp = np.array(x_pos)
    bottom = np.zeros(len(xp))
    comp_style = [
        ("attn_fwd", "Attn Fwd", "#60A5FA"),
        ("attn_bwd", "Attn Bwd", "#1D4ED8"),
        ("mlp_fwd", "MLP Fwd", "#FBBF24"),
        ("mlp_bwd", "MLP Bwd", "#D97706"),
        ("other_fb", "Lin/LM/Norm", "#94A3B8"),
        ("opt", "AdamW Opt", "#CBD5E1"),
    ]
    for k, lbl, col in comp_style:
        vals = np.array(segs[k])
        ax.bar(xp, vals, width=0.78, bottom=bottom, label=lbl, color=col, edgecolor="white", linewidth=0.5)
        bottom += vals

    for i, (x, tot, fb, s) in enumerate(zip(xp, bottom, fb_totals, scales_of_bar, strict=True)):
        if i % 4 in (2, 3):
            sp = bf_fb_by_scale[s] / fb
            ax.text(x, tot + 1.4, f"{fb:.1f}\n({sp:.2f}x)", ha="center", va="bottom", fontsize=6.8, fontweight="bold" if i % 4 == 3 else "normal", color="#0F172A")
        else:
            ax.text(x, tot + 1.4, f"{fb:.1f}", ha="center", va="bottom", fontsize=6.7, color="#475569")

    for gi, s in enumerate(scales):
        cx = float(np.mean(xp[gi * 4 : gi * 4 + 4]))
        ax.text(cx, -12.5, s, ha="center", va="top", fontsize=9.0, fontweight="bold")

    ax.set_xticks(xp)
    ax.set_xticklabels(x_lbls, fontsize=8.0)
    ax.set_ylabel("Latency per Step (ms)  [label = f+b ms]")
    ax.set_title("(b) Wide LLM Step Breakdown (RTX 5070 sm_120)")
    ax.set_ylim(0, 102)
    ax.grid(True, axis="y")
    ax.legend(ncol=3, fontsize=7.6, loc="upper right", frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel (c): Breaking the Attention Backward Wall (T=512 / 1024 / 2048)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    ts = ATTN_SCALING["T"]
    xi = np.arange(len(ts))
    series = [
        ("SDPA_FLASH", "#64748B", "-"),
        ("SWA 64x64 w=2", "#F59E0B", "-"),
        ("SWA 64x64 w=1", "#EA580C", "--"),
        ("SWA 64x32 w=2", "#16A34A", "-"),
        ("SWA 64x32 w=1", "#DC2626", "-"),
    ]
    bw = 0.155
    for idx, (sname, col, _ls) in enumerate(series):
        vals = ATTN_SCALING[sname]
        bars = ax.bar(xi + (idx - 2) * bw, vals, width=bw * 0.92, label=sname, color=col, edgecolor="white", linewidth=0.5)
        for b_rect, v in zip(bars, vals, strict=True):
            ax.text(b_rect.get_x() + b_rect.get_width() / 2.0, v + 0.06, f"{v:.2f}x", ha="center", va="bottom", fontsize=6.7, rotation=90 if v > 1.5 else 0)
    ax.axhline(1.0, color="#DC2626", linestyle="--", linewidth=1.3, alpha=0.85)
    ax.text(2.43, 1.05, "Sub-1x line\n(bwd = fwd)", fontsize=7.3, color="#B91C1C", ha="right", va="bottom", fontweight="bold")
    ax.set_xticks(xi)
    ax.set_xticklabels([f"T={t}\n(Dh=64)" for t in ts])
    ax.set_ylabel("Attention bwd_ms / SDPA_FLASH fwd_ms")
    ax.set_title("(c) Wall 2: Attention Backward Wall vs Sequence Length")
    ax.set_ylim(0, 4.35)
    ax.grid(True, axis="y")
    ax.legend(fontsize=7.6, loc="upper right", frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel (d): 0.25T (13.1M-tok) Wall 1 & Wall 2 Screening Pareto
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    sc_path = SCRIPT_DIR / "results_exp130_screen25.json"
    if sc_path.exists():
        sc = json.loads(sc_path.read_text())
        short_map = {
            "k_a010_mxnv4_sr": ("E128 k_a010", "#8B5CF6", "^", (-44, -12)),
            "k_a010_str050_mxnv4sr_d4": ("E128 str050", "#A855F7", "v", (-32, 8)),
            "fs_v2_nv4c": ("nv4c", "#0EA5E9", "o", (-10, -13)),
            "fs_v2_nv4c_awr8": ("awr8 (live)", "#38BDF8", "o", (-24, -13)),
            "fs_v2_rht16c": ("rht16c", "#0284C7", "o", (5, 5)),
            "fs_v2_nv4c_w2a10": ("nv4c+w2a10", "#0369A1", "s", (-28, -14)),
            "fs_v2_nv4c_swa64_w1": ("swa64_w1", "#F59E0B", "P", (5, 6)),
            "fs_v2_nv4c_swa64_w2": ("swa64_w2", "#D97706", "P", (-44, -13)),
            "fs_v2_nv4c_swa32_w2": ("nv4c+swa32", "#DC2626", "o", (-18, 10)),
            "fs_v2_mx8_swa32_w2": ("mx8+swa32", "#14B8A6", "D", (5, -11)),
            "fs_v2_full_str050_nv4c_w2a10_swa32": ("str050+nv4+w2+swa32", "#9CA3AF", "x", (7, -3)),
            "fs_v2_full_str050_rht16c_w2a10_swa32": ("str050+rht+w2+swa32", "#6B7280", "x", (6, 4)),
            "fs_v2_full_str050_mx8_w2a10_swa32": ("str050+mx8+w2+swa32", "#4B5563", "x", (6, -11)),
        }
        pts_p = []
        for r in sc:
            pr = r["preset"]
            if pr not in short_map:
                continue
            lbl, col, mk, ofs = short_map[pr]
            x, y = r["total_ms"], r["final_val_bpb"]
            if mk == "x":
                ax.scatter([x], [y], color=col, marker=mk, s=58, zorder=4, linewidth=1.4)
            else:
                ax.scatter([x], [y], color=col, marker=mk, s=58, zorder=4, edgecolor="white", linewidth=0.8)
            ax.annotate(lbl, (x, y), xytext=ofs, textcoords="offset points", fontsize=7.0, color="#1E293B")
            pts_p.append((x, y))
        # Highlight Pareto frontier (minimize both total_ms and val_bpb)
        pts_p.sort()
        frontier = []
        best_y = 1e9
        for x, y in pts_p:
            if y < best_y:
                frontier.append((x, y))
                best_y = y
        if len(frontier) >= 2:
            ax.plot([p[0] for p in frontier], [p[1] for p in frontier], color="#DC2626", linestyle="--", linewidth=1.3, alpha=0.65, label="Pareto Frontier")
        ax.text(
            0.98, 0.96,
            "Diverged / Dominated:\n• awr8_w (stale W): 1.6801\n• relu2_attn: 2.8271\n• A2 FP8 attn: 11.1x b/f",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.2,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FEF2F2", "edgecolor": "#FCA5A5"},
        )
        ax.legend(fontsize=7.6, loc="lower left", frameon=True)
    ax.set_xlabel("Median Full-Step Time incl. AdamW (ms)")
    ax.set_ylabel("Exact BF16 Val BPB @ 13.1M Tokens (0.25T)")
    ax.set_title("(d) Wall 1 & Wall 2 Screening Pareto (D512_8L, 0.25T)")
    ax.set_xlim(33.5, 39.8)
    ax.set_ylim(0.718, 0.763)
    ax.grid(True)

    fig.suptitle(
        "EXP-0130: Breaking the Remaining Two LLM Training Walls on RTX 5070 (sm_120)\n"
        "Native Blackwell NVFP4 Forward + ReLU² W2 CSR + Sub-1x SWA+Sink Attention Backward",
        fontsize=12.8, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.945))
    out_png = SCRIPT_DIR / "sub1x_fullstep_pareto.png"
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
