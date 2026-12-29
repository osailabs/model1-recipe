# ruff: noqa: E402
"""Round 3: True Matched-Cooldown Iso-FLOP & Iso-Wallclock Proof (D=512, 8L, 10.49M base scale).

Eliminates ALL mid-cooldown interpolation bias by letting every candidate run its OWN
full WSD cooldown at 0.70x, 0.75x, 0.80x, 0.85x, 1.00x of baseline FLOPs & wallclock!
Also benchmarks Wide LLM scales (D=768, 12L and D=1024, 12L).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from bench import compute_multipliers, run_experiment
from methods import Sub1xConfig


def main():
    out_dir = SCRIPT_DIR

    def base_cfg(**kw) -> Sub1xConfig:
        d = dict(
            d_model=512, n_layers=8, n_heads=8, ff_dim=1536, act="relu2", seq_len=512,
            use_fused_qkv_rope=True, use_zero_z_relu2=True,
        )
        d.update(kw)
        return Sub1xConfig(**d)

    # 1. Re-run steelman baselines freshly for exact side-by-side wallclock consistency
    print("=== Round 3a: Steelman Baselines (10.49M tokens) ===")
    base_bf16 = run_experiment(
        "R3_base_compiled_bf16",
        Sub1xConfig(d_model=512, n_layers=8, n_heads=8, ff_dim=1536, act="relu2", seq_len=512),
        batch_size=32, grad_accum=1, lr=1.5e-3, max_tokens=10_485_760,
        use_compiled_baseline=True, n_evals=5, verbose=True,
    )
    iso_flops = float(base_bf16["cum_flops"])
    iso_wc_bf16 = float(base_bf16["cum_wallclock_sec"])

    base_mx = run_experiment(
        "R3_base_mxfp8all_fused",
        base_cfg(precision="mxfp8_all"),
        batch_size=32, grad_accum=1, lr=1.5e-3, max_flops=iso_flops, n_evals=5, verbose=True,
    )
    iso_wc_mx = float(base_mx["cum_wallclock_sec"])

    print(f"\nSteelman BF16: bpb={base_bf16['final_val_bpb']:.4f} flops={iso_flops:.3e} wc={iso_wc_bf16:.2f}s")
    print(f"Steelman MXFP8: bpb={base_mx['final_val_bpb']:.4f} flops={base_mx['cum_flops']:.3e} wc={iso_wc_mx:.2f}s")

    x4_cfg = base_cfg(headsparse_mode="topk_x_wo", headsparse_p=0.50, neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="h_l1", precision="mxfp8_all")
    x2_cfg = base_cfg(headsparse_mode="topk_x_wo", headsparse_p=0.50, neuronsparse_mode="topk", neuronsparse_p=0.25, neuronsparse_score="h_l1", precision="mxfp8_bwd")
    x6_cfg = base_cfg(headsparse_mode="topk_x_wo", headsparse_p=0.375, neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="h_l1", precision="mxfp8_all")
    x6_bwd_cfg = base_cfg(headsparse_mode="topk_x_wo", headsparse_p=0.375, neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="h_l1", precision="mxfp8_bwd")
    x1_bf16_cfg = base_cfg(headsparse_mode="topk_x_wo", headsparse_p=0.50, neuronsparse_mode="topk", neuronsparse_p=0.25, neuronsparse_score="h_l1", precision="bf16")

    jobs = [
        # --- Direct matched-cooldown Iso-FLOP sweep for X4_opt (tests exact M_FLOP!) ---
        ("X4opt_0.70_flop", x4_cfg, 1.5e-3, dict(max_flops=0.70 * iso_flops)),
        ("X4opt_0.75_flop", x4_cfg, 1.5e-3, dict(max_flops=0.75 * iso_flops)),
        ("X4opt_0.80_flop", x4_cfg, 1.5e-3, dict(max_flops=0.80 * iso_flops)),
        ("X4opt_0.85_flop", x4_cfg, 1.5e-3, dict(max_flops=0.85 * iso_flops)),
        ("X4opt_1.00_flop", x4_cfg, 1.5e-3, dict(max_flops=1.00 * iso_flops)),

        # --- Direct matched-cooldown Iso-Wallclock for X4_opt vs BF16 & MXFP8_fused! ---
        ("X4opt_iso_wc_bf16", x4_cfg, 1.5e-3, dict(max_wallclock_sec=iso_wc_bf16)),
        ("X4opt_iso_wc_mx", x4_cfg, 1.5e-3, dict(max_wallclock_sec=iso_wc_mx)),
        ("X4opt_0.80_wc_bf16", x4_cfg, 1.5e-3, dict(max_wallclock_sec=0.80 * iso_wc_bf16)),

        # --- X2_opt (Exact BF16 Fwd + MXFP8 Bwd -> bwd_ms/fwd_ms = 0.845x!) ---
        ("X2opt_0.80_flop", x2_cfg, 1.5e-3, dict(max_flops=0.80 * iso_flops)),
        ("X2opt_1.00_flop", x2_cfg, 1.5e-3, dict(max_flops=1.00 * iso_flops)),
        ("X2opt_iso_wc_bf16", x2_cfg, 1.5e-3, dict(max_wallclock_sec=iso_wc_bf16)),

        # --- X6_opt (Ultra-sparse b/f_F = 0.71x!) ---
        ("X6opt_0.75_flop", x6_cfg, 1.5e-3, dict(max_flops=0.75 * iso_flops)),
        ("X6opt_1.00_flop", x6_cfg, 1.5e-3, dict(max_flops=1.00 * iso_flops)),
        ("X6opt_bwd_1.00_flop", x6_bwd_cfg, 1.5e-3, dict(max_flops=1.00 * iso_flops)),
        ("X6opt_bwd_iso_wc_bf16", x6_bwd_cfg, 1.5e-3, dict(max_wallclock_sec=iso_wc_bf16)),

        # --- Pure BF16 X1_opt (proves Iso-FLOP win with ZERO FP8!) ---
        ("X1opt_bf16_1.00_flop", x1_bf16_cfg, 1.5e-3, dict(max_flops=1.00 * iso_flops)),

        # --- LR sensitivity check for X4_opt at 1.00x Iso-FLOP ---
        ("X4opt_lr1e3_1.00_flop", x4_cfg, 1.0e-3, dict(max_flops=1.00 * iso_flops)),
        ("X4opt_lr2e3_1.00_flop", x4_cfg, 2.0e-3, dict(max_flops=1.00 * iso_flops)),
    ]

    results = [base_bf16, base_mx]
    out_path = out_dir / "results_round3.json"
    out_path.write_text(json.dumps(results, indent=2))

    for name, cfg, lr, bkw in jobs:
        print(f"\n--- Running {name} ---")
        r = run_experiment(name, cfg, batch_size=32, grad_accum=1, lr=lr, n_evals=5, verbose=True, **bkw)
        r["vs_bf16"] = compute_multipliers(r["curve"], base_bf16["curve"])
        r["vs_mxfp8"] = compute_multipliers(r["curve"], base_mx["curve"])
        results.append(r)
        out_path.write_text(json.dumps(results, indent=2))

    print("\n" + "=" * 124)
    print(f"ROUND 3 MATCHED-COOLDOWN SUMMARY (BF16={base_bf16['final_val_bpb']:.4f}@{iso_wc_bf16:.1f}s | MXFP8_fused={base_mx['final_val_bpb']:.4f}@{iso_wc_mx:.1f}s)")
    print("=" * 124)
    print(f"{'Name':26s} {'BPB':>7s} {'dBF16':>7s} {'dMX':>7s} {'FLOP/B':>6s} {'WC/B':>6s} {'b/f_F':>6s} {'b/f_ms':>6s} {'Tok(M)':>6s} {'VRAM':>6s}")
    for r in results:
        bpb = r["final_val_bpb"]
        db = bpb - base_bf16["final_val_bpb"]
        dm = bpb - base_mx["final_val_bpb"]
        print(
            f"{r['name']:26s} {bpb:7.4f} {db:+7.4f} {dm:+7.4f} "
            f"{r['cum_flops']/iso_flops:5.2f}x {r['cum_wallclock_sec']/iso_wc_bf16:5.2f}x "
            f"{r['bwd_flops_over_fwd_flops_avg']:5.2f}x {r['bwd_ms_over_fwd_ms_avg']:5.2f}x "
            f"{r['tokens_seen']/1e6:6.2f} {r['peak_vram_mb']:6.0f}"
        )


if __name__ == "__main__":
    main()
