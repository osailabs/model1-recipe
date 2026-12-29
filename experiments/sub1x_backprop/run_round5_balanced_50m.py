# ruff: noqa: E402
"""Round 5: Zero-Starvation Load-Balanced Sub-1x Backprop (DeepSeek-V3 style) + Masked WD + Exact Cooldown!

Runs at 26.21M tokens (4.02P FLOPs, ZERO epoch-2 repeats even at 1.60x!) to definitively
isolate HeadSparse vs NeuronSparse starvation, test auxiliary-free load balancing (`topk_bal`),
relative surprise (`topk_ema`), masked weight decay, and exact cooldown (`ec=15%`).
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

    print("=== Round 5 Baselines (26.21M tokens = 4.02P FLOPs, zero repeats!) ===")
    base_bf16 = run_experiment(
        "R5_base_compiled_bf16",
        Sub1xConfig(d_model=512, n_layers=8, n_heads=8, ff_dim=1536, act="relu2", seq_len=512),
        batch_size=32, grad_accum=1, lr=1.5e-3, max_tokens=26_214_400,
        use_compiled_baseline=True, n_evals=5, verbose=True,
    )
    iso_flops = float(base_bf16["cum_flops"])
    ss_wc_bf16 = base_bf16["total_ms"] * base_bf16["steps"] / 1000.0

    base_mx = run_experiment(
        "R5_base_mxfp8all_fused",
        base_cfg(precision="mxfp8_all"),
        batch_size=32, grad_accum=1, lr=1.5e-3, max_flops=iso_flops,
        n_evals=5, verbose=True,
    )
    ss_wc_mx = base_mx["total_ms"] * base_mx["steps"] / 1000.0

    jobs = [
        # --- Factor Isolation: NeuronSparse ONLY vs HeadSparse ONLY (zero starvation check!) ---
        ("R5_ns_ONLY_0.25_topk", base_cfg(neuronsparse_mode="topk", neuronsparse_p=0.25, neuronsparse_score="h_l1", precision="mxfp8_smart"), 0.0, 0.0, False),
        ("R5_ns_ONLY_0.25_bal", base_cfg(neuronsparse_mode="topk_bal", neuronsparse_p=0.25, neuronsparse_score="h_l1", neuronsparse_bal_gamma=6.0, precision="mxfp8_smart"), 0.0, 0.0, True),
        ("R5_hs_ONLY_0.50_bal", base_cfg(headsparse_mode="topk_bal", headsparse_p=0.50, headsparse_bal_gamma=6.0, precision="mxfp8_smart"), 0.0, 0.0, True),

        # --- Full Sub-1x Backprop: Balanced Top-K + Masked WD + Exact Warmup / Cooldown ---
        ("R5_T3_unbal_ew10_ctrl", base_cfg(headsparse_mode="topk_x_wo", headsparse_p=0.50, neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="grad_x_h", precision="mxfp8_smart"), 0.10, 0.0, False),
        ("R5_T3_bal_g6_ew0", base_cfg(headsparse_mode="topk_bal", headsparse_p=0.50, headsparse_bal_gamma=6.0, neuronsparse_mode="topk_bal", neuronsparse_p=0.20, neuronsparse_score="h_l1", neuronsparse_bal_gamma=6.0, precision="mxfp8_smart"), 0.0, 0.0, True),
        ("R5_T3_bal_g8_ew0_ec10", base_cfg(headsparse_mode="topk_bal", headsparse_p=0.50, headsparse_bal_gamma=8.0, neuronsparse_mode="topk_bal", neuronsparse_p=0.20, neuronsparse_score="grad_x_h", neuronsparse_bal_gamma=8.0, precision="mxfp8_smart"), 0.0, 0.10, True),
        ("R5_T3_bal_g6_ew05_ec10", base_cfg(headsparse_mode="topk_bal", headsparse_p=0.50, headsparse_bal_gamma=6.0, neuronsparse_mode="topk_bal", neuronsparse_p=0.20, neuronsparse_score="grad_x_h", neuronsparse_bal_gamma=6.0, precision="mxfp8_smart"), 0.05, 0.10, True),
        ("R5_T3_ema_ew0_ec10", base_cfg(headsparse_mode="topk_ema", headsparse_p=0.50, neuronsparse_mode="topk_ema", neuronsparse_p=0.20, neuronsparse_score="grad_x_h", precision="mxfp8_smart"), 0.0, 0.10, True),
        ("R5_T5_bal_g8_ew0_ec15", base_cfg(headsparse_mode="topk_grad_bal", headsparse_p=0.375, headsparse_bal_gamma=8.0, neuronsparse_mode="topk_bal", neuronsparse_p=0.15, neuronsparse_score="grad_x_h", neuronsparse_bal_gamma=8.0, precision="mxfp8_smart"), 0.0, 0.15, True),
        ("R5_T3_bal_g8_ec10_mxall", base_cfg(headsparse_mode="topk_bal", headsparse_p=0.50, headsparse_bal_gamma=8.0, neuronsparse_mode="topk_bal", neuronsparse_p=0.20, neuronsparse_score="grad_x_h", neuronsparse_bal_gamma=8.0, precision="mxfp8_all"), 0.0, 0.10, True),
        ("R5_T3_bal_g8_ec10_mxbwd", base_cfg(headsparse_mode="topk_bal", headsparse_p=0.50, headsparse_bal_gamma=8.0, neuronsparse_mode="topk_bal", neuronsparse_p=0.20, neuronsparse_score="grad_x_h", neuronsparse_bal_gamma=8.0, precision="mxfp8_bwd"), 0.0, 0.10, True),
    ]

    results = [base_bf16, base_mx]
    out_path = out_dir / "results_round5.json"
    out_path.write_text(json.dumps(results, indent=2))

    for name, cfg, ew, ec, mwd in jobs:
        print(f"\n--- Running {name} ---")
        r = run_experiment(
            name, cfg, batch_size=32, grad_accum=1, lr=1.5e-3,
            max_flops=iso_flops, exact_warmup_frac=ew, exact_cooldown_frac=ec,
            sparse_wd_mask=mwd, n_evals=5, verbose=True,
        )
        r["ss_wc_sec"] = r["total_ms"] * r["steps"] / 1000.0
        r["vs_bf16"] = compute_multipliers(r["curve"], base_bf16["curve"])
        r["vs_mxfp8"] = compute_multipliers(r["curve"], base_mx["curve"])
        results.append(r)
        out_path.write_text(json.dumps(results, indent=2))

    print("\n" + "=" * 126)
    print(f"ROUND 5 SUMMARY (Iso-FLOP={iso_flops:.3e} | BF16={base_bf16['final_val_bpb']:.4f}@{ss_wc_bf16:.1f}s | MXFP8={base_mx['final_val_bpb']:.4f}@{ss_wc_mx:.1f}s)")
    print("=" * 126)
    print(f"{'Name':26s} {'BPB':>7s} {'dBF16':>7s} {'dMX':>7s} {'b/f_F':>6s} {'b/f_ms':>6s} {'ssWC/B':>6s} {'ssWC/M':>6s} {'Tok(M)':>6s} {'VRAM':>6s}")
    for r in sorted(results, key=lambda x: x["final_val_bpb"]):
        sswc = r.get("ss_wc_sec", r["total_ms"] * r["steps"] / 1000.0)
        bpb = r["final_val_bpb"]
        print(
            f"{r['name']:26s} {bpb:7.4f} {bpb-base_bf16['final_val_bpb']:+7.4f} {bpb-base_mx['final_val_bpb']:+7.4f} "
            f"{r['bwd_flops_over_fwd_flops_avg']:5.2f}x {r['bwd_ms_over_fwd_ms_avg']:5.2f}x "
            f"{sswc/ss_wc_bf16:5.2f}x {sswc/ss_wc_mx:5.2f}x {r['tokens_seen']/1e6:6.2f} {r['peak_vram_mb']:6.0f}"
        )


if __name__ == "__main__":
    main()
