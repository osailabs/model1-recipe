# ruff: noqa: E402
"""Round 3.8: Champion Selection (Exact Warmup + Taylor Grad-Energy Scoring + Adaptive Precision)."""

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
    r3 = json.loads((out_dir / "results_round3.json").read_text())
    base_bf16 = r3[0]
    base_mx = r3[1]
    iso_flops = float(base_bf16["cum_flops"])
    ss_wc_bf16 = base_bf16["total_ms"] * base_bf16["steps"] / 1000.0
    ss_wc_mx = base_mx["total_ms"] * base_mx["steps"] / 1000.0

    def base_cfg(**kw) -> Sub1xConfig:
        d = dict(
            d_model=512, n_layers=8, n_heads=8, ff_dim=1536, act="relu2", seq_len=512,
            use_fused_qkv_rope=True, use_zero_z_relu2=True,
        )
        d.update(kw)
        return Sub1xConfig(**d)

    t5_smart = base_cfg(headsparse_mode="topk_grad", headsparse_p=0.375, neuronsparse_mode="topk", neuronsparse_p=0.15, neuronsparse_score="grad_x_h", precision="mxfp8_smart")
    t5_mxall = base_cfg(headsparse_mode="topk_grad", headsparse_p=0.375, neuronsparse_mode="topk", neuronsparse_p=0.15, neuronsparse_score="grad_x_h", precision="mxfp8_all")
    t5_mxbwd = base_cfg(headsparse_mode="topk_grad", headsparse_p=0.375, neuronsparse_mode="topk", neuronsparse_p=0.15, neuronsparse_score="grad_x_h", precision="mxfp8_bwd")
    t3_smart = base_cfg(headsparse_mode="topk_x_wo", headsparse_p=0.50, neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="grad_x_h", precision="mxfp8_smart")
    t3_mxall = base_cfg(headsparse_mode="topk_x_wo", headsparse_p=0.50, neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="grad_x_h", precision="mxfp8_all")
    x4_mxall = base_cfg(headsparse_mode="topk_x_wo", headsparse_p=0.50, neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="h_l1", precision="mxfp8_all")
    t5_bf16 = base_cfg(headsparse_mode="topk_grad", headsparse_p=0.375, neuronsparse_mode="topk", neuronsparse_p=0.15, neuronsparse_score="grad_x_h", precision="bf16")

    jobs = [
        ("T5_ew10_smart", t5_smart, 1.5e-3, 0.10, dict(max_flops=iso_flops)),
        ("T5_ew05_smart", t5_smart, 1.5e-3, 0.05, dict(max_flops=iso_flops)),
        ("T5_ew10_mxall", t5_mxall, 1.5e-3, 0.10, dict(max_flops=iso_flops)),
        ("T5_ew10_mxbwd", t5_mxbwd, 1.5e-3, 0.10, dict(max_flops=iso_flops)),
        ("T5_ew10_bf16", t5_bf16, 1.5e-3, 0.10, dict(max_flops=iso_flops)),
        ("T3_ew10_smart", t3_smart, 1.5e-3, 0.10, dict(max_flops=iso_flops)),
        ("T3_ew10_mxall", t3_mxall, 1.5e-3, 0.10, dict(max_flops=iso_flops)),
        ("X4_ew10_mxall", x4_mxall, 1.5e-3, 0.10, dict(max_flops=iso_flops)),
        ("T5_ew10_smart_0.80F", t5_smart, 1.5e-3, 0.10, dict(max_flops=0.80 * iso_flops)),
        ("T5_ew10_smart_0.85F", t5_smart, 1.5e-3, 0.10, dict(max_flops=0.85 * iso_flops)),
        ("T5_ew10_smart_ssWCmx", t5_smart, 1.5e-3, 0.10, dict(max_wallclock_sec=ss_wc_mx)),
        ("T5_ew10_smart_ssWCbf", t5_smart, 1.5e-3, 0.10, dict(max_wallclock_sec=ss_wc_bf16)),
    ]

    results = []
    out_path = out_dir / "results_round38.json"
    for name, cfg, lr, ew, bkw in jobs:
        print(f"\n--- Running {name} ---")
        r = run_experiment(name, cfg, batch_size=32, grad_accum=1, lr=lr, exact_warmup_frac=ew, n_evals=5, verbose=True, **bkw)
        r["vs_bf16"] = compute_multipliers(r["curve"], base_bf16["curve"])
        r["ss_wc_sec"] = r["total_ms"] * r["steps"] / 1000.0
        results.append(r)
        out_path.write_text(json.dumps(results, indent=2))

    print("\n" + "=" * 124)
    print(f"ROUND 3.8 SUMMARY (BF16={base_bf16['final_val_bpb']:.4f}@{ss_wc_bf16:.1f}s | MXFP8={base_mx['final_val_bpb']:.4f}@{ss_wc_mx:.1f}s)")
    print("=" * 124)
    print(f"{'Name':24s} {'BPB':>7s} {'dBF16':>7s} {'dMX':>7s} {'FLOP/B':>6s} {'WC/BF':>6s} {'WC/MX':>6s} {'b/f_F':>6s} {'b/f_ms':>6s} {'Tok(M)':>6s} {'VRAM':>6s}")
    for r in sorted(results, key=lambda x: x["final_val_bpb"]):
        bpb = r["final_val_bpb"]
        print(
            f"{r['name']:24s} {bpb:7.4f} {bpb-base_bf16['final_val_bpb']:+7.4f} {bpb-base_mx['final_val_bpb']:+7.4f} "
            f"{r['cum_flops']/iso_flops:5.2f}x {r['ss_wc_sec']/ss_wc_bf16:5.2f}x {r['ss_wc_sec']/ss_wc_mx:5.2f}x "
            f"{r['bwd_flops_over_fwd_flops_avg']:5.2f}x {r['bwd_ms_over_fwd_ms_avg']:5.2f}x "
            f"{r['tokens_seen']/1e6:6.2f} {r['peak_vram_mb']:6.0f}"
        )


if __name__ == "__main__":
    main()
