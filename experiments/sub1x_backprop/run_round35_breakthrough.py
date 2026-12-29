# ruff: noqa: E402
"""Round 3.5: Push M_FLOP from 1.12x -> 1.25x+ & M_wallclock past mxfp8_all_fused!

Tests:
1. Adaptive precision (`mxfp8_smart`): MXFP8 on big GEMMs, zero-quant BF16 on tiny compact GEMMs!
2. Triton `fast_channel_l1` (0.36ms -> 0.05ms)!
3. Rebalancing pruning budget from Attention heads (0.50 -> 0.625, 0.75) to ReLU^2 neurons (0.20 -> 0.10, 0.15)!
4. Exact 1st-order Taylor gradient-energy scoring (`topk_grad` heads, `grad_x_h` neurons) — catches quiet induction heads!
5. Exact full-backprop warmup (`exact_warmup_frac = 0.10`) so all heads form cleanly before pruning!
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
    r3 = json.loads((out_dir / "results_round3.json").read_text())
    base_bf16 = r3[0]
    base_mx = r3[1]
    iso_flops = float(base_bf16["cum_flops"])
    # True steady-state wallclock (excludes first-step JIT warmup!)
    ss_wc_bf16 = base_bf16["total_ms"] * base_bf16["steps"] / 1000.0
    ss_wc_mx = base_mx["total_ms"] * base_mx["steps"] / 1000.0
    print(f"Steady-state refs: BF16={base_bf16['final_val_bpb']:.4f} @ {ss_wc_bf16:.2f}s | MXFP8={base_mx['final_val_bpb']:.4f} @ {ss_wc_mx:.2f}s | iso_flops={iso_flops:.3e}")

    def base_cfg(**kw) -> Sub1xConfig:
        d = dict(
            d_model=512, n_layers=8, n_heads=8, ff_dim=1536, act="relu2", seq_len=512,
            use_fused_qkv_rope=True, use_zero_z_relu2=True,
        )
        d.update(kw)
        return Sub1xConfig(**d)

    cands = [
        # 1. Rebalance budget: shift from Attn heads (0.625, 0.75) to ReLU^2 neurons (0.10, 0.15)!
        ("S1_hs0.625_ns0.10_smart", base_cfg(headsparse_mode="topk_x_wo", headsparse_p=0.625, neuronsparse_mode="topk", neuronsparse_p=0.10, neuronsparse_score="h_l1", precision="mxfp8_smart"), 1.5e-3, 0.0),
        ("S2_hs0.625_ns0.15_smart", base_cfg(headsparse_mode="topk_x_wo", headsparse_p=0.625, neuronsparse_mode="topk", neuronsparse_p=0.15, neuronsparse_score="h_l1", precision="mxfp8_smart"), 1.5e-3, 0.0),
        ("S3_hs0.75_ns0.10_smart", base_cfg(headsparse_mode="topk_x_wo", headsparse_p=0.75, neuronsparse_mode="topk", neuronsparse_p=0.10, neuronsparse_score="h_l1", precision="mxfp8_smart"), 1.5e-3, 0.0),
        ("S4_hs0.50_ns0.15_smart", base_cfg(headsparse_mode="topk_x_wo", headsparse_p=0.50, neuronsparse_mode="topk", neuronsparse_p=0.15, neuronsparse_score="h_l1", precision="mxfp8_smart"), 1.5e-3, 0.0),
        ("S5_hs0.50_ns0.20_smart", base_cfg(headsparse_mode="topk_x_wo", headsparse_p=0.50, neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="h_l1", precision="mxfp8_smart"), 1.5e-3, 0.0),
        ("S6_hs0.50_ns0.10_smart", base_cfg(headsparse_mode="topk_x_wo", headsparse_p=0.50, neuronsparse_mode="topk", neuronsparse_p=0.10, neuronsparse_score="h_l1", precision="mxfp8_smart"), 1.5e-3, 0.0),

        # 2. Exact 1st-order Taylor gradient-energy scoring (catches quiet induction heads!)
        ("T1_hsgrad0.50_ns0.20_smart", base_cfg(headsparse_mode="topk_grad", headsparse_p=0.50, neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="h_l1", precision="mxfp8_smart"), 1.5e-3, 0.0),
        ("T2_hsgrad0.50_nstay0.20_smart", base_cfg(headsparse_mode="topk_grad", headsparse_p=0.50, neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="grad_x_h", precision="mxfp8_smart"), 1.5e-3, 0.0),
        ("T3_hsxwo0.50_nstay0.20_smart", base_cfg(headsparse_mode="topk_x_wo", headsparse_p=0.50, neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="grad_x_h", precision="mxfp8_smart"), 1.5e-3, 0.0),
        ("T4_hsgrad0.625_nstay0.15_smart", base_cfg(headsparse_mode="topk_grad", headsparse_p=0.625, neuronsparse_mode="topk", neuronsparse_p=0.15, neuronsparse_score="grad_x_h", precision="mxfp8_smart"), 1.5e-3, 0.0),
        ("T5_hsgrad0.375_nstay0.15_smart", base_cfg(headsparse_mode="topk_grad", headsparse_p=0.375, neuronsparse_mode="topk", neuronsparse_p=0.15, neuronsparse_score="grad_x_h", precision="mxfp8_smart"), 1.5e-3, 0.0),

        # 3. Exact full-backprop warmup (10%) on top of S2 & T2!
        ("W1_hs0.625_ns0.10_ew10", base_cfg(headsparse_mode="topk_x_wo", headsparse_p=0.625, neuronsparse_mode="topk", neuronsparse_p=0.10, neuronsparse_score="h_l1", precision="mxfp8_smart"), 1.5e-3, 0.10),
        ("W2_hs0.50_ns0.15_ew10", base_cfg(headsparse_mode="topk_x_wo", headsparse_p=0.50, neuronsparse_mode="topk", neuronsparse_p=0.15, neuronsparse_score="h_l1", precision="mxfp8_smart"), 1.5e-3, 0.10),
    ]

    results = []
    out_path = out_dir / "results_round35.json"
    for name, cfg, lr, ew in cands:
        print(f"\n--- Running {name} ---")
        r = run_experiment(
            name, cfg, batch_size=32, grad_accum=1, lr=lr,
            max_flops=iso_flops, exact_warmup_frac=ew, n_evals=5, verbose=True,
        )
        r["vs_bf16"] = compute_multipliers(r["curve"], base_bf16["curve"])
        r["ss_wc_sec"] = r["total_ms"] * r["steps"] / 1000.0
        results.append(r)
        out_path.write_text(json.dumps(results, indent=2))

    print("\n" + "=" * 124)
    print(f"ROUND 3.5 SUMMARY (Iso-FLOP={iso_flops:.3e} | BF16={base_bf16['final_val_bpb']:.4f}@{ss_wc_bf16:.1f}s | MXFP8={base_mx['final_val_bpb']:.4f}@{ss_wc_mx:.1f}s)")
    print("=" * 124)
    print(f"{'Name':30s} {'BPB':>7s} {'dBF16':>7s} {'b/f_F':>6s} {'b/f_ms':>6s} {'tot_ms':>6s} {'ssWC':>6s} {'Tok(M)':>6s} {'VRAM':>6s}")
    for r in sorted(results, key=lambda x: x["final_val_bpb"]):
        bpb = r["final_val_bpb"]
        print(
            f"{r['name']:30s} {bpb:7.4f} {bpb - base_bf16['final_val_bpb']:+7.4f} "
            f"{r['bwd_flops_over_fwd_flops_avg']:5.2f}x {r['bwd_ms_over_fwd_ms_avg']:5.2f}x "
            f"{r['total_ms']:6.2f} {r['ss_wc_sec']:6.1f} {r['tokens_seen']/1e6:6.2f} {r['peak_vram_mb']:6.0f}"
        )


if __name__ == "__main__":
    main()
