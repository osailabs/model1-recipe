# ruff: noqa: E402
"""Round 8: Family J — Exact-dX + Zero-Copy Contiguous-Slice dW + ReLU^2 NeuronSparse!

Key Insight from Rounds 5-7:
  - Dropping ANY attention heads from dX (even synchronously in SyncSplitHead G=2!)
    costs +27 mBPB (0.6627 vs 0.6359). Skipping sequential layers costs +269 mBPB (0.9050).
  - By contrast, keeping 100% of 8/8 heads exact while pruning ReLU^2 MLP channels
    (R5_ns_ONLY_0.25_topk) BEAT the steelman BF16 baseline at 20% (-21 mBPB), 40% (-12),
    60% (-10), and 80% (-5), only missing at 100% (0.6381 vs 0.6359) due to no exact cooldown!
  - Family J preserves 100.0% EXACT dX through ALL 8/8 attention heads, FlashAttention,
    and LM head (ZERO head starvation, ZERO Q/K/V drift, ZERO layer-Jacobian rotation!),
    while computing unbiased dW = dY[lo:hi]^T @ X[lo:hi] * (S/k_dw) in crisp BF16 on a
    rotating contiguous slice of full sequences (ZERO gather, ZERO q_trans, LESS VRAM!).
  - Stacked with ReLU^2 NeuronSparse (p_f = 0.15-0.25), total bwd_flops / fwd_flops drops
    to 0.87x - 0.99x with ALL 8/8 heads and ALL 8/8 layers 100% exact in dX!
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from bench import compute_multipliers, run_experiment
from methods import Sub1xConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["a", "b", "all"], default="a")
    args = ap.parse_args()

    out_dir = SCRIPT_DIR
    r5 = json.loads((out_dir / "results_round5.json").read_text())
    base_bf16 = r5[0]
    base_mx = r5[1]
    iso_flops = float(base_bf16["cum_flops"])
    ss_wc_bf16 = base_bf16["total_ms"] * base_bf16["steps"] / 1000.0
    ss_wc_mx = base_mx["total_ms"] * base_mx["steps"] / 1000.0
    print(
        f"Refs (26.2M tok, 4.02P): BF16={base_bf16['final_val_bpb']:.4f}@{ss_wc_bf16:.1f}s "
        f"| MXFP8={base_mx['final_val_bpb']:.4f}@{ss_wc_mx:.1f}s"
    )

    def base_cfg(**kw) -> Sub1xConfig:
        d = dict(
            d_model=512, n_layers=8, n_heads=8, ff_dim=1536, act="relu2", seq_len=512,
            use_fused_qkv_rope=True, use_zero_z_relu2=True, dw_slice_bf16=True,
        )
        d.update(kw)
        return Sub1xConfig(**d)

    # (name, cfg, lr, ew, ec)
    jobs_a = [
        # 1. Pure Family J isolation (100% exact dX, 100% MLP neurons, slice ONLY attn+lm dW!)
        ("J1_adw0.125_only_mxall", base_cfg(attn_dw_slice_p=0.125, precision="mxfp8_all"), 1.5e-3, 0.0, 0.0),
        # 2. Pure NeuronSparse 0.25 + exact cooldown 10% (check R5 cooldown hypothesis!)
        ("J2_ns0.25_ec10_mxall", base_cfg(neuronsparse_mode="topk", neuronsparse_p=0.25, neuronsparse_score="h_l1", precision="mxfp8_all"), 1.5e-3, 0.0, 0.10),
        # 3. SUB-1X CHAMPIONS: 100% exact dX on 8/8 heads + ReLU^2 NS + contiguous slice dW!
        ("J3_adw0.125_ns0.20_mxall", base_cfg(attn_dw_slice_p=0.125, neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="h_l1", precision="mxfp8_all"), 1.5e-3, 0.0, 0.0),
        ("J4_adw0.125_ns0.25_mxall", base_cfg(attn_dw_slice_p=0.125, neuronsparse_mode="topk", neuronsparse_p=0.25, neuronsparse_score="h_l1", precision="mxfp8_all"), 1.5e-3, 0.0, 0.0),
        ("J5_adw0.25_ns0.20_mxall", base_cfg(attn_dw_slice_p=0.25, neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="h_l1", precision="mxfp8_all"), 1.5e-3, 0.0, 0.0),
        ("J6_adw0.125_ns0.20_mxbwd", base_cfg(attn_dw_slice_p=0.125, neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="h_l1", precision="mxfp8_bwd"), 1.5e-3, 0.0, 0.0),
    ]

    jobs_b = [
        ("J7_adw0.125_ns0.20_mdw05_mx", base_cfg(attn_dw_slice_p=0.125, mlp_dw_slice_p=0.50, neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="h_l1", precision="mxfp8_smart"), 1.5e-3, 0.0, 0.0),
        ("J8_adw0.125_ns0.20_ec05_mx", base_cfg(attn_dw_slice_p=0.125, neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="h_l1", precision="mxfp8_smart"), 1.5e-3, 0.0, 0.05),
        ("J9_adw0.125_ns0.15_ec05_mx", base_cfg(attn_dw_slice_p=0.125, neuronsparse_mode="topk", neuronsparse_p=0.15, neuronsparse_score="h_l1", precision="mxfp8_smart"), 1.5e-3, 0.0, 0.05),
        ("J10_adw0.125_ns0.20_mdw05_ec10", base_cfg(attn_dw_slice_p=0.125, mlp_dw_slice_p=0.50, neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="h_l1", precision="mxfp8_smart"), 1.5e-3, 0.0, 0.10),
        ("J11_adw0.125_ns0.20_tay_mx", base_cfg(attn_dw_slice_p=0.125, neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="grad_x_h", precision="mxfp8_smart"), 1.5e-3, 0.0, 0.0),
        ("J12_adw0.125_ns0.20_mxall", base_cfg(attn_dw_slice_p=0.125, neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="h_l1", precision="mxfp8_all"), 1.5e-3, 0.0, 0.0),
    ]

    jobs = jobs_a if args.part == "a" else (jobs_b if args.part == "b" else jobs_a + jobs_b)
    out_path = out_dir / "results_round8.json"
    if out_path.exists() and args.part != "all":
        results = json.loads(out_path.read_text())
        done_names = {r["name"] for r in results}
    else:
        results = []
        done_names = set()

    for name, cfg, lr, ew, ec in jobs:
        if name in done_names:
            print(f"[skip existing] {name}")
            continue
        print(f"\n--- Running {name} (lr={lr}, ew={ew}, ec={ec}) ---")
        r = run_experiment(
            name, cfg, batch_size=32, grad_accum=1, lr=lr,
            max_flops=iso_flops, exact_warmup_frac=ew, exact_cooldown_frac=ec,
            n_evals=5, verbose=True,
        )
        r["ss_wc_sec"] = r["total_ms"] * r["steps"] / 1000.0
        r["vs_bf16"] = compute_multipliers(r["curve"], base_bf16["curve"])
        r["vs_mxfp8"] = compute_multipliers(r["curve"], base_mx["curve"])
        results.append(r)
        out_path.write_text(json.dumps(results, indent=2))

    print("\n" + "=" * 126)
    print(f"ROUND 8 FAMILY-J SUMMARY (Iso-FLOP={iso_flops:.3e} | BF16={base_bf16['final_val_bpb']:.4f}@{ss_wc_bf16:.1f}s | MXFP8={base_mx['final_val_bpb']:.4f}@{ss_wc_mx:.1f}s)")
    print("=" * 126)
    print(f"{'Name':30s} {'BPB':>7s} {'dBF16':>7s} {'dMX':>7s} {'b/f_F':>6s} {'b/f_ms':>6s} {'ssWC/B':>6s} {'ssWC/M':>6s} {'Tok(M)':>6s} {'VRAM':>6s}")
    for r in sorted(results, key=lambda x: x["final_val_bpb"] if x["final_val_bpb"] is not None else 9.9):
        sswc = r["ss_wc_sec"]
        bpb = r["final_val_bpb"] if r["final_val_bpb"] is not None else float("nan")
        print(
            f"{r['name']:30s} {bpb:7.4f} {bpb-base_bf16['final_val_bpb']:+7.4f} {bpb-base_mx['final_val_bpb']:+7.4f} "
            f"{r['bwd_flops_over_fwd_flops_avg']:5.2f}x {r['bwd_ms_over_fwd_ms_avg']:5.2f}x "
            f"{sswc/ss_wc_bf16:5.2f}x {sswc/ss_wc_mx:5.2f}x {r['tokens_seen']/1e6:6.2f} {r['peak_vram_mb']:6.0f}"
        )


if __name__ == "__main__":
    main()
