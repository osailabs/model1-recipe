# ruff: noqa: E402
"""Round 6: Full-Capacity Sub-1x Backprop at 26.21M Tokens (4.02P FLOPs, ZERO Repeats!).

Tests the 3 physics-grounded remedies discovered from Round 5:
1. Momentum-Bridged Periodic-Exact (1-in-K exact full-bwd refreshes AdamW m across ALL 8 heads & 1536 neurons!)
2. Unbalanced Energy-TopK + Exact Cooldown (ec=10-15%) + Masked Weight Decay (no silent shrinking!)
3. Family B TokenSparse-HT (p=0.30-0.35) at 26.2M tokens (100% of heads & neurons stay active every step!)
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
    r5 = json.loads((out_dir / "results_round5.json").read_text())
    base_bf16 = r5[0]
    base_mx = r5[1]
    iso_flops = float(base_bf16["cum_flops"])
    ss_wc_bf16 = base_bf16["total_ms"] * base_bf16["steps"] / 1000.0
    ss_wc_mx = base_mx["total_ms"] * base_mx["steps"] / 1000.0
    print(f"Refs (26.2M tok): BF16={base_bf16['final_val_bpb']:.4f}@{ss_wc_bf16:.1f}s | MXFP8={base_mx['final_val_bpb']:.4f}@{ss_wc_mx:.1f}s")

    def base_cfg(**kw) -> Sub1xConfig:
        d = dict(
            d_model=512, n_layers=8, n_heads=8, ff_dim=1536, act="relu2", seq_len=512,
            use_fused_qkv_rope=True, use_zero_z_relu2=True,
        )
        d.update(kw)
        return Sub1xConfig(**d)

    t3 = base_cfg(headsparse_mode="topk_x_wo", headsparse_p=0.50, neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="grad_x_h", precision="mxfp8_smart")
    t5 = base_cfg(headsparse_mode="topk_grad", headsparse_p=0.375, neuronsparse_mode="topk", neuronsparse_p=0.15, neuronsparse_score="grad_x_h", precision="mxfp8_smart")
    base_cfg(headsparse_mode="topk_grad", headsparse_p=0.375, neuronsparse_mode="topk", neuronsparse_p=0.15, neuronsparse_score="grad_x_h", precision="mxfp8_all")
    t3_mxbwd = base_cfg(headsparse_mode="topk_x_wo", headsparse_p=0.50, neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="grad_x_h", precision="mxfp8_bwd")

    # (name, cfg, ew, ec, every_k, mwd)
    jobs = [
        # --- 1. Unbalanced T3 + Masked WD + Exact Cooldown (no bal oscillation!) ---
        ("R6_T3_ew10_mwd", t3, 0.10, 0.0, 0, True),
        ("R6_T3_ec15_mwd", t3, 0.0, 0.15, 0, True),
        ("R6_T3_ew05_ec10_mwd", t3, 0.05, 0.10, 0, True),

        # --- 2. Momentum-Bridged Periodic-Exact (1-in-K refreshes ALL 8 heads & ALL 1536 neurons!) ---
        ("R6_T5_every6_nomwd", t5, 0.0, 0.0, 6, False),
        ("R6_T5_every6_mwd", t5, 0.0, 0.0, 6, True),
        ("R6_T5_every8_ec10_mwd", t5, 0.0, 0.10, 8, True),
        ("R6_T3_every8_nomwd", t3, 0.0, 0.0, 8, False),
        ("R6_T3_every6_mxbwd", t3_mxbwd, 0.0, 0.0, 6, False),

        # --- 3. Family B TokenSparse-HT at 26.2M tokens (100% of heads & neurons stay active!) ---
        ("R6_tok_ht_0.35_qkv", base_cfg(toksparse_mode="ht_priority", toksparse_p=0.35, toksparse_scope="head_mlp_wo_qkv", toksparse_top_frac=0.5, precision="mxfp8_all"), 0.0, 0.0, 0, False),
        ("R6_tok_ht_0.30_ec10", base_cfg(toksparse_mode="ht_priority", toksparse_p=0.30, toksparse_scope="head_mlp_wo_qkv", toksparse_top_frac=0.5, precision="mxfp8_all"), 0.0, 0.10, 0, False),
        ("R6_tok_unif_0.35_ctrl", base_cfg(toksparse_mode="uniform", toksparse_p=0.35, toksparse_scope="head_mlp_wo_qkv", precision="mxfp8_all"), 0.0, 0.0, 0, False),

        # --- 4. NeuronSparse + TokenSparse (100% heads alive!) ---
        ("R6_ns0.35_tok0.55_ec10", base_cfg(neuronsparse_mode="topk", neuronsparse_p=0.35, neuronsparse_score="grad_x_h", toksparse_mode="ht_priority", toksparse_p=0.55, toksparse_scope="head_mlp_wo", precision="mxfp8_all"), 0.0, 0.10, 0, False),
    ]

    results = []
    out_path = out_dir / "results_round6.json"
    for name, cfg, ew, ec, evk, mwd in jobs:
        print(f"\n--- Running {name} ---")
        r = run_experiment(
            name, cfg, batch_size=32, grad_accum=1, lr=1.5e-3,
            max_flops=iso_flops, exact_warmup_frac=ew, exact_cooldown_frac=ec,
            periodic_exact_every=evk, sparse_wd_mask=mwd, n_evals=5, verbose=True,
        )
        r["ss_wc_sec"] = r["total_ms"] * r["steps"] / 1000.0
        r["vs_bf16"] = compute_multipliers(r["curve"], base_bf16["curve"])
        r["vs_mxfp8"] = compute_multipliers(r["curve"], base_mx["curve"])
        results.append(r)
        out_path.write_text(json.dumps(results, indent=2))

    print("\n" + "=" * 126)
    print(f"ROUND 6 SUMMARY (Iso-FLOP={iso_flops:.3e} | BF16={base_bf16['final_val_bpb']:.4f}@{ss_wc_bf16:.1f}s | MXFP8={base_mx['final_val_bpb']:.4f}@{ss_wc_mx:.1f}s)")
    print("=" * 126)
    print(f"{'Name':26s} {'BPB':>7s} {'dBF16':>7s} {'dMX':>7s} {'b/f_F':>6s} {'b/f_ms':>6s} {'ssWC/B':>6s} {'ssWC/M':>6s} {'Tok(M)':>6s} {'VRAM':>6s}")
    for r in sorted(results, key=lambda x: x["final_val_bpb"]):
        sswc = r["ss_wc_sec"]
        bpb = r["final_val_bpb"]
        print(
            f"{r['name']:26s} {bpb:7.4f} {bpb-base_bf16['final_val_bpb']:+7.4f} {bpb-base_mx['final_val_bpb']:+7.4f} "
            f"{r['bwd_flops_over_fwd_flops_avg']:5.2f}x {r['bwd_ms_over_fwd_ms_avg']:5.2f}x "
            f"{sswc/ss_wc_bf16:5.2f}x {sswc/ss_wc_mx:5.2f}x {r['tokens_seen']/1e6:6.2f} {r['peak_vram_mb']:6.0f}"
        )


if __name__ == "__main__":
    main()
