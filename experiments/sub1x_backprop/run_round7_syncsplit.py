# ruff: noqa: E402
"""Round 7: Synchronous Split-Batch Backprop (Family I — SyncSplit) at 26.21M Tokens (4.02P FLOPs).

Why SyncSplit?
  Rounds 5-6 proved why async head/layer skipping fails at 26M-52M tokens:
  - Unbalanced Top-K permanently starves 4/8 heads (capacity ceiling at 52M).
  - Balanced/EMA/Periodic-Exact cause phase-lagged AdamW updates and stale Q/K/V mismatch.

SyncSplit partitions heads, neurons, or layers across grad_accum microbatches
evaluated against the SAME W_t so AdamW.step() updates 100% of ALL heads, layers,
and neurons coherently on EVERY optimizer step — zero starvation, zero phase lag!

Compare against R5 steelman baselines (4.02P FLOPs, B_eff=32, T=512, zero repeats):
  - R5_base_compiled_bf16:  val_bpb=0.6359, ssWC=96.1s, VRAM=2821MB
  - R5_base_mxfp8all_fused: val_bpb=0.6356, ssWC=69.8s, VRAM=2810MB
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
            use_fused_qkv_rope=True, use_zero_z_relu2=True,
        )
        d.update(kw)
        return Sub1xConfig(**d)

    # (name, cfg, batch_size, grad_accum, lr, ew, ec)
    # Note: S7_layer2_s1_mxall already ran -> 0.9050 (saved in results_round7.json).
    # Focus R7a on parallel-branch SyncSplit (ZERO sequential layer skipping!) + 1 layer4 control.
    jobs_a = [
        # 1. Pure Head-Split G=2 control (vs R5_hs_ONLY_0.50_bal = 0.6857!)
        ("S7_head2_s1_mxall", base_cfg(sync_split_mode="head", sync_split_dw_scale=1.0, precision="mxfp8_all"), 16, 2, 1.5e-3, 0.0, 0.0),
        # 2. Head+Neuron Split G=2 control (100% heads & 100% neurons coherent every step!)
        ("S7_hn2_sG_mxall", base_cfg(sync_split_mode="head_neuron", sync_split_dw_scale=0.0, precision="mxfp8_all"), 16, 2, 1.5e-3, 0.0, 0.0),
        # 3. Head-Split G=2 + NeuronSparse 0.25 (100% heads coherent, 0.86x FLOPs!)
        ("S7_head2_ns025_s1_mxsmart", base_cfg(sync_split_mode="head", sync_split_dw_scale=1.0, neuronsparse_mode="topk", neuronsparse_p=0.25, neuronsparse_score="h_l1", precision="mxfp8_smart"), 16, 2, 1.5e-3, 0.0, 0.0),
        # 4. Head+Neuron Split G=4 (100% heads & 100% neurons coherent, b/f_F=0.64x, VRAM=896MB!)
        ("S7_hn4_sG_mxsmart", base_cfg(sync_split_mode="head_neuron", sync_split_dw_scale=0.0, precision="mxfp8_smart"), 8, 4, 1.5e-3, 0.0, 0.0),
        ("S7_hn4_s1_mxsmart", base_cfg(sync_split_mode="head_neuron", sync_split_dw_scale=1.0, precision="mxfp8_smart"), 8, 4, 1.5e-3, 0.0, 0.0),
        # 5. Layer-split G=4 single control (confirm sequential-coupling hypothesis)
        ("S7_layer4_s1_mxbwd", base_cfg(sync_split_mode="layer", sync_split_dw_scale=1.0, precision="mxfp8_bwd"), 8, 4, 1.5e-3, 0.0, 0.0),
    ]

    jobs_b = [
        ("S7_head2_ns025_sG_mxbwd", base_cfg(sync_split_mode="head", sync_split_dw_scale=0.0, neuronsparse_mode="topk", neuronsparse_p=0.25, neuronsparse_score="h_l1", precision="mxfp8_bwd"), 16, 2, 1.5e-3, 0.0, 0.0),
        ("S7_hn4_sG_mxsmart_ec10", base_cfg(sync_split_mode="head_neuron", sync_split_dw_scale=0.0, precision="mxfp8_smart"), 8, 4, 1.5e-3, 0.0, 0.10),
        ("S7_hn4_s1_bf16", base_cfg(sync_split_mode="head_neuron", sync_split_dw_scale=1.0, precision="bf16"), 8, 4, 1.5e-3, 0.0, 0.0),
        ("S7_head2_ns020_s1_mxsmart", base_cfg(sync_split_mode="head", sync_split_dw_scale=1.0, neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="h_l1", precision="mxfp8_smart"), 16, 2, 1.5e-3, 0.0, 0.0),
        ("S7_head2_sG_mxall", base_cfg(sync_split_mode="head", sync_split_dw_scale=0.0, precision="mxfp8_all"), 16, 2, 1.5e-3, 0.0, 0.0),
        ("S7_hn2_s1_mxall", base_cfg(sync_split_mode="head_neuron", sync_split_dw_scale=1.0, precision="mxfp8_all"), 16, 2, 1.5e-3, 0.0, 0.0),
    ]

    if args.part == "a":
        jobs = jobs_a
    elif args.part == "b":
        jobs = jobs_b
    else:
        jobs = jobs_a + jobs_b

    out_path = out_dir / "results_round7.json"
    if out_path.exists() and args.part != "all":
        results = json.loads(out_path.read_text())
        done_names = {r["name"] for r in results}
    else:
        results = []
        done_names = set()

    for name, cfg, bs, ga, lr, ew, ec in jobs:
        if name in done_names:
            print(f"[skip existing] {name}")
            continue
        print(f"\n--- Running {name} (B={bs}x{ga}={bs*ga}, lr={lr}, ew={ew}, ec={ec}) ---")
        r = run_experiment(
            name, cfg, batch_size=bs, grad_accum=ga, lr=lr,
            max_flops=iso_flops, exact_warmup_frac=ew, exact_cooldown_frac=ec,
            n_evals=5, verbose=True,
        )
        r["ss_wc_sec"] = r["total_ms"] * r["steps"] / 1000.0
        r["vs_bf16"] = compute_multipliers(r["curve"], base_bf16["curve"])
        r["vs_mxfp8"] = compute_multipliers(r["curve"], base_mx["curve"])
        results.append(r)
        out_path.write_text(json.dumps(results, indent=2))

    print("\n" + "=" * 126)
    print(f"ROUND 7 SYNCSPLIT SUMMARY (Iso-FLOP={iso_flops:.3e} | BF16={base_bf16['final_val_bpb']:.4f}@{ss_wc_bf16:.1f}s | MXFP8={base_mx['final_val_bpb']:.4f}@{ss_wc_mx:.1f}s)")
    print("=" * 126)
    print(f"{'Name':28s} {'BPB':>7s} {'dBF16':>7s} {'dMX':>7s} {'b/f_F':>6s} {'b/f_ms':>6s} {'ssWC/B':>6s} {'ssWC/M':>6s} {'Tok(M)':>6s} {'VRAM':>6s}")
    for r in sorted(results, key=lambda x: x["final_val_bpb"] if x["final_val_bpb"] is not None else 9.9):
        sswc = r["ss_wc_sec"]
        bpb = r["final_val_bpb"] if r["final_val_bpb"] is not None else float("nan")
        print(
            f"{r['name']:28s} {bpb:7.4f} {bpb-base_bf16['final_val_bpb']:+7.4f} {bpb-base_mx['final_val_bpb']:+7.4f} "
            f"{r['bwd_flops_over_fwd_flops_avg']:5.2f}x {r['bwd_ms_over_fwd_ms_avg']:5.2f}x "
            f"{sswc/ss_wc_bf16:5.2f}x {sswc/ss_wc_mx:5.2f}x {r['tokens_seen']/1e6:6.2f} {r['peak_vram_mb']:6.0f}"
        )


if __name__ == "__main__":
    main()
