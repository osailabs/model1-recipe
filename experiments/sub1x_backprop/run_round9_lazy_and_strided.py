# ruff: noqa: E402
"""Round 9: Exact-dX Family J v2 — Lazy-dW (cos=1.000!) + Strided-dW + Layer-Adaptive ReLU^2 NS!

Grounded directly in our real TinyStories step=150 diagnostic (task-372):
  - L0 ReLU^2: 54.2% zeros (dense! keep ns_l0_p=0.50!)
  - L1-L7 ReLU^2: 77.9% - 89.0% zeros (top 20% channels capture 89.4% - 97.1% of energy!)
  - Strided dW (p=0.25 across ALL 32 stories) achieves cos=0.71 - 0.84 (vs contig 0.62 - 0.78!)
  - Lazy-dW (K=3/4 staggered across layers) achieves cos=1.000, norm_r=1.000 on every update
    with ZERO q_trans cost and ZERO saved h/out VRAM on skipped layers!

Compare against R5 steelman baselines (26.21M tok, 4.02P FLOPs, B_eff=32, zero repeats):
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
            use_fused_qkv_rope=True, use_zero_z_relu2=True, dw_slice_bf16=True,
        )
        d.update(kw)
        return Sub1xConfig(**d)

    # (name, cfg, lr, ew, ec, attn_lr_mult)
    jobs_a = [
        # 1. Pure NeuronSparse 0.25 + exact cooldown 10% (tests R5 cooldown drop!)
        ("L2_ns0.25_ec10_mxall", base_cfg(neuronsparse_mode="topk", neuronsparse_p=0.25, neuronsparse_score="h_l1", precision="mxfp8_all"), 1.5e-3, 0.0, 0.10, 1.0),
        # 2. Pure Strided-dW 0.25 isolation (ALL 32 stories every step, cos=0.71-0.84, 100% exact dX & MLP!)
        ("L11_str0.25_only_mxall", base_cfg(attn_dw_slice_p=0.25, dw_slice_mode="strided", precision="mxfp8_all"), 1.5e-3, 0.0, 0.0, 1.0),
        # 3. Strided-dW (p=0.25 across ALL 32 stories!) + ReLU^2 NS (b/f_F=0.94x, VRAM=-13%!)
        ("L6_str0.25_ns0.20_mxall", base_cfg(attn_dw_slice_p=0.25, dw_slice_mode="strided", neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="h_l1", precision="mxfp8_all"), 1.5e-3, 0.0, 0.0, 1.0),
        # 4. Strided-dW + Layer-Adaptive NS (L0=0.50, L1-L7=0.15 -> b/f_F=0.94x!)
        ("L10_str0.25_ns0.15_l0_05_mx", base_cfg(attn_dw_slice_p=0.25, dw_slice_mode="strided", neuronsparse_mode="topk", neuronsparse_p=0.15, ns_l0_p=0.50, neuronsparse_score="h_l1", precision="mxfp8_all"), 1.5e-3, 0.0, 0.0, 1.0),
        # 5. Strided-dW 0.25 + NS=0.20 + exact cooldown 5% (avg b/f_F=0.997x!)
        ("L6_str0.25_ns0.20_ec05_mx", base_cfg(attn_dw_slice_p=0.25, dw_slice_mode="strided", neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="h_l1", precision="mxfp8_all"), 1.5e-3, 0.0, 0.05, 1.0),
        # 6. Strided-dW 0.25 + NS=0.20 + mxbwd (check real b/f_ms!)
        ("L6_str0.25_ns0.20_mxbwd", base_cfg(attn_dw_slice_p=0.25, dw_slice_mode="strided", neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="h_l1", precision="mxfp8_bwd"), 1.5e-3, 0.0, 0.0, 1.0),
    ]

    jobs_b = [
        # Lazy-dW WITH matched attn_lr_mult (fixes 3x lag discovered in task-395!)
        ("L1b_lazyK3_only_lr3x", base_cfg(attn_lazy_dw_k=3, lm_lazy_dw_k=1, precision="mxfp8_all"), 1.5e-3, 0.0, 0.0, 3.0),
        ("L3b_lazyK3_ns0.20_lr3x", base_cfg(attn_lazy_dw_k=3, lm_lazy_dw_k=3, neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="h_l1", precision="mxfp8_all"), 1.5e-3, 0.0, 0.0, 3.0),
        ("L3c_lazyK3_ns0.20_lr2x", base_cfg(attn_lazy_dw_k=3, lm_lazy_dw_k=3, neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="h_l1", precision="mxfp8_all"), 1.5e-3, 0.0, 0.0, 2.0),
        ("L4b_lazyK4_ns0.20_lr3x", base_cfg(attn_lazy_dw_k=4, lm_lazy_dw_k=3, neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="h_l1", precision="mxfp8_all"), 1.5e-3, 0.0, 0.0, 3.0),
        ("L5b_lazyK4_ns0.15_l0_lr3x", base_cfg(attn_lazy_dw_k=4, lm_lazy_dw_k=3, neuronsparse_mode="topk", neuronsparse_p=0.15, ns_l0_p=0.50, neuronsparse_score="h_l1", precision="mxfp8_all"), 1.5e-3, 0.0, 0.0, 3.0),
        ("L6b_str0.25_ns0.20_lm1_mx", base_cfg(attn_dw_slice_p=0.25, lm_dw_slice_p=1.0, dw_slice_mode="strided", neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="h_l1", precision="mxfp8_all"), 1.5e-3, 0.0, 0.0, 1.0),
    ]

    jobs = jobs_a if args.part == "a" else (jobs_b if args.part == "b" else jobs_a + jobs_b)
    out_path = out_dir / "results_round9.json"
    if out_path.exists() and args.part != "all":
        results = json.loads(out_path.read_text())
        done_names = {r["name"] for r in results}
    else:
        results = []
        done_names = set()

    for name, cfg, lr, ew, ec, alr in jobs:
        if name in done_names:
            print(f"[skip existing] {name}")
            continue
        print(f"\n--- Running {name} (lr={lr}, attn_lr_mult={alr}, ew={ew}, ec={ec}) ---")
        r = run_experiment(
            name, cfg, batch_size=32, grad_accum=1, lr=lr,
            max_flops=iso_flops, exact_warmup_frac=ew, exact_cooldown_frac=ec,
            attn_lr_mult=alr, n_evals=5, verbose=True,
        )
        r["ss_wc_sec"] = r["total_ms"] * r["steps"] / 1000.0
        r["vs_bf16"] = compute_multipliers(r["curve"], base_bf16["curve"])
        r["vs_mxfp8"] = compute_multipliers(r["curve"], base_mx["curve"])
        results.append(r)
        out_path.write_text(json.dumps(results, indent=2))

    print("\n" + "=" * 126)
    print(f"ROUND 9 LAZY/STRIDED-dW SUMMARY (Iso-FLOP={iso_flops:.3e} | BF16={base_bf16['final_val_bpb']:.4f}@{ss_wc_bf16:.1f}s | MXFP8={base_mx['final_val_bpb']:.4f}@{ss_wc_mx:.1f}s)")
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
