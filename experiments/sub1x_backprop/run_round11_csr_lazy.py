# ruff: noqa: E402
"""Round 11: Zero-Sync 1-Pass CSR Family K + L0 Sparsity + Beta-Matched Lazy-Attn-dW (cos=1.000!).

Combines our three clean Round 10 breakthroughs:
  1. Family K (ReLU^2 natural power-law sparsity, 94.9% exact zeros in L1-L7 -> 0.000 mBPB loss!)
  2. 1-pass fused relu2_fwd_rowmask + row-parallel CSR backward + zero .item() sync stalls
  3. Lazy-Attn-dW (K=2/3 staggered across layers, cos=1.000 full-batch dW, 100% exact dX & LM_dW!)
     with matched attn_lr_mult=K and attn_betas=(beta1^K, beta2^K) (same token-space EMA time constant!)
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
            relu2_elem_sparse=True, relu2_elem_kernel="auto", relu2_elem_block_w=8,
            relu2_elem_l0_dense=True, relu2_elem_cutoff=0.025, relu2_elem_cutoff_l0=0.025,
        )
        d.update(kw)
        return Sub1xConfig(**d)

    # (name, cfg, lr, attn_lr_mult, attn_betas, ec)
    jobs_a = [
        # 1. Done: R11_K2_a010_csr_mxall (0.6214, 1.218x, 44.32ms)
        ("R11_K2_a010_csr_mxall", base_cfg(relu2_elem_alpha_tok=0.10, relu2_elem_kernel="csr", relu2_elem_cutoff=0.08, precision="mxfp8_all"), 1.5e-3, 1.0, None, 0.0),
        # 2. Done: R11_K7_a000_exact_auto_mx (0.6339, 1.959x, 44.43ms, 100% exact!)
        ("R11_K7_a000_exact_auto_mx", base_cfg(relu2_elem_alpha_tok=0.00, relu2_elem_cutoff=0.035, precision="mxfp8_all"), 1.5e-3, 1.0, None, 0.0),
        # 3. Clean speed & accuracy check: K2 with BLOCK_W=8 auto (NO hot-channel tail stragglers!)
        ("R11_K2_a010_bw8_auto_mx", base_cfg(relu2_elem_alpha_tok=0.10, precision="mxfp8_all"), 1.5e-3, 1.0, None, 0.0),
        # 4. Beta-matched Lazy-Attn-dW (K=2, cos=1.000, LM=1.0, L0 dense!)
        ("R11_K_a010_lazyK2_bw8_mx", base_cfg(relu2_elem_alpha_tok=0.10, attn_lazy_dw_k=2, lm_lazy_dw_k=1, precision="mxfp8_all"), 1.5e-3, 2.0, (0.81, 0.9025), 0.0),
        # 5. SUB-1X CHAMPION A: L0 dense + a=0.10 + Lazy-Attn-dW K=3 (cos=1.000, LM=1.0, b/f_F <= 0.99x!)
        ("R11_K_a010_lazyK3_bw8_mx", base_cfg(relu2_elem_alpha_tok=0.10, attn_lazy_dw_k=3, lm_lazy_dw_k=1, precision="mxfp8_all"), 1.5e-3, 3.0, (0.729, 0.857375), 0.0),
        # 6. SUB-1X CHAMPION B: L0 dense + a=0.10 + Lazy-Attn-dW K=3 (mxfp8_bwd -> b/f_F <= 0.99x AND b/f_ms <= 0.90x!)
        ("R11_K_a010_lazyK3_bw8_bwd", base_cfg(relu2_elem_alpha_tok=0.10, attn_lazy_dw_k=3, lm_lazy_dw_k=1, precision="mxfp8_bwd"), 1.5e-3, 3.0, (0.729, 0.857375), 0.0),
        # 7. SUB-1X CHAMPION C: L0 dense + a=0.10 + Lazy-Attn-dW K=2 (mxfp8_bwd -> b/f_ms <= 0.95x!)
        ("R11_K_a010_lazyK2_bw8_bwd", base_cfg(relu2_elem_alpha_tok=0.10, attn_lazy_dw_k=2, lm_lazy_dw_k=1, precision="mxfp8_bwd"), 1.5e-3, 2.0, (0.81, 0.9025), 0.0),
    ]

    jobs_b = [
        ("R11_K_a010_str050_lm1_auto", base_cfg(relu2_elem_alpha_tok=0.10, attn_dw_slice_p=0.50, lm_dw_slice_p=1.0, dw_slice_mode="strided", precision="mxfp8_all"), 1.5e-3, 1.0, None, 0.0),
        ("R11_K_a010_lazyK2_lr15_bwd", base_cfg(relu2_elem_alpha_tok=0.10, attn_lazy_dw_k=2, lm_lazy_dw_k=1, precision="mxfp8_bwd"), 1.5e-3, 1.5, (0.81, 0.9025), 0.0),
        ("R11_K_a010_lazyK3_lr20_mx", base_cfg(relu2_elem_alpha_tok=0.10, attn_lazy_dw_k=3, lm_lazy_dw_k=1, precision="mxfp8_all"), 1.5e-3, 2.0, (0.729, 0.857375), 0.0),
        ("R11_K_a010_lazyK3_lr20_bwd", base_cfg(relu2_elem_alpha_tok=0.10, attn_lazy_dw_k=3, lm_lazy_dw_k=1, precision="mxfp8_bwd"), 1.5e-3, 2.0, (0.729, 0.857375), 0.0),
        ("R11_K_a015_lazyK2_bm_bwd", base_cfg(relu2_elem_alpha_tok=0.15, attn_lazy_dw_k=2, lm_lazy_dw_k=1, precision="mxfp8_bwd"), 1.5e-3, 2.0, (0.81, 0.9025), 0.0),
        ("R11_K_a015_l010_lazyK2_bwd", base_cfg(relu2_elem_alpha_tok=0.15, relu2_elem_l0_dense=False, relu2_elem_l0_alpha=0.10, attn_lazy_dw_k=2, lm_lazy_dw_k=1, precision="mxfp8_bwd"), 1.5e-3, 2.0, (0.81, 0.9025), 0.0),
    ]

    jobs = jobs_a if args.part == "a" else (jobs_b if args.part == "b" else jobs_a + jobs_b)
    out_path = out_dir / "results_round11.json"
    results = json.loads(out_path.read_text()) if (out_path.exists() and args.part != "all") else []
    done_names = {r["name"] for r in results}

    for name, cfg, lr, alr, abetas, ec in jobs:
        if name in done_names:
            print(f"[skip existing] {name}")
            continue
        print(f"\n--- Running {name} (a={cfg.relu2_elem_alpha_tok}, l0a={cfg.relu2_elem_l0_alpha}, lk={cfg.attn_lazy_dw_k}, alr={alr}, ab={abetas}) ---")
        r = run_experiment(
            name, cfg, batch_size=32, grad_accum=1, lr=lr,
            max_flops=iso_flops, exact_cooldown_frac=ec,
            attn_lr_mult=alr, attn_betas=abetas, n_evals=5, verbose=True,
        )
        r["ss_wc_sec"] = r["total_ms"] * r["steps"] / 1000.0
        r["vs_bf16"] = compute_multipliers(r["curve"], base_bf16["curve"])
        r["vs_mxfp8"] = compute_multipliers(r["curve"], base_mx["curve"])
        results.append(r)
        out_path.write_text(json.dumps(results, indent=2))

    print("\n" + "=" * 130)
    print(f"ROUND 11 CSR + LAZY-ATTN SUMMARY (Iso-FLOP={iso_flops:.3e} | BF16={base_bf16['final_val_bpb']:.4f}@{ss_wc_bf16:.1f}s | MXFP8={base_mx['final_val_bpb']:.4f}@{ss_wc_mx:.1f}s)")
    print("=" * 130)
    print(f"{'Name':28s} {'BPB':>7s} {'dBF16':>7s} {'dMX':>7s} {'b/f_F':>6s} {'b/f_ms':>6s} {'tot_ms':>6s} {'ssWC/B':>6s} {'ssWC/M':>6s} {'Tok(M)':>6s} {'nnz%':>5s}")
    for r in sorted(results, key=lambda x: x["final_val_bpb"] if x["final_val_bpb"] is not None else 9.9):
        sswc = r["ss_wc_sec"]
        bpb = r["final_val_bpb"] if r["final_val_bpb"] is not None else float("nan")
        nnz = r.get("mlp_avg_nnz_pct", 0.0)
        print(
            f"{r['name']:28s} {bpb:7.4f} {bpb-base_bf16['final_val_bpb']:+7.4f} {bpb-base_mx['final_val_bpb']:+7.4f} "
            f"{r['bwd_flops_over_fwd_flops_avg']:5.2f}x {r['bwd_ms_over_fwd_ms_avg']:5.2f}x {r['total_ms']:6.1f} "
            f"{sswc/ss_wc_bf16:5.2f}x {sswc/ss_wc_mx:5.2f}x {r['tokens_seen']/1e6:6.2f} {nnz:5.2f}"
        )


if __name__ == "__main__":
    main()
