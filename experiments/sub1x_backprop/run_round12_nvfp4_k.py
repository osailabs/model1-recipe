# ruff: noqa: E402
"""Round 12: Blackwell NVFP4 (F.scaled_mm 2-level epilogue + M=64 coalesced quant) + Family K + Exact-dX attn_dW!

Tests:
  1. Pure mxfp8_nvfp4_bwd (det vs SR) -> zero sparsity, isolates NVFP4 quality & speedup vs MXFP8-All!
  2. Family K (a=0.10, BLOCK_W=8, auto CSR/CSC, L0 dense) + mxfp8_nvfp4_bwd / nvfp4_bwd!
  3. Family K + Exact-dX / Exact-LM (lm_dw_slice_p=1.0!) attention-dW (str050, str033, top_local 0.50/0.35)!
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

    def cfg_k(**kw) -> Sub1xConfig:
        d = dict(
            d_model=512, n_layers=8, n_heads=8, ff_dim=1536, act="relu2", seq_len=512,
            use_fused_qkv_rope=True, use_zero_z_relu2=True, dw_slice_bf16=True,
            relu2_elem_sparse=True, relu2_elem_kernel="auto", relu2_elem_block_w=8,
            relu2_elem_l0_dense=True, relu2_elem_cutoff=0.025, relu2_elem_cutoff_l0=0.025,
        )
        d.update(kw)
        return Sub1xConfig(**d)

    jobs_a = [
        # 1. Pure Blackwell MXFP8-fwd + NVFP4-bwd (ZERO sparsity — verifies cos=0.991 quality & speedup!)
        ("R12_mxnv4_det_base", cfg_k(relu2_elem_sparse=False, precision="mxfp8_nvfp4_bwd"), 1.5e-3, 0.0),
        # 2. Pure MXFP8-fwd + NVFP4-SR-bwd (checks if stochastic rounding on dW helps!)
        ("R12_mxnv4_sr_base", cfg_k(relu2_elem_sparse=False, precision="mxfp8_nvfp4_sr_bwd"), 1.5e-3, 0.0),
        # 3. Family K (a=0.10, L0 dense, ZERO attn skip!) + MXFP8-fwd + NVFP4-bwd!
        ("R12_K_a010_mxnv4", cfg_k(relu2_elem_alpha_tok=0.10, precision="mxfp8_nvfp4_bwd"), 1.5e-3, 0.0),
        # 4. Family K (a=0.10, L0 dense, ZERO attn skip!) + BF16-fwd + NVFP4-bwd (check b/f_ms <= 1.00x!)
        ("R12_K_a010_nv4bwd", cfg_k(relu2_elem_alpha_tok=0.10, precision="nvfp4_bwd"), 1.5e-3, 0.0),
        # 5. Family K (a=0.10) + Exact-LM str050 attn-only (100% layers updated every step, emb cos=0.998!)
        ("R12_K_a010_str050_lm1_mxnv4", cfg_k(relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.035, attn_dw_slice_p=0.50, lm_dw_slice_p=1.0, dw_slice_mode="strided", precision="mxfp8_nvfp4_bwd"), 1.5e-3, 0.0),
        # 6. Family K (a=0.10) + Exact-LM top_local 0.50 attn-only (wqkv cos=0.930!, BF16 slice dW!)
        ("R12_K_a010_top50_lm1_mxnv4", cfg_k(relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.035, attn_dw_slice_p=0.50, lm_dw_slice_p=1.0, dw_slice_mode="top_local", precision="mxfp8_nvfp4_bwd"), 1.5e-3, 0.0),
    ]

    jobs_b = [
        # Push b/f_F strictly <= 0.99x even at D=512 (L0 dense, LM=1.0)!
        ("R12_K_a010_str033_lm1_mxnv4", cfg_k(relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.045, attn_dw_slice_p=0.33, lm_dw_slice_p=1.0, dw_slice_mode="strided", precision="mxfp8_nvfp4_bwd"), 1.5e-3, 0.0),
        ("R12_K_a010_top35_lm1_mxnv4", cfg_k(relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.045, attn_dw_slice_p=0.35, lm_dw_slice_p=1.0, dw_slice_mode="top_local", precision="mxfp8_nvfp4_bwd"), 1.5e-3, 0.0),
        ("R12_K_a015_str050_lm1_mxnv4", cfg_k(relu2_elem_alpha_tok=0.15, relu2_elem_cutoff=0.045, attn_dw_slice_p=0.50, lm_dw_slice_p=1.0, dw_slice_mode="strided", precision="mxfp8_nvfp4_bwd"), 1.5e-3, 0.0),
        ("R12_K_a010_str050_lm1_nv4bwd", cfg_k(relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.035, attn_dw_slice_p=0.50, lm_dw_slice_p=1.0, dw_slice_mode="strided", precision="nvfp4_bwd"), 1.5e-3, 0.0),
        ("R12_K_a010_top50_lm1_nv4bwd", cfg_k(relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.035, attn_dw_slice_p=0.50, lm_dw_slice_p=1.0, dw_slice_mode="top_local", precision="nvfp4_bwd"), 1.5e-3, 0.0),
        ("R12_K_a010_top25ht_lm1_mxnv4", cfg_k(relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.035, attn_dw_slice_p=0.50, lm_dw_slice_p=1.0, dw_slice_mode="top_local_ht", precision="mxfp8_nvfp4_bwd"), 1.5e-3, 0.0),
    ]

    jobs = jobs_a if args.part == "a" else (jobs_b if args.part == "b" else jobs_a + jobs_b)
    out_path = out_dir / "results_round12.json"
    results = json.loads(out_path.read_text()) if (out_path.exists() and args.part != "all") else []
    done = {r["name"] for r in results}

    for name, cfg, lr, ec in jobs:
        if name in done:
            print(f"[skip existing] {name}")
            continue
        print(f"\n--- Running {name} (prec={cfg.precision}, sp={cfg.relu2_elem_sparse}, a={cfg.relu2_elem_alpha_tok}, adw={cfg.attn_dw_slice_p}, md={cfg.dw_slice_mode}) ---")
        r = run_experiment(
            name, cfg, batch_size=32, grad_accum=1, lr=lr,
            max_flops=iso_flops, exact_cooldown_frac=ec, n_evals=5, verbose=True,
        )
        r["ss_wc_sec"] = r["total_ms"] * r["steps"] / 1000.0
        r["vs_bf16"] = compute_multipliers(r["curve"], base_bf16["curve"])
        r["vs_mxfp8"] = compute_multipliers(r["curve"], base_mx["curve"])
        results.append(r)
        out_path.write_text(json.dumps(results, indent=2))

    print("\n" + "=" * 130)
    print(f"ROUND 12 NVFP4 + FAMILY K SUMMARY (Iso-FLOP={iso_flops:.3e} | BF16={base_bf16['final_val_bpb']:.4f}@{ss_wc_bf16:.1f}s | MXFP8={base_mx['final_val_bpb']:.4f}@{ss_wc_mx:.1f}s)")
    print("=" * 130)
    print(f"{'Name':30s} {'BPB':>7s} {'dBF16':>7s} {'dMX':>7s} {'b/f_F':>6s} {'b/f_ms':>6s} {'fwd':>5s} {'bwd':>5s} {'tot':>5s} {'Tok(M)':>6s} {'nnz%':>5s} {'hit%':>5s}")
    for r in sorted(results, key=lambda x: x["final_val_bpb"] if x["final_val_bpb"] is not None else 9.9):
        bpb = r["final_val_bpb"] if r["final_val_bpb"] is not None else float("nan")
        print(
            f"{r['name']:30s} {bpb:7.4f} {bpb-base_bf16['final_val_bpb']:+7.4f} {bpb-base_mx['final_val_bpb']:+7.4f} "
            f"{r['bwd_flops_over_fwd_flops_avg']:5.3f}x {r['bwd_ms_over_fwd_ms_avg']:5.3f}x "
            f"{r['fwd_ms']:5.2f} {r['bwd_ms']:5.2f} {r['total_ms']:5.2f} "
            f"{r['tokens_seen']/1e6:6.2f} {r.get('mlp_avg_nnz_pct',0):5.2f} {r.get('mlp_sparse_hit_rate',0)*100:5.1f}"
        )


if __name__ == "__main__":
    main()
