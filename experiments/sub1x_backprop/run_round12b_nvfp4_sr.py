# ruff: noqa: E402
"""Round 12b: Blackwell NVFP4-SR + LM_head MXFP8 (arXiv:2509.25149) + Family K vs NS25 + Exact-LM attn_dW!

Directly fixes the +25.9 mBPB deterministic NVFP4 bias diagnosed in diag_r12_speed_and_nvfp4.py:
  - Stochastic rounding on ALL backward dW matrices (including dense L0 MLP via USE_SR_T!)
  - Keep tied LM_head / tok_emb backward in MXFP8 (lm_bwd_mxfp8=True, only +0.39ms, kills 0.9928 -> 0.9993 dX!)
  - Compare Family K (exact BF16 CSR/CSC on L1-L7) vs NS25 (4.70ms in NVFP4!)
  - Verify strict b/f_F <= 1.00x AND b/f_ms <= 1.00x at D=512 with str033 + Family K + BF16 fwd + NVFP4-SR bwd!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from bench import compute_multipliers, run_experiment
from methods import Sub1xConfig, estimate_step_flops


def main():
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

    def cfg_b(**kw) -> Sub1xConfig:
        d = dict(
            d_model=512, n_layers=8, n_heads=8, ff_dim=1536, act="relu2", seq_len=512,
            use_fused_qkv_rope=True, use_zero_z_relu2=True, dw_slice_bf16=True,
            lm_bwd_mxfp8=True,
            relu2_elem_sparse=True, relu2_elem_kernel="auto", relu2_elem_block_w=8,
            relu2_elem_l0_dense=True, relu2_elem_cutoff=0.025, relu2_elem_cutoff_l0=0.025,
        )
        d.update(kw)
        return Sub1xConfig(**d)

    jobs = [
        # 1. Pure MXFP8-fwd + NVFP4-SR-bwd + LM_head MXFP8 (zero sparsity — checks gap closure vs 0.6356!)
        ("R12b_mxnv4sr_lm8_base", cfg_b(relu2_elem_sparse=False, precision="mxfp8_nvfp4_sr_bwd"), 1.5e-3, 0.0),
        # 2. Family K (a=0.10, L0 dense, cut=0.025) + MXFP8-fwd + NVFP4-SR-bwd + LM_head MXFP8!
        ("R12b_K_a010_mxnv4sr_lm8", cfg_b(relu2_elem_alpha_tok=0.10, precision="mxfp8_nvfp4_sr_bwd"), 1.5e-3, 0.0),
        # 3. NS-0.25 (L0 dense) + MXFP8-fwd + NVFP4-SR-bwd + LM_head MXFP8 (fastest L1-L7 = 4.70ms!)
        ("R12b_NS25_mxnv4sr_lm8", cfg_b(relu2_elem_sparse=False, neuronsparse_mode="topk", neuronsparse_p=0.25, ns_l0_p=1.0, precision="mxfp8_nvfp4_sr_bwd"), 1.5e-3, 0.0),
        # 4. Family K (a=0.10, cut=0.035) + top_local 0.50 attn-only (wqkv cos=0.930, LM=1.0 MXFP8!) + MXFP8-fwd + NVFP4-SR-bwd!
        ("R12b_K_a010_top50_mxnv4sr_lm8", cfg_b(relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.035, attn_dw_slice_p=0.50, lm_dw_slice_p=1.0, dw_slice_mode="top_local", precision="mxfp8_nvfp4_sr_bwd"), 1.5e-3, 0.0),
        # 5. Family K (a=0.10, cut=0.045) + str033 attn-only (LM=1.0 MXFP8!) + BF16-fwd + NVFP4-SR-bwd (target: b/f_F <= 1.00 AND b/f_ms <= 1.00!)
        ("R12b_K_a010_str033_nv4sr_lm8", cfg_b(relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.045, attn_dw_slice_p=0.33, lm_dw_slice_p=1.0, dw_slice_mode="strided", precision="nvfp4_sr_bwd"), 1.5e-3, 0.0),
    ]

    # Quick sanity print of dense FLOP ratio
    for nm, cfg, _, _ in jobs:
        fl = estimate_step_flops(cfg, 32, 512, exact_mode=False, grad_accum=1)
        print(f"  plan {nm:32s}: dense_b/f={fl['bwd_to_fwd']:.3f}x (before Family K subtraction)")

    out_path = out_dir / "results_round12b.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else []
    done = {r["name"] for r in results}

    for name, cfg, lr, ec in jobs:
        if name in done:
            print(f"[skip existing] {name}")
            continue
        print(f"\n--- Running {name} ---")
        r = run_experiment(
            name, cfg, batch_size=32, grad_accum=1, lr=lr,
            max_flops=iso_flops, exact_cooldown_frac=ec, n_evals=5, verbose=True,
        )
        r["ss_wc_sec"] = r["total_ms"] * r["steps"] / 1000.0
        r["vs_bf16"] = compute_multipliers(r["curve"], base_bf16["curve"])
        r["vs_mxfp8"] = compute_multipliers(r["curve"], base_mx["curve"])
        results.append(r)
        out_path.write_text(json.dumps(results, indent=2))

    print("\n" + "=" * 135)
    print(f"ROUND 12b NVFP4-SR + LM-MXFP8 SUMMARY (Iso-FLOP={iso_flops:.3e} | BF16={base_bf16['final_val_bpb']:.4f}@{ss_wc_bf16:.1f}s | MXFP8={base_mx['final_val_bpb']:.4f}@{ss_wc_mx:.1f}s)")
    print("=" * 135)
    print(f"{'Name':32s} {'BPB':>7s} {'dBF16':>7s} {'dMX':>7s} {'b/f_F':>6s} {'b/f_ms':>6s} {'fwd':>5s} {'bwd':>5s} {'tot':>5s} {'wc(s)':>5s} {'TokM':>5s} {'nnz%':>5s} {'hit%':>5s}")
    for r in sorted(results, key=lambda x: x["final_val_bpb"] if x["final_val_bpb"] is not None else 9.9):
        bpb = r["final_val_bpb"] if r["final_val_bpb"] is not None else float("nan")
        print(
            f"{r['name']:32s} {bpb:7.4f} {bpb-base_bf16['final_val_bpb']:+7.4f} {bpb-base_mx['final_val_bpb']:+7.4f} "
            f"{r['bwd_flops_over_fwd_flops_avg']:5.3f}x {r['bwd_ms_over_fwd_ms_avg']:5.3f}x "
            f"{r['fwd_ms']:5.2f} {r['bwd_ms']:5.2f} {r['total_ms']:5.2f} {r['cum_wallclock_sec']:5.1f} "
            f"{r['tokens_seen']/1e6:5.2f} {r.get('mlp_avg_nnz_pct',0):5.2f} {r.get('mlp_sparse_hit_rate',0)*100:5.1f}"
        )


if __name__ == "__main__":
    main()
