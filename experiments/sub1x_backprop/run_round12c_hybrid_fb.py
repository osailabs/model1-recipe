# ruff: noqa: E402
"""Round 12c: Hybrid Family K + NS25-Fallback (best of both worlds!) + Exact-LM attn_dW!

Discovered in Round 12b:
  - NS25 (L0 dense) beat Family K by -13.0 mBPB in dense steps 0..400 (0.8732 vs 0.8862) and runs 0.65ms on >2.5% nnz spikes!
  - Family K (L0 dense) crushed NS25 by -12.2 mBPB once ReLU^2 hits 98% sparsity (0.7126 vs 0.7248 at 19.99M vs 19.96M tok)!
  - Hybrid K + NS25-Fallback (relu2_elem_ns_fallback_p=0.25) uses NS25 NVFP4-SR whenever nnz > cutoff and exact BF16 CSR/CSC otherwise!
  - Also tests top35 (wqkv cos=0.87+) vs str033 (b/f_F <= 0.99x AND b/f_ms <= 1.00x at D=512!).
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

    def cfg_c(**kw) -> Sub1xConfig:
        d = dict(
            d_model=512, n_layers=8, n_heads=8, ff_dim=1536, act="relu2", seq_len=512,
            use_fused_qkv_rope=True, use_zero_z_relu2=True, dw_slice_bf16=True,
            lm_bwd_mxfp8=True,
            relu2_elem_sparse=True, relu2_elem_kernel="auto", relu2_elem_block_w=8,
            relu2_elem_l0_dense=True, relu2_elem_cutoff=0.025, relu2_elem_cutoff_l0=0.025,
            relu2_elem_alpha_tok=0.10, relu2_elem_ns_fallback_p=0.25,
        )
        d.update(kw)
        return Sub1xConfig(**d)

    jobs = [
        ("R12c_K_fb25_mxnv4sr_lm8", cfg_c(precision="mxfp8_nvfp4_sr_bwd"), 1.5e-3, 0.0),
        ("R12c_K_a010_str033_nv4sr", cfg_c(relu2_elem_cutoff=0.040, relu2_elem_ns_fallback_p=1.0, attn_dw_slice_p=0.33, lm_dw_slice_p=1.0, dw_slice_mode="strided", precision="nvfp4_sr_bwd"), 1.5e-3, 0.0),
        ("R12c_K_fb25_str033_nv4sr", cfg_c(relu2_elem_cutoff=0.040, attn_dw_slice_p=0.33, lm_dw_slice_p=1.0, dw_slice_mode="strided", precision="nvfp4_sr_bwd"), 1.5e-3, 0.0),
        ("R12c_K_fb25_str050_mxnv4sr", cfg_c(relu2_elem_cutoff=0.035, attn_dw_slice_p=0.50, lm_dw_slice_p=1.0, dw_slice_mode="strided", precision="mxfp8_nvfp4_sr_bwd"), 1.5e-3, 0.0),
    ]

    out_path = out_dir / "results_round12c.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else []
    done = {r["name"] for r in results}

    for name, cfg, lr, ec in jobs:
        if name in done:
            print(f"[skip] {name}")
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

    print("\n=== ROUND 12c SUMMARY ===")
    for r in sorted(results, key=lambda x: x["final_val_bpb"]):
        print(
            f"  {r['name']:28s} bpb={r['final_val_bpb']:.4f} (dB={(r['final_val_bpb']-base_bf16['final_val_bpb'])*1000:+.1f}m) "
            f"| b/f_F={r['bwd_flops_over_fwd_flops_avg']:.3f}x b/f_ms={r['bwd_ms_over_fwd_ms_avg']:.3f}x "
            f"fwd={r['fwd_ms']:.2f} bwd={r['bwd_ms']:.2f} tot={r['total_ms']:.2f}ms wc={r['cum_wallclock_sec']:.1f}s "
            f"tok={r['tokens_seen']/1e6:.2f}M nnz={r.get('mlp_avg_nnz_pct',0):.2f}% hit={r.get('mlp_sparse_hit_rate',0)*100:.1f}%"
        )


if __name__ == "__main__":
    main()
