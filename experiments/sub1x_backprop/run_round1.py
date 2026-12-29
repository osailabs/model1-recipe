# ruff: noqa: E402
"""Round 1: Rapid Iso-FLOP (1.607P FLOPs) Screen Across All 7 Mechanism Families."""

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
    r0 = json.loads((out_dir / "results_round0.json").read_text())
    # Exact best steelman baseline: compiled BF16 ReLU^2 at lr=0.0015
    base_bf16 = next(r for r in r0 if r["name"].startswith("r0_relu2_lr") and abs(r["lr"] - 0.0015) < 1e-6)
    base_mx = next(r for r in r0 if r["name"].startswith("r0_relu2_mxfp8all") and abs(r["lr"] - 0.0015) < 1e-6)
    iso_flops = float(base_bf16["cum_flops"])
    print(f"Baseline BF16: bpb={base_bf16['final_val_bpb']:.4f} flops={iso_flops:.3e} wc={base_bf16['cum_wallclock_sec']:.2f}s")
    print(f"Baseline MXFP8: bpb={base_mx['final_val_bpb']:.4f} flops={base_mx['cum_flops']:.3e} wc={base_mx['cum_wallclock_sec']:.2f}s")

    def base_cfg(**kw) -> Sub1xConfig:
        d = dict(d_model=512, n_layers=8, n_heads=8, ff_dim=1536, act="relu2", seq_len=512)
        d.update(kw)
        return Sub1xConfig(**d)

    # (name, cfg, lr, exact_warmup_frac, exact_cooldown_frac)
    candidates = [
        # --- Family A: BackDrop / Cyclic Stratified Skip-Block Backward ---
        ("A1_backdrop_cyc_0.40_s1", base_cfg(backdrop_mode="cyclic", backdrop_p=0.40, backdrop_scale="1.0"), 1.5e-3, 0.0, 0.0),
        ("A2_backdrop_cyc_0.50_s1", base_cfg(backdrop_mode="cyclic", backdrop_p=0.50, backdrop_scale="1.0"), 1.5e-3, 0.0, 0.0),
        ("A3_backdrop_cyc_0.40_ends", base_cfg(backdrop_mode="cyclic_keep_ends", backdrop_p=0.40, backdrop_scale="1.0"), 1.5e-3, 0.0, 0.0),
        ("A4_backdrop_bern_0.40_s1", base_cfg(backdrop_mode="bernoulli", backdrop_p=0.40, backdrop_scale="1.0"), 1.5e-3, 0.0, 0.0),
        ("A5_backdrop_cyc_0.40_isqrt", base_cfg(backdrop_mode="cyclic", backdrop_p=0.40, backdrop_scale="inv_sqrt_p"), 1.5e-3, 0.0, 0.0),
        ("A6_backdrop_cyc_mlp_0.25", base_cfg(backdrop_mode="cyclic_mlp", backdrop_p=0.25, backdrop_scale="1.0"), 1.5e-3, 0.0, 0.0),

        # --- Family B: Horvitz-Thompson Token-Sparse Backward ---
        ("B1_tok_ht_0.30_qkv", base_cfg(toksparse_mode="ht_priority", toksparse_p=0.30, toksparse_scope="head_mlp_wo_qkv", toksparse_top_frac=0.5), 1.5e-3, 0.0, 0.0),
        ("B2_tok_ht_0.35_qkv", base_cfg(toksparse_mode="ht_priority", toksparse_p=0.35, toksparse_scope="head_mlp_wo_qkv", toksparse_top_frac=0.5), 1.5e-3, 0.0, 0.0),
        ("B3_tok_topk_0.30_qkv", base_cfg(toksparse_mode="topk", toksparse_p=0.30, toksparse_scope="head_mlp_wo_qkv"), 1.5e-3, 0.0, 0.0),
        ("B4_tok_ht_0.30_wo", base_cfg(toksparse_mode="ht_priority", toksparse_p=0.30, toksparse_scope="head_mlp_wo", toksparse_top_frac=0.5), 1.5e-3, 0.0, 0.0),
        ("B5_tok_ht_0.35_qkv_t08", base_cfg(toksparse_mode="ht_priority", toksparse_p=0.35, toksparse_scope="head_mlp_wo_qkv", toksparse_top_frac=0.8), 1.5e-3, 0.0, 0.0),
        ("B6_tok_unif_0.30_qkv", base_cfg(toksparse_mode="uniform", toksparse_p=0.30, toksparse_scope="head_mlp_wo_qkv"), 1.5e-3, 0.0, 0.0),
        ("B7_tok_ht_0.45_qkv_cd10", base_cfg(toksparse_mode="ht_priority", toksparse_p=0.45, toksparse_scope="head_mlp_wo_qkv", toksparse_top_frac=0.5), 1.5e-3, 0.0, 0.10),

        # --- Family C: ReLU^2 Neuron-Sparse MLP Backward ---
        ("C1_nsparse_topk_0.25", base_cfg(neuronsparse_mode="topk", neuronsparse_p=0.25), 1.5e-3, 0.0, 0.0),
        ("C2_nsparse_topk_0.35", base_cfg(neuronsparse_mode="topk", neuronsparse_p=0.35), 1.5e-3, 0.0, 0.0),
        ("C3_nsparse_unif_0.30", base_cfg(neuronsparse_mode="uniform", neuronsparse_p=0.30), 1.5e-3, 0.0, 0.0),
        ("C4_nsparse_0.35_tok_0.50", base_cfg(neuronsparse_mode="topk", neuronsparse_p=0.35, toksparse_mode="ht_priority", toksparse_p=0.50, toksparse_scope="head_mlp_wo"), 1.5e-3, 0.0, 0.0),

        # --- Family D: Asymmetric Blackwell Precision (Quality check!) ---
        ("D1_mxfp8_bwd", base_cfg(precision="mxfp8_bwd"), 1.5e-3, 0.0, 0.0),
        ("D2_nvfp4_sr_bwd", base_cfg(precision="nvfp4_sr_bwd"), 1.5e-3, 0.0, 0.0),
        ("D3_nvfp4_det_bwd", base_cfg(precision="nvfp4_bwd"), 1.5e-3, 0.0, 0.0),

        # --- Family E: Low-Rank Projected Subspace Backward ---
        ("E1_sub_power1_r64_all", base_cfg(subspace_mode="power1", subspace_rank=64, subspace_scope="all_linear", subspace_update_every=1), 1.5e-3, 0.0, 0.0),
        ("E2_sub_power1_r64_e4", base_cfg(subspace_mode="power1", subspace_rank=64, subspace_scope="all_linear", subspace_update_every=4), 1.5e-3, 0.0, 0.0),
        ("E3_sub_rand_r64_e4", base_cfg(subspace_mode="rand_orth", subspace_rank=64, subspace_scope="all_linear", subspace_update_every=4), 1.5e-3, 0.0, 0.0),

        # --- Family F: Staggered dW & Local Aux Head ---
        ("F1_stagger_dw_tok0.25", base_cfg(stagger_dw_mode="token_sub", stagger_dw_p=0.25), 1.5e-3, 0.0, 0.0),
        ("F2_stagger_dw_cyc0.5_tok0.5", base_cfg(stagger_dw_mode="layer_cyclic", stagger_dw_p=0.5, toksparse_mode="ht_priority", toksparse_p=0.5, toksparse_scope="head_mlp_wo"), 1.5e-3, 0.0, 0.0),
        ("F3_local_aux_every4", base_cfg(local_aux_every=4, local_aux_dim=128, local_aux_weight=0.5), 1.5e-3, 0.0, 0.0),

        # --- Family G: Looped Transformer Phantom / Truncated BPTT ---
        ("G0_loop_2x4_fullbptt", base_cfg(n_layers=2, loop_passes=4, phantom_k_bwd=0), 1.5e-3, 0.0, 0.0),
        ("G1_loop_2x4_phantom_k2", base_cfg(n_layers=2, loop_passes=4, phantom_k_bwd=2), 1.5e-3, 0.0, 0.0),
        ("G2_loop_2x4_phantom_k1", base_cfg(n_layers=2, loop_passes=4, phantom_k_bwd=1), 1.5e-3, 0.0, 0.0),
        ("G3_loop_2x4_randspan_k2", base_cfg(n_layers=2, loop_passes=4, phantom_k_bwd=2, phantom_rand_span=True), 1.5e-3, 0.0, 0.0),
        ("G4_loop_4x2_phantom_k1", base_cfg(n_layers=4, loop_passes=2, phantom_k_bwd=1), 1.5e-3, 0.0, 0.0),
    ]

    results = []
    out_path = out_dir / "results_round1.json"
    for name, cfg, lr, ew, ec in candidates:
        print(f"\n--- Running {name} ---")
        r = run_experiment(
            name, cfg, batch_size=32, grad_accum=1, lr=lr,
            max_flops=iso_flops, exact_warmup_frac=ew, exact_cooldown_frac=ec,
            n_evals=5, verbose=True,
        )
        m_bf16 = compute_multipliers(r["curve"], base_bf16["curve"])
        m_mx = compute_multipliers(r["curve"], base_mx["curve"])
        r["vs_bf16"] = m_bf16
        r["vs_mxfp8"] = m_mx
        results.append(r)
        # Incremental save so no progress is ever lost!
        out_path.write_text(json.dumps(results, indent=2))

    print("\n" + "=" * 120)
    print(f"ROUND 1 SUMMARY (Iso-FLOP = {iso_flops:.3e} vs BF16={base_bf16['final_val_bpb']:.4f} @ {base_bf16['cum_wallclock_sec']:.1f}s)")
    print("=" * 120)
    print(f"{'Name':28s} {'BPB':>7s} {'dBPB':>7s} {'b/f_F':>6s} {'b/f_ms':>6s} {'M_FLOP':>7s} {'M_WC':>7s} {'Tok(M)':>6s} {'WC(s)':>6s} {'VRAM':>6s}")
    for r in sorted(results, key=lambda x: x["final_val_bpb"] if x["final_val_bpb"] is not None else 99.0):
        bpb = r["final_val_bpb"] or 99.0
        dbpb = bpb - base_bf16["final_val_bpb"]
        mf = r["vs_bf16"]["m_flop"]
        mw = r["vs_bf16"]["m_wallclock"]
        mf_s = f"{mf:.3f}x" if mf is not None else "  N/A "
        mw_s = f"{mw:.3f}x" if mw is not None else "  N/A "
        print(
            f"{r['name']:28s} {bpb:7.4f} {dbpb:+7.4f} "
            f"{r['bwd_flops_over_fwd_flops_avg']:5.2f}x {r['bwd_ms_over_fwd_ms_avg']:5.2f}x "
            f"{mf_s:>7s} {mw_s:>7s} {r['tokens_seen']/1e6:6.2f} {r['cum_wallclock_sec']:6.1f} {r['peak_vram_mb']:6.0f}"
        )


if __name__ == "__main__":
    main()
