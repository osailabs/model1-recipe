# ruff: noqa: E402
"""Round 1b: Fixed BackDrop (A1-A6), Subspace (E1-E3), Staggered dW / Aux (F1-F3),
Looped Phantom BPTT (G0-G4), and Ultra-Sparse ReLU^2 NeuronSparse (C0, C5)."""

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
    base_bf16 = next(r for r in r0 if r["name"].startswith("r0_relu2_lr") and abs(r["lr"] - 0.0015) < 1e-6)
    base_mx = next(r for r in r0 if r["name"].startswith("r0_relu2_mxfp8all") and abs(r["lr"] - 0.0015) < 1e-6)
    iso_flops = float(base_bf16["cum_flops"])

    def base_cfg(**kw) -> Sub1xConfig:
        d = dict(d_model=512, n_layers=8, n_heads=8, ff_dim=1536, act="relu2", seq_len=512)
        d.update(kw)
        return Sub1xConfig(**d)

    candidates = [
        # --- Fixed Family A: BackDrop (residual identity now preserved!) ---
        ("A1f_backdrop_cyc_0.40_s1", base_cfg(backdrop_mode="cyclic", backdrop_p=0.40, backdrop_scale="1.0"), 1.5e-3, 0.0, 0.0),
        ("A2f_backdrop_cyc_0.50_s1", base_cfg(backdrop_mode="cyclic", backdrop_p=0.50, backdrop_scale="1.0"), 1.5e-3, 0.0, 0.0),
        ("A3f_backdrop_cyc_0.38_ends", base_cfg(backdrop_mode="cyclic_keep_ends", backdrop_p=0.38, backdrop_scale="1.0"), 1.5e-3, 0.0, 0.0),
        ("A4f_backdrop_bern_0.40_s1", base_cfg(backdrop_mode="bernoulli", backdrop_p=0.40, backdrop_scale="1.0"), 1.5e-3, 0.0, 0.0),
        ("A5f_backdrop_cyc_0.40_isqrt", base_cfg(backdrop_mode="cyclic", backdrop_p=0.40, backdrop_scale="inv_sqrt_p"), 1.5e-3, 0.0, 0.0),
        ("A6f_backdrop_cyc_mlp_0.25", base_cfg(backdrop_mode="cyclic_mlp", backdrop_p=0.25, backdrop_scale="1.0"), 1.5e-3, 0.0, 0.0),
        ("A7f_backdrop_cyc_0.25_s1", base_cfg(backdrop_mode="cyclic", backdrop_p=0.25, backdrop_scale="1.0"), 1.5e-3, 0.0, 0.0),

        # --- Ultra-sparse Family C follow-up (since C1=0.25 beat baseline by -9.1 mBPB!) ---
        ("C0_nsparse_topk_0.15", base_cfg(neuronsparse_mode="topk", neuronsparse_p=0.15), 1.5e-3, 0.0, 0.0),
        ("C5_nsparse_topk_0.10", base_cfg(neuronsparse_mode="topk", neuronsparse_p=0.10), 1.5e-3, 0.0, 0.0),
        ("C6_nsparse_topk_0.20", base_cfg(neuronsparse_mode="topk", neuronsparse_p=0.20), 1.5e-3, 0.0, 0.0),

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
    out_path = out_dir / "results_round1b.json"
    for name, cfg, lr, ew, ec in candidates:
        print(f"\n--- Running {name} ---")
        r = run_experiment(
            name, cfg, batch_size=32, grad_accum=1, lr=lr,
            max_flops=iso_flops, exact_warmup_frac=ew, exact_cooldown_frac=ec,
            n_evals=5, verbose=True,
        )
        r["vs_bf16"] = compute_multipliers(r["curve"], base_bf16["curve"])
        r["vs_mxfp8"] = compute_multipliers(r["curve"], base_mx["curve"])
        results.append(r)
        out_path.write_text(json.dumps(results, indent=2))

    print("\n" + "=" * 120)
    print(f"ROUND 1B SUMMARY (Iso-FLOP = {iso_flops:.3e} vs BF16={base_bf16['final_val_bpb']:.4f} @ {base_bf16['cum_wallclock_sec']:.1f}s)")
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
