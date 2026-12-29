# ruff: noqa: E402
"""Round 2: HeadSparse-Bwd + NeuronSparse-Bwd Upgrades + Compound Sub-1x Winners (Iso-FLOP = 1.607P)."""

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
    iso_flops = float(base_bf16["cum_flops"])

    def base_cfg(**kw) -> Sub1xConfig:
        d = dict(
            d_model=512, n_layers=8, n_heads=8, ff_dim=1536, act="relu2", seq_len=512,
            use_fused_qkv_rope=True, use_zero_z_relu2=True,
        )
        d.update(kw)
        return Sub1xConfig(**d)

    # First run our EVEN STRONGER Blackwell steelman: fused MXFP8 all (exact full backprop)
    print("\n--- Running R2_base_mxfp8all_fused (Super-Steelman!) ---")
    base_mx_fused = run_experiment(
        "R2_base_mxfp8all_fused", base_cfg(precision="mxfp8_all"),
        batch_size=32, grad_accum=1, lr=1.5e-3, max_flops=iso_flops, n_evals=5, verbose=True,
    )
    base_mx_fused["vs_bf16"] = compute_multipliers(base_mx_fused["curve"], base_bf16["curve"])

    candidates = [
        # --- Family C2 (Invention 1): HeadSparse-Bwd ablations ---
        ("H1_hs_0.50_topk", base_cfg(headsparse_mode="topk", headsparse_p=0.50), 1.5e-3, 0.0, 0.0),
        ("H2_hs_0.50_cyc1", base_cfg(headsparse_mode="topk_cyc1", headsparse_p=0.50), 1.5e-3, 0.0, 0.0),
        ("H3_hs_0.50_xwo", base_cfg(headsparse_mode="topk_x_wo", headsparse_p=0.50), 1.5e-3, 0.0, 0.0),
        ("H4_hs_0.50_unif", base_cfg(headsparse_mode="uniform", headsparse_p=0.50), 1.5e-3, 0.0, 0.0),
        ("H5_hs_0.375_topk", base_cfg(headsparse_mode="topk", headsparse_p=0.375), 1.5e-3, 0.0, 0.0),
        ("H6_hs_0.25_topk", base_cfg(headsparse_mode="topk", headsparse_p=0.25), 1.5e-3, 0.0, 0.0),

        # --- Family C: NeuronSparse scoring / diversity / LR / MXFP8 ablations ---
        ("N1_ns_0.25_l2_zeroz", base_cfg(neuronsparse_mode="topk", neuronsparse_p=0.25, neuronsparse_score="h_l2"), 1.5e-3, 0.0, 0.0),
        ("N2_ns_0.25_l2_x_w2", base_cfg(neuronsparse_mode="topk", neuronsparse_p=0.25, neuronsparse_score="h_l2_x_w2"), 1.5e-3, 0.0, 0.0),
        ("N3_ns_0.25_l1", base_cfg(neuronsparse_mode="topk", neuronsparse_p=0.25, neuronsparse_score="h_l1"), 1.5e-3, 0.0, 0.0),
        ("N4_ns_0.25_cyc15", base_cfg(neuronsparse_mode="topk_cyc", neuronsparse_p=0.25, neuronsparse_cyc_frac=0.15), 1.5e-3, 0.0, 0.0),
        ("N5_ns_0.25_lr2e3", base_cfg(neuronsparse_mode="topk", neuronsparse_p=0.25), 2.0e-3, 0.0, 0.0),
        ("N6_ns_0.25_mxfp8all", base_cfg(neuronsparse_mode="topk", neuronsparse_p=0.25, precision="mxfp8_all"), 1.5e-3, 0.0, 0.0),

        # --- Compound Sub-1x Candidates (HeadSparse x NeuronSparse x MXFP8 x Exact Tail) ---
        ("X1_hs0.50_ns0.25_bf16", base_cfg(headsparse_mode="topk", headsparse_p=0.50, neuronsparse_mode="topk", neuronsparse_p=0.25), 1.5e-3, 0.0, 0.0),
        ("X2_hs0.50_ns0.25_mxfp8bwd", base_cfg(headsparse_mode="topk", headsparse_p=0.50, neuronsparse_mode="topk", neuronsparse_p=0.25, precision="mxfp8_bwd"), 1.5e-3, 0.0, 0.0),
        ("X3_hs0.50_ns0.25_mxfp8all", base_cfg(headsparse_mode="topk", headsparse_p=0.50, neuronsparse_mode="topk", neuronsparse_p=0.25, precision="mxfp8_all"), 1.5e-3, 0.0, 0.0),
        ("X4_hs0.50_ns0.20_mxfp8all", base_cfg(headsparse_mode="topk", headsparse_p=0.50, neuronsparse_mode="topk", neuronsparse_p=0.20, precision="mxfp8_all"), 1.5e-3, 0.0, 0.0),
        ("X5_hs0.50_ns0.35_mxfp8all", base_cfg(headsparse_mode="topk", headsparse_p=0.50, neuronsparse_mode="topk", neuronsparse_p=0.35, precision="mxfp8_all"), 1.5e-3, 0.0, 0.0),
        ("X6_hs0.375_ns0.20_mxfp8all", base_cfg(headsparse_mode="topk", headsparse_p=0.375, neuronsparse_mode="topk", neuronsparse_p=0.20, precision="mxfp8_all"), 1.5e-3, 0.0, 0.0),
        ("X7_hs0.375_ns0.25_mxfp8_cd10", base_cfg(headsparse_mode="topk", headsparse_p=0.375, neuronsparse_mode="topk", neuronsparse_p=0.25, precision="mxfp8_all"), 1.5e-3, 0.0, 0.10),
        ("X8_hs0.50_ns0.20_mxfp8_cd10", base_cfg(headsparse_mode="topk", headsparse_p=0.50, neuronsparse_mode="topk", neuronsparse_p=0.20, precision="mxfp8_all"), 1.5e-3, 0.0, 0.10),
        ("X9_hs0.50_ns0.25_st0.5_mx", base_cfg(headsparse_mode="topk", headsparse_p=0.50, neuronsparse_mode="topk", neuronsparse_p=0.25, stagger_dw_mode="token_sub", stagger_dw_p=0.5, precision="mxfp8_all"), 1.5e-3, 0.0, 0.0),
        ("X10_ns0.20_st0.25_mxfp8all", base_cfg(neuronsparse_mode="topk", neuronsparse_p=0.20, stagger_dw_mode="token_sub", stagger_dw_p=0.25, precision="mxfp8_all"), 1.5e-3, 0.0, 0.0),

        # --- Scientific check on G1 tied-embedding hypothesis ---
        ("G1u_loop_2x4_k2_untied", base_cfg(n_layers=2, loop_passes=4, phantom_k_bwd=2, tie_embeddings=False), 1.5e-3, 0.0, 0.0),
    ]

    results = [base_mx_fused]
    out_path = out_dir / "results_round2.json"
    out_path.write_text(json.dumps(results, indent=2))

    for name, cfg, lr, ew, ec in candidates:
        print(f"\n--- Running {name} ---")
        r = run_experiment(
            name, cfg, batch_size=32, grad_accum=1, lr=lr,
            max_flops=iso_flops, exact_warmup_frac=ew, exact_cooldown_frac=ec,
            n_evals=5, verbose=True,
        )
        r["vs_bf16"] = compute_multipliers(r["curve"], base_bf16["curve"])
        r["vs_mxfp8_fused"] = compute_multipliers(r["curve"], base_mx_fused["curve"])
        results.append(r)
        out_path.write_text(json.dumps(results, indent=2))

    print("\n" + "=" * 128)
    print(f"ROUND 2 SUMMARY (Iso-FLOP={iso_flops:.3e} | BF16={base_bf16['final_val_bpb']:.4f}@{base_bf16['cum_wallclock_sec']:.1f}s | MXFP8_fused={base_mx_fused['final_val_bpb']:.4f}@{base_mx_fused['cum_wallclock_sec']:.1f}s)")
    print("=" * 128)
    print(f"{'Name':30s} {'BPB':>7s} {'dBF16':>7s} {'b/f_F':>6s} {'b/f_ms':>6s} {'M_F_BF':>7s} {'M_W_BF':>7s} {'M_W_MX':>7s} {'Tok(M)':>6s} {'WC(s)':>6s} {'VRAM':>6s}")
    for r in sorted(results, key=lambda x: x["final_val_bpb"] if x["final_val_bpb"] is not None else 99.0):
        bpb = r["final_val_bpb"] or 99.0
        db = bpb - base_bf16["final_val_bpb"]
        mf = r["vs_bf16"]["m_flop"]
        mw = r["vs_bf16"]["m_wallclock"]
        mwm = r.get("vs_mxfp8_fused", {}).get("m_wallclock")
        print(
            f"{r['name']:30s} {bpb:7.4f} {db:+7.4f} "
            f"{r['bwd_flops_over_fwd_flops_avg']:5.2f}x {r['bwd_ms_over_fwd_ms_avg']:5.2f}x "
            f"{(f'{mf:.3f}x' if mf else '  N/A '):>7s} "
            f"{(f'{mw:.3f}x' if mw else '  N/A '):>7s} "
            f"{(f'{mwm:.3f}x' if mwm else '  N/A '):>7s} "
            f"{r['tokens_seen']/1e6:6.2f} {r['cum_wallclock_sec']:6.1f} {r['peak_vram_mb']:6.0f}"
        )


if __name__ == "__main__":
    main()
