# ruff: noqa: E402
"""Round 4: Full 52.43M-Token Confirmation + Wide LLM Scale Verification (D=768, 12L & D=1024, 12L).

All final val_bpb numbers evaluated on the FULL 1,048,064-token held-out validation set
using exact standard BF16 forward pass!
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

    def base_cfg(d_model=512, n_layers=8, n_heads=8, ff_dim=1536, **kw) -> Sub1xConfig:
        d = dict(
            d_model=d_model, n_layers=n_layers, n_heads=n_heads, ff_dim=ff_dim,
            act="relu2", seq_len=512, use_fused_qkv_rope=True, use_zero_z_relu2=True,
        )
        d.update(kw)
        return Sub1xConfig(**d)

    # -----------------------------------------------------------------------
    # Part 1: Wide LLM Scale Confirmation FIRST (~2 min) so it's saved early
    # -----------------------------------------------------------------------
    print("=== Round 4a: Wide LLM Scale Confirmation (D=768 12L & D=1024 12L) ===")
    wide_results = []
    for scale_label, d, L, H, ff, bs in [
        ("D512_8L", 512, 8, 8, 1536, 32),
        ("D768_12L", 768, 12, 12, 2304, 16),
        ("D1024_12L", 1024, 12, 16, 3072, 8),
    ]:
        configs = [
            (f"{scale_label}_compiled_bf16", Sub1xConfig(d_model=d, n_layers=L, n_heads=H, ff_dim=ff, act="relu2", seq_len=512), True),
            (f"{scale_label}_eager_bf16", Sub1xConfig(d_model=d, n_layers=L, n_heads=H, ff_dim=ff, act="relu2", seq_len=512), False),
            (f"{scale_label}_mxfp8all_fused", base_cfg(d, L, H, ff, precision="mxfp8_all"), False),
            (f"{scale_label}_T3_smart", base_cfg(d, L, H, ff, headsparse_mode="topk_x_wo", headsparse_p=0.50, neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="grad_x_h", precision="mxfp8_smart"), False),
            (f"{scale_label}_T3_mxall", base_cfg(d, L, H, ff, headsparse_mode="topk_x_wo", headsparse_p=0.50, neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="grad_x_h", precision="mxfp8_all"), False),
            (f"{scale_label}_T3_mxbwd", base_cfg(d, L, H, ff, headsparse_mode="topk_x_wo", headsparse_p=0.50, neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="grad_x_h", precision="mxfp8_bwd"), False),
            (f"{scale_label}_T5_smart", base_cfg(d, L, H, ff, headsparse_mode="topk_grad", headsparse_p=0.375, neuronsparse_mode="topk", neuronsparse_p=0.15, neuronsparse_score="grad_x_h", precision="mxfp8_smart"), False),
            (f"{scale_label}_T5_mxbwd", base_cfg(d, L, H, ff, headsparse_mode="topk_grad", headsparse_p=0.375, neuronsparse_mode="topk", neuronsparse_p=0.15, neuronsparse_score="grad_x_h", precision="mxfp8_bwd"), False),
            (f"{scale_label}_T3_bf16", base_cfg(d, L, H, ff, headsparse_mode="topk_x_wo", headsparse_p=0.50, neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="grad_x_h", precision="bf16"), False),
        ]
        for label, cfg, comp in configs:
            r = run_experiment(
                label, cfg, batch_size=bs, grad_accum=1, lr=1.5e-3,
                profile_only_steps=20, timing_warmup_steps=5,
                use_compiled_baseline=comp, verbose=True,
            )
            wide_results.append(r)
            (out_dir / "results_round4_wide.json").write_text(json.dumps(wide_results, indent=2))

    # -----------------------------------------------------------------------
    # Part 2: Full 52.43M-Token TinyStories Confirmation (FULL 1M val set!)
    # -----------------------------------------------------------------------
    print("\n=== Round 4b: Full 52.43M-Token TinyStories Confirmation ===")
    full_results = []
    full_path = out_dir / "results_round4_full50m.json"

    base_bf16 = run_experiment(
        "F50_base_compiled_bf16",
        Sub1xConfig(d_model=512, n_layers=8, n_heads=8, ff_dim=1536, act="relu2", seq_len=512),
        batch_size=32, grad_accum=1, lr=1.5e-3,
        max_tokens=52_428_800, use_compiled_baseline=True, n_evals=10, verbose=True,
    )
    iso_flops = float(base_bf16["cum_flops"])
    ss_wc_bf16 = base_bf16["total_ms"] * base_bf16["steps"] / 1000.0
    full_results.append(base_bf16)
    full_path.write_text(json.dumps(full_results, indent=2))

    base_mx = run_experiment(
        "F50_base_mxfp8all_fused",
        base_cfg(precision="mxfp8_all"),
        batch_size=32, grad_accum=1, lr=1.5e-3,
        max_flops=iso_flops, n_evals=10, verbose=True,
    )
    ss_wc_mx = base_mx["total_ms"] * base_mx["steps"] / 1000.0
    base_mx["vs_bf16"] = compute_multipliers(base_mx["curve"], base_bf16["curve"])
    full_results.append(base_mx)
    full_path.write_text(json.dumps(full_results, indent=2))

    print(f"\nFull 50M Steelman BF16: bpb={base_bf16['final_val_bpb']:.4f} flops={iso_flops:.3e} ssWC={ss_wc_bf16:.2f}s")
    print(f"Full 50M Steelman MXFP8: bpb={base_mx['final_val_bpb']:.4f} flops={base_mx['cum_flops']:.3e} ssWC={ss_wc_mx:.2f}s")

    t3_smart = base_cfg(headsparse_mode="topk_x_wo", headsparse_p=0.50, neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="grad_x_h", precision="mxfp8_smart")
    t3_mxbwd = base_cfg(headsparse_mode="topk_x_wo", headsparse_p=0.50, neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="grad_x_h", precision="mxfp8_bwd")
    t3_bf16 = base_cfg(headsparse_mode="topk_x_wo", headsparse_p=0.50, neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="grad_x_h", precision="bf16")
    t5_smart = base_cfg(headsparse_mode="topk_grad", headsparse_p=0.375, neuronsparse_mode="topk", neuronsparse_p=0.15, neuronsparse_score="grad_x_h", precision="mxfp8_smart")

    jobs = [
        ("F50_T3_ew10_smart_1.00F", t3_smart, 1.5e-3, 0.10, dict(max_flops=iso_flops)),
        ("F50_T3_ew10_smart_0.85F", t3_smart, 1.5e-3, 0.10, dict(max_flops=0.85 * iso_flops)),
        ("F50_T3_ew10_smart_0.80F", t3_smart, 1.5e-3, 0.10, dict(max_flops=0.80 * iso_flops)),
        ("F50_T3_ew10_smart_isoWC_mx", t3_smart, 1.5e-3, 0.10, dict(max_wallclock_sec=ss_wc_mx)),
        ("F50_T3_ew0_mxbwd_1.00F", t3_mxbwd, 1.5e-3, 0.00, dict(max_flops=iso_flops)),
        ("F50_T5_ew10_smart_1.00F", t5_smart, 1.5e-3, 0.10, dict(max_flops=iso_flops)),
        ("F50_T3_ew10_bf16_1.00F", t3_bf16, 1.5e-3, 0.10, dict(max_flops=iso_flops)),
    ]

    for name, cfg, lr, ew, bkw in jobs:
        print(f"\n--- Running {name} ---")
        r = run_experiment(name, cfg, batch_size=32, grad_accum=1, lr=lr, exact_warmup_frac=ew, n_evals=10, verbose=True, **bkw)
        r["ss_wc_sec"] = r["total_ms"] * r["steps"] / 1000.0
        r["vs_bf16"] = compute_multipliers(r["curve"], base_bf16["curve"])
        r["vs_mxfp8"] = compute_multipliers(r["curve"], base_mx["curve"])
        full_results.append(r)
        full_path.write_text(json.dumps(full_results, indent=2))

    print("\n" + "=" * 128)
    print(f"ROUND 4 FULL 52.43M CONFIRMATION (BF16={base_bf16['final_val_bpb']:.4f}@{ss_wc_bf16:.1f}s | MXFP8={base_mx['final_val_bpb']:.4f}@{ss_wc_mx:.1f}s)")
    print("=" * 128)
    print(f"{'Name':28s} {'BPB':>7s} {'dBF16':>7s} {'dMX':>7s} {'FLOP/B':>6s} {'WC/BF':>6s} {'WC/MX':>6s} {'b/f_F':>6s} {'b/f_ms':>6s} {'Tok(M)':>6s} {'VRAM':>6s}")
    for r in full_results:
        sswc = r.get("ss_wc_sec", r["total_ms"] * r["steps"] / 1000.0)
        bpb = r["final_val_bpb"]
        print(
            f"{r['name']:28s} {bpb:7.4f} {bpb-base_bf16['final_val_bpb']:+7.4f} {bpb-base_mx['final_val_bpb']:+7.4f} "
            f"{r['cum_flops']/iso_flops:5.2f}x {sswc/ss_wc_bf16:5.2f}x {sswc/ss_wc_mx:5.2f}x "
            f"{r['bwd_flops_over_fwd_flops_avg']:5.2f}x {r['bwd_ms_over_fwd_ms_avg']:5.2f}x "
            f"{r['tokens_seen']/1e6:6.2f} {r['peak_vram_mb']:6.0f}"
        )


if __name__ == "__main__":
    main()
