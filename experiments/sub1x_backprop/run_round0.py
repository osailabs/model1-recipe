# ruff: noqa: E402
"""Round 0: Steelman Baseline Verification & LR Sweep on RTX 5070 (sm_120a)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from bench import run_experiment
from methods import Sub1xConfig


def main():
    out_dir = SCRIPT_DIR
    results = []

    # 1. Quick profile to verify compute saturation (bwd_ms / fwd_ms ~ 2.0-2.3x)
    print("=== Round 0a: Profile baseline shapes (verify bwd/fwd ~ 2.0-2.3x) ===")
    for label, cfg, bs, ga, compiled in [
        ("prof_D512_8L_relu2_B16", Sub1xConfig(d_model=512, n_layers=8, n_heads=8, ff_dim=1536, act="relu2"), 16, 2, False),
        ("prof_D512_8L_relu2_B32", Sub1xConfig(d_model=512, n_layers=8, n_heads=8, ff_dim=1536, act="relu2"), 32, 1, False),
        ("prof_D512_8L_relu2_B32_comp", Sub1xConfig(d_model=512, n_layers=8, n_heads=8, ff_dim=1536, act="relu2"), 32, 1, True),
        ("prof_D512_8L_swiglu_B32", Sub1xConfig(d_model=512, n_layers=8, n_heads=8, ff_dim=1536, act="swiglu"), 32, 1, False),
        ("prof_D512_8L_relu2_F2048_B32", Sub1xConfig(d_model=512, n_layers=8, n_heads=8, ff_dim=2048, act="relu2"), 32, 1, False),
        ("prof_D512_8L_relu2_B32_mxfp8all", Sub1xConfig(d_model=512, n_layers=8, n_heads=8, ff_dim=1536, act="relu2", precision="mxfp8_all"), 32, 1, False),
        ("prof_D512_8L_relu2_B32_mxfp8bwd", Sub1xConfig(d_model=512, n_layers=8, n_heads=8, ff_dim=1536, act="relu2", precision="mxfp8_bwd"), 32, 1, False),
        ("prof_D512_8L_relu2_B32_nvfp4bwd", Sub1xConfig(d_model=512, n_layers=8, n_heads=8, ff_dim=1536, act="relu2", precision="nvfp4_bwd"), 32, 1, False),
        ("prof_D768_12L_relu2_B16", Sub1xConfig(d_model=768, n_layers=12, n_heads=12, ff_dim=2304, act="relu2"), 16, 1, False),
        ("prof_D768_12L_relu2_B16_mxfp8bwd", Sub1xConfig(d_model=768, n_layers=12, n_heads=12, ff_dim=2304, act="relu2", precision="mxfp8_bwd"), 16, 1, False),
        ("prof_D1024_12L_relu2_B8", Sub1xConfig(d_model=1024, n_layers=12, n_heads=16, ff_dim=3072, act="relu2"), 8, 1, False),
        ("prof_D1024_12L_relu2_B8_mxfp8bwd", Sub1xConfig(d_model=1024, n_layers=12, n_heads=16, ff_dim=3072, act="relu2", precision="mxfp8_bwd"), 8, 1, False),
    ]:
        r = run_experiment(
            label, cfg, batch_size=bs, grad_accum=ga, lr=1e-3,
            profile_only_steps=20, timing_warmup_steps=5,
            use_compiled_baseline=compiled, verbose=True,
        )
        results.append(r)

    # 2. 10M-token LR sweep on Steelman baseline (D=512, 8L, H=8, FF=1536, B=32, grad_accum=1, T=512)
    print("\n=== Round 0b: Steelman LR sweep (10.48M tokens) ===")
    screen_tokens = 10_485_760  # 640 steps * 16,384 toks
    for act, lr_list in [("relu2", [5e-4, 1e-3, 1.5e-3, 2e-3, 3e-3]), ("swiglu", [1e-3, 1.5e-3, 2e-3])]:
        for lr in lr_list:
            cfg = Sub1xConfig(d_model=512, n_layers=8, n_heads=8, ff_dim=1536, act=act)
            r = run_experiment(
                f"r0_{act}_lr{lr:.0e}", cfg, batch_size=32, grad_accum=1,
                lr=lr, max_tokens=screen_tokens, n_evals=5,
                use_compiled_baseline=True, verbose=True,
            )
            results.append(r)

    # 3. Also run the steelman MXFP8_all baseline at best LR estimate (we'll tune further if needed)
    for lr in [1.5e-3, 2e-3]:
        cfg = Sub1xConfig(d_model=512, n_layers=8, n_heads=8, ff_dim=1536, act="relu2", precision="mxfp8_all")
        r = run_experiment(
            f"r0_relu2_mxfp8all_lr{lr:.0e}", cfg, batch_size=32, grad_accum=1,
            lr=lr, max_tokens=screen_tokens, n_evals=5, verbose=True,
        )
        results.append(r)

    out_path = out_dir / "results_round0.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {len(results)} runs to {out_path}")

    print("\n=== Round 0 Summary ===")
    for r in results:
        if r["final_val_bpb"] is not None:
            print(
                f"  {r['name']:32s} bpb={r['final_val_bpb']:.4f} "
                f"bwd/fwd_F={r['bwd_flops_over_fwd_flops_avg']:.2f}x "
                f"bwd/fwd_ms={r['bwd_ms_over_fwd_ms_avg']:.2f}x "
                f"tot={r['total_ms']:.1f}ms wc={r['cum_wallclock_sec']:.1f}s VRAM={r['peak_vram_mb']:.0f}MB"
            )


if __name__ == "__main__":
    main()
