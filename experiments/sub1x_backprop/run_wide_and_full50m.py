# ruff: noqa: E402
"""Final Full 52.43M-Token Confirmation + Wide LLM Scale Confirmation (D=768 12L & D=1024 12L).

All final val_bpb numbers evaluated on the FULL 1,048,064-token held-out validation set
using exact standard BF16 forward pass!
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


def cfg_for(preset: str, d=512, L=8, H=8, ff=1536, precision: str | None = None) -> Sub1xConfig:
    base = dict(
        d_model=d, n_layers=L, n_heads=H, ff_dim=ff, act="relu2", seq_len=512,
        use_fused_qkv_rope=True, use_zero_z_relu2=True, dw_slice_bf16=True,
    )
    if preset == "compiled_bf16":
        return Sub1xConfig(d_model=d, n_layers=L, n_heads=H, ff_dim=ff, act="relu2", seq_len=512)
    if preset == "mxfp8_all":
        base.update(precision="mxfp8_all")
    elif preset == "lazyK3_ns020":
        base.update(attn_lazy_dw_k=3, lm_lazy_dw_k=3, neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="h_l1", precision=precision or "mxfp8_all")
    elif preset == "lazyK4_ns020":
        base.update(attn_lazy_dw_k=4, lm_lazy_dw_k=3, neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="h_l1", precision=precision or "mxfp8_all")
    elif preset == "lazyK4_ns015_l0":
        base.update(attn_lazy_dw_k=4, lm_lazy_dw_k=3, neuronsparse_mode="topk", neuronsparse_p=0.15, ns_l0_p=0.50, neuronsparse_score="h_l1", precision=precision or "mxfp8_all")
    elif preset == "str025_ns020":
        base.update(attn_dw_slice_p=0.25, dw_slice_mode="strided", neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="h_l1", precision=precision or "mxfp8_all")
    elif preset == "str025_ns015_l0":
        base.update(attn_dw_slice_p=0.25, dw_slice_mode="strided", neuronsparse_mode="topk", neuronsparse_p=0.15, ns_l0_p=0.50, neuronsparse_score="h_l1", precision=precision or "mxfp8_all")
    elif preset == "lazyK3_ns025":
        base.update(attn_lazy_dw_k=3, lm_lazy_dw_k=3, neuronsparse_mode="topk", neuronsparse_p=0.25, neuronsparse_score="h_l1", precision=precision or "mxfp8_all")
    elif preset == "head2_ns025":
        base.update(sync_split_mode="head", sync_split_dw_scale=1.0, neuronsparse_mode="topk", neuronsparse_p=0.25, neuronsparse_score="h_l1", precision=precision or "mxfp8_all")
    elif preset == "lazyK3_ns020_bwd":
        base.update(attn_lazy_dw_k=3, lm_lazy_dw_k=3, neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="h_l1", precision="mxfp8_bwd")
    elif preset == "lazyK4_ns020_bwd":
        base.update(attn_lazy_dw_k=4, lm_lazy_dw_k=3, neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="h_l1", precision="mxfp8_bwd")
    elif preset == "str025_ns020_bwd":
        base.update(attn_dw_slice_p=0.25, dw_slice_mode="strided", neuronsparse_mode="topk", neuronsparse_p=0.20, neuronsparse_score="h_l1", precision="mxfp8_bwd")
    elif preset == "ns025_only":
        base.update(neuronsparse_mode="topk", neuronsparse_p=0.25, neuronsparse_score="h_l1", precision=precision or "mxfp8_all")
    elif preset == "k1_a005":
        base.update(relu2_elem_sparse=True, relu2_elem_alpha_tok=0.05, relu2_elem_cutoff=0.045, relu2_elem_l0_dense=True, precision=precision or "mxfp8_all")
    elif preset == "k2_a010":
        base.update(relu2_elem_sparse=True, relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.050, relu2_elem_l0_dense=True, precision=precision or "mxfp8_all")
    elif preset == "k4_a010_str050":
        base.update(relu2_elem_sparse=True, relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.060, relu2_elem_l0_dense=True, attn_dw_slice_p=0.50, dw_slice_mode="strided", precision=precision or "mxfp8_all")
    elif preset == "k5_a005_str050":
        base.update(relu2_elem_sparse=True, relu2_elem_alpha_tok=0.05, relu2_elem_cutoff=0.060, relu2_elem_l0_dense=True, attn_dw_slice_p=0.50, dw_slice_mode="strided", precision=precision or "mxfp8_all")
    elif preset == "k6_a010_str050_bwd":
        base.update(relu2_elem_sparse=True, relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.060, relu2_elem_l0_dense=True, attn_dw_slice_p=0.50, dw_slice_mode="strided", precision="mxfp8_bwd")
    elif preset == "k5_a005_str050_bwd":
        base.update(relu2_elem_sparse=True, relu2_elem_alpha_tok=0.05, relu2_elem_cutoff=0.060, relu2_elem_l0_dense=True, attn_dw_slice_p=0.50, dw_slice_mode="strided", precision="mxfp8_bwd")
    elif preset == "k7_a000_str050":
        base.update(relu2_elem_sparse=True, relu2_elem_alpha_tok=0.00, relu2_elem_cutoff=0.150, relu2_elem_l0_dense=True, attn_dw_slice_p=0.50, dw_slice_mode="strided", precision=precision or "mxfp8_all")
    else:
        raise ValueError(f"Unknown preset: {preset}")
    return Sub1xConfig(**base)


def run_wide(presets: list[str]):
    out_path = SCRIPT_DIR / "results_round8_wide.json"
    results = []
    for scale_label, d, L, H, ff, bs in [
        ("D512_8L", 512, 8, 8, 1536, 32),
        ("D768_12L", 768, 12, 12, 2304, 16),
        ("D1024_12L", 1024, 12, 16, 3072, 8),
    ]:
        for preset in presets:
            name = f"{scale_label}_{preset}"
            comp = (preset == "compiled_bf16")
            cfg = cfg_for(preset, d, L, H, ff)
            r = run_experiment(
                name, cfg, batch_size=bs, grad_accum=1, lr=1.5e-3,
                profile_only_steps=20, timing_warmup_steps=5,
                use_compiled_baseline=comp, verbose=True,
            )
            results.append(r)
            out_path.write_text(json.dumps(results, indent=2))


def run_full50m(presets: list[str], ec: float = 0.0, lr: float = 1.5e-3):
    r4 = json.loads((SCRIPT_DIR / "results_round4_full50m.json").read_text())
    base_bf16 = r4[0]
    base_mx = r4[1]
    iso_flops = float(base_bf16["cum_flops"])
    ss_wc_bf16 = base_bf16["total_ms"] * base_bf16["steps"] / 1000.0
    ss_wc_mx = base_mx["total_ms"] * base_mx["steps"] / 1000.0
    print(f"Full 50M Refs: BF16={base_bf16['final_val_bpb']:.4f}@{ss_wc_bf16:.1f}s | MXFP8={base_mx['final_val_bpb']:.4f}@{ss_wc_mx:.1f}s")

    out_path = SCRIPT_DIR / "results_round8_full50m.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else []
    done = {r["name"] for r in results}

    for preset in presets:
        cfg = cfg_for(preset)
        jobs = [
            (f"F50_{preset}_1.00F", dict(max_flops=iso_flops)),
            (f"F50_{preset}_0.85F", dict(max_flops=0.85 * iso_flops)),
            (f"F50_{preset}_isoWC_bf16", dict(max_wallclock_sec=ss_wc_bf16)),
            (f"F50_{preset}_isoWC_mx", dict(max_wallclock_sec=ss_wc_mx)),
        ]
        for name, bkw in jobs:
            if name in done:
                print(f"[skip] {name}")
                continue
            r = run_experiment(
                name, cfg, batch_size=32, grad_accum=1, lr=lr,
                exact_cooldown_frac=ec, n_evals=10, verbose=True, **bkw,
            )
            r["ss_wc_sec"] = r["total_ms"] * r["steps"] / 1000.0
            r["vs_bf16"] = compute_multipliers(r["curve"], base_bf16["curve"])
            r["vs_mxfp8"] = compute_multipliers(r["curve"], base_mx["curve"])
            results.append(r)
            out_path.write_text(json.dumps(results, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["wide", "full50m"], required=True)
    ap.add_argument("--presets", nargs="+", required=True)
    ap.add_argument("--ec", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    args = ap.parse_args()
    if args.mode == "wide":
        run_wide(args.presets)
    else:
        run_full50m(args.presets, ec=args.ec, lr=args.lr)


if __name__ == "__main__":
    main()
