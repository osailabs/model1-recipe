# ruff: noqa: E402
"""Full 52.43M-Token TinyStories Confirmation for Round 11 Sub-1x Backprop Champions!

Strictly evaluates every run on the FULL 1,048,064-token held-out validation set
using exact standard BF16 forward pass, against BOTH steelman baselines:
  - F50_base_compiled_bf16:  val_bpb=0.5762, 8.04P, ssWC=192.6s, tot=60.19ms, b/f_F=2.041x, b/f_ms=2.021x
  - F50_base_mxfp8all_fused: val_bpb=0.5780, 8.04P, ssWC=140.0s, tot=43.87ms, b/f_F=2.050x, b/f_ms=2.422x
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


def make_preset(preset: str, d=512, L=8, H=8, ff=1536):
    base = dict(
        d_model=d, n_layers=L, n_heads=H, ff_dim=ff, act="relu2", seq_len=512,
        use_fused_qkv_rope=True, use_zero_z_relu2=True, dw_slice_bf16=True,
        relu2_elem_sparse=True, relu2_elem_kernel="auto", relu2_elem_block_w=8,
        relu2_elem_cutoff=0.025, relu2_elem_cutoff_l0=0.025,
    )
    alr = 1.0
    abetas = None
    if preset == "k2_a010_csr_mx":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_l0_dense=True, precision="mxfp8_all")
    elif preset == "k2_a010_csc_mx":
        base.update(relu2_elem_kernel="csc", relu2_elem_cutoff=0.032, relu2_elem_alpha_tok=0.10, relu2_elem_l0_dense=True, precision="mxfp8_all")
    elif preset == "k_a010_l020_lazyK2_mx":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_l0_dense=False, relu2_elem_l0_alpha=0.20, attn_lazy_dw_k=2, lm_lazy_dw_k=1, precision="mxfp8_all")
        alr, abetas = 2.0, (0.81, 0.9025)
    elif preset == "k_a010_l020_lazyK2_bwd":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_l0_dense=False, relu2_elem_l0_alpha=0.20, attn_lazy_dw_k=2, lm_lazy_dw_k=1, precision="mxfp8_bwd")
        alr, abetas = 2.0, (0.81, 0.9025)
    elif preset == "k_a010_l020_lazyK2_csc_mx":
        base.update(relu2_elem_kernel="csc", relu2_elem_cutoff=0.032, relu2_elem_cutoff_l0=0.035, relu2_elem_alpha_tok=0.10, relu2_elem_l0_dense=False, relu2_elem_l0_alpha=0.20, attn_lazy_dw_k=2, lm_lazy_dw_k=1, precision="mxfp8_all")
        alr, abetas = 2.0, (0.81, 0.9025)
    elif preset == "k_a010_l020_lazyK2_csc_bwd":
        base.update(relu2_elem_kernel="csc", relu2_elem_cutoff=0.032, relu2_elem_cutoff_l0=0.035, relu2_elem_alpha_tok=0.10, relu2_elem_l0_dense=False, relu2_elem_l0_alpha=0.20, attn_lazy_dw_k=2, lm_lazy_dw_k=1, precision="mxfp8_bwd")
        alr, abetas = 2.0, (0.81, 0.9025)
    elif preset == "k_a010_lazyK2_auto_mx":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_l0_dense=True, attn_lazy_dw_k=2, lm_lazy_dw_k=1, precision="mxfp8_all")
        alr, abetas = 2.0, (0.81, 0.9025)
    elif preset == "k_a010_lazyK2_auto_bwd":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_l0_dense=True, attn_lazy_dw_k=2, lm_lazy_dw_k=1, precision="mxfp8_bwd")
        alr, abetas = 2.0, (0.81, 0.9025)
    elif preset == "k_a010_l010_lazyK2_auto_mx":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_l0_dense=False, relu2_elem_l0_alpha=0.10, attn_lazy_dw_k=2, lm_lazy_dw_k=1, precision="mxfp8_all")
        alr, abetas = 2.0, (0.81, 0.9025)
    elif preset == "k_a010_l010_lazyK2_auto_bwd":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_l0_dense=False, relu2_elem_l0_alpha=0.10, attn_lazy_dw_k=2, lm_lazy_dw_k=1, precision="mxfp8_bwd")
        alr, abetas = 2.0, (0.81, 0.9025)
    elif preset == "k_a010_l020_lazyK2_auto_mx":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_l0_dense=False, relu2_elem_l0_alpha=0.20, attn_lazy_dw_k=2, lm_lazy_dw_k=1, precision="mxfp8_all")
        alr, abetas = 2.0, (0.81, 0.9025)
    elif preset == "k_a010_l020_lazyK2_auto_bwd":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_l0_dense=False, relu2_elem_l0_alpha=0.20, attn_lazy_dw_k=2, lm_lazy_dw_k=1, precision="mxfp8_bwd")
        alr, abetas = 2.0, (0.81, 0.9025)
    elif preset == "k_a015_lazyK2_auto_mx":
        base.update(relu2_elem_alpha_tok=0.15, relu2_elem_l0_dense=True, attn_lazy_dw_k=2, lm_lazy_dw_k=1, precision="mxfp8_all")
        alr, abetas = 2.0, (0.81, 0.9025)
    elif preset == "k_a015_lazyK2_auto_bwd":
        base.update(relu2_elem_alpha_tok=0.15, relu2_elem_l0_dense=True, attn_lazy_dw_k=2, lm_lazy_dw_k=1, precision="mxfp8_bwd")
        alr, abetas = 2.0, (0.81, 0.9025)
    elif preset == "k_a015_l025_lazyK2_auto_mx":
        base.update(relu2_elem_alpha_tok=0.15, relu2_elem_l0_dense=False, relu2_elem_l0_alpha=0.25, attn_lazy_dw_k=2, lm_lazy_dw_k=1, precision="mxfp8_all")
        alr, abetas = 2.0, (0.81, 0.9025)
    elif preset == "k_a015_l025_lazyK2_auto_bwd":
        base.update(relu2_elem_alpha_tok=0.15, relu2_elem_l0_dense=False, relu2_elem_l0_alpha=0.25, attn_lazy_dw_k=2, lm_lazy_dw_k=1, precision="mxfp8_bwd")
        alr, abetas = 2.0, (0.81, 0.9025)
    elif preset == "k_a010_lazyK3_auto_mx":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_l0_dense=True, attn_lazy_dw_k=3, lm_lazy_dw_k=1, precision="mxfp8_all")
        alr, abetas = 3.0, (0.729, 0.857375)
    elif preset == "k_a010_lazyK3_auto_bwd":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_l0_dense=True, attn_lazy_dw_k=3, lm_lazy_dw_k=1, precision="mxfp8_bwd")
        alr, abetas = 3.0, (0.729, 0.857375)
    elif preset == "k_a010_lazyK3_lr20_auto_mx":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_l0_dense=True, attn_lazy_dw_k=3, lm_lazy_dw_k=1, precision="mxfp8_all")
        alr, abetas = 2.0, (0.729, 0.857375)
    elif preset == "k_a010_lazyK3_lr20_auto_bwd":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_l0_dense=True, attn_lazy_dw_k=3, lm_lazy_dw_k=1, precision="mxfp8_bwd")
        alr, abetas = 2.0, (0.729, 0.857375)
    elif preset == "k_a010_l020_lazyK3_auto_bwd":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_l0_dense=False, relu2_elem_l0_alpha=0.20, attn_lazy_dw_k=3, lm_lazy_dw_k=1, precision="mxfp8_bwd")
        alr, abetas = 3.0, (0.729, 0.857375)
    elif preset == "k_a010_l020_lazyK2_lr15_auto_mx":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_l0_dense=False, relu2_elem_l0_alpha=0.20, attn_lazy_dw_k=2, lm_lazy_dw_k=1, precision="mxfp8_all")
        alr, abetas = 1.5, (0.81, 0.9025)
    elif preset == "k_a010_l020_lazyK2_lr15_auto_bwd":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_l0_dense=False, relu2_elem_l0_alpha=0.20, attn_lazy_dw_k=2, lm_lazy_dw_k=1, precision="mxfp8_bwd")
        alr, abetas = 1.5, (0.81, 0.9025)
    else:
        raise ValueError(f"Unknown preset: {preset}")
    return Sub1xConfig(**base), alr, abetas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--presets", nargs="+", required=True)
    ap.add_argument("--budgets", nargs="+", default=["1.00F", "0.80F", "isoWC_mx", "isoWC_bf16"])
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--ec", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out", default="results_round11_full50m.json")
    args = ap.parse_args()

    r4 = json.loads((SCRIPT_DIR / "results_round4_full50m.json").read_text())
    base_bf16 = r4[0]
    base_mx = r4[1]
    iso_flops = float(base_bf16["cum_flops"])
    ss_wc_bf16 = base_bf16["total_ms"] * base_bf16["steps"] / 1000.0
    ss_wc_mx = base_mx["total_ms"] * base_mx["steps"] / 1000.0
    print(f"Full 50M Refs: BF16={base_bf16['final_val_bpb']:.4f}@{ss_wc_bf16:.1f}s | MXFP8={base_mx['final_val_bpb']:.4f}@{ss_wc_mx:.1f}s")

    out_path = SCRIPT_DIR / args.out
    results = json.loads(out_path.read_text()) if out_path.exists() else []
    done = {r["name"] for r in results}

    for preset in args.presets:
        cfg, alr, abetas = make_preset(preset)
        for btag in args.budgets:
            name = f"F50_{preset}_{btag}"
            if args.ec > 0:
                name += f"_ec{round(args.ec*100)}"
            if name in done:
                print(f"[skip] {name}")
                continue
            if btag == "isoWC_bf16":
                bkw = dict(max_wallclock_sec=ss_wc_bf16)
            elif btag == "isoWC_mx":
                bkw = dict(max_wallclock_sec=ss_wc_mx)
            elif btag.endswith("F"):
                bkw = dict(max_flops=float(btag[:-1]) * iso_flops)
            else:
                raise ValueError(f"Unknown budget tag: {btag}")
            print(f"\n--- Running {name} (alr={alr}, ab={abetas}, ec={args.ec}) ---")
            r = run_experiment(
                name, cfg, batch_size=32, grad_accum=1, lr=args.lr,
                exact_cooldown_frac=args.ec, attn_lr_mult=alr, attn_betas=abetas,
                n_evals=10, seed=args.seed, verbose=True, **bkw,
            )
            r["ss_wc_sec"] = r["total_ms"] * r["steps"] / 1000.0
            r["vs_bf16"] = compute_multipliers(r["curve"], base_bf16["curve"])
            r["vs_mxfp8"] = compute_multipliers(r["curve"], base_mx["curve"])
            results.append(r)
            out_path.write_text(json.dumps(results, indent=2))

    print("\n" + "=" * 130)
    print(f"FULL 52.43M SUMMARY ({args.out})")
    print("=" * 130)
    for r in results:
        vb, vm = r.get("vs_bf16", {}), r.get("vs_mxfp8", {})
        print(
            f"{r['name']:40s} bpb={r['final_val_bpb']:.4f} | b/f_F={r['bwd_flops_over_fwd_flops_avg']:.3f}x "
            f"b/f_ms={r['bwd_ms_over_fwd_ms_avg']:.3f}x tot={r['total_ms']:.1f}ms wc={r['cum_wallclock_sec']:.1f}s "
            f"| vsBF16(M_F={vb.get('m_flop') or 0:.3f}x M_WC={vb.get('m_wallclock') or 0:.3f}x) "
            f"| vsMX(M_F={vm.get('m_flop') or 0:.3f}x M_WC={vm.get('m_wallclock') or 0:.3f}x) "
            f"nnz={r.get('mlp_avg_nnz_pct', 0):.2f}%"
        )


if __name__ == "__main__":
    main()
