# ruff: noqa: E402
"""Full 52.43M-Token TinyStories Confirmation for Round 12 NVFP4 + Family K Champions!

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


def make_preset(preset: str, d=512, L=8, H=8, ff=1536) -> Sub1xConfig:
    base = dict(
        d_model=d, n_layers=L, n_heads=H, ff_dim=ff, act="relu2", seq_len=512,
        use_fused_qkv_rope=True, use_zero_z_relu2=True, dw_slice_bf16=True,
        relu2_elem_sparse=True, relu2_elem_kernel="auto", relu2_elem_block_w=8,
        relu2_elem_l0_dense=True, relu2_elem_cutoff=0.025, relu2_elem_cutoff_l0=0.025,
    )
    if preset == "k_a010_mxnv4":
        base.update(relu2_elem_alpha_tok=0.10, precision="mxfp8_nvfp4_bwd")
    elif preset == "k_a010_mxnv4_sr":
        base.update(relu2_elem_alpha_tok=0.10, precision="mxfp8_nvfp4_sr_bwd", lm_bwd_mxfp8=True)
    elif preset == "k_a010_nv4sr_lm8":
        base.update(relu2_elem_alpha_tok=0.10, precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True)
    elif preset == "k_a010_nv4bwd":
        base.update(relu2_elem_alpha_tok=0.10, precision="nvfp4_bwd", lm_bwd_mxfp8=True)
    elif preset == "k_a010_mxall":
        base.update(relu2_elem_alpha_tok=0.10, precision="mxfp8_all")
    elif preset == "ns25_mxnv4sr_lm8":
        base.update(relu2_elem_sparse=False, neuronsparse_mode="topk", neuronsparse_p=0.25, ns_l0_p=1.0, precision="mxfp8_nvfp4_sr_bwd", lm_bwd_mxfp8=True)
    elif preset == "ns25_nv4sr_lm8":
        base.update(relu2_elem_sparse=False, neuronsparse_mode="topk", neuronsparse_p=0.25, ns_l0_p=1.0, precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True)
    elif preset == "k_a010_str050_lm1_mxnv4sr":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.035, attn_dw_slice_p=0.50, lm_dw_slice_p=1.0, dw_slice_mode="strided", precision="mxfp8_nvfp4_sr_bwd", lm_bwd_mxfp8=True)
    elif preset == "k_a010_str050_lm1_nv4sr":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.035, attn_dw_slice_p=0.50, lm_dw_slice_p=1.0, dw_slice_mode="strided", precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True)
    elif preset == "k_a010_str033_lm1_mxnv4sr":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.045, attn_dw_slice_p=0.33, lm_dw_slice_p=1.0, dw_slice_mode="strided", precision="mxfp8_nvfp4_sr_bwd", lm_bwd_mxfp8=True)
    elif preset == "k_a010_str033_lm1_nv4sr":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.045, attn_dw_slice_p=0.33, lm_dw_slice_p=1.0, dw_slice_mode="strided", precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True)
    elif preset == "k_a010_top50_lm1_mxnv4sr":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.035, attn_dw_slice_p=0.50, lm_dw_slice_p=1.0, dw_slice_mode="top_local", precision="mxfp8_nvfp4_sr_bwd", lm_bwd_mxfp8=True)
    elif preset == "k_a010_top50_lm1_nv4sr":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.035, attn_dw_slice_p=0.50, lm_dw_slice_p=1.0, dw_slice_mode="top_local", precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True)
    elif preset == "k_a010_top35_lm1_nv4sr":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.045, attn_dw_slice_p=0.35, lm_dw_slice_p=1.0, dw_slice_mode="top_local", precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True)
    elif preset == "k_a010_top35_lm1_mxnv4sr":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.045, attn_dw_slice_p=0.35, lm_dw_slice_p=1.0, dw_slice_mode="top_local", precision="mxfp8_nvfp4_sr_bwd", lm_bwd_mxfp8=True)
    elif preset == "ns25_str033_nv4sr_lm8":
        base.update(relu2_elem_sparse=False, neuronsparse_mode="topk", neuronsparse_p=0.25, ns_l0_p=1.0, attn_dw_slice_p=0.33, lm_dw_slice_p=1.0, dw_slice_mode="strided", precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True)
    elif preset == "ns25_str050_mxnv4sr_lm8":
        base.update(relu2_elem_sparse=False, neuronsparse_mode="topk", neuronsparse_p=0.25, ns_l0_p=1.0, attn_dw_slice_p=0.50, lm_dw_slice_p=1.0, dw_slice_mode="strided", precision="mxfp8_nvfp4_sr_bwd", lm_bwd_mxfp8=True)
    elif preset == "k_a010_fb25_mxnv4sr":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_ns_fallback_p=0.25, precision="mxfp8_nvfp4_sr_bwd", lm_bwd_mxfp8=True)
    elif preset == "k_a010_fb25_str033_nv4sr":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.040, relu2_elem_ns_fallback_p=0.25, attn_dw_slice_p=0.33, lm_dw_slice_p=1.0, dw_slice_mode="strided", precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True)
    elif preset == "k_a010_fb25_str050_mxnv4sr":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.035, relu2_elem_ns_fallback_p=0.25, attn_dw_slice_p=0.50, lm_dw_slice_p=1.0, dw_slice_mode="strided", precision="mxfp8_nvfp4_sr_bwd", lm_bwd_mxfp8=True)
    elif preset == "k_a010_fb25_str033_mxnv4sr":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.040, relu2_elem_ns_fallback_p=0.25, attn_dw_slice_p=0.33, lm_dw_slice_p=1.0, dw_slice_mode="strided", precision="mxfp8_nvfp4_sr_bwd", lm_bwd_mxfp8=True)
    elif preset == "k_a010_fb25_top50_mxnv4sr":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.035, relu2_elem_ns_fallback_p=0.25, attn_dw_slice_p=0.50, lm_dw_slice_p=1.0, dw_slice_mode="top_local", precision="mxfp8_nvfp4_sr_bwd", lm_bwd_mxfp8=True)
    elif preset == "k_a010_fb25_top35_nv4sr":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.040, relu2_elem_ns_fallback_p=0.25, attn_dw_slice_p=0.35, lm_dw_slice_p=1.0, dw_slice_mode="top_local", precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True)
    elif preset == "k_a010_fb25_str033_nv4sr_d4":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.040, relu2_elem_ns_fallback_p=0.25, attn_dw_slice_p=0.33, lm_dw_slice_p=1.0, dw_slice_mode="strided", dw_slice_bf16=False, precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True)
    elif preset == "k_a010_fb25_str050_mxnv4sr_d4":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.035, relu2_elem_ns_fallback_p=0.25, attn_dw_slice_p=0.50, lm_dw_slice_p=1.0, dw_slice_mode="strided", dw_slice_bf16=False, precision="mxfp8_nvfp4_sr_bwd", lm_bwd_mxfp8=True)
    elif preset == "k_a010_fb25_str050_nv4sr_d4":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.035, relu2_elem_ns_fallback_p=0.25, attn_dw_slice_p=0.50, lm_dw_slice_p=1.0, dw_slice_mode="strided", dw_slice_bf16=False, precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True)
    elif preset == "k_a010_fb25_str033_mxnv4sr_d4":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.040, relu2_elem_ns_fallback_p=0.25, attn_dw_slice_p=0.33, lm_dw_slice_p=1.0, dw_slice_mode="strided", dw_slice_bf16=False, precision="mxfp8_nvfp4_sr_bwd", lm_bwd_mxfp8=True)
    elif preset == "k_a010_str033_nv4sr_d4":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.040, attn_dw_slice_p=0.33, lm_dw_slice_p=1.0, dw_slice_mode="strided", dw_slice_bf16=False, precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True)
    elif preset == "k_a010_str050_mxnv4sr_d4":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.035, attn_dw_slice_p=0.50, lm_dw_slice_p=1.0, dw_slice_mode="strided", dw_slice_bf16=False, precision="mxfp8_nvfp4_sr_bwd", lm_bwd_mxfp8=True)
    elif preset == "k_a010_str050_nv4sr_d4":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.035, attn_dw_slice_p=0.50, lm_dw_slice_p=1.0, dw_slice_mode="strided", dw_slice_bf16=False, precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True)
    elif preset == "k_a010_str033_mxnv4sr_d4":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.040, attn_dw_slice_p=0.33, lm_dw_slice_p=1.0, dw_slice_mode="strided", dw_slice_bf16=False, precision="mxfp8_nvfp4_sr_bwd", lm_bwd_mxfp8=True)
    elif preset == "k_a005_mxnv4_sr":
        base.update(relu2_elem_alpha_tok=0.05, relu2_elem_cutoff=0.045, precision="mxfp8_nvfp4_sr_bwd", lm_bwd_mxfp8=True)
    elif preset == "k_a005_str033_nv4sr_d4":
        base.update(relu2_elem_alpha_tok=0.05, relu2_elem_cutoff=0.055, attn_dw_slice_p=0.33, lm_dw_slice_p=1.0, dw_slice_mode="strided", dw_slice_bf16=False, precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True)
    elif preset == "k_a010_fb25_nv4sr":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.025, relu2_elem_ns_fallback_p=0.25, precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True)
    elif preset == "k_a010_str050_lm1_mxall":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.035, attn_dw_slice_p=0.50, lm_dw_slice_p=1.0, dw_slice_mode="strided", precision="mxfp8_all")
    elif preset == "mxnv4sr_lm8_base":
        base.update(relu2_elem_sparse=False, precision="mxfp8_nvfp4_sr_bwd", lm_bwd_mxfp8=True)
    else:
        raise ValueError(f"Unknown preset: {preset}")
    return Sub1xConfig(**base)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--presets", nargs="+", required=True)
    ap.add_argument("--budgets", nargs="+", default=["1.00F", "0.75F", "isoWC_mx", "isoWC_bf16"])
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--ec", type=float, default=0.0)
    ap.add_argument("--block-w", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out", default="results_round12_full50m.json")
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
        cfg = make_preset(preset)
        cfg.relu2_elem_block_w = args.block_w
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
            elif btag.endswith("T"):
                bkw = dict(max_tokens=round(float(btag[:-1]) * 52_428_800))
            else:
                raise ValueError(f"Unknown budget tag: {btag}")
            print(f"\n--- Running {name} (prec={cfg.precision}, a={cfg.relu2_elem_alpha_tok}, adw={cfg.attn_dw_slice_p}, md={cfg.dw_slice_mode}, ec={args.ec}) ---")
            r = run_experiment(
                name, cfg, batch_size=32, grad_accum=1, lr=args.lr,
                exact_cooldown_frac=args.ec, n_evals=10, seed=args.seed, verbose=True, **bkw,
            )
            r["ss_wc_sec"] = r["total_ms"] * r["steps"] / 1000.0
            r["vs_bf16"] = compute_multipliers(r["curve"], base_bf16["curve"])
            r["vs_mxfp8"] = compute_multipliers(r["curve"], base_mx["curve"])
            results.append(r)
            out_path.write_text(json.dumps(results, indent=2))

    print("\n" + "=" * 135)
    print(f"FULL 52.43M SUMMARY ({args.out})")
    print("=" * 135)
    for r in results:
        vb, vm = r.get("vs_bf16", {}), r.get("vs_mxfp8", {})
        print(
            f"{r['name']:40s} bpb={r['final_val_bpb']:.4f} | b/f_F={r['bwd_flops_over_fwd_flops_avg']:.3f}x "
            f"b/f_ms={r['bwd_ms_over_fwd_ms_avg']:.3f}x fwd={r['fwd_ms']:.2f} bwd={r['bwd_ms']:.2f} tot={r['total_ms']:.2f}ms "
            f"wc={r['cum_wallclock_sec']:.1f}s VRAM={r['peak_vram_mb']:.0f}MB tok={r['tokens_seen']/1e6:.2f}M nnz={r.get('mlp_avg_nnz_pct',0):.2f}% "
            f"| vsB(MF={vb.get('m_flop') or 0:.3f}x MWC={vb.get('m_wallclock') or 0:.3f}x) "
            f"| vsM(MF={vm.get('m_flop') or 0:.3f}x MWC={vm.get('m_wallclock') or 0:.3f}x)"
        )


if __name__ == "__main__":
    main()
