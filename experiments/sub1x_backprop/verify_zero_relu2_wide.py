# ruff: noqa: B023, E702
"""Measure real Family K (e99/exact ReLU^2 CSC) sparsity & RTX 5070 sm_120a wallclock at Wide LLM scale!"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import json

import torch
import torch.nn.functional as F
from bench import (
    StepContext,
    Sub1xConfig,
    Sub1xTransformer,
    TinyStoriesLoader,
    build_master_and_optimizer,
    sync_grads_and_step,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--append-purek", action="store_true", help="Append pure-K a=0.05 and a=0.00 exact rows into results_round10_wide.json without overwriting existing rows.")
    args = ap.parse_args()

    dev = torch.device("cuda")
    out_path = Path(__file__).resolve().parent / "results_round10_wide.json"
    out = json.loads(out_path.read_text()) if (args.append_purek and out_path.exists()) else []
    done_names = {r["name"] for r in out}
    saved_opt = {}
    if args.append_purek:
        for r in out:
            if r.get("opt_ms") is not None:
                saved_opt[r["scale"]] = r["opt_ms"]
    for label, d, L, H, ff, bs, train_steps in [
        ("D512_8L", 512, 8, 8, 1536, 32, 1000),
        ("D768_12L", 768, 12, 12, 2304, 16, 700),
        ("D1024_12L", 1024, 12, 16, 3072, 8, 600),
    ]:
        print(f"\n=== {label} (B={bs}, T=512, train_steps={train_steps}) ===")
        loader = TinyStoriesLoader(seq_len=512, seed=1337)
        base_cfg = Sub1xConfig(d_model=d, n_layers=L, n_heads=H, ff_dim=ff, seq_len=512, act="relu2", precision="mxfp8_all")
        m = Sub1xTransformer(base_cfg).to(dev, dtype=torch.bfloat16)
        opt, pairs = build_master_and_optimizer(m, lr=1.0e-3 if d >= 768 else 1.5e-3)
        sc = StepContext(dev, seed=0)
        sc.loss_scale = 1.0
        for s in range(1, train_steps + 1):
            x, y = loader.next_batch(bs, dev)
            sc.reset_step(s, exact_mode=False)
            m.forward_train(x, y, sc).backward()
            sync_grads_and_step(opt, pairs, 1.0e-3 if d >= 768 else 1.5e-3)

        # Measure real per-layer nnz at exact (a=0.0) and e99 (a=0.05, a=0.10, a=0.20)
        x, y = loader.next_batch(bs, dev)
        layer_stats = []
        with torch.no_grad():
            cur = m.tok_emb(x).to(torch.bfloat16)
            for li, blk in enumerate(m.blocks):
                hn2 = blk.norm2(cur).reshape(-1, d)
                h = F.relu(F.linear(hn2, blk.w1.to(hn2.dtype))).square()
                rm = h.amax(dim=1, keepdim=True)
                n0 = float((h > 0).float().mean().item())
                n05 = float((h > rm * 0.05).float().mean().item())
                n10 = float((h > rm * 0.10).float().mean().item())
                n20 = float((h > rm * 0.20).float().mean().item())
                layer_stats.append((li, n0, n05, n10, n20))
                cur = blk.forward_exact(cur, m.rope_cos, m.rope_sin)
        avg0 = sum(a for _, a, _, _, _ in layer_stats) / L
        avg05 = sum(a for _, _, a, _, _ in layer_stats) / L
        avg10 = sum(a for _, _, _, a, _ in layer_stats) / L
        avg20 = sum(a for _, _, _, _, a in layer_stats) / L
        print(f"  Avg nnz: exact={avg0*100:.2f}% | a=0.05={avg05*100:.2f}% | a=0.10={avg10*100:.2f}% | a=0.20={avg20*100:.2f}%")
        print("  Per-layer a=0.10:", ", ".join(f"L{li}:{a*100:.1f}%" for li, _, _, a, _ in layer_stats))

        # Time real steady-state fwd/bwd on THIS trained sparse checkpoint!
        def time_trained(
            tag: str, prec: str, elem_sp: bool, alpha: float, cut: float,
            kernel: str = "auto", l0_dense: bool = True, l0_alpha: float | None = None,
            adw: float = 1.0, lm_dw: float | None = None, dw_mode: str = "strided",
            compiled: bool = False, ns_p: float = 1.0, lm_mxfp8: bool = False, fb_p: float = 1.0,
            dw_bf16: bool = True,
            _m=m, _pairs=pairs, _x=x, _y=y, _d=d, _L=L, _H=H, _ff=ff, _bs=bs,
            _train_steps=train_steps, _label=label, _layer_stats=layer_stats,
        ):
            cfg = Sub1xConfig(
                d_model=_d, n_layers=_L, n_heads=_H, ff_dim=_ff, seq_len=512, act="relu2",
                precision=prec, use_fused_qkv_rope=True, use_zero_z_relu2=True, dw_slice_bf16=dw_bf16,
                lm_bwd_mxfp8=lm_mxfp8,
                neuronsparse_mode=("topk" if ns_p < 1.0 else "none"), neuronsparse_p=ns_p, ns_l0_p=(1.0 if ns_p < 1.0 else None),
                relu2_elem_sparse=elem_sp, relu2_elem_kernel=kernel, relu2_elem_block_w=8,
                relu2_elem_alpha_tok=alpha, relu2_elem_cutoff=cut, relu2_elem_ns_fallback_p=fb_p,
                relu2_elem_l0_dense=l0_dense, relu2_elem_l0_alpha=l0_alpha,
                relu2_elem_cutoff_l0=(0.12 if not l0_dense else None),
                attn_dw_slice_p=adw, lm_dw_slice_p=lm_dw, dw_slice_mode=dw_mode,
            )
            _m.cfg = cfg
            for blk in _m.blocks:
                blk.cfg = cfg
            sc_t = StepContext(dev, seed=0)
            sc_t.loss_scale = 1.0
            fwd_fn = torch.compile(_m.forward_exact, dynamic=False) if compiled else None
            # Warmup (populates 1-step-lagged dispatch cache!)
            for wi in range(5):
                sc_t.reset_step(_train_steps + 1 + wi, exact_mode=False)
                sc_t.opt_step = _train_steps + 1 + wi
                loss = fwd_fn(_x, _y) if fwd_fn else _m.forward_train(_x, _y, sc_t)
                loss.backward()
                sc_t.finalize_mlp_flops()
                for _, p in _pairs:
                    p.grad = None
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            evs = torch.cuda.Event(enable_timing=True)
            evf = torch.cuda.Event(enable_timing=True)
            evb = torch.cuda.Event(enable_timing=True)
            f_ts, b_ts, saved_list, hit_list, nnz_list = [], [], [], [], []
            from methods import estimate_step_flops
            fl = estimate_step_flops(cfg, _bs, 512, exact_mode=False, grad_accum=1)
            for it in range(16):
                sc_t.reset_step(_train_steps + 10 + it, exact_mode=False)
                sc_t.opt_step = _train_steps + 10 + it
                evs.record()
                loss = fwd_fn(_x, _y) if fwd_fn else _m.forward_train(_x, _y, sc_t)
                evf.record()
                loss.backward()
                evb.record()
                evb.synchronize()
                sc_t.finalize_mlp_flops()
                f_ts.append(evs.elapsed_time(evf))
                b_ts.append(evf.elapsed_time(evb))
                saved_list.append(sc_t.mlp_saved_flops)
                hit_list.append(sc_t.mlp_csc_hits)
                if sc_t.mlp_nnz_cnt > 0:
                    nnz_list.append(sc_t.mlp_nnz_sum / sc_t.mlp_nnz_cnt)
                for _, p in _pairs:
                    p.grad = None
            fm = sorted(f_ts)[len(f_ts)//2]
            bm = sorted(b_ts)[len(b_ts)//2]
            sv = sorted(saved_list)[len(saved_list)//2]
            bwd_f = max(0.0, fl["bwd_flops"] - sv)
            bff = bwd_f / fl["fwd_flops"]
            bfm = bm / fm
            vram = torch.cuda.max_memory_allocated() / (1024**2)
            hits = hit_list[-1]
            an = (sum(nnz_list)/len(nnz_list)*100) if nnz_list else 0.0
            denom = _L if not l0_dense else (_L - 1)
            print(f"  [{tag:26s}] b/f_F={bff:.3f}x b/f_ms={bfm:.3f}x fwd={fm:.2f} bwd={bm:.2f} sum={fm+bm:.2f}ms VRAM={vram:.0f}MB hits={hits}/{denom} nnz={an:.2f}%")
            out.append({
                "scale": _label, "name": f"{_label}_{tag}", "d_model": _d, "n_layers": _L, "batch_size": _bs,
                "bwd_flops_over_fwd_flops": bff, "bwd_ms_over_fwd_ms": bfm,
                "fwd_ms": fm, "bwd_ms": bm, "fwd_plus_bwd_ms": fm + bm,
                "peak_vram_mb": vram, "csc_hits": hits, "avg_nnz_pct": an,
                "layer_sparsity": [{"layer": li, "exact": n0, "a05": n05, "a10": n10, "a20": n20} for li, n0, n05, n10, n20 in _layer_stats],
            })

        def time_if_new(tag: str, *a, **kw):
            full_name = f"{label}_{tag}"
            if full_name in done_names:
                return
            time_trained(tag, *a, **kw)

        if args.append_purek:
            time_if_new("K_a005_auto_mxnv4sr_lm8", "mxfp8_nvfp4_sr_bwd", True, 0.05, 0.045, lm_mxfp8=True)
            time_if_new("K_a005_auto_nv4sr_lm8", "nvfp4_sr_bwd", True, 0.05, 0.045, lm_mxfp8=True)
            time_if_new("K_a005_str050_mxnv4sr_d4", "mxfp8_nvfp4_sr_bwd", True, 0.05, 0.045, adw=0.50, lm_dw=1.0, dw_mode="strided", lm_mxfp8=True, dw_bf16=False)
            time_if_new("K_a005_str033_nv4sr_d4", "nvfp4_sr_bwd", True, 0.05, 0.055, adw=0.33, lm_dw=1.0, dw_mode="strided", lm_mxfp8=True, dw_bf16=False)
            time_if_new("K_a000_exact_auto_nv4sr_lm8", "nvfp4_sr_bwd", True, 0.00, 0.045, lm_mxfp8=True)
            time_if_new("K_a000_exact_str033_nv4sr_d4", "nvfp4_sr_bwd", True, 0.00, 0.045, adw=0.33, lm_dw=1.0, dw_mode="strided", lm_mxfp8=True, dw_bf16=False)
            om = saved_opt[label]
            for row in out:
                if row["scale"] == label and "opt_ms" not in row:
                    row["opt_ms"] = om
                    row["total_ms"] = row["fwd_plus_bwd_ms"] + om
            out_path.write_text(json.dumps(out, indent=2))
            del m, opt, pairs
            torch.cuda.empty_cache()
            continue

        time_trained("compiled_bf16", "bf16", False, 0.0, 0.0, compiled=True)
        time_trained("mxfp8all_fused", "mxfp8_all", False, 0.0, 0.0)
        time_trained("mx_nvfp4sr_lm8_dense", "mxfp8_nvfp4_sr_bwd", False, 0.0, 0.0, lm_mxfp8=True)
        time_trained("nvfp4sr_lm8_dense", "nvfp4_sr_bwd", False, 0.0, 0.0, lm_mxfp8=True)
        time_trained("K_a010_auto_mxall", "mxfp8_all", True, 0.10, 0.025)
        time_trained("K_a010_auto_mxnv4sr_lm8", "mxfp8_nvfp4_sr_bwd", True, 0.10, 0.025, lm_mxfp8=True)
        time_trained("K_a010_auto_nv4sr_lm8", "nvfp4_sr_bwd", True, 0.10, 0.025, lm_mxfp8=True)
        time_trained("NS25_mxnv4sr_lm8", "mxfp8_nvfp4_sr_bwd", False, 0.0, 0.0, ns_p=0.25, lm_mxfp8=True)
        time_trained("NS25_nv4sr_lm8", "nvfp4_sr_bwd", False, 0.0, 0.0, ns_p=0.25, lm_mxfp8=True)
        time_trained("K_a010_str050_lm1_mxnv4sr", "mxfp8_nvfp4_sr_bwd", True, 0.10, 0.035, adw=0.50, lm_dw=1.0, dw_mode="strided", lm_mxfp8=True)
        time_trained("K_a010_str050_lm1_nv4sr", "nvfp4_sr_bwd", True, 0.10, 0.035, adw=0.50, lm_dw=1.0, dw_mode="strided", lm_mxfp8=True)
        time_trained("K_a010_str033_lm1_nv4sr", "nvfp4_sr_bwd", True, 0.10, 0.045, adw=0.33, lm_dw=1.0, dw_mode="strided", lm_mxfp8=True)
        time_trained("K_a010_fb25_mxnv4sr", "mxfp8_nvfp4_sr_bwd", True, 0.10, 0.025, lm_mxfp8=True, fb_p=0.25)
        time_trained("K_a010_fb25_str050_mxnv4sr", "mxfp8_nvfp4_sr_bwd", True, 0.10, 0.035, adw=0.50, lm_dw=1.0, dw_mode="strided", lm_mxfp8=True, fb_p=0.25)
        time_trained("K_a010_fb25_str050_mxnv4sr_d4", "mxfp8_nvfp4_sr_bwd", True, 0.10, 0.035, adw=0.50, lm_dw=1.0, dw_mode="strided", lm_mxfp8=True, fb_p=0.25, dw_bf16=False)
        time_trained("K_a010_fb25_str033_nv4sr", "nvfp4_sr_bwd", True, 0.10, 0.040, adw=0.33, lm_dw=1.0, dw_mode="strided", lm_mxfp8=True, fb_p=0.25)
        time_trained("K_a010_fb25_str033_nv4sr_d4", "nvfp4_sr_bwd", True, 0.10, 0.040, adw=0.33, lm_dw=1.0, dw_mode="strided", lm_mxfp8=True, fb_p=0.25, dw_bf16=False)
        time_trained("K_a010_fb25_str050_nv4sr_d4", "nvfp4_sr_bwd", True, 0.10, 0.035, adw=0.50, lm_dw=1.0, dw_mode="strided", lm_mxfp8=True, fb_p=0.25, dw_bf16=False)
        time_trained("K_a010_fb25_nv4sr", "nvfp4_sr_bwd", True, 0.10, 0.025, lm_mxfp8=True, fb_p=0.25)
        # Measure exact optimizer step latency (fused AdamW FP32 master + copy)
        ev_os = torch.cuda.Event(enable_timing=True)
        ev_oe = torch.cuda.Event(enable_timing=True)
        o_ts = []
        for _ in range(6):
            sc_o = StepContext(dev, seed=0); sc_o.loss_scale = 1.0; sc_o.reset_step(train_steps + 99, exact_mode=False)
            m.forward_exact(x, y).backward()
            ev_os.record()
            sync_grads_and_step(opt, pairs, 0.0)
            ev_oe.record()
            ev_oe.synchronize()
            o_ts.append(ev_os.elapsed_time(ev_oe))
        om = sorted(o_ts)[len(o_ts)//2]
        print(f"  [opt_ms] fused FP32-master AdamW = {om:.2f}ms")
        for row in out:
            if row["scale"] == label:
                row["opt_ms"] = om
                row["total_ms"] = row["fwd_plus_bwd_ms"] + om
        del m, opt, pairs
        torch.cuda.empty_cache()

    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path} ({len(out)} rows)")


if __name__ == "__main__":
    main()
