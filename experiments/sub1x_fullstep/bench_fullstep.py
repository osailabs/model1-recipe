"""EXP-0130 Full-Step Benchmark & Training Harness (matches EXP-0128 verbatim!).

Phase 1 (CPU, zero GPU contact):
  python bench_fullstep.py --dry-run-presets

Phase 2 (RTX 5070 sm_120a, exclusive GPU ownership after EXP-0129 finishes):
  $PY -u bench_fullstep.py --test-gpu
  $PY -u bench_fullstep.py --wide-bench --presets k_a010_mxnv4_sr k_a010_str050_mxnv4sr_d4 fs_m1_sar10 fs_m2_sar10_awr fs_m3_rht16 fs_m4_w2sp_exact fs_a1_blkskip_1e3 fs_a2_fp8_attn fs_a3_blkskip_fp8 fs_full_sar_awr_blkfp8 fs_full_rht16_w2_blkfp8
  $PY -u bench_fullstep.py --train-50m --presets fs_m1_sar10 fs_m2_sar10_awr fs_m3_rht16 fs_full_rht16_w2_blkfp8 --budgets isoWC_mx 1.00F

Protocol (identical to EXP-0128):
  - Dataset: /home/cameron/quartz_data/tinystories_50m_v1 (52,428,800 train tokens, 25 shards)
  - Held-out val: FULL 1,048,064 tokens (complete seq_len=512 windows), exact standard BF16 forward
  - val_bytes_per_token = 3.938723564147949
  - Wide scales: D512_8L (B=32), D768_12L (B=16), D1024_12L (B=8)
  - WSD schedule: lr=1.5e-3, warmup=0.05, cooldown=0.20, min_lr_ratio=0.05
  - Anchors from EXP-0128 results_round4_full50m.json:
      F50_base_compiled_bf16:  val_bpb=0.5762, 8.0352e15 FLOPs, ssWC=192.6s, tot=60.19ms
      F50_base_mxfp8all_fused: val_bpb=0.5780, 8.0365e15 FLOPs, ssWC=140.0s, tot=43.87ms
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
SUB1X_BACKPROP_DIR = SCRIPT_DIR.parent / "sub1x_backprop"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from methods_fullstep import (  # noqa: E402
    ALL_PRESETS,
    StepContextFullStep,
    build_fullstep_model_gpu,
    estimate_fullstep_flops,
    make_fullstep_preset,
)

DATA_DIR = Path("/home/cameron/quartz_data/tinystories_50m_v1")
VAL_BYTES_PER_TOKEN = 3.938723564147949
LN2 = math.log(2.0)
EXP128_ISO_FLOPS = 8035239565721600.0
EXP128_SS_WC_BF16 = 192.59361267089844
EXP128_SS_WC_MX8 = 140.00009501254272

WIDE_SCALES: list[tuple[str, int, int, int, int, int, int]] = [
    ("D512_8L", 512, 8, 8, 1536, 32, 1000),
    ("D768_12L", 768, 12, 12, 2304, 16, 700),
    ("D1024_12L", 1024, 12, 16, 3072, 8, 600),
]


def _load_exp128_bench() -> Any:
    if str(SUB1X_BACKPROP_DIR) not in sys.path:
        sys.path.insert(0, str(SUB1X_BACKPROP_DIR))
    import bench as B128

    return B128


def dry_run_presets(scales: list[str]) -> None:
    """CPU-safe analytical FLOP breakdown across all EXP-0130 presets and wide scales."""
    scale_map = {s[0]: s for s in WIDE_SCALES}
    for s_tag in scales:
        label, d_mod, n_l, n_h, ff, bs, _ts = scale_map[s_tag]
        print(f"\n=== Analytical FLOPs (ZERO GPU): {label} (D={d_mod}, L={n_l}, H={n_h}, FF={ff}, B={bs}, T=512) ===")
        ref_f = estimate_fullstep_flops(make_fullstep_preset("compiled_bf16", d_mod, n_l, n_h, ff), bs, 512, exact_mode=True)
        print(
            f"{'Preset':32s} {'fwd_G':>8s} {'bwd_G':>8s} {'tot_G':>8s} "
            f"{'b/f':>6s} {'ovh%':>6s} {'vs_BF16':>8s}"
        )
        for p in ALL_PRESETS:
            cfg = make_fullstep_preset(p, d_mod, n_l, n_h, ff)
            fl = estimate_fullstep_flops(cfg, bs, 512, exact_mode=False)
            ovh_pct = 100.0 * fl["overhead_flops"] / max(1.0, fl["total_flops"])
            speedup = ref_f["total_flops"] / max(1.0, fl["total_flops"])
            print(
                f"{p:32s} {fl['fwd_flops']/1e9:8.1f} {fl['bwd_flops']/1e9:8.1f} {fl['total_flops']/1e9:8.1f} "
                f"{fl['bwd_to_fwd']:6.3f}x {ovh_pct:5.2f}% {speedup:7.3f}x"
            )


def run_gpu_unit_tests() -> None:
    """Phase 2 RTX 5070 gradient/forward parity test suite."""
    import torch

    dev = torch.device("cuda")
    torch.manual_seed(123)
    bsz, t_len = 4, 256
    base = make_fullstep_preset("compiled_bf16", d=256, n_layers=4, n_heads=4, ff=768)
    base.seq_len = t_len
    x = torch.randint(0, 4096, (bsz, t_len), device=dev)
    y = torch.randint(0, 4096, (bsz, t_len), device=dev)

    ref_m = build_fullstep_model_gpu(base, device=dev)
    ref_m.to(dtype=torch.bfloat16)
    loss_ref = ref_m.forward_exact(x, y)
    loss_ref.backward()
    ref_g = {n: p.grad.float().clone() for n, p in ref_m.named_parameters() if p.grad is not None}

    test_presets = [
        "k_a010_mxnv4_sr", "k_a010_str050_mxnv4sr_d4", "k_a010_str050_nv4sr_d4",
        "fs_v2_nv4c", "fs_v2_nv4c_awr8", "fs_v2_rht16c",
        "fs_v2_nv4c_w2a00", "fs_v2_nv4c_w2a03", "fs_v2_nv4c_w2a10",
        "fs_v2_nv4c_flfast", "fs_v2_nv4c_swa64_w1", "fs_v2_nv4c_swa64_w2", "fs_v2_nv4c_swa32_w2",
        "fs_v2_full_str050_nv4c_w2a10_swa32", "fs_v2_full_str050_nv4c_w2a10_swa64",
        "fs_v2_full_str050_awr8_w2a10_swa32", "fs_v2_full_str050_rht16c_w2a10_swa32",
        "fs_v2_full_str050_mx8_w2a10_swa32",
        "fs_a3_relu2_attn",
    ]
    for pname in test_presets:
        cfg = make_fullstep_preset(pname, d=256, n_layers=4, n_heads=4, ff=768)
        cfg.seq_len = t_len
        m = build_fullstep_model_gpu(cfg, device=dev)
        m.to(dtype=torch.bfloat16)
        m.inner.load_state_dict(ref_m.inner.state_dict())
        sc = StepContextFullStep(device=dev, seed=7, sar_k_sigma_init=cfg.sar_k_sigma_init)
        # Run 2 steps so 1-step-lagged CSR/W2 sparse dispatch caches are ALSO exercised live!
        for st in range(2):
            sc.reset_step(st, exact_mode=False)
            sc.opt_step = st
            for p in m.parameters():
                p.grad = None
            loss = m.forward_train(x, y, sc)
            loss.backward()
            sc.finalize_fullstep_stats()
        dot = nr = nv = 0.0
        n_nan = 0
        for n, p in m.named_parameters():
            if p.grad is not None and n in ref_g:
                g = p.grad.float()
                if not torch.isfinite(g).all():
                    n_nan += 1
                rg = ref_g[n]
                dot += float((g * rg).sum().item())
                nr += float(rg.square().sum().item())
                nv += float(g.square().sum().item())
        cos = dot / (math.sqrt(nr * nv) + 1e-12)
        ratio = math.sqrt(nv) / (math.sqrt(nr) + 1e-12)
        print(
            f"  [{pname:36s}] loss={loss.item():.4f} (ref={loss_ref.item():.4f}) "
            f"cos={cos:.4f} norm={ratio:.3f} nan={n_nan} cache_left={len(sc.w_nv4_cache)}"
        )
        assert n_nan == 0, f"NaN in {pname}"
        assert len(sc.w_nv4_cache) == 0, f"Leaked w_nv4_cache in {pname}: {len(sc.w_nv4_cache)}"


def _peak_lr_multipliers(curve: list[dict[str, Any]], base_curve: list[dict[str, Any]], b128: Any) -> dict[str, Any]:
    """Unconfounded Peak-LR multipliers using ONLY points with frac <= 0.80 (pre-WSD cooldown)."""
    c_pk = [p for p in curve if p.get("frac", 1.0) <= 0.805]
    b_pk = [p for p in base_curve if p.get("frac", 1.0) <= 0.805]
    if len(c_pk) < 2 or len(b_pk) < 2:
        return {}
    return b128.compute_multipliers(c_pk, b_pk)


def run_train_50m(
    presets: list[str],
    budgets: list[str],
    lr: float = 1.5e-3,
    seed: int = 1337,
    out_file: str = "results_exp130_full50m.json",
    eval_stride: int = 1,
) -> None:
    """Phase 2 Full 52.43M TinyStories training confirmation matching EXP-0128 verbatim."""
    import numpy as np
    import torch

    B128 = _load_exp128_bench()
    r4_path = SUB1X_BACKPROP_DIR / "results_round4_full50m.json"
    if r4_path.exists():
        r4 = json.loads(r4_path.read_text())
        base_bf16, base_mx = r4[0], r4[1]
        iso_flops = float(base_bf16["cum_flops"])
        ss_wc_bf16 = base_bf16["total_ms"] * base_bf16["steps"] / 1000.0
        ss_wc_mx = base_mx["total_ms"] * base_mx["steps"] / 1000.0
    else:
        base_bf16 = base_mx = None
        iso_flops = EXP128_ISO_FLOPS
        ss_wc_bf16 = EXP128_SS_WC_BF16
        ss_wc_mx = EXP128_SS_WC_MX8

    out_path = SCRIPT_DIR / out_file
    results: list[dict[str, Any]] = json.loads(out_path.read_text()) if out_path.exists() else []
    done = {r["name"] for r in results}
    dev = torch.device("cuda")

    for preset in presets:
        cfg = make_fullstep_preset(preset, d=512, n_layers=8, n_heads=8, ff=1536)
        for btag in budgets:
            name = f"F130_{preset}_{btag}"
            if name in done:
                print(f"[skip] {name}")
                continue
            if btag == "isoWC_bf16":
                budget_kind, budget_val = "iso_wallclock", ss_wc_bf16
            elif btag == "isoWC_mx":
                budget_kind, budget_val = "iso_wallclock", ss_wc_mx
            elif btag.endswith("F"):
                budget_kind, budget_val = "iso_flop", float(btag[:-1]) * iso_flops
            elif btag.endswith("T"):
                budget_kind, budget_val = "iso_tokens", float(round(float(btag[:-1]) * 52_428_800))
            else:
                raise ValueError(f"Unknown budget tag: {btag}")

            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            loader = B128.TinyStoriesLoader(DATA_DIR, seq_len=cfg.seq_len, seed=seed)
            model = build_fullstep_model_gpu(cfg, device=dev)
            opt, pairs = B128.build_master_and_optimizer(model.inner, lr=lr)
            sc = StepContextFullStep(device=dev, seed=seed, sar_k_sigma_init=cfg.sar_k_sigma_init)
            # Zero double-counting: dynamic_runtime=True leaves dynamic savings/ovh to finalize_fullstep_stats()!
            f_sub = estimate_fullstep_flops(cfg, 32, cfg.seq_len, exact_mode=False, dynamic_runtime=True)

            ev_s = torch.cuda.Event(enable_timing=True)
            ev_f = torch.cuda.Event(enable_timing=True)
            ev_b = torch.cuda.Event(enable_timing=True)
            ev_o = torch.cuda.Event(enable_timing=True)

            cum_flops = cum_fwd_f = cum_bwd_f = cum_wc_ms = 0.0
            cum_toks = step = 0
            fwd_ts, bwd_ts, opt_ts, tot_ts = [], [], [], []
            curve: list[dict[str, Any]] = []
            if eval_stride <= 1:
                eval_fracs = [0.1 * (i + 1) for i in range(10)]
            else:
                eval_fracs = [0.1 * (i + 1) for i in range(0, 10, eval_stride)]
                if eval_fracs[-1] < 0.99:
                    eval_fracs.append(1.0)
            next_ev = 0
            nan_hit = False
            t0 = time.perf_counter()

            while True:
                frac = (cum_flops / budget_val) if budget_kind == "iso_flop" else ((cum_wc_ms / 1000.0) / budget_val if budget_kind == "iso_wallclock" else cum_toks / budget_val)
                if frac >= 1.0:
                    break
                cur_lr = B128.wsd_lr_by_frac(min(1.0, frac), lr, warmup_frac=0.05, cooldown_frac=0.20)
                x, y = loader.next_batch(32, dev)
                sc.reset_step(step, exact_mode=False)
                sc.opt_step = step
                torch.cuda.synchronize()
                ev_s.record()
                loss = model.forward_train(x, y, sc)
                ev_f.record()
                loss.backward()
                ev_b.record()
                ev_b.synchronize()
                sc.finalize_fullstep_stats()
                f_ms = ev_s.elapsed_time(ev_f)
                b_ms = ev_f.elapsed_time(ev_b)
                loss_val = float(loss.detach().item())

                ev_o_s = torch.cuda.Event(enable_timing=True)
                ev_o_s.record()
                gn = B128.sync_grads_and_step(opt, pairs, cur_lr, grad_clip=1.0)
                ev_o.record()
                ev_o.synchronize()
                o_ms = ev_o_s.elapsed_time(ev_o)
                t_ms = f_ms + b_ms + o_ms

                if not math.isfinite(loss_val) or not math.isfinite(gn):
                    nan_hit = True
                    break
                sf_fwd = max(1.0, f_sub["fwd_flops"] - sc.fwd_w2_saved_flops + sc.fwd_w2_extra_flops + sc.sar_extra_flops)
                sf_bwd = max(1.0, f_sub["bwd_flops"] - sc.mlp_saved_flops - sc.attn_saved_flops)
                cum_fwd_f += sf_fwd
                cum_bwd_f += sf_bwd
                cum_flops += sf_fwd + sf_bwd
                cum_wc_ms += t_ms
                cum_toks += 32 * cfg.seq_len
                if step >= 5:
                    fwd_ts.append(f_ms)
                    bwd_ts.append(b_ms)
                    opt_ts.append(o_ms)
                    tot_ts.append(t_ms)
                step += 1

                new_frac = (cum_flops / budget_val) if budget_kind == "iso_flop" else ((cum_wc_ms / 1000.0) / budget_val if budget_kind == "iso_wallclock" else cum_toks / budget_val)
                while next_ev < len(eval_fracs) and new_frac >= eval_fracs[next_ev] - 1e-6:
                    vbpb, vnll = B128.evaluate_val_bpb(model.inner, loader, batch_size=32, device=dev)
                    curve.append({
                        "step": step, "frac": round(new_frac, 4), "tokens": cum_toks,
                        "cum_flops": cum_flops, "cum_wallclock_sec": cum_wc_ms / 1000.0,
                        "train_loss": loss_val, "val_nll": vnll, "val_bpb": vbpb, "lr": cur_lr,
                    })
                    print(f"  [{name}] step={step:4d} frac={new_frac*100:5.1f}% val_bpb={vbpb:.4f} (tot={t_ms:.1f}ms b/f={b_ms/max(1e-6,f_ms):.2f}x)")
                    next_ev += 1

            f_med = float(np.median(fwd_ts)) if fwd_ts else 0.0
            b_med = float(np.median(bwd_ts)) if bwd_ts else 0.0
            o_med = float(np.median(opt_ts)) if opt_ts else 0.0
            t_med = float(np.median(tot_ts)) if tot_ts else 0.0
            rec: dict[str, Any] = {
                "name": name, "preset": preset, "budget": btag, "cfg": asdict(cfg),
                "steps": step, "tokens_seen": cum_toks,
                "cum_flops": cum_flops, "cum_fwd_flops": cum_fwd_f, "cum_bwd_flops": cum_bwd_f,
                "cum_wallclock_sec": cum_wc_ms / 1000.0, "host_elapsed_sec": time.perf_counter() - t0,
                "fwd_ms": f_med, "bwd_ms": b_med, "opt_ms": o_med, "total_ms": t_med,
                "bwd_ms_over_fwd_ms": b_med / max(1e-6, f_med),
                "bwd_flops_over_fwd_flops_avg": cum_bwd_f / max(1.0, cum_fwd_f),
                "peak_vram_mb": torch.cuda.max_memory_allocated() / (1024.0 * 1024.0),
                "final_val_bpb": curve[-1]["val_bpb"] if curve else None,
                "val_bpb_80": next((p["val_bpb"] for p in curve if p["frac"] >= 0.79), None),
                "nan_hit": nan_hit,
                "avg_sar_density": (sc.total_sar_density_sum / max(1, sc.total_sar_calls)),
                "avg_fwd_w2_nnz": (sc.total_fwd_w2_nnz_sum / max(1, sc.total_fwd_w2_calls)),
                "fwd_w2_sparse_hit_rate": (sc.total_fwd_w2_sparse_hits / max(1, sc.total_fwd_w2_calls)),
                "avg_attn_skip_rate": (sc.total_attn_skip_sum / max(1, sc.total_attn_calls)),
                "curve": curve,
            }
            if base_bf16 is not None:
                rec["vs_bf16"] = B128.compute_multipliers(curve, base_bf16["curve"])
                rec["vs_bf16_peak80"] = _peak_lr_multipliers(curve, base_bf16["curve"], B128)
            if base_mx is not None:
                rec["vs_mxfp8"] = B128.compute_multipliers(curve, base_mx["curve"])
                rec["vs_mxfp8_peak80"] = _peak_lr_multipliers(curve, base_mx["curve"], B128)
            results.append(rec)
            out_path.write_text(json.dumps(results, indent=2))
            del model, opt, pairs
            torch.cuda.empty_cache()


def run_wide_bench(presets: list[str], out_file: str = "results_exp130_wide.json", ckpt_dir: str = "/tmp/exp130_ckpts") -> None:
    """Phase 2 Wide LLM throughput, component breakdown & FLOP shootout at D=512 / 768 / 1024."""
    import torch

    B128 = _load_exp128_bench()
    dev = torch.device("cuda")
    ckpt_root = Path(ckpt_dir)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    out: list[dict[str, Any]] = []
    for label, d_mod, n_l, n_h, ff, bs, train_steps in WIDE_SCALES:
        print(f"\n=== EXP-0130 Wide Bench: {label} (B={bs}, T=512, train_steps={train_steps}) ===")
        loader = B128.TinyStoriesLoader(DATA_DIR, seq_len=512, seed=1337)
        warm_cfg = make_fullstep_preset("mxfp8all_fused", d_mod, n_l, n_h, ff)
        model = build_fullstep_model_gpu(warm_cfg, device=dev)
        ckpt_file = ckpt_root / f"{label}_s{train_steps}.pt"
        if ckpt_file.exists():
            print(f"  [cache] loading warmed checkpoint {ckpt_file}")
            sd = torch.load(ckpt_file, map_location=dev, weights_only=True)
            model.inner.load_state_dict(sd)
            x, y = loader.next_batch(bs, dev)
        else:
            opt, pairs = B128.build_master_and_optimizer(model.inner, lr=1.0e-3 if d_mod >= 768 else 1.5e-3)
            sc = StepContextFullStep(device=dev, seed=0)
            for s in range(1, train_steps + 1):
                x, y = loader.next_batch(bs, dev)
                sc.reset_step(s, exact_mode=False)
                sc.opt_step = s
                model.forward_train(x, y, sc).backward()
                sc.finalize_fullstep_stats()
                B128.sync_grads_and_step(opt, pairs, 1.0e-3 if d_mod >= 768 else 1.5e-3)
            torch.save({k: v.detach().cpu() for k, v in model.inner.state_dict().items()}, ckpt_file)
            del opt, pairs
            torch.cuda.empty_cache()

        ref_sd = {k: v.detach().clone() for k, v in model.inner.state_dict().items()}
        del model
        torch.cuda.empty_cache()
        x, y = loader.next_batch(bs, dev)
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_f = torch.cuda.Event(enable_timing=True)
        ev_b = torch.cuda.Event(enable_timing=True)
        ev_o0 = torch.cuda.Event(enable_timing=True)
        ev_o1 = torch.cuda.Event(enable_timing=True)

        bf16_tot = mx8_tot = None
        for pname in presets:
            cfg = make_fullstep_preset(pname, d_mod, n_l, n_h, ff)
            m_run = build_fullstep_model_gpu(cfg, device=dev)
            m_run.inner.load_state_dict(ref_sd)
            opt_t, pairs_t = B128.build_master_and_optimizer(m_run.inner, lr=1.0e-3 if d_mod >= 768 else 1.5e-3)
            sc_t = StepContextFullStep(device=dev, seed=0, sar_k_sigma_init=cfg.sar_k_sigma_init)
            # Zero double counting!
            fl = estimate_fullstep_flops(cfg, bs, 512, exact_mode=False, dynamic_runtime=True)
            for wi in range(6):
                sc_t.reset_step(train_steps + wi + 1, exact_mode=False)
                sc_t.opt_step = train_steps + wi + 1
                m_run.forward_train(x, y, sc_t).backward()
                sc_t.finalize_fullstep_stats()
                for p in m_run.parameters():
                    p.grad = None
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            f_ts, b_ts, o_ts, f_sv, f_ex, b_sv = [], [], [], [], [], []
            for it in range(16):
                sc_t.reset_step(train_steps + 10 + it, exact_mode=False)
                sc_t.opt_step = train_steps + 10 + it
                ev_s.record()
                loss = m_run.forward_train(x, y, sc_t)
                ev_f.record()
                loss.backward()
                ev_b.record()
                ev_b.synchronize()
                sc_t.finalize_fullstep_stats()
                f_ts.append(ev_s.elapsed_time(ev_f))
                b_ts.append(ev_f.elapsed_time(ev_b))
                f_sv.append(sc_t.fwd_w2_saved_flops)
                f_ex.append(sc_t.fwd_w2_extra_flops + sc_t.sar_extra_flops)
                b_sv.append(sc_t.mlp_saved_flops + sc_t.attn_saved_flops)
                if it < 8:
                    ev_o0.record()
                    B128.sync_grads_and_step(opt_t, pairs_t, 0.0, grad_clip=1.0)
                    ev_o1.record()
                    ev_o1.synchronize()
                    o_ts.append(ev_o0.elapsed_time(ev_o1))
                else:
                    for p in m_run.parameters():
                        p.grad = None
            # Component profiling pass (hook-free on normal timing above!)
            comp_sums: dict[str, list[float]] = {"attn_fwd": [], "attn_bwd": [], "mlp_fwd": [], "mlp_bwd": []}
            for it in range(6):
                sc_t.reset_step(train_steps + 40 + it, exact_mode=False)
                sc_t.opt_step = train_steps + 40 + it
                sc_t.prof_events = []
                loss_p = m_run.forward_train(x, y, sc_t)
                loss_p.backward()
                torch.cuda.synchronize()
                step_acc = {"attn_fwd": 0.0, "attn_bwd": 0.0, "mlp_fwd": 0.0, "mlp_bwd": 0.0}
                for tag, e0, e1 in sc_t.prof_events:
                    step_acc[tag] += e0.elapsed_time(e1)
                sc_t.prof_events = None
                sc_t.finalize_fullstep_stats()
                for k, v in step_acc.items():
                    comp_sums[k].append(v)
                for p in m_run.parameters():
                    p.grad = None

            def _med(vals: list[float]) -> float:
                s = sorted(vals)
                return s[len(s) // 2] if s else 0.0

            fm, bm, om = _med(f_ts), _med(b_ts), _med(o_ts)
            af, ab, mf, mb = _med(comp_sums["attn_fwd"]), _med(comp_sums["attn_bwd"]), _med(comp_sums["mlp_fwd"]), _med(comp_sums["mlp_bwd"])
            fwd_f = max(1.0, fl["fwd_flops"] - _med(f_sv) + _med(f_ex))
            bwd_f = max(1.0, fl["bwd_flops"] - _med(b_sv))
            vram = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            tot = fm + bm + om
            if pname == "compiled_bf16":
                bf16_tot = tot
            elif pname == "mxfp8all_fused":
                mx8_tot = tot
            row = {
                "scale": label, "preset": pname, "d_model": d_mod, "n_layers": n_l, "batch_size": bs,
                "fwd_ms": fm, "bwd_ms": bm, "opt_ms": om, "fwd_plus_bwd_ms": fm + bm, "total_ms": tot,
                "attn_fwd_ms": af, "attn_bwd_ms": ab, "attn_bwd_over_fwd": ab / max(1e-6, af),
                "mlp_fwd_ms": mf, "mlp_bwd_ms": mb, "mlp_bwd_over_fwd": mb / max(1e-6, mf),
                "bwd_ms_over_fwd_ms": bm / max(1e-6, fm),
                "fwd_gflops": fwd_f / 1e9, "bwd_gflops": bwd_f / 1e9, "total_gflops": (fwd_f + bwd_f) / 1e9,
                "bwd_flops_over_fwd_flops": bwd_f / fwd_f,
                "peak_vram_mb": vram,
                "avg_fwd_w2_nnz": sc_t.total_fwd_w2_nnz_sum / max(1, sc_t.total_fwd_w2_calls),
                "fwd_w2_sparse_hit_rate": sc_t.total_fwd_w2_sparse_hits / max(1, sc_t.total_fwd_w2_calls),
                "vs_bf16_x": (bf16_tot / tot) if bf16_tot else None,
                "vs_mx8_x": (mx8_tot / tot) if mx8_tot else None,
            }
            out.append(row)
            s_bf = f"{row['vs_bf16_x']:.2f}x" if row["vs_bf16_x"] else "  -  "
            s_mx = f"{row['vs_mx8_x']:.2f}x" if row["vs_mx8_x"] else "  -  "
            print(
                f"  [{pname:34s}] tot={tot:5.2f}ms (f={fm:5.2f} b={bm:5.2f} o={om:4.2f}) | "
                f"attn={af:4.2f}/{ab:4.2f}({ab/max(1e-6,af):.2f}x) mlp={mf:4.2f}/{mb:4.2f} | "
                f"b/f_F={bwd_f/fwd_f:.3f}x vsBF={s_bf} vsMX={s_mx} VRAM={vram:.0f}MB"
            )
            del m_run, opt_t, pairs_t
            torch.cuda.empty_cache()
        (SCRIPT_DIR / out_file).write_text(json.dumps(out, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description="EXP-0130 Full-Step Harness")
    ap.add_argument("--dry-run-presets", action="store_true", help="CPU-safe analytical FLOP breakdown.")
    ap.add_argument("--scales", nargs="+", default=["D512_8L", "D768_12L", "D1024_12L"])
    ap.add_argument("--test-gpu", action="store_true", help="Phase 2 GPU parity tests.")
    ap.add_argument("--wide-bench", action="store_true", help="Phase 2 D=512/768/1024 benchmark.")
    ap.add_argument("--train-50m", action="store_true", help="Phase 2 TinyStories 52.43M confirmation.")
    ap.add_argument("--presets", nargs="+", default=list(ALL_PRESETS))
    ap.add_argument("--budgets", nargs="+", default=["isoWC_mx", "1.00F"])
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--eval-stride", type=int, default=1)
    ap.add_argument("--out", default="results_exp130_full50m.json")
    ap.add_argument("--wide-out", default="results_exp130_wide.json")
    args = ap.parse_args()

    if args.dry_run_presets or not (args.test_gpu or args.wide_bench or args.train_50m):
        dry_run_presets(args.scales)
        return
    if args.test_gpu:
        run_gpu_unit_tests()
    if args.wide_bench:
        run_wide_bench(args.presets, out_file=args.wide_out)
    if args.train_50m:
        run_train_50m(args.presets, args.budgets, lr=args.lr, seed=args.seed, out_file=args.out, eval_stride=args.eval_stride)


if __name__ == "__main__":
    main()
