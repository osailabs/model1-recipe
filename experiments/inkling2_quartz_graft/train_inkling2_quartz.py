"""EXP-0136 Training, Evaluation, Zero-Shock Verification & Knockout Harness.

Runs strictly pure-BF16 (`BF16/BF16`) controlled 4-domain CPT experiments on H200 NVL:
  - Arm 0 (`base_ctrl_10m`): Untouched `OSAILABS/Inkling-2-3.6B-Base` (fixed R=3, 0 graft params)
  - Arm 1 (`quartz_graft_full_10m`): Zero-shock Quartz graft, full-BPTT Expected-Pop
  - Arm 2 (`quartz_graft_selbwd_10m` / `isoWC`): Zero-shock Quartz graft, same-precision BF16/BF16
      Anchored Selective Core Backprop (`1-in-4` full anchor, `3-in-4` detached `k>=1` + JFB/Tape bridge)
  - Arm 3 (`knockout`): Single-module knockout ablations on trained Arm 1 checkpoint
  - Arm 4 (`quartz_k4_10m`): Stretch `K_max=4` dynamic overthinking (60 eff layers for hard tokens)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch

    _no_grad = torch.no_grad
except ImportError:
    torch = None  # type: ignore[assignment]

    def _no_grad():  # type: ignore[no-redef]
        return lambda fn: fn

from experiments.inkling2_quartz_graft.modeling_inkling2_quartz import (
    QuartzGraftConfig,
    QuartzInkling2Engine,
    QuartzInkling2ForCausalLM,
    QuartzNorMuonCWD,
    compute_quartz_flops_per_token,
)

BASE_MODEL_DIR = Path("/home/riftuser/checkpoints/inkling2-3.6b-base")
DATA_DIR = Path("/home/riftuser/zeller_data/wave2_10m_goldilocks_iclm")
RUNS_DIR = Path("/home/riftuser/runs/exp136_inkling2_quartz")
H200_PEAK_BF16_TFLOPS = 989.0
LN2 = math.log(2.0)


def load_corpus(data_dir: Path, seq_len: int = 1024, seed: int = 42) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, float]]:
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    bpt_map: dict[str, float] = {k: float(v) for k, v in manifest["bytes_per_token"].items()}

    raw_train = np.fromfile(data_dir / "train/shard_00000.bin", dtype="<u4")
    n_train_seqs = len(raw_train) // seq_len
    train_arr = raw_train[: n_train_seqs * seq_len].reshape(n_train_seqs, seq_len).astype(np.int64)
    # Deterministic shared permutation across ALL arms so zero data-order confound
    perm = np.random.default_rng(seed).permutation(n_train_seqs)
    train_tokens = torch.from_numpy(train_arr[perm].copy())

    val_by_dom: dict[str, torch.Tensor] = {}
    for dom in ("code", "math", "science", "web"):
        raw_v = np.fromfile(data_dir / f"val_{dom}/shard_00000.bin", dtype="<u4")
        n_v = len(raw_v) // seq_len
        val_by_dom[dom] = torch.from_numpy(raw_v[: n_v * seq_len].reshape(n_v, seq_len).astype(np.int64).copy())
    return train_tokens, val_by_dom, bpt_map


def build_model_for_arm(
    arm: str,
    base_dir: Path,
    device: str = "cuda",
    *,
    max_passes: int = 4,
    halt_bias_init: float = -8.0,
) -> QuartzInkling2ForCausalLM:
    from transformers import AutoModelForCausalLM

    base = AutoModelForCausalLM.from_pretrained(
        str(base_dir),
        dtype=torch.bfloat16,
        device_map=device,
        experts_implementation="grouped_mm",
    )
    if arm == "base_ctrl":
        gcfg = QuartzGraftConfig(
            max_passes=max_passes,
            default_passes=3,
            enable_crystal_film=False,
            enable_echo_binder=False,
            enable_episodic_tape=False,
            enable_engram_pre=False,
            enable_ode_gate=False,
            enable_quartz_halt=False,
        )
    else:
        default_p = 4 if arm == "quartz_k4" else 3
        gcfg = QuartzGraftConfig(
            max_passes=max(max_passes, default_p),
            default_passes=default_p,
            enable_crystal_film=True,
            enable_echo_binder=True,
            enable_episodic_tape=True,
            enable_engram_pre=True,
            enable_ode_gate=True,
            enable_quartz_halt=True,
            halt_bias_init=halt_bias_init,
        )
    return QuartzInkling2ForCausalLM(base, gcfg)


def verify_tape_zero_skew(engine: QuartzInkling2Engine, sample_ids: torch.Tensor) -> dict[str, Any]:
    """Prove that `Tape_0` and `Tape_1` are invariant (`0.00e0`) to post-Pass-0 early exits."""
    engine.model.eval()
    m = engine.model
    if not m.is_active("episodic_tape") or m.episodic_tape is None:
        return {"skipped": True}
    with torch.no_grad():
        tr_full = engine.forward_trunk_passes(sample_ids, k_passes=3)
        t0_k, t0_v = tr_full["tape0_raw"]
        t1_k, t1_v = tr_full["tape1_raw"]
        # Simulate token positions < T/2 exiting early at k=1 (pass 0) vs k=2 vs k=3:
        # Check Pass-0 exit Tape_1 == Pass-2 exit Tape_1 (Tape_1 is never overwritten after k=0!)
        tr_k1 = engine.forward_trunk_passes(sample_ids, k_passes=1)
        t0_k_1, t0_v_1 = tr_k1["tape0_raw"]
        t1_k_1, t1_v_1 = tr_k1["tape1_raw"]
        d_t0 = float(max((t0_k - t0_k_1).abs().max().item(), (t0_v - t0_v_1).abs().max().item()))
        d_t1 = float(max((t1_k - t1_k_1).abs().max().item(), (t1_v - t1_v_1).abs().max().item()))
        # Also verify MemAssim causality: mutating tokens at t >= cut causes 0.00e0 change for t < cut!
        cut = sample_ids.shape[1] // 2
        perturbed_ids = sample_ids.clone()
        perturbed_ids[:, cut:] = (perturbed_ids[:, cut:] + 12345) % 199000
        tr_p = engine.forward_trunk_passes(perturbed_ids, k_passes=3)
        t1_kp, t1_vp = tr_p["tape1_raw"]
        k_orig_pk, v_orig_pk, mask = m.episodic_tape.pack_tape(t1_k, t1_v)
        k_pert_pk, v_pert_pk, _ = m.episodic_tape.pack_tape(t1_kp, t1_vp)
        assert m.mem_assim_entry is not None
        h_probe = tr_full["z_list"][0]
        r_orig = m.mem_assim_entry(h_probe, k_orig_pk, v_orig_pk, mask, m.clock_phases[1])
        r_pert = m.mem_assim_entry(h_probe, k_pert_pk, v_pert_pk, mask, m.clock_phases[1])
        d_causal = float((r_orig[:, :cut, :] - r_pert[:, :cut, :]).abs().max().item())
    return {
        "tape0_exit_k1_vs_k3_max_abs_diff": d_t0,
        "tape1_exit_k1_vs_k3_max_abs_diff": d_t1,
        "memassim_future_perturbation_max_abs_diff": d_causal,
        "zero_skew_pass": bool(d_t0 == 0.0 and d_t1 == 0.0 and d_causal == 0.0),
    }


@_no_grad()
def evaluate_4domain(
    engine: QuartzInkling2Engine,
    val_by_dom: dict[str, torch.Tensor],
    bpt_map: dict[str, float],
    *,
    k_passes: int = 3,
    bs: int = 8,
    max_seqs_per_dom: int = 64,
    detailed_anytime: bool = False,
) -> dict[str, Any]:
    engine.model.eval()
    cfg = engine.cfg
    gcfg = engine.gcfg
    seq_len = int(next(iter(val_by_dom.values())).shape[1])

    # Exact inference GFLOPs/tok for each exit k=1..k_passes
    inf_gflops_by_k: dict[int, float] = {
        k: compute_quartz_flops_per_token(cfg, gcfg, seq_len, n_passes=k, training_mode=False) / 1e9
        for k in range(1, k_passes + 1)
    }

    per_dom: dict[str, dict[str, Any]] = {}
    all_nll_exp: list[float] = []
    all_bpb_exp: list[float] = []
    all_nll_disc: list[float] = []
    all_bpb_disc: list[float] = []
    all_nll_oracle: list[float] = []
    all_bpb_oracle: list[float] = []
    all_pass_nll: list[list[float]] = [[] for _ in range(k_passes)]
    all_pass_bpb: list[list[float]] = [[] for _ in range(k_passes)]
    all_disc_passes: list[float] = []
    all_exp_passes: list[float] = []

    # Collect per-token stats across all 4 domains for Q1..Q4 difficulty analysis
    q_ce_ref: list[torch.Tensor] = []
    q_ce_p1: list[torch.Tensor] = []
    q_exit_k: list[torch.Tensor] = []
    q_exp_t: list[torch.Tensor] = []

    for dom in ("code", "math", "science", "web"):
        seqs = val_by_dom[dom][:max_seqs_per_dom]
        bpt = bpt_map[dom]
        exp_nll_sum = disc_nll_sum = orc_nll_sum = 0.0
        exp_tk_sum = disc_tk_sum = 0.0
        pass_nll_sums = [0.0] * k_passes
        exit_hist = np.zeros(k_passes, dtype=np.int64)
        tot_tok = 0

        for s0 in range(0, seqs.shape[0], bs):
            xb = seqs[s0 : s0 + bs].to(engine.device, dtype=torch.long, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                res = engine.compute_loss_step(
                    xb,
                    k_passes=k_passes,
                    slice_t=512,
                    do_backward=False,
                    return_per_token=detailed_anytime,
                )
            nt = float(xb.shape[0] * (xb.shape[1] - 1))
            tot_tok += int(nt)
            exp_nll_sum += float(res["nll"].item()) * nt
            exp_tk_sum += float(res["exp_ticks"].item()) * nt
            for k in range(k_passes):
                pass_nll_sums[k] += float(res["ce_by_pass"][k].item()) * nt

            if detailed_anytime:
                ek = res["exit_k_tok"]  # [B, T-1] in 0..k_passes-1
                disc_nll_sum += float(res["disc_nll_tok"].sum().item())
                orc_nll_sum += float(res["oracle_nll_tok"].sum().item())
                disc_tk_sum += float((ek.float() + 1.0).sum().item())
                for k in range(k_passes):
                    exit_hist[k] += int((ek == k).sum().item())
                # Keep compact CPU FP16 copies for exact quartile analysis
                q_ce_ref.append(res["ce_stack_tok"][:, :, -1].reshape(-1).to(torch.float32).cpu())
                q_ce_p1.append(res["ce_stack_tok"][:, :, 0].reshape(-1).to(torch.float32).cpu())
                q_exit_k.append((ek.reshape(-1).to(torch.float32) + 1.0).cpu())
                q_exp_t.append(res["exp_ticks_tok"].reshape(-1).to(torch.float32).cpu())

        inv_t = 1.0 / max(1, tot_tok)
        enll = exp_nll_sum * inv_t
        ebpb = enll / (LN2 * bpt)
        etk = exp_tk_sum * inv_t
        dom_rec: dict[str, Any] = {
            "nll": round(enll, 5),
            "bpb": round(ebpb, 5),
            "ppl": round(math.exp(min(enll, 20.0)), 3),
            "exp_passes": round(etk, 4),
            "bytes_per_token": round(bpt, 6),
        }
        all_nll_exp.append(enll)
        all_bpb_exp.append(ebpb)
        all_exp_passes.append(etk)

        for k in range(k_passes):
            pn = pass_nll_sums[k] * inv_t
            pb = pn / (LN2 * bpt)
            dom_rec[f"pass{k + 1}_nll"] = round(pn, 5)
            dom_rec[f"pass{k + 1}_bpb"] = round(pb, 5)
            all_pass_nll[k].append(pn)
            all_pass_bpb[k].append(pb)

        if detailed_anytime:
            dnll = disc_nll_sum * inv_t
            dbpb = dnll / (LN2 * bpt)
            onll = orc_nll_sum * inv_t
            obpb = onll / (LN2 * bpt)
            dtk = disc_tk_sum * inv_t
            dom_rec.update(
                {
                    "disc_nll": round(dnll, 5),
                    "disc_bpb": round(dbpb, 5),
                    "disc_passes": round(dtk, 4),
                    "oracle_nll": round(onll, 5),
                    "oracle_bpb": round(obpb, 5),
                    "exit_fracs": [round(float(x) / max(1, tot_tok), 4) for x in exit_hist.tolist()],
                }
            )
            all_nll_disc.append(dnll)
            all_bpb_disc.append(dbpb)
            all_nll_oracle.append(onll)
            all_bpb_oracle.append(obpb)
            all_disc_passes.append(dtk)
        per_dom[dom] = dom_rec

    mean_enll = float(np.mean(all_nll_exp))
    mean_ebpb = float(np.mean(all_bpb_exp))
    summary: dict[str, Any] = {
        "mean_nll": round(mean_enll, 5),
        "mean_bpb": round(mean_ebpb, 5),
        "mean_ppl": round(math.exp(min(mean_enll, 20.0)), 3),
        "mean_exp_passes": round(float(np.mean(all_exp_passes)), 4),
        "by_pass": {
            f"k{k + 1}": {
                "passes": k + 1,
                "eff_layers": int(cfg.loop_layer_index_start) + (k + 1) * (int(cfg.loop_layer_index_end) - int(cfg.loop_layer_index_start)) + (int(cfg.num_hidden_layers) - int(cfg.loop_layer_index_end)),
                "inf_gflops_tok": round(inf_gflops_by_k[k + 1], 3),
                "mean_nll": round(float(np.mean(all_pass_nll[k])), 5),
                "mean_bpb": round(float(np.mean(all_pass_bpb[k])), 5),
            }
            for k in range(k_passes)
        },
        "by_domain": per_dom,
    }
    if detailed_anytime:
        mean_dtk = float(np.mean(all_disc_passes))
        # Exact linear interpolation of GFLOPs/tok across exit pass fractions
        f_per_dom = [
            sum(per_dom[d]["exit_fracs"][k] * inf_gflops_by_k[k + 1] for k in range(k_passes))
            for d in ("code", "math", "science", "web")
        ]
        summary["mean_disc_nll"] = round(float(np.mean(all_nll_disc)), 5)
        summary["mean_disc_bpb"] = round(float(np.mean(all_bpb_disc)), 5)
        summary["mean_disc_passes"] = round(mean_dtk, 4)
        summary["mean_disc_gflops_tok"] = round(float(np.mean(f_per_dom)), 3)
        summary["mean_oracle_nll"] = round(float(np.mean(all_nll_oracle)), 5)
        summary["mean_oracle_bpb"] = round(float(np.mean(all_bpb_oracle)), 5)

        # Compute exact Q1..Q4 difficulty quartiles (both by final-pass NLL and by pass-1 surprise!)
        def _quartiles(ref_t: torch.Tensor, val_t: torch.Tensor) -> dict[str, float]:
            order = torch.argsort(ref_t)
            n = order.numel()
            q = {}
            for qi in range(4):
                s = (n * qi) // 4
                e = (n * (qi + 1)) // 4
                q[f"Q{qi + 1}"] = round(float(val_t[order[s:e]].mean().item()), 4)
            q["Q4_minus_Q1"] = round(q["Q4"] - q["Q1"], 4)
            return q

        ref_f = torch.cat(q_ce_ref)
        ref_p1 = torch.cat(q_ce_p1)
        ek_all = torch.cat(q_exit_k)
        et_all = torch.cat(q_exp_t)
        summary["quartiles_by_final_nll"] = {
            "disc_passes": _quartiles(ref_f, ek_all),
            "exp_passes": _quartiles(ref_f, et_all),
        }
        summary["quartiles_by_pass1_nll"] = {
            "disc_passes": _quartiles(ref_p1, ek_all),
            "exp_passes": _quartiles(ref_p1, et_all),
        }
    return summary


def run_smoke(args: argparse.Namespace) -> None:
    print("=== EXP-0136 SMOKE: Zero-Shock, Zero-Skew, Gradients, Parity & H200 Speed ===", flush=True)
    train_tokens, val_by_dom, bpt_map = load_corpus(DATA_DIR, seq_len=args.seq_len, seed=args.seed)
    device = "cuda"

    # 1. Official HF eager reference check on 1 batch (B=2, T=256)
    small_ids = val_by_dom["code"][:2, :256].to(device)
    base_model = build_model_for_arm("base_ctrl", BASE_MODEL_DIR, device=device)
    base_eng = QuartzInkling2Engine(base_model, seq_len=256, compile_layers=False)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        hf_out = base_model.base(input_ids=small_ids, use_cache=False)
        hf_logits = hf_out.logits[:, :-1, :].float()
        hf_nll = float(torch.nn.functional.cross_entropy(hf_logits.reshape(-1, hf_logits.shape[-1]), small_ids[:, 1:].reshape(-1)).item())
        eng_nll = float(base_eng.compute_loss_step(small_ids, k_passes=3, slice_t=256, do_backward=False)["nll"].item())
    print(f"[PARITY HF vs BF16-Triton Engine] hf_nll={hf_nll:.5f} | eng_nll={eng_nll:.5f} | |diff|={abs(hf_nll - eng_nll):.6f}", flush=True)

    # 2. Measure Step-0 untouched base NLL on 4 domains (8 seqs/dom for fast smoke)
    base_ev = evaluate_4domain(base_eng, val_by_dom, bpt_map, k_passes=3, bs=4, max_seqs_per_dom=8, detailed_anytime=False)
    print(f"[BASE STEP-0 4-dom (8 seq/dom)] mean_nll={base_ev['mean_nll']:.5f} mean_bpb={base_ev['mean_bpb']:.5f}", flush=True)
    del base_eng, base_model
    torch.cuda.empty_cache()

    # 3. Load Quartz-grafted model & check param breakdown, Step-0 zero-shock, K=1..4 NLL, and zero-skew tape!
    q_model = build_model_for_arm("quartz_full", BASE_MODEL_DIR, device=device, max_passes=4, halt_bias_init=args.halt_bias_init)
    pb = q_model.param_breakdown()
    print(f"[PARAMS] {json.dumps(pb)}", flush=True)
    q_eng = QuartzInkling2Engine(q_model, seq_len=args.seq_len, compile_layers=not args.no_compile)
    q_ev3 = evaluate_4domain(q_eng, val_by_dom, bpt_map, k_passes=3, bs=4, max_seqs_per_dom=8, detailed_anytime=True)
    d_step0 = q_ev3["mean_nll"] - base_ev["mean_nll"]
    d_step0_disc = q_ev3["mean_disc_nll"] - base_ev["mean_nll"]
    print(
        f"[QUARTZ STEP-0 ZERO-SHOCK] exp_nll={q_ev3['mean_nll']:.5f} (Δ={d_step0:+.6f}) | "
        f"disc_nll={q_ev3['mean_disc_nll']:.5f} (Δ={d_step0_disc:+.6f}) | "
        f"pass_nll={[q_ev3['by_pass'][f'k{k}']['mean_nll'] for k in (1, 2, 3)]}",
        flush=True,
    )
    q_ev4 = evaluate_4domain(q_eng, val_by_dom, bpt_map, k_passes=4, bs=4, max_seqs_per_dom=4, detailed_anytime=False)
    print(f"[QUARTZ STEP-0 K=4 PROBE] pass_nll={[q_ev4['by_pass'][f'k{k}']['mean_nll'] for k in (1, 2, 3, 4)]}", flush=True)
    # Check settle_k magnitudes on Step 0
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        tr_s = q_eng.forward_trunk_passes(val_by_dom["code"][:2].to(device), k_passes=4)
        print(
            f"[STEP-0 SETTLE_K] {[round(float(s.mean().item()), 4) for s in tr_s['settle_list']]} | "
            f"halt_probs={tr_s['halt_probs'].mean(dim=(0,1)).tolist()}",
            flush=True,
        )

    skew = verify_tape_zero_skew(q_eng, val_by_dom["math"][:2].to(device))
    print(f"[ZERO-SKEW TAPE PROOF] {json.dumps(skew)}", flush=True)

    # 4. 5-step smoke + gradient coverage audit (Step 1 AND Step 5 so zero-init upstream params wake!)
    opt = QuartzNorMuonCWD(q_model, lr_base=1e-4, lr_graft=1e-3, lr_engram_table=2e-4, lr_halt=args.lr_halt, seed=args.seed)
    nonzero_ever: set[str] = set()
    nan_count = 0
    for step in range(1, 6):
        opt.zero_grad(set_to_none=True)
        xb = train_tokens[(step - 1) * 4 : step * 4].to(device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            res = q_eng.compute_loss_step(
                xb, k_passes=3, beta_tick=args.beta_tick * (step / 5.0), anytime_aux_weight=args.anytime_aux_weight,
                slice_t=512, grad_accum=1, do_backward=True, selective_jfb=False, timing_events=True,
            )
        for name, p in q_model.named_parameters():
            if not name.startswith("base.") and p.grad is not None:
                if not torch.isfinite(p.grad).all():
                    nan_count += 1
                    print(f"  NAN/INF GRAD: {name}", flush=True)
                if p.grad.float().abs().max().item() > 0.0:
                    nonzero_ever.add(name)
        gn = float(torch.nn.utils.clip_grad_norm_(list(q_model.parameters()), 1.0).item())
        opt.step()
        print(
            f"  smoke_step={step} nll={float(res['nll']):.4f} tk={float(res['exp_ticks']):.4f} "
            f"gn={gn:.3f} fwd={res['fwd_ms']:.1f}ms bwd={res['bwd_ms']:.1f}ms b/f={res['bwd_ms']/max(1e-3,res['fwd_ms']):.3f}x "
            f"vram={torch.cuda.max_memory_allocated()/1e9:.1f}GB",
            flush=True,
        )
    all_graft_names = {n for n, p in q_model.named_parameters() if not n.startswith("base.") and p.requires_grad}
    missing_grad = sorted(all_graft_names - nonzero_ever)
    # Note: slice [3] of loop_router_bias / alpha_x0 is only active when k_passes >= 4
    print(f"[GRAFT GRAD COVERAGE] {len(nonzero_ever)}/{len(all_graft_names)} active | nan={nan_count} | missing={missing_grad}", flush=True)

    # 5. Micro-benchmark timing: B=4 vs B=8, Full vs Selective-JFB (strict BF16/BF16!)
    print("=== SAME-PRECISION BF16/BF16 TIMING BENCH (2 warmup + 4 timed) ===", flush=True)
    for bs_t in (4, 8):
        xb = train_tokens[:bs_t].to(device, dtype=torch.long)
        for mode_label, sel_flag in (("full", False), ("sel_jfb", True)):
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                f_ms_l, b_ms_l, o_ms_l = [], [], []
                for it in range(5):
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        r = q_eng.compute_loss_step(
                            xb, k_passes=3, beta_tick=args.beta_tick, anytime_aux_weight=args.anytime_aux_weight,
                            slice_t=512, grad_accum=1, do_backward=True, selective_jfb=sel_flag,
                            coda_probe_no_grad_on_sel=True, timing_events=True,
                        )
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    opt.step()
                    torch.cuda.synchronize()
                    o_ms = (time.perf_counter() - t0) * 1000.0
                    if it >= 2:
                        f_ms_l.append(r["fwd_ms"])
                        b_ms_l.append(r["bwd_ms"])
                        o_ms_l.append(o_ms)
                fm, bm, om = float(np.median(f_ms_l)), float(np.median(b_ms_l)), float(np.median(o_ms_l))
                tps_no_opt = (bs_t * args.seq_len) / ((fm + bm) / 1000.0)
                print(
                    f"  B={bs_t} {mode_label:8s}: fwd={fm:6.1f}ms bwd={bm:6.1f}ms opt={om:5.1f}ms "
                    f"b/f={bm/fm:.3f}x tok/s(no_opt)={tps_no_opt:8.0f} vram={torch.cuda.max_memory_allocated()/1e9:.1f}GB",
                    flush=True,
                )
            except torch.OutOfMemoryError:
                print(f"  B={bs_t} {mode_label:8s}: OOM (>143.8GB)", flush=True)
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()


def run_train(args: argparse.Namespace) -> None:
    train_tokens, val_by_dom, bpt_map = load_corpus(DATA_DIR, seq_len=args.seq_len, seed=args.seed)
    device = "cuda"
    run_dir = RUNS_DIR / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)

    if args.ckpt_dir and args.arm != "base_ctrl":
        print(f"  [RESUME CKPT] Loading weights from {args.ckpt_dir}", flush=True)
        model = QuartzInkling2ForCausalLM.load_checkpoint(args.ckpt_dir, device=device)
    else:
        model = build_model_for_arm(
            args.arm,
            BASE_MODEL_DIR,
            device=device,
            max_passes=4,
            halt_bias_init=args.halt_bias_init,
        )
    k_passes = 4 if args.arm == "quartz_k4" else 3
    pb = model.param_breakdown()
    engine = QuartzInkling2Engine(model, seq_len=args.seq_len, router_bias_gamma=1e-3, compile_layers=not args.no_compile)

    # Identical optimizer across ALL arms!
    opt = QuartzNorMuonCWD(
        model,
        lr_base=args.lr_base,
        lr_graft=args.lr_graft,
        lr_engram_table=args.lr_engram_table,
        lr_halt=args.lr_halt,
        weight_decay=args.weight_decay,
        cautious_wd=True,
        seed=args.seed,
    )

    toks_per_step = args.micro_bs * args.grad_accum * args.seq_len
    total_steps = args.steps
    warmup_steps = max(8, int(total_steps * 0.08))
    sel_mode = args.sel_bwd_mode
    anc_every = max(1, args.sel_bwd_anchor_every)

    # Compute exact training FLOPs/tok (honestly accounting for Coda probes and selective backward!)
    f_full_no_probe = compute_quartz_flops_per_token(model.base.config, model.graft_cfg, args.seq_len, n_passes=k_passes, include_coda_probes=False, training_mode=True)
    f_full_probe = compute_quartz_flops_per_token(model.base.config, model.graft_cfg, args.seq_len, n_passes=k_passes, include_coda_probes=True, training_mode=True)
    f_fwd_probe = compute_quartz_flops_per_token(model.base.config, model.graft_cfg, args.seq_len, n_passes=k_passes, include_coda_probes=True, training_mode=False)
    # Estimate exact selective bwd FLOPs from active Prelude(6) + Pass0(12) + Coda(6) vs full (36 + 12 + 12 = 60 eff layers)
    f_bwd_1pass_coda = compute_quartz_flops_per_token(model.base.config, model.graft_cfg, args.seq_len, n_passes=1, include_coda_probes=False, training_mode=False) * 2.0
    f_sel_step_fpt = f_fwd_probe + f_bwd_1pass_coda

    print(
        f"\n=== TRAIN [{args.run_name}] arm={args.arm} K={k_passes} sel={sel_mode}(anc={anc_every}) ===\n"
        f"  params={pb['total']/1e9:.4f}B (base={pb['base']/1e9:.4f}B + graft={pb['graft_total']/1e6:.2f}M) | "
        f"B={args.micro_bs}xga={args.grad_accum}xT={args.seq_len}={toks_per_step:,} tok/step | steps={total_steps}\n"
        f"  lr_base={args.lr_base:.1e} lr_graft={args.lr_graft:.1e} lr_eng_tab={args.lr_engram_table:.1e} "
        f"lr_halt={args.lr_halt:.1e} beta_tick=0->{args.beta_tick:.4f} aux={args.anytime_aux_weight:.3f}",
        flush=True,
    )

    # Step 0 eval
    t0 = time.perf_counter()
    ev0 = evaluate_4domain(
        engine, val_by_dom, bpt_map, k_passes=k_passes, bs=min(8, args.micro_bs),
        max_seqs_per_dom=args.val_seqs_per_domain, detailed_anytime=(args.arm != "base_ctrl"),
    )
    print(f"  [EVAL step=  0] mean_nll={ev0['mean_nll']:.5f} mean_bpb={ev0['mean_bpb']:.5f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    eval_hist: list[dict[str, Any]] = [{"step": 0, "tokens": 0, "cum_flops": 0.0, "wall_s": 0.0, **ev0}]

    metrics_f = (run_dir / "train_metrics.jsonl").open("w", encoding="utf-8")
    torch.cuda.reset_peak_memory_stats()
    t_train_start = time.perf_counter()
    train_wall_s = 0.0
    cum_flops = 0.0
    ptr = 0
    n_seqs = train_tokens.shape[0]
    fwd_sel_list: list[float] = []
    bwd_sel_list: list[float] = []
    fwd_anc_list: list[float] = []
    bwd_anc_list: list[float] = []
    opt_ms_list: list[float] = []
    step_ms_list: list[float] = []
    n_sel_steps = 0
    n_anc_steps = 0
    final_step = 0

    try:
        for step in range(1, total_steps + 1):
            final_step = step
            if step <= warmup_steps:
                lr_cur = args.lr_base * (step / warmup_steps)
            else:
                prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                lr_cur = args.lr_base * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr_cur * float(pg.get("lr_mult", 1.0))

            # Gentle linear ramp for beta_tick (EXP-0133 lesson: zero PI overshoot!)
            beta_cur = args.beta_tick * (step / max(1, total_steps))
            is_sel = (sel_mode == "anchored_jfb") and (step % anc_every != 1)
            if is_sel:
                n_sel_steps += 1
                step_fpt = f_sel_step_fpt
            else:
                n_anc_steps += 1
                step_fpt = f_full_probe if model.is_active("quartz_halt") else f_full_no_probe

            model.train()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            ts0 = time.perf_counter()

            nll_acc = torch.zeros((), device=device, dtype=torch.float32)
            tk_acc = torch.zeros((), device=device, dtype=torch.float32)
            fwd_sum = 0.0
            bwd_sum = 0.0
            for _ in range(args.grad_accum):
                if ptr + args.micro_bs > n_seqs:
                    ptr = 0
                xb = train_tokens[ptr : ptr + args.micro_bs].to(device, dtype=torch.long, non_blocking=True)
                ptr += args.micro_bs
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    res = engine.compute_loss_step(
                        xb,
                        k_passes=k_passes,
                        beta_tick=beta_cur,
                        anytime_aux_weight=args.anytime_aux_weight,
                        slice_t=512,
                        grad_accum=args.grad_accum,
                        do_backward=True,
                        selective_jfb=is_sel,
                        coda_probe_no_grad_on_sel=True,
                        timing_events=(step <= 5 or step % 4 == 1 or step % 4 == 2),
                    )
                nll_acc = nll_acc + res["nll"]
                tk_acc = tk_acc + res["exp_ticks"]
                if "fwd_ms" in res:
                    fwd_sum += res["fwd_ms"]
                    bwd_sum += res["bwd_ms"]

            gn = float(torch.nn.utils.clip_grad_norm_(list(model.parameters()), 1.0).item())
            torch.cuda.synchronize()
            to0 = time.perf_counter()
            opt.step()
            torch.cuda.synchronize()
            opt_ms = (time.perf_counter() - to0) * 1000.0
            bal = engine.update_router_biases()
            torch.cuda.synchronize()
            step_ms = (time.perf_counter() - ts0) * 1000.0
            train_wall_s += step_ms / 1000.0
            step_flops = float(toks_per_step) * step_fpt
            cum_flops += step_flops

            if step > 2:
                step_ms_list.append(step_ms)
                opt_ms_list.append(opt_ms)
                if fwd_sum > 0.0:
                    if is_sel:
                        fwd_sel_list.append(fwd_sum)
                        bwd_sel_list.append(bwd_sum)
                    else:
                        fwd_anc_list.append(fwd_sum)
                        bwd_anc_list.append(bwd_sum)

            s_nll = float(nll_acc.item() / args.grad_accum)
            s_tk = float(tk_acc.item() / args.grad_accum)
            tok_seen = step * toks_per_step
            tps = toks_per_step / max(1e-4, step_ms / 1000.0)
            mfu = (tps * step_fpt) / (H200_PEAK_BF16_TFLOPS * 1e12) * 100.0

            rec = {
                "step": step,
                "tokens": tok_seen,
                "is_sel": is_sel,
                "beta_tick": round(beta_cur, 5),
                "nll": round(s_nll, 5),
                "exp_ticks": round(s_tk, 4),
                "gn": round(gn, 3),
                "step_ms": round(step_ms, 1),
                "fwd_ms": round(fwd_sum, 1),
                "bwd_ms": round(bwd_sum, 1),
                "opt_ms": round(opt_ms, 1),
                "tok_per_s": round(tps, 1),
                "mfu_pct": round(mfu, 2),
                "train_wall_s": round(train_wall_s, 2),
                "cum_flops": cum_flops,
                **bal,
            }
            metrics_f.write(json.dumps(rec) + "\n")
            metrics_f.flush()

            if step <= 3 or step % 20 == 0 or step == total_steps:
                bf_str = f"{bwd_sum / max(1e-3, fwd_sum):.2f}x" if fwd_sum > 0 else "  -  "
                print(
                    f"  step={step:3d}/{total_steps} [{'S' if is_sel else 'A'}] +{tok_seen/1e6:5.2f}M tok | "
                    f"nll={s_nll:.4f} tk={s_tk:.3f} b={beta_cur:.4f} gn={gn:.2f} | "
                    f"{tps:7.0f} tok/s MFU={mfu:4.1f}% b/f={bf_str} opt={opt_ms:4.0f}ms | "
                    f"exp={bal['active_exp_mean']:.1f}/32 | tw={train_wall_s:.0f}s",
                    flush=True,
                )

            hit_iso_wc = args.max_train_wall_s > 0.0 and train_wall_s >= args.max_train_wall_s
            if step % args.eval_every == 0 or step == total_steps or hit_iso_wc:
                ev = evaluate_4domain(
                    engine, val_by_dom, bpt_map, k_passes=k_passes, bs=min(8, args.micro_bs),
                    max_seqs_per_dom=args.val_seqs_per_domain,
                    detailed_anytime=(args.arm != "base_ctrl"),
                )
                eval_hist.append(
                    {"step": step, "tokens": tok_seen, "cum_flops": cum_flops, "wall_s": round(train_wall_s, 2), **ev}
                )
                extra = ""
                if "mean_disc_bpb" in ev:
                    q_f = ev["quartiles_by_final_nll"]["disc_passes"]
                    p_n = [ev["by_pass"][f"k{k}"]["mean_nll"] for k in range(1, k_passes + 1)]
                    extra = f" disc_bpb={ev['mean_disc_bpb']:.5f} disc_tk={ev['mean_disc_passes']:.3f} Q4-Q1={q_f['Q4_minus_Q1']:+.3f} pass={[round(x, 3) for x in p_n]}"
                print(
                    f"  [EVAL step={step:3d}] nll={ev['mean_nll']:.5f} (Δ={ev['mean_nll']-ev0['mean_nll']:+.5f}) "
                    f"bpb={ev['mean_bpb']:.5f} tk={ev['mean_exp_passes']:.3f}{extra} tw={train_wall_s:.1f}s",
                    flush=True,
                )
                if hit_iso_wc:
                    print(f"  [ISO-WC STOP] reached train_wall_s={train_wall_s:.1f}s >= {args.max_train_wall_s:.1f}s", flush=True)
                    break
    finally:
        metrics_f.close()

    # Final anytime eval (also evaluate K=4 dynamic overthinking probe if model supports it!)
    final_ev = eval_hist[-1]
    k4_probe_ev: dict[str, Any] | None = None
    if args.arm in ("quartz_full", "quartz_selbwd") and k_passes == 3:
        k4_probe_ev = evaluate_4domain(
            engine, val_by_dom, bpt_map, k_passes=4, bs=min(8, args.micro_bs),
            max_seqs_per_dom=args.val_seqs_per_domain, detailed_anytime=True,
        )
        print(
            f"  [K=4 ZERO-SHOT OVERTHINK PROBE] pass4_nll={k4_probe_ev['by_pass']['k4']['mean_nll']:.5f} "
            f"pass4_bpb={k4_probe_ev['by_pass']['k4']['mean_bpb']:.5f} "
            f"disc_bpb={k4_probe_ev['mean_disc_bpb']:.5f} disc_tk={k4_probe_ev['mean_disc_passes']:.3f}",
            flush=True,
        )

    skew_proof = verify_tape_zero_skew(engine, val_by_dom["math"][:2].to(device))
    print(f"  [ZERO-SKEW PROOF] {json.dumps(skew_proof)}", flush=True)

    # Same-precision weighted timing report
    w_anc = n_anc_steps / max(1, n_anc_steps + n_sel_steps)
    w_sel = n_sel_steps / max(1, n_anc_steps + n_sel_steps)
    anc_fwd = float(np.median(fwd_anc_list)) if fwd_anc_list else 0.0
    anc_bwd = float(np.median(bwd_anc_list)) if bwd_anc_list else 0.0
    sel_fwd = float(np.median(fwd_sel_list)) if fwd_sel_list else 0.0
    sel_bwd = float(np.median(bwd_sel_list)) if bwd_sel_list else 0.0
    w_fwd = w_anc * anc_fwd + w_sel * sel_fwd
    w_bwd = w_anc * anc_bwd + w_sel * sel_bwd
    med_opt = float(np.median(opt_ms_list)) if opt_ms_list else 0.0
    med_step = float(np.median(step_ms_list)) if step_ms_list else 0.0
    steady_tps = (final_step * toks_per_step) / max(1e-3, train_wall_s)

    if args.save_ckpt:
        ckpt_out = run_dir / "ckpt"
        model.save_checkpoint(ckpt_out)
        print(f"  [SAVED CKPT] {ckpt_out}", flush=True)

    summary = {
        "run_name": args.run_name,
        "arm": args.arm,
        "k_passes": k_passes,
        "sel_bwd_mode": sel_mode,
        "sel_bwd_anchor_every": anc_every,
        "n_anc_steps": n_anc_steps,
        "n_sel_steps": n_sel_steps,
        "steps_completed": final_step,
        "tokens_seen": final_step * toks_per_step,
        "epochs": round((final_step * toks_per_step) / float(train_tokens.numel()), 4),
        "micro_bs": args.micro_bs,
        "grad_accum": args.grad_accum,
        "seq_len": args.seq_len,
        "lr_base": args.lr_base,
        "lr_graft": args.lr_graft,
        "lr_engram_table": args.lr_engram_table,
        "lr_halt": args.lr_halt,
        "beta_tick_max": args.beta_tick,
        "anytime_aux_weight": args.anytime_aux_weight,
        "halt_bias_init": args.halt_bias_init,
        "precision": "BF16/BF16",
        "params": pb,
        "train_wall_s": round(train_wall_s, 2),
        "total_wall_s": round(time.perf_counter() - t_train_start, 2),
        "steady_tok_per_s": round(steady_tps, 1),
        "cum_train_flops": cum_flops,
        "avg_train_gflops_tok": round((cum_flops / max(1, final_step * toks_per_step)) / 1e9, 3),
        "median_step_ms": round(med_step, 1),
        "median_opt_ms": round(med_opt, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "timing_bf16_bf16": {
            "anchor_fwd_ms": round(anc_fwd, 2),
            "anchor_bwd_ms": round(anc_bwd, 2),
            "anchor_bwd_over_fwd": round(anc_bwd / max(1e-3, anc_fwd), 4) if anc_fwd > 0 else None,
            "sel_fwd_ms": round(sel_fwd, 2),
            "sel_bwd_ms": round(sel_bwd, 2),
            "sel_bwd_over_fwd": round(sel_bwd / max(1e-3, sel_fwd), 4) if sel_fwd > 0 else None,
            "weighted_fwd_ms": round(w_fwd, 2),
            "weighted_bwd_ms": round(w_bwd, 2),
            "weighted_bwd_over_fwd": round(w_bwd / max(1e-3, w_fwd), 4) if w_fwd > 0 else None,
            "opt_ms": round(med_opt, 2),
        },
        "eval_step0": ev0,
        "eval_final": final_ev,
        "eval_k4_probe": k4_probe_ev,
        "eval_history": eval_hist,
        "graft_diagnostics": model.graft_diagnostics(),
        "zero_skew_proof": skew_proof,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== COMPLETE [{args.run_name}] | tw={train_wall_s:.1f}s | tok/s={steady_tps:.0f} | final_nll={final_ev['mean_nll']:.5f} | final_bpb={final_ev['mean_bpb']:.5f} ===", flush=True)


def run_knockout(args: argparse.Namespace) -> None:
    print(f"=== ARM 3 COMPONENT KNOCKOUT ABLATION on {args.ckpt_dir} ===", flush=True)
    _, val_by_dom, bpt_map = load_corpus(DATA_DIR, seq_len=args.seq_len, seed=args.seed)
    model = QuartzInkling2ForCausalLM.load_checkpoint(args.ckpt_dir, device="cuda")
    engine = QuartzInkling2Engine(model, seq_len=args.seq_len, compile_layers=False)

    configs = [
        ("full", {}),
        ("no_crystal_film", {"crystal_film": True}),
        ("no_echo_binder", {"echo_binder": True}),
        ("no_episodic_tape", {"episodic_tape": True}),
        ("no_engram_pre", {"engram_pre": True}),
        ("no_ode_gate", {"ode_gate": True}),
    ]
    results: dict[str, Any] = {}
    base_ev: dict[str, Any] | None = None
    for name, ko in configs:
        model.knockout_flags = dict(ko)
        ev = evaluate_4domain(
            engine, val_by_dom, bpt_map, k_passes=3, bs=min(8, args.micro_bs),
            max_seqs_per_dom=args.val_seqs_per_domain, detailed_anytime=True,
        )
        if base_ev is None:
            base_ev = ev
        d_nll = ev["mean_nll"] - base_ev["mean_nll"]
        d_bpb = ev["mean_bpb"] - base_ev["mean_bpb"]
        d_p3_nll = ev["by_pass"]["k3"]["mean_nll"] - base_ev["by_pass"]["k3"]["mean_nll"]
        d_p3_bpb = ev["by_pass"]["k3"]["mean_bpb"] - base_ev["by_pass"]["k3"]["mean_bpb"]
        dom_deltas = {
            d: round(ev["by_domain"][d]["pass3_nll"] - base_ev["by_domain"][d]["pass3_nll"], 5)
            for d in ("code", "math", "science", "web")
        }
        results[name] = {
            "knockout_flags": ko,
            "mean_nll": ev["mean_nll"],
            "mean_bpb": ev["mean_bpb"],
            "pass3_nll": ev["by_pass"]["k3"]["mean_nll"],
            "pass3_bpb": ev["by_pass"]["k3"]["mean_bpb"],
            "disc_bpb": ev["mean_disc_bpb"],
            "disc_passes": ev["mean_disc_passes"],
            "delta_exp_nll": round(d_nll, 5),
            "delta_exp_bpb": round(d_bpb, 5),
            "delta_pass3_nll": round(d_p3_nll, 5),
            "delta_pass3_bpb": round(d_p3_bpb, 5),
            "delta_pass3_nll_by_dom": dom_deltas,
        }
        print(
            f"  [{name:18s}] pass3_nll={ev['by_pass']['k3']['mean_nll']:.5f} (Δ={d_p3_nll:+.5f}) | "
            f"exp_nll={ev['mean_nll']:.5f} (Δ={d_nll:+.5f}) | by_dom_Δ={dom_deltas}",
            flush=True,
        )
    out_p = Path(args.ckpt_dir).parent / "knockout_results.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved knockout results to {out_p}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("smoke", "train", "knockout"), required=True)
    ap.add_argument("--arm", choices=("base_ctrl", "quartz_full", "quartz_selbwd", "quartz_k4"), default="quartz_full")
    ap.add_argument("--run-name", type=str, default="exp136_run")
    ap.add_argument("--ckpt-dir", type=str, default="")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--micro-bs", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--steps", type=int, default=320)
    ap.add_argument("--eval-every", type=int, default=80)
    ap.add_argument("--val-seqs-per-domain", type=int, default=64)
    ap.add_argument("--lr-base", type=float, default=1.0e-4)
    ap.add_argument("--lr-graft", type=float, default=1.0e-3)
    ap.add_argument("--lr-engram-table", type=float, default=2.0e-4)
    ap.add_argument("--lr-halt", type=float, default=4.0e-2)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--beta-tick", type=float, default=0.12)
    ap.add_argument("--anytime-aux-weight", type=float, default=0.05)
    ap.add_argument("--halt-bias-init", type=float, default=-8.0)
    ap.add_argument("--sel-bwd-mode", choices=("full", "anchored_jfb"), default="full")
    ap.add_argument("--sel-bwd-anchor-every", type=int, default=4)
    ap.add_argument("--max-train-wall-s", type=float, default=0.0)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--save-ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(RUNS_DIR / "inductor_cache"))
    if torch is not None and torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        torch._dynamo.config.cache_size_limit = 128
        if hasattr(torch._dynamo.config, "recompile_limit"):
            torch._dynamo.config.recompile_limit = 128

    if args.mode == "smoke":
        run_smoke(args)
    elif args.mode == "train":
        run_train(args)
    else:
        run_knockout(args)


if __name__ == "__main__":
    main()
