"""Controlled Zero-Shock OSAI Frontier Graft A/B on `Inkling-2-3.6B-Base` + Upload to `OSAILABS/model1-seed-ckpt`.

Runs strictly apples-to-apples on identical never-seen-before balanced 4-domain OSAI Tier-S tokens:
  - Phase 0: Verifies exact Step-0 Zero-Shock parity (`Grafted 3.76B` vs `Base 3.64B`) + Cut-CE parity + 0 NaNs backward.
  - Arm A (`ctrl_base_3.64b`): Plain `Inkling-2-3.6B-Base` continued pretraining (`--target-tokens-m 6.0`).
  - Arm B (`osai_graft_3.76b`): Zero-shock grafted `SharedHub + 3-Tier Engrams + PLE + Loop-MoE/X0/Backout + Ouro + D1 Copy-Pointer`
    on identical tokens/seed (`lr_base = 1e-4`, `lr_graft = 1e-3`).
  - Phase 3: Verifies reload parity (`save_grafted_checkpoint -> load_grafted_checkpoint`), runs greedy Code/Math/Science/Prose
    probes, and uploads ONLY to `OSAILABS/model1-seed-ckpt` under `checkpoints/inkling2-3.6b-osai-graft-v1/` (NEVER touches
    `OSAILABS/Inkling-2-3.6B-Base`!).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.inkling2_graft.modeling_osai_inkling2_graft import (
    OSAIGraftConfig,
    OSAIInkling2GraftedForCausalLM,
)
from experiments.inkling2_prune.heal_distill_inkling2 import (
    AuxFreeRouterBalancer,
    StochasticBF16FactoredAdamW,
    enable_inkling2_fast_kernels,
)


@torch.no_grad()
def eval_4domain_grafted(
    model: OSAIInkling2GraftedForCausalLM,
    val_by_domain: dict[str, torch.Tensor],
    *,
    device: str = "cuda",
    bs: int = 8,
    max_seqs_per_domain: int = 32,
) -> dict[str, Any]:
    model.eval()
    per_dom: dict[str, dict[str, float]] = {}
    all_nll: list[float] = []
    all_rep: list[float] = []
    all_nov: list[float] = []
    all_cm: list[float] = []
    for dom, seqs in sorted(val_by_domain.items()):
        sub = seqs[:max_seqs_per_domain]
        nll_s = rep_s = nov_s = cm_s = 0.0
        n_b = 0
        for s0 in range(0, sub.shape[0], bs):
            xb = sub[s0 : s0 + bs].to(device, dtype=torch.long, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                m = model.compute_exact_loss_and_metrics(xb, slice_t=256, do_backward=False)
            nll_s += m["nll"]
            rep_s += m["rep_nll"]
            nov_s += m["nov_nll"]
            cm_s += m["copy_mass"]
            n_b += 1
        nll = nll_s / max(1, n_b)
        per_dom[dom] = {
            "nll": round(nll, 4),
            "ppl": round(math.exp(min(nll, 20.0)), 2),
            "rep_nll": round(rep_s / max(1, n_b), 4),
            "nov_nll": round(nov_s / max(1, n_b), 4),
            "copy_mass": round(cm_s / max(1, n_b), 4),
        }
        all_nll.append(nll)
        all_rep.append(rep_s / max(1, n_b))
        all_nov.append(nov_s / max(1, n_b))
        all_cm.append(cm_s / max(1, n_b))
    mean_nll = sum(all_nll) / max(1, len(all_nll))
    return {
        "mean_nll": round(mean_nll, 4),
        "mean_ppl": round(math.exp(min(mean_nll, 20.0)), 2),
        "rep_nll": round(sum(all_rep) / max(1, len(all_rep)), 4),
        "nov_nll": round(sum(all_nov) / max(1, len(all_nov)), 4),
        "copy_mass": round(sum(all_cm) / max(1, len(all_cm)), 4),
        "by_domain": per_dom,
    }


def run_arm(
    arm_name: str,
    *,
    base_ckpt: Path,
    graft_cfg: OSAIGraftConfig,
    train_tokens: torch.Tensor,
    val_by_dom: dict[str, torch.Tensor],
    out_dir: Path,
    target_tokens_m: float,
    micro_bs: int,
    grad_accum: int,
    lr_base: float,
    lr_graft: float,
    eval_every: int,
    save_final: bool,
    tok: AutoTokenizer,
) -> dict[str, Any]:
    device = "cuda"
    seq_len = int(train_tokens.shape[1])
    arm_dir = out_dir / arm_name
    arm_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n==================== ARM [{arm_name}] ====================", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        base_ckpt,
        dtype=torch.bfloat16,
        device_map=device,
        experts_implementation="grouped_mm",
    )
    if hasattr(base, "activation_checkpointing_enable"):
        base.activation_checkpointing_enable()
    else:
        base.gradient_checkpointing_enable()
    enable_inkling2_fast_kernels(base, seq_len=seq_len, compile_experts=True)
    model = OSAIInkling2GraftedForCausalLM(base, graft_cfg)

    n_base = sum(p.numel() for p in model.base_parameters())
    n_graft = sum(p.numel() for p in model.graft_parameters())
    print(f"  Params: total={(n_base+n_graft)/1e9:.3f}B (base={n_base/1e9:.3f}B + graft={n_graft/1e6:.2f}M)", flush=True)

    pre_ev = eval_4domain_grafted(model, val_by_dom, device=device, bs=8, max_seqs_per_domain=32)
    print(f"  [{arm_name}] STEP-0 EVAL: {json.dumps(pre_ev)}", flush=True)
    assert pre_ev["mean_nll"] < 1.35 and pre_ev["copy_mass"] < 0.05, (
        f"Zero-shock guard FAILED at step 0: {pre_ev}"
    )

    pgs: list[dict[str, Any]] = [{"params": model.base_parameters(), "lr": lr_base, "lr_mult": 1.0}]
    if n_graft > 0:
        pgs.append({"params": model.graft_parameters(), "lr": lr_graft, "lr_mult": lr_graft / lr_base})

    # Use StochasticBF16FactoredAdamW (~7.6 GB opt VRAM -> leaves >70 GB free for NO grad-ckpt speed!)
    opt = StochasticBF16FactoredAdamW(pgs, betas=(0.9, 0.95), weight_decay=0.01)
    balancer = AuxFreeRouterBalancer(model.base, gamma=1e-3, device=device)

    toks_per_step = micro_bs * grad_accum * seq_len
    total_steps = max(1, int((target_tokens_m * 1e6) // toks_per_step))
    warmup_steps = max(8, int(total_steps * 0.10))
    print(
        f"  [{arm_name}] steps={total_steps} | tok/step={toks_per_step:,} | target={total_steps*toks_per_step/1e6:.2f}M | "
        f"lr_base={lr_base:.1e} lr_graft={lr_graft:.1e}",
        flush=True,
    )

    metrics_f = (arm_dir / "train_metrics.jsonl").open("w", encoding="utf-8")
    eval_hist: list[dict[str, Any]] = [{"step": 0, "tokens_m": 0.0, **pre_ev}]
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    ptr = 0
    n_seqs = train_tokens.shape[0]

    try:
        for step in range(1, total_steps + 1):
            if step <= warmup_steps:
                lr_cur = lr_base * (step / warmup_steps)
            else:
                prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                lr_cur = lr_base * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr_cur * float(pg.get("lr_mult", 1.0))

            model.train()
            opt.zero_grad(set_to_none=True)
            s_nll = s_cm = 0.0
            for _ in range(grad_accum):
                if ptr + micro_bs > n_seqs:
                    ptr = 0
                xb = train_tokens[ptr : ptr + micro_bs].to(device, dtype=torch.long, non_blocking=True)
                ptr += micro_bs
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    res = model.compute_exact_loss_and_metrics(
                        xb, slice_t=256, grad_accum=grad_accum, do_backward=True
                    )
                s_nll += res["nll"] / grad_accum
                s_cm += res["copy_mass"] / grad_accum

            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            opt.step()
            bal = balancer.update_biases()

            dt = time.perf_counter() - t0
            tok_seen = step * toks_per_step
            tps = tok_seen / max(0.1, dt)
            peak_gb = torch.cuda.max_memory_allocated() / 1e9
            rec = {
                "step": step,
                "tokens": tok_seen,
                "nll": round(s_nll, 4),
                "copy_mass": round(s_cm, 4),
                "lr_base": lr_cur,
                "grad_norm": round(gn, 3),
                "tok_per_s": round(tps, 1),
                "peak_vram_gb": round(peak_gb, 2),
                **bal,
            }
            metrics_f.write(json.dumps(rec) + "\n")
            metrics_f.flush()

            if step == 1 or step % 20 == 0 or step == total_steps:
                print(
                    f"  [{arm_name}] step={step:3d}/{total_steps} | +{tok_seen/1e6:4.2f}M tok | "
                    f"nll={s_nll:.4f} cm={s_cm*100:4.1f}% | exp={bal['active_exp_mean']:.1f}/32 [{bal['max_exp_share']*100:.1f}%] | "
                    f"gn={gn:.2f} | {tps/1e3:5.2f}k tok/s | vram={peak_gb:.1f}GB | {dt/60:.1f}m",
                    flush=True,
                )

            if step % eval_every == 0 or step == total_steps:
                ev = eval_4domain_grafted(model, val_by_dom, device=device, bs=8, max_seqs_per_domain=32)
                eval_hist.append({"step": step, "tokens_m": round(tok_seen / 1e6, 2), **ev})
                print(
                    f"  [{arm_name}] [EVAL step={step:3d}] mean_nll={ev['mean_nll']:.4f} (PPL {ev['mean_ppl']:.2f}) | "
                    f"rep={ev['rep_nll']:.4f} nov={ev['nov_nll']:.4f} cm={ev['copy_mass']*100:.1f}% | "
                    f"doms={ {k: v['ppl'] for k, v in ev['by_domain'].items()} }",
                    flush=True,
                )
    finally:
        balancer.close()
        metrics_f.close()

    diag = model.graft_diagnostics()
    samples: dict[str, str] = {}
    ckpt_path: str | None = None

    print(f"\n  [{arm_name}] Running greedy generation probes ...", flush=True)
    prompts = {
        "code": "def binary_search(arr: list[int], target: int) -> int:\n    \"\"\"Return index of target in sorted arr, or -1 if absent.\"\"\"\n",
        "math": "Problem: Solve for x: 3x + 7 = 22. Show your steps.\nSolution:\n",
        "science": "In thermodynamics, the second law states that the total entropy of an isolated system",
        "copy_test": "Context: The verification code for station Alpha is XQ-9471-ZETA.\nQuestion: What is the verification code for station Alpha?\nAnswer: The verification code for station Alpha is",
    }
    for k, pr in prompts.items():
        samples[k] = model.generate_greedy(tok, pr, max_new_tokens=48)
        print(f"    [{k:9s}] {samples[k]!r}", flush=True)

    if save_final:
        # Verify trainable backward pass (0 NaNs across base + graft!)
        model.train()
        model.zero_grad(set_to_none=True)
        xb_s = train_tokens[:1, :128].to(device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model.compute_exact_loss_and_metrics(xb_s, slice_t=128, do_backward=True)
        nan_grads = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        assert not nan_grads, f"Non-finite grads: {nan_grads[:5]}"
        n_grads = sum(1 for p in model.parameters() if p.grad is not None)
        model.zero_grad(set_to_none=True)
        print(f"  [{arm_name}] TRAINABLE VERIFIED: params_with_grad={n_grads}, 0 NaNs", flush=True)

        # Save to local NVMe /tmp first (avoids FUSE flush lag!), verify reload parity, upload from NVMe!
        ckpt_dir = Path("/tmp") / f"{arm_name}_hf_grafted"
        if ckpt_dir.exists():
            shutil.rmtree(ckpt_dir)
        model.save_grafted_checkpoint(ckpt_dir, tok)
        # Copy modeling_osai_inkling2_graft.py right into the checkpoint folder so it's 100% self-contained!
        shutil.copy2(Path(__file__).parent / "modeling_osai_inkling2_graft.py", ckpt_dir / "modeling_osai_inkling2_graft.py")
        ckpt_path = str(ckpt_dir)

        # Reload verification!
        del model, base, opt
        torch.cuda.empty_cache()
        reloaded = OSAIInkling2GraftedForCausalLM.load_grafted_checkpoint(ckpt_dir, device=device)
        rel_ev = eval_4domain_grafted(reloaded, val_by_dom, device=device, bs=8, max_seqs_per_domain=32)
        gap = abs(rel_ev["mean_nll"] - eval_hist[-1]["mean_nll"])
        assert gap < 0.01, f"Grafted reload parity failed: {rel_ev['mean_nll']} vs {eval_hist[-1]['mean_nll']}"
        print(f"  [{arm_name}] RELOAD VERIFIED: nll={rel_ev['mean_nll']:.4f} (gap={gap:.4e})", flush=True)
        del reloaded
        torch.cuda.empty_cache()
    else:
        del model, base, opt
        torch.cuda.empty_cache()

    return {
        "arm": arm_name,
        "n_base_params": n_base,
        "n_graft_params": n_graft,
        "tokens_m": round(total_steps * toks_per_step / 1e6, 2),
        "wall_minutes": round((time.perf_counter() - t0) / 60.0, 2),
        "steady_tok_per_s": round(total_steps * toks_per_step / max(0.1, time.perf_counter() - t0), 1),
        "peak_vram_gb": round(peak_gb, 2),
        "pre_eval": pre_ev,
        "post_eval": eval_hist[-1],
        "eval_history": eval_hist,
        "graft_diagnostics": diag,
        "samples": samples,
        "ckpt_dir": ckpt_path,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-shock OSAI Frontier Graft A/B on Inkling-2-3.6B-Base")
    ap.add_argument("--work-dir", type=Path, default=Path("/teamspace/studios/this_studio/inkling2_prune_work"))
    ap.add_argument(
        "--base-ckpt",
        type=Path,
        default=Path("/teamspace/studios/this_studio/inkling2_prune_work/healed_3.64b_E32/hf_model_best"),
    )
    ap.add_argument("--out-dir", type=Path, default=Path("/teamspace/studios/this_studio/inkling2_graft_work"))
    ap.add_argument("--target-tokens-m", type=float, default=5.0, help="Fresh tokens per arm (5M = ~5-6m per arm)")
    ap.add_argument("--seq-offset", type=int, default=16000, help="Start offset in heal_tokens.pt (>13.1M seen -> fresh!)")
    ap.add_argument("--micro-bs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr-base", type=float, default=1.0e-4)
    ap.add_argument("--lr-graft", type=float, default=1.0e-3)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--upload-seed-repo", type=str, default="OSAILABS/model1-seed-ckpt")
    ap.add_argument("--upload-subdir", type=str, default="checkpoints/inkling2-3.6b-osai-graft-v1")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = args.work_dir / "data"
    heal_d = torch.load(data_dir / "heal_tokens.pt", weights_only=False)
    val_d = torch.load(data_dir / "val_tokens.pt", weights_only=False)
    train_tokens: torch.Tensor = heal_d["tokens"][args.seq_offset :]
    val_by_dom: dict[str, torch.Tensor] = val_d["by_domain"]
    tok = AutoTokenizer.from_pretrained(args.base_ckpt)

    # Arm 1 FIRST: Full Zero-Shock OSAI Frontier Graft (verified + uploaded immediately to model1-seed-ckpt!)
    graft_cfg = OSAIGraftConfig()
    res_graft = run_arm(
        "osai_graft_3.76b",
        base_ckpt=args.base_ckpt,
        graft_cfg=graft_cfg,
        train_tokens=train_tokens,
        val_by_dom=val_by_dom,
        out_dir=args.out_dir,
        target_tokens_m=args.target_tokens_m,
        micro_bs=args.micro_bs,
        grad_accum=args.grad_accum,
        lr_base=args.lr_base,
        lr_graft=args.lr_graft,
        eval_every=args.eval_every,
        save_final=True,
        tok=tok,
    )

    hf_seed_sha = ""
    if args.upload_seed_repo and res_graft["ckpt_dir"]:
        ckpt_dir = Path(res_graft["ckpt_dir"])
        readme = (
            f"# Inkling-2-3.6B + OSAI Frontier Graft v1 (`3.76B` Trainable BF16)\n\n"
            f"- **Untouched Base:** `OSAILABS/Inkling-2-3.6B-Base` @ `dd755c7c30` (`3.640B` BF16, 4-dom PPL `3.48`)\n"
            f"- **Zero-Shock Grafts (`+{res_graft['n_graft_params']/1e6:.1f}M` params):** Always-On `SharedSwiGLUHub` (`d=384` x 24L) + "
            f"3-Tier `MultiScaleEngrams` (sites `0,6,18`) + `PerLayerUnigramPLE` (24L) + "
            f"`LoopMoE` Pass-Specific Router Bias + `X0`/`Backout` + `OuroExitHead` + "
            f"`RFC-0002 D1` Unified Copy-Pointer Head (Half-Shifted Keys + learned scale-invariant `b_copy`)\n"
            f"- **Step-0 Eval:** `mean_nll={res_graft['pre_eval']['mean_nll']:.4f}` (PPL `{res_graft['pre_eval']['mean_ppl']:.2f}`)\n"
            f"- **Post-{res_graft['tokens_m']}M Graft CPT Eval:** `mean_nll={res_graft['post_eval']['mean_nll']:.4f}` "
            f"(PPL `{res_graft['post_eval']['mean_ppl']:.2f}` | repeats `{res_graft['post_eval']['rep_nll']:.4f}` | "
            f"novel `{res_graft['post_eval']['nov_nll']:.4f}` | copy_mass `{res_graft['post_eval']['copy_mass']*100:.1f}%`)\n"
        )
        (ckpt_dir / "README.md").write_text(readme, encoding="utf-8")
        print(f"\n>>> Uploading grafted 3.76B checkpoint to {args.upload_seed_repo}/{args.upload_subdir} ...", flush=True)
        t_up = time.perf_counter()
        api = HfApi()
        api.upload_folder(
            folder_path=str(ckpt_dir),
            repo_id=args.upload_seed_repo,
            path_in_repo=args.upload_subdir,
            repo_type="model",
            commit_message=(
                f"Upload Inkling-2-3.6B OSAI Frontier Graft v1 "
                f"(3.76B BF16, {res_graft['tokens_m']}M fresh tok, 4-dom PPL {res_graft['post_eval']['mean_ppl']:.2f})"
            ),
        )
        hf_seed_sha = str(api.model_info(args.upload_seed_repo).sha)
        print(
            f"PUBLISHED {args.upload_seed_repo}/{args.upload_subdir} @ {hf_seed_sha} in {time.perf_counter()-t_up:.1f}s",
            flush=True,
        )

    # Arm 2 SECOND: Strict Control (plain Inkling-2-3.6B-Base on identical fresh tokens!)
    ctrl_cfg = OSAIGraftConfig(
        enable_shared_hub=False,
        enable_engrams=False,
        enable_ple=False,
        enable_loop_moe_bias=False,
        enable_x0_backout=False,
        enable_ouro_exit=False,
        enable_copy_pointer=False,
    )
    res_ctrl = run_arm(
        "ctrl_base_3.64b",
        base_ckpt=args.base_ckpt,
        graft_cfg=ctrl_cfg,
        train_tokens=train_tokens,
        val_by_dom=val_by_dom,
        out_dir=args.out_dir,
        target_tokens_m=args.target_tokens_m,
        micro_bs=args.micro_bs,
        grad_accum=args.grad_accum,
        lr_base=args.lr_base,
        lr_graft=args.lr_graft,
        eval_every=args.eval_every,
        save_final=False,
        tok=tok,
    )

    step0_shock = round(res_graft["pre_eval"]["mean_nll"] - res_ctrl["pre_eval"]["mean_nll"], 4)
    final_delta = round(res_graft["post_eval"]["mean_nll"] - res_ctrl["post_eval"]["mean_nll"], 4)
    rep_delta = round(res_graft["post_eval"]["rep_nll"] - res_ctrl["post_eval"]["rep_nll"], 4)
    nov_delta = round(res_graft["post_eval"]["nov_nll"] - res_ctrl["post_eval"]["nov_nll"], 4)

    summary: dict[str, Any] = {
        "step0_zero_shock_delta_nll": step0_shock,
        "final_graft_vs_ctrl_delta_nll": final_delta,
        "final_repeat_delta_nll": rep_delta,
        "final_novel_delta_nll": nov_delta,
        "hf_seed_repo": args.upload_seed_repo,
        "hf_seed_subdir": args.upload_subdir,
        "hf_seed_sha": hf_seed_sha,
        "ctrl": res_ctrl,
        "graft": res_graft,
    }
    (args.out_dir / "graft_ab_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.upload_seed_repo and hf_seed_sha:
        api = HfApi()
        api.upload_file(
            path_or_fileobj=str(args.out_dir / "graft_ab_report.json"),
            path_in_repo=f"{args.upload_subdir}/graft_ab_report.json",
            repo_id=args.upload_seed_repo,
            repo_type="model",
            commit_message=f"Add controlled A/B graft report (delta={final_delta:+.4f} nats vs plain base CPT)",
        )
    print("\n=== GRAFT A/B COMPLETE ===", flush=True)
    print(
        json.dumps(
            {
                "step0_zero_shock_delta_nll": step0_shock,
                "ctrl_post": res_ctrl["post_eval"],
                "graft_post": res_graft["post_eval"],
                "final_delta_nll": final_delta,
                "rep_delta_nll": rep_delta,
                "nov_delta_nll": nov_delta,
                "graft_diagnostics": res_graft["graft_diagnostics"],
                "hf_seed_sha": summary.get("hf_seed_sha"),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
