"""Phase-1 Kernel & Systems Midtrain Trainer for OSAI-Kernel-1 (`3.769B` Looped-MoE).

Starts cleanly from confirmed frontier **`EXP-0067`** (`Inkling-2-3.76B-Grafted`) and runs
continued pretraining on the pre-tokenized `build_kernel_midtrain_corpus.py` pack using our
verified zero-loss `FastGraftedInkling2Engine` (`--fp8-linear --fp8-moe --fp8-lm-head
--fast-rpb-attn --cuda-graphs`) + `FusedPolarExpressNorMuonSR` + CautiousWD + CpuSWA.

Logs ReiShI-ready `train_metrics.jsonl` (tok/s, live-GPU-calibrated MFU, VRAM, step/opt ms,
NLL, copy_mass, expert balance) and `midtrain_report.json` (pre/post held-out Kernel Midtrain
NLL/BPB and saved checkpoint URI).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from huggingface_hub import HfApi
from transformers import AutoTokenizer

from experiments.inkling2_graft.fast_inkling2 import (
    CpuSwaAverager,
    FastGraftedInkling2Engine,
    FusedPolarExpressNorMuonSR,
    FusedStochasticBF16FactoredAdamW,
    compute_inkling2_exact_flops_per_token,
)
from experiments.inkling2_graft.modeling_osai_inkling2_graft import (
    OSAIInkling2GraftedForCausalLM,
)
from model1.rl.envs.kernel_gym import detect_gpu_hardware_profile


@torch.no_grad()
def eval_pack_bpb(
    engine: FastGraftedInkling2Engine,
    tokens: torch.Tensor,
    *,
    bytes_per_token: float,
    device: str,
    bs: int,
    max_seqs: int = 128,
) -> dict[str, float]:
    engine.model.eval()
    n = min(int(tokens.shape[0]), max_seqs)
    if n <= 0:
        return {"nll": 0.0, "bpb": 0.0, "ppl": 0.0, "copy_mass": 0.0}
    nll_s = 0.0
    cm_s = 0.0
    nb = 0
    for i in range(0, n, bs):
        xb = tokens[i : i + bs].to(device, dtype=torch.long, non_blocking=True)
        if xb.shape[0] < 1:
            continue
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            metrics = engine.compute_exact_loss_and_metrics(xb, slice_t=512, do_backward=False)
        nll_s += float(metrics["nll"])
        cm_s += float(metrics["copy_mass"])
        nb += 1
    mean_nll = nll_s / max(1, nb)
    bpb = mean_nll / (max(bytes_per_token, 1e-6) * math.log(2.0))
    return {
        "nll": round(mean_nll, 4),
        "bpb": round(bpb, 4),
        "ppl": round(math.exp(min(mean_nll, 20.0)), 2),
        "copy_mass": round(cm_s / max(1, nb), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase-1 OSAI-Kernel-1 Midtrain on Inkling-2-3.76B-Grafted")
    ap.add_argument("--run-name", type=str, default="osai-kernel1-midtrain-v1")
    ap.add_argument("--ckpt-dir", type=Path, required=True, help="Input EXP-0067 checkpoint dir")
    ap.add_argument("--train-pt", type=Path, required=True, help="Pre-tokenized train_kernel_midtrain .pt")
    ap.add_argument("--val-pt", type=Path, required=True, help="Pre-tokenized val_kernel_midtrain .pt")
    ap.add_argument("--work-dir", type=Path, default=Path.home() / "runs" / "osai_kernel1")
    ap.add_argument("--out-ckpt-dir", type=Path, default=Path.home() / "checkpoints" / "osai_kernel1_midtrain")
    ap.add_argument("--epochs", type=float, default=1.0, help="Passes over train_pt (or cap via --max-tokens-m)")
    ap.add_argument("--max-tokens-m", type=float, default=0.0, help="Optional token cap in millions (0 = full epochs)")
    ap.add_argument("--micro-bs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--ckpt-mode", choices=("none", "hybrid", "sac", "full"), default="hybrid")
    ap.add_argument("--ckpt-fraction", type=float, default=0.25)
    ap.add_argument("--fp8-linear", action="store_true")
    ap.add_argument("--fp8-moe", action="store_true")
    ap.add_argument("--fp8-lm-head", action="store_true")
    ap.add_argument("--fast-rpb-attn", action="store_true")
    ap.add_argument("--cuda-graphs", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--optimizer", choices=("normuon", "factored_adamw"), default="normuon")
    ap.add_argument("--cautious-wd", action="store_true")
    ap.add_argument("--lr-base", type=float, default=8.0e-5)
    ap.add_argument("--lr-graft", type=float, default=4.0e-4)
    ap.add_argument("--lr-sparse-bank", type=float, default=2.0e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-frac", type=float, default=0.06)
    ap.add_argument("--swa-start-frac", type=float, default=0.75)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--upload-repo", type=str, default="")
    ap.add_argument("--upload-subdir", type=str, default="")
    args = ap.parse_args()

    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(args.work_dir / "inductor_cache"))
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch._dynamo.config.cache_size_limit = 128
    if hasattr(torch._dynamo.config, "recompile_limit"):
        torch._dynamo.config.recompile_limit = 128
    if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
        torch._dynamo.config.accumulated_cache_size_limit = 512

    device = "cuda" if torch.cuda.is_available() else "cpu"
    hw = detect_gpu_hardware_profile()
    peak_tflops_bf16 = hw.peak_bf16_tflops

    run_dir = args.work_dir / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.ckpt_dir)

    train_d = torch.load(args.train_pt, weights_only=False)
    val_d = torch.load(args.val_pt, weights_only=False)
    train_tokens: torch.Tensor = train_d["tokens"]
    val_tokens: torch.Tensor = val_d["tokens"]
    seq_len = int(train_d["seq_len"])
    val_bpt = float(val_d.get("bytes_per_token", 3.6))

    toks_per_step = args.micro_bs * args.grad_accum * seq_len
    avail_tokens = int(train_tokens.shape[0] * seq_len * max(args.epochs, 0.05))
    target_tokens = int(args.max_tokens_m * 1_000_000) if args.max_tokens_m > 0 else avail_tokens
    total_steps = max(1, target_tokens // toks_per_step)
    warmup_steps = max(1, int(total_steps * args.warmup_frac))

    print(
        f"=== Phase-1 OSAI-Kernel-1 Midtrain ({args.run_name}) ===\n"
        f"  GPU: {hw.prompt_header()}\n"
        f"  Pack: {train_tokens.shape[0]} seqs x {seq_len} tok | steps={total_steps} ({total_steps * toks_per_step / 1e6:.2f}M tok)\n"
        f"  Engine: fp8_lin={args.fp8_linear} fp8_moe={args.fp8_moe} fp8_lm={args.fp8_lm_head} "
        f"fast_rpb={args.fast_rpb_attn} cuda_graphs={args.cuda_graphs} opt={args.optimizer}",
        flush=True,
    )

    model = OSAIInkling2GraftedForCausalLM.load_grafted_checkpoint(
        args.ckpt_dir, device=device, experts_implementation="grouped_mm"
    )
    full_passes = int(model.base.config.loop_num_passes)
    flops_per_tok = compute_inkling2_exact_flops_per_token(
        model.base.config, model.graft_cfg, seq_len, n_passes_override=full_passes
    )

    engine = FastGraftedInkling2Engine(
        model,
        seq_len=seq_len,
        compile_layers=not args.no_compile,
        ckpt_mode=args.ckpt_mode,
        ckpt_fraction=args.ckpt_fraction,
        use_fp8_linear=args.fp8_linear,
        use_fp8_moe=args.fp8_moe,
        use_fp8_lm_head=args.fp8_lm_head,
        use_fast_rpb_attn=args.fast_rpb_attn,
        use_cuda_graphs=args.cuda_graphs,
        cache_fp8_weights=True,
        router_bias_gamma=1e-3,
    )
    if args.cuda_graphs:
        engine.preallocate_static_grads()

    opt: Any
    if args.optimizer == "normuon":
        opt = FusedPolarExpressNorMuonSR(
            model,
            lr_base=args.lr_base,
            lr_graft=args.lr_graft,
            lr_sparse_bank=args.lr_sparse_bank,
            weight_decay=args.weight_decay,
            muon_beta1=0.95,
            muon_beta2=0.95,
            adam_betas=(0.9, 0.95),
            ns_steps=5,
            nesterov=True,
            rms_target=0.20,
            cautious_wd=args.cautious_wd,
            seed=args.seed,
        )
    else:
        pgs: list[dict[str, Any]] = [
            {"params": model.base_parameters(), "lr": args.lr_base, "lr_mult": 1.0, "weight_decay": args.weight_decay},
            {
                "params": model.graft_parameters(),
                "lr": args.lr_graft,
                "lr_mult": args.lr_graft / args.lr_base,
                "weight_decay": args.weight_decay,
            },
        ]
        opt = FusedStochasticBF16FactoredAdamW(
            pgs, betas=(0.9, 0.95), weight_decay=args.weight_decay, seed=args.seed, cautious_wd=args.cautious_wd
        )

    swa = CpuSwaAverager(model) if args.swa_start_frac > 0 else None
    swa_start_step = int(total_steps * args.swa_start_frac) if swa else total_steps + 1

    pre_val = eval_pack_bpb(engine, val_tokens, bytes_per_token=val_bpt, device=device, bs=min(4, args.micro_bs))
    print(f"  [EVAL STEP 0] val_kernel nll={pre_val['nll']:.4f} bpb={pre_val['bpb']:.4f} ppl={pre_val['ppl']:.2f}", flush=True)

    metrics_f = (run_dir / "train_metrics.jsonl").open("w", encoding="utf-8")
    n_seqs = int(train_tokens.shape[0])
    perm = torch.randperm(n_seqs, generator=torch.Generator().manual_seed(args.seed))
    cursor = 0
    epoch_idx = 0

    def _next_batch(bs: int) -> torch.Tensor:
        nonlocal cursor, perm, epoch_idx
        if cursor + bs > n_seqs:
            epoch_idx += 1
            perm = torch.randperm(n_seqs, generator=torch.Generator().manual_seed(args.seed + epoch_idx))
            cursor = 0
        idx = perm[cursor : cursor + bs]
        cursor += bs
        return train_tokens[idx]

    torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()
    t_steady: float | None = None
    steady_tok0 = 0
    step_ms_hist: list[float] = []
    opt_ms_hist: list[float] = []
    eval_hist: list[dict[str, Any]] = [{"step": 0, **pre_val}]

    try:
        for step in range(1, total_steps + 1):
            if step <= warmup_steps:
                lr_cur = args.lr_base * (float(step) / float(warmup_steps))
            else:
                prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                lr_cur = args.lr_base * (0.10 + 0.45 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr_cur * float(pg.get("lr_mult", 1.0))

            model.train()
            opt.zero_grad(set_to_none=not args.cuda_graphs)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            nll_acc = torch.zeros((), device=device, dtype=torch.float32)
            cm_acc = torch.zeros((), device=device, dtype=torch.float32)
            for _ in range(args.grad_accum):
                xb = _next_batch(args.micro_bs).to(device, dtype=torch.long, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out_m = engine.compute_exact_loss_and_metrics(
                        xb,
                        slice_t=512,
                        grad_accum=args.grad_accum,
                        do_backward=True,
                        return_gpu_tensors=True,
                        n_passes=full_passes,
                    )
                nll_acc = nll_acc + out_m["nll"]
                cm_acc = cm_acc + out_m["copy_mass"]
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            torch.cuda.synchronize()
            t_opt0 = time.perf_counter()
            opt.step()
            engine.refresh_fp8_weight_cache()
            torch.cuda.synchronize()
            opt_ms = (time.perf_counter() - t_opt0) * 1000.0
            bal = engine.update_router_biases()
            torch.cuda.synchronize()
            step_ms = (time.perf_counter() - t0) * 1000.0

            if swa is not None and step >= swa_start_step and (step % 8 == 0 or step == total_steps):
                swa.update(model)

            if step == 3:
                t_steady = time.perf_counter()
                steady_tok0 = step * toks_per_step
            if step >= 3:
                step_ms_hist.append(step_ms)
                opt_ms_hist.append(opt_ms)

            s_nll, s_cm = (torch.stack([nll_acc, cm_acc]) / float(args.grad_accum)).tolist()
            tok_s = toks_per_step / max(step_ms / 1000.0, 1e-6)
            mfu = (tok_s * flops_per_tok) / (peak_tflops_bf16 * 1e12) * 100.0
            rec = {
                "step": step,
                "tokens_seen": step * toks_per_step,
                "nll": round(float(s_nll), 4),
                "copy_mass": round(float(s_cm), 4),
                "grad_norm": round(gn, 3),
                "lr_base": round(lr_cur, 8),
                "step_ms": round(step_ms, 1),
                "opt_ms": round(opt_ms, 1),
                "tok_per_s": round(tok_s, 1),
                "mfu_pct": round(mfu, 2),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                **bal,
            }
            metrics_f.write(json.dumps(rec) + "\n")
            if step <= 3 or step % 10 == 0 or step == total_steps:
                metrics_f.flush()
                print(
                    f"  step {step:4d}/{total_steps} | nll={rec['nll']:.4f} cm={rec['copy_mass'] * 100:.1f}% "
                    f"| exp={bal['active_exp_mean']:.1f}/32 | {rec['tok_per_s']:.0f} tok/s "
                    f"| MFU={rec['mfu_pct']:.1f}% | {rec['step_ms']:.0f}ms (opt={rec['opt_ms']:.0f}ms) "
                    f"| vram={rec['peak_vram_gb']:.1f}GB",
                    flush=True,
                )
            if step % args.eval_every == 0 and step < total_steps:
                ev = eval_pack_bpb(engine, val_tokens, bytes_per_token=val_bpt, device=device, bs=min(4, args.micro_bs))
                eval_hist.append({"step": step, **ev})
                print(f"  [EVAL STEP {step}] val_kernel nll={ev['nll']:.4f} bpb={ev['bpb']:.4f} ppl={ev['ppl']:.2f}", flush=True)
    finally:
        metrics_f.close()

    post_raw = eval_pack_bpb(engine, val_tokens, bytes_per_token=val_bpt, device=device, bs=min(4, args.micro_bs))
    swa_used = False
    final_val = post_raw
    if swa is not None and swa.n_snapshots >= 2:
        swa.swap_in(model)
        engine.refresh_fp8_weight_cache()
        post_swa = eval_pack_bpb(engine, val_tokens, bytes_per_token=val_bpt, device=device, bs=min(4, args.micro_bs))
        if post_swa["nll"] <= post_raw["nll"]:
            swa_used = True
            final_val = post_swa
        else:
            swa.restore(model)
            engine.refresh_fp8_weight_cache()

    eval_hist.append({"step": total_steps, "swa": swa_used, **final_val})
    print(
        f"  [EVAL FINAL] val_kernel nll={final_val['nll']:.4f} (delta={final_val['nll'] - pre_val['nll']:+.4f}) "
        f"bpb={final_val['bpb']:.4f} ppl={final_val['ppl']:.2f} swa={swa_used}",
        flush=True,
    )

    if args.out_ckpt_dir.exists():
        shutil.rmtree(args.out_ckpt_dir)
    model.save_grafted_checkpoint(args.out_ckpt_dir, tok)
    shutil.copy2(
        Path(__file__).resolve().parents[1] / "inkling2_graft" / "modeling_osai_inkling2_graft.py",
        args.out_ckpt_dir / "modeling_osai_inkling2_graft.py",
    )

    hf_sha = ""
    if args.upload_repo and args.upload_subdir:
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        api = HfApi(token=token)
        api.upload_folder(
            folder_path=str(args.out_ckpt_dir),
            repo_id=args.upload_repo,
            path_in_repo=args.upload_subdir,
            repo_type="model",
            commit_message=f"Upload {args.run_name} (val_kernel BPB {pre_val['bpb']:.4f} -> {final_val['bpb']:.4f})",
        )
        hf_sha = str(api.model_info(args.upload_repo).sha)

    wall_s = time.perf_counter() - t_start
    steady_s = (time.perf_counter() - t_steady) if t_steady else wall_s
    steady_tps = ((total_steps * toks_per_step - steady_tok0) if t_steady else (total_steps * toks_per_step)) / max(steady_s, 1e-3)
    report = {
        "run_name": args.run_name,
        "hardware": hw.__dict__,
        "init_ckpt": str(args.ckpt_dir),
        "out_ckpt": str(args.out_ckpt_dir),
        "hf_sha": hf_sha,
        "seq_len": seq_len,
        "total_steps": total_steps,
        "total_tokens": total_steps * toks_per_step,
        "wall_minutes": round(wall_s / 60.0, 2),
        "steady_tok_per_s": round(steady_tps, 1),
        "median_step_ms": round(float(np.median(step_ms_hist)) if step_ms_hist else 0.0, 1),
        "median_opt_ms": round(float(np.median(opt_ms_hist)) if opt_ms_hist else 0.0, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "pre_val": pre_val,
        "post_val": final_val,
        "delta_nll": round(final_val["nll"] - pre_val["nll"], 4),
        "delta_bpb": round(final_val["bpb"] - pre_val["bpb"], 4),
        "swa_selected": swa_used,
        "eval_history": eval_hist,
    }
    (run_dir / "midtrain_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== KERNEL MIDTRAIN COMPLETE ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
