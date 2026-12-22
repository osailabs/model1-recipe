"""Training, Held-Out BPB, 160-Prompt OOD Reasoning & Real Decode Benchmark for BytePatchTrueNCM.

Directly benchmarks End-to-End Teacher-Taught Continuous Byte-Patch True-NCM (`V = 260` raw UTF-8
bytes, zero discrete RVQ bottleneck) on the exact same `OSAILABS/model1-pretrain-{math,code,web,science}`
data and held-out eval shards as our 11-arm 64K-BPE bake-off (`Arm 0 = 1.2985 BPB`, `Arm 8 = 1.1572 BPB`).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from experiments.byte_patch_ncm.model import BytePatchNCMConfig, BytePatchTrueNCM
from experiments.ncm_hazy.byte_ncm import (
    BYTE_EOD_ID,
    BYTE_PAD_ID,
    BpeToByteAligner,
    FrozenBpeTeacher,
    decode_byte_ids,
    encode_text_to_bytes,
)
from experiments.ncm_hazy.train_ncm_hazy import _build_adamw, _count_params, _set_lr
from experiments.seed_v0_cpt.tokenizer import Model1Tokenizer64K
from experiments.seed_v0_cpt.train_cpt import (
    DEFAULT_DOMAIN_REPOS,
    StreamingHFMixLoader,
    build_eval_batches,
    cosine_warmup_scale,
    discover_domain_pools,
)


@torch.no_grad()
def evaluate_byte_patch_domains(
    model: BytePatchTrueNCM,
    aligned_eval: dict[str, dict[str, np.ndarray]],
    *,
    device: torch.device,
    n_loops: int,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Evaluate exact, lossless, tokenizer-free BPB & dynamic compression across all 4 held-out domains."""
    was_train = model.training
    model.eval()
    use_bf16 = device.type == "cuda"
    ln2 = math.log(2.0)
    per_domain: dict[str, dict[str, float]] = {}

    for domain, al in aligned_eval.items():
        b_mat = al["byte_ids"]
        st_mat = al["is_tok_start"]
        ce_sum = 0.0
        n_valid = 0
        comp_l: list[float] = []
        tp, fp, fn = 0, 0, 0

        for i in range(0, b_mat.shape[0], batch_size):
            raw = torch.from_numpy(b_mat[i : i + batch_size]).to(device)
            st_gt = torch.from_numpy(st_mat[i : i + batch_size, :-1]).to(device)
            xb, yb = raw[:, :-1], raw[:, 1:]
            vm = yb != BYTE_PAD_ID
            nv = int(vm.sum().item())
            if nv == 0:
                continue
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                _, _, st = model.forward_bytes(xb, y_bytes=yb, n_loops=n_loops, return_logits=False)
            ce_sum += float(st["byte_ce"].item()) * nv
            n_valid += nv
            comp_l.append(float(st["compression"]))

            bp = (st["bnd_probs"] >= 0.5) & vm
            bt = (st_gt > 0.5) & vm
            tp += int((bp & bt).sum().item())
            fp += int((bp & ~bt).sum().item())
            fn += int((~bp & bt).sum().item())

        ce_m = ce_sum / max(1, n_valid)
        f1 = (2.0 * tp) / max(1.0, float(2 * tp + fp + fn))
        per_domain[domain] = {
            "byte_ce": round(ce_m, 4),
            "bpb": round(ce_m / ln2, 4),
            "comp_x": round(float(np.mean(comp_l)), 2),
            "bnd_f1": round(100.0 * f1, 1),
        }

    mean_res: dict[str, float] = {}
    if per_domain:
        avg_ce = sum(v["byte_ce"] for v in per_domain.values()) / len(per_domain)
        mean_res = {
            "byte_ce": round(avg_ce, 4),
            "bpb": round(avg_ce / ln2, 4),
            "comp_x": round(sum(v["comp_x"] for v in per_domain.values()) / len(per_domain), 2),
            "bnd_f1": round(sum(v["bnd_f1"] for v in per_domain.values()) / len(per_domain), 1),
        }

    if was_train:
        model.train()
    return {"domains": per_domain, "mean": mean_res}


@torch.no_grad()
def evaluate_byte_patch_ood_reasoning(
    model: BytePatchTrueNCM,
    *,
    device: torch.device,
    n_loops: int,
    per_family: int = 32,
    seed: int = 2026,
) -> dict[str, dict[str, float]]:
    """Exact teacher-forced OOD answer-span accuracy (same 160 prompts as our 11-arm BPE bake-off!)."""
    from experiments.seed_v0_cpt.train_base_rl import (
        _sample_counterfactual,
        _sample_logic_bind,
        _sample_math_algebra,
        _sample_math_arith_s1,
        _sample_math_arith_s2,
    )

    was_train = model.training
    model.eval()
    use_bf16 = device.type == "cuda"
    rng = random.Random(seed)
    samplers = {
        "arith_s1": _sample_math_arith_s1,
        "arith_s2": _sample_math_arith_s2,
        "algebra": _sample_math_algebra,
        "logic_bind": _sample_logic_bind,
        "counterfactual": _sample_counterfactual,
    }
    out: dict[str, dict[str, float]] = {}
    for fam, fn in samplers.items():
        seqs: list[list[int]] = []
        a_starts: list[int] = []
        for _ in range(int(per_family)):
            task = fn(rng, ood=True)
            p_b = [BYTE_EOD_ID, *encode_text_to_bytes(task.prompt)]
            a_b = encode_text_to_bytes(" " + task.gold.strip())
            if not a_b:
                continue
            seqs.append(p_b + a_b)
            a_starts.append(len(p_b))
        t_len = max(len(s) for s in seqs) - 1
        inp = torch.full((len(seqs), t_len), BYTE_PAD_ID, dtype=torch.long, device=device)
        tgt = torch.full((len(seqs), t_len), BYTE_PAD_ID, dtype=torch.long, device=device)
        amask = torch.zeros((len(seqs), t_len), dtype=torch.bool, device=device)
        for i, (s, a0) in enumerate(zip(seqs, a_starts, strict=True)):
            L = len(s) - 1
            inp[i, :L] = torch.tensor(s[:-1], dtype=torch.long, device=device)
            tgt[i, :L] = torch.tensor(s[1:], dtype=torch.long, device=device)
            amask[i, max(0, a0 - 1) : L] = True
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            lg, _, _ = model.forward_bytes(inp, n_loops=n_loops, return_logits=True)
            assert lg is not None
            lg_act = lg[amask].float()
            y_act = tgt[amask]
            loss = float(F.cross_entropy(lg_act, y_act).item())
            ok_grid = torch.ones_like(amask, dtype=torch.bool)
            ok_grid[amask] = lg_act.argmax(dim=-1) == y_act
            acc = float(ok_grid.all(dim=1).float().mean().item()) * 100.0
        out[fam] = {"acc": round(acc, 2), "nll_byte": round(loss, 4)}
    out["mean"] = {
        "acc": round(sum(v["acc"] for v in out.values()) / max(1, len(out)), 2),
        "nll_byte": round(sum(v["nll_byte"] for v in out.values()) / max(1, len(out)), 4),
    }
    if was_train:
        model.train()
    return out


@torch.no_grad()
def benchmark_dynamic_skip_decode(
    model: BytePatchTrueNCM,
    *,
    device: torch.device,
    n_loops: int,
    prompt_bytes: int = 256,
    gen_bytes: int = 256,
) -> dict[str, float]:
    """Measure real Blackwell GPU bs=1 decode speed with dynamic Main-Trunk skipping."""
    was_train = model.training
    model.eval()
    use_bf16 = device.type == "cuda"
    prompt = torch.tensor([[BYTE_EOD_ID, *encode_text_to_bytes("def solve(n: int) -> int:\n    ")]], device=device, dtype=torch.long)
    if prompt.shape[1] < prompt_bytes:
        pad_txt = encode_text_to_bytes("Compute the value carefully step by step. " * 8)
        prompt = torch.tensor([[BYTE_EOD_ID, *pad_txt[: prompt_bytes - 1]]], device=device, dtype=torch.long)

    # Warmup
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        model.generate_bytes(prompt, max_new_bytes=32, n_loops=n_loops, use_kv_cache=True)
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        _, g_st = model.generate_bytes(prompt, max_new_bytes=gen_bytes, n_loops=n_loops, use_kv_cache=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = max(1e-6, time.perf_counter() - t0)
    bps = float(gen_bytes) / dt
    if was_train:
        model.train()
    return {
        "bytes_per_s": round(bps, 1),
        "tok_equiv_per_s": round(bps / 4.0, 1),
        "trunk_calls": g_st["trunk_calls"],
        "trunk_skip_pct": g_st["trunk_skip_pct"],
    }


def _measure_mflops_per_byte(model: BytePatchTrueNCM, device: torch.device, n_loops: int, seq_bytes: int = 2048) -> tuple[float, float]:
    from torch.utils.flop_counter import FlopCounterMode

    xb = torch.randint(32, 122, (1, seq_bytes), device=device, dtype=torch.long)
    use_bf16 = device.type == "cuda"
    with FlopCounterMode(display=False) as fc, torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        model.forward_bytes(xb, n_loops=n_loops, return_logits=True)
    mf_byte = float(fc.get_total_flops()) / float(seq_bytes) / 1e6
    return round(mf_byte, 2), round(mf_byte * 4.0, 2)


@torch.no_grad()
def sample_byte_patch_generations(model: BytePatchTrueNCM, device: torch.device, n_loops: int) -> dict[str, str]:
    prompts = {
        "math": "Problem: Solve for x: 3x + 7 = 22.\nSolution:",
        "code": "def fibonacci(n: int) -> list[int]:\n    \"\"\"Return first n Fibonacci numbers.\"\"\"\n",
        "science": "Photosynthesis converts light energy into chemical energy by",
    }
    was_train = model.training
    model.eval()
    use_bf16 = device.type == "cuda"
    out: dict[str, str] = {}
    for k, text in prompts.items():
        pt = torch.tensor([[BYTE_EOD_ID, *encode_text_to_bytes(text)]], device=device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            gen, g_st = model.generate_bytes(pt, max_new_bytes=180, n_loops=n_loops, temperature=0.0, use_kv_cache=True)
        decoded = decode_byte_ids(gen[0]).replace("\n", "\\n")
        out[k] = f"[skip={g_st['trunk_skip_pct']}%] {decoded}"
    if was_train:
        model.train()
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="End-to-End Teacher-Taught Continuous Byte-Patch True-NCM")
    p.add_argument("--run-tag", type=str, required=True)
    p.add_argument("--tokenizer-dir", type=Path, default=Path("/content/checkpoints/model1-seed-ckpt/tokenizer"))
    p.add_argument(
        "--teacher-ckpt",
        type=Path,
        default=Path("/content/checkpoints/model1-seed-ckpt/checkpoints/seed-v0-d512-tier1-cpt1b-v2"),
    )
    p.add_argument("--no-teacher", action="store_true", help="Disable Teacher distillation")
    p.add_argument("--fixed-stride", type=int, default=0, help="0 = dynamic H-Net routing; >0 = fixed stride control")
    p.add_argument("--no-true-ncm", action="store_true", help="Disable True-NCM MoC-4 planner / steering")
    p.add_argument("--w-teacher-boundary", type=float, default=0.25)
    p.add_argument("--w-teacher-sem", type=float, default=0.35)
    p.add_argument("--target-compression", type=float, default=4.0)
    p.add_argument("--work-dir", type=Path, default=Path("/content/osai_cpt"))
    p.add_argument("--cache-dir", type=Path, default=Path("/content/osai_cpt/hf_cache"))
    p.add_argument("--target-bytes", type=int, default=200_000_000, help="200M bytes ~ 50M BPE tokens (iso-data!)")
    p.add_argument("--seq-len", type=int, default=512, help="BPE loader seq_len")
    p.add_argument("--seq-bytes", type=int, default=1536, help="Raw byte sequence length per sample (~384-450 BPE tok)")
    p.add_argument("--d-local", type=int, default=256)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--d-ff", type=int, default=1280)
    p.add_argument("--n-core", type=int, default=4)
    p.add_argument("--n-loops", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=9e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--eval-tokens-per-domain", type=int, default=65536)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    tokenizer = Model1Tokenizer64K(args.tokenizer_dir)
    aligner = BpeToByteAligner(tokenizer)
    use_teacher = args.teacher_ckpt is not None and not args.no_teacher
    teacher = FrozenBpeTeacher(args.teacher_ckpt, device=device, n_loops=2) if use_teacher else None

    cfg = BytePatchNCMConfig(
        d_local=args.d_local,
        d_model=args.d_model,
        d_ff=args.d_ff,
        n_core=args.n_core,
        n_loops=args.n_loops,
        fixed_stride=args.fixed_stride,
        use_true_ncm=not args.no_true_ncm,
        target_compression=args.target_compression,
        d_teacher=teacher.d_teacher if teacher is not None else 512,
        w_teacher_boundary=args.w_teacher_boundary if use_teacher else 0.0,
        w_teacher_sem=args.w_teacher_sem if use_teacher else 0.0,
        use_teacher_surprisal_weight=use_teacher,
    )
    model = BytePatchTrueNCM(cfg).to(device)
    tot_p, trn_p = _count_params(model)
    mf_b, mf_4b = _measure_mflops_per_byte(model, device, cfg.n_loops, seq_bytes=args.seq_bytes)
    print(
        f"[BYTE-PATCH TRUE-NCM] run={args.run_tag} | params={tot_p / 1e6:.2f}M (train={trn_p / 1e6:.2f}M) | "
        f"R={cfg.n_loops} | stride={cfg.fixed_stride or 'dynamic'} | true_ncm={cfg.use_true_ncm} | "
        f"teacher={'ON' if use_teacher else 'OFF'} | fwd_MFLOPs/B={mf_b} ({mf_4b} MFLOPs/4B-tok-eq)"
    )

    pools = discover_domain_pools(DEFAULT_DOMAIN_REPOS)
    eval_raw = build_eval_batches(
        pools, tokenizer, seq_len=args.seq_len, eval_tokens_per_domain=args.eval_tokens_per_domain, cache_dir=args.cache_dir
    )
    # Pre-align eval batches once (0ms eval CPU overhead!)
    aligned_eval = {
        dom: aligner.align_batch(mat[:, :-1], total_bytes=args.seq_bytes + 1)
        for dom, (mat, _bpt) in eval_raw.items()
    }

    loader = StreamingHFMixLoader(
        pools, tokenizer, seq_len=args.seq_len, batch_size=args.batch_size, seed=args.seed, tok_threads=12, cache_dir=args.cache_dir
    )
    opt = _build_adamw([model], lr=args.lr, weight_decay=args.weight_decay, device=device)

    bytes_per_step = args.batch_size * args.grad_accum * args.seq_bytes
    total_steps = max(1, math.ceil(args.target_bytes / bytes_per_step))
    warmup_steps = min(args.warmup_steps, max(10, total_steps // 10))
    use_bf16 = device.type == "cuda"

    run_dir = Path(args.work_dir) / "runs" / args.run_tag
    run_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[BYTE-PATCH TRUE-NCM] target_bytes={args.target_bytes:,} | steps={total_steps} | "
        f"bytes/step={bytes_per_step:,} | seq_bytes={args.seq_bytes} | out={run_dir}"
    )

    t0 = time.perf_counter()
    bytes_seen = 0
    history: list[dict[str, Any]] = []

    try:
        for step in range(1, total_steps + 1):
            lr_now = args.lr * cosine_warmup_scale(step - 1, total_steps, warmup_steps, min_ratio=0.05)
            _set_lr(opt, lr_now)
            opt.zero_grad(set_to_none=True)

            bpb_acc, comp_acc, ncm_acc, ts_acc, tc_acc, bd_acc = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            for _ in range(args.grad_accum):
                bpe_x, _ = loader.next_batch(device)
                al = aligner.align_batch(bpe_x, total_bytes=args.seq_bytes + 1)
                raw_b = torch.from_numpy(al["byte_ids"]).to(device, non_blocking=True)
                xb, yb = raw_b[:, :-1], raw_b[:, 1:]
                st_gt = torch.from_numpy(al["is_tok_start"][:, :-1]).to(device, non_blocking=True)

                th_b: torch.Tensor | None = None
                sw_b: torch.Tensor | None = None
                if teacher is not None:
                    p_idx = torch.from_numpy(al["parent_tok_idx"][:, :-1]).to(device, non_blocking=True)
                    t_len = torch.from_numpy(al["tok_byte_len"][:, :-1]).to(device, non_blocking=True)
                    th_b, sw_b = teacher.extract_byte_supervision(bpe_x, p_idx, t_len)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    _, loss, st = model.forward_bytes(
                        xb,
                        y_bytes=yb,
                        is_tok_start=st_gt if use_teacher else None,
                        teacher_h=th_b,
                        teacher_surprisal_w=sw_b,
                        n_loops=cfg.n_loops,
                    )
                    assert loss is not None
                    (loss / float(args.grad_accum)).backward()

                bpb_acc += float(st["bpb"].item()) / float(args.grad_accum)
                comp_acc += float(st["compression"]) / float(args.grad_accum)
                ncm_acc += float(st["ncm_aux"].item()) / float(args.grad_accum)
                ts_acc += float(st["teacher_sem"].item()) / float(args.grad_accum)
                tc_acc += float(st["teacher_cos"].item()) / float(args.grad_accum)
                bd_acc += float(st["bnd_loss"].item()) / float(args.grad_accum)

            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            bytes_seen += bytes_per_step

            if step == 1 or step % args.log_every == 0 or step == total_steps:
                dt_s = max(1e-6, time.perf_counter() - t0)
                print(
                    f"  step={step:5d}/{total_steps} | +{bytes_seen / 1e6:6.1f}M B | R={cfg.n_loops} | "
                    f"bpb={bpb_acc:.4f} | comp={comp_acc:.2f}x | ncm={ncm_acc:.3f} | "
                    f"t_sem={ts_acc:.3f} (cos={tc_acc:.3f}) | bnd={bd_acc:.3f} | "
                    f"lr={lr_now:.2e} | {bytes_seen / dt_s / 1e3:6.1f}k B/s | {dt_s / 60:.1f}m",
                    flush=True,
                )

            if step % args.eval_every == 0 or step == total_steps:
                ev2 = evaluate_byte_patch_domains(model, aligned_eval, device=device, n_loops=2)
                ev3 = evaluate_byte_patch_domains(model, aligned_eval, device=device, n_loops=cfg.n_loops)
                ev4 = evaluate_byte_patch_domains(model, aligned_eval, device=device, n_loops=cfg.n_loops + 1)
                print(
                    f"  [EVAL step={step}] R2={ev2['mean']} | R{cfg.n_loops}={ev3['mean']} | R{cfg.n_loops + 1}={ev4['mean']}",
                    flush=True,
                )
                for dn, dv in ev3["domains"].items():
                    print(f"    {dn:8s}: {dv}", flush=True)
                history.append({"step": step, "bytes": bytes_seen, "R2": ev2, f"R{cfg.n_loops}": ev3, f"R{cfg.n_loops + 1}": ev4})
                model.save_safetensors_dir(run_dir / "ckpt_latest", extra={"step": step, "bytes": bytes_seen})
    finally:
        loader.close()

    ood2 = evaluate_byte_patch_ood_reasoning(model, device=device, n_loops=2)
    ood3 = evaluate_byte_patch_ood_reasoning(model, device=device, n_loops=cfg.n_loops)
    ood4 = evaluate_byte_patch_ood_reasoning(model, device=device, n_loops=cfg.n_loops + 1)
    bench = benchmark_dynamic_skip_decode(model, device=device, n_loops=cfg.n_loops)
    samples = sample_byte_patch_generations(model, device, cfg.n_loops)
    elapsed = time.perf_counter() - t0

    print(
        f"  [OOD REASONING 160-prompt] R2={ood2['mean']['acc']}% | R{cfg.n_loops}={ood3['mean']['acc']}% | "
        f"R{cfg.n_loops + 1}={ood4['mean']['acc']}% | breakdown={ood3}",
        flush=True,
    )
    print(f"  [DECODE BENCHMARK bs=1 dynamic-skip] {bench}", flush=True)
    for k, s in samples.items():
        print(f"  [SAMPLE {k}] {s}", flush=True)

    summary = {
        "run_tag": args.run_tag,
        "params_M": round(tot_p / 1e6, 2),
        "n_loops": cfg.n_loops,
        "fixed_stride": cfg.fixed_stride,
        "use_teacher": use_teacher,
        "use_true_ncm": cfg.use_true_ncm,
        "fwd_mflops_per_byte": mf_b,
        "fwd_mflops_per_4b_tok_eq": mf_4b,
        "bytes_seen": bytes_seen,
        "elapsed_sec": round(elapsed, 1),
        "final_eval": history[-1] if history else {},
        "ood_reasoning": {"R2": ood2, f"R{cfg.n_loops}": ood3, f"R{cfg.n_loops + 1}": ood4},
        "decode_benchmark": bench,
        "samples": samples,
        "history": history,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[BYTE-PATCH TRUE-NCM DONE] {args.run_tag} | {elapsed:.1f}s | saved={run_dir / 'ckpt_latest'}", flush=True)


if __name__ == "__main__":
    main()
