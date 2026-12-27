"""Zero-PyTorch ZellerKernelGym v2 Evaluator over Zeller's Native `--serve` OpenAI API.

Evaluates any `Inkling-2-3.76B-Grafted` (or Zeller) checkpoint served via zero-Python
`zeller --serve` on the 3 narrow skills (`cuda_bw_fusion`, `zig_systems`, `cuda_tensor_decode`)
using `ZellerKernelGym v2` (`nvcc --ptxas-options=-v` + FP64 + 128 MB L2-flush + Zig `0.14.1`
`-O ReleaseSafe` leak check & `-O ReleaseFast` timer).

Zero PyTorch / JAX / third-party dependencies (pure Python stdlib).

Usage:
    python experiments/osai_kernel2/eval_zeller_gym.py \
        --api-base http://127.0.0.1:18088 \
        --split val --k 4 --max-tokens 1024 \
        --json-out ~/logs/k2_gym_baseline.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

try:
    from .skill_tasks import KernelSkillTask, list_tasks
    from .zeller_kernel_gym import (
        GPUHardwareProfile,
        ZellerVerifyResult,
        compute_osu_weighted_pp,
        detect_hardware_profile,
        format_repair_feedback,
        format_task_prompt,
        verify_candidate,
    )
except ImportError:
    from skill_tasks import KernelSkillTask, list_tasks  # type: ignore[no-redef]
    from zeller_kernel_gym import (  # type: ignore[no-redef]
        GPUHardwareProfile,
        ZellerVerifyResult,
        compute_osu_weighted_pp,
        detect_hardware_profile,
        format_repair_feedback,
        format_task_prompt,
        verify_candidate,
    )


def _http_post_json(url: str, payload: dict[str, Any], timeout_s: float = 300.0) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_get_json(url: str, timeout_s: float = 10.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_turn1_prompt(task: KernelSkillTask, hw: GPUHardwareProfile, *, use_think: bool = False) -> str:
    """Format a clean completion prompt targeting a single fenced CUDA or Zig block."""
    body = format_task_prompt(task, hw)
    fence = "cuda" if task.lang == "cuda" else "zig"
    if use_think:
        return (
            "You are OSAI-Kernel, a frontier CUDA/PTX and Zig systems engineer.\n"
            "Solve the task with zero cheats, zero register spills / memory leaks, "
            "and exact boundary handling.\n\n"
            f"{body}\n\n"
            "<think>\n"
        )
    return (
        "You are OSAI-Kernel, a frontier CUDA/PTX and Zig systems engineer.\n"
        "Write a clean, self-contained, production-grade implementation matching the exact contract.\n\n"
        f"{body}\n\n"
        f"```{fence}\n"
    )


def build_turn2_prompt(
    task: KernelSkillTask,
    hw: GPUHardwareProfile,
    prev_completion: str,
    prev_result: ZellerVerifyResult,
) -> str:
    """Build a focused Turn-2 self-debug prompt using ZellerKernelGym repair feedback."""
    body = format_task_prompt(task, hw)
    fence = "cuda" if task.lang == "cuda" else "zig"
    fb = format_repair_feedback(prev_result)
    return (
        "You are OSAI-Kernel, a frontier CUDA/PTX and Zig systems engineer.\n"
        "Fix the issues reported by the live compiler/hardware verifier and output a complete, "
        f"corrected ```{fence} implementation.\n\n"
        f"{body}\n\n"
        f"Previous attempt:\n```{fence}\n{prev_completion.strip()}\n```\n\n"
        f"{fb}\n\n"
        f"Corrected implementation:\n```{fence}\n"
    )


def _normalize_completion(raw_text: str, task: KernelSkillTask, *, prefilled_fence: bool) -> str:
    fence = "cuda" if task.lang == "cuda" else "zig"
    text = raw_text or ""
    if prefilled_fence and "```" not in text.lstrip()[:16]:
        # If the prompt ended with ```cuda\n (or ```zig\n), truncate at the first closing fence
        end_idx = text.find("```")
        inner = text[:end_idx] if end_idx >= 0 else text
        return f"```{fence}\n{inner.strip()}\n```"
    return text


def sample_completions(
    api_base: str,
    prompt: str,
    *,
    n: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    seed: int,
) -> tuple[list[str], dict[str, Any]]:
    url = api_base.rstrip("/") + "/v1/completions"
    payload: dict[str, Any] = {
        "model": "osai-kernel",
        "prompt": prompt,
        "n": int(n),
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "top_k": int(top_k),
        "seed": int(seed),
    }
    resp = _http_post_json(url, payload)
    choices = resp.get("choices", [])
    texts = [str(c.get("text", "")) for c in choices]
    timings = resp.get("timings", {})
    return texts, timings


def _pass_at_k(n: int, c: int, k: int) -> float:
    if n <= 0 or k <= 0:
        return 0.0
    if c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    prod = 1.0
    for i in range(k):
        prod *= float(n - c - i) / float(n - i)
    return 1.0 - prod


def evaluate_suite(
    *,
    api_base: str,
    skill: str | None = None,
    split: str | None = "val",
    k: int = 4,
    turns: int = 1,
    max_tokens: int = 1024,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 40,
    seed: int = 42,
    use_think: bool = False,
    arch: str = "auto",
    nvcc_bin: str = "auto",
    zig_bin: str = "auto",
    json_out: str | None = None,
    tag: str = "",
) -> dict[str, Any]:
    hw = detect_hardware_profile()
    # Health check Zeller server first
    health = _http_get_json(api_base.rstrip("/") + "/health")
    tasks = list_tasks(skill=skill, split=split)
    if not tasks:
        raise ValueError(f"No tasks matched skill={skill!r}, split={split!r}")

    print(
        f"ZellerKernelGym v2 Live Eval | tag={tag or 'unnamed'} | server={api_base} "
        f"(model={health.get('model', '?')}) | tasks={len(tasks)} (skill={skill or 'all'}, split={split or 'all'}) "
        f"| k={k} turns={turns} temp={temperature} max_tok={max_tokens}",
        flush=True,
    )
    print(f"Hardware: {hw.prompt_header()}", flush=True)
    print("-" * 118, flush=True)
    print(
        f"{'task_id':32s} {'skill':18s} {'comp':>6s} {'pass':>6s} "
        f"{'best_r':>7s} {'grade':>5s} {'cos':>7s} {'spd':>6s} {'sp/lk':>5s} {'gen_tps':>8s}",
        flush=True,
    )
    print("-" * 118, flush=True)

    t0 = time.monotonic()
    task_records: list[dict[str, Any]] = []
    skill_buckets: dict[str, list[dict[str, Any]]] = {}

    for ti, task in enumerate(tasks):
        prompt1 = build_turn1_prompt(task, hw, use_think=use_think)
        raw_texts, timings = sample_completions(
            api_base,
            prompt1,
            n=k,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=seed + ti * 1009,
        )
        gen_tps = float(timings.get("decode_tok_per_s", 0.0))

        # Grade sequentially so H200 CUDA timing & CPU Zig timing never suffer contention
        turn1_results: list[ZellerVerifyResult] = []
        norm_codes: list[str] = []
        for raw in raw_texts:
            cand_text = _normalize_completion(raw, task, prefilled_fence=not use_think)
            norm_codes.append(cand_text)
            res = verify_candidate(
                task,
                cand_text,
                arch=arch,
                nvcc_bin=nvcc_bin,
                zig_bin=zig_bin,
                hw=hw,
            )
            turn1_results.append(res)

        final_results = list(turn1_results)
        # Optional Turn-2 repair on the single highest-scoring failed attempt
        if turns >= 2 and not any(r.passed for r in final_results):
            best_idx = max(range(len(final_results)), key=lambda i: (final_results[i].reward, final_results[i].compile_ok))
            prompt2 = build_turn2_prompt(task, hw, norm_codes[best_idx], final_results[best_idx])
            raw2, _ = sample_completions(
                api_base,
                prompt2,
                n=1,
                max_tokens=max_tokens,
                temperature=max(0.2, temperature * 0.6),
                top_p=top_p,
                top_k=top_k,
                seed=seed + ti * 1009 + 777,
            )
            if raw2:
                cand2 = _normalize_completion(raw2[0], task, prefilled_fence=True)
                res2 = verify_candidate(
                    task,
                    cand2,
                    arch=arch,
                    nvcc_bin=nvcc_bin,
                    zig_bin=zig_bin,
                    hw=hw,
                )
                if res2.reward >= final_results[best_idx].reward:
                    final_results[best_idx] = res2

        n_comp = sum(1 for r in final_results if r.compile_ok)
        n_pass = sum(1 for r in final_results if r.passed)
        best = max(final_results, key=lambda r: (r.passed, r.reward, r.compile_ok, r.cos_sim))
        sp_s = (
            str(best.total_spill_stores + best.total_spill_loads)
            if task.lang == "cuda"
            else ("0L" if not best.leak_detected else "LK")
        )
        print(
            f"{task.task_id:32s} {task.skill:18s} {n_comp:>2d}/{k:<3d} {n_pass:>2d}/{k:<3d} "
            f"{best.reward:7.4f} {best.osu_grade:>5s} {best.cos_sim:7.4f} "
            f"{best.speedup_vs_ref:5.2f}x {sp_s:>5s} {gen_tps:8.1f}",
            flush=True,
        )
        rec = {
            "task_id": task.task_id,
            "skill": task.skill,
            "split": task.split,
            "lang": task.lang,
            "difficulty": task.difficulty,
            "k": k,
            "n_compiled": n_comp,
            "n_passed": n_pass,
            "pass_at_1": _pass_at_k(k, n_pass, 1),
            "pass_at_k": _pass_at_k(k, n_pass, k),
            "best_reward": best.reward,
            "best_grade": best.osu_grade,
            "best_osu_raw_pp": best.osu_raw_pp,
            "best_speedup": best.speedup_vs_ref,
            "best_stage": best.stage_reached,
            "best_error_class": best.error_class,
            "best_error_snippet": (best.compile_error or best.error_message or "; ".join(best.audit_violations))[:240],
            "decode_tok_per_s": gen_tps,
            "samples": [r.to_dict() for r in final_results],
        }
        task_records.append(rec)
        skill_buckets.setdefault(task.skill, []).append(rec)

    wall_s = time.monotonic() - t0
    print("-" * 118, flush=True)
    skill_summary: dict[str, dict[str, Any]] = {}
    for sk, recs in skill_buckets.items():
        tot_samples = sum(r["k"] for r in recs)
        tot_comp = sum(r["n_compiled"] for r in recs)
        tot_pass = sum(r["n_passed"] for r in recs)
        p1 = sum(r["pass_at_1"] for r in recs) / len(recs)
        pk = sum(r["pass_at_k"] for r in recs) / len(recs)
        wpp = compute_osu_weighted_pp([r["best_osu_raw_pp"] for r in recs])
        mean_r = sum(r["best_reward"] for r in recs) / len(recs)
        skill_summary[sk] = {
            "n_tasks": len(recs),
            "compile_rate": tot_comp / max(tot_samples, 1),
            "sample_pass_rate": tot_pass / max(tot_samples, 1),
            "pass_at_1": p1,
            "pass_at_k": pk,
            "mean_best_reward": mean_r,
            "weighted_osu_pp": wpp,
        }
        print(
            f"  Skill [{sk:18s}] tasks={len(recs):2d} | compile={100*tot_comp/max(tot_samples,1):5.1f}% "
            f"| pass@1={100*p1:5.1f}% | pass@{k}={100*pk:5.1f}% | mean_r={mean_r:.4f} | osu_pp={wpp:.2f}",
            flush=True,
        )

    all_wpp = compute_osu_weighted_pp([r["best_osu_raw_pp"] for r in task_records])
    all_p1 = sum(r["pass_at_1"] for r in task_records) / len(task_records)
    all_pk = sum(r["pass_at_k"] for r in task_records) / len(task_records)
    all_comp = sum(r["n_compiled"] for r in task_records) / max(sum(r["k"] for r in task_records), 1)
    print(
        f"OVERALL ({len(task_records)} tasks, {wall_s:.1f}s) | compile={100*all_comp:.1f}% "
        f"| pass@1={100*all_p1:.1f}% | pass@{k}={100*all_pk:.1f}% | weighted_osu_pp={all_wpp:.2f}",
        flush=True,
    )

    report = {
        "tag": tag,
        "api_base": api_base,
        "server_health": health,
        "hardware": asdict(hw),
        "config": {
            "skill": skill,
            "split": split,
            "k": k,
            "turns": turns,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "seed": seed,
            "use_think": use_think,
        },
        "wall_s": round(wall_s, 2),
        "overall": {
            "n_tasks": len(task_records),
            "compile_rate": all_comp,
            "pass_at_1": all_p1,
            "pass_at_k": all_pk,
            "weighted_osu_pp": all_wpp,
        },
        "by_skill": skill_summary,
        "tasks": task_records,
    }
    if json_out:
        out_p = Path(json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote report to {out_p}", flush=True)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a Zeller --serve model on ZellerKernelGym v2")
    parser.add_argument("--api-base", default="http://127.0.0.1:18088", help="Zeller OpenAI HTTP server base URL")
    parser.add_argument("--skill", default=None, help="Filter skill (cuda_bw_fusion | zig_systems | cuda_tensor_decode)")
    parser.add_argument("--split", default="val", help="Task split (train | val | sealed | all)")
    parser.add_argument("--k", type=int, default=4, help="Samples per task (pass@k)")
    parser.add_argument("--turns", type=int, default=1, help="Number of turns (1 or 2 with compiler repair)")
    parser.add_argument("--max-tokens", type=int, default=1024, help="Max new tokens per completion")
    parser.add_argument("--temperature", type=float, default=0.6, help="Sampling temperature")
    parser.add_argument("--top-p", type=float, default=0.95, help="Top-p nucleus sampling")
    parser.add_argument("--top-k", type=int, default=40, help="Top-k sampling")
    parser.add_argument("--seed", type=int, default=42, help="Base sampling seed")
    parser.add_argument("--use-think", action="store_true", help="Prompt with <think> reasoning preamble")
    parser.add_argument("--arch", default="auto", help="CUDA sm arch override")
    parser.add_argument("--nvcc", default="auto", help="Path to nvcc")
    parser.add_argument("--zig", default="auto", help="Path to zig")
    parser.add_argument("--tag", default="", help="Checkpoint/run label stored in JSON report")
    parser.add_argument("--json-out", default=None, help="Output JSON report path")
    args = parser.parse_args(argv)

    eff_split = None if (args.split is None or args.split.lower() == "all") else args.split
    try:
        evaluate_suite(
            api_base=args.api_base,
            skill=args.skill,
            split=eff_split,
            k=args.k,
            turns=args.turns,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            seed=args.seed,
            use_think=args.use_think,
            arch=args.arch,
            nvcc_bin=args.nvcc,
            zig_bin=args.zig,
            json_out=args.json_out,
            tag=args.tag,
        )
    except urllib.error.URLError as exc:
        print(f"ERROR: Could not reach Zeller server at {args.api_base}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
