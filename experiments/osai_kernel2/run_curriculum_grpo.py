"""Zero-PyTorch 3-Rung Progressive Curriculum RLVR Orchestrator for OSAI-Kernel-2.

Builds on `run_zeller_grpo.py` (imported directly; zero duplication) to eliminate the
cold-start failure modes observed in EXP-0112:
  1. Progressive curriculum: Rung 0 (Easy, shaped) -> Rung 1 (Medium, shaped + 20% R0 replay)
     -> Rung 2 (Hard ZellerKernelGym v2, strict osu! PP + 20% R1 replay).
  2. Clean `### User` / `### Assistant` chat template with concise-output instructions and
     NO boilerplate `verified_synth_midtrain.jsonl` anchor injection.
  3. Guided non-boilerplate CUDA exploration (exact plain-prompt `old_logp` recomputation via
     `zeller --rlvr-logp-in` so DAPO importance ratios stay exact; auto-decays to 0.0 once
     unguided CUDA pass rate >= 0.35; ALL val evaluations are 100% unguided).
  4. Zero-shot checkpoint bake-off mode (`--compare-ckpts ckptA,ckptB`).
  5. Per-rung best-checkpoint preservation (`rung0_best_ckpt`, `rung1_best_ckpt`, `rung2_best_ckpt`).

Pure Python stdlib (zero PyTorch / JAX / third-party imports).

Usage (H200):
  # Pure-CPU self-test:
  python3 experiments/osai_kernel2/run_curriculum_grpo.py --self-test

  # 2-minute zero-shot Rung-0 bake-off:
  python3 experiments/osai_kernel2/run_curriculum_grpo.py \\
    --zeller-bin ~/zeller/zig-out/bin/zeller \\
    --compare-ckpts /home/riftuser/checkpoints/osai-kernel2-systems-cpt-188m,/home/riftuser/checkpoints/osai-kernel2-stage2b-cpt-425m

  # Full 3-rung curriculum RLVR (EXP-0124):
  python3 experiments/osai_kernel2/run_curriculum_grpo.py \\
    --zeller-bin ~/zeller/zig-out/bin/zeller \\
    --init-ckpt /home/riftuser/checkpoints/<winner> \\
    --out-dir /home/riftuser/runs/exp124_k2_curriculum_grpo
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from .curriculum_tasks import (
        ALL_CURRICULUM_TASKS,
        RUNG0_TASKS,
        RUNG1_TASKS,
        list_curriculum_tasks,
    )
    from .eval_zeller_gym import _normalize_completion, _pass_at_k
    from .run_zeller_grpo import (
        PackedTrajectory,
        ReplayWinnersBuffer,
        ZellerServerProc,
        ZellerTokenizerBridge,
        _append_jsonl,
        _atomic_swap_dir,
        _copy_checkpoint_dir,
        _encode_trajectories,
        _format_training_completion,
        _optim_state_compatible,
        _record_hits_firewall,
        build_eval_firewall_tokens,
        compute_drgrpo_advantages,
        compute_turn2_advantage,
        pack_zrlv_bytes,
        patch_zrlv_logps,
        read_zrlv_file,
        run_zeller_logp,
        run_zeller_rlvr_train,
        sample_raw_completions,
        verify_candidates_batch,
        write_zrlv_atomic,
    )
    from .skill_tasks import KernelSkillTask
    from .zeller_kernel_gym import (
        GPUHardwareProfile,
        ZellerVerifyResult,
        audit_cuda_source,
        audit_zig_source,
        compute_osu_weighted_pp,
        compute_zeller_osu_score,
        detect_hardware_profile,
        extract_code_block,
        format_repair_feedback,
        verify_candidate,
    )
except ImportError:
    from curriculum_tasks import (  # type: ignore[no-redef]
        ALL_CURRICULUM_TASKS,
        RUNG0_TASKS,
        RUNG1_TASKS,
        list_curriculum_tasks,
    )
    from eval_zeller_gym import _normalize_completion, _pass_at_k  # type: ignore[no-redef]
    from run_zeller_grpo import (  # type: ignore[no-redef]
        PackedTrajectory,
        ReplayWinnersBuffer,
        ZellerServerProc,
        ZellerTokenizerBridge,
        _append_jsonl,
        _atomic_swap_dir,
        _copy_checkpoint_dir,
        _encode_trajectories,
        _format_training_completion,
        _optim_state_compatible,
        _record_hits_firewall,
        build_eval_firewall_tokens,
        compute_drgrpo_advantages,
        compute_turn2_advantage,
        pack_zrlv_bytes,
        patch_zrlv_logps,
        read_zrlv_file,
        run_zeller_logp,
        run_zeller_rlvr_train,
        sample_raw_completions,
        verify_candidates_batch,
        write_zrlv_atomic,
    )
    from skill_tasks import KernelSkillTask  # type: ignore[no-redef]
    from zeller_kernel_gym import (  # type: ignore[no-redef]
        GPUHardwareProfile,
        ZellerVerifyResult,
        audit_cuda_source,
        audit_zig_source,
        compute_osu_weighted_pp,
        compute_zeller_osu_score,
        detect_hardware_profile,
        extract_code_block,
        format_repair_feedback,
        verify_candidate,
    )


# ---------------------------------------------------------------------------
# Constants & Rung Specs
# ---------------------------------------------------------------------------

GUIDED_CUDA_PREFIX = (
    "#include <cuda_runtime.h>\n"
    "#include <cuda_bf16.h>\n"
    "#include <cmath>\n"
    "#include <cstdint>\n\n"
)


@dataclass(frozen=True)
class RungSpec:
    rung: int
    name: str
    max_iters: int
    max_new_tokens: int
    seq_len: int
    reward_mode: str
    group_size: int
    turn2_repairs: int
    eval_every: int
    tasks_per_iter: int
    replay_prev_frac: float
    guided_cuda_frac: float
    promote_p1: float | None = None
    promote_pk: float | None = None
    promote_pk_min_p1: float | None = None


def _build_rung_specs(args: argparse.Namespace) -> dict[int, RungSpec]:
    base_tpi = args.tasks_per_iter
    return {
        0: RungSpec(
            rung=0,
            name="rung0_easy",
            max_iters=args.r0_iters,
            max_new_tokens=args.r0_max_tokens,
            seq_len=1536,
            reward_mode="shaped",
            group_size=args.group_size,
            turn2_repairs=args.turn2_repairs,
            eval_every=args.r0_eval_every,
            tasks_per_iter=base_tpi if base_tpi > 0 else 12,
            replay_prev_frac=0.0,
            guided_cuda_frac=args.guided_cuda_frac,
            promote_p1=0.65,
            promote_pk=0.83,
            promote_pk_min_p1=0.50,
        ),
        1: RungSpec(
            rung=1,
            name="rung1_medium",
            max_iters=args.r1_iters,
            max_new_tokens=args.r1_max_tokens,
            seq_len=1792,
            reward_mode="shaped",
            group_size=args.group_size,
            turn2_repairs=args.turn2_repairs,
            eval_every=args.r1_eval_every,
            tasks_per_iter=base_tpi if base_tpi > 0 else 12,
            replay_prev_frac=0.20,
            guided_cuda_frac=args.guided_cuda_frac * 0.5,
            promote_p1=0.50,
            promote_pk=0.75,
            promote_pk_min_p1=0.35,
        ),
        2: RungSpec(
            rung=2,
            name="rung2_hard",
            max_iters=args.r2_iters,
            max_new_tokens=args.r2_max_tokens,
            seq_len=2048,
            reward_mode="strict",
            group_size=args.group_size,
            turn2_repairs=args.turn2_repairs,
            eval_every=args.r2_eval_every,
            tasks_per_iter=base_tpi if base_tpi > 0 else 18,
            replay_prev_frac=0.20,
            guided_cuda_frac=0.0,
            promote_p1=None,
            promote_pk=None,
            promote_pk_min_p1=None,
        ),
    }


# ---------------------------------------------------------------------------
# Clean Chat Prompt Builders & Guided CUDA Prefix Helper
# ---------------------------------------------------------------------------


def build_chat_turn1_prompt(
    task: KernelSkillTask,
    hw: GPUHardwareProfile,
    *,
    guided_cuda: bool = False,
) -> str:
    """Format a concise `### User` / `### Assistant` Turn-1 prompt aligned to Stage-2B."""
    fence = "cuda" if task.lang == "cuda" else "zig"
    contract = task.c_abi_header if task.lang == "cuda" else task.zig_signature
    spec = task.prompt_spec.replace("{hardware_spec}", hw.prompt_header())
    lang_note = (
        "Write concise, self-contained CUDA C++ with NO unused helpers or boilerplate comments. "
        "Define the `__global__` kernel(s) and export the exact `extern \"C\"` entrypoint."
        if task.lang == "cuda"
        else "Write concise, self-contained pure Zig 0.14.1 (`std` only) with NO unused helpers or boilerplate comments. "
        "Export every required `pub` symbol with the exact signature."
    )
    base = (
        f"### User\n"
        f"Implement `{task.task_id}`: {task.title}.\n"
        f"{spec}\n\n"
        f"Exact API Contract:\n```{fence}\n{contract}\n```\n\n"
        f"{lang_note}\n"
        f"Benchmark shape: {task.bench_shape_desc}\n"
        f"Return ONLY a single complete ```{fence} code block.\n\n"
        f"### Assistant\n```{fence}\n"
    )
    if guided_cuda and task.lang == "cuda":
        return base + GUIDED_CUDA_PREFIX
    return base


def build_chat_turn2_prompt(
    task: KernelSkillTask,
    hw: GPUHardwareProfile,
    prev_code: str,
    prev_res: ZellerVerifyResult,
) -> str:
    """Build a multi-turn `### User` / `### Assistant` Turn-2 repair prompt."""
    fence = "cuda" if task.lang == "cuda" else "zig"
    contract = task.c_abi_header if task.lang == "cuda" else task.zig_signature
    spec = task.prompt_spec.replace("{hardware_spec}", hw.prompt_header())
    fb = format_repair_feedback(prev_res)
    return (
        f"### User\n"
        f"Implement `{task.task_id}`: {task.title}.\n"
        f"{spec}\n\n"
        f"Exact API Contract:\n```{fence}\n{contract}\n```\n\n"
        f"### Assistant\n```{fence}\n{prev_code.strip()}\n```\n\n"
        f"### User\n"
        f"Verification failed:\n{fb}\n\n"
        f"Fix every issue concisely with NO unused boilerplate and return ONLY a complete ```{fence} code block.\n\n"
        f"### Assistant\n```{fence}\n"
    )


def format_guided_cuda_rollout(
    raw_text: str,
    finish_reason: str,
    task: KernelSkillTask,
) -> tuple[str, str]:
    """Prepend `GUIDED_CUDA_PREFIX` onto `(t_comp, v_comp)` for exact plain-prompt DAPO."""
    body_t = _format_training_completion(raw_text, finish_reason, prefilled_fence=True)
    t_comp = GUIDED_CUDA_PREFIX + body_t
    v_comp = _normalize_completion(GUIDED_CUDA_PREFIX + (raw_text or ""), task, prefilled_fence=True)
    return t_comp, v_comp


# ---------------------------------------------------------------------------
# Reward-Mode Aware Verification Pool (Reuses `verify_candidates_batch` for strict)
# ---------------------------------------------------------------------------


def verify_candidates_with_mode(
    items: Sequence[tuple[KernelSkillTask, str]],
    *,
    hw: GPUHardwareProfile,
    arch: str = "auto",
    nvcc_bin: str = "auto",
    zig_bin: str = "auto",
    zig_workers: int = 4,
    reward_mode: str = "strict",
) -> list[ZellerVerifyResult]:
    if not items:
        return []
    if reward_mode == "strict":
        return verify_candidates_batch(
            items,
            hw=hw,
            arch=arch,
            nvcc_bin=nvcc_bin,
            zig_bin=zig_bin,
            zig_workers=zig_workers,
        )
    results: list[ZellerVerifyResult | None] = [None] * len(items)
    cuda_lock = threading.Lock()

    def _run_one(idx: int, task: KernelSkillTask, cand_text: str) -> tuple[int, ZellerVerifyResult]:
        if task.lang == "cuda":
            with cuda_lock:
                res = verify_candidate(
                    task,
                    cand_text,
                    arch=arch,
                    nvcc_bin=nvcc_bin,
                    zig_bin=zig_bin,
                    hw=hw,
                    reward_mode=reward_mode,
                )
        else:
            res = verify_candidate(
                task,
                cand_text,
                arch=arch,
                nvcc_bin=nvcc_bin,
                zig_bin=zig_bin,
                hw=hw,
                reward_mode=reward_mode,
            )
        return idx, res

    n_workers = max(1, min(zig_workers, len(items)))
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(_run_one, i, t, c) for i, (t, c) in enumerate(items)]
        for fut in as_completed(futs):
            idx, res = fut.result()
            results[idx] = res
    return [r for r in results if r is not None]


# ---------------------------------------------------------------------------
# Unguided Val Evaluation (Unified Across Rung 0 / 1 / 2)
# ---------------------------------------------------------------------------


def evaluate_rung_val(
    args: argparse.Namespace,
    *,
    ckpt_dir: Path,
    rung: int,
    hw: GPUHardwareProfile,
    out_dir: Path,
    tag: str,
    max_tokens: int,
    k: int,
    turns: int,
    reward_mode: str,
    temperature: float = 0.6,
    seed: int = 42,
) -> dict[str, Any]:
    """Run a 100% unguided held-out `val` evaluation for `rung` (0, 1, or 2)."""
    tasks = list_curriculum_tasks(rung, split="val")
    if not tasks:
        raise ValueError(f"No val tasks found for rung={rung}")
    eval_json = out_dir / "evals" / f"val_r{rung}_{tag}.json"
    eval_log = out_dir / "logs" / f"serve_eval_r{rung}_{tag}.log"
    stop_strs = ["```"]

    t0 = time.monotonic()
    task_records: list[dict[str, Any]] = []
    lang_buckets: dict[str, list[dict[str, Any]]] = {}

    print(
        f"[Eval Rung {rung} | {tag}] ckpt={ckpt_dir} | tasks={len(tasks)} k={k} turns={turns} "
        f"max_tok={max_tokens} temp={temperature} mode={reward_mode} (100% UNGUIDED)",
        flush=True,
    )
    print(
        f"{'task_id':34s} {'lang':4s} {'comp':>6s} {'pass':>6s} {'mean_r':>7s} {'best_r':>7s} "
        f"{'grade':>5s} {'cos':>7s} {'tps':>6s}",
        flush=True,
    )

    with ZellerServerProc(
        zeller_bin=args.zeller_bin,
        ckpt_dir=ckpt_dir,
        host="127.0.0.1",
        port=args.port,
        batch=args.serve_batch,
        max_seq=args.serve_max_seq,
        weight_fp8=True,
        kv_fp8=True,
        log_path=eval_log,
        startup_timeout_s=args.serve_timeout,
    ) as srv:
        for ti, task in enumerate(tasks):
            prompt1 = build_chat_turn1_prompt(task, hw, guided_cuda=False)
            t_s = time.monotonic()
            choices = sample_raw_completions(
                srv.api_base,
                prompt1,
                n=k,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                seed=seed + rung * 100003 + ti * 1009,
                stop=stop_strs,
            )
            gen_s = max(time.monotonic() - t_s, 1e-3)
            approx_toks = sum(max(1, len(txt) // 4) for txt, _ in choices)
            approx_tps = approx_toks / gen_s

            v_comps = [
                _normalize_completion(raw, task, prefilled_fence=True)
                for raw, _fin in choices
            ]
            t1_res = verify_candidates_with_mode(
                [(task, vc) for vc in v_comps],
                hw=hw,
                arch=args.arch,
                nvcc_bin=args.nvcc,
                zig_bin=args.zig,
                zig_workers=args.zig_workers,
                reward_mode=reward_mode,
            )
            final_res = list(t1_res)
            if turns >= 2 and final_res and not any(r.passed for r in final_res):
                best_i = max(range(len(final_res)), key=lambda i: (final_res[i].reward, final_res[i].compile_ok))
                prev_code = extract_code_block(v_comps[best_i], lang=task.lang)
                prompt2 = build_chat_turn2_prompt(task, hw, prev_code, final_res[best_i])
                c2 = sample_raw_completions(
                    srv.api_base,
                    prompt2,
                    n=1,
                    max_tokens=max_tokens,
                    temperature=max(0.25, temperature * 0.65),
                    top_p=args.top_p,
                    top_k=args.top_k,
                    seed=seed + rung * 100003 + ti * 1009 + 777,
                    stop=stop_strs,
                )
                if c2:
                    vc2 = _normalize_completion(c2[0][0], task, prefilled_fence=True)
                    r2 = verify_candidate(
                        task,
                        vc2,
                        arch=args.arch,
                        nvcc_bin=args.nvcc,
                        zig_bin=args.zig,
                        hw=hw,
                        reward_mode=reward_mode,
                    )
                    if r2.reward >= final_res[best_i].reward:
                        final_res[best_i] = r2

            n_samp = max(len(final_res), 1)
            n_comp = sum(1 for r in final_res if r.compile_ok)
            n_pass = sum(1 for r in final_res if r.passed)
            mean_r = sum(r.reward for r in final_res) / n_samp
            best = (
                max(final_res, key=lambda r: (r.passed, r.reward, r.compile_ok, r.cos_sim))
                if final_res
                else None
            )
            p1 = _pass_at_k(n_samp, n_pass, 1)
            pk = _pass_at_k(n_samp, n_pass, min(k, n_samp))
            rec = {
                "task_id": task.task_id,
                "skill": task.skill,
                "lang": task.lang,
                "k": len(final_res),
                "n_compiled": n_comp,
                "n_passed": n_pass,
                "pass_at_1": p1,
                "pass_at_k": pk,
                "mean_reward": round(mean_r, 4),
                "best_reward": round(best.reward if best else 0.0, 4),
                "best_grade": best.osu_grade if best else "F",
                "best_osu_raw_pp": best.osu_raw_pp if best else 0.0,
                "best_stage": best.stage_reached if best else "empty",
                "best_cos": round(best.cos_sim if best else 0.0, 5),
                "best_err": ((best.compile_error or best.error_message or "; ".join(best.audit_violations))[:220] if best else "no completion"),
            }
            task_records.append(rec)
            lang_buckets.setdefault(task.lang, []).append(rec)
            print(
                f"{task.task_id:34s} {task.lang:4s} {n_comp:>2d}/{len(final_res):<3d} "
                f"{n_pass:>2d}/{len(final_res):<3d} {mean_r:7.4f} {rec['best_reward']:7.4f} "
                f"{rec['best_grade']:>5s} {rec['best_cos']:7.4f} {approx_tps:6.1f}",
                flush=True,
            )

    wall_s = time.monotonic() - t0
    by_lang: dict[str, dict[str, Any]] = {}
    for lang, recs in sorted(lang_buckets.items()):
        ts = max(sum(r["k"] for r in recs), 1)
        by_lang[lang] = {
            "n_tasks": len(recs),
            "compile_rate": sum(r["n_compiled"] for r in recs) / ts,
            "sample_pass_rate": sum(r["n_passed"] for r in recs) / ts,
            "pass_at_1": sum(r["pass_at_1"] for r in recs) / len(recs),
            "pass_at_k": sum(r["pass_at_k"] for r in recs) / len(recs),
            "mean_reward": sum(r["mean_reward"] for r in recs) / len(recs),
        }
        print(
            f"  [{lang:4s}] compile={100*by_lang[lang]['compile_rate']:5.1f}% "
            f"p@1={100*by_lang[lang]['pass_at_1']:5.1f}% "
            f"p@{k}={100*by_lang[lang]['pass_at_k']:5.1f}% "
            f"mean_r={by_lang[lang]['mean_reward']:.4f}",
            flush=True,
        )

    tot_s = max(sum(r["k"] for r in task_records), 1)
    summary = {
        "rung": rung,
        "tag": tag,
        "ckpt": str(ckpt_dir),
        "reward_mode": reward_mode,
        "wall_s": round(wall_s, 1),
        "val_compile_rate": sum(r["n_compiled"] for r in task_records) / tot_s,
        "val_sample_pass_rate": sum(r["n_passed"] for r in task_records) / tot_s,
        "val_pass_at_1": sum(r["pass_at_1"] for r in task_records) / len(task_records),
        "val_pass_at_k": sum(r["pass_at_k"] for r in task_records) / len(task_records),
        "val_mean_reward": sum(r["mean_reward"] for r in task_records) / len(task_records),
        "val_osu_pp": compute_osu_weighted_pp([r["best_osu_raw_pp"] for r in task_records]),
        "by_lang": by_lang,
        "tasks": task_records,
    }
    print(
        f"  [OVERALL R{rung}] comp={100*summary['val_compile_rate']:5.1f}% "
        f"p@1={100*summary['val_pass_at_1']:5.1f}% p@{k}={100*summary['val_pass_at_k']:5.1f}% "
        f"mean_r={summary['val_mean_reward']:.4f} osu_pp={summary['val_osu_pp']:.2f} wall={wall_s:.1f}s",
        flush=True,
    )
    eval_json.parent.mkdir(parents=True, exist_ok=True)
    eval_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Zero-Shot Checkpoint Bake-Off (`--compare-ckpts`)
# ---------------------------------------------------------------------------


def run_compare_ckpts(args: argparse.Namespace, hw: GPUHardwareProfile) -> int:
    ckpts = [Path(c.strip()) for c in args.compare_ckpts.split(",") if c.strip()]
    if not ckpts:
        raise ValueError("--compare-ckpts list is empty")
    out_dir = Path(args.out_dir) if args.out_dir else Path("/tmp/k2_curriculum_compare")
    out_dir.mkdir(parents=True, exist_ok=True)

    reports: list[dict[str, Any]] = []
    for i, ck in enumerate(ckpts):
        if not ck.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ck}")
        rep = evaluate_rung_val(
            args,
            ckpt_dir=ck,
            rung=0,
            hw=hw,
            out_dir=out_dir,
            tag=f"cmp_{i}_{ck.name}",
            max_tokens=args.r0_max_tokens,
            k=args.compare_k,
            turns=1,
            reward_mode="shaped",
            temperature=args.eval_temp,
            seed=args.seed,
        )
        reports.append(rep)

    print("\n" + "=" * 108, flush=True)
    print(
        f"ZERO-SHOT RUNG-0 BAKE-OFF SUMMARY (100% UNGUIDED, k={args.compare_k}, turns=1, max_tok={args.r0_max_tokens})",
        flush=True,
    )
    print(
        f"{'checkpoint':36s} {'ALL c%':>7s} {'p@1':>6s} {'p@k':>6s} {'rew':>6s} | "
        f"{'CUDA c%':>7s} {'p@1':>6s} {'p@k':>6s} | {'ZIG c%':>7s} {'p@1':>6s} {'p@k':>6s}",
        flush=True,
    )
    print("-" * 108, flush=True)
    for rep in reports:
        name = Path(rep["ckpt"]).name
        cu = rep["by_lang"].get("cuda", {})
        zg = rep["by_lang"].get("zig", {})
        print(
            f"{name:36s} {100*rep['val_compile_rate']:6.1f}% {100*rep['val_pass_at_1']:5.1f}% "
            f"{100*rep['val_pass_at_k']:5.1f}% {rep['val_mean_reward']:6.3f} | "
            f"{100*cu.get('compile_rate',0):6.1f}% {100*cu.get('pass_at_1',0):5.1f}% {100*cu.get('pass_at_k',0):5.1f}% | "
            f"{100*zg.get('compile_rate',0):6.1f}% {100*zg.get('pass_at_1',0):5.1f}% {100*zg.get('pass_at_k',0):5.1f}%",
            flush=True,
        )
    print("=" * 108, flush=True)

    cmp_out = Path(args.compare_json) if args.compare_json else (out_dir / "compare_rung0_val.json")
    cmp_out.parent.mkdir(parents=True, exist_ok=True)
    cmp_out.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(f"Wrote bake-off JSON to {cmp_out}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Task Batch Sampling (Current Rung + Optional 20% Previous-Rung Replay)
# ---------------------------------------------------------------------------


def _sample_iter_tasks(
    cur_pool: Sequence[KernelSkillTask],
    prev_pool: Sequence[KernelSkillTask],
    *,
    tasks_per_iter: int,
    replay_prev_frac: float,
    rng: random.Random,
) -> list[KernelSkillTask]:
    cur_shuf = list(cur_pool)
    rng.shuffle(cur_shuf)
    if not prev_pool or replay_prev_frac <= 0.0:
        return cur_shuf[: min(tasks_per_iter, len(cur_shuf))]
    n_prev = max(1, round(tasks_per_iter * replay_prev_frac))
    n_prev = min(n_prev, len(prev_pool))
    n_cur = max(1, min(len(cur_shuf), tasks_per_iter - n_prev))
    prev_shuf = list(prev_pool)
    rng.shuffle(prev_shuf)
    picked = cur_shuf[:n_cur] + prev_shuf[:n_prev]
    rng.shuffle(picked)
    return picked


def _should_promote(spec: RungSpec, ev: dict[str, Any]) -> bool:
    if spec.promote_p1 is None:
        return False
    p1 = float(ev["val_pass_at_1"])
    pk = float(ev["val_pass_at_k"])
    if p1 >= spec.promote_p1:
        return True
    if spec.promote_pk is not None and spec.promote_pk_min_p1 is not None:
        return pk >= spec.promote_pk and p1 >= spec.promote_pk_min_p1
    return False


# ---------------------------------------------------------------------------
# Main 3-Rung Curriculum Training Loop
# ---------------------------------------------------------------------------


def _eval_rank_tuple(ev: dict[str, Any], reward_mode: str) -> tuple[float, float, float, float]:
    if reward_mode == "strict":
        return (
            float(ev["val_osu_pp"]),
            float(ev["val_pass_at_k"]),
            float(ev["val_pass_at_1"]),
            float(ev["val_compile_rate"]),
        )
    return (
        float(ev["val_pass_at_1"]),
        float(ev["val_pass_at_k"]),
        float(ev["val_mean_reward"]),
        float(ev["val_compile_rate"]),
    )


def run_curriculum(args: argparse.Namespace, hw: GPUHardwareProfile) -> int:
    init_ckpt = Path(args.init_ckpt)
    if not init_ckpt.exists():
        raise FileNotFoundError(f"--init-ckpt not found: {init_ckpt}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = Path(args.tokenizer) if args.tokenizer else (init_ckpt / "tokenizer.json")
    cur_ckpt = out_dir / "cur_ckpt"
    metrics_path = out_dir / "metrics.jsonl"
    replay = ReplayWinnersBuffer(out_dir / "replay_winners.jsonl", max_per_task=args.replay_max_per_task)
    bridge = ZellerTokenizerBridge(args.zeller_bin, tok_path)
    specs = _build_rung_specs(args)
    rng = random.Random(args.seed)
    stop_strs = ["```"]

    if not cur_ckpt.exists():
        print(f"[Init] Seeding cur_ckpt from {init_ckpt} -> {cur_ckpt}", flush=True)
        _copy_checkpoint_dir(init_ckpt, cur_ckpt)

    print(
        f"EXP-0124 OSAI-Kernel-2 3-Rung Progressive Curriculum RLVR | rungs={args.start_rung}->{args.end_rung} "
        f"| kl={args.kl_beta} clip=[{args.clip_low},{args.clip_high}] guided_cuda={args.guided_cuda_frac} "
        f"| {hw.prompt_header()}",
        flush=True,
    )

    ref_ckpt: Path = Path(args.ref_ckpt) if args.ref_ckpt else init_ckpt
    global_iter = 0

    for rung in range(args.start_rung, args.end_rung + 1):
        spec = specs[rung]
        rung_best_ckpt = out_dir / f"rung{rung}_best_ckpt"
        cur_pool = list_curriculum_tasks(rung, split="train")
        prev_pool = list_curriculum_tasks(rung - 1, split="train") if rung > 0 else []
        if not cur_pool:
            raise ValueError(f"Empty train pool for rung {rung}")

        # Anchor KL reference at the rung's starting checkpoint (prev rung's best!)
        if rung > args.start_rung:
            prev_best = out_dir / f"rung{rung - 1}_best_ckpt"
            if prev_best.exists():
                print(f"[Promote] Seeding Rung {rung} cur_ckpt & ref_ckpt from {prev_best}", flush=True)
                _copy_checkpoint_dir(prev_best, cur_ckpt)
                ref_ckpt = prev_best

        print("\n" + "#" * 100, flush=True)
        print(
            f"# ENTERING {spec.name.upper()} | train_pool={len(cur_pool)} prev_replay_pool={len(prev_pool)} "
            f"| tasks/iter={spec.tasks_per_iter} max_iters={spec.max_iters} max_tok={spec.max_new_tokens} "
            f"mode={spec.reward_mode} guided_cuda={spec.guided_cuda_frac:.2f}",
            flush=True,
        )
        print("#" * 100, flush=True)

        # Iter-0 baseline eval for this rung (100% unguided)
        ev0 = evaluate_rung_val(
            args,
            ckpt_dir=cur_ckpt,
            rung=rung,
            hw=hw,
            out_dir=out_dir,
            tag="iter_0000",
            max_tokens=spec.max_new_tokens,
            k=args.eval_k,
            turns=args.eval_turns,
            reward_mode=spec.reward_mode,
            temperature=args.eval_temp,
            seed=args.seed,
        )
        best_score = _eval_rank_tuple(ev0, spec.reward_mode)
        _copy_checkpoint_dir(cur_ckpt, rung_best_ckpt)
        _append_jsonl(
            metrics_path,
            {
                "event": "eval",
                "rung": rung,
                "iter": 0,
                "global_iter": global_iter,
                "is_best": True,
                **{k: v for k, v in ev0.items() if k != "tasks"},
            },
        )

        # Periodic Rung-2 transfer probe at Rung-1 entry
        if rung == 1:
            r2_probe = evaluate_rung_val(
                args,
                ckpt_dir=cur_ckpt,
                rung=2,
                hw=hw,
                out_dir=out_dir,
                tag="r1_start_probe",
                max_tokens=args.r2_max_tokens,
                k=args.eval_k,
                turns=1,
                reward_mode="strict",
                temperature=args.eval_temp,
                seed=args.seed + 5000,
            )
            _append_jsonl(
                metrics_path,
                {
                    "event": "rung2_transfer_probe",
                    "rung": rung,
                    "phase": "start",
                    "global_iter": global_iter,
                    **{k: v for k, v in r2_probe.items() if k != "tasks"},
                },
            )

        cur_guided_frac = spec.guided_cuda_frac
        promoted = False

        for it in range(1, spec.max_iters + 1):
            global_iter += 1
            t_iter0 = time.monotonic()
            iter_tasks = _sample_iter_tasks(
                cur_pool,
                prev_pool,
                tasks_per_iter=spec.tasks_per_iter,
                replay_prev_frac=spec.replay_prev_frac,
                rng=rng,
            )
            serve_log = out_dir / "logs" / f"serve_r{rung}_iter_{it:04d}.log"

            # (task, plain_prompt, t_comp, v_comp, was_guided)
            t1_items: list[tuple[KernelSkillTask, str, str, str, bool]] = []
            t2_meta: list[tuple[KernelSkillTask, str, str, ZellerVerifyResult]] = []

            with ZellerServerProc(
                zeller_bin=args.zeller_bin,
                ckpt_dir=cur_ckpt,
                host="127.0.0.1",
                port=args.port,
                batch=args.serve_batch,
                max_seq=args.serve_max_seq,
                weight_fp8=True,
                kv_fp8=True,
                log_path=serve_log,
                startup_timeout_s=args.serve_timeout,
            ) as srv:
                for ti, task in enumerate(iter_tasks):
                    plain_prompt = build_chat_turn1_prompt(task, hw, guided_cuda=False)
                    if task.lang == "cuda" and cur_guided_frac > 0.0:
                        n_guided = max(0, min(spec.group_size, round(spec.group_size * cur_guided_frac)))
                        n_plain = spec.group_size - n_guided
                    else:
                        n_guided = 0
                        n_plain = spec.group_size

                    if n_plain > 0:
                        c_plain = sample_raw_completions(
                            srv.api_base,
                            plain_prompt,
                            n=n_plain,
                            max_tokens=spec.max_new_tokens,
                            temperature=args.temperature,
                            top_p=args.top_p,
                            top_k=args.top_k,
                            seed=args.seed + global_iter * 10007 + ti * 131,
                            stop=stop_strs,
                        )
                        for raw_t, fin in c_plain:
                            tc = _format_training_completion(raw_t, fin, prefilled_fence=True)
                            vc = _normalize_completion(raw_t, task, prefilled_fence=True)
                            t1_items.append((task, plain_prompt, tc, vc, False))

                    if n_guided > 0:
                        guided_prompt = build_chat_turn1_prompt(task, hw, guided_cuda=True)
                        c_guided = sample_raw_completions(
                            srv.api_base,
                            guided_prompt,
                            n=n_guided,
                            max_tokens=spec.max_new_tokens,
                            temperature=args.temperature,
                            top_p=args.top_p,
                            top_k=args.top_k,
                            seed=args.seed + global_iter * 10007 + ti * 131 + 313,
                            stop=stop_strs,
                        )
                        for raw_t, fin in c_guided:
                            tc, vc = format_guided_cuda_rollout(raw_t, fin, task)
                            # Stored under plain_prompt so zeller --rlvr-logp-in computes exact log pi_old(tc | plain_prompt)
                            t1_items.append((task, plain_prompt, tc, vc, True))

                t1_results = verify_candidates_with_mode(
                    [(x[0], x[3]) for x in t1_items],
                    hw=hw,
                    arch=args.arch,
                    nvcc_bin=args.nvcc,
                    zig_bin=args.zig,
                    zig_workers=args.zig_workers,
                    reward_mode=spec.reward_mode,
                )

                by_task_t1: dict[str, list[tuple[str, str, ZellerVerifyResult, bool]]] = {}
                for (task, p1, tc, _vc, was_g), res in zip(t1_items, t1_results, strict=True):
                    by_task_t1.setdefault(task.task_id, []).append((p1, tc, res, was_g))
                    replay.add(task, p1, tc, res, turn=1)

                # Turn-2 self-debug repairs (prioritize highest-reward failed attempts!)
                t2_items: list[tuple[KernelSkillTask, str, str, str, ZellerVerifyResult]] = []
                if spec.turn2_repairs > 0:
                    for ti, task in enumerate(iter_tasks):
                        group = by_task_t1.get(task.task_id, [])
                        failed = [g for g in group if not g[2].passed]
                        if not failed:
                            continue
                        failed.sort(key=lambda g: (g[2].compile_ok, g[2].reward), reverse=True)
                        picks = [failed[j % len(failed)] for j in range(spec.turn2_repairs)]
                        for j, (_p1, prev_tc, prev_res, _wg) in enumerate(picks):
                            prev_code = extract_code_block(
                                _normalize_completion(prev_tc, task, prefilled_fence=True),
                                lang=task.lang,
                            )
                            p2 = build_chat_turn2_prompt(task, hw, prev_code, prev_res)
                            c2 = sample_raw_completions(
                                srv.api_base,
                                p2,
                                n=1,
                                max_tokens=spec.max_new_tokens,
                                temperature=max(0.25, args.temperature * 0.75),
                                top_p=args.top_p,
                                top_k=args.top_k,
                                seed=args.seed + global_iter * 10007 + ti * 131 + 500 + j,
                                stop=stop_strs,
                            )
                            if c2:
                                raw2, fin2 = c2[0]
                                tc2 = _format_training_completion(raw2, fin2, prefilled_fence=True)
                                vc2 = _normalize_completion(raw2, task, prefilled_fence=True)
                                t2_items.append((task, p2, tc2, vc2, prev_res))
                                t2_meta.append((task, p2, tc2, prev_res))

                t2_results = verify_candidates_with_mode(
                    [(x[0], x[3]) for x in t2_items],
                    hw=hw,
                    arch=args.arch,
                    nvcc_bin=args.nvcc,
                    zig_bin=args.zig,
                    zig_workers=args.zig_workers,
                    reward_mode=spec.reward_mode,
                )

            # Check unguided CUDA auto-decay gate
            plain_cuda = [
                res for (task, _p1, _tc, _vc, wg), res in zip(t1_items, t1_results, strict=True)
                if task.lang == "cuda" and not wg
            ]
            guided_cuda_res = [
                res for (task, _p1, _tc, _vc, wg), res in zip(t1_items, t1_results, strict=True)
                if task.lang == "cuda" and wg
            ]
            zig_res = [
                res for (task, _p1, _tc, _vc, _wg), res in zip(t1_items, t1_results, strict=True)
                if task.lang == "zig"
            ]
            unguided_cuda_pass = (
                sum(1 for r in plain_cuda if r.passed) / len(plain_cuda) if plain_cuda else 0.0
            )
            if cur_guided_frac > 0.0 and len(plain_cuda) >= 8 and unguided_cuda_pass >= args.guided_decay_pass:
                print(
                    f"[Guided Decay] Unguided CUDA pass={100*unguided_cuda_pass:.1f}% >= "
                    f"{100*args.guided_decay_pass:.1f}%; decaying guided_cuda_frac {cur_guided_frac:.2f} -> 0.00",
                    flush=True,
                )
                cur_guided_frac = 0.0

            # Compute Dr.GRPO advantages (NO boilerplate synth anchor injection!)
            raw_pack_items: list[tuple[str, str, float, str, str, int, float, bool, bool]] = []
            n_degen_groups = 0
            for task in iter_tasks:
                group = by_task_t1.get(task.task_id, [])
                rewards = [g[2].reward for g in group]
                advs = compute_drgrpo_advantages(
                    rewards, neg_adv_scale=args.neg_adv_scale, max_abs_adv=args.max_abs_adv
                )
                if advs is None:
                    n_degen_groups += 1
                    if group and not any(g[2].passed for g in group):
                        for wr in replay.sample_for_task(task.task_id, limit=1):
                            raw_pack_items.append(
                                (
                                    str(wr["prompt"]),
                                    str(wr["completion"]),
                                    float(args.replay_weight),
                                    task.task_id,
                                    task.skill,
                                    int(wr.get("turn", 1)),
                                    float(wr.get("reward", 1.0)),
                                    True,
                                    True,
                                )
                            )
                    continue
                for (p1, tc, res, _wg), adv in zip(group, advs, strict=True):
                    if abs(adv) < 1e-6:
                        continue
                    raw_pack_items.append(
                        (p1, tc, adv, task.task_id, task.skill, 1, res.reward, res.passed, False)
                    )

            n_t2_comebacks = 0
            for (task, p2, tc2, prev_res), res2 in zip(t2_meta, t2_results, strict=True):
                replay.add(task, p2, tc2, res2, turn=2)
                if (not prev_res.passed) and res2.passed:
                    n_t2_comebacks += 1
                adv2 = compute_turn2_advantage(
                    prev_res.reward,
                    res2.reward,
                    prev_passed=prev_res.passed,
                    new_passed=res2.passed,
                    comeback_bonus=args.comeback_bonus,
                    neg_adv_scale=args.neg_adv_scale,
                    max_abs_adv=args.max_abs_adv,
                )
                if abs(adv2) >= 1e-4:
                    raw_pack_items.append(
                        (p2, tc2, adv2, task.task_id, task.skill, 2, res2.reward, res2.passed, False)
                    )

            replay.save()

            t1_comp_rate = sum(1 for r in t1_results if r.compile_ok) / max(len(t1_results), 1)
            t1_pass_rate = sum(1 for r in t1_results if r.passed) / max(len(t1_results), 1)
            t1_mean_rew = sum(r.reward for r in t1_results) / max(len(t1_results), 1)
            cuda_comp = (
                sum(1 for r in (plain_cuda + guided_cuda_res) if r.compile_ok)
                / max(len(plain_cuda) + len(guided_cuda_res), 1)
            )
            zig_comp = sum(1 for r in zig_res if r.compile_ok) / max(len(zig_res), 1)
            zig_pass = sum(1 for r in zig_res if r.passed) / max(len(zig_res), 1)

            if not raw_pack_items:
                rec_skip = {
                    "event": "iter",
                    "rung": rung,
                    "iter": it,
                    "global_iter": global_iter,
                    "skipped": True,
                    "train_compile_rate": round(t1_comp_rate, 4),
                    "train_pass_rate": round(t1_pass_rate, 4),
                    "train_mean_reward": round(t1_mean_rew, 4),
                    "degen_groups": n_degen_groups,
                    "n_groups": len(iter_tasks),
                    "wall_s": round(time.monotonic() - t_iter0, 1),
                }
                _append_jsonl(metrics_path, rec_skip)
                print(
                    f"[R{rung} Iter {it:03d}/{spec.max_iters}] ALL GROUPS DEGENERATE ({n_degen_groups}/{len(iter_tasks)}); skipping.",
                    flush=True,
                )
                continue

            # Pack ZRLV, recompute exact old_logp & ref_logp under plain prompt, and train!
            trajs = _encode_trajectories(bridge, raw_pack_items, append_eos_on_pass=True)
            step_seqs = (args.train_batch * args.grad_accum) if args.grad_accum > 0 else 0
            zrlv_bytes, meta = pack_zrlv_bytes(
                trajs, seq_len=spec.seq_len, normalize_by_active=True, step_seqs=step_seqs
            )
            zrlv_path = out_dir / "zrlv" / f"r{rung}_iter_{it:04d}.zrlv"
            write_zrlv_atomic(zrlv_path, zrlv_bytes)

            old_lp_path = out_dir / "zrlv" / f"r{rung}_iter_{it:04d}.old.f32"
            ref_lp_path = out_dir / "zrlv" / f"r{rung}_iter_{it:04d}.ref.f32"
            run_zeller_logp(
                zeller_bin=args.zeller_bin,
                ckpt_dir=cur_ckpt,
                zrlv_in=zrlv_path,
                logp_out=old_lp_path,
                batch=max(args.train_batch, 4),
                cce_chunk=args.cce_chunk,
            )
            eff_ref_lp: Path | None = None
            if args.kl_beta > 0.0:
                run_zeller_logp(
                    zeller_bin=args.zeller_bin,
                    ckpt_dir=ref_ckpt,
                    zrlv_in=zrlv_path,
                    logp_out=ref_lp_path,
                    batch=max(args.train_batch, 4),
                    cce_chunk=args.cce_chunk,
                )
                eff_ref_lp = ref_lp_path
            patch_zrlv_logps(zrlv_path, old_logp_path=old_lp_path, ref_logp_path=eff_ref_lp)
            old_lp_path.unlink(missing_ok=True)
            ref_lp_path.unlink(missing_ok=True)

            use_resume = _optim_state_compatible(
                cur_ckpt,
                batch=args.train_batch,
                grad_accum=args.grad_accum,
                seq_len=spec.seq_len,
                precision=args.precision,
                optimizer=args.optimizer,
            )
            next_ckpt = out_dir / "ckpt_next"
            train_log = out_dir / "logs" / f"train_r{rung}_iter_{it:04d}.jsonl"
            events = run_zeller_rlvr_train(
                zeller_bin=args.zeller_bin,
                ckpt_dir=cur_ckpt,
                resume_dir=cur_ckpt if use_resume else None,
                zrlv_path=zrlv_path,
                save_ckpt_dir=next_ckpt,
                log_jsonl=train_log,
                batch=args.train_batch,
                grad_accum=args.grad_accum,
                epochs=args.rlvr_epochs,
                kl_beta=args.kl_beta,
                clip_low=args.clip_low,
                clip_high=args.clip_high,
                lr=args.lr,
                lr_graft=args.lr_graft,
                muon_lr=args.muon_lr,
                wd=args.wd,
                grad_clip=args.grad_clip,
                precision=args.precision,
                optimizer=args.optimizer,
                save_optim=True,
                cce_chunk=args.cce_chunk,
            )
            pg_loss = sum(float(e.get("pg_loss", 0.0)) for e in events) / max(len(events), 1)
            mean_kl = sum(float(e.get("mean_kl", 0.0)) for e in events) / max(len(events), 1)
            max_step_kl = max((float(e.get("mean_kl", 0.0)) for e in events), default=0.0)
            clip_frac = sum(float(e.get("clip_frac", 0.0)) for e in events) / max(len(events), 1)
            grad_norm = sum(float(e.get("grad_norm", 0.0)) for e in events) / max(len(events), 1)

            kl_guarded = (
                (not math.isfinite(pg_loss))
                or (not math.isfinite(mean_kl))
                or (not math.isfinite(grad_norm))
                or (args.max_kl_guard > 0.0 and max_step_kl > args.max_kl_guard)
            )
            if kl_guarded:
                print(
                    f"[KL Guard] R{rung} Iter {it:03d}: REJECTING ckpt_next "
                    f"(max_step_kl={max_step_kl:.4f} > {args.max_kl_guard:.4f}, gn={grad_norm:.4f}); "
                    f"keeping cur_ckpt intact!",
                    flush=True,
                )
                shutil.rmtree(next_ckpt, ignore_errors=True)
            else:
                _atomic_swap_dir(next_ckpt, cur_ckpt)

            rec: dict[str, Any] = {
                "event": "iter",
                "rung": rung,
                "iter": it,
                "global_iter": global_iter,
                "n_groups": len(iter_tasks),
                "n_seqs": meta.n_seqs,
                "active_tokens": meta.total_active_tokens,
                "train_compile_rate": round(t1_comp_rate, 4),
                "train_pass_rate": round(t1_pass_rate, 4),
                "train_mean_reward": round(t1_mean_rew, 4),
                "cuda_compile_rate": round(cuda_comp, 4),
                "unguided_cuda_pass_rate": round(unguided_cuda_pass, 4),
                "guided_cuda_frac": round(cur_guided_frac, 3),
                "zig_compile_rate": round(zig_comp, 4),
                "zig_pass_rate": round(zig_pass, 4),
                "degen_groups": n_degen_groups,
                "turn2_comebacks": n_t2_comebacks,
                "pg_loss": round(pg_loss, 6),
                "mean_kl": round(mean_kl, 6),
                "max_step_kl": round(max_step_kl, 6),
                "clip_frac": round(clip_frac, 4),
                "grad_norm": round(grad_norm, 4),
                "resumed_optim": use_resume,
                "kl_guarded": kl_guarded,
                "wall_s": round(time.monotonic() - t_iter0, 1),
            }

            if spec.eval_every > 0 and ((it % spec.eval_every == 0) or it == spec.max_iters):
                ev = evaluate_rung_val(
                    args,
                    ckpt_dir=cur_ckpt,
                    rung=rung,
                    hw=hw,
                    out_dir=out_dir,
                    tag=f"iter_{it:04d}",
                    max_tokens=spec.max_new_tokens,
                    k=args.eval_k,
                    turns=args.eval_turns,
                    reward_mode=spec.reward_mode,
                    temperature=args.eval_temp,
                    seed=args.seed,
                )
                score = _eval_rank_tuple(ev, spec.reward_mode)
                is_best = score > best_score
                if is_best:
                    best_score = score
                    _copy_checkpoint_dir(cur_ckpt, rung_best_ckpt)
                rec.update(
                    {
                        "val_compile_rate": round(ev["val_compile_rate"], 4),
                        "val_pass_at_1": round(ev["val_pass_at_1"], 4),
                        "val_pass_at_k": round(ev["val_pass_at_k"], 4),
                        "val_mean_reward": round(ev["val_mean_reward"], 4),
                        "val_osu_pp": round(ev["val_osu_pp"], 4),
                        "is_best": is_best,
                    }
                )
                if rung < args.end_rung and _should_promote(spec, ev):
                    promoted = True

            _append_jsonl(metrics_path, rec)
            print(
                f"[R{rung} Iter {it:03d}/{spec.max_iters}] comp={100*t1_comp_rate:5.1f}% "
                f"(cu={100*cuda_comp:4.0f}% zg={100*zig_comp:4.0f}%) pass={100*t1_pass_rate:5.1f}% "
                f"rew={t1_mean_rew:.3f} degen={n_degen_groups}/{len(iter_tasks)} t2_cb={n_t2_comebacks} "
                f"seqs={meta.n_seqs} pg={pg_loss:.4f} kl={mean_kl:.4f} gn={grad_norm:.3f} wall={rec['wall_s']:.1f}s"
                + (
                    f" | VAL p@1={100*rec['val_pass_at_1']:.1f}% p@k={100*rec['val_pass_at_k']:.1f}% "
                    f"pp={rec['val_osu_pp']:.2f} best={rec['is_best']}"
                    if "val_pass_at_1" in rec
                    else ""
                ),
                flush=True,
            )

            if promoted:
                print(
                    f"[PROMOTE] {spec.name} cleared promotion gate at iter {it}! Advancing to Rung {rung + 1}.",
                    flush=True,
                )
                break

        if rung == 1:
            r2_end = evaluate_rung_val(
                args,
                ckpt_dir=rung_best_ckpt,
                rung=2,
                hw=hw,
                out_dir=out_dir,
                tag="r1_grad_probe",
                max_tokens=args.r2_max_tokens,
                k=args.eval_k,
                turns=1,
                reward_mode="strict",
                temperature=args.eval_temp,
                seed=args.seed + 9000,
            )
            _append_jsonl(
                metrics_path,
                {
                    "event": "rung2_transfer_probe",
                    "rung": rung,
                    "phase": "graduation",
                    "global_iter": global_iter,
                    **{k: v for k, v in r2_end.items() if k != "tasks"},
                },
            )

    print(f"\n[EXP-0124 COMPLETE] Out dir: {out_dir}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Pure-CPU Self-Test
# ---------------------------------------------------------------------------


def run_self_test() -> int:
    import tempfile

    # 1. Exact task counts
    r0_tr = list_curriculum_tasks(0, split="train")
    r0_va = list_curriculum_tasks(0, split="val")
    r1_tr = list_curriculum_tasks(1, split="train")
    r1_va = list_curriculum_tasks(1, split="val")
    r2_tr = list_curriculum_tasks(2, split="train")
    r2_va = list_curriculum_tasks(2, split="val")
    r2_se = list_curriculum_tasks(2, split="sealed")

    assert len(RUNG0_TASKS) == 24 and len(r0_tr) == 18 and len(r0_va) == 6
    assert len(RUNG1_TASKS) == 18 and len(r1_tr) == 14 and len(r1_va) == 4
    assert len(ALL_CURRICULUM_TASKS) == 42
    assert len(r2_tr) == 18 and len(r2_va) == 7 and len(r2_se) == 5
    assert sum(1 for t in r0_tr if t.lang == "cuda") == 9
    assert sum(1 for t in r0_va if t.lang == "cuda") == 3
    assert sum(1 for t in r0_tr if t.lang == "zig") == 9
    assert sum(1 for t in r0_va if t.lang == "zig") == 3
    assert sum(1 for t in r1_tr if t.lang == "cuda") == 8
    assert sum(1 for t in r1_va if t.lang == "cuda") == 2
    assert sum(1 for t in r1_tr if t.lang == "zig") == 6
    assert sum(1 for t in r1_va if t.lang == "zig") == 2

    # Unique IDs
    all_ids = [t.task_id for t in ALL_CURRICULUM_TASKS] + [t.task_id for t in r2_tr + r2_va + r2_se]
    assert len(all_ids) == len(set(all_ids)), "Duplicate task_id detected"

    # 2. Firewall + static audits across all 42 curriculum tasks
    subs, words = build_eval_firewall_tokens()
    fw_hits: list[str] = []
    for t in ALL_CURRICULUM_TASKS:
        blob = "\n".join([t.title, t.prompt_spec, t.c_abi_header, t.zig_signature, t.reference_solution, t.harness_source])
        if _record_hits_firewall(blob, t.task_id, subs, words):
            fw_hits.append(t.task_id)
        if t.lang == "cuda":
            assert t.entrypoint.startswith("k2c_"), f"Bad entrypoint prefix: {t.task_id} -> {t.entrypoint}"
            aud = audit_cuda_source(t.reference_solution, t)
            assert aud.ok, f"CUDA static audit failed for {t.task_id}: {aud.violations}"
        else:
            aud = audit_zig_source(t.reference_solution, t)
            assert aud.ok, f"Zig static audit failed for {t.task_id}: {aud.violations}"
            assert "zkg_ref" not in t.reference_solution and "ZKG_" not in t.reference_solution
    assert not fw_hits, f"Firewall collisions detected: {fw_hits}"

    # 3. Shaped reward strict monotonicity + strict-mode backward compat
    r_aud, p_aud, _, _ = compute_zeller_osu_score(
        lang="cuda", audit_ok=False, compile_ok=False, ran_ok=False, pow2_ok=False,
        tail_ok=False, stress_ok=False, determinism_ok=False, inputs_unmutated_ok=False,
        cos_sim=0.0, min_cos_sim=0.999, reward_mode="shaped",
    )
    r_cmp, p_cmp, _, _ = compute_zeller_osu_score(
        lang="cuda", audit_ok=True, compile_ok=False, ran_ok=False, pow2_ok=False,
        tail_ok=False, stress_ok=False, determinism_ok=False, inputs_unmutated_ok=False,
        cos_sim=0.0, min_cos_sim=0.999, reward_mode="shaped",
    )
    r_lk, p_lk, _, _ = compute_zeller_osu_score(
        lang="zig", audit_ok=True, compile_ok=True, ran_ok=True, pow2_ok=False,
        tail_ok=False, stress_ok=False, determinism_ok=False, inputs_unmutated_ok=True,
        cos_sim=0.0, min_cos_sim=0.999, leak_detected=True, reward_mode="shaped",
    )
    r_im, p_im, _, _ = compute_zeller_osu_score(
        lang="cuda", audit_ok=True, compile_ok=True, ran_ok=True, pow2_ok=True,
        tail_ok=True, stress_ok=True, determinism_ok=True, inputs_unmutated_ok=False,
        cos_sim=1.0, min_cos_sim=0.999, reward_mode="shaped",
    )
    r_rt, p_rt, _, _ = compute_zeller_osu_score(
        lang="cuda", audit_ok=True, compile_ok=True, ran_ok=False, pow2_ok=False,
        tail_ok=False, stress_ok=False, determinism_ok=False, inputs_unmutated_ok=True,
        cos_sim=0.0, min_cos_sim=0.999, reward_mode="shaped",
    )
    r_wm, p_wm, _, _ = compute_zeller_osu_score(
        lang="cuda", audit_ok=True, compile_ok=True, ran_ok=True, pow2_ok=False,
        tail_ok=False, stress_ok=False, determinism_ok=True, inputs_unmutated_ok=True,
        cos_sim=0.05, min_cos_sim=0.999, reward_mode="shaped",
    )
    r_pt, p_pt, _, _ = compute_zeller_osu_score(
        lang="cuda", audit_ok=True, compile_ok=True, ran_ok=True, pow2_ok=True,
        tail_ok=False, stress_ok=False, determinism_ok=True, inputs_unmutated_ok=True,
        cos_sim=0.95, min_cos_sim=0.999, reward_mode="shaped",
    )
    r_ps, p_ps, _, _ = compute_zeller_osu_score(
        lang="cuda", audit_ok=True, compile_ok=True, ran_ok=True, pow2_ok=True,
        tail_ok=True, stress_ok=True, determinism_ok=True, inputs_unmutated_ok=True,
        cos_sim=1.0, min_cos_sim=0.999, speedup_vs_ref=0.25, reward_mode="shaped",
    )
    r_p1, p_p1, _, _ = compute_zeller_osu_score(
        lang="cuda", audit_ok=True, compile_ok=True, ran_ok=True, pow2_ok=True,
        tail_ok=True, stress_ok=True, determinism_ok=True, inputs_unmutated_ok=True,
        cos_sim=1.0, min_cos_sim=0.999, speedup_vs_ref=1.0, reward_mode="shaped",
    )
    assert not any([p_aud, p_cmp, p_lk, p_im, p_rt, p_wm, p_pt]) and p_ps and p_p1
    assert (r_aud, r_cmp, r_lk, r_im, r_rt, r_wm) == (0.0, 0.10, 0.15, 0.18, 0.22, 0.28)
    assert 0.30 < r_pt <= 0.75
    assert r_ps >= 0.95 and (r_ps - r_pt) >= 0.20 - 1e-6
    assert r_p1 >= 1.00
    assert r_aud < r_cmp < r_lk < r_im < r_rt < r_wm < r_pt < r_ps <= r_p1

    # Strict mode still returns 0.0 for compile error / leak
    r_sc, _, _, _ = compute_zeller_osu_score(
        lang="cuda", audit_ok=True, compile_ok=False, ran_ok=False, pow2_ok=False,
        tail_ok=False, stress_ok=False, determinism_ok=False, inputs_unmutated_ok=False,
        cos_sim=0.0, min_cos_sim=0.999, reward_mode="strict",
    )
    assert r_sc == 0.0

    # 4. Guided CUDA prefix prepending + plain-prompt ZRLV packing
    hw = GPUHardwareProfile()
    sample_cuda = r0_tr[0]
    p_plain = build_chat_turn1_prompt(sample_cuda, hw, guided_cuda=False)
    p_guided = build_chat_turn1_prompt(sample_cuda, hw, guided_cuda=True)
    assert p_plain.startswith("### User\n") and p_plain.endswith("### Assistant\n```cuda\n")
    assert p_guided == p_plain + GUIDED_CUDA_PREFIX
    raw_body = "__global__ void k(float* y) {}\nextern \"C\" int k2c_vec_add_f32(void* s, const float* a, const float* b, float* y, int n) { return 0; }"
    tc, vc = format_guided_cuda_rollout(raw_body, "stop", sample_cuda)
    assert tc.startswith(GUIDED_CUDA_PREFIX) and tc.endswith("\n```")
    assert vc.startswith("```cuda\n" + GUIDED_CUDA_PREFIX) and vc.endswith("\n```")
    assert audit_cuda_source(extract_code_block(vc, lang="cuda"), sample_cuda).ok

    advs = compute_drgrpo_advantages([0.0, 0.10, 0.28, 1.05])
    assert advs is not None and advs[0] < advs[1] < advs[2] < advs[3]
    trajs = [
        PackedTrajectory(prompt_ids=[1, 2, 3], comp_ids=[4, 5, 6], advantage=advs[3], task_id=sample_cuda.task_id, skill=sample_cuda.skill, reward=1.05, passed=True),
        PackedTrajectory(prompt_ids=[1, 2, 3], comp_ids=[7, 8], advantage=advs[0], task_id=sample_cuda.task_id, skill=sample_cuda.skill, reward=0.0, passed=False),
    ]
    zbytes, zmeta = pack_zrlv_bytes(trajs, seq_len=12, normalize_by_active=True)
    with tempfile.TemporaryDirectory() as td:
        zp = Path(td) / "curric.zrlv"
        write_zrlv_atomic(zp, zbytes)
        m2, *_ = read_zrlv_file(zp)
        assert m2 == zmeta

    print(
        "CURRICULUM_SELF_TEST_OK: "
        f"R0={len(r0_tr)}+{len(r0_va)} R1={len(r1_tr)}+{len(r1_va)} R2={len(r2_tr)}+{len(r2_va)}+{len(r2_se)} "
        "| firewall_hits=0 | static_audits=42/42 | shaped_mono=PASS | guided_cuda_zrlv=PASS"
    )
    return 0


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="EXP-0124: OSAI-Kernel-2 3-Rung Progressive Curriculum RLVR")
    p.add_argument("--zeller-bin", default=None)
    p.add_argument("--init-ckpt", default=None)
    p.add_argument("--ref-ckpt", default=None)
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--out-dir", default=None)
    # Bake-off mode
    p.add_argument("--compare-ckpts", default=None, help="Comma-separated ckpt dirs for zero-shot Rung-0 val bake-off")
    p.add_argument("--compare-k", type=int, default=4)
    p.add_argument("--compare-json", default=None)
    # Curriculum progression
    p.add_argument("--start-rung", type=int, default=0, choices=(0, 1, 2))
    p.add_argument("--end-rung", type=int, default=2, choices=(0, 1, 2))
    p.add_argument("--r0-iters", type=int, default=15)
    p.add_argument("--r1-iters", type=int, default=20)
    p.add_argument("--r2-iters", type=int, default=30)
    p.add_argument("--r0-max-tokens", type=int, default=512)
    p.add_argument("--r1-max-tokens", type=int, default=768)
    p.add_argument("--r2-max-tokens", type=int, default=1024)
    p.add_argument("--r0-eval-every", type=int, default=3)
    p.add_argument("--r1-eval-every", type=int, default=3)
    p.add_argument("--r2-eval-every", type=int, default=5)
    p.add_argument("--tasks-per-iter", type=int, default=0, help="Override tasks/iter (0 = 12/12/18 defaults)")
    # Guided CUDA exploration
    p.add_argument("--guided-cuda-frac", type=float, default=0.5)
    p.add_argument("--guided-decay-pass", type=float, default=0.35)
    # RLVR hyperparameters
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--turn2-repairs", type=int, default=2)
    p.add_argument("--comeback-bonus", type=float, default=1.25)
    p.add_argument("--neg-adv-scale", type=float, default=0.5)
    p.add_argument("--max-abs-adv", type=float, default=2.0)
    p.add_argument("--replay-max-per-task", type=int, default=1)
    p.add_argument("--replay-weight", type=float, default=0.4)
    p.add_argument("--kl-beta", type=float, default=0.02)
    p.add_argument("--max-kl-guard", type=float, default=0.50, help="Reject ckpt update if max step KL exceeds this (0=disabled)")
    p.add_argument("--clip-low", type=float, default=0.20)
    p.add_argument("--clip-high", type=float, default=0.28)
    p.add_argument("--rlvr-epochs", type=int, default=1)
    p.add_argument("--train-batch", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--cce-chunk", type=int, default=1024)
    p.add_argument("--precision", default="fp8", choices=("fp8", "bf16"))
    p.add_argument("--optimizer", default="normuon", choices=("normuon", "adamw"))
    p.add_argument("--lr", type=float, default=1.5e-6)
    p.add_argument("--lr-graft", type=float, default=6e-6)
    p.add_argument("--muon-lr", type=float, default=8e-6)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    # Serve & Eval
    p.add_argument("--port", type=int, default=18088)
    p.add_argument("--serve-batch", type=int, default=8)
    p.add_argument("--serve-max-seq", type=int, default=4096)
    p.add_argument("--serve-timeout", type=float, default=180.0)
    p.add_argument("--temperature", type=float, default=0.75)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--eval-k", type=int, default=4)
    p.add_argument("--eval-turns", type=int, default=2)
    p.add_argument("--eval-temp", type=float, default=0.6)
    p.add_argument("--zig-workers", type=int, default=4)
    p.add_argument("--arch", default="auto")
    p.add_argument("--nvcc", default="auto")
    p.add_argument("--zig", default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--self-test", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()
    if not args.zeller_bin:
        parser.error("--zeller-bin is required unless --self-test is passed")
    hw = detect_hardware_profile()
    if args.compare_ckpts:
        return run_compare_ckpts(args, hw)
    if not args.init_ckpt or not args.out_dir:
        parser.error("--init-ckpt and --out-dir are required (or pass --compare-ckpts / --self-test)")
    return run_curriculum(args, hw)


if __name__ == "__main__":
    raise SystemExit(main())
