"""RTX 5070 Parallel KernelGym API Exam Runner (Module 3 of 3-node async RLVR pipeline).

Runs purely over HTTP (`urllib.request`) against the Blackhole P150a OpenAI-compatible server
(`serve_openai.py`) so zero model weights occupy RTX 5070 VRAM. All 5070 GPU memory stays dedicated
to concurrent `KernelGymVerifier` subprocess grading and L2-flushed benchmarking.

Persists off-policy training bundles continuously (flushed after every task):
  1. `all_exams.jsonl`           — every graded episode (full turns, rewards, grades, pp, speedup)
  2. `rft_winners.jsonl`         — passing (`passed=True`) episodes in `run_phase2_sft.py` `segments` format
  3. `multiturn_comebacks.jsonl` — episodes where Turn `k > 1` fixed a failing Turn `1`
  4. `dpo_pairs.jsonl`           — on-task `(prompt, chosen, rejected, ...)` preference pairs
  5. `exam_summary.json`         — live aggregate metrics (pass@1, pass@G, tok/s, verifier throughput)

Also harvests passing kernels with `speedup_vs_compile >= 1.0` into `<out_dir>/harvested_kernels/`.
"""

from __future__ import annotations

import argparse
import json
import random
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

from model1.rl.envs.kernel_fuzzer import generate_fuzzed_kernel_tasks
from model1.rl.envs.kernel_gym import (
    GPUHardwareProfile,
    KernelGymVerifier,
    KernelTaskSpec,
    KernelVerifyResult,
    compute_osu_weighted_pp,
    detect_gpu_hardware_profile,
    format_kernel_feedback,
    format_kernel_prompt,
)
from model1.rl.envs.kernel_tasks import list_kernel_tasks
from model1.rl.envs.verifiers import extract_python_code


class TaskVerifier(Protocol):
    """Minimal protocol implemented by `KernelGymVerifier` and CPU mock verifiers."""

    def verify_code(self, task: KernelTaskSpec, response_text: str) -> KernelVerifyResult: ...


_HW_PRESETS: dict[str, GPUHardwareProfile] = {
    "rtx5070": GPUHardwareProfile(
        name="NVIDIA GeForce RTX 5070",
        sm_arch="sm_120",
        num_sms=48,
        max_smem_kb=101.4,
        total_vram_gb=12.8,
        peak_bf16_tflops=123.0,
        peak_fp8_tflops=246.0,
        peak_hbm_gbps=672.0,
    ),
    "rtx_pro_6000": GPUHardwareProfile(
        name="NVIDIA RTX PRO 6000 Blackwell Server Edition",
        sm_arch="sm_120",
        num_sms=188,
        max_smem_kb=101.4,
        total_vram_gb=97.9,
        peak_bf16_tflops=504.0,
        peak_fp8_tflops=1008.0,
        peak_hbm_gbps=1792.0,
    ),
    "rtx5090": GPUHardwareProfile(
        name="NVIDIA GeForce RTX 5090",
        sm_arch="sm_120",
        num_sms=170,
        max_smem_kb=101.4,
        total_vram_gb=32.0,
        peak_bf16_tflops=419.0,
        peak_fp8_tflops=838.0,
        peak_hbm_gbps=1792.0,
    ),
    "h100": GPUHardwareProfile(
        name="NVIDIA H100 80GB HBM3",
        sm_arch="sm_90",
        num_sms=132,
        max_smem_kb=228.0,
        total_vram_gb=80.0,
        peak_bf16_tflops=989.0,
        peak_fp8_tflops=1979.0,
        peak_hbm_gbps=3350.0,
    ),
    "b200": GPUHardwareProfile(
        name="NVIDIA B200",
        sm_arch="sm_100",
        num_sms=148,
        max_smem_kb=228.0,
        total_vram_gb=180.0,
        peak_bf16_tflops=2250.0,
        peak_fp8_tflops=4500.0,
        peak_hbm_gbps=8000.0,
    ),
}


def resolve_hardware_profile(target_hw: str | None) -> GPUHardwareProfile:
    """Detect live GPU properties or return a named target preset."""
    if not target_hw:
        return detect_gpu_hardware_profile()
    key = target_hw.strip().lower().replace("-", "_").replace(" ", "_")
    if key in _HW_PRESETS:
        return _HW_PRESETS[key]
    return GPUHardwareProfile(name=target_hw.strip())


def sample_exam_tasks(
    *,
    split: str = "train",
    fuzzer_count: int = 200,
    seed: int = 2026,
    max_tasks: int = 0,
) -> list[KernelTaskSpec]:
    """Build deterministic round-robin task schedule.

    Only mixes procedural `KernelFuzzer` tasks when `split == "train"`, keeping `val` and
    `sealed_model1` strictly pure for uncontaminated evaluation.
    """
    curated = list(list_kernel_tasks(split=split))
    combined = list(curated)
    if split == "train" and fuzzer_count > 0:
        combined.extend(generate_fuzzed_kernel_tasks(fuzzer_count, seed=seed))

    rng = random.Random(seed)
    by_tier: dict[str, list[KernelTaskSpec]] = {}
    for task in combined:
        by_tier.setdefault(task.tier, []).append(task)
    for bucket in by_tier.values():
        rng.shuffle(bucket)

    tier_order = sorted(by_tier.keys())
    interleaved: list[KernelTaskSpec] = []
    max_len = max((len(b) for b in by_tier.values()), default=0)
    for i in range(max_len):
        for tier in tier_order:
            bucket = by_tier[tier]
            if i < len(bucket):
                interleaved.append(bucket[i])

    if max_tasks > 0:
        return interleaved[:max_tasks]
    return interleaved


class DryRunMockVerifier:
    """Lightweight CPU-only mock verifier for `--dry-run-verifier` smoke runs."""

    def __init__(self) -> None:
        self._counter = 0

    def verify_code(self, task: KernelTaskSpec, response_text: str) -> KernelVerifyResult:
        idx = self._counter
        self._counter += 1
        passed = (idx % 4) == 0
        if passed:
            return KernelVerifyResult(
                task_id=task.task_id,
                passed=True,
                reward=1.25,
                stage_reached="passed",
                fwd_passed=True,
                bwd_passed=True,
                pow2_ok=True,
                non_pow2_ok=True,
                strided_ok=True,
                stress_ok=True,
                triton_fwd_launches=1,
                triton_bwd_launches=1,
                cand_ms=0.80,
                compile_ms=0.96,
                eager_ms=1.60,
                speedup_vs_compile=1.20,
                speedup_vs_eager=2.00,
                osu_accuracy=0.99,
                osu_grade="S",
                osu_full_combo=True,
                osu_raw_pp=2.50,
            )
        return KernelVerifyResult(
            task_id=task.task_id,
            passed=False,
            reward=0.42 if (idx % 2 == 1) else 0.01,
            stage_reached="parity_fail",
            fwd_passed=False,
            bwd_passed=False,
            triton_fwd_launches=1,
            osu_accuracy=0.55 if (idx % 2 == 1) else 0.0,
            osu_grade="C" if (idx % 2 == 1) else "F",
            osu_full_combo=False,
            osu_raw_pp=0.84 if (idx % 2 == 1) else 0.02,
            error_message="Mock boundary mismatch at tail index.",
        )


def post_completions(
    *,
    api_base: str,
    prompt: str | list[str],
    model: str = "osai-kernel-1",
    n: int = 1,
    max_tokens: int = 1408,
    temperature: float = 0.8,
    top_p: float = 0.95,
    stop: list[str] | None = None,
    timeout_sec: float = 180.0,
    max_retries: int = 3,
    retry_backoff_sec: float = 1.0,
) -> tuple[list[str], dict[str, Any], dict[str, Any]]:
    """Call `POST {api_base}/completions` using stdlib `urllib.request` with retries."""
    url = f"{api_base.rstrip('/')}/completions"
    body: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "n": int(n),
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
    }
    if stop:
        body["stop"] = stop
    encoded = json.dumps(body).encode("utf-8")

    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(
            url,
            data=encoded,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choices = sorted(data.get("choices", []), key=lambda c: int(c.get("index", 0)))
            texts = [str(c.get("text", "")) for c in choices]
            usage = dict(data.get("usage", {}))
            timings = dict(data.get("timings", {}))
            return texts, usage, timings
        except urllib.error.HTTPError as exc:
            if exc.code not in (500, 502, 503, 504) or attempt >= max_retries:
                err_body = exc.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"HTTP {exc.code} from {url}: {err_body}") from exc
            last_err = exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            if attempt >= max_retries:
                raise RuntimeError(f"Failed calling {url} after {max_retries + 1} attempts: {exc}") from exc
            last_err = exc
        time.sleep(retry_backoff_sec * (2**attempt))

    raise RuntimeError(f"Unreachable retry failure for {url}: {last_err}")


def _append_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    with path.open("a", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")
        fh.flush()


def _build_segments(initial_prompt: str, turns: list[dict[str, Any]], target_turn_idx: int) -> list[list[Any]]:
    """Build `run_phase2_sft.py`-compatible `[[text, is_assistant], ...]` segments."""
    segs: list[list[Any]] = [[initial_prompt, False]]
    for idx in range(target_turn_idx + 1):
        t = turns[idx]
        is_target = idx == target_turn_idx
        segs.append([t["reply"], is_target])
        if not is_target:
            segs.append([f"\n\n{t['feedback']}\n", False])
    return segs


def _harvest_kernel(
    harvest_dir: Path,
    task: KernelTaskSpec,
    split: str,
    rollout_idx: int,
    turn: int,
    res: KernelVerifyResult,
    reply: str,
) -> Path:
    harvest_dir.mkdir(parents=True, exist_ok=True)
    code = extract_python_code(reply) or reply.strip()
    tag = f"{task.task_id}_r{rollout_idx}_t{turn}_spd{res.speedup_vs_compile:.2f}x_{res.osu_grade}.py"
    out_path = harvest_dir / tag
    out_path.write_text(
        f"# task={task.task_id} split={split} Grade={res.osu_grade} "
        f"spd_compile={res.speedup_vs_compile:.3f}x spd_eager={res.speedup_vs_eager:.3f}x\n"
        + code
        + "\n",
        encoding="utf-8",
    )
    return out_path


def _extract_dpo_pairs(
    *,
    task: KernelTaskSpec,
    split: str,
    prompt: str,
    turn1_entries: list[dict[str, Any]],
    min_dpo_margin: float,
    min_chosen_reward: float = 0.04,
) -> list[dict[str, Any]]:
    """Build on-task DPO preference pairs from Turn-1 rollouts sharing the exact same prompt."""
    if len(turn1_entries) < 2:
        return []

    ranked = sorted(turn1_entries, key=lambda e: (1 if e["passed"] else 0, float(e["reward"])), reverse=True)
    best = ranked[0]
    chosen_reward = float(best["reward"])
    if chosen_reward < min_chosen_reward:
        return []

    pairs: list[dict[str, Any]] = []
    seen_rejected: set[str] = set()
    chosen_text = str(best["reply"])
    for cand in ranked[1:]:
        rej_text = str(cand["reply"])
        if rej_text == chosen_text or rej_text in seen_rejected:
            continue
        rej_reward = float(cand["reward"])
        margin = round(chosen_reward - rej_reward, 4)
        if margin < min_dpo_margin:
            continue
        seen_rejected.add(rej_text)
        pairs.append(
            {
                "task_id": task.task_id,
                "tier": task.tier,
                "split": split,
                "prompt": prompt,
                "chosen": chosen_text,
                "rejected": rej_text,
                "chosen_reward": round(chosen_reward, 4),
                "rejected_reward": round(rej_reward, 4),
                "reward_margin": margin,
                "chosen_grade": str(best["osu_grade"]),
                "rejected_grade": str(cand["osu_grade"]),
                "chosen_passed": bool(best["passed"]),
                "rejected_passed": bool(cand["passed"]),
            }
        )
    return pairs


def _write_summary(
    path: Path,
    *,
    api_base: str,
    model: str,
    split: str,
    group_size: int,
    max_turns: int,
    turn2_top_k: int,
    fuzzer_count: int,
    total_tasks: int,
    tasks_completed: int,
    all_episodes: list[dict[str, Any]],
    winners_banked: int,
    comebacks_banked: int,
    dpo_pairs_banked: int,
    harvested_count: int,
    total_completion_tokens: int,
    total_api_decode_ms: float,
    total_verifications: int,
    total_verify_sec: float,
    t0: float,
    hw: GPUHardwareProfile,
) -> dict[str, Any]:
    n_tasks = max(1, tasks_completed)
    n_eps = max(1, len(all_episodes))
    t1_ep_pass = sum(1 for ep in all_episodes if ep["turns"] and ep["turns"][0]["passed"])
    by_task: dict[str, list[dict[str, Any]]] = {}
    for ep in all_episodes:
        by_task.setdefault(ep["task_id"], []).append(ep)
    t1_task_pass = sum(
        1 for eps in by_task.values() if any(ep["turns"] and ep["turns"][0]["passed"] for ep in eps)
    )
    any_task_pass = sum(1 for eps in by_task.values() if any(ep["best"]["passed"] for ep in eps))

    best_pps = [
        max(float(ep["best"].get("osu_raw_pp", 0.0)) for ep in eps) for eps in by_task.values()
    ]
    grades: dict[str, int] = {g: 0 for g in ("SS", "S", "A", "B", "C", "D", "F")}
    for ep in all_episodes:
        gr = str(ep["best"].get("osu_grade", "F"))
        grades[gr] = grades.get(gr, 0) + 1

    api_tok_per_s = (
        total_completion_tokens / (total_api_decode_ms / 1000.0) if total_api_decode_ms > 0.0 else 0.0
    )
    verifier_tps = total_verifications / total_verify_sec if total_verify_sec > 0.0 else 0.0

    summary: dict[str, Any] = {
        "api_base": api_base,
        "model": model,
        "split": split,
        "group_size": group_size,
        "max_turns": max_turns,
        "turn2_top_k": turn2_top_k,
        "fuzzer_count": fuzzer_count,
        "tasks_completed": tasks_completed,
        "total_tasks": total_tasks,
        "exams_completed": len(all_episodes),
        "pass_at_1": round(t1_ep_pass / n_eps, 4),
        "pass_at_1_task": round(t1_task_pass / n_tasks, 4),
        "pass_at_G": round(any_task_pass / n_tasks, 4),
        "total_completion_tokens": total_completion_tokens,
        "total_api_decode_ms": round(total_api_decode_ms, 2),
        "api_tok_per_s": round(api_tok_per_s, 2),
        "total_verifications": total_verifications,
        "total_verify_sec": round(total_verify_sec, 4),
        "verifier_verifications_per_sec": round(verifier_tps, 2),
        "winners_banked": winners_banked,
        "comebacks_banked": comebacks_banked,
        "dpo_pairs_banked": dpo_pairs_banked,
        "harvested_kernels": harvested_count,
        "osu_weighted_total_pp": compute_osu_weighted_pp(best_pps, decay=0.95),
        "osu_grade_counts": grades,
        "wall_sec": round(time.perf_counter() - t0, 3),
        "hardware": hw.__dict__,
    }
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_exam_loop(
    *,
    api_base: str,
    out_dir: Path | str,
    split: str = "train",
    model: str = "osai-kernel-1",
    group_size: int = 8,
    max_turns: int = 3,
    turn2_top_k: int = 2,
    max_new_tokens: int = 1408,
    temperature: float = 0.8,
    top_p: float = 0.95,
    verify_workers: int = 4,
    fuzzer_count: int = 200,
    seed: int = 2026,
    max_tasks: int = 0,
    min_dpo_margin: float = 0.15,
    min_chosen_reward: float = 0.04,
    timeout_sec: float = 180.0,
    verifier_timeout_sec: float = 45.0,
    cache_dir: Path | str | None = None,
    max_retries: int = 3,
    target_hw: str | None = None,
    one_shot: bool = True,
    dry_run_verifier: bool = False,
    verifier: TaskVerifier | None = None,
    tasks: list[KernelTaskSpec] | None = None,
    hw: GPUHardwareProfile | None = None,
) -> dict[str, Any]:
    """Run parallel batched KernelGym exams over HTTP and flush training bundles after every task."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    harvest_dir = out_path / "harvested_kernels"

    all_exams_path = out_path / "all_exams.jsonl"
    winners_path = out_path / "rft_winners.jsonl"
    comebacks_path = out_path / "multiturn_comebacks.jsonl"
    dpo_path = out_path / "dpo_pairs.jsonl"
    summary_path = out_path / "exam_summary.json"

    for p in (all_exams_path, winners_path, comebacks_path, dpo_path):
        p.write_text("", encoding="utf-8")

    active_hw = hw or resolve_hardware_profile(target_hw)
    active_verifier: TaskVerifier
    if verifier is not None:
        active_verifier = verifier
    elif dry_run_verifier:
        active_verifier = DryRunMockVerifier()
    else:
        active_verifier = KernelGymVerifier(
            timeout_sec=verifier_timeout_sec,
            cache_dir=Path(cache_dir) if cache_dir is not None else out_path / "bench_cache",
            hardware_profile=active_hw,
        )

    active_tasks = (
        list(tasks)
        if tasks is not None
        else sample_exam_tasks(split=split, fuzzer_count=fuzzer_count, seed=seed, max_tasks=max_tasks)
    )

    t0 = time.perf_counter()
    all_episodes: list[dict[str, Any]] = []
    winners_banked = 0
    comebacks_banked = 0
    dpo_pairs_banked = 0
    harvested_count = 0
    total_completion_tokens = 0
    total_api_decode_ms = 0.0
    total_verifications = 0
    total_verify_sec = 0.0

    with ThreadPoolExecutor(max_workers=max(1, verify_workers)) as pool:
        for task_idx, task in enumerate(active_tasks, start=1):
            prompt = format_kernel_prompt(task, active_hw, include_one_shot_example=one_shot)

            # Turn 1: single batched request for all `group_size` rollouts
            replies, usage, timings = post_completions(
                api_base=api_base,
                prompt=prompt,
                model=model,
                n=group_size,
                max_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=["__STOP_AFTER_CODE_BLOCK__"],
                timeout_sec=timeout_sec,
                max_retries=max_retries,
            )
            total_completion_tokens += int(usage.get("completion_tokens", 0))
            total_api_decode_ms += float(timings.get("decode_ms", 0.0))

            tv0 = time.perf_counter()
            futs = [pool.submit(active_verifier.verify_code, task, r) for r in replies]
            results_t1 = [f.result() for f in futs]
            total_verify_sec += time.perf_counter() - tv0
            total_verifications += len(results_t1)

            rollouts: list[dict[str, Any]] = []
            for ri, (reply, res) in enumerate(zip(replies, results_t1, strict=True)):
                fb = format_kernel_feedback(res, turn_idx=1, max_turns=max_turns)
                transcript = f"{prompt}\n{reply}\n\n{fb}\n"
                turn_rec = {
                    "turn": 1,
                    "reply": reply,
                    "feedback": fb,
                    "transcript": transcript,
                    **res.to_dict(),
                }
                rollouts.append(
                    {
                        "task_id": task.task_id,
                        "tier": task.tier,
                        "split": split,
                        "rollout_idx": ri,
                        "prompt": prompt,
                        "turns": [turn_rec],
                    }
                )
                if res.passed and res.speedup_vs_compile >= 1.0:
                    _harvest_kernel(harvest_dir, task, split, ri, 1, res, reply)
                    harvested_count += 1

            # Turns 2..max_turns: batch top-K failing rollouts into ONE `/v1/completions` call per turn
            for turn in range(2, max_turns + 1):
                if turn2_top_k <= 0:
                    break
                failing_idxs = [
                    ri for ri, ro in enumerate(rollouts) if not ro["turns"][-1]["passed"]
                ]
                if not failing_idxs:
                    break
                failing_idxs.sort(
                    key=lambda ri: (
                        float(rollouts[ri]["turns"][-1]["reward"]),
                        float(rollouts[ri]["turns"][-1]["osu_accuracy"]),
                        -ri,
                    ),
                    reverse=True,
                )
                active_idxs = failing_idxs[:turn2_top_k]
                active_prompts = [rollouts[ri]["turns"][-1]["transcript"] for ri in active_idxs]

                ref_replies, ref_usage, ref_timings = post_completions(
                    api_base=api_base,
                    prompt=active_prompts,
                    model=model,
                    n=1,
                    max_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    stop=["__STOP_AFTER_CODE_BLOCK__"],
                    timeout_sec=timeout_sec,
                    max_retries=max_retries,
                )
                total_completion_tokens += int(ref_usage.get("completion_tokens", 0))
                total_api_decode_ms += float(ref_timings.get("decode_ms", 0.0))

                tv_k = time.perf_counter()
                ref_futs = [pool.submit(active_verifier.verify_code, task, r) for r in ref_replies]
                ref_results = [f.result() for f in ref_futs]
                total_verify_sec += time.perf_counter() - tv_k
                total_verifications += len(ref_results)

                for ri, reply, res in zip(active_idxs, ref_replies, ref_results, strict=True):
                    fb = format_kernel_feedback(res, turn_idx=turn, max_turns=max_turns)
                    prev_transcript = rollouts[ri]["turns"][-1]["transcript"]
                    turn_rec = {
                        "turn": turn,
                        "reply": reply,
                        "feedback": fb,
                        "transcript": f"{prev_transcript}\n{reply}\n\n{fb}\n",
                        **res.to_dict(),
                    }
                    rollouts[ri]["turns"].append(turn_rec)
                    if res.passed and res.speedup_vs_compile >= 1.0:
                        _harvest_kernel(harvest_dir, task, split, ri, turn, res, reply)
                        harvested_count += 1

            # Build persisted records for this task and flush immediately
            task_exams: list[dict[str, Any]] = []
            task_winners: list[dict[str, Any]] = []
            task_comebacks: list[dict[str, Any]] = []

            for ro in rollouts:
                turns = ro["turns"]
                best_idx = max(
                    range(len(turns)),
                    key=lambda idx: (
                        1 if turns[idx]["passed"] else 0,
                        float(turns[idx]["reward"]),
                        float(turns[idx]["osu_accuracy"]),
                    ),
                )
                best_turn = turns[best_idx]
                exam_rec = {
                    "task_id": ro["task_id"],
                    "tier": ro["tier"],
                    "split": ro["split"],
                    "rollout_idx": ro["rollout_idx"],
                    "prompt": ro["prompt"],
                    "best": {
                        "turn": best_turn["turn"],
                        "passed": bool(best_turn["passed"]),
                        "reward": float(best_turn["reward"]),
                        "stage_reached": str(best_turn["stage_reached"]),
                        "osu_grade": str(best_turn["osu_grade"]),
                        "osu_accuracy": float(best_turn["osu_accuracy"]),
                        "osu_raw_pp": float(best_turn["osu_raw_pp"]),
                        "speedup_vs_compile": float(best_turn["speedup_vs_compile"]),
                        "speedup_vs_eager": float(best_turn["speedup_vs_eager"]),
                    },
                    "turns": [
                        {k: v for k, v in t.items() if k != "transcript"} for t in turns
                    ],
                }
                task_exams.append(exam_rec)
                all_episodes.append(exam_rec)

                if best_turn["passed"]:
                    weight = round(
                        max(0.1, float(best_turn["osu_raw_pp"]))
                        * max(1.0, float(best_turn["speedup_vs_compile"])),
                        4,
                    )
                    segs = _build_segments(ro["prompt"], turns, best_idx)
                    win_rec = {
                        "task_id": ro["task_id"],
                        "tier": ro["tier"],
                        "split": ro["split"],
                        "rollout_idx": ro["rollout_idx"],
                        "winning_turn": int(best_turn["turn"]),
                        "reward": float(best_turn["reward"]),
                        "osu_grade": str(best_turn["osu_grade"]),
                        "osu_accuracy": float(best_turn["osu_accuracy"]),
                        "osu_raw_pp": float(best_turn["osu_raw_pp"]),
                        "speedup_vs_compile": float(best_turn["speedup_vs_compile"]),
                        "speedup_vs_eager": float(best_turn["speedup_vs_eager"]),
                        "weight": weight,
                        "segments": segs,
                    }
                    task_winners.append(win_rec)
                    if not turns[0]["passed"] and int(best_turn["turn"]) > 1:
                        task_comebacks.append(win_rec)

            turn1_entries = [ro["turns"][0] for ro in rollouts]
            task_dpo = _extract_dpo_pairs(
                task=task,
                split=split,
                prompt=prompt,
                turn1_entries=turn1_entries,
                min_dpo_margin=min_dpo_margin,
                min_chosen_reward=min_chosen_reward,
            )

            _append_jsonl(all_exams_path, task_exams)
            _append_jsonl(winners_path, task_winners)
            _append_jsonl(comebacks_path, task_comebacks)
            _append_jsonl(dpo_path, task_dpo)

            winners_banked += len(task_winners)
            comebacks_banked += len(task_comebacks)
            dpo_pairs_banked += len(task_dpo)

            summary = _write_summary(
                summary_path,
                api_base=api_base,
                model=model,
                split=split,
                group_size=group_size,
                max_turns=max_turns,
                turn2_top_k=turn2_top_k,
                fuzzer_count=fuzzer_count,
                total_tasks=len(active_tasks),
                tasks_completed=task_idx,
                all_episodes=all_episodes,
                winners_banked=winners_banked,
                comebacks_banked=comebacks_banked,
                dpo_pairs_banked=dpo_pairs_banked,
                harvested_count=harvested_count,
                total_completion_tokens=total_completion_tokens,
                total_api_decode_ms=total_api_decode_ms,
                total_verifications=total_verifications,
                total_verify_sec=total_verify_sec,
                t0=t0,
                hw=active_hw,
            )
            print(
                f"[{task_idx:3d}/{len(active_tasks)} {task.task_id:28s}] "
                f"win={len(task_winners)} comeback={len(task_comebacks)} dpo={len(task_dpo)} "
                f"api={summary['api_tok_per_s']:.1f}tok/s",
                flush=True,
            )

    return _write_summary(
        summary_path,
        api_base=api_base,
        model=model,
        split=split,
        group_size=group_size,
        max_turns=max_turns,
        turn2_top_k=turn2_top_k,
        fuzzer_count=fuzzer_count,
        total_tasks=len(active_tasks),
        tasks_completed=len(active_tasks),
        all_episodes=all_episodes,
        winners_banked=winners_banked,
        comebacks_banked=comebacks_banked,
        dpo_pairs_banked=dpo_pairs_banked,
        harvested_count=harvested_count,
        total_completion_tokens=total_completion_tokens,
        total_api_decode_ms=total_api_decode_ms,
        total_verifications=total_verifications,
        total_verify_sec=total_verify_sec,
        t0=t0,
        hw=active_hw,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="RTX 5070 Parallel KernelGym API Exam Runner (pure HTTP client)"
    )
    ap.add_argument("--api-base", type=str, default="http://devbox:8000/v1")
    ap.add_argument("--model", type=str, default="osai-kernel-1")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/osai_api_exams"))
    ap.add_argument("--split", choices=("train", "val", "sealed_model1"), default="train")
    ap.add_argument("--fuzzer-count", type=int, default=200)
    ap.add_argument("--max-tasks", type=int, default=0)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-turns", type=int, default=3)
    ap.add_argument("--turn2-top-k", type=int, default=2)
    ap.add_argument("--max-new-tokens", type=int, default=1408)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--verify-workers", type=int, default=4)
    ap.add_argument("--min-dpo-margin", type=float, default=0.15)
    ap.add_argument("--timeout-sec", type=float, default=180.0)
    ap.add_argument("--verifier-timeout-sec", type=float, default=45.0)
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--target-hw", type=str, default=None)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--no-one-shot", action="store_true")
    ap.add_argument("--dry-run-verifier", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    summary = run_exam_loop(
        api_base=args.api_base,
        out_dir=args.out_dir,
        split=args.split,
        model=args.model,
        group_size=args.group_size,
        max_turns=args.max_turns,
        turn2_top_k=args.turn2_top_k,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        verify_workers=args.verify_workers,
        fuzzer_count=args.fuzzer_count,
        seed=args.seed,
        max_tasks=args.max_tasks,
        min_dpo_margin=args.min_dpo_margin,
        timeout_sec=args.timeout_sec,
        verifier_timeout_sec=args.verifier_timeout_sec,
        cache_dir=args.cache_dir,
        max_retries=args.max_retries,
        target_hw=args.target_hw,
        one_shot=not args.no_one_shot,
        dry_run_verifier=args.dry_run_verifier,
    )
    print("\n=== API EXAM SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
