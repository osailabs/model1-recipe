"""End-to-end CPU unit tests for Blackhole OpenAI server & RTX 5070 API Exam Runner."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path
from typing import Any

from experiments.osai_kernel1.api_exam_runner import run_exam_loop
from experiments.osai_kernel1.blackhole.serve_openai import (
    MockOSAIKernel1Engine,
    create_server,
)
from model1.rl.envs.kernel_gym import KernelTaskSpec, KernelVerifyResult
from model1.rl.envs.kernel_tasks import list_kernel_tasks


def _http_get_json(url: str) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=10.0) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def _http_post_json(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [json.loads(line) for line in lines]


class _ScriptedMockVerifier:
    """Per task: 1 Turn-1 winner, 1 Turn-2 comeback, and 2 failing rollouts."""

    def verify_code(self, task: KernelTaskSpec, response_text: str) -> KernelVerifyResult:
        if "TURN1_WIN" in response_text:
            return KernelVerifyResult(
                task_id=task.task_id,
                passed=True,
                reward=1.35,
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
                osu_raw_pp=2.70,
            )
        if "TURN2_COMEBACK" in response_text:
            return KernelVerifyResult(
                task_id=task.task_id,
                passed=True,
                reward=1.12,
                stage_reached="passed",
                fwd_passed=True,
                bwd_passed=True,
                pow2_ok=True,
                non_pow2_ok=True,
                strided_ok=True,
                stress_ok=True,
                triton_fwd_launches=1,
                triton_bwd_launches=1,
                cand_ms=0.90,
                compile_ms=0.98,
                eager_ms=1.55,
                speedup_vs_compile=1.09,
                speedup_vs_eager=1.72,
                osu_accuracy=0.97,
                osu_grade="A",
                osu_full_combo=True,
                osu_raw_pp=2.24,
            )
        if "SLOT_1_FAIL" in response_text:
            return KernelVerifyResult(
                task_id=task.task_id,
                passed=False,
                reward=0.45,
                stage_reached="parity_fail",
                fwd_passed=False,
                bwd_passed=False,
                triton_fwd_launches=1,
                osu_accuracy=0.60,
                osu_grade="C",
                osu_full_combo=False,
                osu_raw_pp=0.90,
                error_message="Boundary mask off-by-one at tail.",
            )
        if "SLOT_2_FAIL" in response_text:
            return KernelVerifyResult(
                task_id=task.task_id,
                passed=False,
                reward=0.22,
                stage_reached="parity_fail",
                fwd_passed=False,
                bwd_passed=False,
                triton_fwd_launches=1,
                osu_accuracy=0.35,
                osu_grade="D",
                osu_full_combo=False,
                osu_raw_pp=0.44,
                error_message="Missing backward autograd launch.",
            )
        return KernelVerifyResult(
            task_id=task.task_id,
            passed=False,
            reward=0.01,
            stage_reached="parity_fail",
            fwd_passed=False,
            bwd_passed=False,
            triton_fwd_launches=1,
            osu_accuracy=0.0,
            osu_grade="F",
            osu_full_combo=False,
            osu_raw_pp=0.02,
            error_message="Wrong math output.",
        )


def test_blackhole_openai_server_and_api_exam_end_to_end(tmp_path: Path) -> None:
    def _response_fn(prompt: str, idx: int, _max_tokens: int, _temp: float, _top_p: float) -> str:
        # Turn-2 refinement prompts carry KernelGym feedback headers.
        if "[KernelGym Turn 1/" in prompt:
            if "Boundary mask off-by-one" in prompt:
                return (
                    "<think>Fix tail mask.</think>\n"
                    "```python\n# TURN2_COMEBACK\n"
                    "def triton_op(x): return x\n```"
                )
            return (
                "<think>Retry backward.</think>\n"
                "```python\n# SLOT_2_FAIL_STILL_BAD\n"
                "def triton_op(x): return x\n```"
            )
        tags = ["TURN1_WIN", "SLOT_1_FAIL", "SLOT_2_FAIL", "SLOT_3_WRONG_MATH"]
        tag = tags[idx % len(tags)]
        return (
            f"<think>Attempt {idx} ({tag}).</think>\n"
            f"```python\n# {tag}\n"
            f"def triton_op(x): return x\n```"
        )

    engine = MockOSAIKernel1Engine(
        model_dir="mock://osai-kernel1-v1",
        max_batch=8,
        max_seq=4096,
        weight_dtype="bfp8",
        response_fn=_response_fn,
    )
    server = create_server(
        host="127.0.0.1",
        port=0,
        model_dir="mock://osai-kernel1-v1",
        max_batch=8,
        max_seq=4096,
        weight_dtype="bfp8",
        engine=engine,
        quiet=True,
    )
    port = int(server.server_address[1])
    base = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        # 1. GET /health
        health = _http_get_json(f"{base}/health")
        assert health["status"] == "ok"
        assert health["model"] == "osai-kernel-1"
        assert health["backend"] == "mock"
        assert health["max_batch"] == 8
        assert health["max_seq"] == 4096
        assert health["weight_dtype"] == "bfp8"
        assert health["total_requests"] == 0

        # 2. GET /v1/models
        models = _http_get_json(f"{base}/v1/models")
        assert models["object"] == "list"
        assert models["data"][0]["id"] == "osai-kernel-1"

        # 3. POST /v1/completions with batched n=4 (single engine.generate_batch call!)
        calls_before = engine.call_count
        cmpl = _http_post_json(
            f"{base}/v1/completions",
            {
                "model": "osai-kernel-1",
                "prompt": "Write a Triton kernel",
                "n": 4,
                "max_tokens": 128,
                "temperature": 0.8,
                "top_p": 0.95,
            },
        )
        assert engine.call_count == calls_before + 1
        assert engine.batch_sizes_seen[-1] == 4
        assert cmpl["object"] == "text_completion"
        assert len(cmpl["choices"]) == 4
        assert [c["index"] for c in cmpl["choices"]] == [0, 1, 2, 3]
        assert cmpl["usage"]["total_tokens"] == (
            cmpl["usage"]["prompt_tokens"] + cmpl["usage"]["completion_tokens"]
        )
        assert cmpl["timings"]["prefill_ms"] >= 0.0
        assert cmpl["timings"]["decode_ms"] > 0.0
        assert cmpl["timings"]["tok_per_s"] > 0.0

        # 4. POST /v1/chat/completions
        chat = _http_post_json(
            f"{base}/v1/chat/completions",
            {
                "model": "osai-kernel-1",
                "messages": [
                    {"role": "system", "content": "You are a GPU kernel engineer."},
                    {"role": "user", "content": "Optimize fused RMSNorm."},
                ],
                "n": 2,
                "max_tokens": 128,
                "temperature": 0.7,
            },
        )
        assert chat["object"] == "chat.completion"
        assert len(chat["choices"]) == 2
        assert chat["choices"][0]["message"]["role"] == "assistant"
        assert "TURN1_WIN" in chat["choices"][0]["message"]["content"]
        assert "timings" in chat and "usage" in chat

        # 5. POST /admin/reload
        reloaded = _http_post_json(
            f"{base}/admin/reload",
            {"model_dir": "mock://osai-kernel1-v2", "cache_dir": str(tmp_path / "tt_cache")},
        )
        assert reloaded["status"] == "ok"
        assert reloaded["model_dir"] == "mock://osai-kernel1-v2"
        assert engine.reload_count == 1
        health_after = _http_get_json(f"{base}/health")
        assert health_after["model_dir"] == "mock://osai-kernel1-v2"
        assert health_after["total_requests"] == 2
        assert health_after["total_completion_tokens"] > 0

        # 6. End-to-end api_exam_runner: 2 tasks x group_size=4 x max_turns=2
        tasks = list(list_kernel_tasks(split="train")[:2])
        exam_dir = tmp_path / "exam_out"
        summary = run_exam_loop(
            api_base=f"{base}/v1",
            out_dir=exam_dir,
            split="train",
            group_size=4,
            max_turns=2,
            turn2_top_k=2,
            max_new_tokens=256,
            temperature=0.8,
            verify_workers=2,
            min_dpo_margin=0.15,
            target_hw="rtx5070",
            verifier=_ScriptedMockVerifier(),
            tasks=tasks,
            one_shot=False,
        )

        # Verify files & exact counts
        all_exams = _read_jsonl(exam_dir / "all_exams.jsonl")
        winners = _read_jsonl(exam_dir / "rft_winners.jsonl")
        comebacks = _read_jsonl(exam_dir / "multiturn_comebacks.jsonl")
        dpo_pairs = _read_jsonl(exam_dir / "dpo_pairs.jsonl")
        persisted_summary = json.loads((exam_dir / "exam_summary.json").read_text(encoding="utf-8"))
        harvested = list((exam_dir / "harvested_kernels").glob("*.py"))

        # 2 tasks * 4 rollouts = 8 episodes
        assert len(all_exams) == 8
        for rec in all_exams:
            assert {"task_id", "tier", "split", "rollout_idx", "best", "turns"} <= set(rec.keys())

        # Per task: 1 Turn-1 winner + 1 Turn-2 comeback = 2 winners -> 4 total
        assert len(winners) == 4
        for rec in winners:
            assert {"segments", "osu_raw_pp", "speedup_vs_compile", "weight", "winning_turn"} <= set(
                rec.keys()
            )
            assert isinstance(rec["segments"], list)
            assert rec["segments"][0][1] is False
            assert rec["segments"][-1][1] is True

        # Per task: 1 Turn-2 comeback -> 2 total
        assert len(comebacks) == 2
        for rec in comebacks:
            assert rec["winning_turn"] == 2
            assert len(rec["segments"]) == 4
            assert [seg[1] for seg in rec["segments"]] == [False, False, False, True]

        # Per task: Turn-1 winner (1.35) beats 3 failing rollouts (0.45, 0.22, 0.01) -> 6 pairs total
        assert len(dpo_pairs) == 6
        for pair in dpo_pairs:
            assert {
                "prompt",
                "chosen",
                "rejected",
                "chosen_reward",
                "rejected_reward",
                "reward_margin",
            } <= set(pair.keys())
            assert pair["chosen_reward"] >= 0.04
            assert pair["reward_margin"] >= 0.15
            assert "TURN1_WIN" in pair["chosen"]
            assert "SLOT_3_WRONG_MATH" not in pair["chosen"]

        # All 4 passing winners have speedup_vs_compile >= 1.0 -> 4 harvested kernels
        assert len(harvested) == 4

        # Summary consistency
        assert summary == persisted_summary
        assert summary["tasks_completed"] == 2
        assert summary["exams_completed"] == 8
        assert summary["winners_banked"] == 4
        assert summary["comebacks_banked"] == 2
        assert summary["dpo_pairs_banked"] == 6
        assert summary["harvested_kernels"] == 4
        assert summary["pass_at_1"] == 0.25
        assert summary["pass_at_G"] == 1.0
        assert summary["api_tok_per_s"] > 0.0
        assert summary["verifier_verifications_per_sec"] > 0.0
    finally:
        server.shutdown()
        server.server_close()
        engine.close()
