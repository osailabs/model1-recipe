"""CPU unit tests for Evolutionary Profiler-Guided KernelSearch (zero GPU/torch required)."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.osai_kernel1.kernel_search import run_evolutionary_search
from model1.rl.envs.kernel_gym import GPUHardwareProfile, KernelTaskSpec, KernelVerifyResult
from model1.rl.envs.kernel_tasks import list_kernel_tasks


class _ScriptedGenerator:
    """Deterministic generator simulating Gen-0 fail -> Gen-1 repair -> Gen-2 speedup upgrade."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def generate(
        self,
        prompts: list[str],
        *,
        n_per_prompt: int,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ) -> list[list[str]]:
        out: list[list[str]] = []
        for p in prompts:
            self.calls.append(p)
            if "Evolutionary Optimization Generation" in p:
                # Gen 2+: emit superhuman fast variant + slower variant
                reps = [
                    "```python\n# SUPERHUMAN_FAST\ndef triton_op(x): return x\n```",
                    "```python\n# SLOW_PASS\ndef triton_op(x): return x + 0\n```",
                ]
            elif "KernelGym Feedback" in p or "parity" in p.lower() or "stage=" in p.lower():
                # Gen 1 repair: fix failure into passing kernel
                reps = [
                    "```python\n# REPAIRED_PASS_A\ndef triton_op(x): return x * 1\n```",
                    "```python\n# REPAIRED_PASS_B\ndef triton_op(x): return x * 1.0\n```",
                ]
            else:
                # Gen 0 explore: all fail with different partial rewards
                reps = [
                    "```python\n# FAIL_CLOSE\ndef triton_op(x): return x\n```",
                    "```python\n# FAIL_FAR\ndef triton_op(x): return x\n```",
                ]
            while len(reps) < n_per_prompt:
                reps.append(reps[-1])
            out.append(reps[:n_per_prompt])
        return out


class _ScriptedVerifier:
    def verify_code(self, task: KernelTaskSpec, response_text: str) -> KernelVerifyResult:
        if "SUPERHUMAN_FAST" in response_text:
            return KernelVerifyResult(
                task_id=task.task_id,
                passed=True,
                reward=1.75,
                stage_reached="passed",
                fwd_passed=True,
                bwd_passed=True,
                cand_ms=0.10,
                fwd_ms=0.04,
                bwd_ms=0.06,
                compile_ms=0.16,
                eager_ms=0.25,
                speedup_vs_compile=1.60,
                speedup_vs_eager=2.50,
                achieved_hbm_gbps=520.0,
                hbm_roofline_pct=77.4,
                bottleneck_tag="memory_bandwidth_bound",
                osu_accuracy=0.98,
                osu_grade="SS",
                osu_raw_pp=112.0,
            )
        if "REPAIRED_PASS_A" in response_text:
            return KernelVerifyResult(
                task_id=task.task_id,
                passed=True,
                reward=1.05,
                stage_reached="passed",
                fwd_passed=True,
                bwd_passed=True,
                cand_ms=0.15,
                fwd_ms=0.05,
                bwd_ms=0.10,
                compile_ms=0.16,
                eager_ms=0.25,
                speedup_vs_compile=1.07,
                speedup_vs_eager=1.67,
                achieved_hbm_gbps=310.0,
                hbm_roofline_pct=46.1,
                bottleneck_tag="underutilized_hbm",
                osu_accuracy=0.91,
                osu_grade="A",
                osu_raw_pp=78.0,
            )
        if "REPAIRED_PASS_B" in response_text or "SLOW_PASS" in response_text:
            return KernelVerifyResult(
                task_id=task.task_id,
                passed=True,
                reward=0.95,
                stage_reached="passed",
                fwd_passed=True,
                bwd_passed=True,
                cand_ms=0.17,
                fwd_ms=0.08,
                bwd_ms=0.09,
                compile_ms=0.16,
                eager_ms=0.25,
                speedup_vs_compile=0.94,
                speedup_vs_eager=1.47,
                achieved_hbm_gbps=280.0,
                hbm_roofline_pct=41.7,
                bottleneck_tag="backward_dominated",
                osu_accuracy=0.88,
                osu_grade="B",
                osu_raw_pp=70.0,
            )
        if "FAIL_CLOSE" in response_text:
            return KernelVerifyResult(
                task_id=task.task_id,
                passed=False,
                reward=0.35,
                stage_reached="parity_fail",
                fwd_passed=True,
                bwd_passed=False,
                osu_accuracy=0.55,
                osu_grade="D",
                osu_raw_pp=20.0,
                error_message="bwd mismatch on tail",
            )
        return KernelVerifyResult(
            task_id=task.task_id,
            passed=False,
            reward=0.05,
            stage_reached="runtime_error",
            osu_accuracy=0.10,
            osu_grade="F",
            osu_raw_pp=0.0,
            error_message="KeyError",
        )


def test_evolutionary_kernel_search_repair_and_speedup_upgrade(tmp_path: Path) -> None:
    """Verify Gen-0 fail -> Gen-1 repair -> Gen-2 speedup crossover & RLVR export."""
    task = list_kernel_tasks(split="train")[0]
    hw = GPUHardwareProfile(name="NVIDIA GeForce RTX 5070", sm_arch="sm_120", peak_hbm_gbps=672.0)
    gen = _ScriptedGenerator()
    summary = run_evolutionary_search(
        generator=gen,
        verifier=_ScriptedVerifier(),
        tasks=[task],
        hw=hw,
        out_dir=tmp_path / "search_out",
        split="train",
        generations=3,
        beam_width=4,
        elites=2,
        target_speedup=1.50,
        verify_workers=2,
    )
    assert summary["tasks_completed"] == 1
    assert summary["gen0_pass_rate"] == 0.0
    assert summary["final_pass_rate"] == 1.0
    assert summary["fast_p_1_50x"] == 1.0
    assert summary["gmean_speedup_vs_compile_passing"] == 1.6
    assert summary["rft_winners_exported"] >= 2
    assert summary["comebacks_exported"] >= 2
    assert summary["speedup_upgrades_exported"] >= 1
    assert summary["dpo_pairs_exported"] >= 2
    assert summary["harvested_kernels"] >= 2

    # Confirm speedup prompt included crossover section in Gen 2
    assert any("Second Verified Elite Strategy" in p for p in gen.calls)

    # Confirm exported JSONL files parse cleanly and match train_async_rlvr.py schema
    cb_lines = [
        json.loads(line)
        for line in (tmp_path / "search_out" / "multiturn_comebacks.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    kinds = {r["comeback_kind"] for r in cb_lines}
    assert "repair" in kinds
    assert "speedup_upgrade" in kinds


def test_audit_harvested_kernels_dedup_and_leaderboard(tmp_path: Path) -> None:
    """Verify harvested kernel discovery, deduplication, and graduation ranking."""
    from experiments.osai_kernel1.audit_harvested_kernels import audit_harvested_kernels

    task = list_kernel_tasks(split="train")[0]
    hdir = tmp_path / "harvested_kernels"
    hdir.mkdir()
    (hdir / f"{task.task_id}_fast.py").write_text(
        f"# task={task.task_id} split=train\n# SUPERHUMAN_FAST\ndef triton_op(x): return x\n",
        encoding="utf-8",
    )
    (hdir / f"{task.task_id}_fast_dup.py").write_text(
        f"# task={task.task_id} split=train\n# SUPERHUMAN_FAST\ndef triton_op(x): return x\n",
        encoding="utf-8",
    )
    (hdir / f"{task.task_id}_slow.py").write_text(
        f"# task={task.task_id} split=train\n# REPAIRED_PASS_A\ndef triton_op(x): return x * 1\n",
        encoding="utf-8",
    )
    hw = GPUHardwareProfile(name="NVIDIA H200 NVL", sm_arch="sm_90", peak_hbm_gbps=4800.0)
    report = audit_harvested_kernels(
        harvest_dirs=[hdir],
        verifier=_ScriptedVerifier(),
        hw=hw,
        out_json=tmp_path / "leaderboard.json",
        min_graduation_speedup=1.25,
    )
    assert report["unique_candidates_audited"] == 2  # deduplicated identical fast files
    assert report["tasks_passing"] == 1
    assert report["tasks_graduation_ready"] == 1
    assert report["leaderboard"][0]["speedup_vs_compile"] == 1.6

