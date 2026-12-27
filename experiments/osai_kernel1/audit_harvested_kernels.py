"""Graduation Auditor for Harvested Superhuman Triton Kernels across H200 / RTX 5070 / Blackhole Runs.

Scans one or more ``harvested_kernels/`` directories produced by ``train_kernel_grpo.py``,
``api_exam_runner.py``, ``eval_kernel_gym.py``, or ``kernel_search.py``, deduplicates candidate
sources per ``task_id``, re-verifies every unique kernel strictly on live CUDA silicon (including
``torch.compile(fullgraph=True)`` composability when requested), and writes a ranked
``graduation_leaderboard.json`` highlighting every kernel eligible for graduation into
``packages/kernels/src/model1/kernels/triton/``.

CPU-safe: zero top-level ``torch`` imports.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Any

from experiments.osai_kernel1.api_exam_runner import (
    DryRunMockVerifier,
    TaskVerifier,
    resolve_hardware_profile,
)
from model1.rl.envs.kernel_gym import GPUHardwareProfile, KernelGymVerifier, KernelTaskSpec
from model1.rl.envs.kernel_tasks import list_kernel_tasks

_HEADER_TASK_RE = re.compile(r"^\s*#\s*task=([a-zA-Z0-9_\-]+)", re.MULTILINE)


def discover_harvested_candidates(
    harvest_dirs: list[Path],
    task_map: dict[str, KernelTaskSpec],
) -> list[tuple[KernelTaskSpec, Path, str, str]]:
    """Discover and content-deduplicate ``.py`` kernel files mapped to known ``KernelTaskSpec``s."""
    candidates: list[tuple[KernelTaskSpec, Path, str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    known_ids = sorted(task_map.keys(), key=len, reverse=True)

    for hdir in harvest_dirs:
        if not hdir.exists():
            continue
        for py_path in sorted(hdir.rglob("*.py")):
            src = py_path.read_text(encoding="utf-8", errors="replace")
            task_id = ""
            m = _HEADER_TASK_RE.search(src[:512])
            if m and m.group(1) in task_map:
                task_id = m.group(1)
            else:
                stem = py_path.stem
                for tid in known_ids:
                    if stem == tid or stem.startswith(f"{tid}_"):
                        task_id = tid
                        break
            if not task_id:
                continue
            code_body = "\n".join(line for line in src.splitlines() if not line.lstrip().startswith("# task=")).strip()
            code_hash = hashlib.sha256(code_body.encode("utf-8")).hexdigest()[:16]
            key = (task_id, code_hash)
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            candidates.append((task_map[task_id], py_path, code_body, code_hash))

    return candidates


def audit_harvested_kernels(
    *,
    harvest_dirs: list[Path],
    verifier: TaskVerifier,
    hw: GPUHardwareProfile,
    out_json: Path,
    min_graduation_speedup: float = 1.10,
) -> dict[str, Any]:
    """Re-verify every unique harvested kernel and build the graduation leaderboard."""
    task_map: dict[str, KernelTaskSpec] = {t.task_id: t for t in list_kernel_tasks(split=None)}
    candidates = discover_harvested_candidates(harvest_dirs, task_map)

    t0 = time.perf_counter()
    entries: list[dict[str, Any]] = []
    best_by_task: dict[str, dict[str, Any]] = {}

    for idx, (task, path, code, code_hash) in enumerate(candidates, start=1):
        res = verifier.verify_code(task, f"```python\n{code}\n```")
        rec = {
            "task_id": task.task_id,
            "split": task.split,
            "tier": task.tier,
            "source_path": str(path),
            "code_hash": code_hash,
            "passed": res.passed,
            "stage_reached": res.stage_reached,
            "speedup_vs_compile": round(res.speedup_vs_compile, 4),
            "speedup_vs_eager": round(res.speedup_vs_eager, 4),
            "cand_ms": round(res.cand_ms, 4),
            "fwd_ms": round(res.fwd_ms, 4),
            "bwd_ms": round(res.bwd_ms, 4),
            "compile_ms": round(res.compile_ms, 4),
            "achieved_hbm_gbps": round(res.achieved_hbm_gbps, 1),
            "hbm_roofline_pct": round(res.hbm_roofline_pct, 2),
            "max_regs": res.max_regs,
            "max_reg_spills": res.max_reg_spills,
            "compile_compatible": res.compile_compatible,
            "osu_grade": res.osu_grade,
            "osu_raw_pp": res.osu_raw_pp,
            "graduation_ready": bool(
                res.passed
                and res.speedup_vs_compile >= min_graduation_speedup
                and res.max_reg_spills == 0
                and (res.compile_compatible is not False)
            ),
            "error_message": res.error_message,
        }
        entries.append(rec)
        prev = best_by_task.get(task.task_id)
        if prev is None or (rec["passed"], rec["speedup_vs_compile"], rec["osu_raw_pp"]) > (
            prev["passed"],
            prev["speedup_vs_compile"],
            prev["osu_raw_pp"],
        ):
            best_by_task[task.task_id] = rec
        print(
            f"  [AUDIT {idx:2d}/{len(candidates)} {task.task_id:28s}] "
            f"pass={res.passed!s:5s} spd_c={res.speedup_vs_compile:.2f}x "
            f"HBM={res.hbm_roofline_pct:5.1f}% spills={res.max_reg_spills} "
            f"compile_ok={res.compile_compatible} grad={rec['graduation_ready']}",
            flush=True,
        )

    best_list = sorted(
        best_by_task.values(),
        key=lambda r: (1 if r["graduation_ready"] else 0, 1 if r["passed"] else 0, r["speedup_vs_compile"]),
        reverse=True,
    )
    passing_spds = [r["speedup_vs_compile"] for r in best_list if r["passed"] and r["speedup_vs_compile"] > 0]
    gmean_spd = math.exp(sum(math.log(s) for s in passing_spds) / len(passing_spds)) if passing_spds else 0.0

    report = {
        "hardware": hw.__dict__,
        "min_graduation_speedup": min_graduation_speedup,
        "unique_candidates_audited": len(entries),
        "unique_tasks_covered": len(best_list),
        "tasks_passing": sum(1 for r in best_list if r["passed"]),
        "tasks_graduation_ready": sum(1 for r in best_list if r["graduation_ready"]),
        "gmean_best_speedup_vs_compile": round(gmean_spd, 4),
        "wall_sec": round(time.perf_counter() - t0, 2),
        "leaderboard": best_list,
        "all_candidates": entries,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Re-verify and rank harvested superhuman Triton kernels")
    ap.add_argument("--harvest-dirs", type=Path, nargs="+", required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--min-graduation-speedup", type=float, default=1.10)
    ap.add_argument("--check-compile-compat", action="store_true")
    ap.add_argument("--timeout-sec", type=float, default=60.0)
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/osai_kernel_audit_cache"))
    ap.add_argument("--target-hw", type=str, default="")
    ap.add_argument("--dry-run-verifier", action="store_true")
    args = ap.parse_args(argv)

    hw = resolve_hardware_profile(args.target_hw or None)
    verifier: TaskVerifier = (
        DryRunMockVerifier()
        if args.dry_run_verifier
        else KernelGymVerifier(
            timeout_sec=args.timeout_sec,
            cache_dir=args.cache_dir,
            hardware_profile=hw,
            check_compile_compat=args.check_compile_compat,
        )
    )
    print(f"=== Harvested Kernel Graduation Audit | {hw.prompt_header()} ===", flush=True)
    report = audit_harvested_kernels(
        harvest_dirs=args.harvest_dirs,
        verifier=verifier,
        hw=hw,
        out_json=args.out_json,
        min_graduation_speedup=args.min_graduation_speedup,
    )
    print("\n=== GRADUATION LEADERBOARD SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in report.items() if k not in ("leaderboard", "all_candidates")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
