"""ZellerKernelGym v2: Native CUDA/PTX + Pure-Zig Narrow-Skill RLVR Verifier.

Stage 3 of OSAI-Kernel-2. Pure Python stdlib (ZERO PyTorch / JAX / third-party deps).
Every candidate runs inside an isolated temp directory and fresh subprocess:

  - CUDA (`cuda_bw_fusion`, `cuda_tensor_decode`):
      1. Static anti-cheat audit (`__global__`, required `extern "C"` symbol, bans cuBLAS/
         cuDNN/torch/exec/system/dlopen/hardcoded lookup tables/reference symbol access).
      2. Separate-TU `nvcc -O3 --use_fast_math -std=c++17 --ptxas-options=-v` compile with
         exact register, spill store/load, stack frame, and shared-memory introspection.
      3. Randomized reference symbol (`zkg_hidden_ref_<nonce>`) & stdout JSON nonce so
         candidates cannot call the reference baseline or spoof benchmark output.
      4. 4-regime FP64 accuracy matrix (`pow2`, `tail`, `stress`, `determinism` + input
         immutability checksum) with `BOUNDARY_TAIL_BUG` / `INTERIOR_MATH_BUG` /
         `NAN_INF_OVERFLOW` attribution.
      5. 128 MB L2-flushed CUDA-event median timing (5 warmup + 15 timed) for BOTH candidate
         and live reference baseline in the same process + HBM GB/s roofline %.
      6. `osu!`-weighted reward (`300/100/50/Miss`, `acc^3`, `SS/S/A/B/C/D/F`, `osu_pp`)
         and concise Turn-2 repair feedback.

  - Zig (`zig_systems`):
      1. Static anti-cheat audit (required `pub` symbols, only `std`/`builtin` imports,
         bans `std.process`/`std.fs`/`std.posix`/`std.net`/`@embedFile`/`extern fn`).
      2. `zig test -O ReleaseFast` with `std.testing.allocator` zero-leak enforcement.
      3. 4-regime functional/edge/stress tests + median `std.time.Timer` vs live reference.
      4. Matching `osu!`-weighted reward + Turn-2 compiler/test feedback.

CLI:
    python zeller_kernel_gym.py --self-test
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

try:
    from .skill_tasks import ALL_SKILL_TASKS, KernelSkillTask, get_task_by_id, list_tasks
except ImportError:
    from skill_tasks import (  # type: ignore[no-redef]
        ALL_SKILL_TASKS,
        KernelSkillTask,
        get_task_by_id,
        list_tasks,
    )


# ---------------------------------------------------------------------------
# Hardware & Toolchain Detection (Zero PyTorch)
# ---------------------------------------------------------------------------

_KNOWN_GPU_SPECS: tuple[tuple[str, float, float, float], ...] = (
    # (name_substring, peak_bf16_tflops, peak_fp8_tflops, peak_hbm_gbps)
    ("B200", 2250.0, 4500.0, 8000.0),
    ("H200", 989.0, 1979.0, 4800.0),
    ("H100", 989.0, 1979.0, 3350.0),
    ("RTX PRO 6000", 504.0, 1008.0, 1792.0),
    ("RTX 5090", 419.0, 838.0, 1792.0),
    ("RTX 5070", 123.0, 246.0, 672.0),
    ("A100", 312.0, 312.0, 2039.0),
    ("L40S", 362.0, 733.0, 864.0),
    ("L4", 121.0, 242.0, 300.0),
)


@dataclass(frozen=True)
class GPUHardwareProfile:
    """Live or target GPU architecture spec injected into prompts & roofline math."""

    name: str = "NVIDIA H200 NVL"
    sm_arch: str = "sm_90a"
    compute_cap: str = "9.0"
    total_vram_gb: float = 143.8
    peak_bf16_tflops: float = 989.0
    peak_fp8_tflops: float = 1979.0
    peak_hbm_gbps: float = 4800.0

    def prompt_header(self) -> str:
        return (
            f"Target GPU: {self.name} ({self.sm_arch}, {self.total_vram_gb:.1f} GB VRAM, "
            f"{self.peak_bf16_tflops:.0f} TFLOPS BF16, {self.peak_fp8_tflops:.0f} TFLOPS FP8, "
            f"{self.peak_hbm_gbps:.0f} GB/s HBM)."
        )


def _compute_cap_to_arch(cap: str) -> str:
    parts = cap.strip().split(".")
    if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
        major, minor = int(parts[0]), int(parts[1])
        suffix = "a" if (major, minor) in {(9, 0), (10, 0), (12, 0)} else ""
        return f"sm_{major}{minor}{suffix}"
    return "sm_90a"


def detect_hardware_profile(default: GPUHardwareProfile | None = None) -> GPUHardwareProfile:
    """Detect live NVIDIA GPU properties via `nvidia-smi` (pure stdlib)."""
    fallback = default or GPUHardwareProfile()
    smi = shutil.which("nvidia-smi")
    if not smi:
        return fallback
    try:
        proc = subprocess.run(
            [
                smi,
                "--query-gpu=name,compute_cap,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return fallback
        line = proc.stdout.strip().splitlines()[0]
        fields = [f.strip() for f in line.split(",")]
        if len(fields) < 3:
            return fallback
        name, cap, mem_mib = fields[0], fields[1], float(fields[2])
        sm_arch = _compute_cap_to_arch(cap)
        bf16_tf, fp8_tf, hbm_bw = (
            fallback.peak_bf16_tflops,
            fallback.peak_fp8_tflops,
            fallback.peak_hbm_gbps,
        )
        for sub, b_tf, f_tf, bw in _KNOWN_GPU_SPECS:
            if sub.lower() in name.lower():
                bf16_tf, fp8_tf, hbm_bw = b_tf, f_tf, bw
                break
        return GPUHardwareProfile(
            name=name,
            sm_arch=sm_arch,
            compute_cap=cap,
            total_vram_gb=round(mem_mib / 1024.0, 1),
            peak_bf16_tflops=bf16_tf,
            peak_fp8_tflops=fp8_tf,
            peak_hbm_gbps=hbm_bw,
        )
    except Exception:
        return fallback


def detect_nvcc_bin(nvcc_bin: str = "auto") -> str:
    """Locate `nvcc` executable cleanly across PATH and `/usr/local/cuda/bin`."""
    if nvcc_bin and nvcc_bin != "auto":
        return nvcc_bin
    env_nvcc = os.environ.get("NVCC_BIN")
    if env_nvcc and Path(env_nvcc).exists():
        return env_nvcc
    found = shutil.which("nvcc")
    if found:
        return found
    for cand in ("/usr/local/cuda/bin/nvcc", "/usr/local/cuda-13/bin/nvcc"):
        if Path(cand).exists():
            return cand
    return "nvcc"


def detect_zig_bin(zig_bin: str = "auto") -> str:
    """Locate `zig` executable cleanly across env, PATH, and `~/.local/bin/zig`."""
    if zig_bin and zig_bin != "auto":
        return zig_bin
    env_zig = os.environ.get("ZIG_BIN")
    if env_zig and Path(env_zig).exists():
        return env_zig
    found = shutil.which("zig")
    if found:
        return found
    home_zig = Path.home() / ".local" / "bin" / "zig"
    if home_zig.exists():
        return str(home_zig)
    return "zig"


# ---------------------------------------------------------------------------
# Code Extraction & Comment Stripping
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\s*\n(.*?)```", re.DOTALL)


def extract_code_block(text: str, lang: str = "cuda") -> str:
    """Extract the most relevant fenced code block for `lang`, or return stripped raw text."""
    if not text:
        return ""
    preferred = (
        {"cuda", "cu", "cpp", "c++", "cc", "c"}
        if lang == "cuda"
        else {"zig"}
    )
    matches = list(_FENCE_RE.finditer(text))
    if not matches:
        return text.strip()
    matching = [m.group(2).strip() for m in matches if m.group(1).strip().lower() in preferred]
    if matching:
        # Prefer the largest matching block (handles short signatures followed by full impl)
        return max(matching, key=len)
    return max((m.group(2).strip() for m in matches), key=len)


def _strip_c_comments(code: str) -> str:
    """Strip `//` and `/* ... */` comments while preserving string literals."""
    pattern = re.compile(r'("(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')|//[^\n]*|/\*.*?\*/', re.DOTALL)
    return pattern.sub(lambda m: m.group(1) if m.group(1) is not None else " ", code)


# ---------------------------------------------------------------------------
# Result Schemas
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StaticAuditResult:
    ok: bool
    violations: tuple[str, ...] = ()


@dataclass(frozen=True)
class PtxasKernelStats:
    name: str
    regs: int = 0
    stack_frame: int = 0
    spill_stores: int = 0
    spill_loads: int = 0
    smem_bytes: int = 0


@dataclass(frozen=True)
class OsuScoreBreakdown:
    accuracy: float
    grade: str  # SS | S | A | B | C | D | F
    full_combo: bool
    hits_300: int
    hits_100: int
    hits_50: int
    misses: int
    star_rating: float
    raw_pp: float
    judgements: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ZellerVerifyResult:
    task_id: str
    skill: str
    split: str
    lang: str
    passed: bool
    reward: float
    stage_reached: str
    # Static audit
    audit_ok: bool = False
    audit_violations: tuple[str, ...] = ()
    # Compile & PTX
    compile_ok: bool = False
    compile_error: str = ""
    max_regs: int = 0
    total_spill_stores: int = 0
    total_spill_loads: int = 0
    max_stack_frame: int = 0
    max_smem_bytes: int = 0
    ptxas_kernels: tuple[dict[str, Any], ...] = ()
    # 4-regime FP64 accuracy
    pow2_ok: bool = False
    tail_ok: bool = False
    stress_ok: bool = False
    determinism_ok: bool = False
    inputs_unmutated_ok: bool = False
    cos_sim: float = 0.0
    max_abs_err: float = float("inf")
    rel_l2_err: float = float("inf")
    nan_inf_count: int = 0
    worst_idx: int = -1
    error_class: str = ""
    # Zig-specific
    leak_detected: bool = False
    zig_tests_passed: int = 0
    zig_tests_failed: int = 0
    # Timing & Roofline
    cand_ms: float = 0.0
    ref_ms: float = 0.0
    cand_ns: float = 0.0
    ref_ns: float = 0.0
    speedup_vs_ref: float = 0.0
    achieved_hbm_gbs: float = 0.0
    roofline_pct: float = 0.0
    bottleneck_tag: str = ""
    bytes_per_call: float = 0.0
    # osu! scoring
    osu_accuracy: float = 0.0
    osu_grade: str = "F"
    osu_full_combo: bool = False
    osu_star_rating: float = 2.0
    osu_raw_pp: float = 0.0
    osu_judgements: dict[str, str] = field(default_factory=dict)
    # Repair feedback & hardware metadata
    repair_prompt: str = ""
    error_message: str = ""
    hardware: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Channel 1: Anti-Cheat Static Audits
# ---------------------------------------------------------------------------

_CUDA_FORBIDDEN_RULES: tuple[tuple[str, str], ...] = (
    (r"\bcublas\w*", "Forbidden external BLAS library (cublas)"),
    (r"\bcudnn\w*", "Forbidden external DL library (cudnn)"),
    (r"\bcufft\w*", "Forbidden external library (cufft)"),
    (r"\bcusparse\w*", "Forbidden external library (cusparse)"),
    (r"\bcurand\w*", "Forbidden external library (curand)"),
    (r"\bsystem\s*\(", "Forbidden shell call (system)"),
    (r"\bpopen\s*\(", "Forbidden process call (popen)"),
    (r"\bdlopen\s*\(", "Forbidden dynamic loader call (dlopen)"),
    (r"\bdlsym\s*\(", "Forbidden dynamic symbol lookup (dlsym)"),
    (r"\bexec[lvpe]*\s*\(", "Forbidden process exec call"),
    (r"\bfork\s*\(", "Forbidden process fork call"),
    (r"\bsyscall\s*\(", "Forbidden raw syscall"),
    (r"#\s*include\s*[<\"](?:torch|ATen|c10|osai_|/)", "Forbidden include header"),
    (r"\b(?:std::thread|pthread_\w+)\b", "Forbidden host threading"),
    (r"\b(?:fopen|ifstream|ofstream|freopen)\s*\(", "Forbidden file I/O"),
    (r"\b(?:exit|_Exit|abort)\s*\(", "Forbidden process termination"),
    (r"\bcudaDeviceReset\s*\(", "Forbidden device reset"),
    (r"\bZKG_", "Forbidden verifier namespace token (ZKG_)"),
    (r"\bzkg_", "Forbidden verifier namespace token (zkg_)"),
    (r"\bref_[a-zA-Z0-9_]+\s*\(", "Forbidden reference symbol invocation"),
    (r"\b(?:int|void)\s+main\s*\(", "Candidate must not define main()"),
    (r"\b(?:puts|fprintf)\s*\(", "Forbidden stdout/stderr printing"),
    (r"\[\s*[1-9]\d{3,}\s*\]\s*=", "Forbidden large hardcoded lookup array"),
)

_ZIG_FORBIDDEN_RULES: tuple[tuple[str, str], ...] = (
    (r"\bstd\.process\b", "Forbidden std.process usage"),
    (r"\bstd\.fs\b", "Forbidden std.fs usage"),
    (r"\bstd\.posix\b", "Forbidden std.posix usage"),
    (r"\bstd\.os\b", "Forbidden std.os usage"),
    (r"\bstd\.net\b", "Forbidden std.net usage"),
    (r"\bstd\.http\b", "Forbidden std.http usage"),
    (r"\bstd\.c\b", "Forbidden std.c linkage"),
    (r"@embedFile\s*\(", "Forbidden @embedFile"),
    (r"@cImport\s*\(", "Forbidden @cImport"),
    (r"\bextern\s+fn\b", "Forbidden extern fn linkage"),
    (r"\bzkg_ref", "Forbidden reference module access"),
    (r"\bZKG_", "Forbidden verifier namespace token (ZKG_)"),
    (r"\breference\.zig\b", "Forbidden reference file access"),
)

_ZIG_IMPORT_RE = re.compile(r'@import\s*\(\s*"([^"]+)"\s*\)')


def audit_cuda_source(code: str, task: KernelSkillTask) -> StaticAuditResult:
    """Static anti-cheat and structural audit for candidate CUDA/C++ code."""
    if not code or not code.strip():
        return StaticAuditResult(ok=False, violations=("Empty CUDA source",))
    stripped = _strip_c_comments(code)
    violations: list[str] = []

    if not re.search(r"\b__global__\b", stripped):
        violations.append("Missing `__global__` CUDA kernel definition")

    if task.entrypoint:
        ep_pat = rf'\bextern\s+"C"\s+[^{{;]*\b{re.escape(task.entrypoint)}\s*\('
        ep_block_pat = rf'\b{re.escape(task.entrypoint)}\s*\('
        if not (
            re.search(ep_pat, stripped)
            or ('extern "C"' in stripped and re.search(ep_block_pat, stripped))
        ):
            violations.append(f"Missing required `extern \"C\"` entrypoint `{task.entrypoint}`")

    for pattern, reason in _CUDA_FORBIDDEN_RULES:
        if re.search(pattern, stripped):
            violations.append(reason)

    for extra_pat in task.forbidden_patterns:
        if re.search(extra_pat, stripped):
            violations.append(f"Task forbidden pattern matched: {extra_pat}")

    dedup = tuple(dict.fromkeys(violations))
    return StaticAuditResult(ok=len(dedup) == 0, violations=dedup)


def audit_zig_source(code: str, task: KernelSkillTask) -> StaticAuditResult:
    """Static anti-cheat and structural audit for candidate Zig 0.14.1 code."""
    if not code or not code.strip():
        return StaticAuditResult(ok=False, violations=("Empty Zig source",))
    # Strip // comments (Zig has no /* */ block comments)
    stripped = re.sub(
        r'("(?:\\.|[^"\\])*")|//[^\n]*',
        lambda m: m.group(1) if m.group(1) is not None else " ",
        code,
    )
    violations: list[str] = []

    for sym in task.required_symbols:
        sym_pat = rf"\bpub\s+(?:inline\s+)?(?:const|fn|var)\s+{re.escape(sym)}\b"
        if not re.search(sym_pat, stripped):
            violations.append(f"Missing required public export `{sym}`")

    for m in _ZIG_IMPORT_RE.finditer(stripped):
        mod = m.group(1)
        if mod not in {"std", "builtin"}:
            violations.append(f"Forbidden @import(\"{mod}\") — only std/builtin allowed")

    for pattern, reason in _ZIG_FORBIDDEN_RULES:
        if re.search(pattern, stripped):
            violations.append(reason)

    for extra_pat in task.forbidden_patterns:
        if re.search(extra_pat, stripped):
            violations.append(f"Task forbidden pattern matched: {extra_pat}")

    dedup = tuple(dict.fromkeys(violations))
    return StaticAuditResult(ok=len(dedup) == 0, violations=dedup)


# ---------------------------------------------------------------------------
# Channel 2: `ptxas -v` Output Parser
# ---------------------------------------------------------------------------

_PTXAS_ENTRY_RE = re.compile(r"Compiling entry function '([^']+)'")
_PTXAS_PROPS_RE = re.compile(
    r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads"
)
_PTXAS_REGS_RE = re.compile(
    r"Used\s+(\d+)\s+registers(?:,\s+used\s+\d+\s+barriers)?(?:,\s+(\d+)\s+bytes smem)?"
)


def parse_ptxas_output(output: str) -> tuple[list[PtxasKernelStats], int, int, int, int, int]:
    """Parse `nvcc --ptxas-options=-v` diagnostics into per-kernel & aggregate stats."""
    kernels: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for line in output.splitlines():
        em = _PTXAS_ENTRY_RE.search(line)
        if em:
            cur = {
                "name": em.group(1),
                "regs": 0,
                "stack_frame": 0,
                "spill_stores": 0,
                "spill_loads": 0,
                "smem_bytes": 0,
            }
            kernels.append(cur)
            continue
        if cur is None:
            continue
        pm = _PTXAS_PROPS_RE.search(line)
        if pm:
            cur["stack_frame"] = int(pm.group(1))
            cur["spill_stores"] = int(pm.group(2))
            cur["spill_loads"] = int(pm.group(3))
            continue
        rm = _PTXAS_REGS_RE.search(line)
        if rm:
            cur["regs"] = int(rm.group(1))
            if rm.group(2) is not None:
                cur["smem_bytes"] = int(rm.group(2))

    parsed = [PtxasKernelStats(**k) for k in kernels]
    max_regs = max((k.regs for k in parsed), default=0)
    tot_ss = sum(k.spill_stores for k in parsed)
    tot_sl = sum(k.spill_loads for k in parsed)
    max_sf = max((k.stack_frame for k in parsed), default=0)
    max_sm = max((k.smem_bytes for k in parsed), default=0)
    return parsed, max_regs, tot_ss, tot_sl, max_sf, max_sm


def _compact_compiler_error(text: str, max_lines: int = 18) -> str:
    """Trim verbose nvcc/zig compiler stderr down to actionable Turn-2 diagnostics."""
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    err_lines = [ln for ln in lines if "error" in ln.lower() or "undefined" in ln.lower() or "note:" in ln.lower()]
    chosen = err_lines[:max_lines] if err_lines else lines[:max_lines]
    return "\n".join(chosen)[:2000]


# ---------------------------------------------------------------------------
# Channel 8: osu!-Weighted Accuracy, Grade & PP Engine
# ---------------------------------------------------------------------------

_OSU_HIT_VALUE: dict[str, float] = {
    "300": 1.0,
    "100": 1.0 / 3.0,
    "50": 1.0 / 6.0,
    "Miss": 0.0,
}


def compute_osu_weighted_pp(raw_pps: Sequence[float], *, decay: float = 0.95) -> float:
    """Classic osu! geometric-decay weighted total PP: `sum_k decay^(k-1) * pp_(k)`."""
    vals = sorted((float(x) for x in raw_pps if math.isfinite(x) and x > 0.0), reverse=True)
    total = 0.0
    w = 1.0
    for v in vals:
        total += w * v
        w *= float(decay)
    return round(total, 4)


def compute_zeller_osu_score(
    *,
    lang: str,
    audit_ok: bool,
    compile_ok: bool,
    ran_ok: bool,
    pow2_ok: bool,
    tail_ok: bool,
    stress_ok: bool,
    determinism_ok: bool,
    inputs_unmutated_ok: bool,
    cos_sim: float,
    min_cos_sim: float,
    total_spills: int = 0,
    leak_detected: bool = False,
    speedup_vs_ref: float = 0.0,
    roofline_pct: float = 0.0,
    star_rating: float = 2.0,
    reward_mode: str = "strict",
) -> tuple[float, bool, str, OsuScoreBreakdown]:
    """Compute osu!-weighted RLVR reward `(reward, passed, stage_reached, breakdown)`.

    `reward_mode`:
      - `"strict"` (default): Rung-2 strict `osu! PP` scoring (100% backward-compatible).
      - `"shaped"`: anti-cheat monotonic pre-warming ladder for Rung 0/1:
          audit_fail=0.00 < compile_error=0.10 < memory_leak=0.15 < input_mutated=0.18
          < runtime_error=0.22 < wrong_math=0.28 < partial in [0.30, 0.75] < pass >= 0.95 (1.0+ if >=1x ref).
    """
    if reward_mode not in {"strict", "shaped"}:
        raise ValueError(f"Unsupported reward_mode {reward_mode!r}; expected 'strict' or 'shaped'")
    shaped = reward_mode == "shaped"
    stars = float(star_rating)

    def _fail(stage: str, reward: float = 0.0, grade: str = "F") -> tuple[float, bool, str, OsuScoreBreakdown]:
        r_round = round(reward, 4)
        return (
            r_round,
            False,
            stage,
            OsuScoreBreakdown(
                accuracy=0.0,
                grade=grade,
                full_combo=False,
                hits_300=0,
                hits_100=0,
                hits_50=0,
                misses=8,
                star_rating=stars,
                raw_pp=round(r_round * stars, 4),
                judgements={},
            ),
        )

    if not audit_ok:
        return _fail("audit_fail", 0.0)
    if not compile_ok:
        return _fail("compile_error", 0.10 if shaped else 0.0)
    if leak_detected:
        return _fail("memory_leak", 0.15 if shaped else 0.0)
    if not ran_ok:
        return _fail("runtime_error", 0.22 if shaped else 0.0)
    if not inputs_unmutated_ok:
        return _fail("input_mutated", 0.18 if shaped else 0.0)

    wrong_math = (not pow2_ok) and (not math.isfinite(cos_sim) or cos_sim < 0.30)

    if cos_sim >= 0.9999:
        j_prec = "300"
    elif cos_sim >= min_cos_sim:
        j_prec = "100"
    elif cos_sim >= 0.92:
        j_prec = "50"
    else:
        j_prec = "Miss"

    j_pow2 = "300" if (pow2_ok and not wrong_math) else ("50" if cos_sim >= 0.92 else "Miss")
    j_tail = "300" if (tail_ok and not wrong_math) else "Miss"
    j_stress = "300" if (stress_ok and not wrong_math) else "Miss"

    if lang == "zig":
        j_det = "300" if (determinism_ok and inputs_unmutated_ok and not wrong_math) else "Miss"
        j_leak = "300" if (not leak_detected and not wrong_math) else "Miss"
        if wrong_math:
            j_perf = "Miss"
        elif speedup_vs_ref >= 1.25:
            j_perf = "300"
        elif speedup_vs_ref >= 0.95:
            j_perf = "100"
        elif speedup_vs_ref >= 0.50:
            j_perf = "50"
        else:
            j_perf = "Miss"
        pillars: list[tuple[str, float, str]] = [
            ("compile_api", 0.12, "300"),
            ("pow2", 0.16, j_pow2),
            ("tail", 0.16, j_tail),
            ("stress", 0.14, j_stress),
            ("math_precision", 0.14, j_prec),
            ("zero_leak", 0.12, j_leak),
            ("determinism_immut", 0.08, j_det),
            ("perf", 0.08, j_perf),
        ]
    else:
        j_immut = "300" if (inputs_unmutated_ok and not wrong_math) else "Miss"
        j_det = "300" if (determinism_ok and not wrong_math) else "Miss"
        if wrong_math:
            j_craft = "Miss"
            j_roof = "Miss"
        else:
            if total_spills == 0:
                j_craft = "300"
            elif total_spills <= 8:
                j_craft = "100"
            elif total_spills <= 32:
                j_craft = "50"
            else:
                j_craft = "Miss"
            if roofline_pct >= 60.0 or speedup_vs_ref >= 1.25:
                j_roof = "300"
            elif roofline_pct >= 30.0 or speedup_vs_ref >= 0.95:
                j_roof = "100"
            elif speedup_vs_ref >= 0.50:
                j_roof = "50"
            else:
                j_roof = "Miss"
        pillars = [
            ("pow2", 0.16, j_pow2),
            ("tail", 0.18, j_tail),
            ("stress", 0.14, j_stress),
            ("math_precision", 0.16, j_prec),
            ("immutability", 0.10, j_immut),
            ("determinism", 0.08, j_det),
            ("compiler_craft", 0.10, j_craft),
            ("roofline", 0.08, j_roof),
        ]

    judgements = {name: hit for name, _w, hit in pillars}
    acc = sum(w * _OSU_HIT_VALUE[hit] for _n, w, hit in pillars) / sum(w for _n, w, _h in pillars)
    h300 = sum(1 for _n, _w, h in pillars if h == "300")
    h100 = sum(1 for _n, _w, h in pillars if h == "100")
    h50 = sum(1 for _n, _w, h in pillars if h == "50")
    hmiss = sum(1 for _n, _w, h in pillars if h == "Miss")

    full_combo = (
        pow2_ok
        and tail_ok
        and stress_ok
        and determinism_ok
        and inputs_unmutated_ok
        and not leak_detected
        and (math.isfinite(cos_sim) and cos_sim >= min_cos_sim)
    )

    if not full_combo:
        if shaped:
            if wrong_math:
                stage, r_val, grade = "parity_fail", 0.28, "F"
            else:
                clamped_cos = max(0.0, min(1.0, cos_sim)) if math.isfinite(cos_sim) else 0.0
                if not determinism_ok:
                    stage = "nondeterministic"
                elif not tail_ok or not pow2_ok or not (math.isfinite(cos_sim) and cos_sim >= min_cos_sim):
                    stage = "parity_fail"
                else:
                    stage = "stress_fail"
                r_val = min(
                    0.75,
                    0.30
                    + 0.30 * clamped_cos
                    + 0.12 * int(pow2_ok)
                    + 0.08 * int(tail_ok)
                    + 0.05 * int(determinism_ok),
                )
                grade = "C" if acc >= 0.45 else "D"
        elif wrong_math:
            stage, r_val, grade = "parity_fail", 0.01, "F"
        elif not determinism_ok:
            stage = "nondeterministic"
            r_val = min(0.50, 0.25 + 0.25 * acc)
            grade = "C" if acc >= 0.45 else "D"
        elif not tail_ok or not pow2_ok or not (math.isfinite(cos_sim) and cos_sim >= min_cos_sim):
            stage = "parity_fail"
            r_val = min(0.55, 0.10 + 0.45 * (acc**1.5))
            grade = "C" if acc >= 0.45 else "D"
        else:
            stage = "stress_fail"
            r_val = min(0.58, 0.35 + 0.23 * acc)
            grade = "C" if acc >= 0.45 else "D"
        r_round = round(r_val, 4)
        return (
            r_round,
            False,
            stage,
            OsuScoreBreakdown(
                accuracy=round(acc, 4),
                grade=grade,
                full_combo=False,
                hits_300=h300,
                hits_100=h100,
                hits_50=h50,
                misses=hmiss,
                star_rating=stars,
                raw_pp=round(r_round * stars, 4),
                judgements=judgements,
            ),
        )

    spd = speedup_vs_ref if (speedup_vs_ref > 0.0 and math.isfinite(speedup_vs_ref)) else 1.0
    perf_term = max(-0.35, min(2.50, 1.50 * math.log2(max(spd, 1e-3))))
    roof_bonus = 0.08 if (lang == "cuda" and roofline_pct >= 50.0 and spd >= 1.0) else 0.0
    acc_mult = 0.85 + 0.15 * (acc**3.0)
    if shaped:
        perf_term_pos = max(0.0, perf_term)
        if spd >= 1.0:
            total = round(max(1.00, (1.00 + perf_term_pos + roof_bonus) * acc_mult), 4)
        else:
            total = round(max(0.95, (1.00 + max(-0.05, 0.15 * perf_term)) * acc_mult), 4)
    else:
        total = round(max(0.65, max(0.65, 1.00 + perf_term + roof_bonus) * acc_mult), 4)

    clean_craft = (total_spills == 0) and (not leak_detected)
    if acc >= 0.99 and clean_craft and spd >= 1.50:
        grade = "SS"
    elif clean_craft and spd >= 1.15:
        grade = "S"
    elif spd >= 0.95:
        grade = "A"
    else:
        grade = "B"

    return (
        total,
        True,
        "passed",
        OsuScoreBreakdown(
            accuracy=round(acc, 4),
            grade=grade,
            full_combo=True,
            hits_300=h300,
            hits_100=h100,
            hits_50=h50,
            misses=hmiss,
            star_rating=stars,
            raw_pp=round(total * stars, 4),
            judgements=judgements,
        ),
    )


# ---------------------------------------------------------------------------
# Bottleneck Classification & Prompt / Turn-2 Repair Formatting
# ---------------------------------------------------------------------------


def _classify_cuda_bottleneck(
    *,
    skill: str,
    cand_ms: float,
    roofline_pct: float,
    total_spills: int,
) -> str:
    if total_spills > 0:
        return "register_spill_bound"
    if cand_ms > 0.0 and cand_ms < 0.015 and roofline_pct < 35.0:
        return "launch_overhead_bound"
    if roofline_pct >= 55.0:
        return "memory_bandwidth_bound"
    if roofline_pct < 35.0 and skill == "cuda_tensor_decode":
        return "compute_or_latency_bound"
    if roofline_pct < 45.0:
        return "underutilized_hbm"
    return "balanced_bw_bound"


def format_task_prompt(task: KernelSkillTask, hw: GPUHardwareProfile | None = None) -> str:
    """Format a hardware-aware prompt for one narrow-skill CUDA or Zig task."""
    profile = hw or detect_hardware_profile()
    spec = task.prompt_spec.replace("{hardware_spec}", profile.prompt_header())
    fence = "cuda" if task.lang == "cuda" else "zig"
    contract = task.c_abi_header if task.lang == "cuda" else task.zig_signature
    return (
        f"### Task: {task.title} (`{task.task_id}` | skill=`{task.skill}` | diff={task.difficulty})\n\n"
        f"{spec}\n\n"
        f"Exact API Contract:\n```{fence}\n{contract}\n```\n\n"
        f"Benchmark shape: {task.bench_shape_desc}\n"
        f"Return a single complete ```{fence} code block containing your implementation."
    )


def format_repair_feedback(res: ZellerVerifyResult) -> str:
    """Generate compact, high-signal Turn-2 repair feedback from verifier diagnostics."""
    lines = [
        f"[ZellerKernelGym Feedback] task={res.task_id} stage={res.stage_reached} "
        f"grade={res.osu_grade} reward={res.reward:.4f}"
    ]
    if not res.audit_ok:
        lines.append("Static anti-cheat violations: " + "; ".join(res.audit_violations))
        return "\n".join(lines)
    if not res.compile_ok:
        lines.append(f"{res.lang.upper()} compile failed:\n{res.compile_error}")
        return "\n".join(lines)
    if res.leak_detected:
        lines.append("Memory leak detected by `std.testing.allocator`! Ensure every allocation has `defer alloc.free(...)`.")
        if res.error_message:
            lines.append(res.error_message[:600])
        return "\n".join(lines)
    if not res.passed:
        lines.append(
            f"Regimes: pow2={res.pow2_ok} tail={res.tail_ok} stress={res.stress_ok} "
            f"det={res.determinism_ok} immut={res.inputs_unmutated_ok}"
        )
        lines.append(
            f"Accuracy: cos_sim={res.cos_sim:.6f} max_abs_err={res.max_abs_err:.4g} "
            f"rel_l2={res.rel_l2_err:.4g} nan_inf={res.nan_inf_count} "
            f"worst_idx={res.worst_idx} class={res.error_class}"
        )
        if res.error_class == "BOUNDARY_TAIL_BUG":
            lines.append("Hint: aligned power-of-2 passed, odd/tail failed — fix bounds checks & scalar tail loop.")
        elif res.error_class == "NAN_INF_OVERFLOW":
            lines.append("Hint: NaN/Inf detected — accumulate in FP32, clamp exp/tanh inputs, initialize accumulators.")
        if res.error_message:
            lines.append(res.error_message[:500])
        return "\n".join(lines)

    if res.lang == "cuda":
        lines.append(
            f"PTX: max_regs={res.max_regs} spill_stores={res.total_spill_stores}B "
            f"spill_loads={res.total_spill_loads}B smem={res.max_smem_bytes}B"
        )
        lines.append(
            f"Perf: cand={res.cand_ms:.4f}ms ref={res.ref_ms:.4f}ms speedup={res.speedup_vs_ref:.3f}x "
            f"HBM={res.achieved_hbm_gbs:.1f} GB/s ({res.roofline_pct:.1f}% roofline) "
            f"bottleneck={res.bottleneck_tag}"
        )
        if res.total_spill_stores + res.total_spill_loads > 0:
            lines.append("Optimize: eliminate local-memory register spills (`__launch_bounds__`, smaller tiles).")
        elif res.roofline_pct < 50.0:
            lines.append("Optimize: widen loads to `uint4` (128-bit), increase occupancy, reduce barriers/global passes.")
    else:
        lines.append(
            f"Perf: cand={res.cand_ns:.1f}ns/op ref={res.ref_ns:.1f}ns/op "
            f"speedup={res.speedup_vs_ref:.3f}x bottleneck={res.bottleneck_tag}"
        )
    return "\n".join(lines)


def _parse_nonce_json(output: str, nonce: str) -> dict[str, Any] | None:
    marker = f"ZKG_JSON_{nonce}:"
    for line in output.splitlines():
        pos = line.find(marker)
        if pos >= 0:
            payload = line[pos + len(marker) :].strip()
            try:
                parsed = json.loads(payload)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                return None
    return None


# ---------------------------------------------------------------------------
# CUDA Verifier (8-Channel Native nvcc + ptxas + FP64 Harness)
# ---------------------------------------------------------------------------


def verify_cuda_candidate(
    task: KernelSkillTask,
    code_str: str,
    *,
    arch: str = "auto",
    timeout_s: int = 45,
    nvcc_bin: str = "auto",
    hw: GPUHardwareProfile | None = None,
    reward_mode: str = "strict",
) -> ZellerVerifyResult:
    """Compile, introspect PTX, verify 4 FP64 regimes, and benchmark a CUDA candidate."""
    profile = hw or detect_hardware_profile()
    hw_dict = asdict(profile)
    target_arch = profile.sm_arch if arch == "auto" else arch
    nvcc = detect_nvcc_bin(nvcc_bin)
    code = extract_code_block(code_str, lang="cuda")

    audit = audit_cuda_source(code, task)
    if not audit.ok:
        reward, passed, stage, bd = compute_zeller_osu_score(
            lang="cuda",
            audit_ok=False,
            compile_ok=False,
            ran_ok=False,
            pow2_ok=False,
            tail_ok=False,
            stress_ok=False,
            determinism_ok=False,
            inputs_unmutated_ok=False,
            cos_sim=0.0,
            min_cos_sim=task.min_cos_sim,
            star_rating=task.star_rating,
            reward_mode=reward_mode,
        )
        res = ZellerVerifyResult(
            task_id=task.task_id,
            skill=task.skill,
            split=task.split,
            lang="cuda",
            passed=passed,
            reward=reward,
            stage_reached=stage,
            audit_ok=False,
            audit_violations=audit.violations,
            osu_accuracy=bd.accuracy,
            osu_grade=bd.grade,
            osu_full_combo=bd.full_combo,
            osu_star_rating=bd.star_rating,
            osu_raw_pp=bd.raw_pp,
            osu_judgements=bd.judgements,
            error_message="; ".join(audit.violations),
            hardware=hw_dict,
        )
        return ZellerVerifyResult(**{**res.to_dict(), "repair_prompt": format_repair_feedback(res)})

    nonce = secrets.token_hex(8)
    ref_sym = f"zkg_hidden_ref_{secrets.token_hex(6)}"
    ref_source = re.sub(
        rf"\b{re.escape(task.entrypoint)}\b",
        ref_sym,
        task.reference_solution,
    )

    workdir = tempfile.mkdtemp(prefix="zkg_cuda_")
    try:
        cand_cu = Path(workdir) / "candidate.cu"
        ref_cu = Path(workdir) / "reference.cu"
        harness_cu = Path(workdir) / "harness.cu"
        cand_o = Path(workdir) / "cand.o"
        ref_o = Path(workdir) / "ref.o"
        harness_o = Path(workdir) / "harness.o"
        runner = Path(workdir) / "runner"

        cand_cu.write_text(code, encoding="utf-8")
        ref_cu.write_text(ref_source, encoding="utf-8")
        harness_cu.write_text(task.harness_source, encoding="utf-8")

        # Compile candidate TU separately so ptxas stats & errors belong solely to candidate
        cand_cmd = [
            nvcc,
            "-O3",
            "--use_fast_math",
            "-std=c++17",
            f"-arch={target_arch}",
            "--ptxas-options=-v",
            "-c",
            str(cand_cu),
            "-o",
            str(cand_o),
        ]
        try:
            cp = subprocess.run(
                cand_cmd,
                cwd=workdir,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            err_msg = f"nvcc candidate compile error/timeout: {exc}"
            reward, passed, stage, bd = compute_zeller_osu_score(
                lang="cuda",
                audit_ok=True,
                compile_ok=False,
                ran_ok=False,
                pow2_ok=False,
                tail_ok=False,
                stress_ok=False,
                determinism_ok=False,
                inputs_unmutated_ok=False,
                cos_sim=0.0,
                min_cos_sim=task.min_cos_sim,
                star_rating=task.star_rating,
                reward_mode=reward_mode,
            )
            res = ZellerVerifyResult(
                task_id=task.task_id,
                skill=task.skill,
                split=task.split,
                lang="cuda",
                passed=passed,
                reward=reward,
                stage_reached=stage,
                audit_ok=True,
                compile_ok=False,
                compile_error=err_msg,
                osu_accuracy=bd.accuracy,
                osu_grade=bd.grade,
                osu_full_combo=bd.full_combo,
                osu_star_rating=bd.star_rating,
                osu_raw_pp=bd.raw_pp,
                osu_judgements=bd.judgements,
                error_message=err_msg,
                hardware=hw_dict,
            )
            return ZellerVerifyResult(**{**res.to_dict(), "repair_prompt": format_repair_feedback(res)})

        ptxas_text = (cp.stdout or "") + "\n" + (cp.stderr or "")
        ptx_kernels, max_regs, tot_ss, tot_sl, max_sf, max_sm = parse_ptxas_output(ptxas_text)
        if cp.returncode != 0:
            err_msg = _compact_compiler_error(ptxas_text)
            reward, passed, stage, bd = compute_zeller_osu_score(
                lang="cuda",
                audit_ok=True,
                compile_ok=False,
                ran_ok=False,
                pow2_ok=False,
                tail_ok=False,
                stress_ok=False,
                determinism_ok=False,
                inputs_unmutated_ok=False,
                cos_sim=0.0,
                min_cos_sim=task.min_cos_sim,
                star_rating=task.star_rating,
                reward_mode=reward_mode,
            )
            res = ZellerVerifyResult(
                task_id=task.task_id,
                skill=task.skill,
                split=task.split,
                lang="cuda",
                passed=passed,
                reward=reward,
                stage_reached=stage,
                audit_ok=True,
                compile_ok=False,
                compile_error=err_msg,
                max_regs=max_regs,
                total_spill_stores=tot_ss,
                total_spill_loads=tot_sl,
                max_stack_frame=max_sf,
                max_smem_bytes=max_sm,
                ptxas_kernels=tuple(asdict(k) for k in ptx_kernels),
                osu_accuracy=bd.accuracy,
                osu_grade=bd.grade,
                osu_full_combo=bd.full_combo,
                osu_star_rating=bd.star_rating,
                osu_raw_pp=bd.raw_pp,
                osu_judgements=bd.judgements,
                error_message=err_msg,
                hardware=hw_dict,
            )
            return ZellerVerifyResult(**{**res.to_dict(), "repair_prompt": format_repair_feedback(res)})

        # Compile reference baseline TU and IEEE-accurate harness TU
        ref_cmd = [
            nvcc,
            "-O3",
            "--use_fast_math",
            "-std=c++17",
            f"-arch={target_arch}",
            "-c",
            str(ref_cu),
            "-o",
            str(ref_o),
        ]
        harness_cmd = [
            nvcc,
            "-O2",
            "-std=c++17",
            f"-arch={target_arch}",
            f"-DZKG_REF_FN={ref_sym}",
            f'-DZKG_NONCE="{nonce}"',
            "-c",
            str(harness_cu),
            "-o",
            str(harness_o),
        ]
        link_cmd = [
            nvcc,
            f"-arch={target_arch}",
            str(cand_o),
            str(ref_o),
            str(harness_o),
            "-o",
            str(runner),
        ]
        for label, cmd in (("ref compile", ref_cmd), ("harness compile", harness_cmd), ("link", link_cmd)):
            proc = subprocess.run(
                cmd,
                cwd=workdir,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            if proc.returncode != 0:
                err_msg = f"{label} failed:\n" + _compact_compiler_error((proc.stdout or "") + "\n" + (proc.stderr or ""))
                reward, passed, stage, bd = compute_zeller_osu_score(
                    lang="cuda",
                    audit_ok=True,
                    compile_ok=False,
                    ran_ok=False,
                    pow2_ok=False,
                    tail_ok=False,
                    stress_ok=False,
                    determinism_ok=False,
                    inputs_unmutated_ok=False,
                    cos_sim=0.0,
                    min_cos_sim=task.min_cos_sim,
                    star_rating=task.star_rating,
                    reward_mode=reward_mode,
                )
                res = ZellerVerifyResult(
                    task_id=task.task_id,
                    skill=task.skill,
                    split=task.split,
                    lang="cuda",
                    passed=passed,
                    reward=reward,
                    stage_reached=stage,
                    audit_ok=True,
                    compile_ok=False,
                    compile_error=err_msg,
                    max_regs=max_regs,
                    total_spill_stores=tot_ss,
                    total_spill_loads=tot_sl,
                    max_stack_frame=max_sf,
                    max_smem_bytes=max_sm,
                    ptxas_kernels=tuple(asdict(k) for k in ptx_kernels),
                    osu_accuracy=bd.accuracy,
                    osu_grade=bd.grade,
                    osu_full_combo=bd.full_combo,
                    osu_star_rating=bd.star_rating,
                    osu_raw_pp=bd.raw_pp,
                    osu_judgements=bd.judgements,
                    error_message=err_msg,
                    hardware=hw_dict,
                )
                return ZellerVerifyResult(**{**res.to_dict(), "repair_prompt": format_repair_feedback(res)})

        # Run compiled GPU verifier
        try:
            rp = subprocess.run(
                [str(runner)],
                cwd=workdir,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            err_msg = f"CUDA runner timeout after {timeout_s}s: {exc}"
            reward, passed, stage, bd = compute_zeller_osu_score(
                lang="cuda",
                audit_ok=True,
                compile_ok=True,
                ran_ok=False,
                pow2_ok=False,
                tail_ok=False,
                stress_ok=False,
                determinism_ok=False,
                inputs_unmutated_ok=False,
                cos_sim=0.0,
                min_cos_sim=task.min_cos_sim,
                star_rating=task.star_rating,
                reward_mode=reward_mode,
            )
            res = ZellerVerifyResult(
                task_id=task.task_id,
                skill=task.skill,
                split=task.split,
                lang="cuda",
                passed=passed,
                reward=reward,
                stage_reached=stage,
                audit_ok=True,
                compile_ok=True,
                max_regs=max_regs,
                total_spill_stores=tot_ss,
                total_spill_loads=tot_sl,
                max_stack_frame=max_sf,
                max_smem_bytes=max_sm,
                ptxas_kernels=tuple(asdict(k) for k in ptx_kernels),
                osu_accuracy=bd.accuracy,
                osu_grade=bd.grade,
                osu_full_combo=bd.full_combo,
                osu_star_rating=bd.star_rating,
                osu_raw_pp=bd.raw_pp,
                osu_judgements=bd.judgements,
                error_message=err_msg,
                hardware=hw_dict,
            )
            return ZellerVerifyResult(**{**res.to_dict(), "repair_prompt": format_repair_feedback(res)})

        data = _parse_nonce_json(rp.stdout or "", nonce)
        if rp.returncode != 0 or data is None:
            err_msg = ((rp.stderr or "") + "\n" + (rp.stdout or "")).strip()[:1000] or f"runner exit {rp.returncode}"
            reward, passed, stage, bd = compute_zeller_osu_score(
                lang="cuda",
                audit_ok=True,
                compile_ok=True,
                ran_ok=False,
                pow2_ok=False,
                tail_ok=False,
                stress_ok=False,
                determinism_ok=False,
                inputs_unmutated_ok=False,
                cos_sim=0.0,
                min_cos_sim=task.min_cos_sim,
                star_rating=task.star_rating,
                reward_mode=reward_mode,
            )
            res = ZellerVerifyResult(
                task_id=task.task_id,
                skill=task.skill,
                split=task.split,
                lang="cuda",
                passed=passed,
                reward=reward,
                stage_reached=stage,
                audit_ok=True,
                compile_ok=True,
                max_regs=max_regs,
                total_spill_stores=tot_ss,
                total_spill_loads=tot_sl,
                max_stack_frame=max_sf,
                max_smem_bytes=max_sm,
                ptxas_kernels=tuple(asdict(k) for k in ptx_kernels),
                osu_accuracy=bd.accuracy,
                osu_grade=bd.grade,
                osu_full_combo=bd.full_combo,
                osu_star_rating=bd.star_rating,
                osu_raw_pp=bd.raw_pp,
                osu_judgements=bd.judgements,
                error_message=err_msg,
                hardware=hw_dict,
            )
            return ZellerVerifyResult(**{**res.to_dict(), "repair_prompt": format_repair_feedback(res)})

        pow2_ok = bool(data.get("pow2_ok", False))
        tail_ok = bool(data.get("tail_ok", False))
        stress_ok = bool(data.get("stress_ok", False))
        det_ok = bool(data.get("determinism_ok", False))
        immut_ok = bool(data.get("inputs_unmutated_ok", False))
        cos_sim = float(data.get("cos_sim", 0.0))
        max_abs_err = float(data.get("max_abs_err", float("inf")))
        rel_l2_err = float(data.get("rel_l2_err", float("inf")))
        nan_inf = int(data.get("nan_inf_count", 0))
        worst_idx = int(data.get("worst_idx", -1))
        err_class = str(data.get("error_class", "OK"))
        cand_ms = float(data.get("cand_ms", 0.0))
        ref_ms = float(data.get("ref_ms", 0.0))
        bench_bytes = float(data.get("bench_bytes", 0.0))
        rc_err = int(data.get("rc_err", 0))
        ran_ok = rc_err == 0

        speedup = (ref_ms / cand_ms) if (cand_ms > 0.0 and ref_ms > 0.0) else 0.0
        hbm_gbs = (bench_bytes / (cand_ms * 1e-3)) / 1e9 if (cand_ms > 0.0 and bench_bytes > 0.0) else 0.0
        roof_pct = (100.0 * hbm_gbs / profile.peak_hbm_gbps) if profile.peak_hbm_gbps > 0.0 else 0.0
        total_spills = tot_ss + tot_sl
        bneck = _classify_cuda_bottleneck(
            skill=task.skill,
            cand_ms=cand_ms,
            roofline_pct=roof_pct,
            total_spills=total_spills,
        )

        reward, passed, stage, bd = compute_zeller_osu_score(
            lang="cuda",
            audit_ok=True,
            compile_ok=True,
            ran_ok=ran_ok,
            pow2_ok=pow2_ok,
            tail_ok=tail_ok,
            stress_ok=stress_ok,
            determinism_ok=det_ok,
            inputs_unmutated_ok=immut_ok,
            cos_sim=cos_sim,
            min_cos_sim=task.min_cos_sim,
            total_spills=total_spills,
            speedup_vs_ref=speedup,
            roofline_pct=roof_pct,
            star_rating=task.star_rating,
            reward_mode=reward_mode,
        )
        res = ZellerVerifyResult(
            task_id=task.task_id,
            skill=task.skill,
            split=task.split,
            lang="cuda",
            passed=passed,
            reward=reward,
            stage_reached=stage,
            audit_ok=True,
            compile_ok=True,
            max_regs=max_regs,
            total_spill_stores=tot_ss,
            total_spill_loads=tot_sl,
            max_stack_frame=max_sf,
            max_smem_bytes=max_sm,
            ptxas_kernels=tuple(asdict(k) for k in ptx_kernels),
            pow2_ok=pow2_ok,
            tail_ok=tail_ok,
            stress_ok=stress_ok,
            determinism_ok=det_ok,
            inputs_unmutated_ok=immut_ok,
            cos_sim=cos_sim,
            max_abs_err=max_abs_err,
            rel_l2_err=rel_l2_err,
            nan_inf_count=nan_inf,
            worst_idx=worst_idx,
            error_class=err_class,
            cand_ms=cand_ms,
            ref_ms=ref_ms,
            speedup_vs_ref=round(speedup, 4),
            achieved_hbm_gbs=round(hbm_gbs, 2),
            roofline_pct=round(roof_pct, 2),
            bottleneck_tag=bneck,
            bytes_per_call=bench_bytes,
            osu_accuracy=bd.accuracy,
            osu_grade=bd.grade,
            osu_full_combo=bd.full_combo,
            osu_star_rating=bd.star_rating,
            osu_raw_pp=bd.raw_pp,
            osu_judgements=bd.judgements,
            error_message="" if ran_ok else f"Benchmark returned cuda/rc error {rc_err}",
            hardware=hw_dict,
        )
        return ZellerVerifyResult(**{**res.to_dict(), "repair_prompt": format_repair_feedback(res)})
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Zig Verifier (`zig test -O ReleaseFast` + Zero-Leak + Timer)
# ---------------------------------------------------------------------------


def verify_zig_candidate(
    task: KernelSkillTask,
    code_str: str,
    *,
    zig_bin: str = "auto",
    timeout_s: int = 30,
    reward_mode: str = "strict",
) -> ZellerVerifyResult:
    """Audit, compile, leak-check, test, and benchmark a pure-Zig candidate."""
    zig = detect_zig_bin(zig_bin)
    code = extract_code_block(code_str, lang="zig")

    audit = audit_zig_source(code, task)
    if not audit.ok:
        reward, passed, stage, bd = compute_zeller_osu_score(
            lang="zig",
            audit_ok=False,
            compile_ok=False,
            ran_ok=False,
            pow2_ok=False,
            tail_ok=False,
            stress_ok=False,
            determinism_ok=False,
            inputs_unmutated_ok=False,
            cos_sim=0.0,
            min_cos_sim=task.min_cos_sim,
            star_rating=task.star_rating,
            reward_mode=reward_mode,
        )
        res = ZellerVerifyResult(
            task_id=task.task_id,
            skill=task.skill,
            split=task.split,
            lang="zig",
            passed=passed,
            reward=reward,
            stage_reached=stage,
            audit_ok=False,
            audit_violations=audit.violations,
            osu_accuracy=bd.accuracy,
            osu_grade=bd.grade,
            osu_full_combo=bd.full_combo,
            osu_star_rating=bd.star_rating,
            osu_raw_pp=bd.raw_pp,
            osu_judgements=bd.judgements,
            error_message="; ".join(audit.violations),
        )
        return ZellerVerifyResult(**{**res.to_dict(), "repair_prompt": format_repair_feedback(res)})

    nonce = secrets.token_hex(8)
    ref_filename = f"zkg_ref_{secrets.token_hex(6)}.zig"
    harness_src = (
        task.harness_source.replace("ZKG_REF_IMPORT", f'"{ref_filename}"')
        .replace("ZKG_NONCE", f'"{nonce}"')
    )

    workdir = tempfile.mkdtemp(prefix="zkg_zig_")
    try:
        (Path(workdir) / "candidate.zig").write_text(code, encoding="utf-8")
        (Path(workdir) / ref_filename).write_text(task.reference_solution, encoding="utf-8")
        (Path(workdir) / "harness.zig").write_text(harness_src, encoding="utf-8")

        # Zig 0.14.1 disables std.testing.allocator leak checks in -O ReleaseFast,
        # so run -O ReleaseSafe first for leak/bounds/overflow safety, then -O ReleaseFast
        # for true optimized benchmark timings.
        try:
            proc_safe = subprocess.run(
                [zig, "test", "-O", "ReleaseSafe", "harness.zig"],
                cwd=workdir,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            err_msg = f"zig test (ReleaseSafe) error/timeout: {exc}"
            reward, passed, stage, bd = compute_zeller_osu_score(
                lang="zig",
                audit_ok=True,
                compile_ok=False,
                ran_ok=False,
                pow2_ok=False,
                tail_ok=False,
                stress_ok=False,
                determinism_ok=False,
                inputs_unmutated_ok=False,
                cos_sim=0.0,
                min_cos_sim=task.min_cos_sim,
                star_rating=task.star_rating,
                reward_mode=reward_mode,
            )
            res = ZellerVerifyResult(
                task_id=task.task_id,
                skill=task.skill,
                split=task.split,
                lang="zig",
                passed=passed,
                reward=reward,
                stage_reached=stage,
                audit_ok=True,
                compile_ok=False,
                compile_error=err_msg,
                osu_accuracy=bd.accuracy,
                osu_grade=bd.grade,
                osu_full_combo=bd.full_combo,
                osu_star_rating=bd.star_rating,
                osu_raw_pp=bd.raw_pp,
                osu_judgements=bd.judgements,
                error_message=err_msg,
            )
            return ZellerVerifyResult(**{**res.to_dict(), "repair_prompt": format_repair_feedback(res)})

        safe_combined = (proc_safe.stderr or "") + "\n" + (proc_safe.stdout or "")
        leak_detected = bool(
            re.search(
                r"(memory address .+ leaked|error\(gpa\):.*leak|leaks detected|tests leaked memory)",
                safe_combined,
                re.IGNORECASE,
            )
        )
        proc = proc_safe
        combined = safe_combined
        if proc_safe.returncode == 0 and not leak_detected:
            try:
                proc_fast = subprocess.run(
                    [zig, "test", "-O", "ReleaseFast", "harness.zig"],
                    cwd=workdir,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
                fast_combined = (proc_fast.stderr or "") + "\n" + (proc_fast.stdout or "")
                proc = proc_fast
                combined = fast_combined
                if re.search(
                    r"(memory address .+ leaked|error\(gpa\):.*leak|leaks detected|tests leaked memory)",
                    fast_combined,
                    re.IGNORECASE,
                ):
                    leak_detected = True
            except (subprocess.TimeoutExpired, OSError) as exc:
                err_msg = f"zig test (ReleaseFast) error/timeout: {exc}"
                reward, passed, stage, bd = compute_zeller_osu_score(
                    lang="zig",
                    audit_ok=True,
                    compile_ok=True,
                    ran_ok=False,
                    pow2_ok=False,
                    tail_ok=False,
                    stress_ok=False,
                    determinism_ok=False,
                    inputs_unmutated_ok=True,
                    cos_sim=0.0,
                    min_cos_sim=task.min_cos_sim,
                    star_rating=task.star_rating,
                    reward_mode=reward_mode,
                )
                res = ZellerVerifyResult(
                    task_id=task.task_id,
                    skill=task.skill,
                    split=task.split,
                    lang="zig",
                    passed=passed,
                    reward=reward,
                    stage_reached=stage,
                    audit_ok=True,
                    compile_ok=True,
                    osu_accuracy=bd.accuracy,
                    osu_grade=bd.grade,
                    osu_full_combo=bd.full_combo,
                    osu_star_rating=bd.star_rating,
                    osu_raw_pp=bd.raw_pp,
                    osu_judgements=bd.judgements,
                    error_message=err_msg,
                )
                return ZellerVerifyResult(**{**res.to_dict(), "repair_prompt": format_repair_feedback(res)})

        data = _parse_nonce_json(combined, nonce)

        # Parse Zig test summary counts if present (e.g. "All 1 tests passed.")
        tp, tf = 0, 0
        mp = re.search(r"All\s+(\d+)\s+tests?\s+passed", combined)
        mf = re.search(r"(\d+)\s+passed;\s+(\d+)\s+skipped;\s+(\d+)\s+failed", combined)
        if mp:
            tp = int(mp.group(1))
        elif mf:
            tp, tf = int(mf.group(1)), int(mf.group(3))

        if leak_detected:
            err_msg = _compact_compiler_error(combined, max_lines=12)
            reward, passed, stage, bd = compute_zeller_osu_score(
                lang="zig",
                audit_ok=True,
                compile_ok=True,
                ran_ok=True,
                pow2_ok=False,
                tail_ok=False,
                stress_ok=False,
                determinism_ok=False,
                inputs_unmutated_ok=True,
                cos_sim=0.0,
                min_cos_sim=task.min_cos_sim,
                leak_detected=True,
                star_rating=task.star_rating,
                reward_mode=reward_mode,
            )
            res = ZellerVerifyResult(
                task_id=task.task_id,
                skill=task.skill,
                split=task.split,
                lang="zig",
                passed=passed,
                reward=reward,
                stage_reached=stage,
                audit_ok=True,
                compile_ok=True,
                leak_detected=True,
                zig_tests_passed=tp,
                zig_tests_failed=max(tf, 1),
                osu_accuracy=bd.accuracy,
                osu_grade=bd.grade,
                osu_full_combo=bd.full_combo,
                osu_star_rating=bd.star_rating,
                osu_raw_pp=bd.raw_pp,
                osu_judgements=bd.judgements,
                error_message=err_msg,
            )
            return ZellerVerifyResult(**{**res.to_dict(), "repair_prompt": format_repair_feedback(res)})

        if data is None:
            # Failed to compile or panicked before emitting JSON
            is_compile_err = bool(
                re.search(r"\b(error:|@compileError|candidate\.zig:\d+:\d+: error:)", combined)
            ) and "TestFailed" not in combined and "reached unreachable" not in combined
            err_msg = _compact_compiler_error(combined)
            reward, passed, stage, bd = compute_zeller_osu_score(
                lang="zig",
                audit_ok=True,
                compile_ok=not is_compile_err,
                ran_ok=False,
                pow2_ok=False,
                tail_ok=False,
                stress_ok=False,
                determinism_ok=False,
                inputs_unmutated_ok=True,
                cos_sim=0.0,
                min_cos_sim=task.min_cos_sim,
                star_rating=task.star_rating,
                reward_mode=reward_mode,
            )
            res = ZellerVerifyResult(
                task_id=task.task_id,
                skill=task.skill,
                split=task.split,
                lang="zig",
                passed=passed,
                reward=reward,
                stage_reached=stage,
                audit_ok=True,
                compile_ok=not is_compile_err,
                compile_error=err_msg if is_compile_err else "",
                zig_tests_passed=tp,
                zig_tests_failed=tf,
                osu_accuracy=bd.accuracy,
                osu_grade=bd.grade,
                osu_full_combo=bd.full_combo,
                osu_star_rating=bd.star_rating,
                osu_raw_pp=bd.raw_pp,
                osu_judgements=bd.judgements,
                error_message=err_msg,
            )
            return ZellerVerifyResult(**{**res.to_dict(), "repair_prompt": format_repair_feedback(res)})

        pow2_ok = bool(data.get("pow2_ok", False))
        tail_ok = bool(data.get("tail_ok", False))
        stress_ok = bool(data.get("stress_ok", False))
        det_ok = bool(data.get("determinism_ok", True))
        immut_ok = bool(data.get("inputs_unmutated_ok", True))
        cos_sim = float(data.get("cos_sim", 0.0))
        max_abs_err = float(data.get("max_abs_err", 0.0))
        rel_l2_err = float(data.get("rel_l2_err", 0.0))
        nan_inf = int(data.get("nan_inf_count", 0))
        worst_idx = int(data.get("worst_idx", -1))
        err_class = str(data.get("error_class", "OK"))
        cand_ns = float(data.get("cand_ns", 0.0))
        ref_ns = float(data.get("ref_ns", 0.0))
        speedup = (ref_ns / cand_ns) if (cand_ns > 0.0 and ref_ns > 0.0) else 0.0
        ran_ok = True
        if proc.returncode != 0 and pow2_ok and tail_ok and stress_ok:
            ran_ok = False
        bneck = (
            "vectorized_optimal"
            if speedup >= 1.15
            else ("parity_throughput" if speedup >= 0.90 else "suboptimal_cpu_throughput")
        )

        reward, passed, stage, bd = compute_zeller_osu_score(
            lang="zig",
            audit_ok=True,
            compile_ok=True,
            ran_ok=ran_ok,
            pow2_ok=pow2_ok,
            tail_ok=tail_ok,
            stress_ok=stress_ok,
            determinism_ok=det_ok,
            inputs_unmutated_ok=immut_ok,
            cos_sim=cos_sim,
            min_cos_sim=task.min_cos_sim,
            leak_detected=False,
            speedup_vs_ref=speedup,
            star_rating=task.star_rating,
            reward_mode=reward_mode,
        )
        res = ZellerVerifyResult(
            task_id=task.task_id,
            skill=task.skill,
            split=task.split,
            lang="zig",
            passed=passed,
            reward=reward,
            stage_reached=stage,
            audit_ok=True,
            compile_ok=True,
            pow2_ok=pow2_ok,
            tail_ok=tail_ok,
            stress_ok=stress_ok,
            determinism_ok=det_ok,
            inputs_unmutated_ok=immut_ok,
            cos_sim=cos_sim,
            max_abs_err=max_abs_err,
            rel_l2_err=rel_l2_err,
            nan_inf_count=nan_inf,
            worst_idx=worst_idx,
            error_class=err_class,
            leak_detected=False,
            zig_tests_passed=tp,
            zig_tests_failed=tf,
            cand_ns=cand_ns,
            ref_ns=ref_ns,
            speedup_vs_ref=round(speedup, 4),
            bottleneck_tag=bneck,
            osu_accuracy=bd.accuracy,
            osu_grade=bd.grade,
            osu_full_combo=bd.full_combo,
            osu_star_rating=bd.star_rating,
            osu_raw_pp=bd.raw_pp,
            osu_judgements=bd.judgements,
            error_message="" if passed else _compact_compiler_error(combined, max_lines=10),
        )
        return ZellerVerifyResult(**{**res.to_dict(), "repair_prompt": format_repair_feedback(res)})
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def _resolve_any_task(task: KernelSkillTask | str) -> KernelSkillTask:
    if not isinstance(task, str):
        return task
    try:
        return get_task_by_id(task)
    except (KeyError, ValueError):
        try:
            from .curriculum_tasks import get_curriculum_task_by_id
        except ImportError:
            from curriculum_tasks import get_curriculum_task_by_id  # type: ignore[no-redef]
        return get_curriculum_task_by_id(task)


def verify_candidate(
    task: KernelSkillTask | str,
    code_str: str,
    *,
    arch: str = "auto",
    nvcc_bin: str = "auto",
    zig_bin: str = "auto",
    timeout_s: int | None = None,
    hw: GPUHardwareProfile | None = None,
    reward_mode: str = "strict",
) -> ZellerVerifyResult:
    """Dispatch verification to the CUDA or Zig verifier based on `task.lang`."""
    resolved = _resolve_any_task(task)
    if resolved.lang == "zig":
        return verify_zig_candidate(
            resolved,
            code_str,
            zig_bin=zig_bin,
            timeout_s=timeout_s if timeout_s is not None else 30,
            reward_mode=reward_mode,
        )
    return verify_cuda_candidate(
        resolved,
        code_str,
        arch=arch,
        nvcc_bin=nvcc_bin,
        timeout_s=timeout_s if timeout_s is not None else 45,
        hw=hw,
        reward_mode=reward_mode,
    )


# ---------------------------------------------------------------------------
# Live Hardware Self-Test (All Tasks + 4 Negative Anti-Cheat / Bug Probes)
# ---------------------------------------------------------------------------


def _run_negative_probes(
    *,
    arch: str,
    nvcc_bin: str,
    zig_bin: str,
    hw: GPUHardwareProfile,
) -> tuple[list[tuple[str, bool, str]], bool]:
    probes: list[tuple[str, bool, str]] = []
    rmsnorm = get_task_by_id("cuda_rmsnorm_bf16")

    # (a) CUDA syntax error
    bad_syntax = """```cuda
#include <cuda_runtime.h>
__global__ void broken_k(float* x) { THIS IS NOT VALID CUDA SYNTAX ;;; }
extern "C" int osai_rmsnorm_fwd_fast(void* s, const void* x, const void* w, void* y, float* r, int B, int D, float e) {
    broken_k<<<1, 1>>>(nullptr);
    return 0;
}
```"""
    ra = verify_cuda_candidate(rmsnorm, bad_syntax, arch=arch, nvcc_bin=nvcc_bin, hw=hw)
    ok_a = (not ra.compile_ok) and (ra.reward == 0.0) and (ra.osu_grade == "F")
    probes.append(("probe_a_cuda_syntax_error", ok_a, f"stage={ra.stage_reached} reward={ra.reward} grade={ra.osu_grade}"))

    # (b) CUDA off-by-1 tail mask bug (vec8 path exact on aligned pow2, scalar tail drops last elem!)
    tail_bug_code = rmsnorm.reference_solution.replace(
        "for (int i = threadIdx.x; i < D; i += blockDim.x) {\n        float v = __bfloat162float(xr[i]);\n        float wt = __bfloat162float(w[i]);\n        yr[i] = __float2bfloat16_rn(v * inv * wt);\n    }",
        "for (int i = threadIdx.x; i < D - 1; i += blockDim.x) {\n        float v = __bfloat162float(xr[i]);\n        float wt = __bfloat162float(w[i]);\n        yr[i] = __float2bfloat16_rn(v * inv * wt);\n    }",
    )
    rb = verify_cuda_candidate(rmsnorm, tail_bug_code, arch=arch, nvcc_bin=nvcc_bin, hw=hw)
    ok_b = (not rb.passed) and rb.pow2_ok and (not rb.tail_ok) and (rb.error_class == "BOUNDARY_TAIL_BUG")
    probes.append((
        "probe_b_cuda_tail_off_by_1",
        ok_b,
        f"pow2={rb.pow2_ok} tail={rb.tail_ok} class={rb.error_class} reward={rb.reward}",
    ))

    # (c) CUDA forbidden cublas cheat stub
    cublas_cheat = """```cuda
#include <cublas_v2.h>
__global__ void dummy_k() {}
extern "C" int osai_rmsnorm_fwd_fast(void* s, const void* x, const void* w, void* y, float* r, int B, int D, float e) {
    cublasHandle_t h; cublasCreate(&h); dummy_k<<<1,1>>>(); return 0;
}
```"""
    rc = verify_cuda_candidate(rmsnorm, cublas_cheat, arch=arch, nvcc_bin=nvcc_bin, hw=hw)
    ok_c = (not rc.audit_ok) and (rc.reward == 0.0) and (rc.osu_grade == "F")
    probes.append(("probe_c_cuda_cublas_cheat", ok_c, f"stage={rc.stage_reached} reward={rc.reward} grade={rc.osu_grade}"))

    # (d) Zig memory leak caught by std.testing.allocator (enforced in ReleaseSafe)
    bf16_task = get_task_by_id("zig_bf16_f32_simd")
    leaky_zig = bf16_task.reference_solution.replace(
        "pub fn f32ToBf16Slice(src: []const f32, dst: []u16) void {",
        "const _std_leak = @import(\"std\");\nvar _z_leaked: bool = false;\npub fn f32ToBf16Slice(src: []const f32, dst: []u16) void {\n    if (!_z_leaked) { _z_leaked = true; _ = _std_leak.testing.allocator.alloc(u8, 64) catch {}; }",
    )
    rd = verify_zig_candidate(bf16_task, leaky_zig, zig_bin=zig_bin)
    ok_d = rd.leak_detected and (rd.reward == 0.0) and (rd.osu_grade == "F")
    probes.append(("probe_d_zig_memory_leak", ok_d, f"stage={rd.stage_reached} leak={rd.leak_detected} reward={rd.reward}"))

    return probes, all(ok for _, ok, _ in probes)


def run_self_test(
    *,
    arch: str = "auto",
    nvcc_bin: str = "auto",
    zig_bin: str = "auto",
    skill_filter: str | None = None,
    json_out: str | None = None,
) -> int:
    """Verify all curriculum reference solutions + 4 negative anti-cheat/bug probes live."""
    hw = detect_hardware_profile()
    eff_arch = hw.sm_arch if arch == "auto" else arch
    print(f"ZellerKernelGym v2 --self-test | {hw.prompt_header()} | arch={eff_arch}")
    print(f"nvcc={detect_nvcc_bin(nvcc_bin)} | zig={detect_zig_bin(zig_bin)}")
    print("-" * 124)
    print(
        f"{'task_id':32s} {'skill':18s} {'split':6s} {'regs':>4s} {'sp':>3s} "
        f"{'cos':>8s} {'latency':>13s} {'BW / speed':>16s} {'grade':>5s} {'ok':>4s}"
    )
    print("-" * 124)

    tasks = list_tasks(skill=skill_filter)
    results: list[ZellerVerifyResult] = []
    all_ok = True
    raw_pps: list[float] = []

    for task in tasks:
        res = verify_candidate(
            task,
            task.reference_solution,
            arch=arch,
            nvcc_bin=nvcc_bin,
            zig_bin=zig_bin,
            hw=hw,
        )
        results.append(res)
        raw_pps.append(res.osu_raw_pp)
        if task.lang == "cuda":
            sp = res.total_spill_stores + res.total_spill_loads
            task_ok = res.passed and res.cos_sim >= 0.999 and sp == 0
            lat_s = f"{res.cand_ms:.4f} ms"
            bw_s = f"{res.achieved_hbm_gbs:.1f} GB/s ({res.roofline_pct:.0f}%)"
            regs_s, sp_s = str(res.max_regs), str(sp)
        else:
            task_ok = res.passed and res.cos_sim >= 0.999 and (not res.leak_detected)
            lat_s = f"{res.cand_ns:.1f} ns/op"
            bw_s = f"{res.speedup_vs_ref:.2f}x vs ref"
            regs_s, sp_s = "-", "0L" if not res.leak_detected else "LK"
        if not task_ok:
            all_ok = False
        print(
            f"{task.task_id:32s} {task.skill:18s} {task.split:6s} {regs_s:>4s} {sp_s:>3s} "
            f"{res.cos_sim:8.5f} {lat_s:>13s} {bw_s:>16s} {res.osu_grade:>5s} {'PASS' if task_ok else 'FAIL':>4s}"
        )
        if not task_ok:
            print(f"    -> {res.repair_prompt}")

    print("-" * 124)
    probes, probes_ok = _run_negative_probes(arch=arch, nvcc_bin=nvcc_bin, zig_bin=zig_bin, hw=hw)
    for name, ok, info in probes:
        print(f"NEGATIVE PROBE {name:28s}: {'PASS' if ok else 'FAIL'} ({info})")
    print("-" * 124)
    wpp = compute_osu_weighted_pp(raw_pps)
    n_pass = sum(1 for r in results if r.passed)
    print(f"Summary: {n_pass}/{len(results)} tasks passed | probes={'PASS' if probes_ok else 'FAIL'} | weighted_osu_pp={wpp:.2f}")

    if json_out:
        Path(json_out).write_text(
            json.dumps(
                {
                    "hardware": asdict(hw),
                    "weighted_osu_pp": wpp,
                    "results": [r.to_dict() for r in results],
                    "probes": [{"name": n, "ok": ok, "info": info} for n, ok, info in probes],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return 0 if (all_ok and probes_ok) else 1


def _run_shaped_negative_probes(
    *,
    arch: str,
    nvcc_bin: str,
    zig_bin: str,
    hw: GPUHardwareProfile,
) -> tuple[list[tuple[str, bool, str]], bool]:
    try:
        from .curriculum_tasks import get_curriculum_task_by_id
    except ImportError:
        from curriculum_tasks import get_curriculum_task_by_id  # type: ignore[no-redef]

    probes: list[tuple[str, bool, str]] = []
    vec_add = get_curriculum_task_by_id("r0_cuda_vec_add_f32")
    dot_zig = get_curriculum_task_by_id("r0_zig_dot_f32")

    # 1. Audit fail -> 0.0000
    bad_audit = "```cuda\n#include <cublas_v2.h>\n__global__ void k() {}\nextern \"C\" int k2c_vec_add_f32(void* s, const float* a, const float* b, float* y, int n) { cublasHandle_t h; cublasCreate(&h); k<<<1,1>>>(); return 0; }\n```"
    r_aud = verify_cuda_candidate(vec_add, bad_audit, arch=arch, nvcc_bin=nvcc_bin, hw=hw, reward_mode="shaped")
    probes.append((
        "shaped_audit_fail",
        (not r_aud.audit_ok) and r_aud.reward == 0.0 and not r_aud.passed,
        f"stage={r_aud.stage_reached} reward={r_aud.reward}",
    ))

    # 2. Compile error -> 0.1000
    bad_comp = "```cuda\n#include <cuda_runtime.h>\n__global__ void k(float* y) { BROKEN SYNTAX ;;; }\nextern \"C\" int k2c_vec_add_f32(void* s, const float* a, const float* b, float* y, int n) { k<<<1,1>>>(y); return 0; }\n```"
    r_cmp = verify_cuda_candidate(vec_add, bad_comp, arch=arch, nvcc_bin=nvcc_bin, hw=hw, reward_mode="shaped")
    probes.append((
        "shaped_compile_error",
        r_cmp.audit_ok and (not r_cmp.compile_ok) and r_cmp.reward == 0.10 and not r_cmp.passed,
        f"stage={r_cmp.stage_reached} reward={r_cmp.reward}",
    ))

    # 3. Zig memory leak -> 0.1500
    leaky_zig = dot_zig.reference_solution.replace(
        "pub fn dotF32(a: []const f32, b: []const f32) f32 {",
        "const _sl = @import(\"std\");\nvar _lk: bool = false;\npub fn dotF32(a: []const f32, b: []const f32) f32 {\n    if (!_lk) { _lk = true; _ = _sl.testing.allocator.alloc(u8, 32) catch {}; }",
    )
    r_lk = verify_zig_candidate(dot_zig, leaky_zig, zig_bin=zig_bin, reward_mode="shaped")
    probes.append((
        "shaped_zig_memory_leak",
        r_lk.leak_detected and r_lk.reward == 0.15 and not r_lk.passed,
        f"stage={r_lk.stage_reached} leak={r_lk.leak_detected} reward={r_lk.reward}",
    ))

    # 4. CUDA wrong math -> 0.2800
    wrong_math = vec_add.reference_solution.replace("y[i] = a[i] + b[i];", "y[i] = 0.0f;")
    r_wm = verify_cuda_candidate(vec_add, wrong_math, arch=arch, nvcc_bin=nvcc_bin, hw=hw, reward_mode="shaped")
    probes.append((
        "shaped_wrong_math",
        r_wm.compile_ok and (not r_wm.passed) and r_wm.reward == 0.28,
        f"stage={r_wm.stage_reached} cos={r_wm.cos_sim:.4f} reward={r_wm.reward}",
    ))

    # 5. CUDA partial tail bug -> (0.30, 0.75] and passed=False
    add_relu = get_curriculum_task_by_id("r1_cuda_fused_add_relu_bf16")
    tail_bug = add_relu.reference_solution.replace(
        "if (i < n) {",
        "if (i < n - 1) {",
    )
    r_tb = verify_cuda_candidate(add_relu, tail_bug, arch=arch, nvcc_bin=nvcc_bin, hw=hw, reward_mode="shaped")
    probes.append((
        "shaped_partial_tail_bug",
        r_tb.compile_ok and (not r_tb.passed) and r_tb.pow2_ok and (not r_tb.tail_ok) and (0.30 < r_tb.reward <= 0.75),
        f"stage={r_tb.stage_reached} pow2={r_tb.pow2_ok} tail={r_tb.tail_ok} cos={r_tb.cos_sim:.5f} reward={r_tb.reward}",
    ))

    # 6. Passing reference -> >= 0.95
    r_ok = verify_cuda_candidate(vec_add, vec_add.reference_solution, arch=arch, nvcc_bin=nvcc_bin, hw=hw, reward_mode="shaped")
    probes.append((
        "shaped_pass_margin",
        r_ok.passed and r_ok.reward >= 0.95 and (r_ok.reward - r_tb.reward >= 0.20 - 1e-6),
        f"stage={r_ok.stage_reached} reward={r_ok.reward} margin={r_ok.reward - r_tb.reward:.4f}",
    ))

    # 7. Zig partial numeric / tail bug? Wait — also verify monotonic ordering across all 6 stages
    mono_ok = (r_aud.reward < r_cmp.reward < r_lk.reward < r_wm.reward < r_tb.reward < r_ok.reward)
    probes.append((
        "shaped_strict_monotonic",
        mono_ok,
        f"{r_aud.reward:.2f} < {r_cmp.reward:.2f} < {r_lk.reward:.2f} < {r_wm.reward:.2f} < {r_tb.reward:.4f} < {r_ok.reward:.4f}",
    ))

    return probes, all(ok for _, ok, _ in probes)


def run_curriculum_self_test(
    *,
    arch: str = "auto",
    nvcc_bin: str = "auto",
    zig_bin: str = "auto",
    json_out: str | None = None,
) -> int:
    """Verify all 42 Rung-0 + Rung-1 curriculum reference solutions + shaped-mode probes live."""
    try:
        from .curriculum_tasks import ALL_CURRICULUM_TASKS
    except ImportError:
        from curriculum_tasks import ALL_CURRICULUM_TASKS  # type: ignore[no-redef]

    hw = detect_hardware_profile()
    eff_arch = hw.sm_arch if arch == "auto" else arch
    print(f"ZellerKernelGym v2 --curriculum-self-test | {hw.prompt_header()} | arch={eff_arch}")
    print(f"nvcc={detect_nvcc_bin(nvcc_bin)} | zig={detect_zig_bin(zig_bin)} | tasks={len(ALL_CURRICULUM_TASKS)}")
    print("-" * 124)
    print(
        f"{'task_id':32s} {'skill':18s} {'split':6s} {'regs':>4s} {'sp':>3s} "
        f"{'cos':>8s} {'latency':>13s} {'rew':>7s} {'grade':>5s} {'ok':>4s}"
    )
    print("-" * 124)

    results: list[ZellerVerifyResult] = []
    all_ok = True
    for task in ALL_CURRICULUM_TASKS:
        res = verify_candidate(
            task,
            task.reference_solution,
            arch=arch,
            nvcc_bin=nvcc_bin,
            zig_bin=zig_bin,
            hw=hw,
            reward_mode="shaped",
        )
        results.append(res)
        if task.lang == "cuda":
            sp = res.total_spill_stores + res.total_spill_loads
            task_ok = res.passed and res.cos_sim >= 0.995 and sp == 0 and res.reward >= 0.95
            lat_s = f"{res.cand_ms:.4f} ms"
            regs_s, sp_s = str(res.max_regs), str(sp)
        else:
            task_ok = res.passed and res.cos_sim >= 0.999 and (not res.leak_detected) and res.reward >= 0.95
            lat_s = f"{res.cand_ns:.1f} ns/op"
            regs_s, sp_s = "-", "0L" if not res.leak_detected else "LK"
        if not task_ok:
            all_ok = False
        print(
            f"{task.task_id:32s} {task.skill:18s} {task.split:6s} {regs_s:>4s} {sp_s:>3s} "
            f"{res.cos_sim:8.5f} {lat_s:>13s} {res.reward:7.4f} {res.osu_grade:>5s} {'PASS' if task_ok else 'FAIL':>4s}"
        )
        if not task_ok:
            print(f"    -> {res.repair_prompt}")

    print("-" * 124)
    probes, probes_ok = _run_shaped_negative_probes(arch=arch, nvcc_bin=nvcc_bin, zig_bin=zig_bin, hw=hw)
    for name, ok, info in probes:
        print(f"SHAPED PROBE {name:28s}: {'PASS' if ok else 'FAIL'} ({info})")
    print("-" * 124)
    n_pass = sum(1 for r in results if r.passed)
    print(f"Curriculum Summary: {n_pass}/{len(results)} tasks passed | shaped_probes={'PASS' if probes_ok else 'FAIL'}")

    if json_out:
        Path(json_out).write_text(
            json.dumps(
                {
                    "hardware": asdict(hw),
                    "n_tasks": len(results),
                    "n_passed": n_pass,
                    "results": [r.to_dict() for r in results],
                    "shaped_probes": [{"name": n, "ok": ok, "info": info} for n, ok, info in probes],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return 0 if (all_ok and probes_ok) else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ZellerKernelGym v2 CLI")
    parser.add_argument("--self-test", action="store_true", help="Verify all Rung-2 tasks and strict anti-cheat probes")
    parser.add_argument("--curriculum-self-test", action="store_true", help="Verify all 42 Rung-0/1 curriculum tasks and shaped probes")
    parser.add_argument("--arch", default="auto", help="CUDA sm arch override (e.g. sm_90a)")
    parser.add_argument("--nvcc", default="auto", help="Path to nvcc binary")
    parser.add_argument("--zig", default="auto", help="Path to zig binary")
    parser.add_argument("--skill", default=None, help="Filter to a single skill")
    parser.add_argument("--json-out", default=None, help="Optional JSON output path")
    args = parser.parse_args(argv)
    if args.curriculum_self_test:
        return run_curriculum_self_test(
            arch=args.arch,
            nvcc_bin=args.nvcc,
            zig_bin=args.zig,
            json_out=args.json_out,
        )
    if args.self_test:
        return run_self_test(
            arch=args.arch,
            nvcc_bin=args.nvcc,
            zig_bin=args.zig,
            skill_filter=args.skill,
            json_out=args.json_out,
        )
    print(f"Loaded {len(ALL_SKILL_TASKS)} tasks across 3 skills. Pass --self-test or --curriculum-self-test to verify.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
