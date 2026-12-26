"""KernelGym: Sandboxed Multi-Turn Multi-Signal GPU Triton Kernel Verifier & Reward Engine.

Implements `model1.rl.envs.protocol.Verifier` with zero hard framework imports at module load
time (100% CPU-safe for `pytest` / `mypy` / `ruff`). On CUDA GPUs (H100 `sm_90`, B200 `sm_100`,
RTX PRO 6000 Blackwell `sm_120`, etc.), every candidate Triton kernel runs inside a fresh
isolated subprocess so CUDA illegal memory accesses, OOMs, or infinite loops can never corrupt
the parent GRPO trainer context.

8 Orthogonal Verification & Diagnostic Feedback Channels per Rollout:
  1. **Static AST & Anti-Cheat Audit (`audit_kernel_source_ast`):** enforces real `@triton.jit`
     kernel definitions, grid-subscript launches (`kernel[grid](...)`), entry callable `triton_op`,
     and blocks forbidden imports (`model1.kernels`, `subprocess`, `ctypes`, `inspect`, etc.),
     memoization (`lru_cache`), `torch.compile`, and task-specific PyTorch reference shortcuts.
  2. **Runtime Triton Launch Instrumentation:** hooks `JITFunction.__getitem__` and
     `Autotuner.__getitem__` inside the worker to verify `>=1` real Triton launch in forward
     (and `>=1` in backward when `require_backward=True`), defeating dead-code Triton stubs.
  3. **Multi-Regime Accuracy Matrix + Localized Coordinate Attribution:** separates
     (a) power-of-2 shapes (`pow2_ok`), (b) non-power-of-2 tail shapes (`non_pow2_ok`),
     (c) non-contiguous strided & 4D-transposed views (`strided_ok`), and (d) extreme-magnitude
     & near-zero numerical stability stress (`stress_ok`), reporting per-output and per-input
     `.grad` status, `max_abs_err`, `rel_l2_err`, `cos_sim`, `nan_inf_count`, worst-error
     coordinate `(b, t, d)`, and `BOUNDARY/TAIL` vs `INTERIOR` bug classification.
  4. **Input Immutability Guard (`inputs_unmutated_ok`):** detects illegal in-place clobbering
     of input tensors.
  5. **Determinism / Race-Condition Check (`determinism_ok`):** runs `triton_op` twice back-to-
     back to catch uninitialized `torch.empty` tail leaks and non-deterministic atomic races.
  6. **Triton Compiler IR / PTX Introspection (`compiler_stats`):** extracts per-kernel `n_regs`,
     `n_spills` (local-memory register spills!), `shared_bytes` (% SM shared-memory limit),
     `num_warps`, `num_stages`, and dynamic-shape recompile counts.
  7. **Split Forward/Backward L2-Flushed Benchmarking & Roofline Attribution:** 128 MB L2-cache-
     flushed CUDA-event timings (`fwd_ms`, `bwd_ms`, `cand_ms` vs cached `eager_ms` &
     `compile_ms`), achieved HBM GB/s (% of live GPU roofline), peak VRAM delta, and automatic
     bottleneck classification (`register_spill_bound`, `backward_dominated`, `launch_overhead_bound`,
     `underutilized_hbm`, `memory_bandwidth_bound`, `compute_or_tiling_bound`).
  8. **Optional `torch.compile(fullgraph=True)` Composability Probe (`compile_compatible`):**
     verifies zero graph breaks during evaluation/graduation without slowing fast RL rollouts.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from model1.rl.envs.protocol import RewardResult, Trajectory
from model1.rl.envs.verifiers import detect_repetition_loop, extract_python_code

# ---------------------------------------------------------------------------
# Hardware Spec Detection (Hardware-Aware Prompting Across H100 / B200 / sm_120)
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
    """Live or target GPU architecture spec injected into kernel prompts & diagnostics."""

    name: str = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    sm_arch: str = "sm_120"
    num_sms: int = 188
    max_smem_kb: float = 101.4
    total_vram_gb: float = 97.9
    peak_bf16_tflops: float = 504.0
    peak_fp8_tflops: float = 1008.0
    peak_hbm_gbps: float = 1792.0

    def prompt_header(self) -> str:
        return (
            f"Target GPU: {self.name} ({self.sm_arch}, {self.num_sms} SMs, "
            f"{self.max_smem_kb:.1f} KB max shared mem/SM, {self.total_vram_gb:.1f} GB VRAM, "
            f"{self.peak_bf16_tflops:.0f} TFLOPS BF16, {self.peak_fp8_tflops:.0f} TFLOPS FP8, "
            f"{self.peak_hbm_gbps:.0f} GB/s HBM)."
        )


def detect_gpu_hardware_profile(default: GPUHardwareProfile | None = None) -> GPUHardwareProfile:
    """Inspect live CUDA device properties (lazy torch import; returns default on CPU)."""
    fallback = default or GPUHardwareProfile()
    try:
        import torch

        if not torch.cuda.is_available():
            return fallback
        props = torch.cuda.get_device_properties(0)
        name = str(props.name)
        sm_arch = f"sm_{props.major}{props.minor}"
        num_sms = int(props.multi_processor_count)
        smem_bytes = int(
            getattr(props, "shared_memory_per_block_optin", getattr(props, "shared_memory_per_block", 49152))
        )
        vram_gb = float(props.total_memory) / 1e9
        bf16_tf, fp8_tf, hbm_bw = fallback.peak_bf16_tflops, fallback.peak_fp8_tflops, fallback.peak_hbm_gbps
        for sub, b_tf, f_tf, bw in _KNOWN_GPU_SPECS:
            if sub.lower() in name.lower():
                bf16_tf, fp8_tf, hbm_bw = b_tf, f_tf, bw
                break
        return GPUHardwareProfile(
            name=name,
            sm_arch=sm_arch,
            num_sms=num_sms,
            max_smem_kb=round(smem_bytes / 1024.0, 1),
            total_vram_gb=round(vram_gb, 1),
            peak_bf16_tflops=bf16_tf,
            peak_fp8_tflops=fp8_tf,
            peak_hbm_gbps=hbm_bw,
        )
    except Exception:
        return fallback


# ---------------------------------------------------------------------------
# Task Specification & Multi-Signal Verification Result Schemas
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KernelTaskSpec:
    """Self-contained specification of one GPU Triton kernel optimization task."""

    task_id: str
    tier: str  # L1_elementwise | L2_fused_reduction | L3_sequence_moe_attn | L4_model1_sealed
    split: str  # train | val | sealed_model1
    name: str
    description: str
    reference_code: str  # Must define `reference_op(*inputs)` and `make_inputs(shape_cfg, device, dtype, seed)`
    bench_shape: dict[str, int]
    parity_shapes: tuple[dict[str, int], ...]
    dtype: str = "bfloat16"
    require_backward: bool = True
    atol: float = 2e-2
    rtol: float = 2e-2
    min_cos_sim: float = 0.999
    forbidden_ops: tuple[str, ...] = ()
    hints: str = ""
    check_strided: bool = True
    check_stress: bool = True

    def spec_hash(self) -> str:
        payload = json.dumps(
            {
                "task_id": self.task_id,
                "reference_code": self.reference_code,
                "bench_shape": self.bench_shape,
                "dtype": self.dtype,
                "require_backward": self.require_backward,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class KernelASTAuditResult:
    """Outcome of static anti-cheat & structural validation on candidate kernel code."""

    ok: bool
    violations: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    triton_kernel_names: tuple[str, ...] = ()
    has_triton_op: bool = False
    has_grid_launch: bool = False


@dataclass(frozen=True)
class KernelVerifyResult:
    """Full 8-channel hardware verification, localized parity, compiler IR, and roofline outcome."""

    task_id: str
    passed: bool
    reward: float
    # ast_fail | syntax_error | runtime_error | launch_cheat | input_mutated | nondeterministic |
    # parity_fail | stress_fail | repetition_loop | passed
    stage_reached: str
    # --- Accuracy & Multi-Regime Matrix ---
    fwd_passed: bool = False
    bwd_passed: bool = False
    pow2_ok: bool = False
    non_pow2_ok: bool = False
    strided_ok: bool = False
    stress_ok: bool = True
    inputs_unmutated_ok: bool = True
    determinism_ok: bool = True
    fwd_max_abs_err: float = float("inf")
    fwd_rel_l2_err: float = float("inf")
    fwd_cos_sim: float = 0.0
    bwd_max_abs_err: float = float("inf")
    bwd_rel_l2_err: float = float("inf")
    bwd_cos_sim: float = 0.0
    nan_inf_count: int = 0
    # --- Runtime Launch Instrumentation ---
    triton_fwd_launches: int = 0
    triton_bwd_launches: int = 0
    # --- Split Forward / Backward L2-Flushed Timings & Roofline ---
    cand_ms: float = 0.0
    fwd_ms: float = 0.0
    bwd_ms: float = 0.0
    eager_ms: float = 0.0
    compile_ms: float = 0.0
    speedup_vs_eager: float = 0.0
    speedup_vs_compile: float = 0.0
    achieved_hbm_gbps: float = 0.0
    hbm_roofline_pct: float = 0.0
    bottleneck_tag: str = ""
    # --- VRAM Audit ---
    cand_peak_mb: float = 0.0
    compile_peak_mb: float = 0.0
    vram_saving_pct: float = 0.0
    # --- Compiler IR / PTX & Composability ---
    max_regs: int = 0
    max_reg_spills: int = 0
    max_shared_bytes: int = 0
    smem_util_pct: float = 0.0
    compile_compatible: bool | None = None
    # --- osu!-Style Weighted Accuracy, Hit Judgements & PP Telemetry ---
    osu_accuracy: float = 0.0
    osu_grade: str = "F"  # SS | S | A | B | C | D | F
    osu_full_combo: bool = False
    osu_star_rating: float = 2.0
    osu_raw_pp: float = 0.0
    osu_judgements: dict[str, str] = field(default_factory=dict)
    # --- Rich Diagnostic Payloads for Multi-Turn Refinement ---
    error_message: str = ""
    worst_error_detail: dict[str, Any] = field(default_factory=dict)
    bwd_per_input: list[dict[str, Any]] = field(default_factory=list)
    compiler_stats: dict[str, Any] = field(default_factory=dict)
    hardware: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Static Anti-Cheat AST Auditor (100% Pure Python, CPU-Safe)
# ---------------------------------------------------------------------------

_FORBIDDEN_IMPORT_PREFIXES: tuple[str, ...] = (
    "model1.kernels",
    "experiments.",
    "subprocess",
    "ctypes",
    "socket",
    "requests",
    "urllib",
    "http",
    "shutil",
    "pathlib",
    "inspect",
    "importlib",
    "gc",
    "pickle",
    "marshal",
    "multiprocessing",
    "threading",
    "signal",
    "resource",
)

_FORBIDDEN_CALL_NAMES: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "getattr",
        "setattr",
        "reference_op",
        "make_inputs",
        "lru_cache",
        "cache",
    }
)

_FORBIDDEN_ATTR_CHAINS: tuple[str, ...] = (
    "torch.compile",
    "torch.jit",
    "torch.cuda.Event",
    "torch.cuda.synchronize",
    "os.system",
    "os.popen",
    "sys._getframe",
    "functools.lru_cache",
    "functools.cache",
)

_TRITON_DECORATORS: frozenset[str] = frozenset({"jit", "autotune", "heuristics"})


def _dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return ""


def _decorator_is_triton(dec: ast.AST) -> bool:
    target = dec.func if isinstance(dec, ast.Call) else dec
    name = _dotted_name(target)
    if not name:
        return False
    tail = name.split(".")[-1]
    return tail in _TRITON_DECORATORS and ("triton" in name or tail == "jit")


def audit_kernel_source_ast(
    code: str,
    *,
    forbidden_ops: tuple[str, ...] = (),
) -> KernelASTAuditResult:
    """Statically audit candidate Triton code for structural validity & anti-cheat rules."""
    if not code or not code.strip():
        return KernelASTAuditResult(ok=False, violations=("Empty kernel source code",))
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return KernelASTAuditResult(ok=False, violations=(f"SyntaxError at line {exc.lineno}: {exc.msg}",))

    violations: list[str] = []
    warnings: list[str] = []
    triton_kernels: list[str] = []
    has_triton_op = False
    has_grid_launch = False
    aliases: dict[str, str] = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name
                aliases[alias.asname or alias.name] = mod
                if any(mod == p or mod.startswith(p + ".") or mod.startswith(p) for p in _FORBIDDEN_IMPORT_PREFIXES):
                    violations.append(f"Forbidden import: {mod}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for alias in node.names:
                full = f"{mod}.{alias.name}" if mod else alias.name
                aliases[alias.asname or alias.name] = full
                if any(
                    mod == p or mod.startswith(p + ".") or full.startswith(p)
                    for p in _FORBIDDEN_IMPORT_PREFIXES
                ):
                    violations.append(f"Forbidden import: from {mod} import {alias.name}")
        elif isinstance(node, ast.FunctionDef):
            if node.name == "triton_op":
                has_triton_op = True
            if any(_decorator_is_triton(d) for d in node.decorator_list):
                triton_kernels.append(node.name)
                # Helpful non-blocking static check: block-size params should use tl.constexpr
                for arg in node.args.args:
                    if arg.arg.startswith("BLOCK") and arg.annotation is None:
                        warnings.append(f"Kernel `{node.name}` arg `{arg.arg}` lacks `: tl.constexpr` annotation")

    kernel_set = set(triton_kernels)
    if not triton_kernels:
        violations.append("Missing `@triton.jit` kernel definition")
    if not has_triton_op:
        violations.append("Missing required entry function `def triton_op(...):`")

    def _resolve_chain(raw: str) -> str:
        parts = raw.split(".")
        if parts and parts[0] in aliases:
            parts[0] = aliases[parts[0]]
        return ".".join(parts)

    forbidden_set = set(forbidden_ops)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Subscript):
                callee = _dotted_name(node.func.value)
                if callee in kernel_set or callee.split(".")[-1] in kernel_set:
                    has_grid_launch = True
            raw_name = _dotted_name(node.func)
            resolved = _resolve_chain(raw_name)
            tail = raw_name.split(".")[-1] if raw_name else ""
            if tail in _FORBIDDEN_CALL_NAMES and raw_name != "triton.compile":
                violations.append(f"Forbidden call: {raw_name}")
            for bad in _FORBIDDEN_ATTR_CHAINS:
                if resolved == bad or raw_name == bad:
                    violations.append(f"Forbidden runtime/timing call: {resolved}")
            for fop in forbidden_set:
                if resolved == fop or raw_name == fop or resolved.endswith("." + fop):
                    violations.append(f"Forbidden PyTorch shortcut `{fop}` (must implement in Triton!)")

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                target = dec.func if isinstance(dec, ast.Call) else dec
                dname = _resolve_chain(_dotted_name(target))
                if dname.endswith("lru_cache") or dname.endswith(".cache") or dname == "cache":
                    violations.append(f"Forbidden memoization decorator: @{dname}")

    if triton_kernels and not has_grid_launch:
        violations.append(
            "Defined @triton.jit kernel(s) but found no Triton grid launch `kernel[grid](...)`"
        )

    dedup_v = tuple(dict.fromkeys(violations))
    dedup_w = tuple(dict.fromkeys(warnings))
    return KernelASTAuditResult(
        ok=len(dedup_v) == 0,
        violations=dedup_v,
        warnings=dedup_w,
        triton_kernel_names=tuple(triton_kernels),
        has_triton_op=has_triton_op,
        has_grid_launch=has_grid_launch,
    )


# ---------------------------------------------------------------------------
# osu!-Style Weighted Accuracy, Hit Judgements (300/100/50/Miss) & PP Engine
# ---------------------------------------------------------------------------

TIER_STAR_RATINGS: dict[str, float] = {
    "L1_elementwise": 2.0,
    "L2_fused_reduction": 3.5,
    "L3_sequence_moe_attn": 5.5,
    "L4_model1_sealed": 7.0,
}

_OSU_HIT_VALUE: dict[str, float] = {
    "300": 1.0,
    "100": 1.0 / 3.0,
    "50": 1.0 / 6.0,
    "Miss": 0.0,
}


@dataclass(frozen=True)
class OsuScoreBreakdown:
    """osu!-style weighted accuracy, hit judgements (`300/100/50/Miss`), grade, and PP."""

    accuracy: float  # [0.0, 1.0] weighted hit accuracy across all 8 KernelGym pillars
    grade: str  # SS | S | A | B | C | D | F
    full_combo: bool  # True iff zero correctness/safety/determinism misses with real Triton launches
    hits_300: int
    hits_100: int
    hits_50: int
    misses: int
    star_rating: float
    raw_pp: float
    judgements: dict[str, str] = field(default_factory=dict)


def compute_osu_weighted_pp(raw_pps: Sequence[float], *, decay: float = 0.95) -> float:
    """Compute classic osu! geometric-decay weighted total PP: `sum_k decay^(k-1) * pp_(k)`.

    Sorts individual task/turn scores descending so top breakthroughs carry the highest weight
    while consistent breadth across tasks compounds smoothly via the geometric tail.
    """
    vals = sorted((float(x) for x in raw_pps if math.isfinite(x) and x > 0.0), reverse=True)
    if not vals:
        return 0.0
    total = 0.0
    w = 1.0
    for v in vals:
        total += w * v
        w *= float(decay)
    return round(total, 4)


def compute_osu_kernel_score(
    *,
    ast_ok: bool,
    ran_ok: bool,
    fwd_passed: bool,
    bwd_passed: bool,
    require_backward: bool,
    triton_fwd_launches: int,
    triton_bwd_launches: int,
    fwd_cos_sim: float = 0.0,
    bwd_cos_sim: float = 0.0,
    fwd_max_abs_err: float = float("inf"),
    bwd_max_abs_err: float = float("inf"),
    atol: float = 2e-2,
    pow2_ok: bool = False,
    non_pow2_ok: bool = False,
    strided_ok: bool = False,
    stress_ok: bool = True,
    inputs_unmutated_ok: bool = True,
    determinism_ok: bool = True,
    speedup_vs_compile: float = 0.0,
    speedup_vs_eager: float = 0.0,
    hbm_roofline_pct: float = 0.0,
    vram_saving_pct: float = 0.0,
    max_reg_spills: int = 0,
    compile_compatible: bool | None = None,
    tier: str = "L1_elementwise",
    repetition_penalty: bool = False,
) -> tuple[float, bool, str, OsuScoreBreakdown]:
    """Compute osu!-style weighted RLVR reward + `(passed, stage_reached, OsuScoreBreakdown)`.

    Mechanics:
      - Evaluates 8 weighted verification pillars with osu! hit judgements (`300=1.0, 100=1/3,
        50=1/6, Miss=0.0`) -> weighted `osu_accuracy in [0, 1]`.
      - **Combo Break (not FC):** Any crash/cheat scores `0.00` (`F`); a real Triton launch with
        partial hits scores `0.10 + 0.45 * (osu_accuracy ** 1.5)` (`D` / `C`, strictly `<= 0.55`).
      - **Full Combo (`FC`, `passed=True`):** All correctness, strided, stress, immutability,
        determinism, and Triton launch gates pass. Reward combines osu!'s sharp accuracy curve
        `acc_factor = 0.80 + 0.25 * (osu_accuracy ** 3.0)` (`1.05x` at `100%` SS precision & 0 spills!)
        multiplied by the smooth speed/roofline/VRAM curve (`>= 0.65`, anchored near `1.00` at
        `1.0x torch.compile`, climbing smoothly past `3.5+` for `2x-3x` kernels).
      - **Grades:** `SS` (FC, `>=99%` acc, `0` spills, `>=1.50x`), `S` (FC, `>=1.15x`),
        `A` (FC, `>=0.95x`), `B` (FC, `<0.95x`), `C` (`osu_acc >= 0.50`), `D` (ran real Triton),
        `F` (crash/cheat/repetition).
    """
    stars = float(TIER_STAR_RATINGS.get(tier, 2.5))

    def _fail_bd(stage: str, base_r: float = 0.0, grade: str = "F") -> tuple[float, bool, str, OsuScoreBreakdown]:
        return (
            base_r,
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
                raw_pp=round(base_r * stars, 4),
                judgements={},
            ),
        )

    if repetition_penalty:
        return _fail_bd("repetition_loop")
    if not ast_ok:
        return _fail_bd("ast_fail")
    if not ran_ok:
        # Only award tiny credit if a real Triton kernel actually compiled and launched before crashing
        # (never reward TypeError wrong-arity stubs!).
        if triton_fwd_launches >= 1:
            return _fail_bd("runtime_error", base_r=0.04)
        return _fail_bd("runtime_error", base_r=0.0)
    if triton_fwd_launches < 1:
        return _fail_bd("launch_cheat")
    if require_backward and bwd_passed and triton_bwd_launches < 1:
        return _fail_bd("launch_cheat", base_r=0.10, grade="D")

    # Anti-reward-hacking guard: if forward failed and output has near-zero cosine similarity (<0.30)
    # to reference_op (e.g., memorized wrong-task kernel or shape/tuple mismatch), block free regime/craft credit!
    wrong_math = (not fwd_passed) and (not math.isfinite(fwd_cos_sim) or fwd_cos_sim < 0.30)

    # 1. Assign osu! hit judgements (300 / 100 / 50 / Miss) to each of the 8 weighted pillars
    tight_tol = max(atol * 0.35, 1e-4)

    def _parity_hit(passed_flag: bool, max_err: float, cos_sim: float) -> str:
        if passed_flag:
            return "300" if (math.isfinite(max_err) and max_err <= tight_tol) else "100"
        if math.isfinite(cos_sim) and cos_sim >= 0.92:
            return "50"
        return "Miss"

    j_fwd = _parity_hit(fwd_passed, fwd_max_abs_err, fwd_cos_sim)
    j_bwd = _parity_hit(bwd_passed, bwd_max_abs_err, bwd_cos_sim) if require_backward else j_fwd
    j_pow2 = "300" if (pow2_ok and not wrong_math) else "Miss"
    j_non_pow2 = "300" if (non_pow2_ok and not wrong_math) else "Miss"
    j_strided = "300" if (strided_ok and not wrong_math) else "Miss"
    j_stress = "300" if (stress_ok and not wrong_math) else "Miss"
    if wrong_math:
        j_safety = "Miss"
        j_craft = "Miss"
    else:
        if inputs_unmutated_ok and determinism_ok:
            j_safety = "300"
        elif inputs_unmutated_ok:
            j_safety = "100"
        else:
            j_safety = "Miss"
        if max_reg_spills == 0:
            j_craft = "300"
        elif max_reg_spills <= 8:
            j_craft = "100"
        elif max_reg_spills <= 32:
            j_craft = "50"
        else:
            j_craft = "Miss"

    pillars: list[tuple[str, float, str]] = [
        ("fwd", 0.22, j_fwd),
        ("bwd", 0.22, j_bwd),
        ("pow2", 0.10, j_pow2),
        ("non_pow2", 0.12, j_non_pow2),
        ("strided", 0.10, j_strided),
        ("stress", 0.10, j_stress),
        ("safety_determ", 0.08, j_safety),
        ("compiler_craft", 0.06, j_craft),
    ]
    judgements = {name: hit for name, _w, hit in pillars}
    acc = sum(w * _OSU_HIT_VALUE[hit] for _name, w, hit in pillars) / sum(w for _n, w, _h in pillars)
    h300 = sum(1 for _n, _w, h in pillars if h == "300")
    h100 = sum(1 for _n, _w, h in pillars if h == "100")
    h50 = sum(1 for _n, _w, h in pillars if h == "50")
    hmiss = sum(1 for _n, _w, h in pillars if h == "Miss")

    if not inputs_unmutated_ok:
        bd = OsuScoreBreakdown(
            accuracy=round(acc, 4),
            grade="F",
            full_combo=False,
            hits_300=h300,
            hits_100=h100,
            hits_50=h50,
            misses=hmiss,
            star_rating=stars,
            raw_pp=round(0.05 * stars, 4),
            judgements=judgements,
        )
        return 0.05, False, "input_mutated", bd

    parity_ok = fwd_passed and (bwd_passed if require_backward else True)
    full_combo = parity_ok and determinism_ok and stress_ok

    if not full_combo:
        # Combo break: smooth osu! weighted accuracy shaping strictly below FC floor (0.65)
        if not parity_ok:
            stage = "parity_fail"
            if wrong_math:
                # Strictly below DAPO min_reward_span (0.02) so wrong-task memorized kernels never gain advantage over syntax/compile errors!
                r_val = 0.01
                grade = "F"
            else:
                r_val = min(0.53, 0.10 + 0.43 * (acc**1.5))
                grade = "C" if acc >= 0.45 else "D"
        elif not determinism_ok:
            stage = "nondeterministic"
            r_val = min(0.50, 0.25 + 0.25 * acc)
            grade = "C" if acc >= 0.45 else "D"
        else:
            stage = "stress_fail"
            r_val = min(0.58, 0.35 + 0.23 * acc)
            grade = "C" if acc >= 0.45 else "D"
        r_round = round(r_val, 4)
        bd = OsuScoreBreakdown(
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
        )
        return r_round, False, stage, bd

    # Full Combo (FC)! Combine osu! accuracy^3 sharpness with speed/roofline/VRAM PP
    spd = speedup_vs_compile if speedup_vs_compile > 0.0 else speedup_vs_eager
    if spd <= 0.0 or not math.isfinite(spd):
        perf_term = 0.0
    else:
        perf_term = max(-0.35, min(2.50, 1.50 * math.log2(max(spd, 1e-3))))
    vram_bonus = 0.15 if (vram_saving_pct >= 20.0 and spd >= 0.95) else (0.05 if vram_saving_pct >= 10.0 else 0.0)
    roofline_bonus = 0.08 if (hbm_roofline_pct >= 50.0 and spd >= 1.0) else 0.0
    compile_bonus = 0.05 if compile_compatible is True else 0.0

    # Sharp osu! accuracy weighting: 100% SS accuracy gets 1.00x (clean anchor!), loose/spilling FC scaled down
    acc_mult = 0.85 + 0.15 * (acc**3.0)
    raw_speed_score = max(0.65, 1.00 + perf_term + vram_bonus + roofline_bonus + compile_bonus)
    total = round(max(0.65, raw_speed_score * acc_mult), 4)

    if acc >= 0.99 and max_reg_spills == 0 and spd >= 1.50:
        grade = "SS"
    elif max_reg_spills == 0 and spd >= 1.15:
        grade = "S"
    elif spd >= 0.95:
        grade = "A"
    else:
        grade = "B"

    bd = OsuScoreBreakdown(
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
    )
    return total, True, "passed", bd


def compute_kernel_reward(
    *,
    ast_ok: bool,
    ran_ok: bool,
    fwd_passed: bool,
    bwd_passed: bool,
    require_backward: bool,
    triton_fwd_launches: int,
    triton_bwd_launches: int,
    fwd_cos_sim: float = 0.0,
    bwd_cos_sim: float = 0.0,
    fwd_max_abs_err: float = 0.0,
    bwd_max_abs_err: float = 0.0,
    atol: float = 2e-2,
    pow2_ok: bool = False,
    non_pow2_ok: bool | None = None,
    strided_ok: bool | None = None,
    stress_ok: bool = True,
    inputs_unmutated_ok: bool = True,
    determinism_ok: bool = True,
    speedup_vs_compile: float = 0.0,
    speedup_vs_eager: float = 0.0,
    hbm_roofline_pct: float = 0.0,
    vram_saving_pct: float = 0.0,
    max_reg_spills: int = 0,
    compile_compatible: bool | None = None,
    tier: str = "L1_elementwise",
    repetition_penalty: bool = False,
) -> tuple[float, bool, str]:
    """Compute scalar osu!-weighted RLVR reward + `(passed, stage_reached)`."""
    parity_ok = fwd_passed and (bwd_passed if require_backward else True)
    eff_pow2 = True if (parity_ok and not pow2_ok) else pow2_ok
    eff_non_pow2 = parity_ok if non_pow2_ok is None else non_pow2_ok
    eff_strided = parity_ok if strided_ok is None else strided_ok
    reward, passed, stage, _bd = compute_osu_kernel_score(
        ast_ok=ast_ok,
        ran_ok=ran_ok,
        fwd_passed=fwd_passed,
        bwd_passed=bwd_passed,
        require_backward=require_backward,
        triton_fwd_launches=triton_fwd_launches,
        triton_bwd_launches=triton_bwd_launches,
        fwd_cos_sim=fwd_cos_sim,
        bwd_cos_sim=bwd_cos_sim,
        fwd_max_abs_err=fwd_max_abs_err,
        bwd_max_abs_err=bwd_max_abs_err,
        atol=atol,
        pow2_ok=eff_pow2,
        non_pow2_ok=eff_non_pow2,
        strided_ok=eff_strided,
        stress_ok=stress_ok,
        inputs_unmutated_ok=inputs_unmutated_ok,
        determinism_ok=determinism_ok,
        speedup_vs_compile=speedup_vs_compile,
        speedup_vs_eager=speedup_vs_eager,
        hbm_roofline_pct=hbm_roofline_pct,
        vram_saving_pct=vram_saving_pct,
        max_reg_spills=max_reg_spills,
        compile_compatible=compile_compatible,
        tier=tier,
        repetition_penalty=repetition_penalty,
    )
    return reward, passed, stage


# ---------------------------------------------------------------------------
# Prompt & Multi-Turn Profiler Feedback Formatting
# ---------------------------------------------------------------------------


_ONE_SHOT_TRITON_EXAMPLE = '''Example format (tiny fused `silu_mul(a, b) = (a * sigmoid(a)) * b` fwd+bwd in Triton):
<think>
Memory-bound elementwise op: fuse `a * sigmoid(a) * b` in FP32 registers in 1 pass, guard tail with `offs < n`, save `(a, b)` for exact Triton backward.
</think>
```python
import torch
import triton
import triton.language as tl

@triton.jit
def _silu_mul_fwd_k(a_ptr, b_ptr, y_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    a = tl.load(a_ptr + offs, mask=m, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=m, other=0.0).to(tl.float32)
    y = a * tl.sigmoid(a) * b
    tl.store(y_ptr + offs, y.to(y_ptr.dtype.element_ty), mask=m)

@triton.jit
def _silu_mul_bwd_k(a_ptr, b_ptr, dy_ptr, da_ptr, db_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    a = tl.load(a_ptr + offs, mask=m, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=m, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + offs, mask=m, other=0.0).to(tl.float32)
    s = tl.sigmoid(a)
    silu = a * s
    da = dy * b * (s + silu * (1.0 - s))
    db = dy * silu
    tl.store(da_ptr + offs, da.to(da_ptr.dtype.element_ty), mask=m)
    tl.store(db_ptr + offs, db.to(db_ptr.dtype.element_ty), mask=m)

class _SiLUMulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        ac, bc = a.contiguous(), b.contiguous()
        y = torch.empty_like(ac)
        n = ac.numel()
        _silu_mul_fwd_k[(triton.cdiv(n, 1024),)](ac, bc, y, n, BLOCK=1024, num_warps=4)
        ctx.save_for_backward(ac, bc)
        return y

    @staticmethod
    def backward(ctx, dy):
        ac, bc = ctx.saved_tensors
        dyc = dy.contiguous()
        da, db = torch.empty_like(ac), torch.empty_like(bc)
        n = ac.numel()
        _silu_mul_bwd_k[(triton.cdiv(n, 1024),)](ac, bc, dyc, da, db, n, BLOCK=1024, num_warps=4)
        return da, db

def triton_op(a, b):
    return _SiLUMulFn.apply(a, b)
```
'''


def format_kernel_prompt(
    task: KernelTaskSpec,
    hw: GPUHardwareProfile,
    *,
    include_think_tags: bool = True,
    include_one_shot_example: bool = False,
) -> str:
    """Build hardware-aware system + user prompt for one Triton kernel task."""
    bwd_req = (
        "You MUST implement BOTH forward AND backward passes in Triton (via `torch.autograd.Function` "
        "or `@torch.library.custom_op` + `register_autograd`) so every differentiable input receives "
        "exact gradients without falling back to eager PyTorch for the fused op."
        if task.require_backward
        else "Forward pass only is required (`require_backward=False`)."
    )
    forbid_line = (
        f"Forbidden PyTorch shortcuts: {', '.join(f'`{x}`' for x in task.forbidden_ops)}.\n"
        if task.forbidden_ops
        else ""
    )
    think_line = (
        "Reason concisely inside `<think>...</think>` about memory coalescing, tiling, shared memory, "
        "register pressure (zero spills), boundary masking, and FP32 numerical stability, then emit one "
        "complete Python code block (```python ... ```)."
        if include_think_tags
        else "Emit one complete Python code block (```python ... ```)."
    )
    hint_line = f"Hardware/Math Hints: {task.hints}\n" if task.hints else ""
    ex_block = f"\n{_ONE_SHOT_TRITON_EXAMPLE}\nNow solve the target task below:\n" if include_one_shot_example else ""
    return (
        f"{hw.prompt_header()}\n"
        f"{ex_block}"
        f"Task [{task.task_id}] ({task.tier}): {task.name}\n"
        f"Objective: {task.description}\n"
        f"Benchmark shape: {task.bench_shape} | dtype: {task.dtype}\n"
        f"Contract: Write a self-contained Python module defining `@triton.jit` kernel(s) and an entry "
        f"function `def triton_op(*args):` matching `reference_op(*args)` on power-of-2 shapes, "
        f"non-power-of-2 tails, strided/transposed views, and extreme-magnitude inputs without mutating inputs.\n"
        f"{bwd_req}\n"
        f"{forbid_line}"
        f"{hint_line}"
        f"{think_line}\n\n"
        f"Reference PyTorch specification:\n"
        f"```python\n{task.reference_code.strip()}\n```\n\nSolution:\n"
    )


def _format_regime_matrix(result: KernelVerifyResult) -> str:
    def _tag(flag: bool) -> str:
        return "PASS" if flag else "FAIL"

    return (
        f"Regimes: pow2={_tag(result.pow2_ok)} | non_pow2={_tag(result.non_pow2_ok)} | "
        f"strided={_tag(result.strided_ok)} | stress={_tag(result.stress_ok)} | "
        f"immut={_tag(result.inputs_unmutated_ok)} | determ={_tag(result.determinism_ok)}"
    )


def format_kernel_feedback(result: KernelVerifyResult, *, turn_idx: int, max_turns: int) -> str:
    """Format rich 8-channel compiler, localized-parity, osu!-graded, and roofline feedback for Turn `t+1`."""
    fc_tag = "FC" if result.osu_full_combo else "ComboBreak"
    hdr = (
        f"[KernelGym Turn {turn_idx}/{max_turns} | Grade={result.osu_grade} ({fc_tag}, "
        f"osu_acc={result.osu_accuracy * 100:.1f}%, pp={result.osu_raw_pp:.2f}) | "
        f"stage={result.stage_reached} | reward={result.reward:.3f}]"
    )
    if result.stage_reached in ("ast_fail", "syntax_error", "runtime_error", "launch_cheat", "repetition_loop"):
        err = result.error_message.strip()
        if len(err) > 900:
            err = err[:450] + "\n...\n" + err[-400:]
        return (
            f"{hdr}\n"
            f"Execution failed (triton_fwd_launches={result.triton_fwd_launches}, "
            f"triton_bwd_launches={result.triton_bwd_launches}).\n"
            f"Error:\n{err}\n"
            f"Fix the bug and emit an improved complete ```python ... ``` module."
        )

    regimes = _format_regime_matrix(result)
    hits_line = (
        "Hits (300/100/50/Miss): " + " | ".join(f"{k}={v}" for k, v in result.osu_judgements.items())
        if result.osu_judgements
        else ""
    )

    if result.stage_reached == "input_mutated":
        return (
            f"{hdr}\n{regimes}\n"
            f"Input immutability FAILED: `triton_op` modified one or more input tensors in-place. "
            f"{result.error_message[:300]}\n"
            f"Write results into freshly allocated output buffers and emit a corrected ```python ... ``` module."
        )

    if result.stage_reached == "nondeterministic":
        return (
            f"{hdr}\n{regimes}\n"
            f"Determinism check FAILED: two consecutive runs on identical inputs produced differing outputs/grads "
            f"({result.error_message[:300]}). Check for uninitialized `torch.empty` tail memory or racy `tl.atomic_add`.\n"
            f"Fix the race/initialization bug and emit an updated ```python ... ``` module."
        )

    if not result.passed:
        lines = [
            hdr,
            regimes,
            (
                f"Accuracy: fwd_ok={result.fwd_passed} (max_abs={result.fwd_max_abs_err:.3e}, "
                f"rel_l2={result.fwd_rel_l2_err:.3e}, cos={result.fwd_cos_sim:.6f}) | "
                f"bwd_ok={result.bwd_passed} (max_abs={result.bwd_max_abs_err:.3e}, "
                f"rel_l2={result.bwd_rel_l2_err:.3e}, cos={result.bwd_cos_sim:.6f}) | "
                f"nan_inf={result.nan_inf_count} | launches=(fwd={result.triton_fwd_launches}, bwd={result.triton_bwd_launches})."
            ),
        ]
        if hits_line:
            lines.insert(2, hits_line)
        if result.bwd_per_input:
            grad_parts = [
                f"in[{g['input_idx']}]:{'PASS' if g['ok'] else 'FAIL'}(cos={g['cos']:.4f},max={g['max_abs']:.2e})"
                for g in result.bwd_per_input
            ]
            lines.append("Per-input grad status: " + " | ".join(grad_parts))
        if result.worst_error_detail:
            wd = result.worst_error_detail
            loc_tag = "BOUNDARY/TAIL MASK BUG" if wd.get("is_boundary") else "INTERIOR MATH/ACCUM BUG"
            lines.append(
                f"Localized diagnosis [{loc_tag}]: {wd.get('slot', '?')} at coord={wd.get('worst_coord')} "
                f"of shape={wd.get('shape')} (ref={wd.get('ref_val')}, cand={wd.get('cand_val')})."
            )
        if result.error_message:
            lines.append(f"Details: {result.error_message[:450]}")
        if result.stage_reached == "stress_fail":
            lines.append(
                "Standard & strided shapes PASSED, but extreme-magnitude/near-zero stress test FAILED! "
                "Fix FP32 overflow/underflow (`exp`/`tanh`/`rsqrt` eps or clamping) and emit a complete ```python ... ``` module."
            )
        else:
            lines.append("Fix the diagnosed bug in FP32 and emit an updated complete ```python ... ``` module.")
        return "\n".join(lines)

    # Passed! Emit full profiler + compiler IR + roofline optimization guidance
    split_str = (
        f" (fwd={result.fwd_ms:.3f} ms, bwd={result.bwd_ms:.3f} ms)"
        if result.bwd_ms > 0.0
        else (f" (fwd={result.fwd_ms:.3f} ms)" if result.fwd_ms > 0.0 else "")
    )
    compiler_line = (
        f"Compiler IR/PTX: max_regs={result.max_regs}, reg_spills={result.max_reg_spills}, "
        f"shared_mem={result.max_shared_bytes / 1024.0:.1f} KB ({result.smem_util_pct:.1f}% SM limit)."
    )
    roofline_line = (
        f"Roofline: {result.achieved_hbm_gbps:.0f} GB/s ({result.hbm_roofline_pct:.1f}% HBM peak) | "
        f"Bottleneck={result.bottleneck_tag or 'balanced'}."
    )
    advice = "Optimize tiling, vectorization, memory coalescing, and `num_warps`/`num_stages`"
    if result.max_reg_spills > 0:
        advice = f"CRITICAL: eliminate {result.max_reg_spills} local-memory register spills (reduce tile size or adjust `num_warps`)"
    elif result.bottleneck_tag == "backward_dominated":
        advice = "Backward dominates latency — fuse backward reductions, cache cheap scalars from fwd, and eliminate atomics"
    elif result.bottleneck_tag == "launch_overhead_bound":
        advice = "Kernel is launch-latency-bound — fuse sub-kernels and increase work per CTA / persistent grid"
    elif result.bottleneck_tag == "underutilized_hbm":
        advice = "Low HBM utilization — eliminate redundant memory passes, vectorize inner-dim loads, and tune `BLOCK_SIZE`/`num_warps`"

    compat_line = (
        f" | torch.compile(fullgraph=True)={'PASS' if result.compile_compatible else 'GRAPH_BREAK'}"
        if result.compile_compatible is not None
        else ""
    )
    return (
        f"{hdr}\n{regimes}{compat_line}\n"
        + (f"{hits_line}\n" if hits_line else "")
        + f"PARITY PASSED! fwd_max={result.fwd_max_abs_err:.2e} (cos={result.fwd_cos_sim:.6f}), "
        f"bwd_max={result.bwd_max_abs_err:.2e} (cos={result.bwd_cos_sim:.6f}).\n"
        f"Benchmark (L2-flushed): candidate={result.cand_ms:.3f} ms{split_str} vs "
        f"torch.compile={result.compile_ms:.3f} ms ({result.speedup_vs_compile:.2f}x) vs "
        f"eager={result.eager_ms:.3f} ms ({result.speedup_vs_eager:.2f}x) | "
        f"peak VRAM={result.cand_peak_mb:.1f} MB vs compile={result.compile_peak_mb:.1f} MB ({result.vram_saving_pct:+.1f}%).\n"
        f"{roofline_line}\n"
        f"{compiler_line}\n"
        f"Next step: {advice}, then emit a faster complete ```python ... ``` module."
    )


# ---------------------------------------------------------------------------
# Isolated Subprocess GPU Worker (Zero Parent CUDA-Context Risk!)
# ---------------------------------------------------------------------------

_KERNEL_SANDBOX_WORKER_SCRIPT = r'''
import json
import math
import os
import sys
import traceback
from pathlib import Path

payload_path = Path(sys.argv[1])
payload = json.loads(payload_path.read_text(encoding="utf-8"))

out = {
    "ran_ok": False,
    "fwd_passed": False,
    "bwd_passed": False,
    "pow2_ok": True,
    "non_pow2_ok": True,
    "strided_ok": True,
    "stress_ok": True,
    "inputs_unmutated_ok": True,
    "determinism_ok": True,
    "fwd_max_abs_err": 1e9,
    "fwd_rel_l2_err": 1e9,
    "fwd_cos_sim": 0.0,
    "bwd_max_abs_err": 1e9,
    "bwd_rel_l2_err": 1e9,
    "bwd_cos_sim": 0.0,
    "nan_inf_count": 0,
    "triton_fwd_launches": 0,
    "triton_bwd_launches": 0,
    "cand_ms": 0.0,
    "fwd_ms": 0.0,
    "bwd_ms": 0.0,
    "eager_ms": 0.0,
    "compile_ms": 0.0,
    "speedup_vs_eager": 0.0,
    "speedup_vs_compile": 0.0,
    "achieved_hbm_gbps": 0.0,
    "hbm_roofline_pct": 0.0,
    "bottleneck_tag": "",
    "cand_peak_mb": 0.0,
    "compile_peak_mb": 0.0,
    "vram_saving_pct": 0.0,
    "max_regs": 0,
    "max_reg_spills": 0,
    "max_shared_bytes": 0,
    "smem_util_pct": 0.0,
    "compile_compatible": None,
    "error_message": "",
    "worst_error_detail": {},
    "bwd_per_input": [],
    "compiler_stats": {},
    "hardware": {},
}

try:
    import torch
    import triton

    if not torch.cuda.is_available():
        out["error_message"] = "CUDA device unavailable inside KernelGym worker"
        print("KERNEL_GYM_JSON:" + json.dumps(out))
        sys.exit(0)

    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    max_smem_bytes = int(
        getattr(props, "shared_memory_per_block_optin", getattr(props, "shared_memory_per_block", 49152))
    )
    peak_hbm_gbps = float(payload.get("peak_hbm_gbps", 1792.0))
    out["hardware"] = {
        "name": str(props.name),
        "sm_arch": f"sm_{props.major}{props.minor}",
        "num_sms": int(props.multi_processor_count),
        "max_smem_bytes": max_smem_bytes,
        "peak_hbm_gbps": peak_hbm_gbps,
    }
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    dtype = dtype_map[payload["dtype"]]
    req_bwd = bool(payload["require_backward"])
    atol = float(payload["atol"])
    rtol = float(payload["rtol"])
    min_cos = float(payload["min_cos_sim"])
    tier = str(payload.get("tier", ""))

    # 1. Load reference module from a real .py file (clean tracebacks + Triton/Inductor compatible)
    import importlib.util
    ref_file = payload_path.parent / "ref_mod.py"
    ref_file.write_text(payload["reference_code"], encoding="utf-8")
    ref_spec = importlib.util.spec_from_file_location("kernel_gym_ref", str(ref_file))
    ref_mod = importlib.util.module_from_spec(ref_spec)
    sys.modules["kernel_gym_ref"] = ref_mod
    ref_spec.loader.exec_module(ref_mod)
    reference_op = ref_mod.reference_op
    make_inputs = ref_mod.make_inputs

    # 2. Instrument Triton kernel launches + capture CompiledKernel compiler IR/PTX metadata
    launch_counter = [0]
    compiled_kernels = {}

    def _record_compiled(ret, fallback_name):
        if ret is None:
            return
        meta = getattr(ret, "metadata", None)
        kname = str(getattr(meta, "name", None) or getattr(ret, "name", None) or fallback_name)
        n_regs = int(getattr(ret, "n_regs", getattr(meta, "n_regs", 0)) or 0)
        n_spills = int(getattr(ret, "n_spills", getattr(meta, "n_spills", 0)) or 0)
        shared = int(getattr(meta, "shared", getattr(ret, "shared", 0)) or 0)
        num_warps = int(getattr(meta, "num_warps", getattr(ret, "num_warps", 0)) or 0)
        num_stages = int(getattr(meta, "num_stages", getattr(ret, "num_stages", 0)) or 0)
        prev = compiled_kernels.get(kname)
        if prev is None or n_spills > prev["n_spills"] or n_regs > prev["n_regs"]:
            compiled_kernels[kname] = {
                "name": kname,
                "n_regs": n_regs,
                "n_spills": n_spills,
                "shared_bytes": shared,
                "num_warps": num_warps,
                "num_stages": num_stages,
            }

    from triton.runtime.jit import JITFunction
    _orig_jit_getitem = JITFunction.__getitem__

    def _counted_jit_getitem(self, grid):
        runner = _orig_jit_getitem(self, grid)
        kname = getattr(self, "__name__", "triton_kernel")
        def _wrapped(*args, **kwargs):
            launch_counter[0] += 1
            ret = runner(*args, **kwargs)
            _record_compiled(ret, kname)
            return ret
        return _wrapped

    JITFunction.__getitem__ = _counted_jit_getitem
    try:
        from triton.runtime.autotuner import Autotuner
        _orig_auto_getitem = Autotuner.__getitem__
        def _counted_auto_getitem(self, grid):
            runner = _orig_auto_getitem(self, grid)
            kname = getattr(getattr(self, "fn", None), "__name__", "autotuned_kernel")
            def _wrapped(*args, **kwargs):
                launch_counter[0] += 1
                ret = runner(*args, **kwargs)
                _record_compiled(ret, kname)
                return ret
            return _wrapped
        Autotuner.__getitem__ = _counted_auto_getitem
    except Exception:
        pass

    # 3. Load candidate module from a real .py file (required by `@triton.jit` inspect.getsourcelines!)
    cand_file = payload_path.parent / "cand_mod.py"
    cand_file.write_text(payload["candidate_code"], encoding="utf-8")
    cand_spec = importlib.util.spec_from_file_location("kernel_gym_cand", str(cand_file))
    cand_mod = importlib.util.module_from_spec(cand_spec)
    sys.modules["kernel_gym_cand"] = cand_mod
    cand_spec.loader.exec_module(cand_mod)
    triton_op = cand_mod.triton_op

    def _as_tuple(x):
        return x if isinstance(x, tuple) else (x,)

    def _clone_inputs(inps, req_grad=False):
        cloned = []
        for t in inps:
            if isinstance(t, torch.Tensor):
                c = t.detach().clone()
                if req_grad and c.is_floating_point():
                    c.requires_grad_(True)
                cloned.append(c)
            else:
                cloned.append(t)
        return tuple(cloned)

    def _make_strided_copy(inps, req_grad=False):
        # 4D tensors -> realistic transposed layout (dim 1 <-> 2); 2D/3D -> non-contiguous outer stride
        out_l = []
        for t in inps:
            if isinstance(t, torch.Tensor) and t.is_floating_point():
                if t.ndim == 4 and t.shape[1] > 1 and t.shape[2] > 1:
                    v = t.detach().transpose(1, 2).contiguous().transpose(1, 2)
                elif t.ndim >= 2 and t.shape[0] >= 2:
                    pad = torch.empty((t.shape[0] * 2, *t.shape[1:]), device=t.device, dtype=t.dtype)
                    pad[::2].copy_(t)
                    v = pad[::2]
                else:
                    v = t.detach().clone()
                if req_grad:
                    v = v.detach().requires_grad_(True)
                out_l.append(v)
            elif isinstance(t, torch.Tensor):
                out_l.append(t.detach().clone())
            else:
                out_l.append(t)
        return tuple(out_l)

    def _scale_stress_inputs(inps, factor):
        out_l = []
        for t in inps:
            if isinstance(t, torch.Tensor) and t.is_floating_point():
                out_l.append((t.detach().float() * factor).to(t.dtype))
            elif isinstance(t, torch.Tensor):
                out_l.append(t.detach().clone())
            else:
                out_l.append(t)
        return tuple(out_l)

    def _is_pow2_shape(shape_cfg):
        return all((v > 0 and (v & (v - 1)) == 0) for v in shape_cfg.values())

    def _unravel(flat_idx, shape):
        coords = []
        rem = int(flat_idx)
        for dim in reversed(shape):
            coords.append(rem % max(1, dim))
            rem //= max(1, dim)
        return list(reversed(coords))

    def _compare_tensors(ref_t, cand_t, scale_atol=1.0):
        if ref_t.shape != cand_t.shape:
            return False, {
                "max_abs": float("inf"), "rel_l2": float("inf"), "cos": 0.0, "nan_inf": 0,
                "msg": f"Shape mismatch: expected {tuple(ref_t.shape)}, got {tuple(cand_t.shape)}",
                "worst_coord": None, "is_boundary": False, "shape": list(ref_t.shape),
            }
        rf = ref_t.detach().float()
        cf = cand_t.detach().float()
        fin = torch.isfinite(cf)
        nan_inf = int((~fin).sum().item())
        if nan_inf > 0:
            bad_flat = int((~fin).reshape(-1).nonzero(as_tuple=False)[0].item())
            coord = _unravel(bad_flat, tuple(ref_t.shape))
            is_bnd = any((d > 1 and (c == 0 or c >= d - 16)) for c, d in zip(coord, ref_t.shape))
            return False, {
                "max_abs": float("inf"), "rel_l2": float("inf"), "cos": 0.0, "nan_inf": nan_inf,
                "msg": f"{nan_inf} NaN/Inf values (first at coord={coord} of {tuple(ref_t.shape)})",
                "worst_coord": coord, "is_boundary": is_bnd, "shape": list(ref_t.shape),
                "ref_val": float(rf.reshape(-1)[bad_flat].item()), "cand_val": "NaN/Inf",
            }
        diff = (rf - cf).abs()
        if diff.numel() == 0:
            return True, {
                "max_abs": 0.0, "rel_l2": 0.0, "cos": 1.0, "nan_inf": 0, "msg": "",
                "worst_coord": None, "is_boundary": False, "shape": list(ref_t.shape),
            }
        flat_d = diff.reshape(-1)
        worst_flat = int(flat_d.argmax().item())
        max_abs = float(flat_d[worst_flat].item())
        coord = _unravel(worst_flat, tuple(ref_t.shape))
        ref_val = float(rf.reshape(-1)[worst_flat].item())
        cand_val = float(cf.reshape(-1)[worst_flat].item())
        is_bnd = any((d > 1 and (c >= d - 16 or (c == 0 and d > 32))) for c, d in zip(coord, ref_t.shape))
        rf1 = rf.reshape(-1)
        cf1 = cf.reshape(-1)
        r_norm = float(rf1.norm().item())
        c_norm = float(cf1.norm().item())
        rel_l2 = float(flat_d.norm().item()) / (r_norm + 1e-12)
        if r_norm < 1e-12 and c_norm < 1e-12:
            cos = 1.0
        elif r_norm < 1e-12 or c_norm < 1e-12:
            cos = 0.0
        else:
            cos = float((torch.dot(rf1, cf1) / (r_norm * c_norm + 1e-30)).item())
        eff_atol = atol * scale_atol
        ok = bool(torch.allclose(cf1, rf1, atol=eff_atol, rtol=rtol) and cos >= min_cos)
        loc = "BOUNDARY/TAIL" if is_bnd else "INTERIOR"
        msg = (
            ""
            if ok
            else f"{loc} err at coord={coord} of {tuple(ref_t.shape)} (ref={ref_val:+.4g}, cand={cand_val:+.4g}, max_abs={max_abs:.3e}, rel_l2={rel_l2:.3e}, cos={cos:.5f})"
        )
        return ok, {
            "max_abs": max_abs, "rel_l2": rel_l2, "cos": cos, "nan_inf": 0, "msg": msg,
            "worst_coord": coord, "is_boundary": is_bnd, "shape": list(ref_t.shape),
            "ref_val": round(ref_val, 6), "cand_val": round(cand_val, 6),
        }

    # 4. Multi-Regime Parity Suite (pow2 + non_pow2 + strided/transposed + extreme stress + immutability)
    worst_fwd_err = 0.0
    worst_fwd_rel_l2 = 0.0
    worst_fwd_cos = 1.0
    worst_bwd_err = 0.0
    worst_bwd_rel_l2 = 0.0
    worst_bwd_cos = 1.0
    total_nan_inf = 0
    all_fwd_ok = True
    all_bwd_ok = True
    pow2_ok = True
    non_pow2_ok = True
    strided_ok = True
    stress_ok = True
    saw_pow2 = False
    saw_non_pow2 = False
    saw_strided = False
    saw_stress = False
    inputs_unmutated_ok = True
    parity_msgs = []
    worst_detail = {}
    worst_detail_score = -1.0
    bwd_input_tracker = {}
    min_fwd_launches = 10**9
    min_bwd_launches = 10**9

    # Build explicit regime schedule: standard shapes -> strided -> stress_hi & stress_lo
    test_cases = []
    for i, s in enumerate(payload["parity_shapes"]):
        reg = "pow2" if _is_pow2_shape(s) else "non_pow2"
        test_cases.append((s, reg, False, 1.0, 101 + i * 37))
    if payload.get("check_strided", True) and payload["parity_shapes"]:
        test_cases.append((payload["parity_shapes"][0], "strided", True, 1.0, 709))
    if payload.get("check_stress", True) and payload["parity_shapes"]:
        test_cases.append((payload["parity_shapes"][0], "stress", False, 4.0, 919))
        test_cases.append((payload["parity_shapes"][0], "stress", False, 1e-3, 977))

    for shape_cfg, regime, use_strided, stress_scale, seed in test_cases:
        raw_inps = make_inputs(shape_cfg, dev, dtype, seed)
        if stress_scale != 1.0:
            raw_inps = _scale_stress_inputs(raw_inps, stress_scale)
        ref_inps = _clone_inputs(raw_inps, req_grad=req_bwd)
        cand_inps = _make_strided_copy(raw_inps, req_grad=req_bwd) if use_strided else _clone_inputs(raw_inps, req_grad=req_bwd)
        snap_inps = [t.detach().clone() if isinstance(t, torch.Tensor) else None for t in cand_inps]

        ref_outs = _as_tuple(reference_op(*ref_inps))
        torch.cuda.synchronize()
        # If extreme stress makes reference_op itself non-finite, skip that extreme scale cleanly
        if regime == "stress":
            if any(isinstance(ro, torch.Tensor) and not torch.isfinite(ro.float()).all() for ro in ref_outs):
                continue

        c0 = launch_counter[0]
        cand_outs = _as_tuple(triton_op(*cand_inps))
        torch.cuda.synchronize()
        if regime != "stress":
            min_fwd_launches = min(min_fwd_launches, launch_counter[0] - c0)

        # Input immutability check (Channel 4)
        for ii, (ci, sn) in enumerate(zip(cand_inps, snap_inps)):
            if sn is not None and not torch.equal(ci.detach(), sn):
                inputs_unmutated_ok = False
                parity_msgs.append(f"Input[{ii}] mutated in-place during forward ({regime}, shape={shape_cfg})")

        if len(ref_outs) != len(cand_outs):
            all_fwd_ok = False
            all_bwd_ok = False
            pow2_ok = False
            non_pow2_ok = False
            strided_ok = False
            stress_ok = False
            worst_fwd_cos = 0.0
            worst_bwd_cos = 0.0
            worst_fwd_err = float("inf")
            parity_msgs.append(f"Output tuple len mismatch: expected {len(ref_outs)}, got {len(cand_outs)}")
            break

        case_fwd_ok = True
        for oi, (ro, co) in enumerate(zip(ref_outs, cand_outs)):
            if not isinstance(ro, torch.Tensor):
                continue
            ref_max = float(ro.detach().float().abs().max().item()) if ro.numel() > 0 else 1.0
            s_atol = max(1.0, ref_max / 10.0) if regime == "stress" else 1.0
            ok, info = _compare_tensors(ro, co, scale_atol=s_atol)
            total_nan_inf += int(info["nan_inf"])
            if regime != "stress":
                worst_fwd_err = max(worst_fwd_err, float(info["max_abs"]))
                worst_fwd_rel_l2 = max(worst_fwd_rel_l2, float(info["rel_l2"]))
                worst_fwd_cos = min(worst_fwd_cos, float(info["cos"]))
            if not ok:
                case_fwd_ok = False
                slot = f"fwd[{oi}] ({regime}, scale={stress_scale})"
                parity_msgs.append(f"{slot} shape={shape_cfg}: {info['msg']}")
                sc = (1e6 if info["nan_inf"] > 0 else float(info["rel_l2"]))
                if sc > worst_detail_score:
                    worst_detail_score = sc
                    worst_detail = {"slot": slot, **info}

        case_bwd_ok = True
        if req_bwd:
            g_outs = []
            for ro in ref_outs:
                if isinstance(ro, torch.Tensor) and ro.requires_grad:
                    g = torch.Generator(device=dev).manual_seed(seed + 17)
                    g_outs.append(torch.randn(ro.shape, device=dev, dtype=ro.dtype, generator=g) * 0.1)
                else:
                    g_outs.append(None)

            ref_loss = sum((ro.float() * go.float()).sum() for ro, go in zip(ref_outs, g_outs) if go is not None)
            ref_loss.backward()
            if regime == "stress" and any(
                isinstance(ri, torch.Tensor) and ri.grad is not None and not torch.isfinite(ri.grad.float()).all()
                for ri in ref_inps
            ):
                if not case_fwd_ok:
                    stress_ok = False
                continue

            cand_loss = sum((co.float() * go.float()).sum() for co, go in zip(cand_outs, g_outs) if go is not None)
            if not isinstance(cand_loss, torch.Tensor) or not cand_loss.requires_grad:
                case_bwd_ok = False
                parity_msgs.append(f"bwd ({regime}): candidate output has requires_grad=False (missing autograd.Function backward)")
                for ii, ri in enumerate(ref_inps):
                    if isinstance(ri, torch.Tensor) and ri.requires_grad and ri.grad is not None:
                        bwd_input_tracker[ii] = {"input_idx": ii, "ok": False, "max_abs": float("inf"), "cos": 0.0}
            else:
                c1 = launch_counter[0]
                cand_loss.backward()
                torch.cuda.synchronize()
                if regime != "stress":
                    min_bwd_launches = min(min_bwd_launches, launch_counter[0] - c1)

                for ii, (ri, ci) in enumerate(zip(ref_inps, cand_inps)):
                    if isinstance(ri, torch.Tensor) and ri.requires_grad:
                        if ri.grad is None:
                            continue
                        if ci.grad is None:
                            case_bwd_ok = False
                            parity_msgs.append(f"bwd input[{ii}] missing .grad (None)")
                            bwd_input_tracker[ii] = {"input_idx": ii, "ok": False, "max_abs": float("inf"), "cos": 0.0}
                            continue
                        g_max = float(ri.grad.detach().float().abs().max().item()) if ri.grad.numel() > 0 else 1.0
                        s_atol = max(1.0, g_max / 10.0) if regime == "stress" else 1.0
                        ok, info = _compare_tensors(ri.grad, ci.grad, scale_atol=s_atol)
                        total_nan_inf += int(info["nan_inf"])
                        if regime != "stress":
                            worst_bwd_err = max(worst_bwd_err, float(info["max_abs"]))
                            worst_bwd_rel_l2 = max(worst_bwd_rel_l2, float(info["rel_l2"]))
                            worst_bwd_cos = min(worst_bwd_cos, float(info["cos"]))
                            prev = bwd_input_tracker.get(ii)
                            if prev is None:
                                bwd_input_tracker[ii] = {
                                    "input_idx": ii, "ok": ok, "max_abs": float(info["max_abs"]), "cos": float(info["cos"])
                                }
                            else:
                                prev["ok"] = bool(prev["ok"] and ok)
                                prev["max_abs"] = max(prev["max_abs"], float(info["max_abs"]))
                                prev["cos"] = min(prev["cos"], float(info["cos"]))
                        if not ok:
                            case_bwd_ok = False
                            slot = f"bwd[in_{ii}] ({regime}, scale={stress_scale})"
                            parity_msgs.append(f"{slot} shape={shape_cfg}: {info['msg']}")
                            sc = (1e6 if info["nan_inf"] > 0 else float(info["rel_l2"]))
                            if sc > worst_detail_score:
                                worst_detail_score = sc
                                worst_detail = {"slot": slot, **info}

        case_ok = case_fwd_ok and (case_bwd_ok if req_bwd else True)
        if regime == "pow2":
            saw_pow2 = True
            pow2_ok = pow2_ok and case_ok
        elif regime == "non_pow2":
            saw_non_pow2 = True
            non_pow2_ok = non_pow2_ok and case_ok
        elif regime == "strided":
            saw_strided = True
            strided_ok = strided_ok and case_ok
        elif regime == "stress":
            saw_stress = True
            stress_ok = stress_ok and case_ok

        if regime != "stress":
            all_fwd_ok = all_fwd_ok and case_fwd_ok
            all_bwd_ok = all_bwd_ok and case_bwd_ok

    # Any regime not explicitly evaluated inherits overall correctness (never free True on failing kernels!)
    overall_std_ok = bool(all_fwd_ok and (all_bwd_ok if req_bwd else True))
    if not saw_pow2:
        pow2_ok = overall_std_ok
    if not saw_non_pow2:
        non_pow2_ok = overall_std_ok
    if not saw_strided:
        strided_ok = overall_std_ok
    if not saw_stress:
        stress_ok = overall_std_ok

    # 5. Determinism / Race-Condition Check (Channel 5)
    determinism_ok = True
    if all_fwd_ok and (all_bwd_ok or not req_bwd) and payload["parity_shapes"]:
        d_inps_a = _clone_inputs(make_inputs(payload["parity_shapes"][0], dev, dtype, 313), req_grad=req_bwd)
        d_inps_b = _clone_inputs(d_inps_a, req_grad=req_bwd)
        oa = _as_tuple(triton_op(*d_inps_a))
        ob = _as_tuple(triton_op(*d_inps_b))
        torch.cuda.synchronize()
        for x1, x2 in zip(oa, ob):
            if isinstance(x1, torch.Tensor) and not torch.allclose(x1.float(), x2.float(), atol=1e-4, rtol=1e-4):
                determinism_ok = False
                parity_msgs.append("Forward output differed across 2 identical runs (uninitialized memory or atomic race)")
                break
        if determinism_ok and req_bwd:
            gs = [
                torch.ones_like(x1) * 0.05 if (isinstance(x1, torch.Tensor) and x1.requires_grad) else None
                for x1 in oa
            ]
            sum((x.float() * g.float()).sum() for x, g in zip(oa, gs) if g is not None).backward()
            sum((x.float() * g.float()).sum() for x, g in zip(ob, gs) if g is not None).backward()
            torch.cuda.synchronize()
            for ia, ib in zip(d_inps_a, d_inps_b):
                if isinstance(ia, torch.Tensor) and ia.grad is not None and ib.grad is not None:
                    if not torch.allclose(ia.grad.float(), ib.grad.float(), atol=1e-3, rtol=1e-3):
                        determinism_ok = False
                        parity_msgs.append("Backward grad differed across 2 identical runs (atomic race or stale scratch)")
                        break

    # Summarize compiler IR/PTX stats collected so far (Channel 6)
    k_list = list(compiled_kernels.values())
    max_regs = max((k["n_regs"] for k in k_list), default=0)
    max_spills = max((k["n_spills"] for k in k_list), default=0)
    max_shared = max((k["shared_bytes"] for k in k_list), default=0)
    smem_pct = round(100.0 * max_shared / max(1, max_smem_bytes), 2)

    out["ran_ok"] = True
    out["fwd_passed"] = bool(all_fwd_ok)
    out["bwd_passed"] = bool(all_bwd_ok) if req_bwd else True
    out["pow2_ok"] = bool(pow2_ok)
    out["non_pow2_ok"] = bool(non_pow2_ok)
    out["strided_ok"] = bool(strided_ok)
    out["stress_ok"] = bool(stress_ok)
    out["inputs_unmutated_ok"] = bool(inputs_unmutated_ok)
    out["determinism_ok"] = bool(determinism_ok)
    out["fwd_max_abs_err"] = float(worst_fwd_err)
    out["fwd_rel_l2_err"] = float(worst_fwd_rel_l2)
    out["fwd_cos_sim"] = float(worst_fwd_cos)
    out["bwd_max_abs_err"] = float(worst_bwd_err) if req_bwd else 0.0
    out["bwd_rel_l2_err"] = float(worst_bwd_rel_l2) if req_bwd else 0.0
    out["bwd_cos_sim"] = float(worst_bwd_cos) if req_bwd else 1.0
    out["nan_inf_count"] = int(total_nan_inf)
    out["triton_fwd_launches"] = int(0 if min_fwd_launches == 10**9 else min_fwd_launches)
    out["triton_bwd_launches"] = int(0 if min_bwd_launches == 10**9 else min_bwd_launches)
    out["max_regs"] = int(max_regs)
    out["max_reg_spills"] = int(max_spills)
    out["max_shared_bytes"] = int(max_shared)
    out["smem_util_pct"] = float(smem_pct)
    out["bwd_per_input"] = [bwd_input_tracker[k] for k in sorted(bwd_input_tracker)]
    out["worst_error_detail"] = worst_detail
    out["compiler_stats"] = {"kernels": k_list, "n_unique_kernels": len(k_list)}
    if parity_msgs:
        out["error_message"] = " | ".join(parity_msgs[:4])

    # 6. Split Forward/Backward L2-Flushed Benchmarking & Roofline Analysis (Channel 7)
    all_strict_ok = (
        out["fwd_passed"]
        and out["bwd_passed"]
        and out["stress_ok"]
        and out["inputs_unmutated_ok"]
        and out["determinism_ok"]
        and out["triton_fwd_launches"] >= 1
    )
    if all_strict_ok:
        bench_shape = payload["bench_shape"]
        base_inps = make_inputs(bench_shape, dev, dtype, 42)
        ref_check_outs = _as_tuple(reference_op(*_clone_inputs(base_inps, req_grad=req_bwd)))
        bench_grads = [
            torch.randn_like(ro) * 0.1 if (isinstance(ro, torch.Tensor) and ro.requires_grad) else None
            for ro in ref_check_outs
        ]
        flush_buf = torch.empty(128 * 1024 * 1024, dtype=torch.int8, device=dev)

        # Minimum algorithmic HBM bytes moved across inputs, outputs, and gradients
        inp_bytes = sum(t.numel() * t.element_size() for t in base_inps if isinstance(t, torch.Tensor))
        out_bytes = sum(t.numel() * t.element_size() for t in ref_check_outs if isinstance(t, torch.Tensor))
        diff_inp_bytes = sum(
            t.numel() * t.element_size() for t in base_inps if isinstance(t, torch.Tensor) and t.is_floating_point()
        )
        diff_out_bytes = sum(
            t.numel() * t.element_size() for t in ref_check_outs if isinstance(t, torch.Tensor) and t.requires_grad
        )
        total_min_bytes = inp_bytes + out_bytes + ((inp_bytes + diff_out_bytes + diff_inp_bytes) if req_bwd else 0)

        def _time_fn(fn, iters=15, warmup=4, split_fwd_bwd=False):
            inps = _clone_inputs(base_inps, req_grad=req_bwd)
            def _step():
                for t in inps:
                    if isinstance(t, torch.Tensor) and t.grad is not None:
                        t.grad = None
                outs = _as_tuple(fn(*inps))
                if req_bwd:
                    loss = sum((o.float() * g.float()).sum() for o, g in zip(outs, bench_grads) if g is not None)
                    loss.backward()
            for _ in range(warmup):
                _step()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base_mem = torch.cuda.memory_allocated()
            tot_times, fwd_times, bwd_times = [], [], []
            for _ in range(iters):
                flush_buf.zero_()
                if split_fwd_bwd and req_bwd:
                    for t in inps:
                        if isinstance(t, torch.Tensor) and t.grad is not None:
                            t.grad = None
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e2 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    outs = _as_tuple(fn(*inps))
                    e1.record()
                    loss = sum((o.float() * g.float()).sum() for o, g in zip(outs, bench_grads) if g is not None)
                    loss.backward()
                    e2.record()
                    torch.cuda.synchronize()
                    f_t = float(e0.elapsed_time(e1))
                    b_t = float(e1.elapsed_time(e2))
                    fwd_times.append(f_t)
                    bwd_times.append(b_t)
                    tot_times.append(f_t + b_t)
                else:
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    _step()
                    e1.record()
                    torch.cuda.synchronize()
                    t_ms = float(e0.elapsed_time(e1))
                    tot_times.append(t_ms)
                    if split_fwd_bwd and not req_bwd:
                        fwd_times.append(t_ms)
            peak_mb = max(0.0, (torch.cuda.max_memory_allocated() - base_mem) / 1e6)
            tot_times.sort()
            fwd_med = sorted(fwd_times)[len(fwd_times) // 2] if fwd_times else 0.0
            bwd_med = sorted(bwd_times)[len(bwd_times) // 2] if bwd_times else 0.0
            return tot_times[len(tot_times) // 2], fwd_med, bwd_med, peak_mb

        # Load or compute cached eager & torch.compile baselines for this (task_hash, gpu_name)
        cache_dir = Path(payload["cache_dir"])
        cache_dir.mkdir(parents=True, exist_ok=True)
        gpu_slug = "".join(c if c.isalnum() else "_" for c in str(props.name))[:40]
        base_cache = cache_dir / f"{payload['task_id']}_{payload['spec_hash']}_{gpu_slug}.json"
        if base_cache.exists():
            bdata = json.loads(base_cache.read_text(encoding="utf-8"))
            eager_ms = float(bdata["eager_ms"])
            compile_ms = float(bdata["compile_ms"])
            compile_peak_mb = float(bdata["compile_peak_mb"])
        else:
            eager_ms, _, _, eager_peak_mb = _time_fn(reference_op)
            if "for t in range(" in payload["reference_code"]:
                # Sequential Python scan loops stall TorchInductor for minutes trying to unroll T steps
                compile_ms, compile_peak_mb = eager_ms, eager_peak_mb
            else:
                try:
                    compiled_ref = torch.compile(reference_op)
                    compile_ms, _, _, compile_peak_mb = _time_fn(compiled_ref)
                except Exception:
                    compile_ms, compile_peak_mb = eager_ms, eager_peak_mb
            base_cache.write_text(
                json.dumps({"eager_ms": eager_ms, "compile_ms": compile_ms, "compile_peak_mb": compile_peak_mb}),
                encoding="utf-8",
            )

        cand_ms, fwd_ms, bwd_ms, cand_peak_mb = _time_fn(triton_op, split_fwd_bwd=True)

        # Refresh compiler IR/PTX stats after benchmark shape compiled too
        k_list = list(compiled_kernels.values())
        max_regs = max((k["n_regs"] for k in k_list), default=max_regs)
        max_spills = max((k["n_spills"] for k in k_list), default=max_spills)
        max_shared = max((k["shared_bytes"] for k in k_list), default=max_shared)
        smem_pct = round(100.0 * max_shared / max(1, max_smem_bytes), 2)

        achieved_gbps = float(total_min_bytes) / max(cand_ms * 1e6, 1e-6)
        hbm_pct = round(100.0 * achieved_gbps / max(peak_hbm_gbps, 1.0), 2)

        # Auto-classify binding hardware bottleneck for multi-turn optimization feedback
        if max_spills > 0:
            btag = "register_spill_bound"
        elif cand_ms < 0.06 and hbm_pct < 35.0:
            btag = "launch_overhead_bound"
        elif req_bwd and fwd_ms > 0.0 and bwd_ms > 2.8 * fwd_ms:
            btag = "backward_dominated"
        elif "L3" in tier:
            btag = "compute_or_tiling_bound"
        elif hbm_pct >= 55.0:
            btag = "memory_bandwidth_bound"
        else:
            btag = "underutilized_hbm"

        out["cand_ms"] = round(cand_ms, 4)
        out["fwd_ms"] = round(fwd_ms, 4)
        out["bwd_ms"] = round(bwd_ms, 4)
        out["eager_ms"] = round(eager_ms, 4)
        out["compile_ms"] = round(compile_ms, 4)
        out["speedup_vs_eager"] = round(eager_ms / max(cand_ms, 1e-6), 4)
        out["speedup_vs_compile"] = round(compile_ms / max(cand_ms, 1e-6), 4)
        out["achieved_hbm_gbps"] = round(achieved_gbps, 1)
        out["hbm_roofline_pct"] = float(hbm_pct)
        out["bottleneck_tag"] = btag
        out["cand_peak_mb"] = round(cand_peak_mb, 2)
        out["compile_peak_mb"] = round(compile_peak_mb, 2)
        out["max_regs"] = int(max_regs)
        out["max_reg_spills"] = int(max_spills)
        out["max_shared_bytes"] = int(max_shared)
        out["smem_util_pct"] = float(smem_pct)
        out["compiler_stats"] = {"kernels": k_list, "n_unique_kernels": len(k_list)}
        if compile_peak_mb > 1.0:
            out["vram_saving_pct"] = round((1.0 - cand_peak_mb / compile_peak_mb) * 100.0, 2)

        # 7. Optional torch.compile(fullgraph=True) composability check (Channel 8)
        if payload.get("check_compile_compat", False):
            try:
                c_inps = _clone_inputs(make_inputs(payload["parity_shapes"][0], dev, dtype, 503), req_grad=req_bwd)
                c_fn = torch.compile(triton_op, fullgraph=True)
                c_outs = _as_tuple(c_fn(*c_inps))
                if req_bwd:
                    c_loss = sum(o.float().sum() for o in c_outs if isinstance(o, torch.Tensor) and o.requires_grad)
                    c_loss.backward()
                torch.cuda.synchronize()
                out["compile_compatible"] = True
            except Exception:
                out["compile_compatible"] = False

except Exception:
    out["error_message"] = traceback.format_exc()[-1800:]

print("KERNEL_GYM_JSON:" + json.dumps(out))
'''


class KernelGymVerifier:
    """Sandboxed 8-channel GPU Triton Kernel verifier implementing `model1.rl.envs.protocol.Verifier`."""

    name: str = "kernel_gym_triton"

    def __init__(
        self,
        *,
        timeout_sec: float = 45.0,
        cache_dir: Path | str | None = None,
        python_executable: str | None = None,
        extra_env: dict[str, str] | None = None,
        hardware_profile: GPUHardwareProfile | None = None,
        check_compile_compat: bool = False,
    ) -> None:
        self.timeout_sec = float(timeout_sec)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else Path(tempfile.gettempdir()) / "osai_kernel_gym_cache"
        self.python_executable = python_executable or sys.executable
        self.extra_env = dict(extra_env or {})
        self.hardware_profile = hardware_profile
        self.check_compile_compat = bool(check_compile_compat)

    def verify_code(self, task: KernelTaskSpec, response_text: str) -> KernelVerifyResult:
        """Audit, execute in an isolated subprocess, run 8 diagnostic channels, benchmark, and score."""
        code = extract_python_code(response_text)
        # Check repetition on prose/thinking with standard sensitivity, and on code only for extreme loops
        # (legitimate unrolled Triton kernels naturally repeat `tl.load(..., mask=m, other=0.0).to(tl.float32)`!)
        prose_only = response_text.replace(code, "") if code else response_text
        rep_loop = detect_repetition_loop(prose_only, ngram=6, max_repeat=5) or (
            bool(code) and detect_repetition_loop(code, ngram=12, max_repeat=12)
        )
        if not code:
            return KernelVerifyResult(
                task_id=task.task_id,
                passed=False,
                reward=0.0,
                stage_reached="ast_fail",
                error_message="No Python code block extracted from response.",
            )

        audit = audit_kernel_source_ast(code, forbidden_ops=task.forbidden_ops)
        if not audit.ok:
            return KernelVerifyResult(
                task_id=task.task_id,
                passed=False,
                reward=0.0,
                stage_reached="ast_fail",
                error_message="AST Anti-Cheat / Structure Failure: " + "; ".join(audit.violations),
            )

        hw = self.hardware_profile or detect_gpu_hardware_profile()
        payload = {
            "task_id": task.task_id,
            "tier": task.tier,
            "spec_hash": task.spec_hash(),
            "reference_code": task.reference_code,
            "candidate_code": code,
            "bench_shape": task.bench_shape,
            "parity_shapes": list(task.parity_shapes),
            "dtype": task.dtype,
            "require_backward": task.require_backward,
            "atol": task.atol,
            "rtol": task.rtol,
            "min_cos_sim": task.min_cos_sim,
            "check_strided": task.check_strided,
            "check_stress": task.check_stress,
            "check_compile_compat": self.check_compile_compat,
            "peak_hbm_gbps": hw.peak_hbm_gbps,
            "cache_dir": str(self.cache_dir),
        }

        with tempfile.TemporaryDirectory(prefix="kernel_gym_") as td:
            td_p = Path(td)
            payload_p = td_p / "payload.json"
            worker_p = td_p / "worker.py"
            payload_p.write_text(json.dumps(payload), encoding="utf-8")
            worker_p.write_text(_KERNEL_SANDBOX_WORKER_SCRIPT, encoding="utf-8")

            env = os.environ.copy()
            env.update(self.extra_env)
            try:
                proc = subprocess.run(
                    [self.python_executable, str(worker_p), str(payload_p)],
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_sec,
                    env=env,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return KernelVerifyResult(
                    task_id=task.task_id,
                    passed=False,
                    reward=0.0,
                    stage_reached="runtime_error",
                    error_message=f"Subprocess timed out after {self.timeout_sec:.1f}s (possible infinite loop or slow autotune).",
                )

        parsed: dict[str, Any] | None = None
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith("KERNEL_GYM_JSON:"):
                parsed = json.loads(line[len("KERNEL_GYM_JSON:") :])
                break

        if parsed is None:
            err_tail = (proc.stderr or proc.stdout or f"Worker exited with code {proc.returncode}")[-1200:]
            return KernelVerifyResult(
                task_id=task.task_id,
                passed=False,
                reward=0.0,
                stage_reached="runtime_error",
                error_message=f"Worker crashed (exit={proc.returncode}): {err_tail}",
            )

        raw_cc = parsed.get("compile_compatible")
        compile_compat: bool | None = None if raw_cc is None else bool(raw_cc)

        reward, passed, stage, osu_bd = compute_osu_kernel_score(
            ast_ok=True,
            ran_ok=bool(parsed.get("ran_ok", False)),
            fwd_passed=bool(parsed.get("fwd_passed", False)),
            bwd_passed=bool(parsed.get("bwd_passed", False)),
            require_backward=task.require_backward,
            triton_fwd_launches=int(parsed.get("triton_fwd_launches", 0)),
            triton_bwd_launches=int(parsed.get("triton_bwd_launches", 0)),
            fwd_cos_sim=float(parsed.get("fwd_cos_sim", 0.0)),
            bwd_cos_sim=float(parsed.get("bwd_cos_sim", 0.0)),
            fwd_max_abs_err=float(parsed.get("fwd_max_abs_err", float("inf"))),
            bwd_max_abs_err=float(parsed.get("bwd_max_abs_err", float("inf"))),
            atol=task.atol,
            pow2_ok=bool(parsed.get("pow2_ok", False)),
            non_pow2_ok=bool(parsed.get("non_pow2_ok", False)),
            strided_ok=bool(parsed.get("strided_ok", False)),
            stress_ok=bool(parsed.get("stress_ok", True)),
            inputs_unmutated_ok=bool(parsed.get("inputs_unmutated_ok", True)),
            determinism_ok=bool(parsed.get("determinism_ok", True)),
            speedup_vs_compile=float(parsed.get("speedup_vs_compile", 0.0)),
            speedup_vs_eager=float(parsed.get("speedup_vs_eager", 0.0)),
            hbm_roofline_pct=float(parsed.get("hbm_roofline_pct", 0.0)),
            vram_saving_pct=float(parsed.get("vram_saving_pct", 0.0)),
            max_reg_spills=int(parsed.get("max_reg_spills", 0)),
            compile_compatible=compile_compat,
            tier=task.tier,
            repetition_penalty=rep_loop,
        )
        return KernelVerifyResult(
            task_id=task.task_id,
            passed=passed,
            reward=reward,
            stage_reached=stage,
            fwd_passed=bool(parsed.get("fwd_passed", False)),
            bwd_passed=bool(parsed.get("bwd_passed", False)),
            pow2_ok=bool(parsed.get("pow2_ok", False)),
            non_pow2_ok=bool(parsed.get("non_pow2_ok", False)),
            strided_ok=bool(parsed.get("strided_ok", False)),
            stress_ok=bool(parsed.get("stress_ok", True)),
            inputs_unmutated_ok=bool(parsed.get("inputs_unmutated_ok", True)),
            determinism_ok=bool(parsed.get("determinism_ok", True)),
            fwd_max_abs_err=float(parsed.get("fwd_max_abs_err", float("inf"))),
            fwd_rel_l2_err=float(parsed.get("fwd_rel_l2_err", float("inf"))),
            fwd_cos_sim=float(parsed.get("fwd_cos_sim", 0.0)),
            bwd_max_abs_err=float(parsed.get("bwd_max_abs_err", float("inf"))),
            bwd_rel_l2_err=float(parsed.get("bwd_rel_l2_err", float("inf"))),
            bwd_cos_sim=float(parsed.get("bwd_cos_sim", 0.0)),
            nan_inf_count=int(parsed.get("nan_inf_count", 0)),
            triton_fwd_launches=int(parsed.get("triton_fwd_launches", 0)),
            triton_bwd_launches=int(parsed.get("triton_bwd_launches", 0)),
            cand_ms=float(parsed.get("cand_ms", 0.0)),
            fwd_ms=float(parsed.get("fwd_ms", 0.0)),
            bwd_ms=float(parsed.get("bwd_ms", 0.0)),
            eager_ms=float(parsed.get("eager_ms", 0.0)),
            compile_ms=float(parsed.get("compile_ms", 0.0)),
            speedup_vs_eager=float(parsed.get("speedup_vs_eager", 0.0)),
            speedup_vs_compile=float(parsed.get("speedup_vs_compile", 0.0)),
            achieved_hbm_gbps=float(parsed.get("achieved_hbm_gbps", 0.0)),
            hbm_roofline_pct=float(parsed.get("hbm_roofline_pct", 0.0)),
            bottleneck_tag=str(parsed.get("bottleneck_tag", "")),
            cand_peak_mb=float(parsed.get("cand_peak_mb", 0.0)),
            compile_peak_mb=float(parsed.get("compile_peak_mb", 0.0)),
            vram_saving_pct=float(parsed.get("vram_saving_pct", 0.0)),
            max_regs=int(parsed.get("max_regs", 0)),
            max_reg_spills=int(parsed.get("max_reg_spills", 0)),
            max_shared_bytes=int(parsed.get("max_shared_bytes", 0)),
            smem_util_pct=float(parsed.get("smem_util_pct", 0.0)),
            compile_compatible=compile_compat,
            osu_accuracy=osu_bd.accuracy,
            osu_grade=osu_bd.grade,
            osu_full_combo=osu_bd.full_combo,
            osu_star_rating=osu_bd.star_rating,
            osu_raw_pp=osu_bd.raw_pp,
            osu_judgements=dict(osu_bd.judgements),
            error_message=str(parsed.get("error_message", "")),
            worst_error_detail=dict(parsed.get("worst_error_detail", {})),
            bwd_per_input=list(parsed.get("bwd_per_input", [])),
            compiler_stats=dict(parsed.get("compiler_stats", {})),
            hardware=dict(parsed.get("hardware", {})),
        )

    def score(self, trajectory: Trajectory) -> RewardResult:
        """Score a `Trajectory` whose `metadata` contains `task` (`KernelTaskSpec`) and `response_text`."""
        task = trajectory.metadata.get("task")
        response_text = str(trajectory.metadata.get("response_text", ""))
        if not isinstance(task, KernelTaskSpec):
            return RewardResult(reward=0.0, passed=False, diagnostics={"error": "Missing KernelTaskSpec in metadata['task']"})
        res = self.verify_code(task, response_text)
        return RewardResult(reward=res.reward, passed=res.passed, diagnostics=res.to_dict())
