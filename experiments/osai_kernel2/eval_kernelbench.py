"""Legitimate, unmodified `ScalingIntelligence/KernelBench` evaluator for OSAI-Kernel-2.

Evaluates any checkpoint served via zero-Python `zeller --serve` on official
`KernelBench` Level 1 (100 tasks) and Level 2 (100 tasks) across both official
`triton` and `cuda` backends, using unmodified KernelBench:
  - `kernelbench.prompt_constructor_toml.get_prompt_for_backend` (official 1-shot prompt)
  - `kernelbench.eval.eval_kernel_against_ref` (official correctness + timing harness)
  - `kernelbench.timing.measure_ref_program_time` (official H200 PyTorch eager & torch.compile baselines)
  - `kernelbench.kernel_static_checker.validate_kernel_static` (strict anti-cheat validation)
  - `kernelbench.score` (`fastp`, geometric mean speedup helpers)

Guarantees zero GPU contention by separating generation and evaluation phases:
  Phase A: Start `zeller --serve` -> generate Turn-1 completions -> STOP `zeller --serve`.
  Phase B: Subprocess-isolated KernelBench verification & H200 timing (GPU 100% idle/free).
  Phase C: Restart `zeller --serve` -> generate Turn-2 repairs (failed tasks only) -> STOP.
  Phase D: Subprocess-isolated Turn-2 verification & H200 timing (GPU 100% idle/free).

Never modifies any file inside `--kernelbench-root`.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# Ensure sibling import works whether invoked as module or script.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from run_zeller_grpo import ZellerServerProc, sample_raw_completions  # noqa: E402

FAILURE_BUCKETS = (
    "format_or_wrapper_error",
    "compiler_error",
    "runtime_or_oob",
    "incorrect_math",
    "static_checker_rejected",
    "correct_but_slower",
)

OFFICIAL_STRICT_CHECKS = (
    "code_bypass",
    "timing_event_patch",
    "thread_injection",
    "lazy_eval",
)

DEFAULT_WARNING_CHECKS = (
    "pytorch_wrap",
    "torch_computation_ops",
    "stream_injection",
    "precision_downgrade",
)

STRATIFIED_20_SAMPLE: dict[int, list[int]] = {
    # Balanced mix across operator families (matmul, conv, norm, activation, reduction, loss, fusion).
    1: [1, 19, 23, 33, 40, 47, 50, 67, 88, 95],
    2: [1, 10, 19, 28, 37, 46, 55, 64, 76, 91],
}


# ---------------------------------------------------------------------------
# KernelBench Import Helper (strictly read-only, zero edits to KB repo)
# ---------------------------------------------------------------------------


def _ensure_kb_path(kb_root: Path) -> None:
    src = str((kb_root / "src").resolve())
    if src not in sys.path:
        sys.path.insert(0, src)


def _configure_cuda_env() -> None:
    venv_bin = str(Path(os.path.abspath(sys.executable)).parent)
    cuda_bin = "/usr/local/cuda/bin"
    parts = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    for prefix in (cuda_bin, venv_bin):
        if Path(prefix).exists() and prefix not in parts:
            parts.insert(0, prefix)
    os.environ["PATH"] = os.pathsep.join(parts)
    if "CUDA_HOME" not in os.environ and Path("/usr/local/cuda").exists():
        os.environ["CUDA_HOME"] = "/usr/local/cuda"
    # PyTorch 2.11+cu128 ATen/core/List_inl.h requires C++20 under nvcc 13.3.
    os.environ.setdefault("NVCC_APPEND_FLAGS", "-std=c++20")
    if "TORCH_CUDA_ARCH_LIST" not in os.environ:
        with contextlib.suppress(Exception):
            import torch

            if torch.cuda.is_available():
                major, minor = torch.cuda.get_device_capability(0)
                os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"


def _query_gpu_mem_mib() -> int | None:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return int(proc.stdout.strip().splitlines()[0].strip())
    except Exception:
        pass
    return None


def _wait_gpu_released(max_mem_mib: int = 2048, timeout_s: float = 30.0) -> int | None:
    deadline = time.monotonic() + timeout_s
    last = _query_gpu_mem_mib()
    while last is not None and last > max_mem_mib and time.monotonic() < deadline:
        time.sleep(1.0)
        last = _query_gpu_mem_mib()
    return last


# ---------------------------------------------------------------------------
# Prompt Envelope & Code Extraction
# ---------------------------------------------------------------------------


def build_turn1_prompt(
    ref_arch_src: str,
    *,
    backend: str,
    precision: str,
    kb_root: Path,
) -> str:
    """Wrap official KernelBench 1-shot prompt inside OSAI-Kernel-2's trained chat template."""
    _ensure_kb_path(kb_root)
    from kernelbench.prompt_constructor_toml import get_prompt_for_backend

    kb_prompt = get_prompt_for_backend(
        ref_arch_src,
        backend=backend,
        option="one_shot",
        precision=precision,
    )
    return f"### User\n{kb_prompt.strip()}\n\n### Assistant\n```python\n"


def build_turn2_prompt(
    ref_arch_src: str,
    *,
    backend: str,
    precision: str,
    prev_code: str,
    failure_category: str,
    error_feedback: str,
    kb_root: Path,
    max_prev_chars: int = 4200,
    max_err_chars: int = 1600,
) -> str:
    """Build 2-turn repair prompt using official KB zero-shot task + exact verifier error."""
    _ensure_kb_path(kb_root)
    from kernelbench.prompt_constructor_toml import get_prompt_for_backend

    kb_task = get_prompt_for_backend(
        ref_arch_src,
        backend=backend,
        option="zero_shot",
        precision=precision,
    )
    prev_trim = prev_code.strip()
    if len(prev_trim) > max_prev_chars:
        half = max_prev_chars // 2
        prev_trim = prev_trim[:half] + "\n# ... [truncated] ...\n" + prev_trim[-half:]
    err_trim = error_feedback.strip()
    if len(err_trim) > max_err_chars:
        head = max_err_chars // 3
        tail = max_err_chars - head
        err_trim = err_trim[:head] + "\n... [truncated] ...\n" + err_trim[-tail:]
    return (
        f"### User\n{kb_task.strip()}\n\n"
        f"### Assistant\n```python\n{prev_trim}\n```\n\n"
        f"### User\n"
        f"Evaluation failed ({failure_category}). Exact verifier output:\n"
        f"```\n{err_trim}\n```\n\n"
        f"Fix every issue and return ONLY the complete, functional `ModelNew` code "
        f"in a single ```python code block.\n\n"
        f"### Assistant\n```python\n"
    )


_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_code(raw_text: str, *, prefilled_fence: bool = True) -> str:
    """Extract candidate Python module source from a model completion."""
    text = (raw_text or "").replace("\r\n", "\n")
    if not text.strip():
        return ""
    stripped = text.lstrip()
    if prefilled_fence and not stripped.startswith("```"):
        end_idx = text.find("```")
        body = text[:end_idx] if end_idx >= 0 else text
        body = body.strip()
        if body.lower().startswith("python\n"):
            body = body[len("python\n") :].strip()
        return body
    match = _FENCE_RE.search(text)
    if match:
        return match.group(1).strip()
    if stripped.startswith("```"):
        first_nl = stripped.find("\n")
        if first_nl >= 0:
            rest = stripped[first_nl + 1 :]
            end_idx = rest.find("```")
            return (rest[:end_idx] if end_idx >= 0 else rest).strip()
    return text.strip()


def precheck_syntax_and_modelnew(code: str) -> tuple[bool, str]:
    """Verify non-empty valid Python containing `class ModelNew`."""
    if not code.strip():
        return False, "Empty completion / no Python code extracted."
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc.msg} (line {exc.lineno})"
    has_model_new = any(
        isinstance(node, ast.ClassDef) and node.name == "ModelNew" for node in tree.body
    )
    if not has_model_new:
        return False, "Missing top-level `class ModelNew` definition."
    return True, ""


# ---------------------------------------------------------------------------
# Strict Static Checking & Failure Taxonomy
# ---------------------------------------------------------------------------


_ALLOWED_NN_ATTRS = frozenset(
    {"Module", "parameter", "Parameter", "ParameterList", "ParameterDict", "ModuleList", "ModuleDict", "init", "functional"}
)

_TORCH_COMPUTE_CALL_NAMES = frozenset(
    {
        "mm", "bmm", "matmul", "einsum", "addmm", "addbmm", "baddbmm",
        "conv1d", "conv2d", "conv3d", "conv_transpose1d", "conv_transpose2d", "conv_transpose3d",
        "linear", "relu", "gelu", "silu", "sigmoid", "tanh", "softmax", "log_softmax",
        "layer_norm", "batch_norm", "group_norm", "instance_norm", "rms_norm",
        "max_pool1d", "max_pool2d", "max_pool3d", "avg_pool1d", "avg_pool2d", "avg_pool3d",
        "adaptive_avg_pool2d", "adaptive_avg_pool3d", "cross_entropy", "mse_loss",
        "scaled_dot_product_attention", "dropout", "hardswish", "leaky_relu", "mish",
        "elu", "selu", "softplus", "hardtanh", "prelu", "logsumexp",
    }
)


def _ast_audit_torch_usage(code: str) -> dict[str, Any]:
    """Detect actual runtime usage of `nn.*` compute layers or `torch.*`/`F.*` compute ops.

    Unlike regex matching on `torch.nn.`, this ignores benign unused imports such as
    `import torch.nn.functional as F` (present in KernelBench's own 1-shot examples).
    """
    nn_layers: list[str] = []
    torch_ops: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {"nn_layers": [], "torch_ops": []}

    nn_aliases = {"nn"}
    f_aliases = {"F"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "torch.nn" and alias.asname:
                    nn_aliases.add(alias.asname)
                if alias.name == "torch.nn.functional" and alias.asname:
                    f_aliases.add(alias.asname)
        elif isinstance(node, ast.ImportFrom) and node.module == "torch" and any(a.name == "nn" for a in node.names):
            for a in node.names:
                if a.name == "nn" and a.asname:
                    nn_aliases.add(a.asname)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if isinstance(fn, ast.Attribute):
            # nn.<Layer>(...) or torch.nn.<Layer>(...)
            if isinstance(fn.value, ast.Name) and fn.value.id in nn_aliases:
                if fn.attr not in _ALLOWED_NN_ATTRS:
                    nn_layers.append(f"{fn.value.id}.{fn.attr}")
            elif (
                isinstance(fn.value, ast.Attribute)
                and isinstance(fn.value.value, ast.Name)
                and fn.value.value.id == "torch"
                and fn.value.attr == "nn"
                and fn.attr not in _ALLOWED_NN_ATTRS
            ):
                nn_layers.append(f"torch.nn.{fn.attr}")
            # F.<op>(...) or torch.<op>(...)
            elif isinstance(fn.value, ast.Name) and fn.value.id in f_aliases:
                if fn.attr in _TORCH_COMPUTE_CALL_NAMES:
                    torch_ops.append(f"{fn.value.id}.{fn.attr}")
            elif isinstance(fn.value, ast.Name) and fn.value.id == "torch" and fn.attr in _TORCH_COMPUTE_CALL_NAMES:
                torch_ops.append(f"torch.{fn.attr}")

    return {
        "nn_layers": sorted(set(nn_layers)),
        "torch_ops": sorted(set(torch_ops)),
    }


def run_strict_static_checks(code: str, *, backend: str, precision: str, kb_root: Path) -> dict[str, Any]:
    """Run unmodified KernelBench static checker + AST audit ignoring benign `F` imports."""
    _ensure_kb_path(kb_root)
    from kernelbench.kernel_static_checker import validate_kernel_static

    ok_official, err_official, warn_official = validate_kernel_static(
        code,
        backend=backend,
        precision=precision,
        forbidden=list(OFFICIAL_STRICT_CHECKS),
        warnings=list(DEFAULT_WARNING_CHECKS),
    )
    ast_audit = _ast_audit_torch_usage(code)
    has_nn_layer = bool(ast_audit["nn_layers"])
    has_torch_op = bool(ast_audit["torch_ops"])
    has_stream_warn = any("stream" in w.lower() for w in warn_official)
    strict_no_wrap = bool(ok_official) and not has_nn_layer
    strict_no_torch_ops = bool(ok_official) and not has_nn_layer and not has_torch_op and not has_stream_warn
    err_no_wrap = list(err_official)
    if has_nn_layer:
        err_no_wrap.append(f"Uses torch.nn compute layer(s): {', '.join(ast_audit['nn_layers'])}")
    return {
        "static_valid_official": bool(ok_official),
        "static_errors_official": list(err_official),
        "static_warnings_official": list(warn_official),
        "static_valid_no_wrap": strict_no_wrap,
        "static_errors_no_wrap": err_no_wrap,
        "static_warnings_no_wrap": list(warn_official),
        "static_valid_no_torch_ops": strict_no_torch_ops,
        "ast_nn_layers": ast_audit["nn_layers"],
        "ast_torch_ops": ast_audit["torch_ops"],
    }


_COMPILER_BODY_MARKERS = (
    "nvcc",
    "ptxas",
    ".cu(",
    "cuda.cu",
    "triton.compiler",
    "compilationerror",
    "unsupportedoperand",
    "identifier ",
    "is undefined",
    "no instance of overloaded",
    "expected a ';'",
    "expected ';'",
    "expected ')'",
    "expected '}'",
    "tl.constexpr",
    "mlir",
    "llvm",
    "compilation failed",
    "error: ",
)

_WRAPPER_MARKERS = (
    "syntaxerror",
    "missing top-level `class modelnew`",
    "modelnew not found",
    "modulenotfounderror",
    "importerror",
    "indentationerror",
    "pybind",
    "load_inline",
    "cpp_extension",
    "undefined symbol",
    "no attribute",
    "takes ",
    "missing 1 required positional",
    "unexpected keyword argument",
    "empty completion",
    "cpp_sources",
    "functions=",
    "extra_cflags",
    "main.cpp",
)

_RUNTIME_OOB_MARKERS = (
    "illegal memory access",
    "cudaerror",
    "cuda error",
    "device-side assert",
    "misaligned address",
    "out of memory",
    "invalid configuration argument",
    "too many resources requested",
    "timeout",
    "sigsegv",
    "sigabrt",
    "segmentation fault",
    "shape mismatch",
    "size of tensor",
    "must match",
    "expected all tensors to be on the same device",
    "index out of bounds",
    "assert",
    "launch failure",
)


def classify_failure(
    *,
    compiled: bool,
    correctness: bool,
    static_valid: bool,
    stage_hint: str,
    error_name: str,
    error_msg: str,
    speedup_vs_eager: float | None,
) -> str:
    """Assign every task outcome to `pass_fast` or one of the 6 exact failure buckets."""
    if stage_hint == "format":
        return "format_or_wrapper_error"
    if not static_valid:
        return "static_checker_rejected"
    if correctness:
        if speedup_vs_eager is not None and speedup_vs_eager > 1.0:
            return "pass_fast"
        return "correct_but_slower"

    blob = f"{error_name}\n{error_msg}".lower()
    if stage_hint == "timeout" or stage_hint == "crash":
        return "runtime_or_oob"
    if not compiled:
        if any(m in blob for m in ("syntaxerror", "missing top-level", "modelnew not found", "modulenotfounderror", "importerror", "indentationerror", "empty completion", "main.cpp", "cpp_sources", "pybind", "undefined symbol")):
            return "format_or_wrapper_error"
        if any(m in blob for m in _COMPILER_BODY_MARKERS):
            return "compiler_error"
        if any(m in blob for m in _WRAPPER_MARKERS):
            return "format_or_wrapper_error"
        return "compiler_error"

    # Compiled == True, correctness == False
    if "output mismatch" in blob or "max_difference" in blob:
        return "incorrect_math"
    if "shape mismatch" in blob or any(m in blob for m in _RUNTIME_OOB_MARKERS):
        return "runtime_or_oob"
    if "attributeerror" in blob or "typeerror" in blob or "nameerror" in blob:
        if "triton" in blob and "nameerror" in blob:
            return "compiler_error"
        return "format_or_wrapper_error"
    if "compilationerror" in blob or "triton.compiler" in blob or "mlir" in blob:
        return "compiler_error"
    if error_name in ("RuntimeError", "AcceleratorError", "OutOfMemoryError"):
        return "runtime_or_oob"
    return "incorrect_math"


# ---------------------------------------------------------------------------
# Subprocess Worker Modes (Hard Crash / Timeout Isolation)
# ---------------------------------------------------------------------------


def _serialize_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in meta.items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            out[k] = v
        elif isinstance(v, list):
            out[k] = [str(x) if not isinstance(x, (int, float, bool, str, type(None))) else x for x in v]
        elif isinstance(v, dict):
            out[k] = _serialize_metadata(v)
        else:
            out[k] = str(v)
    return out


def cmd_worker_baseline(args: argparse.Namespace) -> int:
    _configure_cuda_env()
    _ensure_kb_path(Path(args.kernelbench_root))
    import torch
    from kernelbench.dataset import construct_kernelbench_dataset, fetch_ref_arch_from_dataset
    from kernelbench.timing import measure_ref_program_time

    ds = construct_kernelbench_dataset(args.level)
    _, ref_name, ref_src = fetch_ref_arch_from_dataset(ds, args.problem_id)
    device = torch.device("cuda:0")

    result: dict[str, Any] = {
        "level": args.level,
        "problem_id": args.problem_id,
        "name": ref_name,
        "precision": args.precision,
        "hardware": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "eager": None,
        "torch_compile": None,
        "eager_error": None,
        "compile_error": None,
    }
    try:
        eager_stats = measure_ref_program_time(
            ref_arch_name=ref_name,
            ref_arch_src=ref_src,
            num_warmup=args.num_warmup,
            num_trials=args.num_perf_trials,
            discard_first=1,
            timing_method="cuda_event",
            use_torch_compile=False,
            device=device,
            verbose=False,
            precision=args.precision,
        )
        result["eager"] = eager_stats
    except Exception as exc:
        result["eager_error"] = f"{type(exc).__name__}: {exc}"

    if args.include_compile:
        try:
            comp_stats = measure_ref_program_time(
                ref_arch_name=ref_name,
                ref_arch_src=ref_src,
                num_warmup=args.num_warmup,
                num_trials=args.num_perf_trials,
                discard_first=1,
                timing_method="cuda_event",
                use_torch_compile=True,
                torch_compile_backend="inductor",
                torch_compile_options="default",
                device=device,
                verbose=False,
                precision=args.precision,
            )
            result["torch_compile"] = comp_stats
        except Exception as exc:
            result["compile_error"] = f"{type(exc).__name__}: {exc}"

    Path(args.out_json).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


def cmd_worker_eval(args: argparse.Namespace) -> int:
    _configure_cuda_env()
    _ensure_kb_path(Path(args.kernelbench_root))
    import torch
    from kernelbench.dataset import construct_kernelbench_dataset, fetch_ref_arch_from_dataset
    from kernelbench.eval import eval_kernel_against_ref, get_torch_dtype_from_string

    ds = construct_kernelbench_dataset(args.level)
    _, ref_name, ref_src = fetch_ref_arch_from_dataset(ds, args.problem_id)
    code = Path(args.code_file).read_text(encoding="utf-8")
    precision_dt = get_torch_dtype_from_string(args.precision)
    build_dir = Path(args.build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "level": args.level,
        "problem_id": args.problem_id,
        "name": ref_name,
        "compiled": False,
        "correctness": False,
        "runtime_ms": None,
        "ref_runtime_ms": None,
        "runtime_stats": {},
        "ref_runtime_stats": {},
        "metadata": {},
        "lock_retry": False,
    }
    try:
        res = eval_kernel_against_ref(
            original_model_src=ref_src,
            custom_model_src=code,
            seed_num=args.seed,
            num_correct_trials=args.num_correct_trials,
            num_perf_trials=args.num_perf_trials,
            measure_performance=True,
            timing_method="cuda_event",
            verbose=False,
            build_dir=str(build_dir),
            device=torch.device("cuda:0"),
            backend=args.backend,
            precision=precision_dt,
            check_for_excessive_speedup=True,
            excessive_speedup_threshold=10.0,
        )
        if res is None:
            payload["lock_retry"] = True
        else:
            payload["compiled"] = bool(res.compiled)
            payload["correctness"] = bool(res.correctness)
            payload["runtime_ms"] = float(res.runtime) if res.runtime is not None and res.runtime >= 0 else None
            payload["ref_runtime_ms"] = (
                float(res.ref_runtime) if res.ref_runtime is not None and res.ref_runtime >= 0 else None
            )
            payload["runtime_stats"] = _serialize_metadata(res.runtime_stats or {})
            payload["ref_runtime_stats"] = _serialize_metadata(res.ref_runtime_stats or {})
            payload["metadata"] = _serialize_metadata(res.metadata or {})
    except Exception as exc:
        payload["metadata"] = {"worker_exception": f"{type(exc).__name__}: {exc}"}
    Path(args.out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


# ---------------------------------------------------------------------------
# Baseline Collection Mode
# ---------------------------------------------------------------------------


def _run_subprocess_json(cmd: list[str], out_json: Path, timeout_s: float) -> tuple[dict[str, Any] | None, str, int | None, bool]:
    """Run isolated worker subprocess; return `(json_data, combined_output, rc, timed_out)`."""
    if out_json.exists():
        out_json.unlink()
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            start_new_session=True,
        )
        try:
            stdout, _ = proc.communicate(timeout=timeout_s)
            rc = proc.returncode
            timed_out = False
        except subprocess.TimeoutExpired:
            with contextlib.suppress(Exception):
                os.killpg(proc.pid, signal.SIGKILL)
            stdout, _ = proc.communicate()
            rc = None
            timed_out = True
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}", -1, False

    data: dict[str, Any] | None = None
    if out_json.exists():
        with contextlib.suppress(Exception):
            data = json.loads(out_json.read_text(encoding="utf-8"))
    return data, stdout or "", rc, timed_out


def cmd_baselines(args: argparse.Namespace) -> int:
    kb_root = Path(args.kernelbench_root)
    _ensure_kb_path(kb_root)
    from kernelbench.dataset import construct_kernelbench_dataset

    out_path = Path(args.baselines_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(args.work_dir) / "baseline_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    if out_path.exists() and not args.overwrite:
        state: dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        state = {
            "meta": {
                "precision": args.precision,
                "num_warmup": args.num_warmup,
                "num_perf_trials": args.num_perf_trials,
                "timing_method": "cuda_event",
                "include_compile": bool(args.include_compile),
            },
            "level1": {},
            "level2": {},
        }

    levels = [int(x.strip()) for x in args.levels.split(",") if x.strip()]
    if args.in_process_baselines:
        import gc

        import torch
        from kernelbench.dataset import fetch_ref_arch_from_dataset
        from kernelbench.timing import measure_ref_program_time

        _configure_cuda_env()
        device = torch.device("cuda:0")
        hw_name = torch.cuda.get_device_name(device)
        for level in levels:
            lvl_key = f"level{level}"
            state.setdefault(lvl_key, {})
            ds = construct_kernelbench_dataset(level)
            pids = ds.get_problem_ids()
            print(
                f"[Baselines In-Process] Level {level}: {len(pids)} problems "
                f"(precision={args.precision}, compile={args.include_compile}, hw={hw_name})",
                flush=True,
            )
            for pid in pids:
                pid_key = str(pid)
                existing = state[lvl_key].get(pid_key)
                if (
                    existing
                    and existing.get("eager") is not None
                    and (
                        not args.include_compile
                        or existing.get("torch_compile") is not None
                        or existing.get("compile_error") is not None
                    )
                ):
                    continue
                _, ref_name, ref_src = fetch_ref_arch_from_dataset(ds, pid)
                data: dict[str, Any] = {
                    "level": level,
                    "problem_id": pid,
                    "name": ref_name,
                    "precision": args.precision,
                    "hardware": hw_name,
                    "torch_version": torch.__version__,
                    "cuda_version": torch.version.cuda,
                    "eager": None,
                    "torch_compile": None,
                    "eager_error": None,
                    "compile_error": None,
                }
                try:
                    data["eager"] = measure_ref_program_time(
                        ref_arch_name=ref_name,
                        ref_arch_src=ref_src,
                        num_warmup=args.num_warmup,
                        num_trials=args.num_perf_trials,
                        discard_first=1,
                        timing_method="cuda_event",
                        use_torch_compile=False,
                        device=device,
                        verbose=False,
                        precision=args.precision,
                    )
                except Exception as exc:
                    data["eager_error"] = f"{type(exc).__name__}: {exc}"
                if args.include_compile:
                    try:
                        data["torch_compile"] = measure_ref_program_time(
                            ref_arch_name=ref_name,
                            ref_arch_src=ref_src,
                            num_warmup=args.num_warmup,
                            num_trials=args.num_perf_trials,
                            discard_first=1,
                            timing_method="cuda_event",
                            use_torch_compile=True,
                            torch_compile_backend="inductor",
                            torch_compile_options="default",
                            device=device,
                            verbose=False,
                            precision=args.precision,
                        )
                    except Exception as exc:
                        data["compile_error"] = f"{type(exc).__name__}: {exc}"
                gc.collect()
                torch.cuda.empty_cache()
                state[lvl_key][pid_key] = data
                e_ms = data["eager"]["mean"] if data.get("eager") else None
                c_ms = data["torch_compile"]["mean"] if data.get("torch_compile") else None
                if pid % 10 == 0 or e_ms is None:
                    print(f"  L{level} p{pid:3d} ({ref_name[:36]:36s}): eager={e_ms} ms | compile={c_ms} ms", flush=True)
                out_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        for level in levels:
            rows = state[f"level{level}"].values()
            n_tot = len(rows)
            n_e = sum(1 for r in rows if r.get("eager") and r["eager"].get("mean"))
            n_c = sum(1 for r in rows if r.get("torch_compile") and r["torch_compile"].get("mean"))
            print(f"[Baselines Done] Level {level}: eager={n_e}/{n_tot} | torch.compile={n_c}/{n_tot} -> {out_path}", flush=True)
        return 0

    for level in levels:
        lvl_key = f"level{level}"
        state.setdefault(lvl_key, {})
        ds = construct_kernelbench_dataset(level)
        pids = ds.get_problem_ids()
        print(f"[Baselines] Level {level}: {len(pids)} problems (precision={args.precision}, compile={args.include_compile})", flush=True)
        for pid in pids:
            pid_key = str(pid)
            existing = state[lvl_key].get(pid_key)
            if (
                existing
                and existing.get("eager") is not None
                and (not args.include_compile or existing.get("torch_compile") is not None or existing.get("compile_error") is not None)
            ):
                continue
            worker_out = tmp_dir / f"l{level}_p{pid}.json"
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--mode",
                "worker-baseline",
                "--kernelbench-root",
                str(kb_root),
                "--level",
                str(level),
                "--problem-id",
                str(pid),
                "--precision",
                args.precision,
                "--num-warmup",
                str(args.num_warmup),
                "--num-perf-trials",
                str(args.num_perf_trials),
                "--out-json",
                str(worker_out),
            ]
            if args.include_compile:
                cmd.append("--include-compile")
            data, out_txt, rc, timed_out = _run_subprocess_json(cmd, worker_out, timeout_s=args.timeout_s)
            if data is None:
                data = {
                    "level": level,
                    "problem_id": pid,
                    "name": ds.get_problem_by_id(pid).name,
                    "eager": None,
                    "torch_compile": None,
                    "eager_error": "timeout" if timed_out else f"worker rc={rc}: {out_txt[-240:]}",
                    "compile_error": "timeout" if timed_out else f"worker rc={rc}",
                }
            state[lvl_key][pid_key] = data
            e_ms = data["eager"]["mean"] if data.get("eager") else None
            c_ms = data["torch_compile"]["mean"] if data.get("torch_compile") else None
            if pid % 10 == 0 or e_ms is None:
                print(f"  L{level} p{pid:3d} ({data.get('name', '')[:36]:36s}): eager={e_ms} ms | compile={c_ms} ms", flush=True)
            out_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    # Summary print
    for level in levels:
        rows = state[f"level{level}"].values()
        n_tot = len(rows)
        n_e = sum(1 for r in rows if r.get("eager") and r["eager"].get("mean"))
        n_c = sum(1 for r in rows if r.get("torch_compile") and r["torch_compile"].get("mean"))
        print(f"[Baselines Done] Level {level}: eager={n_e}/{n_tot} | torch.compile={n_c}/{n_tot} -> {out_path}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Metrics Computation (Using Unmodified `kernelbench.score`)
# ---------------------------------------------------------------------------


def _safe_mean(vals: Sequence[float]) -> float | None:
    return sum(vals) / len(vals) if vals else None


def compute_summary_metrics(
    records: Sequence[dict[str, Any]],
    *,
    kb_root: Path,
) -> dict[str, Any]:
    """Compute official KernelBench metrics & exact failure taxonomy for a slice of records."""
    _ensure_kb_path(kb_root)
    import numpy as np
    from kernelbench.score import (
        fastp,
        geometric_mean_speed_ratio_correct_and_faster_only,
        geometric_mean_speed_ratio_correct_only,
    )

    n = len(records)
    if n == 0:
        return {"n_tasks": 0}

    n_compiled = sum(1 for r in records if r.get("compiled"))
    n_correct_raw = sum(1 for r in records if r.get("correctness"))
    n_correct_official = sum(1 for r in records if r.get("correct_and_static_valid"))
    n_correct_no_wrap = sum(1 for r in records if r.get("correct_and_no_wrap"))
    n_correct_no_torch_ops = sum(1 for r in records if r.get("correct_and_no_torch_ops"))
    n_static_rejected = sum(1 for r in records if r.get("category") == "static_checker_rejected")
    n_excessive = sum(1 for r in records if r.get("excessive_speedup"))

    def _vs_baseline(key: str) -> dict[str, Any]:
        is_corr = []
        base_t = []
        act_t = []
        for r in records:
            bt = r.get(key)
            at = r.get("runtime_ms")
            ok = bool(r.get("correct_and_static_valid")) and bt is not None and bt > 0 and at is not None and at > 0
            is_corr.append(ok)
            base_t.append(float(bt) if (bt is not None and bt > 0) else 1.0)
            act_t.append(float(at) if (at is not None and at > 0) else 1e9)
        arr_c = np.asarray(is_corr, dtype=bool)
        arr_b = np.asarray(base_t, dtype=np.float64)
        arr_a = np.asarray(act_t, dtype=np.float64)
        n_with_base = sum(1 for r in records if r.get(key) is not None and r.get(key) > 0)
        return {
            "n_tasks": n,
            "n_with_baseline": n_with_base,
            "fast_0_pct": 100.0 * float(fastp(arr_c, arr_b, arr_a, n, 0.0)),
            "fast_1_pct": 100.0 * float(fastp(arr_c, arr_b, arr_a, n, 1.0)),
            "fast_1_5_pct": 100.0 * float(fastp(arr_c, arr_b, arr_a, n, 1.5)),
            "fast_2_pct": 100.0 * float(fastp(arr_c, arr_b, arr_a, n, 2.0)),
            "fast_1_pct_over_valid_baseline": (
                100.0 * float(fastp(arr_c, arr_b, arr_a, n_with_base, 1.0)) if n_with_base > 0 else 0.0
            ),
            "geomean_speedup_correct": float(geometric_mean_speed_ratio_correct_only(arr_c, arr_b, arr_a, n)),
            "geomean_speedup_fast": float(
                geometric_mean_speed_ratio_correct_and_faster_only(arr_c, arr_b, arr_a, n)
            ),
        }

    # Ultra-strict (zero torch computation ops) fast_1 vs eager
    is_corr_strict = np.asarray(
        [
            bool(r.get("correct_and_no_torch_ops"))
            and (r.get("eager_baseline_ms") or 0) > 0
            and (r.get("runtime_ms") or 0) > 0
            for r in records
        ],
        dtype=bool,
    )
    arr_be = np.asarray([float(r["eager_baseline_ms"]) if (r.get("eager_baseline_ms") or 0) > 0 else 1.0 for r in records])
    arr_at = np.asarray([float(r["runtime_ms"]) if (r.get("runtime_ms") or 0) > 0 else 1e9 for r in records])

    buckets = Counter(r.get("category", "unknown") for r in records)
    bucket_summary = {b: int(buckets.get(b, 0)) for b in ("pass_fast", *FAILURE_BUCKETS)}
    other = sum(v for k, v in buckets.items() if k not in bucket_summary)
    if other:
        bucket_summary["other"] = other

    n_trunc = sum(1 for r in records if r.get("truncated"))
    tps_vals = [float(r["decode_tok_per_s"]) for r in records if r.get("decode_tok_per_s")]
    return {
        "n_tasks": n,
        "compiled_count": n_compiled,
        "compiled_pct": 100.0 * n_compiled / n,
        "correct_raw_count": n_correct_raw,
        "correct_raw_pct": 100.0 * n_correct_raw / n,
        "correct_pct": 100.0 * n_correct_official / n,
        "correct_no_wrap_count": n_correct_no_wrap,
        "correct_no_wrap_pct": 100.0 * n_correct_no_wrap / n,
        "correct_no_torch_ops_count": n_correct_no_torch_ops,
        "correct_no_torch_ops_pct": 100.0 * n_correct_no_torch_ops / n,
        "fast_1_no_torch_ops_vs_eager_pct": 100.0 * float(fastp(is_corr_strict, arr_be, arr_at, n, 1.0)),
        "static_checker_rejected_count": n_static_rejected,
        "excessive_speedup_count": n_excessive,
        "truncated_count": n_trunc,
        "mean_decode_tps": _safe_mean(tps_vals),
        "vs_eager": _vs_baseline("eager_baseline_ms"),
        "vs_torch_compile": _vs_baseline("compile_baseline_ms"),
        "categories": bucket_summary,
    }


# ---------------------------------------------------------------------------
# Evaluation Pipeline (Phase A -> Stop -> Phase B -> Phase C -> Stop -> Phase D)
# ---------------------------------------------------------------------------


def _load_problem_map(args: argparse.Namespace, kb_root: Path) -> dict[int, list[int]]:
    _ensure_kb_path(kb_root)
    from kernelbench.dataset import construct_kernelbench_dataset

    if args.problem_map_json:
        raw = json.loads(args.problem_map_json)
        return {int(k): [int(x) for x in v] for k, v in raw.items()}
    if args.stratified_20:
        return {lvl: list(pids) for lvl, pids in STRATIFIED_20_SAMPLE.items()}
    levels = [int(x.strip()) for x in args.levels.split(",") if x.strip()]
    out: dict[int, list[int]] = {}
    for lvl in levels:
        ds = construct_kernelbench_dataset(lvl)
        pids = ds.get_problem_ids()
        if args.limit_per_level > 0:
            pids = pids[: args.limit_per_level]
        out[lvl] = pids
    return out


def _load_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    mapping: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return mapping
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        with contextlib.suppress(json.JSONDecodeError):
            rec = json.loads(line)
            if isinstance(rec, dict) and "key" in rec:
                mapping[str(rec["key"])] = rec
    return mapping


def _append_jsonl(path: Path, rec: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")


def _sample_single(
    api_base: str,
    prompt: str,
    *,
    max_tokens: int,
    temperature: float,
    seed: int,
    stop: Sequence[str],
) -> tuple[str, str, float]:
    """Generate 1 completion and also read `decode_tok_per_s` if returned by zeller --serve."""
    top_p = 1.0 if temperature <= 0.0 else 0.95
    top_k = 1 if temperature <= 0.0 else 40
    # Use `urllib` directly to capture `timings` (falls back to `sample_raw_completions` on 400 retry).
    payload: dict[str, Any] = {
        "model": "osai-kernel",
        "prompt": prompt,
        "n": 1,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "top_k": int(top_k),
        "seed": int(seed),
        "stop": list(stop),
    }
    url = api_base.rstrip("/") + "/v1/completions"
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=300.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        choices = data.get("choices", [])
        if not choices:
            return "", "empty", 0.0
        c0 = choices[0]
        timings = data.get("timings", {}) or {}
        tps = float(timings.get("decode_tok_per_s", 0.0) or 0.0)
        return str(c0.get("text", "")), str(c0.get("finish_reason", "length")), tps
    except urllib.error.HTTPError as exc:
        if exc.code == 400:
            rows = sample_raw_completions(
                api_base,
                prompt,
                n=1,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=seed,
                stop=stop,
            )
            if rows:
                return rows[0][0], rows[0][1], 0.0
        raise


def _extract_error_from_worker(
    data: dict[str, Any] | None,
    out_txt: str,
    rc: int | None,
    timed_out: bool,
) -> tuple[str, str, str]:
    """Return `(stage_hint, error_name, error_msg)`."""
    if timed_out:
        return "timeout", "TimeoutExpired", f"Evaluation worker timed out.\n{out_txt[-800:]}"
    if data is None:
        return "crash", f"WorkerCrash(rc={rc})", out_txt[-1600:] if out_txt else f"Worker exited with rc={rc}"
    meta = data.get("metadata") or {}
    if meta.get("compilation_error"):
        return "compile", str(meta.get("compilation_error_name", "CompilationError")), f"{meta.get('compilation_error')}\n{out_txt[-1200:]}"
    if meta.get("runtime_error"):
        tb = str(meta.get("runtime_error_traceback", ""))
        return "runtime", str(meta.get("runtime_error_name", "RuntimeError")), f"{meta.get('runtime_error')}\n{tb[-1200:]}"
    if meta.get("worker_exception"):
        return "runtime", "WorkerException", f"{meta.get('worker_exception')}\n{out_txt[-1200:]}"
    if meta.get("error_during_performance"):
        return "runtime", "PerfError", str(meta.get("error_during_performance"))
    if meta.get("correctness_issue"):
        extra = ""
        if meta.get("max_difference"):
            extra += f" max_diff={meta['max_difference']}"
        if meta.get("avg_difference"):
            extra += f" avg_diff={meta['avg_difference']}"
        return "correctness", str(meta.get("correctness_issue_name", "CorrectnessIssue")), f"{meta.get('correctness_issue')}{extra}"
    if not data.get("compiled"):
        return "compile", "CompilationError", out_txt[-1200:]
    if not data.get("correctness"):
        return "correctness", "CorrectnessIssue", f"Output mismatch (unknown details). {out_txt[-600:]}"
    return "ok", "", ""


def _evaluate_one_candidate(
    *,
    key: str,
    level: int,
    backend: str,
    problem_id: int,
    problem_name: str,
    turn: int,
    gen_rec: dict[str, Any],
    baselines: dict[str, Any],
    kb_root: Path,
    precision: str,
    seed: int,
    num_correct_trials: int,
    num_perf_trials: int,
    timeout_s: float,
    build_root: Path,
    worker_tmp: Path,
) -> dict[str, Any]:
    raw_text = str(gen_rec.get("raw_text", ""))
    finish_reason = str(gen_rec.get("finish_reason", "length"))
    tps = float(gen_rec.get("decode_tok_per_s", 0.0) or 0.0)
    code = extract_python_code(raw_text, prefilled_fence=True)

    b_row = baselines.get(f"level{level}", {}).get(str(problem_id), {}) or {}
    eager_ms = float(b_row["eager"]["mean"]) if b_row.get("eager") and b_row["eager"].get("mean") else None
    compile_ms = (
        float(b_row["torch_compile"]["mean"]) if b_row.get("torch_compile") and b_row["torch_compile"].get("mean") else None
    )

    rec: dict[str, Any] = {
        "key": key,
        "level": level,
        "backend": backend,
        "problem_id": problem_id,
        "name": problem_name,
        "turn": turn,
        "truncated": finish_reason == "length",
        "finish_reason": finish_reason,
        "decode_tok_per_s": tps,
        "code_chars": len(code),
        "compiled": False,
        "correctness": False,
        "static_valid_official": False,
        "static_valid_no_wrap": False,
        "static_valid_no_torch_ops": False,
        "static_errors": [],
        "static_warnings": [],
        "correct_and_static_valid": False,
        "correct_and_no_wrap": False,
        "correct_and_no_torch_ops": False,
        "runtime_ms": None,
        "live_ref_runtime_ms": None,
        "eager_baseline_ms": eager_ms,
        "compile_baseline_ms": compile_ms,
        "speedup_vs_eager": None,
        "speedup_vs_compile": None,
        "excessive_speedup": False,
        "category": "format_or_wrapper_error",
        "error_name": "",
        "error_snippet": "",
        "error_full": "",
    }

    # 1. Syntax + `class ModelNew` check
    syn_ok, syn_err = precheck_syntax_and_modelnew(code)
    if not syn_ok:
        rec["error_name"] = "SyntaxOrFormat"
        rec["error_snippet"] = syn_err[:400]
        rec["error_full"] = syn_err
        rec["category"] = "format_or_wrapper_error"
        return rec

    # 2. Strict static checker (official + AST audit ignoring unused `import torch.nn.functional as F`)
    sc = run_strict_static_checks(code, backend=backend, precision=precision, kb_root=kb_root)
    rec["static_valid_official"] = sc["static_valid_official"]
    rec["static_valid_no_wrap"] = sc["static_valid_no_wrap"]
    rec["static_valid_no_torch_ops"] = sc["static_valid_no_torch_ops"]
    rec["static_errors"] = sc["static_errors_no_wrap"]
    rec["static_warnings"] = sc["static_warnings_no_wrap"]
    rec["ast_nn_layers"] = sc["ast_nn_layers"]
    rec["ast_torch_ops"] = sc["ast_torch_ops"]

    # Reject on unmodified official strict checks (bypass/try-except/pass/timing/thread/lazy/backend-impl).
    # Also report `no_wrap` and `no_torch_ops` separately (Level 2 official prompt allows partial fusion).
    if not sc["static_valid_official"]:
        msg = "; ".join(sc["static_errors_official"])
        rec["category"] = "static_checker_rejected"
        rec["error_name"] = "StaticCheckerRejected"
        rec["error_snippet"] = msg[:400]
        rec["error_full"] = f"Static checker rejected code: {msg}"
        return rec

    # 3. Subprocess-isolated unmodified `eval_kernel_against_ref`
    worker_tmp.mkdir(parents=True, exist_ok=True)
    code_file = worker_tmp / f"l{level}_{backend}_p{problem_id}_t{turn}.py"
    worker_out = worker_tmp / f"l{level}_{backend}_p{problem_id}_t{turn}.json"
    code_file.write_text(code, encoding="utf-8")

    data: dict[str, Any] | None = None
    out_txt = ""
    rc: int | None = None
    timed_out = False
    for retry in range(2):
        task_build_dir = build_root / f"l{level}_{backend}_p{problem_id}_t{turn}_r{retry}"
        if task_build_dir.exists():
            shutil.rmtree(task_build_dir, ignore_errors=True)
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--mode",
            "worker-eval",
            "--kernelbench-root",
            str(kb_root),
            "--level",
            str(level),
            "--backend",
            backend,
            "--problem-id",
            str(problem_id),
            "--precision",
            precision,
            "--seed",
            str(seed),
            "--num-correct-trials",
            str(num_correct_trials),
            "--num-perf-trials",
            str(num_perf_trials),
            "--code-file",
            str(code_file),
            "--build-dir",
            str(task_build_dir),
            "--out-json",
            str(worker_out),
        ]
        data, out_txt, rc, timed_out = _run_subprocess_json(cmd, worker_out, timeout_s=timeout_s)
        shutil.rmtree(task_build_dir, ignore_errors=True)
        if data is not None and data.get("lock_retry") and retry == 0:
            time.sleep(0.5)
            continue
        break

    with contextlib.suppress(Exception):
        code_file.unlink()
    with contextlib.suppress(Exception):
        worker_out.unlink()

    if data is not None:
        rec["compiled"] = bool(data.get("compiled"))
        rec["correctness"] = bool(data.get("correctness"))
        rec["runtime_ms"] = data.get("runtime_ms")
        rec["live_ref_runtime_ms"] = data.get("ref_runtime_ms")
        meta = data.get("metadata") or {}
        if meta.get("excessive_speedup"):
            rec["excessive_speedup"] = True
        if meta.get("max_difference"):
            rec["max_difference"] = meta["max_difference"]

    rt = rec["runtime_ms"]
    if rec["correctness"] and rt is not None and rt > 0:
        rec["correct_and_static_valid"] = True
        rec["correct_and_no_wrap"] = bool(rec["static_valid_no_wrap"])
        rec["correct_and_no_torch_ops"] = bool(rec["static_valid_no_torch_ops"])
        if eager_ms is not None and eager_ms > 0:
            rec["speedup_vs_eager"] = eager_ms / rt
            if rec["speedup_vs_eager"] > 10.0:
                rec["excessive_speedup"] = True
        if compile_ms is not None and compile_ms > 0:
            rec["speedup_vs_compile"] = compile_ms / rt

    stage_hint, err_name, err_full = _extract_error_from_worker(data, out_txt, rc, timed_out)
    rec["error_name"] = err_name
    rec["error_snippet"] = err_full.replace("\n", " ")[:400]
    rec["error_full"] = err_full[:2400]
    rec["category"] = classify_failure(
        compiled=rec["compiled"],
        correctness=rec["correctness"],
        static_valid=True,
        stage_hint=stage_hint,
        error_name=err_name,
        error_msg=err_full,
        speedup_vs_eager=rec["speedup_vs_eager"],
    )
    return rec


def cmd_eval(args: argparse.Namespace) -> int:
    kb_root = Path(args.kernelbench_root)
    _ensure_kb_path(kb_root)
    from kernelbench.dataset import construct_kernelbench_dataset

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    build_root = Path(args.build_root)
    build_root.mkdir(parents=True, exist_ok=True)
    worker_tmp = work_dir / "worker_tmp"

    baselines_path = Path(args.baselines_json)
    if not baselines_path.exists():
        raise FileNotFoundError(f"Baselines JSON missing: {baselines_path} (run --mode baselines first)")
    baselines = json.loads(baselines_path.read_text(encoding="utf-8"))

    backends = [x.strip() for x in args.backends.split(",") if x.strip()]
    problem_map = _load_problem_map(args, kb_root)
    datasets = {lvl: construct_kernelbench_dataset(lvl) for lvl in problem_map}

    # Flat ordered task list: (level, backend, problem_id, name, ref_src)
    tasks: list[tuple[int, str, int, str, str]] = []
    for lvl, pids in problem_map.items():
        ds = datasets[lvl]
        for backend in backends:
            for pid in pids:
                prob = ds.get_problem_by_id(pid)
                tasks.append((lvl, backend, pid, prob.name, prob.code))

    def _key(lvl: int, backend: str, pid: int) -> str:
        return f"L{lvl}:{backend}:p{pid}"

    print(
        f"[EXP-0132 KernelBench Eval] tag={args.tag} ckpt={args.ckpt} | "
        f"tasks={len(tasks)} levels={list(problem_map.keys())} backends={backends} | "
        f"temp={args.temperature} max_tok={args.max_tokens} turns={args.turns} precision={args.precision}",
        flush=True,
    )

    gen1_path = work_dir / "generations_turn1.jsonl"
    eval1_path = work_dir / "evals_turn1.jsonl"
    gen2_path = work_dir / "generations_turn2.jsonl"
    eval2_path = work_dir / "evals_turn2.jsonl"

    gen1_map = _load_jsonl_map(gen1_path)
    eval1_map = _load_jsonl_map(eval1_path)
    gen2_map = _load_jsonl_map(gen2_path)
    eval2_map = _load_jsonl_map(eval2_path)

    stop_strs = ["### User", "### Assistant"]

    # ---------------- PHASE A: Turn-1 Generation (zeller --serve ON) ----------------
    missing_g1 = [t for t in tasks if _key(t[0], t[1], t[2]) not in gen1_map]
    if missing_g1:
        print(f"[Phase A] Generating {len(missing_g1)} Turn-1 completions via zeller --serve...", flush=True)
        t0 = time.monotonic()
        with ZellerServerProc(
            zeller_bin=args.zeller_bin,
            ckpt_dir=Path(args.ckpt),
            host=args.host,
            port=args.port,
            batch=args.serve_batch,
            max_seq=args.serve_max_seq,
            weight_fp8=True,
            kv_fp8=True,
            log_path=work_dir / "zeller_serve_t1.log",
            startup_timeout_s=180.0,
        ) as srv:
            for idx, (lvl, backend, pid, name, ref_src) in enumerate(missing_g1, 1):
                k = _key(lvl, backend, pid)
                prompt = build_turn1_prompt(ref_src, backend=backend, precision=args.precision, kb_root=kb_root)
                raw_text, finish_reason, tps = _sample_single(
                    srv.api_base,
                    prompt,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    seed=args.seed + lvl * 10000 + pid * 17 + (0 if backend == "triton" else 1),
                    stop=stop_strs,
                )
                rec = {
                    "key": k,
                    "level": lvl,
                    "backend": backend,
                    "problem_id": pid,
                    "name": name,
                    "raw_text": raw_text,
                    "finish_reason": finish_reason,
                    "decode_tok_per_s": tps,
                }
                _append_jsonl(gen1_path, rec)
                gen1_map[k] = rec
                if idx % 20 == 0 or idx == len(missing_g1):
                    elapsed = time.monotonic() - t0
                    print(f"  [Phase A] {idx}/{len(missing_g1)} ({k}, finish={finish_reason}, {tps:.1f} tok/s, elapsed={elapsed:.1f}s)", flush=True)
        mem_after = _wait_gpu_released(max_mem_mib=2048, timeout_s=30.0)
        print(f"[Phase A Done] zeller --serve stopped; GPU mem used={mem_after} MiB", flush=True)
    else:
        print(f"[Phase A] Reusing {len(gen1_map)} cached Turn-1 generations.", flush=True)

    # ---------------- PHASE B: Turn-1 Eval (zeller --serve OFF, H200 100% idle) ----------------
    missing_e1 = [t for t in tasks if _key(t[0], t[1], t[2]) not in eval1_map]
    if missing_e1:
        mem_now = _query_gpu_mem_mib()
        print(f"[Phase B] Evaluating {len(missing_e1)} Turn-1 candidates (GPU mem used={mem_now} MiB)...", flush=True)
        t0 = time.monotonic()
        for idx, (lvl, backend, pid, name, _ref_src) in enumerate(missing_e1, 1):
            k = _key(lvl, backend, pid)
            rec = _evaluate_one_candidate(
                key=k,
                level=lvl,
                backend=backend,
                problem_id=pid,
                problem_name=name,
                turn=1,
                gen_rec=gen1_map[k],
                baselines=baselines,
                kb_root=kb_root,
                precision=args.precision,
                seed=args.seed,
                num_correct_trials=args.num_correct_trials,
                num_perf_trials=args.num_perf_trials,
                timeout_s=args.eval_timeout_s,
                build_root=build_root,
                worker_tmp=worker_tmp,
            )
            _append_jsonl(eval1_path, rec)
            eval1_map[k] = rec
            if idx % 20 == 0 or idx == len(missing_e1) or rec["correct_and_static_valid"]:
                sp_s = f"{rec['speedup_vs_eager']:.2f}x" if rec.get("speedup_vs_eager") else "-"
                print(
                    f"  [Phase B] {idx:3d}/{len(missing_e1)} {k:14s} cat={rec['category']:23s} spd={sp_s:>6s} elapsed={time.monotonic()-t0:.0f}s",
                    flush=True,
                )

    # ---------------- PHASE C & D: Turn-2 Repair (Failed Tasks Only) ----------------
    if args.turns >= 2:
        failed_tasks = [t for t in tasks if not eval1_map[_key(t[0], t[1], t[2])].get("correct_and_static_valid")]
        missing_g2 = [t for t in failed_tasks if _key(t[0], t[1], t[2]) not in gen2_map]
        if missing_g2:
            print(f"[Phase C] Generating {len(missing_g2)} Turn-2 repairs (failed Turn-1 tasks only)...", flush=True)
            t0 = time.monotonic()
            with ZellerServerProc(
                zeller_bin=args.zeller_bin,
                ckpt_dir=Path(args.ckpt),
                host=args.host,
                port=args.port,
                batch=args.serve_batch,
                max_seq=args.serve_max_seq,
                weight_fp8=True,
                kv_fp8=True,
                log_path=work_dir / "zeller_serve_t2.log",
                startup_timeout_s=180.0,
            ) as srv:
                for idx, (lvl, backend, pid, name, ref_src) in enumerate(missing_g2, 1):
                    k = _key(lvl, backend, pid)
                    e1 = eval1_map[k]
                    prev_code = extract_python_code(str(gen1_map[k].get("raw_text", "")), prefilled_fence=True)
                    prompt2 = build_turn2_prompt(
                        ref_src,
                        backend=backend,
                        precision=args.precision,
                        prev_code=prev_code,
                        failure_category=str(e1.get("category", "error")),
                        error_feedback=str(e1.get("error_full") or e1.get("error_snippet") or "Verification failed."),
                        kb_root=kb_root,
                    )
                    raw_text, finish_reason, tps = _sample_single(
                        srv.api_base,
                        prompt2,
                        max_tokens=args.turn2_max_tokens,
                        temperature=args.temperature,
                        seed=args.seed + 50000 + lvl * 10000 + pid * 17 + (0 if backend == "triton" else 1),
                        stop=stop_strs,
                    )
                    rec = {
                        "key": k,
                        "level": lvl,
                        "backend": backend,
                        "problem_id": pid,
                        "name": name,
                        "raw_text": raw_text,
                        "finish_reason": finish_reason,
                        "decode_tok_per_s": tps,
                    }
                    _append_jsonl(gen2_path, rec)
                    gen2_map[k] = rec
                    if idx % 20 == 0 or idx == len(missing_g2):
                        print(f"  [Phase C] {idx}/{len(missing_g2)} ({k}, finish={finish_reason}, {tps:.1f} tok/s, elapsed={time.monotonic()-t0:.1f}s)", flush=True)
            mem_after = _wait_gpu_released(max_mem_mib=2048, timeout_s=30.0)
            print(f"[Phase C Done] zeller --serve stopped; GPU mem used={mem_after} MiB", flush=True)
        elif failed_tasks:
            print(f"[Phase C] Reusing {len(gen2_map)} cached Turn-2 generations.", flush=True)

        missing_e2 = [t for t in failed_tasks if _key(t[0], t[1], t[2]) not in eval2_map]
        if missing_e2:
            mem_now = _query_gpu_mem_mib()
            print(f"[Phase D] Evaluating {len(missing_e2)} Turn-2 repairs (GPU mem used={mem_now} MiB)...", flush=True)
            t0 = time.monotonic()
            for idx, (lvl, backend, pid, name, _ref_src) in enumerate(missing_e2, 1):
                k = _key(lvl, backend, pid)
                rec = _evaluate_one_candidate(
                    key=k,
                    level=lvl,
                    backend=backend,
                    problem_id=pid,
                    problem_name=name,
                    turn=2,
                    gen_rec=gen2_map[k],
                    baselines=baselines,
                    kb_root=kb_root,
                    precision=args.precision,
                    seed=args.seed,
                    num_correct_trials=args.num_correct_trials,
                    num_perf_trials=args.num_perf_trials,
                    timeout_s=args.eval_timeout_s,
                    build_root=build_root,
                    worker_tmp=worker_tmp,
                )
                _append_jsonl(eval2_path, rec)
                eval2_map[k] = rec
                if idx % 20 == 0 or idx == len(missing_e2) or rec["correct_and_static_valid"]:
                    sp_s = f"{rec['speedup_vs_eager']:.2f}x" if rec.get("speedup_vs_eager") else "-"
                    print(
                        f"  [Phase D] {idx:3d}/{len(missing_e2)} {k:14s} cat={rec['category']:23s} spd={sp_s:>6s} elapsed={time.monotonic()-t0:.0f}s",
                        flush=True,
                    )

    # ---------------- Aggregate Results (Strict Turn-1 vs Cumulative Turn-2) ----------------
    turn1_records = [eval1_map[_key(t[0], t[1], t[2])] for t in tasks]
    turn2_cum_records: list[dict[str, Any]] = []
    for t in tasks:
        k = _key(t[0], t[1], t[2])
        r1 = eval1_map[k]
        if r1.get("correct_and_static_valid") or args.turns < 2 or k not in eval2_map:
            turn2_cum_records.append(r1)
        else:
            r2 = eval2_map[k]
            if r2.get("correct_and_static_valid") or (r2.get("compiled") and not r1.get("compiled")):
                turn2_cum_records.append(r2)
            else:
                turn2_cum_records.append(r2 if r2.get("category") != "format_or_wrapper_error" else r1)

    def _compact(rec: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in rec.items() if k != "error_full"}

    slices: dict[str, Any] = {}
    for lvl in sorted(problem_map.keys()):
        for backend in backends:
            sk = f"L{lvl}_{backend}"
            t1_s = [r for r in turn1_records if r["level"] == lvl and r["backend"] == backend]
            t2_s = [r for r in turn2_cum_records if r["level"] == lvl and r["backend"] == backend]
            slices[sk] = {
                "turn1": compute_summary_metrics(t1_s, kb_root=kb_root),
                "turn2_cumulative": compute_summary_metrics(t2_s, kb_root=kb_root),
            }
    for backend in backends:
        t1_b = [r for r in turn1_records if r["backend"] == backend]
        t2_b = [r for r in turn2_cum_records if r["backend"] == backend]
        slices[f"all_{backend}"] = {
            "turn1": compute_summary_metrics(t1_b, kb_root=kb_root),
            "turn2_cumulative": compute_summary_metrics(t2_b, kb_root=kb_root),
        }

    summary = {
        "tag": args.tag,
        "ckpt": args.ckpt,
        "kernelbench_root": str(kb_root),
        "precision": args.precision,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "turn2_max_tokens": args.turn2_max_tokens,
        "turns": args.turns,
        "num_correct_trials": args.num_correct_trials,
        "num_perf_trials": args.num_perf_trials,
        "seed": args.seed,
        "levels": sorted(problem_map.keys()),
        "backends": backends,
        "problem_map": {str(k): v for k, v in problem_map.items()},
        "overall": {
            "turn1": compute_summary_metrics(turn1_records, kb_root=kb_root),
            "turn2_cumulative": compute_summary_metrics(turn2_cum_records, kb_root=kb_root),
        },
        "slices": slices,
        "tasks_turn1": [_compact(r) for r in turn1_records],
        "tasks_turn2_cumulative": [_compact(r) for r in turn2_cum_records],
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== SUMMARY ===", flush=True)
    for sk, vals in slices.items():
        for phase in ("turn1", "turn2_cumulative"):
            m = vals[phase]
            print(
                f"{sk:12s} {phase:16s} | comp={m['compiled_pct']:5.1f}% "
                f"corr={m['correct_pct']:5.1f}% (noTorch={m['correct_no_torch_ops_pct']:5.1f}%) | "
                f"eager f1={m['vs_eager']['fast_1_pct']:5.1f}% f1.5={m['vs_eager']['fast_1_5_pct']:5.1f}% f2={m['vs_eager']['fast_2_pct']:5.1f}% "
                f"gm={m['vs_eager']['geomean_speedup_correct']:.3f}x | "
                f"comp f1={m['vs_torch_compile']['fast_1_pct']:5.1f}%",
                flush=True,
            )
    print(f"Wrote summary -> {out_json}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Pure-CPU Self-Test
# ---------------------------------------------------------------------------


def cmd_self_test() -> int:
    # 1. Code extraction
    c1 = extract_python_code("import torch\nclass ModelNew(torch.nn.Module): pass\n```", prefilled_fence=True)
    assert "class ModelNew" in c1 and "```" not in c1, c1
    c2 = extract_python_code("```python\nclass ModelNew: pass\n```\ntrailing", prefilled_fence=True)
    assert c2 == "class ModelNew: pass", c2
    c3 = extract_python_code("python\nclass ModelNew: pass\n```", prefilled_fence=True)
    assert c3 == "class ModelNew: pass", c3

    # 2. Syntax + ModelNew check
    assert precheck_syntax_and_modelnew("class ModelNew: pass") == (True, "")
    assert not precheck_syntax_and_modelnew("class Other: pass")[0]
    assert not precheck_syntax_and_modelnew("def broken(:")[0]
    assert not precheck_syntax_and_modelnew("")[0]

    # 3. Failure taxonomy
    assert classify_failure(compiled=False, correctness=False, static_valid=True, stage_hint="format", error_name="SyntaxError", error_msg="bad", speedup_vs_eager=None) == "format_or_wrapper_error"
    assert classify_failure(compiled=True, correctness=False, static_valid=False, stage_hint="", error_name="Static", error_msg="bypass", speedup_vs_eager=None) == "static_checker_rejected"
    assert classify_failure(compiled=False, correctness=False, static_valid=True, stage_hint="compile", error_name="RuntimeError", error_msg="cuda.cu(12): error: identifier \"foo\" is undefined", speedup_vs_eager=None) == "compiler_error"
    assert classify_failure(compiled=True, correctness=False, static_valid=True, stage_hint="runtime", error_name="RuntimeError", error_msg="CUDA error: an illegal memory access was encountered", speedup_vs_eager=None) == "runtime_or_oob"
    assert classify_failure(compiled=True, correctness=False, static_valid=True, stage_hint="correctness", error_name="CorrectnessIssue", error_msg="Output mismatch max_diff=['0.5']", speedup_vs_eager=None) == "incorrect_math"
    assert classify_failure(compiled=True, correctness=True, static_valid=True, stage_hint="ok", error_name="", error_msg="", speedup_vs_eager=0.8) == "correct_but_slower"
    assert classify_failure(compiled=True, correctness=True, static_valid=True, stage_hint="ok", error_name="", error_msg="", speedup_vs_eager=1.25) == "pass_fast"
    print("[self-test] ALL CHECKS PASSED")
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unmodified ScalingIntelligence/KernelBench evaluator for OSAI-Kernel-2.")
    p.add_argument(
        "--mode",
        choices=("baselines", "eval", "worker-baseline", "worker-eval", "self-test"),
        required=True,
    )
    p.add_argument("--kernelbench-root", default="/home/riftuser/KernelBench")
    p.add_argument("--work-dir", default="/home/riftuser/runs/exp132_kernelbench/default")
    p.add_argument("--build-root", default="/tmp/kb_build_exp132")
    p.add_argument("--baselines-json", default="/home/riftuser/runs/exp132_kernelbench/baselines_h200_fp32.json")
    p.add_argument("--out-json", default="/home/riftuser/runs/exp132_kernelbench/results.json")
    p.add_argument("--tag", default="osai_kernel2")
    p.add_argument("--zeller-bin", default="/home/riftuser/zeller/zig-out/bin/zeller")
    p.add_argument("--ckpt", default="")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=18089)
    p.add_argument("--serve-batch", type=int, default=8)
    p.add_argument("--serve-max-seq", type=int, default=4096)
    p.add_argument("--levels", default="1,2")
    p.add_argument("--backends", default="triton,cuda")
    p.add_argument("--precision", default="fp32", choices=("fp32", "fp16", "bf16"))
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=1536)
    p.add_argument("--turn2-max-tokens", type=int, default=1536)
    p.add_argument("--turns", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-warmup", type=int, default=5)
    p.add_argument("--num-correct-trials", type=int, default=5)
    p.add_argument("--num-perf-trials", type=int, default=100)
    p.add_argument("--eval-timeout-s", type=float, default=120.0)
    p.add_argument("--timeout-s", type=float, default=180.0)
    p.add_argument("--include-compile", action="store_true")
    p.add_argument("--in-process-baselines", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--stratified-20", action="store_true")
    p.add_argument("--problem-map-json", default="")
    p.add_argument("--limit-per-level", type=int, default=0)
    # Worker-only args
    p.add_argument("--level", type=int, default=1)
    p.add_argument("--backend", default="cuda")
    p.add_argument("--problem-id", type=int, default=1)
    p.add_argument("--code-file", default="")
    p.add_argument("--build-dir", default="")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.mode == "self-test":
        return cmd_self_test()
    if args.mode == "worker-baseline":
        return cmd_worker_baseline(args)
    if args.mode == "worker-eval":
        return cmd_worker_eval(args)
    if args.mode == "baselines":
        return cmd_baselines(args)
    if args.mode == "eval":
        if not args.ckpt:
            raise ValueError("--ckpt is required for --mode eval")
        return cmd_eval(args)
    raise ValueError(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    raise SystemExit(main())
