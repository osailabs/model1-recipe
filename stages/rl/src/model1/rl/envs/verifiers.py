"""Deterministic, sandboxed multi-domain RLVR verifiers (Math, Python Code, Science MCQ, Logic).

All verifiers implement the `model1.rl.envs.protocol.Verifier` protocol and stay pure-Python/NumPy
(zero heavy framework imports) so they run identically in CPU tests and GPU rollout workers.
"""

from __future__ import annotations

import ast
import contextlib
import math
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from model1.rl.envs.protocol import RewardResult, Trajectory

# ---------------------------------------------------------------------------
# Text / Answer Extraction & Anti-Reward-Hacking Utilities
# ---------------------------------------------------------------------------

_BOXED_RE = re.compile(r"\\boxed\{")
_HASH_ANS_RE = re.compile(r"####\s*([^\n]+)")
_FINAL_ANS_RE = re.compile(
    r"(?:final\s+answer|the\s+answer\s+is|answer)\s*(?:is|:|=)\s*((?:[^\n.;]|\.(?=\d))+)",
    re.IGNORECASE,
)
_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_NUM_TOKEN_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?%?")
_MCQ_LETTER_RE = re.compile(r"\b([A-E])\b", re.IGNORECASE)


def extract_boxed(text: str) -> str | None:
    """Extract the last balanced `\\boxed{...}` expression from `text`, if any."""
    matches = list(_BOXED_RE.finditer(text))
    if not matches:
        return None
    start = matches[-1].end()
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i].strip()
        i += 1
    return None


def strip_think_block(text: str) -> tuple[str | None, str]:
    """Split `(think_content, post_think_text)` when `<think>...</think>` is present."""
    m = _THINK_BLOCK_RE.search(text)
    if m is None:
        return None, text
    return m.group(1).strip(), text[m.end() :].strip()


def detect_repetition_loop(text: str, *, ngram: int = 6, max_repeat: int = 4) -> bool:
    """Detect degenerate n-gram or line repetition loops to prevent reward hacking."""
    words = text.split()
    if len(words) < ngram * max_repeat:
        return False
    counts = Counter(tuple(words[i : i + ngram]) for i in range(len(words) - ngram + 1))
    if counts and counts.most_common(1)[0][1] >= max_repeat:
        return True
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 8]
    if len(lines) >= max_repeat:
        line_counts = Counter(lines)
        if line_counts.most_common(1)[0][1] >= max_repeat:
            return True
    return False


def has_valid_think_format(text: str, *, min_think_chars: int = 4) -> bool:
    """Return True if `text` has exactly one well-formed `<think>...</think>` followed by content."""
    if text.count("<think>") != 1 or text.count("</think>") != 1:
        return False
    think, after = strip_think_block(text)
    if think is None or len(think) < min_think_chars:
        return False
    return len(after) > 0


def extract_final_math_answer(text: str) -> tuple[str | None, str]:
    """Extract a candidate math answer and the extraction source tag.

    Checks (in priority order):
      1. `#### <answer>` (post-`</think>` preferred)
      2. `\\boxed{...}`
      3. `Final Answer: ...` / `Answer: ...`
      4. Last numeric/fraction token after `</think>` (or full text fallback)
    """
    _, after_think = strip_think_block(text)
    search_region = after_think if after_think else text

    m_hash = list(_HASH_ANS_RE.finditer(search_region))
    if m_hash:
        return m_hash[-1].group(1).strip(), "hash"

    boxed = extract_boxed(search_region)
    if boxed is not None:
        return boxed, "boxed"

    m_final = list(_FINAL_ANS_RE.finditer(search_region))
    if m_final:
        cand = m_final[-1].group(1).strip()
        if cand:
            return cand, "final_phrase"

    # Fallback: last numeric token in post-think region (strictly after </think> if present)
    nums = _NUM_TOKEN_RE.findall(search_region)
    if nums:
        return nums[-1].strip(), "last_number"
    return None, "none"


def normalize_math_string(raw: str) -> str:
    """Normalize LaTeX/text math formatting into a canonical comparable string."""
    s = raw.strip()
    s = s.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    # Strip trailing punctuation and outer dollar signs
    s = s.strip("$").strip()
    s = re.sub(r"\\(?:text|mathrm|mathbf|textbf)\{([^}]*)\}", r"\1", s)
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\$", "").replace("$", "").replace(",", "")
    s = s.replace("\u2212", "-").replace("\u00d7", "*").replace("\u00f7", "/")
    s = re.sub(r"\\d?frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
    s = s.rstrip(". ")
    s = re.sub(r"\s+", "", s)
    return s


def _parse_numeric(norm: str) -> Fraction | float | None:
    """Parse a normalized arithmetic literal (int, decimal, fraction, percent, simple expr)."""
    if not norm:
        return None
    is_pct = norm.endswith("%")
    body = norm[:-1] if is_pct else norm
    if not body:
        return None
    # Strip leading '+' and enclosing parens
    while body.startswith("(") and body.endswith(")"):
        inner = body[1:-1]
        # Only strip if parens are balanced across inner
        bal = 0
        ok = True
        for ch in inner:
            if ch == "(":
                bal += 1
            elif ch == ")":
                bal -= 1
                if bal < 0:
                    ok = False
                    break
        if ok and bal == 0:
            body = inner
        else:
            break

    # Direct integer / decimal / simple fraction
    try:
        if "/" in body and body.count("/") == 1:
            num_s, den_s = body.split("/", 1)
            num_s = num_s.strip("()")
            den_s = den_s.strip("()")
            den = Fraction(den_s)
            if den == 0:
                return None
            val: Fraction | float = Fraction(num_s) / den
        else:
            val = Fraction(body)
        if is_pct:
            return val / Fraction(100, 1)
        return val
    except Exception:
        pass

    # Safe pure-arithmetic AST evaluation (handles e.g. `(3+4)/2` or `-5/2`)
    if re.fullmatch(r"[0-9+\-*/().]+", body):
        try:
            node = ast.parse(body, mode="eval")
            val_f = _safe_eval_arith_ast(node.body)
            if val_f is not None and math.isfinite(val_f):
                return val_f / 100.0 if is_pct else val_f
        except Exception:
            pass
    return None


def _safe_eval_arith_ast(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        sub = _safe_eval_arith_ast(node.operand)
        if sub is None:
            return None
        return sub if isinstance(node.op, ast.UAdd) else -sub
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)
    ):
        left = _safe_eval_arith_ast(node.left)
        right = _safe_eval_arith_ast(node.right)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if abs(right) < 1e-12:
            return None
        return left / right
    return None


def math_answers_equivalent(pred: str | None, gold: str, *, tol: float = 1e-6) -> bool:
    """Return True if `pred` and `gold` are mathematically equivalent."""
    if pred is None:
        return False
    p_norm = normalize_math_string(pred)
    g_norm = normalize_math_string(gold)
    if not p_norm or not g_norm:
        return False
    if p_norm.lower() == g_norm.lower():
        return True

    # Strip common units/prefixes like `x=6` -> `6`
    if "=" in p_norm and "=" not in g_norm:
        p_rhs = p_norm.split("=")[-1]
        if p_rhs.lower() == g_norm.lower():
            return True
        p_norm = p_rhs
    if "=" in g_norm and "=" not in p_norm:
        g_norm = g_norm.split("=")[-1]

    p_val = _parse_numeric(p_norm)
    g_val = _parse_numeric(g_norm)
    if p_val is not None and g_val is not None:
        if isinstance(p_val, Fraction) and isinstance(g_val, Fraction) and p_val == g_val:
            return True
        pf = float(p_val)
        gf = float(g_val)
        if abs(pf - gf) <= tol * max(1.0, abs(gf)):
            return True
        # Handle percent omission (e.g. gold="25%" vs pred="25" when question asks percent)
        if (pred.strip().endswith("%") != gold.strip().endswith("%")) and (
            abs(pf * 100.0 - gf) <= tol * max(1.0, abs(gf))
            or abs(pf - gf * 100.0) <= tol * max(1.0, abs(gf))
        ):
            return True

    return False


# ---------------------------------------------------------------------------
# Verifier 1: Math (Arithmetic, Algebra, GSM8K, MATH)
# ---------------------------------------------------------------------------


@dataclass
class MathVerifier:
    """Deterministic mathematical reasoning verifier with optional format shaping."""

    name: str = "math"
    format_bonus: float = 0.02
    repetition_penalty: float = 0.25
    strict_eval: bool = False

    def score(self, trajectory: Trajectory) -> RewardResult:
        text = str(trajectory.metadata.get("response_text", ""))
        gold = str(trajectory.metadata.get("answer", ""))
        pred, source = extract_final_math_answer(text)
        correct = math_answers_equivalent(pred, gold)
        fmt_ok = has_valid_think_format(text) and source in ("hash", "boxed")
        rep = detect_repetition_loop(text)

        if self.strict_eval:
            return RewardResult(
                reward=1.0 if correct else 0.0,
                passed=correct,
                diagnostics={
                    "pred": pred,
                    "gold": gold,
                    "source": source,
                    "format_ok": fmt_ok,
                    "repetition": rep,
                },
            )

        if correct:
            reward = 1.0 + (self.format_bonus if fmt_ok else 0.0)
        else:
            reward = self.format_bonus if fmt_ok else 0.0
        if rep:
            reward -= self.repetition_penalty

        return RewardResult(
            reward=float(reward),
            passed=correct,
            diagnostics={
                "pred": pred,
                "gold": gold,
                "source": source,
                "format_ok": fmt_ok,
                "repetition": rep,
            },
        )


# ---------------------------------------------------------------------------
# Verifier 2: Sandboxed Python Code Execution (MBPP & Algorithmic Synthesis)
# ---------------------------------------------------------------------------


def extract_python_code(text: str, *, fn_header: str = "") -> str:
    """Extract executable Python code from `<think>...</think>` + fenced or raw completion."""
    _, after = strip_think_block(text)
    region = after if after else text
    region = region.replace("<|im_end|>", "").replace("<|endoftext|>", "")

    fences = _CODE_FENCE_RE.findall(region)
    code = fences[-1].strip("\n") if fences else re.sub(r"^####\s*", "", region.strip())

    # If the prompt provided a function signature and the model emitted only the body, stitch it
    if fn_header and "def " not in code:
        body_lines = code.splitlines()
        indented = []
        for ln in body_lines:
            if not ln.strip():
                indented.append("")
            elif ln.startswith((" ", "\t")):
                indented.append(ln)
            else:
                indented.append("    " + ln)
        code = fn_header.rstrip() + "\n" + "\n".join(indented)
    return code.strip() + "\n"


def run_python_tests_sandboxed(
    code: str,
    tests: list[str],
    *,
    setup_code: str = "",
    timeout_s: float = 2.0,
) -> tuple[bool, int, int, str]:
    """Execute `code` against unit-test assertions in an isolated subprocess.

    Returns `(syntax_ok, passed_count, total_count, error_summary)`.
    """
    if not tests:
        return False, 0, 0, "no_tests"
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return False, 0, len(tests), f"SyntaxError: {exc.msg}"

    # Static blocklist against accidental filesystem/process/network actions in untrusted RL rollouts
    banned_modules = {
        "os",
        "sys",
        "subprocess",
        "shutil",
        "socket",
        "urllib",
        "http",
        "pathlib",
        "ctypes",
        "multiprocessing",
        "signal",
        "importlib",
    }
    try:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in banned_modules:
                        return False, 0, len(tests), f"BlockedImport: {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] in banned_modules:
                    return False, 0, len(tests), f"BlockedImport: {node.module}"
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in {"open", "eval", "exec", "__import__", "compile", "input"}
            ):
                return False, 0, len(tests), f"BlockedCall: {node.func.id}"
    except Exception:
        return False, 0, len(tests), "ASTCheckFailed"

    harness = (
        "import json, sys\n"
        f"{setup_code}\n"
        f"{code}\n"
        "__tests = " + repr(list(tests)) + "\n"
        "__passed = 0\n"
        "__err = ''\n"
        "for __t in __tests:\n"
        "    try:\n"
        "        exec(__t, globals())\n"
        "        __passed += 1\n"
        "    except Exception as __e:\n"
        "        if not __err:\n"
        "            __err = f'{type(__e).__name__}: {__e}'\n"
        "print('__RL_RESULT__:' + json.dumps({'passed': __passed, 'total': len(__tests), 'err': __err}))\n"
    )

    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", encoding="utf-8", delete=False
        ) as f:
            f.write(harness)
            tmp_path = f.name
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8"}
        proc = subprocess.run(
            [sys.executable, "-I", tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
            check=False,
        )
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith("__RL_RESULT__:"):
                import json

                payload = json.loads(line.split(":", 1)[1])
                return (
                    True,
                    int(payload.get("passed", 0)),
                    int(payload.get("total", len(tests))),
                    str(payload.get("err", "")),
                )
        err_msg = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()[:160]
        return True, 0, len(tests), err_msg
    except subprocess.TimeoutExpired:
        return True, 0, len(tests), "TimeoutError"
    except Exception as exc:
        return True, 0, len(tests), f"{type(exc).__name__}: {exc}"
    finally:
        if tmp_path:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)


@dataclass
class PythonCodeVerifier:
    """Sandboxed Python execution verifier with dense partial-test credit + strict pass@1."""

    name: str = "code"
    timeout_s: float = 2.0
    format_bonus: float = 0.02
    strict_eval: bool = False

    def score(self, trajectory: Trajectory) -> RewardResult:
        text = str(trajectory.metadata.get("response_text", ""))
        tests_raw = trajectory.metadata.get("tests", [])
        tests = [str(t) for t in tests_raw]
        setup_code = str(trajectory.metadata.get("setup_code", ""))
        fn_header = str(trajectory.metadata.get("fn_header", ""))

        code = extract_python_code(text, fn_header=fn_header)
        syntax_ok, n_pass, n_tot, err = run_python_tests_sandboxed(
            code, tests, setup_code=setup_code, timeout_s=self.timeout_s
        )
        all_passed = syntax_ok and n_tot > 0 and (n_pass == n_tot)
        fmt_ok = has_valid_think_format(text) and ("```" in text)
        rep = detect_repetition_loop(text)

        if self.strict_eval:
            return RewardResult(
                reward=1.0 if all_passed else 0.0,
                passed=all_passed,
                diagnostics={
                    "syntax_ok": syntax_ok,
                    "passed_tests": n_pass,
                    "total_tests": n_tot,
                    "err": err,
                    "format_ok": fmt_ok,
                },
            )

        if all_passed:
            reward = 1.0 + (self.format_bonus if fmt_ok else 0.0)
        elif syntax_ok and n_tot > 0:
            # Dense partial credit: 0.10 for valid syntax + up to 0.70 for passing subset of tests
            reward = 0.10 + 0.70 * (n_pass / n_tot) + (self.format_bonus if fmt_ok else 0.0)
        else:
            reward = 0.0
        if rep:
            reward -= 0.25

        return RewardResult(
            reward=float(reward),
            passed=all_passed,
            diagnostics={
                "syntax_ok": syntax_ok,
                "passed_tests": n_pass,
                "total_tests": n_tot,
                "err": err,
                "format_ok": fmt_ok,
                "repetition": rep,
            },
        )


# ---------------------------------------------------------------------------
# Verifier 3: Science / Multiple-Choice Reasoning (ARC, SciQ)
# ---------------------------------------------------------------------------


def extract_mcq_letter(text: str, valid_letters: tuple[str, ...] = ("A", "B", "C", "D")) -> str | None:
    """Extract a single unambiguous option letter (A/B/C/D/E), rejecting multi-letter dumps."""
    _, after = strip_think_block(text)
    region = (after if after else text).replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    valid = {c.upper() for c in valid_letters}

    # Priority 1: `#### B` or `#### B) Mars`
    m_hash = list(_HASH_ANS_RE.finditer(region))
    if m_hash:
        cand = m_hash[-1].group(1).strip()
        m_lead = re.match(r"^\(?([A-E])\)?(?:[\s).:]|$)", cand, re.IGNORECASE)
        if m_lead and m_lead.group(1).upper() in valid:
            return m_lead.group(1).upper()

    # Priority 2: `\boxed{B}`
    boxed = extract_boxed(region)
    if boxed is not None:
        m_lead = re.match(r"^\(?([A-E])\)?(?:[\s).:]|$)", boxed.strip(), re.IGNORECASE)
        if m_lead and m_lead.group(1).upper() in valid:
            return m_lead.group(1).upper()

    # Priority 3: `Answer: B`
    m_ans = list(_FINAL_ANS_RE.finditer(region))
    if m_ans:
        cand = m_ans[-1].group(1).strip()
        m_lead = re.match(r"^\(?([A-E])\)?(?:[\s).:]|$)", cand, re.IGNORECASE)
        if m_lead and m_lead.group(1).upper() in valid:
            return m_lead.group(1).upper()

    # Priority 4: leading option at start of post-think text (only if not listing all options!)
    found = [c.upper() for c in _MCQ_LETTER_RE.findall(region) if c.upper() in valid]
    if len(set(found)) == 1:
        return found[0]
    m_first = re.match(r"^\(?([A-E])\)?(?:[\s).:]|$)", region, re.IGNORECASE)
    if m_first and m_first.group(1).upper() in valid and len(set(found)) <= 2:
        return m_first.group(1).upper()
    return None


@dataclass
class MCQVerifier:
    """Multiple-choice science/reasoning verifier (ARC-Challenge, ARC-Easy, SciQ)."""

    name: str = "science"
    format_bonus: float = 0.02
    repetition_penalty: float = 0.25
    strict_eval: bool = False

    def score(self, trajectory: Trajectory) -> RewardResult:
        text = str(trajectory.metadata.get("response_text", ""))
        gold = str(trajectory.metadata.get("answer", "")).strip().upper()
        choices_raw = trajectory.metadata.get("valid_letters", ("A", "B", "C", "D"))
        valid = tuple(str(c).upper() for c in choices_raw)

        pred = extract_mcq_letter(text, valid_letters=valid)
        correct = pred is not None and pred == gold
        _, after = strip_think_block(text)
        fmt_ok = has_valid_think_format(text) and bool(_HASH_ANS_RE.search(after))
        rep = detect_repetition_loop(text)

        if self.strict_eval:
            return RewardResult(
                reward=1.0 if correct else 0.0,
                passed=correct,
                diagnostics={"pred": pred, "gold": gold, "format_ok": fmt_ok},
            )

        reward = (1.0 if correct else 0.0) + (self.format_bonus if fmt_ok else 0.0)
        if rep:
            reward -= self.repetition_penalty
        return RewardResult(
            reward=float(reward),
            passed=correct,
            diagnostics={
                "pred": pred,
                "gold": gold,
                "format_ok": fmt_ok,
                "repetition": rep,
            },
        )


# ---------------------------------------------------------------------------
# Verifier 4: Formal Logic, Boolean & Algorithmic Tracing
# ---------------------------------------------------------------------------


def normalize_logic_answer(raw: str) -> str:
    s = raw.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    s = s.strip("`\"'.").strip()
    low = s.lower()
    if low in {"true", "yes", "t"}:
        return "true"
    if low in {"false", "no", "f"}:
        return "false"
    return normalize_math_string(s).lower()


@dataclass
class LogicVerifier:
    """Deterministic verifier for Boolean logic, sequence deduction, and code-state tracing."""

    name: str = "logic"
    format_bonus: float = 0.02
    repetition_penalty: float = 0.25
    strict_eval: bool = False

    def score(self, trajectory: Trajectory) -> RewardResult:
        text = str(trajectory.metadata.get("response_text", ""))
        gold = str(trajectory.metadata.get("answer", ""))
        _, after = strip_think_block(text)
        region = after if after else text

        pred: str | None = None
        source = "none"
        m_hash = list(_HASH_ANS_RE.finditer(region))
        if m_hash:
            pred = m_hash[-1].group(1).strip()
            source = "hash"
        else:
            boxed = extract_boxed(region)
            if boxed is not None:
                pred = boxed
                source = "boxed"
            else:
                m_fin = list(_FINAL_ANS_RE.finditer(region))
                if m_fin:
                    pred = m_fin[-1].group(1).strip()
                    source = "final_phrase"
                else:
                    toks = re.findall(r"\b(?:true|false|yes|no|-?\d+)\b", region, re.IGNORECASE)
                    if toks:
                        pred = toks[-1]
                        source = "last_token"

        g_norm = normalize_logic_answer(gold)
        p_norm = normalize_logic_answer(pred) if pred is not None else ""
        correct = bool(p_norm) and (
            p_norm == g_norm or math_answers_equivalent(pred, gold)
        )
        fmt_ok = has_valid_think_format(text) and source in ("hash", "boxed")
        rep = detect_repetition_loop(text)

        if self.strict_eval:
            return RewardResult(
                reward=1.0 if correct else 0.0,
                passed=correct,
                diagnostics={"pred": pred, "gold": gold, "source": source, "format_ok": fmt_ok},
            )

        reward = (1.0 if correct else 0.0) + (self.format_bonus if fmt_ok else 0.0)
        if rep:
            reward -= self.repetition_penalty
        return RewardResult(
            reward=float(reward),
            passed=correct,
            diagnostics={
                "pred": pred,
                "gold": gold,
                "source": source,
                "format_ok": fmt_ok,
                "repetition": rep,
            },
        )


# ---------------------------------------------------------------------------
# Multi-Domain Dispatcher
# ---------------------------------------------------------------------------


class CompositeVerifier:
    """Route each trajectory to its domain verifier via `trajectory.metadata['domain']`."""

    name: str = "composite"

    def __init__(self, *, strict_eval: bool = False, code_timeout_s: float = 2.0) -> None:
        self._verifiers: dict[str, Any] = {
            "math": MathVerifier(strict_eval=strict_eval),
            "code": PythonCodeVerifier(strict_eval=strict_eval, timeout_s=code_timeout_s),
            "science": MCQVerifier(strict_eval=strict_eval),
            "logic": LogicVerifier(strict_eval=strict_eval),
        }

    def score(self, trajectory: Trajectory) -> RewardResult:
        domain = str(trajectory.metadata.get("domain", "math")).lower()
        verifier = self._verifiers.get(domain, self._verifiers["math"])
        return verifier.score(trajectory)
