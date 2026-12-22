"""Deterministic verifiers (Math, Code AST+Unit-Tests, Logic), anti-slop hygiene & MinHash dedup."""

from __future__ import annotations

import ast
import hashlib
import math
import re
import typing
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np

from experiments.byte_patch_ncm.primer_gen.seeds import PrimerSeed

# Meta-chatter / cliché openers rejected strictly so the warming corpus stays clean and diverse
_BANNED_OPENERS: tuple[str, ...] = (
    "once upon a time",
    "in a world",
    "in the vast world",
    "imagine ",
    "picture this",
    "in today's",
    "let's dive",
    "sure,",
    "sure!",
    "certainly",
    "here is ",
    "here's ",
    "of course",
    "as an ai",
)

_FORBIDDEN_CODE_NODES = (ast.Global, ast.Nonlocal, ast.Delete)
_FORBIDDEN_CALLS = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "__import__",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
    }
)

_SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "chr": chr,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "frozenset": frozenset,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "ord": ord,
    "pow": pow,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "True": True,
    "False": False,
    "None": None,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "IndexError": IndexError,
    "KeyError": KeyError,
    "RuntimeError": RuntimeError,
    # Common typing annotations allowed when LLM includes `from typing import ...`
    "Any": typing.Any,
    "Dict": dict,
    "List": list,
    "Optional": typing.Optional,
    "Sequence": typing.Sequence,
    "Set": set,
    "Tuple": tuple,
    "Union": typing.Union,
}


@dataclass(frozen=True)
class VerifyResult:
    ok: bool
    reason: str
    cleaned_text: str = ""
    n_bytes: int = 0


def clean_generated_text(raw: str) -> str:
    """Strip Qwen think tags (if any), stray outer quotes, and normalize whitespace cleanly."""
    text = raw.strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _ngram_diversity_ok(text: str, min_ratio: float = 0.55) -> bool:
    """Detect degenerate LLM repetition loops via 5-word shingle uniqueness ratio."""
    words = re.findall(r"[a-zA-Z0-9_]+", text.lower())
    if len(words) < 35:
        return False
    shingles = [tuple(words[i : i + 5]) for i in range(len(words) - 4)]
    if not shingles:
        return False
    return (len(set(shingles)) / float(len(shingles))) >= min_ratio


def verify_hygiene(text: str, *, min_bytes: int = 240, max_bytes: int = 4800) -> tuple[bool, str]:
    b = text.encode("utf-8", errors="strict")
    n_b = len(b)
    if n_b < min_bytes:
        return False, f"too_short:{n_b}"
    if n_b > max_bytes:
        return False, f"too_long:{n_b}"
    low = text.lstrip().lower()
    for bad in _BANNED_OPENERS:
        if low.startswith(bad):
            return False, f"banned_opener:{bad.strip()}"
    if "as an ai" in low or "language model" in low:
        return False, "meta_ai_chatter"
    if not _ngram_diversity_ok(text):
        return False, "low_ngram_diversity"
    ascii_ratio = sum(1 for ch in text if ord(ch) < 128) / max(1, len(text))
    if ascii_ratio < 0.90:
        return False, f"low_ascii:{ascii_ratio:.2f}"
    return True, "ok"


def _parse_number_or_fraction(s: str) -> Fraction | None:
    s = (
        s.strip()
        .strip("*`_")
        .rstrip(".")
        .replace(",", "")
        .replace("$", "")
        .replace("%", "")
    )
    m_frac = re.search(r"-?\d+\s*/\s*\d+", s)
    if m_frac:
        try:
            num_s, den_s = m_frac.group(0).split("/")
            den = int(den_s.strip())
            if den != 0:
                return Fraction(int(num_s.strip()), den)
        except ValueError:
            pass
    m_num = re.search(r"-?\d+(?:\.\d+)?", s)
    if m_num:
        try:
            return Fraction(m_num.group(0))
        except ValueError:
            return None
    return None


def verify_math_doc(text: str, expected: str) -> tuple[bool, str]:
    """Verify exact rational/numeric match on the `Final Answer:` line."""
    matches = list(re.finditer(r"Final\s+Answer\s*:\s*([^\n]+)", text, flags=re.IGNORECASE))
    if not matches:
        return False, "missing_final_answer_line"
    ans_line = matches[-1].group(1).strip()
    exp_f = _parse_number_or_fraction(expected)
    got_f = _parse_number_or_fraction(ans_line)
    if exp_f is None or got_f is None:
        return (expected.strip().lower() in ans_line.lower()), "string_fallback"
    if abs(float(got_f) - float(exp_f)) <= 1e-6:
        return True, "ok"
    return False, f"math_mismatch:got={got_f},exp={exp_f}"


def _extract_python_blocks(text: str) -> list[str]:
    return [
        m.group(1).strip()
        for m in re.finditer(r"```(?:python|py)\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    ]


class _StepBudgetTransformer(ast.NodeTransformer):
    """Inject a deterministic execution step budget into loops & functions to prevent hangs."""

    def __init__(self, max_steps: int = 5000) -> None:
        self.max_steps = max_steps

    def _guard_stmts(self) -> list[ast.stmt]:
        return ast.parse(
            f"__osai_s[0] += 1\nif __osai_s[0] > {self.max_steps}:\n    raise RuntimeError('step_limit')"
        ).body

    def visit_ImportFrom(self, node: ast.ImportFrom) -> ast.AST | None:
        # Typing-only imports were already verified safe and injected into _SAFE_BUILTINS
        if node.module == "typing":
            return None
        return node

    def visit_While(self, node: ast.While) -> ast.AST:
        self.generic_visit(node)
        node.body = self._guard_stmts() + node.body
        return node

    def visit_For(self, node: ast.For) -> ast.AST:
        self.generic_visit(node)
        node.body = self._guard_stmts() + node.body
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        self.generic_visit(node)
        node.body = self._guard_stmts() + node.body
        return node


def _check_and_instrument_ast(code_src: str, max_steps: int = 5000) -> tuple[bool, str, ast.Module | None]:
    try:
        tree = ast.parse(code_src)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc.msg}", None

    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_CODE_NODES):
            return False, f"forbidden_node:{type(node).__name__}", None
        if isinstance(node, ast.Import):
            return False, "forbidden_node:Import", None
        if isinstance(node, ast.ImportFrom) and node.module != "typing":
            return False, f"forbidden_node:ImportFrom({node.module})", None
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
            return False, f"forbidden_call:{node.func.id}", None
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False, f"forbidden_dunder:{node.attr}", None
        if isinstance(node, ast.Name) and node.id.startswith("__osai_"):
            return False, "forbidden_reserved_name", None

    transformed = _StepBudgetTransformer(max_steps=max_steps).visit(tree)
    assert isinstance(transformed, ast.Module)
    # Strip top-level statements that aren't function defs (e.g. demo prints/asserts outside def)
    # Wait: keep simple helper defs/constants, just prepend the step counter
    transformed.body = ast.parse("__osai_s = [0]").body + transformed.body
    ast.fix_missing_locations(transformed)
    return True, "ok", transformed


def verify_code_doc(text: str, func_name: str, tests: list[dict[str, Any]]) -> tuple[bool, str]:
    """Deterministically AST-check, step-guard, and execute all unit tests on generated Python."""
    blocks = _extract_python_blocks(text)
    if not blocks:
        return False, "missing_python_block"
    code_src = next((b for b in blocks if f"def {func_name}" in b), blocks[0])
    ok_ast, reason, tree = _check_and_instrument_ast(code_src)
    if not ok_ast or tree is None:
        return False, reason

    ns: dict[str, Any] = {"__builtins__": _SAFE_BUILTINS}
    try:
        exec(compile(tree, "<primer_code>", "exec"), ns, ns)
    except Exception as exc:
        return False, f"exec_error:{type(exc).__name__}"

    fn = ns.get(func_name)
    if not callable(fn):
        return False, f"missing_func:{func_name}"

    for ti, tc in enumerate(tests):
        ns["__osai_s"][0] = 0
        # Copy list/dict args so buggy in-place mutation doesn't corrupt shared test fixtures
        args_copy = [a.copy() if isinstance(a, (list, dict, set)) else a for a in tc["args"]]
        try:
            got = fn(*args_copy)
        except Exception as exc:
            return False, f"test_{ti}_exc:{type(exc).__name__}"
        exp = tc["expected"]
        if isinstance(exp, float) and isinstance(got, (int, float)):
            if not math.isclose(float(got), exp, rel_tol=1e-5, abs_tol=1e-5):
                return False, f"test_{ti}_mismatch"
        elif got != exp:
            if isinstance(exp, tuple) and isinstance(got, list) and tuple(got) == exp:
                continue
            if (
                isinstance(exp, list)
                and isinstance(got, list)
                and len(exp) == len(got)
                and all(
                    isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and list(a) == list(b)
                    for a, b in zip(exp, got, strict=True)
                )
            ):
                continue
            return False, f"test_{ti}_mismatch:got={got!r},exp={exp!r}"
    return True, "ok"


def verify_logic_doc(text: str, expected: str, distractors: list[str]) -> tuple[bool, str]:
    """Verify exact conclusion on the `Final Answer:` line with zero distractor ambiguity."""
    matches = list(re.finditer(r"Final\s+Answer\s*:\s*([^\n]+)", text, flags=re.IGNORECASE))
    if not matches:
        return False, "missing_final_answer_line"
    ans_line = matches[-1].group(1).strip().strip("*`_.").lower()
    exp_l = expected.strip().lower()
    if not re.search(rf"\b{re.escape(exp_l)}\b", ans_line):
        return False, f"logic_missing_expected:{exp_l}"
    for d in distractors:
        dl = d.strip().lower()
        if dl and dl != exp_l and re.search(rf"\b{re.escape(dl)}\b", ans_line):
            return False, f"logic_distractor_present:{dl}"
    return True, "ok"


def verify_document(raw_text: str, seed: PrimerSeed) -> VerifyResult:
    """Clean and deterministically verify one generated primer document."""
    cleaned = clean_generated_text(raw_text)
    ok_h, r_h = verify_hygiene(cleaned)
    if not ok_h:
        return VerifyResult(ok=False, reason=r_h)

    if seed.verify_kind == "math":
        ok_v, r_v = verify_math_doc(cleaned, str(seed.verify_meta["expected"]))
        if not ok_v:
            return VerifyResult(ok=False, reason=r_v)
    elif seed.verify_kind == "code":
        ok_v, r_v = verify_code_doc(
            cleaned,
            str(seed.verify_meta["func_name"]),
            list(seed.verify_meta["tests"]),
        )
        if not ok_v:
            return VerifyResult(ok=False, reason=r_v)
    elif seed.verify_kind == "logic":
        ok_v, r_v = verify_logic_doc(
            cleaned,
            str(seed.verify_meta["expected"]),
            list(seed.verify_meta.get("distractors", ())),
        )
        if not ok_v:
            return VerifyResult(ok=False, reason=r_v)
    elif seed.verify_kind == "mod_words":
        from experiments.byte_patch_ncm.primer_gen.mod_arith import verify_mod_words_doc

        ok_v, r_v = verify_mod_words_doc(cleaned, str(seed.verify_meta["expected_word"]))
        if not ok_v:
            return VerifyResult(ok=False, reason=r_v)

    return VerifyResult(
        ok=True,
        reason="ok",
        cleaned_text=cleaned,
        n_bytes=len(cleaned.encode("utf-8")),
    )


class MinHashDeduper:
    """Fast vectorized exact BLAKE2b + 64-hash banded MinHash LSH near-deduplicator.

    Default `n_bands=8` (`8` rows/band): catches near-duplicates (`Jaccard >= 0.78`)
    with >70-99% recall while keeping false positives on distinct lessons (`J <= 0.40`) <0.5%.
    """

    _A_NP = np.array(
        [(0x9E3779B1 * (i + 1) + 0x517CC1B7) & 0xFFFFFFFF for i in range(64)],
        dtype=np.uint64,
    )
    _B_NP = np.array(
        [(0x85EBCA6B * (i + 7) + 0xC2B2AE35) & 0xFFFFFFFF for i in range(64)],
        dtype=np.uint64,
    )

    def __init__(self, n_bands: int = 8) -> None:
        assert 64 % n_bands == 0
        self.n_bands = n_bands
        self.rows_per_band = 64 // n_bands
        self._exact: set[bytes] = set()
        self._bands: list[set[bytes]] = [set() for _ in range(n_bands)]

    def is_duplicate_and_add(self, text: str) -> tuple[bool, str]:
        norm = " ".join(text.lower().split())
        exact_h = hashlib.blake2b(norm.encode("utf-8", errors="ignore"), digest_size=12).digest()
        if exact_h in self._exact:
            return True, "exact"

        words = re.findall(r"[a-z0-9_]+", norm)
        if len(words) < 5:
            self._exact.add(exact_h)
            return False, "ok"

        shingles = np.fromiter(
            (
                int.from_bytes(
                    hashlib.blake2b(" ".join(words[i : i + 5]).encode("utf-8"), digest_size=4).digest(),
                    "little",
                )
                for i in range(len(words) - 4)
            ),
            dtype=np.uint64,
        )
        # Vectorized (S, 64) universal hash -> min per hash function
        hv = (shingles[:, None] * self._A_NP[None, :] + self._B_NP[None, :]) & np.uint64(0xFFFFFFFF)
        sig = hv.min(axis=0).astype(np.uint32)

        rpb = self.rows_per_band
        band_keys = [sig[bi * rpb : (bi + 1) * rpb].tobytes() for bi in range(self.n_bands)]
        if any(bk in self._bands[bi] for bi, bk in enumerate(band_keys)):
            return True, "near"

        self._exact.add(exact_h)
        for bi, bk in enumerate(band_keys):
            self._bands[bi].add(bk)
        return False, "ok"
