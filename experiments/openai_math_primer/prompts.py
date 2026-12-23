"""High-`ic_drop`, Ultra-Digestible Primer Prompt Synthesis & Verifier for `openai/math`.

Converts extracted `MathUnit`s (`paper_overview`, `proof_unit`, `section_strategy`,
`python_verify`, `reasoning_trace`) into 5 structured, self-contained pedagogical modes across
`T0 / T1 / T2` difficulty tiers—explicitly designed to maximize in-context compressibility drop
(`ic_drop`) and educational value (`dv`) while preserving 100% mathematical truth and zero raw
LaTeX command clutter.
"""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass

from experiments.byte_patch_ncm.primer_gen.verify import (
    VerifyResult,
    clean_generated_text,
    verify_hygiene,
)
from experiments.openai_math_primer.extract import MathUnit
from experiments.primer_v2.grok_circuits import _V2_BANNED_HINT, _V2_NAMES, _V2_OPENINGS

# Tighter raw-LaTeX detector: reject raw TeX command dumps while allowing clean ASCII/Unicode math
_RAW_LATEX_RE = re.compile(
    r"\\(?:begin|end|section|subsection|subsubsection|mathbb|mathcal|mathfrak|mathbf|mathrm|"
    r"operatorname|frac|dfrac|tfrac|sum|prod|int|iint|oint|alpha|beta|gamma|delta|epsilon|"
    r"varepsilon|zeta|theta|lambda|sigma|omega|infty|leq|geq|neq|subset|subseteq|times|cdot|"
    r"rightarrow|longrightarrow|implies|iff|cite|ref|eqref|label|text|textbf|textit)\b"
)

_STYLE_RULES = (
    "Formatting & Quality Rules (MANDATORY):\n"
    "- Write in crystal-clear, natural plain English + clean readable ASCII/Unicode math "
    "(e.g., `Re(s) > 11/12`, `x^2 + y^2`, `<=`, `>=`, `->`, `sum over n <= N`, `sqrt(n)`).\n"
    "- ZERO raw LaTeX commands (never write `\\begin`, `\\frac`, `\\mathbb`, `\\alpha`, `\\sum`, `\\cite`, `$$`).\n"
    "- Define every symbol or term cleanly in plain words the first time you introduce it.\n"
    "- Make the reasoning 100% SELF-CONTAINED and logically tight: every numbered step or conclusion "
    "must explicitly build on values, definitions, or facts established earlier in the text.\n"
    "- Zero filler intros ('In this article...', 'Sure! Here is...', 'Let us dive into...'). Start directly.\n"
    f"{_V2_BANNED_HINT}"
)


@dataclass(frozen=True)
class OpenAIMathSeed:
    seed_id: str
    unit_id: str
    pillar: str  # mode name: toy_to_frontier | proof_anatomy | story_intuition | socratic_obstruction | verify_boundary | code_verify | trace_walkthrough
    difficulty_tier: str  # T0 | T1 | T2
    topic: str
    prompt: str
    source_slug: str
    family_id: str
    subject: str
    unit_kind: str
    lean_verified: bool
    is_landmark: bool
    anchors: tuple[str, ...]
    min_bytes: int = 1100
    max_bytes: int = 6800


def _source_context_block(unit: MathUnit) -> str:
    parts = [
        f"Subject: {unit.subject}",
        f"Paper Title: {unit.paper_title}",
        f"Unit: {unit.unit_title}",
        f"Formally Verified in Lean 4: {'Yes' if unit.lean_verified else 'Research manuscript'}",
    ]
    if unit.context_text:
        parts.append(f"Context / Setup:\n{unit.context_text[:700]}")
    if unit.statement_text:
        parts.append(f"Core Statement:\n{unit.statement_text[:1300]}")
    if unit.proof_or_body_text:
        parts.append(f"Proof / Technical Material:\n{unit.proof_or_body_text[:2100]}")
    return "\n\n".join(parts)


def choose_mode_for_unit(unit: MathUnit, rng: random.Random, *, pass_idx: int = 0) -> tuple[str, str]:
    """Pick `(mode, difficulty_tier)` tailored to the source unit kind and pass index."""
    if unit.unit_kind == "python_verify":
        return ("code_verify", "T2")
    if unit.unit_kind == "reasoning_trace":
        return ("trace_walkthrough", "T1" if pass_idx % 2 == 0 else "T2")

    if unit.unit_kind == "paper_overview":
        cycle = [
            ("story_intuition", "T0"),
            ("toy_to_frontier", "T1"),
            ("socratic_obstruction", "T1"),
            ("proof_anatomy", "T2"),
        ]
        return cycle[pass_idx % len(cycle)]

    if unit.unit_kind == "section_strategy":
        cycle = [
            ("toy_to_frontier", "T1"),
            ("story_intuition", "T0"),
            ("socratic_obstruction", "T1"),
            ("verify_boundary", "T2"),
        ]
        return cycle[pass_idx % len(cycle)]

    # `proof_unit` (the core 16K+ theorem/lemma+proof blocks!)
    # Weighted 25-slot Pass-0 schedule (36% toy_to_frontier, 24% proof_anatomy, 20% verify_boundary,
    # 12% socratic_obstruction, 8% story_intuition), and Pass >= 1 strictly rotates to a distinct mode!
    _proof_modes = [
        ("toy_to_frontier", "T1"),
        ("proof_anatomy", "T2"),
        ("verify_boundary", "T2"),
        ("socratic_obstruction", "T1"),
        ("story_intuition", "T0"),
    ]
    _w_idx = [0] * 9 + [1] * 6 + [2] * 5 + [3] * 3 + [4] * 2  # len=25
    h0 = int(hashlib.blake2b(unit.unit_id.encode(), digest_size=2).hexdigest(), 16)
    base_slot = _w_idx[h0 % len(_w_idx)]
    if pass_idx == 0:
        m0, t0 = _proof_modes[base_slot]
        if m0 == "proof_anatomy" and rng.random() < 0.40:
            t0 = "T1"
        return (m0, t0)
    return _proof_modes[(base_slot + pass_idx) % len(_proof_modes)]


def build_openai_math_seed(
    unit: MathUnit,
    *,
    mode: str,
    tier: str,
    seed_salt: int,
) -> OpenAIMathSeed:
    """Build one high-`ic_drop`, primer-style synthesis prompt from an extracted `MathUnit`."""
    h_int = int(hashlib.blake2b(f"{unit.unit_id}|{mode}|{seed_salt}".encode(), digest_size=4).hexdigest(), 16)
    rng = random.Random(h_int)
    name1, name2 = rng.sample(_V2_NAMES, 2)
    opening = rng.choice(_V2_OPENINGS)
    src = _source_context_block(unit)

    if mode == "toy_to_frontier":
        prompt = (
            f"Transform this frontier mathematics result into a tight, complete, self-contained 'Concrete Toy Case -> "
            f"Frontier Insight' primer lesson (300-440 words; finish every section cleanly).\n\n"
            f"{src}\n\n"
            f"Required Structure:\n"
            f"1) Plain-English Problem Setup: State directly what mathematical object we are studying and the core question.\n"
            f"2) Concrete Hand-Checkable Toy Case: Construct a small, explicit example (small concrete integers, "
            f"a small finite graph/grid, a low-degree polynomial, or a 2D/3D toy case) and compute EVERY step "
            f"explicitly with exact intermediate numbers/checks so a reader can verify it line by line.\n"
            f"3) Where Naive Scaling Breaks: Explain precisely what obstruction appears when you move from the "
            f"small toy case to the general setting.\n"
            f"4) How the Real Proof Mechanism Solves It: Map each piece of your toy example directly onto the "
            f"key move/bound/invariant used in the actual theorem/proof above.\n"
            f"5) Key Takeaway & Quick Check: 2 crisp summary lines linking the toy check to the general claim.\n\n"
            f"Start directly with section 1) without fictional framing.\n{_STYLE_RULES}"
        )
    elif mode == "proof_anatomy":
        prompt = (
            f"Translate this real mathematical theorem/lemma and its proof into a crystal-clear, complete "
            f"'Proof Mechanics Walkthrough' (320-460 words; finish every section cleanly) that teaches *how* the proof works.\n\n"
            f"{src}\n\n"
            f"Required Structure:\n"
            f"1) Objects & Goal: Define every object and hypothesis in plain English (no undefined symbols).\n"
            f"2) Concrete Sanity Check: Plug in one tiny, explicit numerical or small-dimension test case (3-5 lines "
            f"of exact arithmetic) to verify what the statement predicts before proving it.\n"
            f"3) Why a Direct Attack Fails & The Key Move: Identify the exact mathematical obstruction, then name "
            f"and explain the central trick used in the proof (splitting scales, invariant, energy/monotonicity "
            f"bound, reduction, duality, contradiction).\n"
            f"4) Numbered Logical Chain (Step 1 -> Step 2 -> Step 3 -> Step 4 -> Conclusion): Walk cleanly through "
            f"the exact logical implications from the source proof, explicitly citing which earlier step or "
            f"hypothesis justifies each link until the target claim closes.\n\n"
            f"Start directly with section 1) without fictional characters.\n{_STYLE_RULES}"
        )
    elif mode == "story_intuition":
        prompt = (
            f"Distill this frontier mathematical discovery into an approachable, complete 'Guided Puzzle -> "
            f"Worked Calculation -> Theorem Bridge' lesson (280-420 words; finish every section cleanly) for a foundational STEM primer (T0).\n\n"
            f"{src}\n\n"
            f"Required Structure:\n"
            f"1) Concrete Visual Puzzle: In 3-4 crisp sentences, show {name1} facing a tangible geometric, "
            f"grid, counting, or physical puzzle that directly mirrors this mathematical problem.\n"
            f"2) Worked Trial 1 (Why the Naive Guess Fails): Write out an explicit small-number test (with "
            f"exact numbers, inputs, and intermediate values) showing {name1}'s intuitive first guess breaking down.\n"
            f"3) Worked Trial 2 (The Sharper Structural Rule): Compute the exact same small-number case using "
            f"the key invariant, balance law, or split from the paper, verifying line by line why it works.\n"
            f"4) Plain-English Bridge to the Real Theorem: Connect each variable in the worked example directly "
            f"back to the real theorem/concept in clear plain English.\n\n"
            f"{opening}\n{_STYLE_RULES}"
        )
    elif mode == "socratic_obstruction":
        prompt = (
            f"Write a sharp, complete 6-to-8-turn Socratic dialogue (300-440 words; end with a complete closing summary) between {name1} "
            f"(apprentice) and {name2} (mentor) unpacking the exact mechanism behind this mathematical result.\n\n"
            f"{src}\n\n"
            f"Required Progression:\n"
            f"- Turn 1-2: {name1} proposes a tempting naive shortcut or weaker hypothesis.\n"
            f"- Turn 3-4: {name2} walks {name1} through a concrete small-number counterexample (computing explicit "
            f"numbers/quantities step by step) that breaks the naive attempt and pinpoints the exact obstruction.\n"
            f"- Turn 5-6: Together they introduce the real proof's key reduction, bound, or missing condition "
            f"and recompute on the test case to verify step by step why it eliminates the obstruction.\n"
            f"- Final Turn: {name1} restates the complete logical chain crisply in 3-4 sentences.\n\n"
            f"{opening}\n{_STYLE_RULES}"
        )
    elif mode == "verify_boundary":
        prompt = (
            f"Write a rigorous, complete, self-contained 'Hypothesis & Boundary Audit' lesson (300-450 words; "
            f"choose your valid concrete example carefully before writing so every check succeeds cleanly without backtracking).\n\n"
            f"{src}\n\n"
            f"Required Structure:\n"
            f"1) Hypothesis Checklist: List the exact conditions H1, H2, ... required by the statement in plain English.\n"
            f"2) Stress-Testing the Hypotheses: For at least two conditions, show a concrete numerical or small "
            f"explicit counterexample (with exact values) proving what breaks if that condition is dropped.\n"
            f"3) Explicit Verification Case: Walk through one clean, valid concrete instance (explicit small parameters "
            f"and intermediate numbers) where EVERY hypothesis H1, H2, ... holds cleanly and compute the exact quantitative "
            f"or structural conclusion that follows.\n"
            f"4) Final Verification Summary: State clearly what the theorem guarantees and its sharp boundary.\n\n"
            f"Start directly with section 1) without fictional framing.\n{_STYLE_RULES}"
        )
    elif mode == "code_verify":
        prompt = (
            f"Turn this frontier mathematics computational verification script into a clear, complete, self-contained "
            f"'Mathematical Idea + Executable Check' lesson (300-460 words; finish every section cleanly).\n\n"
            f"{src}\n\n"
            f"Required Structure:\n"
            f"1) Mathematical Claim Being Checked: Explain in plain English what inequality, combinatorial case, "
            f"exact identity, or counterexample the script verifies.\n"
            f"2) Algorithm & Exactness Guard: Explain step by step how the calculation avoids floating-point "
            f"errors or brute-force blowup (e.g., exact integers/rationals, pruning, symmetry reduction).\n"
            f"3) Clean Miniature Python Demonstration: Include one compact, readable, self-contained Python "
            f"snippet (10-25 lines) illustrating the core check on a small parameter value, followed by the "
            f"exact traced output and how it connects to the paper's proof.\n\n"
            f"Start directly with section 1) without fictional framing.\n{_STYLE_RULES}"
        )
    else:  # trace_walkthrough
        prompt = (
            f"Distill this abridged research reasoning trace into a crisp, complete, self-contained 'Worked Discovery "
            f"Lab' walkthrough (320-460 words; finish every section cleanly) in plain English.\n\n"
            f"{src}\n\n"
            f"Required Structure:\n"
            f"1) The Frontier Problem: State the exact target claim, inequality, or construction in plain English.\n"
            f"2) Concrete Miniature Probe & First Dead End: Test the naive first strategy on an explicit small "
            f"parameter case (computing actual numbers/bounds line by line) and show the exact diagnostic ratio "
            f"or failure term that forced a stall.\n"
            f"3) The Strategic Pivot: State the sharper reformulation, auxiliary object, or bound that resolves "
            f"that exact failure term, and re-check it on the small case.\n"
            f"4) Numbered Closing Chain (Step 1 -> Step 2 -> Step 3 -> Conclusion): Trace the logical links from "
            f"the pivot to the final result.\n\n"
            f"Start directly with section 1) without fictional framing.\n{_STYLE_RULES}"
        )

    return OpenAIMathSeed(
        seed_id=f"omath_{unit.unit_id}_{mode}_{tier}_{seed_salt}",
        unit_id=unit.unit_id,
        pillar=mode,
        difficulty_tier=tier,
        topic=f"{unit.subject.lower().replace(' ', '_')[:28]}:{unit.family_id}:{mode}",
        prompt=prompt,
        source_slug=unit.slug,
        family_id=unit.family_id,
        subject=unit.subject,
        unit_kind=unit.unit_kind,
        lean_verified=unit.lean_verified,
        is_landmark=unit.is_landmark,
        anchors=tuple(unit.anchors),
        min_bytes=1100,
        max_bytes=6800,
    )


_RAMBLE_PATTERNS = (
    "wait, this fails",
    "wait, that fails",
    "wait — this fails",
    "wait—this fails",
    "wait, let me fix",
    "let me fix that",
    "oops,",
    "actually, wait",
    "wait, i made a mistake",
)


def verify_openai_math_doc(
    raw_text: str,
    seed: OpenAIMathSeed,
    *,
    finish_reason: str = "stop",
) -> VerifyResult:
    """Deterministically verify completeness, hygiene, zero raw-LaTeX dumps, and real concept grounding."""
    if finish_reason and finish_reason != "stop":
        return VerifyResult(ok=False, reason=f"length_truncated:{finish_reason}")

    cleaned = clean_generated_text(raw_text)
    ok_h, r_h = verify_hygiene(cleaned, min_bytes=seed.min_bytes, max_bytes=seed.max_bytes)
    if not ok_h:
        return VerifyResult(ok=False, reason=r_h)

    # Strictly enforce complete sentence / block termination (zero mid-sentence truncations!)
    stripped = cleaned.rstrip()
    if not stripped or stripped[-1] not in ".!?\"'`)]}\u201d\u2019":
        return VerifyResult(ok=False, reason="truncated_ending")

    low_full = cleaned.lower()
    for bad_r in _RAMBLE_PATTERNS:
        if bad_r in low_full:
            return VerifyResult(ok=False, reason="self_correction_ramble")

    # Strictly reject raw LaTeX macro walls (allow at most 1 stray macro)
    tex_hits = _RAW_LATEX_RE.findall(cleaned)
    if len(tex_hits) >= 2:
        return VerifyResult(ok=False, reason=f"raw_latex_leak:{len(tex_hits)}")
    if "$$" in cleaned or r"\[" in cleaned:
        return VerifyResult(ok=False, reason="raw_display_math_delim")

    # Reject repetitive line loops (catch degenerate generation immediately)
    nonempty = [ln.strip().lower() for ln in cleaned.splitlines() if len(ln.strip()) >= 24]
    if len(nonempty) >= 6 and len(set(nonempty)) < int(0.75 * len(nonempty)):
        return VerifyResult(ok=False, reason="repetitive_lines")

    # Verify genuine mathematical grounding against the extracted theorem/proof's own anchors
    if seed.anchors:
        hits = sum(1 for a in seed.anchors if a.lower() in low_full)
        need = 2 if len(seed.anchors) >= 3 else 1
        if hits < need:
            return VerifyResult(ok=False, reason=f"low_concept_grounding:{hits}/{need}")

    # For code_verify mode, verify Python snippet parses cleanly via AST!
    if seed.pillar == "code_verify":
        m_py = re.search(r"```(?:python)?\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
        if not m_py:
            return VerifyResult(ok=False, reason="missing_python_block")
        import ast

        try:
            ast.parse(m_py.group(1))
        except SyntaxError:
            return VerifyResult(ok=False, reason="python_syntax_error")

    return VerifyResult(
        ok=True,
        reason="ok",
        cleaned_text=cleaned,
        n_bytes=len(cleaned.encode("utf-8")),
    )
