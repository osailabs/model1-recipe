"""Unit tests for the deep `openai/math` -> Digestible Primer Corpus pipeline."""

from __future__ import annotations

from pathlib import Path

from experiments.openai_math_primer.extract import (
    clean_tex_math_readable,
    extract_openai_math_corpus,
    load_math_units,
)
from experiments.openai_math_primer.generate import CoverageUnitScheduler
from experiments.openai_math_primer.prompts import (
    build_openai_math_seed,
    verify_openai_math_doc,
)


def test_clean_tex_math_readable_strips_macros_keeps_equations() -> None:
    raw = r"""
    % comment line
    We bound $\frac{1}{n^2}$ for $p \in \mathbb{Z}$ with $\Re(s) \ge \frac{11}{12}$ \cite{Foo2025}.
    \begin{equation}
      \sum_{k=1}^{n} \alpha_k \le \sqrt{n}
    \end{equation}
    """
    cleaned = clean_tex_math_readable(raw)
    assert "comment line" not in cleaned
    assert r"\frac" not in cleaned
    assert r"\mathbb" not in cleaned
    assert r"\cite" not in cleaned
    assert "(1)/(n^2)" in cleaned
    assert "Re(s)" in cleaned
    assert "sqrt(n)" in cleaned


def test_extract_scheduler_prompts_and_verifier(tmp_path: Path) -> None:
    # Build a miniature mock openai/math repo layout
    repo = tmp_path / "openai-math"
    (repo / "lean").mkdir(parents=True)
    (repo / "reasoning_traces").mkdir(parents=True)
    slug = "Zero-Free-Region-Riemann-Zeta-Test"
    sec_dir = repo / "preprints" / slug / "build" / "sections"
    sec_dir.mkdir(parents=True)
    (repo / "preprints" / slug / "build" / "figures").mkdir(parents=True)
    (repo / "preprints" / slug / "build" / "figures" / "fig1.tex").write_text(
        r"\begin{tikzpicture}\draw (0,0)--(1,1);\end{tikzpicture}", encoding="utf-8"
    )
    (repo / "overview.tex").write_text(
        r"\cataloguesection{Analytic Number Theory}"
        "\n"
        r"\resultentry{001}{Zero-free region for the Riemann zeta function}"
        r"{Establishes a wider zero-free region using exponential sum cancellation and mollifiers.}"
        r"{\href{preprints/Zero-Free-Region-Riemann-Zeta-Test/paper.pdf}{Paper}}"
        "\n",
        encoding="utf-8",
    )
    (repo / "CONTENTS.md").write_text(
        f"<tr><td>[Zero-free region](preprints/{slug}/paper.pdf)</td>"
        "<td>We prove an improved zero-free region for the Riemann zeta function via bilinear exponential sums and smooth mollifiers.</td></tr></tbody>",
        encoding="utf-8",
    )
    (repo / "lean" / "formalization.yaml").write_text(
        f"sources:\n  - id: ../preprints/{slug}/paper.pdf\n", encoding="utf-8"
    )
    (sec_dir / "01-intro.tex").write_text(
        r"""
        \section{Introduction and Main Reduction}
        Let $\zeta(s)$ denote the Riemann zeta function. A central barrier in analytic number theory is
        controlling cancellation in bilinear exponential sums along vertical strips near the line $\Re(s) = 1$.
        Naive direct summation loses logarithmic factors unless we apply a smooth dyadic decomposition and
        an explicit mollifier weight.

        \begin{theorem}[Wider Zero-Free Strip]
        For every sufficiently large $t$, the Riemann zeta function $\zeta(\sigma + it)$ has no zeros in
        the strip $\sigma \ge 1 - c / (\log t)^{2/3}$ provided the bilinear exponential sum satisfies the
        decoupling bound of Proposition 2.
        \end{theorem}
        \begin{proof}
        Split the Dirichlet polynomial into dyadic blocks of length $M$ and apply Cauchy-Schwarz to separate
        the smooth mollifier coefficients from the oscillatory phases. Next, invoke the decoupling estimate
        on each dyadic block, sum geometrically over scales, and note that the off-diagonal terms decay
        strictly faster than the diagonal contribution, ruling out any zero in the stated strip.
        \end{proof}
        """,
        encoding="utf-8",
    )
    (repo / "preprints" / slug / "verify_bound.py").write_text(
        "def check_dyadic_bound(n: int) -> bool:\n"
        "    total = sum(1.0 / (k * k) for k in range(1, n + 1))\n"
        "    return total < 2.0\n\n"
        "assert check_dyadic_bound(50)\n" * 4,
        encoding="utf-8",
    )
    (repo / "reasoning_traces" / "sample-trace.tex").write_text(
        r"\begin{document}\section{Pivot} "
        + ("The initial attempt stalled because the naive bound failed on diagonal terms; switching to a dyadic mollifier unlocked cancellation. " * 12)
        + r"\end{document}",
        encoding="utf-8",
    )

    out_jsonl = tmp_path / "units.jsonl"
    summ = extract_openai_math_corpus(repo, out_jsonl=out_jsonl)
    assert summ["unique_slugs_covered"] >= 1
    assert summ["lean_verified_units"] >= 2
    assert summ["landmark_units"] >= 2
    assert summ["unit_kinds"]["paper_overview"] == 1
    assert summ["unit_kinds"]["proof_unit"] >= 1
    assert summ["unit_kinds"]["python_verify"] == 1
    assert summ["unit_kinds"]["reasoning_trace"] >= 1

    units = load_math_units(out_jsonl)
    sched = CoverageUnitScheduler(units, seed=42)
    batch = sched.next_batch(8)
    assert len(batch) == 8

    proof_u = next(u for u in units if u.unit_kind == "proof_unit")
    seed_p = build_openai_math_seed(proof_u, mode="proof_anatomy", tier="T2", seed_salt=1)
    assert "Numbered Logical Chain" in seed_p.prompt

    # Good clean plain-English explanation passes
    good_text = (
        "1) Objects & Goal: We study the Riemann zeta function on vertical strips near Re(s) = 1, "
        "aiming to rule out zeros using a smooth mollifier and dyadic blocks.\n\n"
        "2) Why a Direct Attack Fails: Direct summation over all frequencies fails to capture phase "
        "cancellation in bilinear exponential sums and loses crucial logarithmic factors.\n\n"
        "3) The Key Move: Split the Dirichlet polynomial into dyadic blocks of length M and apply "
        "Cauchy-Schwarz to isolate the smooth mollifier from the oscillatory phases.\n\n"
        "4) Step-by-Step Chain:\n"
        "Step 1: Partition the sum into dyadic scales where amplitude varies smoothly.\n"
        "Step 2: Apply Cauchy-Schwarz to separate diagonal energy from off-diagonal interference.\n"
        "Step 3: Bound each off-diagonal block using the decoupling estimate on short intervals.\n"
        "Step 4: Sum geometrically across all dyadic scales; the total off-diagonal error stays strictly "
        "smaller than the diagonal main term, forcing zeta(sigma + i*t) != 0 throughout the strip.\n\n"
        "5) Verification & Boundary Check: For example, when the height parameter t is large and the "
        "block length M scales as t^(1/4), the smooth weights decay faster than any inverse power of "
        "the frequency separation. Because the mollifier removes the main pole at s = 1 without inflating "
        "the mean square norm, every dyadic block satisfies the strict off-diagonal decay bound and no "
        "zero can exist inside the widened zero-free region near Re(s) = 1."
    )
    vr_ok = verify_openai_math_doc(good_text, seed_p)
    assert vr_ok.ok, vr_ok.reason

    # Raw LaTeX wall must be rejected
    bad_latex = good_text + r" \begin{align}\frac{\alpha}{\mathbb{Z}}\end{align}"
    vr_bad = verify_openai_math_doc(bad_latex, seed_p)
    assert not vr_bad.ok and "raw_latex_leak" in vr_bad.reason

    # Truncated outputs (finish_reason=length or mid-sentence cutoff) and self-correction ramble must be rejected
    vr_len = verify_openai_math_doc(good_text, seed_p, finish_reason="length")
    assert not vr_len.ok and "length_truncated" in vr_len.reason
    vr_cut = verify_openai_math_doc(good_text[:-1], seed_p)
    assert not vr_cut.ok and "truncated_ending" in vr_cut.reason
    vr_ram = verify_openai_math_doc(good_text + " Wait, this fails so let me rethink.", seed_p)
    assert not vr_ram.ok and "self_correction_ramble" in vr_ram.reason

    # Verify MinHashDeduper API compatibility used by generate.py
    from experiments.byte_patch_ncm.primer_gen.verify import MinHashDeduper

    deduper = MinHashDeduper()
    assert deduper.is_duplicate_and_add(good_text) == (False, "ok")
    is_dup, dup_kind = deduper.is_duplicate_and_add(good_text)
    assert is_dup and dup_kind == "exact"
