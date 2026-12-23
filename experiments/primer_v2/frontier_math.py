"""Frontier Math Concept Distillation from `Z:\\openai-math` (Apache-2.0) into Plain-English Stories.

Parses `overview.tex` (all 376 result families grouped across 17 mathematical subjects),
`CONTENTS.md` (736 manuscript titles & abstracts), and clean plain-text introduction /
proof-strategy excerpts from `preprints/*/build/**/*.tex` into a compact JSON catalog
(`~1 MB`, never committed to Git; built locally and transferred to training machines).

Synthesizes 4 rich pedagogical thought-modes per theorem family:
  1. `story_intuition` (T0/T1): Vivid plain-English explanatory story/analogy explaining what
     the frontier question asks, why naive methods fail, and the key conceptual breakthrough.
  2. `proof_strategy` (T1/T2): "Anatomy of a Breakthrough" breaking down the proof architecture
     (obstruction -> reduction -> invariant/bound -> closing step) in accessible English.
  3. `socratic_dialogue` (T1): Two thinkers testing a naive guess, discovering a counterexample,
     and uncovering why the real theorem requires its subtle structure.
  4. `concrete_bridge` (T2): A small-number / finite-graph / toy-object concrete example bridging
     directly to the full frontier theorem.

Attribution: Source mathematical catalog derived from `openai/math` (Apache-2.0 License).
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

from experiments.byte_patch_ncm.primer_gen.seeds import PrimerSeed
from experiments.primer_v2.grok_circuits import _V2_BANNED_HINT, _V2_NAMES, _V2_OPENINGS

# Landmark / Millennium-adjacent families prioritized slightly higher (2.5x) while sampling all 376 families!
_LANDMARK_KEYWORDS: tuple[str, ...] = (
    "riemann", "birch", "swinnerton-dyer", "hilbert", "hodge", "catalan", "irrationality",
    "deligne", "drinfeld", "langlands", "goldbach", "mahler", "navier", "vlasov",
    "parisi", "np-hardness", "semidefinite", "goldfeld", "chowla", "ramsey", "kakeya",
    "kaplansky", "entropy", "ricci", "penrose", "heisenberg", "potts", "prime",
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "about", "above", "after", "again", "against", "almost", "along", "also", "among",
        "arbitrary", "based", "because", "before", "being", "below", "between", "both",
        "bound", "bounds", "cannot", "cases", "class", "classes", "companion", "complete",
        "condition", "conditions", "conjecture", "conjectures", "constant", "constants",
        "contains", "corresponding", "could", "defined", "degree", "density", "different",
        "does", "each", "either", "element", "elements", "equal", "every", "exact", "exists",
        "family", "finitely", "first", "fixed", "following", "form", "forms", "from", "full",
        "function", "functions", "general", "generally", "given", "gives", "group", "groups",
        "have", "having", "here", "higher", "holds", "including", "independent", "infinitely",
        "into", "large", "least", "less", "limit", "local", "lower", "main", "many", "means",
        "more", "most", "much", "must", "natural", "necessary", "neither", "non", "none",
        "number", "numbers", "only", "order", "other", "over", "paper", "particular", "point",
        "points", "positive", "problem", "proof", "prove", "proves", "question", "real",
        "resolves", "resolving", "result", "results", "same", "satisfies", "sequence", "series",
        "sets", "several", "show", "shows", "simple", "single", "small", "some", "space",
        "spaces", "stated", "such", "sufficiently", "system", "than", "that", "their", "them",
        "then", "theorem", "there", "these", "they", "this", "those", "three", "through",
        "together", "under", "uniform", "unique", "using", "value", "values", "variable",
        "variables", "very", "weak", "well", "when", "where", "which", "while", "whose",
        "with", "without", "zero",
    }
)


def _strip_tex_to_plain(s: str) -> str:
    """Convert light LaTeX/HTML markup from overview.tex/CONTENTS.md into clean readable text."""
    # Remove HTML tags & entities
    s = re.sub(r"<[^>]+>", " ", s)
    s = (
        s.replace("&emsp;", " ")
        .replace("&gt;", ">")
        .replace("&lt;", "<")
        .replace("&amp;", "&")
        .replace("$`", "")
        .replace("`$", "")
    )
    # Strip \href{url}{text} -> text
    s = re.sub(r"\\href\{[^}]*\}\{([^}]*)\}", r"\1", s)
    # Replace common math macros cleanly
    repls = (
        (r"\mathbb Q", "Q"), (r"\mathbb{Q}", "Q"), (r"\mathbf Q", "Q"),
        (r"\mathbb R", "R"), (r"\mathbb{R}", "R"),
        (r"\mathbb Z", "Z"), (r"\mathbb{Z}", "Z"),
        (r"\mathbb C", "C"), (r"\mathbb{C}", "C"),
        (r"\mathbb N", "N"), (r"\mathbb{N}", "N"),
        (r"\mathbb F", "F"), (r"\mathbb{F}", "F"),
        (r"\overline{\mathbb Q}", "Q-bar"), (r"\overline{\mathbb F}_q", "F_q-bar"),
        (r"\zeta", "zeta"), (r"\varepsilon", "epsilon"), (r"\epsilon", "epsilon"),
        (r"\varphi", "phi"), (r"\phi", "phi"), (r"\ell", "l"), (r"\pi", "pi"),
        (r"\Re", "Re"), (r"\Im", "Im"), (r"\ge", ">="), (r"\geq", ">="),
        (r"\le", "<="), (r"\leq", "<="), (r"\to", "->"), (r"\infty", "infinity"),
        (r"\sum", "sum"), (r"\prod", "product"), (r"\cdot", "*"), (r"\times", "x"),
        (r"\subset", "subset of"), (r"\subseteq", "subset of"), (r"\in", "in"),
        (r"\not\mid", "does not divide"), (r"\nmid", "does not divide"),
        (r"\pmod", "mod"), (r"--", "-"), (r"\enspace", " "),
    )
    for old, new in repls:
        s = s.replace(old, new)
    # Remove remaining LaTeX commands like \mathrm{...}, \text{...}, \H{o}
    s = re.sub(r"\\[a-zA-Z]+\*?\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\[a-zA-Z]+\*?", " ", s)
    s = s.replace("$", "").replace("{", "").replace("}", "").replace("~", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _extract_brace_arg(text: str, pos: int) -> tuple[str, int]:
    """Extract one balanced `{...}` group starting at `text[pos] == '{'`."""
    assert text[pos] == "{"
    depth = 0
    start = pos + 1
    i = pos
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i], i + 1
        i += 1
    return text[start:], n


def _extract_intro_excerpt(preprint_dir: Path, max_chars: int = 900) -> str:
    """Extract a clean plain-English introduction/strategy excerpt from a preprint's TeX source."""
    build_dir = preprint_dir / "build"
    if not build_dir.exists():
        return ""
    candidates: list[Path] = []
    # Prioritize dedicated intro section files first
    for pat in ("sections/*intro*.tex", "sections/01*.tex", "source/*intro*.tex", "main.tex", "paper.tex", "*.tex"):
        for p in sorted(build_dir.glob(pat)):
            if p not in candidates and p.name not in ("preamble.tex", "macros.tex"):
                candidates.append(p)
    for p in candidates[:3]:
        try:
            raw = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        # Strip comments
        raw = re.sub(r"(?m)(?<!\\)%.*$", "", raw)
        # Jump to Introduction or \begin{document}
        m_sec = re.search(r"\\section\*?\{[^}]*(?:Introduction|Overview|Strategy|Proof)[^}]*\}", raw, flags=re.IGNORECASE)
        if m_sec:
            body = raw[m_sec.end() : m_sec.end() + 5000]
        else:
            m_doc = re.search(r"\\begin\{document\}", raw)
            body = raw[m_doc.end() : m_doc.end() + 5000] if m_doc else raw[:4000]
        # Remove display math & environments that read poorly as prose
        body = re.sub(r"\\begin\{(?:equation|align|gather|multline|tikzpicture|figure|table)\*?\}.*?\\end\{(?:equation|align|gather|multline|tikzpicture|figure|table)\*?\}", " ", body, flags=re.DOTALL)
        body = re.sub(r"\$\$.*?\$\$", " ", body, flags=re.DOTALL)
        body = re.sub(r"\\\[.*?\\\]", " ", body, flags=re.DOTALL)
        body = re.sub(r"\\(?:cite|ref|eqref|label)\{[^}]*\}", "", body)
        clean = _strip_tex_to_plain(body)
        if len(clean) >= 220:
            # Cut cleanly at a sentence boundary
            cut = clean[:max_chars]
            last_dot = cut.rfind(". ")
            return (cut[: last_dot + 1] if last_dot > max_chars // 2 else cut).strip()
    return ""


def _extract_anchor_terms(title: str, summary: str, subject: str) -> list[str]:
    """Select 4-8 distinctive domain terms that a faithful explanation should engage with."""
    text = f"{title} {summary} {subject}".lower()
    words = re.findall(r"[a-z][a-z\-]{3,}", text)
    seen: list[str] = []
    for w in words:
        base = w.strip("-")
        if len(base) < 4 or base in _STOPWORDS or base in seen:
            continue
        seen.append(base)
        if len(seen) >= 8:
            break
    return seen


def parse_openai_math_catalog(
    repo_root: Path,
    *,
    include_intro_excerpts: bool = True,
) -> dict[str, Any]:
    """Parse `overview.tex`, `CONTENTS.md`, and optional TeX intro excerpts into a compact JSON dict."""
    ov_path = repo_root / "overview.tex"
    cm_path = repo_root / "CONTENTS.md"
    if not ov_path.exists():
        raise FileNotFoundError(f"Missing {ov_path}")

    ov = ov_path.read_text(encoding="utf-8")
    # Parse subjects & entries sequentially
    families: list[dict[str, Any]] = []
    token_re = re.compile(r"\\cataloguesection\{|\\resultentry\{")
    cur_subject = "Mathematics"
    pos = 0
    while True:
        m = token_re.search(ov, pos)
        if not m:
            break
        if ov.startswith(r"\cataloguesection{", m.start()):
            subj, nxt = _extract_brace_arg(ov, m.end() - 1)
            cur_subject = _strip_tex_to_plain(subj)
            pos = nxt
        else:
            fid, p1 = _extract_brace_arg(ov, m.end() - 1)
            title, p2 = _extract_brace_arg(ov, p1)
            summary, p3 = _extract_brace_arg(ov, p2)
            links, p4 = _extract_brace_arg(ov, p3)
            pos = p4
            preprint_slugs = re.findall(r"preprints/([^/]+)/", links)
            clean_title = _strip_tex_to_plain(title)
            clean_summary = _strip_tex_to_plain(summary)
            families.append(
                {
                    "id": fid.strip(),
                    "subject": cur_subject,
                    "title": clean_title,
                    "summary": clean_summary,
                    "preprint_slugs": list(dict.fromkeys(preprint_slugs)),
                    "abstracts": [],
                    "intro_excerpt": "",
                    "anchors": _extract_anchor_terms(clean_title, clean_summary, cur_subject),
                }
            )

    # Enrich with constituent paper abstracts from CONTENTS.md
    if cm_path.exists():
        cm = cm_path.read_text(encoding="utf-8")
        # Map preprint slug -> abstract paragraph
        slug_to_abs: dict[str, str] = {}
        blocks = re.split(r"</tr></tbody>", cm)
        for blk in blocks:
            m_link = re.search(r"\[([^\]]+)\]\(preprints/([^/]+)/[^)]+\)", blk)
            if not m_link:
                continue
            slug = m_link.group(2)
            after = blk[m_link.end() :]
            after = re.sub(r"</?td>|</?tr>|</?tbody>", " ", after)
            abs_txt = _strip_tex_to_plain(after)
            if len(abs_txt) >= 40:
                slug_to_abs[slug] = abs_txt[:1000]
        for fam in families:
            for sl in fam["preprint_slugs"][:3]:
                if sl in slug_to_abs:
                    fam["abstracts"].append(slug_to_abs[sl])

    # Enrich with concise TeX introduction / proof-strategy excerpt
    if include_intro_excerpts:
        prep_root = repo_root / "preprints"
        for fam in families:
            for sl in fam["preprint_slugs"][:2]:
                pdir = prep_root / sl
                if pdir.exists():
                    exc = _extract_intro_excerpt(pdir, max_chars=850)
                    if exc:
                        fam["intro_excerpt"] = exc
                        break

    # Mark landmark / Millennium-adjacent families
    for fam in families:
        low = (fam["title"] + " " + fam["summary"]).lower()
        fam["is_landmark"] = any(kw in low for kw in _LANDMARK_KEYWORDS)

    return {
        "source": "openai/math (Apache-2.0 License)",
        "n_families": len(families),
        "n_subjects": len({f["subject"] for f in families}),
        "n_landmark": sum(1 for f in families if f["is_landmark"]),
        "families": families,
    }


def load_frontier_math_catalog(catalog_path: Path) -> list[dict[str, Any]]:
    data = json.loads(catalog_path.read_text(encoding="utf-8"))
    fams = data.get("families", [])
    if not fams:
        raise ValueError(f"Empty frontier math catalog at {catalog_path}")
    return list(fams)


def build_frontier_math_seed(
    idx: int,
    catalog: list[dict[str, Any]],
    *,
    seed: int = 202604,
    tier: str | None = None,
) -> PrimerSeed:
    """Create one rich plain-English Frontier Math story/proof-strategy/dialogue seed."""
    rng = random.Random(seed * 1_000_037 + idx * 31337)
    # Weight landmark/Millennium-adjacent families 2.5x while covering ALL 376 families!
    weights = [2.5 if f.get("is_landmark") else 1.0 for f in catalog]
    fam = rng.choices(catalog, weights=weights, k=1)[0]

    mode = rng.choices(
        ["story_intuition", "proof_strategy", "socratic_dialogue", "concrete_bridge"],
        weights=[0.30, 0.28, 0.22, 0.20],
        k=1,
    )[0]
    t = tier or (
        "T0" if mode == "story_intuition" and rng.random() < 0.45
        else ("T2" if mode in ("proof_strategy", "concrete_bridge") and rng.random() < 0.55 else "T1")
    )

    name, name2 = rng.sample(_V2_NAMES, 2)
    opening = rng.choice(_V2_OPENINGS)
    subject = str(fam["subject"])
    title = str(fam["title"])
    summary = str(fam["summary"])
    abstract = fam["abstracts"][0] if fam.get("abstracts") else ""
    intro = str(fam.get("intro_excerpt") or "")
    anchors = list(fam.get("anchors") or [])

    source_block = f"Subject: {subject}\nResult Title: {title}\nResult Summary: {summary}"
    if abstract and abstract != summary:
        source_block += f"\nManuscript Abstract: {abstract[:750]}"
    if intro:
        source_block += f"\nPaper Strategy Excerpt: {intro[:750]}"

    if mode == "story_intuition":
        prompt = (
            f"Distill this frontier mathematics result into an illuminating, deeply readable plain-English "
            f"explanatory story & conceptual walkthrough (320-500 words).\n\n"
            f"{source_block}\n\n"
            f"Guidelines:\n"
            f"- Explain WHAT the deep question is genuinely asking using a concrete everyday analogy or visual intuition "
            f"(featuring {name} working through the idea) without dumbing down the truth of the theorem.\n"
            f"- Explain WHY naive guesses or straightforward brute-force checks hit a real mathematical wall.\n"
            f"- Explain the central conceptual twist that resolves the problem, translating every technical term "
            f"naturally into plain English (zero raw LaTeX walls or unexplained jargon).\n"
            f"- {opening}\n{_V2_BANNED_HINT}"
        )
    elif mode == "proof_strategy":
        prompt = (
            f"Write an accessible 'How a Mathematician Thinks' proof-strategy breakdown (350-540 words) "
            f"of this frontier mathematics result in clear plain English.\n\n"
            f"{source_block}\n\n"
            f"Structure the walkthrough cleanly around four genuine mathematical thought modes:\n"
            f"  1) The Core Question & Naive Barrier — what seems obvious at first glance, and what obstruction breaks it.\n"
            f"  2) The Change of Viewpoint / Reduction — how the problem is reformulated into a tractable structure.\n"
            f"  3) The Key Invariant, Bound, or Mechanism — what mathematical tool controls the hard edge cases.\n"
            f"  4) Closing the Argument & What It Unlocks — how the pieces snap together and what downstream facts follow.\n"
            f"Keep notation minimal and explain every concept in plain English prose. {opening}\n{_V2_BANNED_HINT}"
        )
    elif mode == "socratic_dialogue":
        prompt = (
            f"Write a sharp, engaging Socratic dialogue (330-500 words) between {name} (a curious apprentice) "
            f"and {name2} (a clear-headed mentor) exploring the deep idea behind this frontier mathematics result.\n\n"
            f"{source_block}\n\n"
            f"Guidelines:\n"
            f"- {name} starts with a reasonable-sounding naive hypothesis or shortcut.\n"
            f"- {name2} guides {name} to test that shortcut on a simple case or edge case where it fails, "
            f"revealing the real underlying obstruction.\n"
            f"- Together they build up the intuition for what the theorem actually proves and why each hypothesis matters.\n"
            f"- Write in crisp, natural English prose with zero raw LaTeX syntax. {opening}\n{_V2_BANNED_HINT}"
        )
    else:  # concrete_bridge
        prompt = (
            f"Write a crystal-clear plain-English lesson (330-520 words) that bridges a concrete small-scale "
            f"toy example directly to this frontier mathematics result.\n\n"
            f"{source_block}\n\n"
            f"Guidelines:\n"
            f"- Begin with a concrete, hand-checkable small example (small numbers, a small curve/graph/grid, or a "
            f"simple finite model) that genuinely illustrates the core object of this field.\n"
            f"- Show what happens as the scale grows and why patterns visible on small examples are notoriously hard to prove in general.\n"
            f"- Clearly state what the frontier theorem proves and how its insight overcomes the scaling barrier.\n"
            f"- Keep formulas readable in plain ASCII English (zero raw LaTeX commands). {opening}\n{_V2_BANNED_HINT}"
        )

    return PrimerSeed(
        seed_id=f"fmath_{fam['id']}_{mode}_{t}_{idx}",
        pillar="frontier_math",
        difficulty_tier=t,
        topic=f"fmath_{fam['id']}_{subject.lower().replace(' ', '_')[:24]}_{mode}",
        prompt=prompt,
        verify_kind="concept_grounded",
        verify_meta={
            "family_id": fam["id"],
            "subject": subject,
            "anchors": anchors,
            "min_anchor_hits": 2 if len(anchors) >= 3 else 1,
            "min_bytes": 1100,
        },
    )


def main() -> int:
    p = argparse.ArgumentParser(description="Build compact JSON catalog from Z:\\openai-math (Apache-2.0)")
    p.add_argument("--openai-math-dir", type=Path, default=Path(r"Z:\openai-math"))
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--no-intros", action="store_true")
    args = p.parse_args()

    cat = parse_openai_math_catalog(args.openai_math_dir, include_intro_excerpts=not args.no_intros)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(cat, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    size_kb = args.out_json.stat().st_size / 1024.0
    n_intro = sum(1 for f in cat["families"] if f["intro_excerpt"])
    n_abs = sum(1 for f in cat["families"] if f["abstracts"])
    print(
        f"Built frontier math catalog: {cat['n_families']} families across {cat['n_subjects']} subjects "
        f"({cat['n_landmark']} landmark, {n_abs} w/ abstracts, {n_intro} w/ TeX intro excerpts) "
        f"-> {args.out_json} ({size_kb:.1f} KB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
