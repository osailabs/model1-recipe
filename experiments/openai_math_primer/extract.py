"""Deep structural TeX, proof-block, Python-script & reasoning-trace extractor for `openai/math`.

Walks the full `openai/math` repository (`overview.tex`, `CONTENTS.md`, `lean/formalization.yaml`,
`preprints/**`, and `reasoning_traces/**`), deduplicating redundant build trees, stripping TikZ /
preamble / bibliography clutter, translating LaTeX math into crisp readable ASCII/Unicode, and
emitting self-contained mathematical units ready for primer distillation.

Source attribution: Derived from `https://github.com/openai/math` (Apache-2.0 License).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from experiments.primer_v2.frontier_math import (
    _LANDMARK_KEYWORDS,
    _STOPWORDS,
    _extract_brace_arg,
)

# Directories / filenames inside `preprints/<slug>/` that never contain proof prose
_SKIP_DIR_PARTS: frozenset[str] = frozenset(
    {
        "figures",
        "figure",
        "tikz",
        "tools",
        "pgf",
        "img",
        "images",
        "plots",
        "cache",
        "__pycache__",
        ".git",
    }
)
_SKIP_FILE_NAMES: frozenset[str] = frozenset(
    {
        "preamble.tex",
        "macros.tex",
        "notation.tex",
        "packages.tex",
        "header.tex",
        "refs.tex",
        "references.tex",
        "bibliography.tex",
    }
)

# Balanced math/text cleanup regexes
_COMMENT_RE = re.compile(r"(?m)(?<!\\)%.*$")
_CITE_REF_RE = re.compile(
    r"\\(?:cite|citep|citet|ref|eqref|pageref|autoref|cref|Cref|label|index|footnote\*?)\s*(?:\[[^\]]*\])?\{[^}]*\}"
)
_DROP_ENV_RE = re.compile(
    r"\\begin\{(?:tikzpicture|figure|table|tabular|longtable|thebibliography|verbatim|lstlisting)\*?\}.*?"
    r"\\end\{(?:tikzpicture|figure|table|tabular|longtable|thebibliography|verbatim|lstlisting)\*?\}",
    flags=re.DOTALL,
)
_THEOREM_ENV_RE = re.compile(
    r"\\begin\{(theorem|lemma|proposition|corollary|conjecture|claim|definition)\*?\}"
    r"(?:\s*\[([^\]]*)\])?"
    r"(.*?)"
    r"\\end\{\1\*?\}",
    flags=re.DOTALL | re.IGNORECASE,
)
_PROOF_ENV_RE = re.compile(
    r"^\s*(?:\\label\{[^}]*\}\s*)*\\begin\{proof\*?\}(?:\s*\[([^\]]*)\])?(.*?)\\end\{proof\*?\}",
    flags=re.DOTALL | re.IGNORECASE,
)
_SECTION_RE = re.compile(r"\\((?:sub)?section)\*?\{([^{}]*)\}")
_FRAC_RE = re.compile(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}")
_SQRT_RE = re.compile(r"\\sqrt\{([^{}]+)\}")
_STYLE_WRAP_RE = re.compile(
    r"\\(?:mathrm|mathbf|mathcal|mathfrak|mathsf|mathtt|operatorname|text|textit|textbf|emph|emph|overline|underline|widehat|hat|widetilde|tilde|bar|vec|dot)\*?\{([^{}]*)\}"
)
_TEX_CMD_RE = re.compile(r"\\[a-zA-Z]+\*?")


@dataclass
class MathUnit:
    """One self-contained source unit extracted from `openai/math`."""

    unit_id: str
    unit_kind: str  # paper_overview | proof_unit | section_strategy | python_verify | reasoning_trace
    family_id: str
    slug: str
    subject: str
    paper_title: str
    unit_title: str
    lean_verified: bool
    is_landmark: bool
    context_text: str
    statement_text: str
    proof_or_body_text: str
    anchors: list[str]
    source_relpath: str


def clean_tex_math_readable(raw: str) -> str:
    """Convert LaTeX prose + math into crisp, readable ASCII/Unicode math without raw TeX macros."""
    s = _COMMENT_RE.sub("", raw)
    s = _DROP_ENV_RE.sub(" ", s)
    s = _CITE_REF_RE.sub("", s)
    s = re.sub(r"\\href\{[^}]*\}\{([^}]*)\}", r"\1", s)
    # Remove HTML entities if any
    s = (
        s.replace("&emsp;", " ")
        .replace("&gt;", ">")
        .replace("&lt;", "<")
        .replace("&amp;", "&")
        .replace("$`", "")
        .replace("`$", "")
    )
    # Unwrap common display math environments while keeping their equation content!
    s = re.sub(
        r"\\(?:begin|end)\{(?:equation|align|aligned|gather|gathered|multline|split|eqnarray|cases|itemize|enumerate|description)\*?\}",
        "\n",
        s,
    )
    s = s.replace(r"\[", "\n").replace(r"\]", "\n").replace("$$", "\n")
    s = s.replace(r"\(", "").replace(r"\)", "")
    s = s.replace(r"\\", "\n").replace("&", " ")

    # Convert \frac{a}{b} and \sqrt{a} iteratively (up to 3 nesting levels)
    for _ in range(3):
        s_new = _FRAC_RE.sub(r"(\1)/(\2)", s)
        s_new = _SQRT_RE.sub(r"sqrt(\1)", s_new)
        if s_new == s:
            break
        s = s_new

    repls = (
        (r"\mathbb{Q}", "Q"), (r"\mathbb Q", "Q"), (r"\mathbf{Q}", "Q"), (r"\mathbf Q", "Q"),
        (r"\mathbb{R}", "R"), (r"\mathbb R", "R"), (r"\mathbf{R}", "R"), (r"\mathbf R", "R"),
        (r"\mathbb{Z}", "Z"), (r"\mathbb Z", "Z"), (r"\mathbf{Z}", "Z"), (r"\mathbf Z", "Z"),
        (r"\mathbb{C}", "C"), (r"\mathbb C", "C"), (r"\mathbf{C}", "C"), (r"\mathbf C", "C"),
        (r"\mathbb{N}", "N"), (r"\mathbb N", "N"),
        (r"\mathbb{F}", "F"), (r"\mathbb F", "F"),
        (r"\mathbb{P}", "P"), (r"\mathbb P", "P"),
        (r"\mathbb{E}", "E"), (r"\mathbb E", "E"),
        (r"\mathbb{H}", "H"), (r"\mathbb H", "H"),
        (r"\mathbb{T}", "T"), (r"\mathbb T", "T"),
        (r"\mathbb{S}", "S"), (r"\mathbb S", "S"),
        (r"\overline{\mathbb Q}", "Q-bar"), (r"\overline{\mathbb{Q}}", "Q-bar"),
        (r"\Longleftrightarrow", " <=> "), (r"\iff", " <=> "),
        (r"\Longrightarrow", " => "), (r"\implies", " => "),
        (r"\longrightarrow", " -> "), (r"\rightarrow", " -> "), (r"\to", " -> "),
        (r"\mapsto", " |-> "), (r"\rightharpoonup", " -> "), (r"\downarrow", " -> "),
        (r"\geq", " >= "), (r"\ge", " >= "), (r"\leqslant", " <= "), (r"\geqslant", " >= "),
        (r"\leq", " <= "), (r"\le", " <= "), (r"\neq", " != "), (r"\ne", " != "),
        (r"\approx", " ~ "), (r"\sim", " ~ "), (r"\asymp", " ~ "), (r"\equiv", " == "),
        (r"\ll", " << "), (r"\gg", " >> "), (r"\pm", " +/- "), (r"\mp", " -/+ "),
        (r"\infty", "infinity"), (r"\partial", "d"), (r"\nabla", "grad"),
        (r"\sum", "sum"), (r"\prod", "prod"), (r"\int", "integral"),
        (r"\bigcup", "union"), (r"\bigcap", "intersection"),
        (r"\cup", " U "), (r"\cap", " intersect "), (r"\setminus", " \\ "),
        (r"\subseteq", " subset of "), (r"\subset", " subset of "), (r"\supseteq", " superset of "),
        (r"\notin", " not in "), (r"\in", " in "), (r"\forall", "for all "), (r"\exists", "there exists "),
        (r"\cdot", " * "), (r"\times", " x "), (r"\otimes", " (x) "), (r"\oplus", " (+) "),
        (r"\circ", " o "), (r"\wedge", " ^ "),
        (r"\not\mid", " does not divide "), (r"\nmid", " does not divide "), (r"\mid", " | "),
        (r"\pmod", " mod "), (r"\bmod", " mod "),
        (r"\limsup", "limsup"), (r"\liminf", "liminf"), (r"\lim", "lim"),
        (r"\sup", "sup"), (r"\inf", "inf"), (r"\max", "max"), (r"\min", "min"),
        (r"\log", "log"), (r"\ln", "ln"), (r"\exp", "exp"), (r"\sin", "sin"), (r"\cos", "cos"),
        (r"\det", "det"), (r"\tr", "tr"), (r"\dim", "dim"), (r"\rank", "rank"), (r"\ker", "ker"),
        (r"\Re", "Re"), (r"\Im", "Im"),
        (r"\alpha", "alpha"), (r"\beta", "beta"), (r"\gamma", "gamma"), (r"\Gamma", "Gamma"),
        (r"\delta", "delta"), (r"\Delta", "Delta"), (r"\varepsilon", "epsilon"), (r"\epsilon", "epsilon"),
        (r"\zeta", "zeta"), (r"\eta", "eta"), (r"\theta", "theta"), (r"\Theta", "Theta"),
        (r"\kappa", "kappa"), (r"\lambda", "lambda"), (r"\Lambda", "Lambda"), (r"\mu", "mu"),
        (r"\nu", "nu"), (r"\xi", "xi"), (r"\pi", "pi"), (r"\Pi", "Pi"),
        (r"\rho", "rho"), (r"\sigma", "sigma"), (r"\Sigma", "Sigma"), (r"\tau", "tau"),
        (r"\varphi", "phi"), (r"\phi", "phi"), (r"\Phi", "Phi"), (r"\chi", "chi"),
        (r"\psi", "psi"), (r"\Psi", "Psi"), (r"\omega", "omega"), (r"\Omega", "Omega"),
        (r"\ell", "l"), (r"\ldots", "..."), (r"\cdots", "..."), (r"\dots", "..."),
        (r"\quad", " "), (r"\qquad", " "), (r"\,", " "), (r"\;", " "), (r"\:", " "), (r"\!", ""),
        (r"\left", ""), (r"\right", ""), (r"\bigl", ""), (r"\bigr", ""), (r"\Bigl", ""), (r"\Bigr", ""),
        (r"\big", ""), (r"\Big", ""), (r"\bigg", ""), (r"\Bigg", ""),
        (r"\{", "{"), (r"\}", "}"), (r"\|", "||"), (r"\#", "#"), (r"\%", "%"),
        ("--", "-"), ("``", '"'), ("''", '"'), ("~", " "),
    )
    for old, new in repls:
        s = s.replace(old, new)

    # Unwrap styling commands iteratively
    for _ in range(3):
        s_new = _STYLE_WRAP_RE.sub(r"\1", s)
        if s_new == s:
            break
        s = s_new

    # Strip remaining unknown TeX commands & bare braces/dollar signs
    s = _TEX_CMD_RE.sub(" ", s)
    s = s.replace("$", "").replace("{", "").replace("}", "")
    # Normalize whitespace while preserving paragraph/equation newlines
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in s.splitlines()]
    out_lines: list[str] = []
    blank = False
    for ln in lines:
        if not ln:
            if not blank and out_lines:
                out_lines.append("")
            blank = True
        else:
            out_lines.append(ln)
            blank = False
    return "\n".join(out_lines).strip()


def extract_unit_anchors(*texts: str, max_anchors: int = 8) -> list[str]:
    """Extract 4-8 distinctive mathematical domain terms from a specific theorem/proof."""
    blob = " ".join(texts).lower()
    words = re.findall(r"[a-z][a-z\-]{3,}", blob)
    counts: Counter[str] = Counter()
    order: dict[str, int] = {}
    for pos, w in enumerate(words):
        base = w.strip("-")
        if len(base) < 4 or base in _STOPWORDS:
            continue
        counts[base] += 1
        order.setdefault(base, pos)
    ranked = sorted(counts.keys(), key=lambda k: (-counts[k], order[k]))
    return ranked[:max_anchors]


def parse_lean_verified_slugs(repo_root: Path) -> set[str]:
    """Parse `lean/formalization.yaml` to get the exact set of Lean-4 verified preprint slugs."""
    fy = repo_root / "lean" / "formalization.yaml"
    if not fy.exists():
        return set()
    raw = fy.read_text(encoding="utf-8", errors="ignore")
    return set(re.findall(r"preprints/([^/\s]+)/", raw))


def _parse_overview_and_contents(
    repo_root: Path,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Parse `overview.tex` (families) and `CONTENTS.md` (manuscript titles & abstracts)."""
    ov_path = repo_root / "overview.tex"
    cm_path = repo_root / "CONTENTS.md"
    families: list[dict[str, Any]] = []
    slug_meta: dict[str, dict[str, Any]] = {}

    if ov_path.exists():
        ov = ov_path.read_text(encoding="utf-8", errors="ignore")
        token_re = re.compile(r"\\cataloguesection\{|\\resultentry\{")
        cur_subject = "Mathematics"
        pos = 0
        while True:
            m = token_re.search(ov, pos)
            if not m:
                break
            if ov.startswith(r"\cataloguesection{", m.start()):
                subj, nxt = _extract_brace_arg(ov, m.end() - 1)
                cur_subject = clean_tex_math_readable(subj).replace("\n", " ")
                pos = nxt
            else:
                fid, p1 = _extract_brace_arg(ov, m.end() - 1)
                title, p2 = _extract_brace_arg(ov, p1)
                summary, p3 = _extract_brace_arg(ov, p2)
                links, p4 = _extract_brace_arg(ov, p3)
                pos = p4
                slugs = list(dict.fromkeys(re.findall(r"preprints/([^/]+)/", links)))
                ct = clean_tex_math_readable(title).replace("\n", " ")
                cs = clean_tex_math_readable(summary).replace("\n", " ")
                fam = {
                    "id": fid.strip(),
                    "subject": cur_subject,
                    "title": ct,
                    "summary": cs,
                    "slugs": slugs,
                }
                families.append(fam)
                for sl in slugs:
                    slug_meta.setdefault(
                        sl,
                        {
                            "family_id": fid.strip(),
                            "subject": cur_subject,
                            "family_title": ct,
                            "family_summary": cs,
                            "paper_title": ct,
                            "abstract": "",
                        },
                    )

    if cm_path.exists():
        cm = cm_path.read_text(encoding="utf-8", errors="ignore")
        blocks = re.split(r"</tr></tbody>", cm)
        for blk in blocks:
            m_link = re.search(r"\[([^\]]+)\]\(preprints/([^/]+)/[^)]+\)", blk)
            if not m_link:
                continue
            ptitle = clean_tex_math_readable(m_link.group(1)).replace("\n", " ")
            slug = m_link.group(2)
            after = re.sub(r"</?td>|</?tr>|</?tbody>", " ", blk[m_link.end() :])
            abs_txt = clean_tex_math_readable(after).replace("\n", " ")
            entry = slug_meta.setdefault(
                slug,
                {
                    "family_id": "misc",
                    "subject": "Mathematics",
                    "family_title": ptitle,
                    "family_summary": abs_txt[:800],
                    "paper_title": ptitle,
                    "abstract": "",
                },
            )
            if ptitle:
                entry["paper_title"] = ptitle
            if len(abs_txt) >= 40:
                entry["abstract"] = abs_txt[:1800]

    return slug_meta, families


def _select_dedup_tex_files(preprint_dir: Path) -> list[Path]:
    """Select clean, deduplicated `.tex` files for one preprint (skipping TikZ/preambles/copies)."""
    all_tex: list[Path] = []
    for p in sorted(preprint_dir.rglob("*.tex")):
        rel_parts = [part.lower() for part in p.relative_to(preprint_dir).parts]
        if any(part in _SKIP_DIR_PARTS for part in rel_parts[:-1]):
            continue
        if rel_parts[-1] in _SKIP_FILE_NAMES:
            continue
        # Skip nested duplicate `build/build/` trees if parent `build/` already exists
        if "build" in rel_parts and rel_parts.count("build") > 1:
            continue
        all_tex.append(p)

    # Deduplicate identical TeX content within the same preprint directory
    seen_hashes: set[str] = set()
    unique: list[Path] = []
    for p in all_tex:
        try:
            raw = p.read_bytes()
        except OSError:
            continue
        if len(raw) < 120:
            continue
        h = hashlib.blake2b(raw, digest_size=12).hexdigest()
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        unique.append(p)
    return unique


def _clip_clean(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    last_break = max(cut.rfind("\n"), cut.rfind(". "))
    return (cut[: last_break + 1] if last_break > max_chars // 2 else cut).strip()


def _extract_preprint_units(
    preprint_dir: Path,
    meta: dict[str, Any],
    *,
    lean_verified: bool,
    repo_root: Path,
    max_proof_units_per_paper: int = 36,
    max_section_units_per_paper: int = 10,
) -> list[MathUnit]:
    """Extract overview, theorem/lemma+proof blocks, section strategies & Python scripts from one preprint."""
    slug = preprint_dir.name
    fam_id = str(meta.get("family_id", "misc"))
    subject = str(meta.get("subject", "Mathematics"))
    paper_title = str(meta.get("paper_title") or slug.replace("-", " "))
    fam_summary = str(meta.get("family_summary") or "")
    abstract = str(meta.get("abstract") or "")
    low_all = f"{paper_title} {fam_summary} {abstract} {slug}".lower()
    is_landmark = any(kw in low_all for kw in _LANDMARK_KEYWORDS)

    tex_files = _select_dedup_tex_files(preprint_dir)
    units: list[MathUnit] = []
    seen_unit_hashes: set[str] = set()

    # Track main theorems & intro text for the Paper Overview unit
    intro_chunks: list[str] = []
    main_theorems: list[str] = []
    proof_units_local: list[MathUnit] = []
    sec_units_local: list[MathUnit] = []

    for tf in tex_files:
        try:
            raw_full = tf.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        m_doc = re.search(r"\\begin\{document\}", raw_full)
        raw = raw_full[m_doc.end() :] if m_doc else raw_full
        rel = str(tf.relative_to(repo_root))

        # Split by section headings to preserve exact mathematical context
        sec_matches = list(_SECTION_RE.finditer(raw))
        spans: list[tuple[str, int, int]] = []
        if not sec_matches:
            spans.append((tf.stem.replace("-", " ").replace("_", " "), 0, len(raw)))
        else:
            if sec_matches[0].start() > 200:
                spans.append(("Overview", 0, sec_matches[0].start()))
            for i, sm in enumerate(sec_matches):
                st_title = clean_tex_math_readable(sm.group(2)).replace("\n", " ")[:120]
                end = sec_matches[i + 1].start() if i + 1 < len(sec_matches) else len(raw)
                spans.append((st_title or "Section", sm.end(), end))

        for sec_title, s_start, s_end in spans:
            chunk = raw[s_start:s_end]
            sec_low = sec_title.lower()
            if any(bad in sec_low for bad in ("acknowledg", "reference", "bibliograph", "author")):
                continue

            # Collect intro/overview prose for the paper_overview unit
            if not intro_chunks and any(k in sec_low for k in ("intro", "overview", "summary", "main result")):
                cleaned_sec = _clip_clean(clean_tex_math_readable(chunk), 1800)
                if len(cleaned_sec) >= 240:
                    intro_chunks.append(cleaned_sec)

            # Extract paired (Theorem/Lemma/Proposition/Corollary + Proof) blocks!
            found_proof_in_sec = False
            for tm in _THEOREM_ENV_RE.finditer(chunk):
                env_kind = tm.group(1).lower()
                opt_title = clean_tex_math_readable(tm.group(2) or "").replace("\n", " ")
                stmt_clean = clean_tex_math_readable(tm.group(3))
                if len(stmt_clean) < 70:
                    continue
                if env_kind == "theorem" and len(main_theorems) < 3:
                    main_theorems.append(_clip_clean(stmt_clean, 900))

                # Check if immediately followed by \begin{proof}...\end{proof}
                after_tm = chunk[tm.end() :]
                pm = _PROOF_ENV_RE.match(after_tm)
                if pm is None:
                    # Also allow short remark/sentence (<250 chars) between theorem and proof
                    pm2 = re.search(
                        r"\\begin\{proof\*?\}(?:\s*\[([^\]]*)\])?(.*?)\\end\{proof\*?\}",
                        after_tm[:280],
                        flags=re.DOTALL | re.IGNORECASE,
                    )
                    if pm2 is None:
                        continue
                    pm = pm2
                proof_clean = clean_tex_math_readable(pm.group(2))
                if len(proof_clean) < 160:
                    continue

                found_proof_in_sec = True
                # Grab preceding notation/setup context within the same section
                pre_raw = chunk[max(0, tm.start() - 1200) : tm.start()]
                pre_clean = clean_tex_math_readable(pre_raw)
                if len(pre_clean) > 650:
                    pre_clean = pre_clean[-650:]
                    dot = pre_clean.find(". ")
                    if 0 < dot < 220:
                        pre_clean = pre_clean[dot + 2 :]

                stmt_c = _clip_clean(stmt_clean, 1400)
                proof_c = _clip_clean(proof_clean, 2400)
                uh = hashlib.blake2b(f"{stmt_c[:200]}|{proof_c[:200]}".encode(), digest_size=10).hexdigest()
                if uh in seen_unit_hashes:
                    continue
                seen_unit_hashes.add(uh)

                utitle = f"{env_kind.capitalize()}: {opt_title}" if opt_title else f"{env_kind.capitalize()} ({sec_title})"
                anchors = extract_unit_anchors(paper_title, utitle, stmt_c, proof_c, subject)
                proof_units_local.append(
                    MathUnit(
                        unit_id=f"proof_{fam_id}_{uh}",
                        unit_kind="proof_unit",
                        family_id=fam_id,
                        slug=slug,
                        subject=subject,
                        paper_title=paper_title,
                        unit_title=utitle[:140],
                        lean_verified=lean_verified,
                        is_landmark=is_landmark,
                        context_text=pre_clean,
                        statement_text=stmt_c,
                        proof_or_body_text=proof_c,
                        anchors=anchors,
                        source_relpath=rel,
                    )
                )

            # Also harvest conceptual / strategy / reduction sections (even if no inline proof env)
            if (not found_proof_in_sec or any(k in sec_low for k in ("overview", "strategy", "heuristic", "outline", "reduction", "sketch", "idea", "example"))):
                sec_clean = _clip_clean(clean_tex_math_readable(chunk), 2400)
                if len(sec_clean) >= 420:
                    sh = hashlib.blake2b(sec_clean[:260].encode("utf-8"), digest_size=10).hexdigest()
                    if sh not in seen_unit_hashes:
                        seen_unit_hashes.add(sh)
                        anchors = extract_unit_anchors(paper_title, sec_title, sec_clean, subject)
                        sec_units_local.append(
                            MathUnit(
                                unit_id=f"sec_{fam_id}_{sh}",
                                unit_kind="section_strategy",
                                family_id=fam_id,
                                slug=slug,
                                subject=subject,
                                paper_title=paper_title,
                                unit_title=sec_title[:140],
                                lean_verified=lean_verified,
                                is_landmark=is_landmark,
                                context_text=abstract[:500] or fam_summary[:500],
                                statement_text=f"Section: {sec_title}",
                                proof_or_body_text=sec_clean,
                                anchors=anchors,
                                source_relpath=rel,
                            )
                        )

    # 1. Always emit one rich `paper_overview` unit per manuscript!
    ov_stmt = "\n\n".join(main_theorems) if main_theorems else (abstract or fam_summary)
    ov_body = intro_chunks[0] if intro_chunks else (abstract or fam_summary)
    if len(f"{ov_stmt} {ov_body}".strip()) >= 120:
        oh = hashlib.blake2b(f"ov|{slug}|{paper_title}".encode(), digest_size=10).hexdigest()
        units.append(
            MathUnit(
                unit_id=f"ov_{fam_id}_{oh}",
                unit_kind="paper_overview",
                family_id=fam_id,
                slug=slug,
                subject=subject,
                paper_title=paper_title,
                unit_title=f"Main Breakthrough: {paper_title[:120]}",
                lean_verified=lean_verified,
                is_landmark=is_landmark,
                context_text=_clip_clean(fam_summary, 700),
                statement_text=_clip_clean(ov_stmt, 1400),
                proof_or_body_text=_clip_clean(ov_body, 1800),
                anchors=extract_unit_anchors(paper_title, fam_summary, ov_stmt, subject),
                source_relpath=f"preprints/{slug}",
            )
        )

    # Keep highest-value proof units (prioritize Theorems > Propositions > Lemmas > Corollaries)
    def _proof_rank(u: MathUnit) -> tuple[int, int]:
        tl = u.unit_title.lower()
        prio = 0 if tl.startswith("theorem") else (1 if tl.startswith("proposition") else (2 if tl.startswith("lemma") else 3))
        return (prio, -min(len(u.proof_or_body_text), 1800))

    proof_units_local.sort(key=_proof_rank)
    units.extend(proof_units_local[:max_proof_units_per_paper])
    units.extend(sec_units_local[:max_section_units_per_paper])

    # 2. Companion Python verification scripts inside this preprint!
    for pyf in sorted(preprint_dir.rglob("*.py"))[:4]:
        if any(part in _SKIP_DIR_PARTS for part in [x.lower() for x in pyf.relative_to(preprint_dir).parts[:-1]]):
            continue
        try:
            code_txt = pyf.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            continue
        if len(code_txt) < 200 or len(code_txt) > 30000:
            continue
        ph = hashlib.blake2b(code_txt[:300].encode("utf-8"), digest_size=10).hexdigest()
        if ph in seen_unit_hashes:
            continue
        seen_unit_hashes.add(ph)
        units.append(
            MathUnit(
                unit_id=f"py_{fam_id}_{ph}",
                unit_kind="python_verify",
                family_id=fam_id,
                slug=slug,
                subject=subject,
                paper_title=paper_title,
                unit_title=f"Computational Verification Script ({pyf.name})",
                lean_verified=lean_verified,
                is_landmark=is_landmark,
                context_text=_clip_clean(abstract or fam_summary, 700),
                statement_text=_clip_clean(ov_stmt, 700),
                proof_or_body_text=_clip_clean(code_txt, 2400),
                anchors=extract_unit_anchors(paper_title, pyf.stem, abstract, subject),
                source_relpath=str(pyf.relative_to(repo_root)),
            )
        )

    return units


def _extract_reasoning_traces(repo_root: Path) -> list[MathUnit]:
    """Extract chunked walkthrough units from `reasoning_traces/*.tex` and `*.pdf` (if pypdf installed)."""
    rt_dir = repo_root / "reasoning_traces"
    if not rt_dir.exists():
        return []
    units: list[MathUnit] = []
    seen_stems: set[str] = set()

    # Prefer .tex over .pdf when both exist for the same stem
    files = sorted(rt_dir.glob("*.tex")) + sorted(rt_dir.glob("*.pdf"))
    for fp in files:
        if fp.stem in seen_stems:
            continue
        raw_text = ""
        if fp.suffix.lower() == ".tex":
            raw = fp.read_text(encoding="utf-8", errors="ignore")
            m_doc = re.search(r"\\begin\{document\}", raw)
            raw_text = clean_tex_math_readable(raw[m_doc.end() :] if m_doc else raw)
        elif fp.suffix.lower() == ".pdf":
            try:
                from pypdf import PdfReader  # type: ignore[import-not-found]

                reader = PdfReader(str(fp))
                pages = [pg.extract_text() or "" for pg in reader.pages]
                raw_text = re.sub(r"[ \t]+", " ", "\n\n".join(pages)).strip()
            except Exception:
                continue
        if len(raw_text) < 400:
            continue
        seen_stems.add(fp.stem)
        title = fp.stem.replace("-", " ").title()
        # Split into ~2,200-char narrative windows
        pos = 0
        chunk_idx = 0
        while pos < len(raw_text) and chunk_idx < 12:
            seg = _clip_clean(raw_text[pos:], 2300)
            if len(seg) < 350:
                break
            th = hashlib.blake2b(f"rt|{fp.stem}|{chunk_idx}".encode(), digest_size=10).hexdigest()
            units.append(
                MathUnit(
                    unit_id=f"trace_{th}",
                    unit_kind="reasoning_trace",
                    family_id=f"trace_{fp.stem[:20]}",
                    slug=fp.stem,
                    subject="Frontier Reasoning Trace",
                    paper_title=title,
                    unit_title=f"Discovery Reasoning Trace: {title} (Part {chunk_idx + 1})",
                    lean_verified=True,
                    is_landmark=True,
                    context_text=f"Abridged internal research reasoning trace for {title}.",
                    statement_text=f"How the model discovered the proof strategy for {title}.",
                    proof_or_body_text=seg,
                    anchors=extract_unit_anchors(title, seg),
                    source_relpath=str(fp.relative_to(repo_root)),
                )
            )
            pos += max(1200, len(seg))
            chunk_idx += 1
    return units


def extract_openai_math_corpus(
    repo_root: Path,
    *,
    out_jsonl: Path,
    max_proof_units_per_paper: int = 36,
    max_section_units_per_paper: int = 10,
) -> dict[str, Any]:
    """Extract the complete `openai/math` repo into a structured JSONL catalog of `MathUnit`s."""
    slug_meta, families = _parse_overview_and_contents(repo_root)
    lean_slugs = parse_lean_verified_slugs(repo_root)
    prep_root = repo_root / "preprints"
    if not prep_root.exists():
        raise FileNotFoundError(f"Missing preprints directory at {prep_root}")

    all_units: list[MathUnit] = []
    preprint_dirs = sorted(p for p in prep_root.iterdir() if p.is_dir())
    for pdir in preprint_dirs:
        slug = pdir.name
        meta = slug_meta.get(slug, {"family_id": "misc", "subject": "Mathematics", "paper_title": slug.replace("-", " ")})
        all_units.extend(
            _extract_preprint_units(
                pdir,
                meta,
                lean_verified=(slug in lean_slugs),
                repo_root=repo_root,
                max_proof_units_per_paper=max_proof_units_per_paper,
                max_section_units_per_paper=max_section_units_per_paper,
            )
        )

    all_units.extend(_extract_reasoning_traces(repo_root))

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_jsonl.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for u in all_units:
            fh.write(json.dumps(asdict(u), ensure_ascii=False) + "\n")
    tmp.replace(out_jsonl)

    kind_counts = Counter(u.unit_kind for u in all_units)
    subj_counts = Counter(u.subject for u in all_units)
    summary: dict[str, Any] = {
        "source": "https://github.com/openai/math (Apache-2.0 License)",
        "n_preprint_dirs": len(preprint_dirs),
        "n_families_overview": len(families),
        "n_lean_verified_slugs": len(lean_slugs),
        "total_units": len(all_units),
        "lean_verified_units": sum(1 for u in all_units if u.lean_verified),
        "landmark_units": sum(1 for u in all_units if u.is_landmark),
        "unique_slugs_covered": len({u.slug for u in all_units}),
        "unique_families_covered": len({u.family_id for u in all_units}),
        "unit_kinds": dict(kind_counts),
        "subjects": dict(subj_counts.most_common(30)),
        "out_jsonl": str(out_jsonl),
        "jsonl_mb": round(out_jsonl.stat().st_size / 1e6, 2),
    }
    summ_path = out_jsonl.with_name(out_jsonl.stem + "_summary.json")
    summ_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def load_math_units(jsonl_path: Path) -> list[MathUnit]:
    units: list[MathUnit] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            d = json.loads(ln)
            units.append(MathUnit(**d))
    return units


def main() -> int:
    p = argparse.ArgumentParser(description="Extract full openai/math TeX + proofs + traces into MathUnit JSONL")
    p.add_argument("--repo-root", type=Path, default=Path("/content/openai-math"))
    p.add_argument("--out-jsonl", type=Path, default=Path("/content/openai_math_units.jsonl"))
    p.add_argument("--max-proof-units-per-paper", type=int, default=36)
    p.add_argument("--max-section-units-per-paper", type=int, default=10)
    args = p.parse_args()

    summ = extract_openai_math_corpus(
        args.repo_root,
        out_jsonl=args.out_jsonl,
        max_proof_units_per_paper=args.max_proof_units_per_paper,
        max_section_units_per_paper=args.max_section_units_per_paper,
    )
    print(json.dumps(summ, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
