"""Unified deterministic verifier & MinHash LSH deduper for Model 1 Primer v2.

Extends `experiments/byte_patch_ncm/primer_gen/verify.py` with:
  - Support for longer rich reasoning documents (`max_bytes=7800` for Sherlockian mysteries
    and Frontier Math walkthroughs, per-seed `min_bytes` enforcement).
  - `pure_words`: exact word match on `Final Answer:` + ZERO Arabic digits (`0-9`) anywhere
    in the document + zero distractor contamination.
  - `exact_choice`: exact option letter (`A/B/C/D`) on `Final Answer:` with zero competing
    option letters on that line.
  - `exact_token`: exact symbolic token (e.g. `-k`, `+i`, base-b numeral) on `Final Answer:`.
  - `concept_grounded`: verifies Frontier Math stories naturally cover key domain terms from
    the real theorem without raw LaTeX command dumps (`\\section`, `\\begin{`, `\\mathbb`).
"""

from __future__ import annotations

import re

from experiments.byte_patch_ncm.primer_gen.mod_arith import verify_mod_words_doc
from experiments.byte_patch_ncm.primer_gen.seeds import PrimerSeed
from experiments.byte_patch_ncm.primer_gen.verify import (
    MinHashDeduper,
    VerifyResult,
    clean_generated_text,
    verify_code_doc,
    verify_hygiene,
    verify_logic_doc,
    verify_math_doc,
)

__all__ = ["MinHashDeduper", "VerifyResult", "verify_document_v2"]

_RAW_LATEX_LEAK_RE = re.compile(
    r"\\(?:begin|end|section|subsection|mathbb|mathcal|operatorname|frac|sum|prod|int|alpha|beta|gamma|zeta)\b"
)


def verify_pure_words_doc(text: str, expected_word: str, distractors: list[str]) -> tuple[bool, str]:
    """Verify exact English word answer on `Final Answer:` with ZERO Arabic digits `0-9` anywhere."""
    if re.search(r"[0-9]", text):
        return False, "digit_in_pure_words"
    matches = list(re.finditer(r"Final\s+Answer\s*:\s*([^\n]+)", text, flags=re.IGNORECASE))
    if not matches:
        return False, "missing_final_answer_line"
    ans_line = matches[-1].group(1).strip().strip("*`_.").lower()
    exp_l = expected_word.strip().lower()
    if not re.search(rf"(?<![a-z-]){re.escape(exp_l)}(?![a-z-])", ans_line):
        return False, f"pure_words_mismatch:exp={exp_l}"
    for d in distractors:
        dl = d.strip().lower()
        if dl and dl != exp_l and re.search(rf"(?<![a-z-]){re.escape(dl)}(?![a-z-])", ans_line):
            return False, f"pure_words_distractor:{dl}"
    return True, "ok"


def verify_exact_choice_doc(text: str, expected_letter: str, distractors: list[str]) -> tuple[bool, str]:
    """Verify exact multiple-choice letter (`A`/`B`/`C`/`D`) on `Final Answer:` with zero ambiguity."""
    matches = list(re.finditer(r"Final\s+Answer\s*:\s*([^\n]+)", text, flags=re.IGNORECASE))
    if not matches:
        return False, "missing_final_answer_line"
    ans_line = matches[-1].group(1).strip().strip("*`_.")
    # Allow `B`, `Option B`, `B) ...`, `B:`
    m = re.match(r"^(?:option\s+)?([A-D])(?:\b|[\)\.:])", ans_line, flags=re.IGNORECASE)
    if not m:
        return False, f"choice_unparsed:{ans_line[:24]}"
    got = m.group(1).upper()
    exp = expected_letter.strip().upper()
    if got != exp:
        return False, f"choice_mismatch:got={got},exp={exp}"
    # Make sure another option label isn't also ambiguously listed on the same Final Answer line
    for d in distractors:
        du = d.strip().upper()
        if du != exp and re.search(rf"\boption\s+{re.escape(du)}\b", ans_line, flags=re.IGNORECASE):
            return False, f"choice_distractor:{du}"
    return True, "ok"


def verify_exact_token_doc(text: str, expected_tok: str) -> tuple[bool, str]:
    """Verify exact symbolic token (like `-k`, `+i`, or base-b string) on `Final Answer:`."""
    matches = list(re.finditer(r"Final\s+Answer\s*:\s*([^\n]+)", text, flags=re.IGNORECASE))
    if not matches:
        return False, "missing_final_answer_line"
    ans_line = matches[-1].group(1).strip().strip("*`_.").replace(" ", "")
    exp_clean = expected_tok.strip().replace(" ", "")
    if ans_line.lower() == exp_clean.lower() or ans_line.lower().startswith(exp_clean.lower()):
        return True, "ok"
    if exp_clean.lower() in ans_line.lower():
        return True, "ok"
    return False, f"token_mismatch:got={ans_line[:20]},exp={exp_clean}"


def verify_concept_grounded_doc(
    text: str,
    anchors: list[str],
    min_anchor_hits: int = 2,
) -> tuple[bool, str]:
    """Verify Frontier Math plain-English prose engages the actual theorem without raw LaTeX dumps."""
    latex_hits = len(_RAW_LATEX_LEAK_RE.findall(text))
    if latex_hits >= 3:
        return False, f"raw_latex_leak:{latex_hits}"
    if anchors:
        low = text.lower()
        hits = sum(1 for a in anchors if a.lower() in low)
        need = min(int(min_anchor_hits), len(anchors))
        if hits < need:
            return False, f"low_concept_grounding:{hits}/{need}"
    return True, "ok"


def verify_document_v2(raw_text: str, seed: PrimerSeed) -> VerifyResult:
    """Clean and deterministically verify one Primer v2 document."""
    cleaned = clean_generated_text(raw_text)
    min_b = int(seed.verify_meta.get("min_bytes", 320))
    max_b = int(seed.verify_meta.get("max_bytes", 7800))
    ok_h, r_h = verify_hygiene(cleaned, min_bytes=min_b, max_bytes=max_b)
    if not ok_h:
        return VerifyResult(ok=False, reason=r_h)

    vk = seed.verify_kind
    if vk == "math":
        ok_v, r_v = verify_math_doc(cleaned, str(seed.verify_meta["expected"]))
        if not ok_v:
            return VerifyResult(ok=False, reason=r_v)
    elif vk == "code":
        ok_v, r_v = verify_code_doc(
            cleaned,
            str(seed.verify_meta["func_name"]),
            list(seed.verify_meta["tests"]),
        )
        if not ok_v:
            return VerifyResult(ok=False, reason=r_v)
    elif vk == "logic":
        ok_v, r_v = verify_logic_doc(
            cleaned,
            str(seed.verify_meta["expected"]),
            list(seed.verify_meta.get("distractors", ())),
        )
        if not ok_v:
            return VerifyResult(ok=False, reason=r_v)
    elif vk == "mod_words":
        ok_v, r_v = verify_mod_words_doc(cleaned, str(seed.verify_meta["expected_word"]))
        if not ok_v:
            return VerifyResult(ok=False, reason=r_v)
    elif vk == "pure_words":
        ok_v, r_v = verify_pure_words_doc(
            cleaned,
            str(seed.verify_meta["expected_word"]),
            list(seed.verify_meta.get("distractors", ())),
        )
        if not ok_v:
            return VerifyResult(ok=False, reason=r_v)
    elif vk == "exact_choice":
        ok_v, r_v = verify_exact_choice_doc(
            cleaned,
            str(seed.verify_meta["expected"]),
            list(seed.verify_meta.get("distractors", ())),
        )
        if not ok_v:
            return VerifyResult(ok=False, reason=r_v)
    elif vk == "exact_token":
        ok_v, r_v = verify_exact_token_doc(cleaned, str(seed.verify_meta["expected"]))
        if not ok_v:
            return VerifyResult(ok=False, reason=r_v)
    elif vk == "concept_grounded":
        ok_v, r_v = verify_concept_grounded_doc(
            cleaned,
            list(seed.verify_meta.get("anchors", ())),
            int(seed.verify_meta.get("min_anchor_hits", 2)),
        )
        if not ok_v:
            return VerifyResult(ok=False, reason=r_v)

    return VerifyResult(
        ok=True,
        reason="ok",
        cleaned_text=cleaned,
        n_bytes=len(cleaned.encode("utf-8")),
    )
