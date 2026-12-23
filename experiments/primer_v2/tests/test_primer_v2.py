"""CPU-only unit tests for Primer v2 grokkable circuits, thought-mode solvers, frontier math & verifiers."""

from __future__ import annotations

import json
import random
from pathlib import Path

from experiments.primer_v2.core_v2 import make_code_v2_seed, make_math_v2_seed, make_science_v2_seed
from experiments.primer_v2.eval_grok_v2 import build_grok_v2_eval_suite
from experiments.primer_v2.frontier_math import (
    build_frontier_math_seed,
    parse_openai_math_catalog,
)
from experiments.primer_v2.grok_circuits import (
    _D4_ELEMENTS,
    _Q8_NAMES_SYM,
    _S4_TOKENS,
    _V2_NAMES,
    GROK_FAMILIES,
    build_grok_seed,
    compose_perm,
    q8_mul,
)
from experiments.primer_v2.thought_modes import (
    _make_knights_knaves_seed,
    _make_ordering_sched_seed,
    _make_zebra_csp_seed,
    build_thought_seed,
)
from experiments.primer_v2.verify_v2 import verify_document_v2


def _load_ood_pools_from_ast() -> set[str]:
    """Read `_OOD_ENTITIES`, `_OOD_VALS`, `_OOD_STRS` from `train_base_rl.py` without importing torch."""
    import ast

    src = Path(__file__).resolve().parents[2] / "seed_v0_cpt" / "train_base_rl.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    out: set[str] = set()
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in ("_OOD_ENTITIES", "_OOD_VALS", "_OOD_STRS")
        ):
                vals = ast.literal_eval(node.value)
                out.update(str(v).lower() for v in vals)
    assert len(out) >= 30
    return out


def test_strict_anti_leakage_disjointness() -> None:
    """Ensure Primer v2 names & tokens have ZERO overlap with train_base_rl 160-prompt OOD pools."""
    ood_pool = _load_ood_pools_from_ast()
    v2_names = {s.lower() for s in _V2_NAMES}
    s4_toks = {t.lower() for grp in _S4_TOKENS for t in grp}
    assert not (v2_names & ood_pool), f"Name overlap: {v2_names & ood_pool}"
    assert not (s4_toks & ood_pool), f"S4 token overlap: {s4_toks & ood_pool}"


def test_non_abelian_group_algebra() -> None:
    """Verify exact D_4 and Q_8 non-abelian multiplication laws."""
    # Q_8: ij = k, ji = -k, i^2 = -1
    i = (1, "i")
    j = (1, "j")
    assert q8_mul(i, j) == (1, "k")
    assert q8_mul(j, i) == (-1, "k")
    assert q8_mul(i, i) == (-1, "1")
    assert len(_Q8_NAMES_SYM) == 8

    # D_4: quarter-turn followed by horizontal-flip != horizontal-flip followed by quarter-turn
    qt = _D4_ELEMENTS["quarter-turn"]
    hf = _D4_ELEMENTS["horizontal-flip"]
    assert compose_perm(qt, hf) != compose_perm(hf, qt)
    # 4 quarter turns == identity
    st = _D4_ELEMENTS["identity"]
    for _ in range(4):
        st = compose_perm(st, qt)
    assert st == _D4_ELEMENTS["identity"]


def test_all_grok_families_generate_train_and_holdout() -> None:
    for fam in GROK_FAMILIES:
        for i in range(12):
            tr = build_grok_seed(i, seed=42, family=fam, holdout=False)
            va = build_grok_seed(i, seed=42, family=fam, holdout=True)
            assert tr.pillar == fam
            assert va.pillar == fam
            assert tr.verify_meta["holdout"] is False
            assert va.verify_meta["holdout"] is True
            assert len(tr.prompt) > 150


def test_thought_mode_solvers_and_verifiers() -> None:
    rng = random.Random(12345)
    for i in range(25):
        z = _make_zebra_csp_seed(rng, i, "T1")
        assert z.verify_meta["expected"] not in z.verify_meta["distractors"]
        kk = _make_knights_knaves_seed(rng, i, "T1")
        assert kk.verify_meta["expected"] not in kk.verify_meta["distractors"]
        od = _make_ordering_sched_seed(rng, i, "T1")
        assert od.verify_meta["expected"] not in od.verify_meta["distractors"]

    for pil in ("iq_logic", "logic_puzzles", "detective_abduction"):
        for i in range(8):
            sd = build_thought_seed(i, seed=77, pillar=pil)
            assert sd.pillar == pil
            assert len(sd.prompt) > 200


def test_v2_verifiers_accept_valid_and_reject_broken() -> None:
    # 1. pure_words: rejects digits, accepts clean word answer
    sd_pw = build_grok_seed(0, seed=10, family="grok_mod_arith", tier="T0")
    exp_w = sd_pw.verify_meta["expected_word"]
    good_pw = (
        "Maya turns the brass gear carefully along the harbor workbench, counting every painted tooth "
        "around the wooden dial while checking how each full circle brings the pointer right back to "
        "its starting notch. Next, she traces the second movement aloud so Liam can verify the wrap "
        "without relying on scribbled shortcuts. Each complete revolution disappears cleanly, leaving "
        "only the exact remainder sitting quietly under the brass indicator needle on the workbench.\n"
        f"Final Answer: {exp_w}"
    )
    assert verify_document_v2(good_pw, sd_pw).ok
    bad_pw = good_pw.replace("harbor", "harbor 7")
    assert not verify_document_v2(bad_pw, sd_pw).ok

    # 2. exact_choice: accepts exact letter, rejects wrong letter
    sd_iq = build_thought_seed(1, seed=99, pillar="iq_logic")
    if sd_iq.verify_kind == "exact_choice":
        exp_c = sd_iq.verify_meta["expected"]
        wrong_c = sd_iq.verify_meta["distractors"][0]
        body = (
            "Tracing row one and row two independently reveals three clean cyclic attribute shifts "
            "across shape, color, and border style. First check how each shape advances rightward "
            "across columns without repeating inside any line. Second confirm the color cycle holds "
            "vertically as well as horizontally. Third verify the border rule eliminates every "
            "competing candidate cleanly before selecting the sole consistent tile."
        )
        assert verify_document_v2(f"{body}\nFinal Answer: {exp_c}", sd_iq).ok
        assert not verify_document_v2(f"{body}\nFinal Answer: {wrong_c}", sd_iq).ok

    # 3. core_v2 code debug + science + math
    rng = random.Random(55)
    assert make_code_v2_seed(rng, 0).verify_kind == "code"
    assert make_science_v2_seed(rng, 0).pillar == "science_v2"
    assert make_math_v2_seed(rng, 0).pillar == "math_v2"


def test_frontier_math_parser_and_concept_verifier(tmp_path: Path) -> None:
    ov = tmp_path / "overview.tex"
    ov.write_text(
        r"\cataloguesection{Number theory}{1}" "\n"
        r"\resultentry{002}{The full Birch--Swinnerton-Dyer formula}{Proves the full BSD formula for elliptic curves over $\mathbb Q$ with Selmer corank at most one.}{\href{https://example.com/preprints/bsd-paper/paper.pdf}{BSD paper}}"
        "\n",
        encoding="utf-8",
    )
    cm = tmp_path / "CONTENTS.md"
    cm.write_text(
        "<tbody><tr><td>&emsp;[BSD paper](preprints/bsd-paper/paper.pdf)\n\n"
        "We prove the exact Birch and Swinnerton-Dyer leading-term formula for elliptic curves over Q.\n"
        "</td></tr></tbody>",
        encoding="utf-8",
    )
    cat = parse_openai_math_catalog(tmp_path, include_intro_excerpts=False)
    assert cat["n_families"] == 1
    assert cat["n_landmark"] == 1
    assert cat["families"][0]["abstracts"]

    sd = build_frontier_math_seed(0, cat["families"], seed=5)
    assert sd.verify_kind == "concept_grounded"
    good_story = (
        "Counting rational points on elliptic curves has puzzled number theorists for generations, "
        "especially when trying to connect algebraic rank to analytic behavior through the Selmer group "
        "and the Birch and Swinnerton-Dyer formula. Suppose an investigator begins with a simple cubic "
        "equation whose graph bends smoothly across the plane and asks whether infinitely many fractional "
        "solutions sit along its curve or only a tiny finite handful. Directly hunting for rational pairs "
        "quickly stalls because numerators and denominators can grow astronomically before the first "
        "nontrivial point ever appears. Mathematicians therefore switch viewpoints: instead of searching "
        "blindly over all fractions at once, they reduce the equation modulo every prime and collect those "
        "local counts into a single analytic wave known as an L-function. The depth of vanishing of that "
        "analytic function at its central point predicts the geometric rank, while the Selmer group serves "
        "as a bridge measuring local-to-global obstructions. When the Selmer corank stays at zero or one, "
        "every prime factor locks into place, proving finiteness of the Tate-Shafarevich obstruction group "
        "and establishing the exact leading-term formula across all primes without extra restrictions."
    )
    assert verify_document_v2(good_story, sd).ok
    raw_latex = good_story + r" \begin{equation} \mathbb{Q} \frac{1}{2} \end{equation}"
    assert not verify_document_v2(raw_latex, sd).ok


def test_grok_v2_eval_suite_size_and_balance() -> None:
    suite = build_grok_v2_eval_suite()
    assert len(suite) == 240
    by_fam: dict[str, int] = {}
    for p in suite:
        by_fam[p.family] = by_fam.get(p.family, 0) + 1
    assert len(by_fam) == 9
    assert by_fam["grok_mod_arith"] == 25
    assert by_fam["grok_group_sym"] == 25
    assert by_fam["detective_abduction"] == 30
    assert json.dumps([p.gold for p in suite[:5]])
