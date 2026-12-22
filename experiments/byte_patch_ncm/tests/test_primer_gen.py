"""CPU unit tests for the RFC-0001 5-Pillar STEM-in-Plain-English primer generator & verifiers."""

from __future__ import annotations

from experiments.byte_patch_ncm.primer_gen.seeds import (
    PILLAR_WEIGHTS,
    build_seed_batch,
)
from experiments.byte_patch_ncm.primer_gen.verify import (
    MinHashDeduper,
    verify_code_doc,
    verify_document,
    verify_hygiene,
    verify_logic_doc,
    verify_math_doc,
)


def test_seed_batch_coverage_and_anti_leakage() -> None:
    batch = build_seed_batch(500, start_idx=0, seed=202601)
    assert len(batch) == 500
    pillars = {s.pillar for s in batch}
    tiers = {s.difficulty_tier for s in batch}
    assert pillars == set(PILLAR_WEIGHTS.keys())
    assert tiers == {"T0", "T1", "T2"}

    # Ensure zero overlap with train_base_rl OOD entity names
    ood_entities = {"Boreal", "Cinder", "Draken", "Elowen", "Garnet", "Helios", "Ilmar", "Jorik", "Kaelen", "Lyris"}
    for s in batch:
        for oe in ood_entities:
            assert oe not in s.prompt


def test_math_code_logic_verifiers_and_deduper() -> None:
    # Math verifier
    ok, _ = verify_math_doc("Maya counted twelve loaves and added eight more to get twenty.\nFinal Answer: 20", "20")
    assert ok
    ok_frac, _ = verify_math_doc("Out of twelve marbles, three are red, giving a quarter.\nFinal Answer: 1/4", "1/4")
    assert ok_frac
    bad, _ = verify_math_doc("Something went wrong.\nFinal Answer: 21", "20")
    assert not bad

    # Code verifier (AST safety + unit tests)
    good_code_doc = (
        "Maya wants to keep sensor values inside a safe range before logging them to her notebook. "
        "We compare the value against the lower and upper bounds in order so the function always stays predictable.\n\n"
        "```python\n"
        "def clamp_value(x, low, high):\n"
        "    if x < low:\n"
        "        return low\n"
        "    if x > high:\n"
        "        return high\n"
        "    return x\n"
        "```\n\n"
        "Walking through clamp_value(2, 5, 10): the first check sees 2 < 5 and immediately returns 5."
    )
    ok_c, _ = verify_code_doc(
        good_code_doc,
        "clamp_value",
        [{"args": [2, 5, 10], "expected": 5}, {"args": [12, 5, 10], "expected": 10}, {"args": [7, 5, 10], "expected": 7}],
    )
    assert ok_c

    unsafe_code_doc = "```python\nimport os\ndef clamp_value(x, low, high):\n    return x\n```"
    ok_u, r_u = verify_code_doc(unsafe_code_doc, "clamp_value", [{"args": [1, 0, 5], "expected": 1}])
    assert not ok_u and "forbidden_node" in r_u

    # Harmless typing import allowed; infinite loop safely stopped by step budget
    typing_code_doc = (
        "```python\nfrom typing import List\n"
        "def clamp_value(nums: List[int]) -> int:\n    return sum(nums)\n```"
    )
    ok_t, _ = verify_code_doc(typing_code_doc, "clamp_value", [{"args": [[1, 2, 3]], "expected": 6}])
    assert ok_t

    inf_loop_doc = "```python\ndef spin_forever(x):\n    while True:\n        x += 1\n```"
    ok_inf, r_inf = verify_code_doc(inf_loop_doc, "spin_forever", [{"args": [1], "expected": 1}])
    assert not ok_inf and "RuntimeError" in r_inf

    # Logic verifier
    ok_l, _ = verify_logic_doc("Eliminating Nora and Owen leaves Maya carrying the lantern.\nFinal Answer: Maya", "Maya", ["Nora", "Owen"])
    assert ok_l
    bad_l, _ = verify_logic_doc("Final Answer: Maya or Nora", "Maya", ["Nora", "Owen"])
    assert not bad_l

    # Hygiene rejects clichés and repetition loops
    ok_h, r_h = verify_hygiene("Once upon a time there was a very long story " + "about bread " * 30)
    assert not ok_h and "banned_opener" in r_h

    # End-to-end verify_document + MinHashDeduper
    s_prose = build_seed_batch(1, pillar="prose", tier="T0")[0]
    clean_prose = (
        "Steam curled off the fresh sourdough crust as Maya set the cast-iron pot on a wooden trivet in the bakery. "
        "Earlier that morning she had weighed the flour and cool well water carefully so the dough stayed lively without turning sticky. "
        "When Liam stopped by before sunrise, she sliced a warm heel and explained how slow fermentation lets wild yeast build flavor while strengthening gluten strands naturally."
    )
    vr = verify_document(clean_prose, s_prose)
    assert vr.ok and vr.n_bytes > 240

    ded = MinHashDeduper()
    assert ded.is_duplicate_and_add(clean_prose)[0] is False
    assert ded.is_duplicate_and_add(clean_prose)[0] is True
    # Near duplicate (one word tweaked) should also be caught
    tweaked = clean_prose.replace("bakery", "kitchen")
    assert ded.is_duplicate_and_add(tweaked)[0] is True


def test_mod_arith_grok_seeds_holdout_and_zero_digit_verifier() -> None:
    from experiments.byte_patch_ncm.primer_gen.mod_arith import (
        build_mod_arith_seed_batch,
        build_mod_grok_eval_prompts,
        int_to_english,
        is_grok_holdout_pair,
        verify_mod_words_doc,
    )

    assert int_to_english(0) == "zero"
    assert int_to_english(17) == "seventeen"
    assert int_to_english(23) == "twenty-three"
    assert int_to_english(96) == "ninety-six"

    tr_seeds = build_mod_arith_seed_batch(200, holdout=False)
    va_seeds = build_mod_arith_seed_batch(60, holdout=True)
    tr_keys = {(s.verify_meta["op"], s.verify_meta["p"], s.verify_meta["a"], s.verify_meta["b"]) for s in tr_seeds}
    va_keys = {(s.verify_meta["op"], s.verify_meta["p"], s.verify_meta["a"], s.verify_meta["b"]) for s in va_seeds}
    assert tr_keys.isdisjoint(va_keys), "Grokking train/holdout pair leakage!"
    for op, p, a, b in va_keys:
        assert is_grok_holdout_pair(op, p, a, b)

    # Pure English T0 verifier rejects digits and accepts exact English words
    good_t0 = (
        "Maya inspects a brass gear with thirteen teeth labeled zero through twelve. "
        "Starting at nine and moving seven clicks forward wraps past thirteen to three.\n"
        "Final Answer: three"
    )
    assert verify_mod_words_doc(good_t0, "three")[0] is True
    assert verify_mod_words_doc(good_t0 + " (9+7=16)", "three")[0] is False
    assert verify_mod_words_doc("Final Answer: four", "three")[0] is False

    eval_p = build_mod_grok_eval_prompts(per_tier=10)
    assert len(eval_p) == 20
    assert all(is_grok_holdout_pair(e["op"], e["p"], e["a"], e["b"]) for e in eval_p)
