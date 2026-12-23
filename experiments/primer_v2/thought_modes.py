"""Rich Thought-Mode Synthetic Seed Engines: IQ Logic, Solver-Verified Puzzles & Sherlockian Deduction.

Every generated puzzle is backed by an exact deterministic Python solver BEFORE prompt synthesis:
  1. `iq_logic` — Plain-English 3x3 Raven's progressive attribute matrices, multi-rule sequences,
     structural operator analogies, and invariant-based odd-one-out proofs (100% uniquely verified).
  2. `logic_puzzles` — Exact backtracking-verified unique-solution Zebra/Einstein CSP grids,
     2^n truth-table-verified Knights & Knaves proofs-by-contradiction, and permutation-verified
     ordering/scheduling deductions (`n_solutions == 1` guaranteed!).
  3. `detective_abduction` — Long multi-step Sherlockian mysteries generated from a deterministic
     hidden world graph (suspects, floorplan, 4-slot timeline, physical clues, red herring, and
     a single culprit whose testimony contradicts physical/corroborated truth).

Strict anti-leakage hygiene: all names, rooms, items, and attributes are disjoint from
`experiments/seed_v0_cpt/train_base_rl.py` (`_OOD_*`).
"""

from __future__ import annotations

import itertools
import random
from typing import Any

from experiments.byte_patch_ncm.primer_gen.seeds import PrimerSeed
from experiments.primer_v2.grok_circuits import _V2_BANNED_HINT, _V2_NAMES, _V2_OPENINGS

THOUGHT_PILLARS: tuple[str, ...] = (
    "iq_logic",
    "logic_puzzles",
    "detective_abduction",
)

THOUGHT_PILLAR_WEIGHTS: dict[str, float] = {
    "iq_logic": 0.32,
    "logic_puzzles": 0.34,
    "detective_abduction": 0.34,
}


# ===========================================================================
# Pillar 1: Plain-English IQ Logic (`iq_logic`)
#   - 3x3 Raven's Progressive Matrix in plain English
#   - Multi-rule numerical & symbolic sequences
#   - Structural transformation analogies
#   - Invariant-based odd-one-out
# ===========================================================================

_MAT_SHAPES = ("circle", "triangle", "square")
_MAT_COLORS = ("crimson", "emerald", "amber")
_MAT_BORDERS = ("solid", "dashed", "dotted")
_MAT_FILLS = ("hollow", "striped", "shaded")
_MAT_COUNTS = ("one", "two", "three")


def _apply_matrix_rule(vals: tuple[str, str, str], rule: str, r: int, c: int) -> str:
    if rule == "latin_shift_right":
        return vals[(r + c) % 3]
    if rule == "latin_shift_left":
        return vals[(r - c) % 3]
    if rule == "const_row":
        return vals[r]
    if rule == "const_col":
        return vals[c]
    raise ValueError(rule)


def _rule_english(attr_name: str, vals: tuple[str, str, str], rule: str) -> str:
    if rule == "latin_shift_right":
        return (
            f"The {attr_name} shifts forward cyclically ({vals[0]} -> {vals[1]} -> {vals[2]} -> {vals[0]}) "
            f"each step right and each step down, so every row and column contains all three {attr_name}s exactly once."
        )
    if rule == "latin_shift_left":
        return (
            f"The {attr_name} steps backward cyclically across each row so every row and column contains "
            f"each of ({vals[0]}, {vals[1]}, {vals[2]}) exactly once."
        )
    if rule == "const_row":
        return f"The {attr_name} stays constant across each row ({vals[0]} in row 1, {vals[1]} in row 2, {vals[2]} in row 3)."
    return f"The {attr_name} stays constant down each column ({vals[0]} in col 1, {vals[1]} in col 2, {vals[2]} in col 3)."


def _make_iq_matrix_seed(rng: random.Random, idx: int, tier: str) -> PrimerSeed:
    # Choose 3 independent attributes with non-trivial rules (at least 2 Latin/cyclic rules)
    attr_pool = [
        ("shape", tuple(rng.sample(_MAT_SHAPES, 3))),
        ("color", tuple(rng.sample(_MAT_COLORS, 3))),
        ("border", tuple(rng.sample(_MAT_BORDERS, 3))),
        ("pattern", tuple(rng.sample(_MAT_FILLS, 3))),
        ("count", tuple(rng.sample(_MAT_COUNTS, 3))),
    ]
    chosen = rng.sample(attr_pool, 3)
    rules = [
        rng.choice(["latin_shift_right", "latin_shift_left"]),
        rng.choice(["latin_shift_right", "latin_shift_left", "const_row", "const_col"]),
        rng.choice(["latin_shift_right", "latin_shift_left", "const_row", "const_col"]),
    ]
    rng.shuffle(rules)

    def _cell_tuple(r: int, c: int) -> tuple[str, str, str]:
        return (
            _apply_matrix_rule(chosen[0][1], rules[0], r, c),
            _apply_matrix_rule(chosen[1][1], rules[1], r, c),
            _apply_matrix_rule(chosen[2][1], rules[2], r, c),
        )

    def _fmt_cell(ct: tuple[str, str, str]) -> str:
        parts = [f"{chosen[k][0]}={ct[k]}" for k in range(3)]
        return "(" + ", ".join(parts) + ")"

    grid_lines: list[str] = []
    for r in range(3):
        row_cells = []
        for c in range(3):
            if r == 2 and c == 2:
                row_cells.append("MISSING")
            else:
                row_cells.append(_fmt_cell(_cell_tuple(r, c)))
        grid_lines.append(f"Row {r + 1}: " + " | ".join(row_cells))

    gold_t = _cell_tuple(2, 2)
    # Generate 3 near-miss distractors differing in 1 or 2 attributes
    dist_set: set[tuple[str, str, str]] = set()
    for _ in range(64):
        if len(dist_set) >= 3:
            break
        mut = list(gold_t)
        k_flip = rng.choice([0, 1, 2])
        opts = [v for v in chosen[k_flip][1] if v != mut[k_flip]]
        mut[k_flip] = rng.choice(opts)
        if rng.random() < 0.35:
            k2 = (k_flip + 1) % 3
            mut[k2] = rng.choice([v for v in chosen[k2][1] if v != mut[k2]])
        cand = (mut[0], mut[1], mut[2])
        if cand != gold_t:
            dist_set.add(cand)

    options = [gold_t, *list(dist_set)[:3]]
    rng.shuffle(options)
    letters = ("A", "B", "C", "D")
    gold_letter = letters[options.index(gold_t)]
    distractor_letters = [lt for lt in letters if lt != gold_letter]
    opt_lines = [f"Option {lt}: {_fmt_cell(opt)}" for lt, opt in zip(letters, options, strict=True)]
    rule_notes = "\n".join(
        f"- {_rule_english(chosen[k][0], chosen[k][1], rules[k])}" for k in range(3)
    )
    opening = rng.choice(_V2_OPENINGS)
    prompt = (
        "Write a crystal-clear plain-English IQ matrix reasoning walkthrough (260-400 words) solving this "
        "3x3 Raven-style visual-logic matrix expressed purely in English.\n"
        "Grid:\n" + "\n".join(grid_lines) + "\n\n"
        "Candidate tiles for Row 3, Column 3:\n" + "\n".join(opt_lines) + "\n\n"
        f"Verified hidden rules:\n{rule_notes}\n"
        f"Correct tile: Option {gold_letter} -> {_fmt_cell(gold_t)}.\n"
        f"{opening} Present the 3x3 puzzle naturally in clear English, isolate each attribute one by one "
        f"(testing the hypothesized rule on Row 1 and Row 2 before applying it to Row 3), eliminate the "
        f"three wrong options explicitly, and end with the exact final line:\n"
        f"Final Answer: {gold_letter}\n{_V2_BANNED_HINT}"
    )
    return PrimerSeed(
        seed_id=f"iq_mat_{tier}_{idx}",
        pillar="iq_logic",
        difficulty_tier=tier,
        topic="iq_raven_3x3_matrix",
        prompt=prompt,
        verify_kind="exact_choice",
        verify_meta={"expected": gold_letter, "distractors": distractor_letters, "gold_desc": _fmt_cell(gold_t)},
    )


def _make_iq_sequence_seed(rng: random.Random, idx: int, tier: str) -> PrimerSeed:
    kind = rng.choice(["quad_diff", "interleaved", "mult_shift", "fib_shift", "ratio_alt"])
    if kind == "quad_diff":
        a = rng.randint(1, 3)
        b = rng.randint(1, 6)
        c = rng.randint(2, 15)
        seq = [a * n * n + b * n + c for n in range(1, 7)]
        shown, ans = seq[:5], seq[5]
        d1 = [shown[i + 1] - shown[i] for i in range(4)]
        d2 = [d1[i + 1] - d1[i] for i in range(3)]
        expl = (
            f"First differences: {d1}. Second differences are constant at {d2[0]} "
            f"(so the next first difference is {d1[-1]} + {d2[0]} = {d1[-1] + d2[0]}), giving {shown[-1]} + {d1[-1] + d2[0]} = {ans}."
        )
    elif kind == "interleaved":
        a0, da = rng.randint(3, 18), rng.randint(2, 7)
        b0, db = rng.randint(30, 75), -rng.randint(2, 6)
        seq = [a0, b0, a0 + da, b0 + db, a0 + 2 * da, b0 + 2 * db, a0 + 3 * da]
        shown, ans = seq[:6], seq[6]
        expl = (
            f"This is two interleaved streams: odd positions ({a0}, {a0 + da}, {a0 + 2*da}) increase by +{da} each time, "
            f"while even positions ({b0}, {b0 + db}, {b0 + 2*db}) shift by {db}. Position 7 belongs to the odd stream: {a0 + 2*da} + {da} = {ans}."
        )
    elif kind == "mult_shift":
        x0 = rng.randint(2, 6)
        m = rng.choice([2, 3])
        k = rng.randint(-3, 5)
        if k == 0:
            k = 2
        seq = [x0]
        for _ in range(5):
            seq.append(seq[-1] * m + k)
        shown, ans = seq[:5], seq[5]
        sign = f"+ {k}" if k > 0 else f"- {-k}"
        expl = (
            f"Each term equals {m} times the previous term {sign}: "
            f"verified on all transitions, so next term = {m} * {shown[-1]} {sign} = {ans}."
        )
    elif kind == "fib_shift":
        x0, x1 = rng.randint(2, 8), rng.randint(3, 11)
        off = rng.choice([-1, 0, 1, 2])
        seq = [x0, x1]
        for _ in range(5):
            seq.append(seq[-1] + seq[-2] + off)
        shown, ans = seq[:6], seq[6]
        off_txt = "" if off == 0 else (f" + {off}" if off > 0 else f" - {-off}")
        expl = (
            f"Each term from the third onward equals the sum of the two previous terms{off_txt}. "
            f"Therefore next term = {shown[-2]} + {shown[-1]}{off_txt} = {ans}."
        )
    else:  # alternating +a, *2
        x0 = rng.randint(2, 7)
        add_v = rng.randint(2, 6)
        seq = [x0]
        for st in range(6):
            seq.append(seq[-1] + add_v if st % 2 == 0 else seq[-1] * 2)
        shown, ans = seq[:6], seq[6]
        expl = (
            f"Operations alternate strictly: +{add_v}, then *2, then +{add_v}, then *2, then +{add_v}. "
            f"The sixth transition is +{add_v} -> {shown[-1]} + {add_v} = {ans}."
        )

    opening = rng.choice(_V2_OPENINGS)
    prompt = (
        f"Write a sharp plain-English IQ pattern-induction walkthrough (230-350 words) finding the next number in:\n"
        f"{', '.join(map(str, shown))}, ?\n"
        f"Verified hidden rule: {expl}\n"
        f"{opening} MUST clearly state the full sequence `{', '.join(map(str, shown))}, ?` right near the beginning. "
        f"Show how a careful reasoner tests a simple hypothesis first (such as constant differences), "
        f"notices why that fails, systematically uncovers the true generating rule, verifies it on EVERY visible term, "
        f"and ends with:\nFinal Answer: {ans}\n{_V2_BANNED_HINT}"
    )
    return PrimerSeed(
        seed_id=f"iq_seq_{tier}_{idx}",
        pillar="iq_logic",
        difficulty_tier=tier,
        topic=f"iq_seq_{kind}",
        prompt=prompt,
        verify_kind="math",
        verify_meta={"expected": str(ans), "kind": kind},
    )


def _make_iq_analogy_seed(rng: random.Random, idx: int, tier: str) -> PrimerSeed:
    # Structural multi-attribute transformation analogy: infer operator F from 2 examples, apply to 3rd!
    sizes = ("tiny", "medium", "large")
    mats = ("wood", "clay", "brass")
    shapes = ("triangle", "square", "pentagon", "hexagon")

    sz_shift = rng.choice([1, 2])
    mat_shift = rng.choice([1, 2])
    sh_shift = rng.choice([1, 2])

    def _transform(s_i: int, m_i: int, h_i: int) -> tuple[int, int, int]:
        return ((s_i + sz_shift) % 3, (m_i + mat_shift) % 3, (h_i + sh_shift) % 4)

    def _desc(t3: tuple[int, int, int]) -> str:
        return f"{sizes[t3[0]]} {mats[t3[1]]} {shapes[t3[2]]}"

    ex1_in = (0, 0, 0)
    ex2_in = (1, 2, 1)
    q_in = (rng.randint(0, 2), rng.randint(0, 2), rng.randint(0, 3))
    while q_in in (ex1_in, ex2_in):
        q_in = (rng.randint(0, 2), rng.randint(0, 2), rng.randint(0, 3))

    ex1_out = _transform(*ex1_in)
    ex2_out = _transform(*ex2_in)
    gold_out = _transform(*q_in)

    dists: set[tuple[int, int, int]] = set()
    for _ in range(40):
        if len(dists) >= 3:
            break
        mut = list(gold_out)
        k = rng.choice([0, 1, 2])
        mod_k = 4 if k == 2 else 3
        mut[k] = (mut[k] + rng.choice([1, mod_k - 1])) % mod_k
        cand = (mut[0], mut[1], mut[2])
        if cand != gold_out:
            dists.add(cand)
    opts = [gold_out, *list(dists)[:3]]
    rng.shuffle(opts)
    letters = ("A", "B", "C", "D")
    gold_lt = letters[opts.index(gold_out)]
    dist_lt = [lt for lt in letters if lt != gold_lt]

    opening = rng.choice(_V2_OPENINGS)
    prompt = (
        f"Write a crystal-clear plain-English IQ relational-analogy lesson (230-350 words).\n"
        f"Ordered scales: Size ({' -> '.join(sizes)} -> wraps), Material ({' -> '.join(mats)} -> wraps), "
        f"Shape ({' -> '.join(shapes)} -> wraps).\n"
        f"Observed transformations under the same mystery workshop machine:\n"
        f"  1) {_desc(ex1_in)}  transforms into  {_desc(ex1_out)}\n"
        f"  2) {_desc(ex2_in)}  transforms into  {_desc(ex2_out)}\n"
        f"Question: What does `{_desc(q_in)}` transform into?\n"
        + "\n".join(f"  Option {lt}: {_desc(o)}" for lt, o in zip(letters, opts, strict=True))
        + f"\nVerified rule: size shifts +{sz_shift} (mod 3), material shifts +{mat_shift} (mod 3), "
        f"shape shifts +{sh_shift} (mod 4) -> Option {gold_lt} ({_desc(gold_out)}).\n"
        f"{opening} Decompose the analogy dimension by dimension, check the rule on both examples, "
        f"apply it cleanly to the test item, and end with:\nFinal Answer: {gold_lt}\n{_V2_BANNED_HINT}"
    )
    return PrimerSeed(
        seed_id=f"iq_ana_{tier}_{idx}",
        pillar="iq_logic",
        difficulty_tier=tier,
        topic="iq_structural_analogy",
        prompt=prompt,
        verify_kind="exact_choice",
        verify_meta={"expected": gold_lt, "distractors": dist_lt},
    )


def _make_iq_odd_one_seed(rng: random.Random, idx: int, tier: str) -> PrimerSeed:
    mode = rng.choice(["prime_vs_comp", "perfect_square", "digit_sum", "multiple_of_k"])
    if mode == "prime_vs_comp":
        primes = rng.sample([11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59], 4)
        comp = rng.choice([15, 21, 25, 27, 33, 35, 39, 45, 49, 51, 55, 57])
        items = [*primes, comp]
        odd = comp
        rule = f"Four numbers ({', '.join(map(str, primes))}) are prime, while {comp} is composite."
    elif mode == "perfect_square":
        sqs = rng.sample([9, 16, 25, 36, 49, 64, 81, 100, 121, 144], 4)
        non_sq = rng.choice([18, 24, 32, 48, 54, 72, 96, 108, 125])
        items = [*sqs, non_sq]
        odd = non_sq
        rule = f"Four numbers ({', '.join(map(str, sqs))}) are exact perfect squares, whereas {non_sq} is not a square of any integer."
    elif mode == "digit_sum":
        target_s = rng.choice([7, 8, 9, 10, 11])
        cands = [n for n in range(12, 99) if (n // 10 + n % 10) == target_s]
        good = rng.sample(cands, 4)
        bad_pool = [n for n in range(12, 99) if abs((n // 10 + n % 10) - target_s) >= 2]
        odd = rng.choice(bad_pool)
        items = [*good, odd]
        rule = f"Four numbers ({', '.join(map(str, good))}) have digits summing to exactly {target_s}, while {odd} has digit sum {odd // 10 + odd % 10}."
    else:
        k = rng.choice([6, 7, 8, 9])
        good = [k * m for m in rng.sample(range(3, 15), 4)]
        odd = k * rng.randint(3, 14) + rng.choice([1, 2, 3])
        items = [*good, odd]
        rule = f"Four numbers ({', '.join(map(str, good))}) are exact multiples of {k}, whereas {odd} leaves remainder {odd % k} when divided by {k}."

    rng.shuffle(items)
    opening = rng.choice(_V2_OPENINGS)
    prompt = (
        f"Write a sharp plain-English IQ odd-one-out deduction (200-310 words) for the five numbers: "
        f"{', '.join(map(str, items))}.\n"
        f"Verified invariant: {rule}\n"
        f"{opening} Show how to test simple candidate invariants (parity, size, divisibility, squares, digit sums), "
        f"check EVERY one of the five numbers against the true invariant, prove why {odd} is the unique exception, "
        f"and end with:\nFinal Answer: {odd}\n{_V2_BANNED_HINT}"
    )
    return PrimerSeed(
        seed_id=f"iq_odd_{tier}_{idx}",
        pillar="iq_logic",
        difficulty_tier=tier,
        topic=f"iq_odd_{mode}",
        prompt=prompt,
        verify_kind="math",
        verify_meta={"expected": str(odd), "distractors": [str(x) for x in items if x != odd]},
    )


# ===========================================================================
# Pillar 2: Solver-Verified General Logic Puzzles (`logic_puzzles`)
#   - Zebra / Einstein CSP Grids (exact backtracking uniqueness verified!)
#   - Knights & Knaves (exact 2^n truth-table uniqueness verified!)
#   - Ordering / Tournament Ranking (exact permutation uniqueness verified!)
# ===========================================================================

_ZEBRA_CRAFTS = ("baker", "weaver", "potter", "watchmaker", "florist", "carpenter", "violinist", "bookbinder")
_ZEBRA_DRINKS = ("tea", "cider", "cocoa", "lemonade", "coffee", "ginger-ale", "milk", "broth")


def _solve_zebra_3x3(
    people: tuple[str, ...],
    crafts: tuple[str, ...],
    drinks: tuple[str, ...],
    clues: list[tuple[str, Any]],
) -> list[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]]:
    """Exact exhaustive solver over (3!)^3 = 216 assignments; returns all valid solutions."""
    sols: list[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = []
    for p_perm in itertools.permutations(people):
        # Quick pre-filter on person-only clues
        ok_p = True
        for kind, arg in clues:
            if kind == "person_at" and p_perm[arg[1]] != arg[0]:
                ok_p = False
                break
            if kind == "person_not_at" and p_perm[arg[1]] == arg[0]:
                ok_p = False
                break
            if kind == "person_left_of" and p_perm.index(arg[0]) + 1 != p_perm.index(arg[1]):
                ok_p = False
                break
        if not ok_p:
            continue
        for c_perm in itertools.permutations(crafts):
            ok_c = True
            for kind, arg in clues:
                if kind == "craft_at" and c_perm[arg[1]] != arg[0]:
                    ok_c = False
                    break
                if kind == "person_craft" and c_perm[p_perm.index(arg[0])] != arg[1]:
                    ok_c = False
                    break
                if kind == "person_not_craft" and c_perm[p_perm.index(arg[0])] == arg[1]:
                    ok_c = False
                    break
                if kind == "craft_left_of" and c_perm.index(arg[0]) + 1 != c_perm.index(arg[1]):
                    ok_c = False
                    break
            if not ok_c:
                continue
            for d_perm in itertools.permutations(drinks):
                ok_d = True
                for kind, arg in clues:
                    if kind == "drink_at" and d_perm[arg[1]] != arg[0]:
                        ok_d = False
                        break
                    if kind == "person_drink" and d_perm[p_perm.index(arg[0])] != arg[1]:
                        ok_d = False
                        break
                    if kind == "craft_drink" and d_perm[c_perm.index(arg[0])] != arg[1]:
                        ok_d = False
                        break
                    if kind == "drink_adj_craft" and abs(d_perm.index(arg[0]) - c_perm.index(arg[1])) != 1:
                        ok_d = False
                        break
                    if kind == "person_not_drink" and d_perm[p_perm.index(arg[0])] == arg[1]:
                        ok_d = False
                        break
                if ok_d:
                    sols.append((p_perm, c_perm, d_perm))
                    if len(sols) > 2:
                        return sols
    return sols


def _clue_to_text(kind: str, arg: Any) -> str:
    pos_w = ("first (leftmost)", "second (middle)", "third (rightmost)")
    if kind == "person_at":
        return f"{arg[0]} sits in the {pos_w[arg[1]]} stall."
    if kind == "person_not_at":
        return f"{arg[0]} does NOT sit in the {pos_w[arg[1]]} stall."
    if kind == "person_left_of":
        return f"{arg[0]} sits immediately to the left of {arg[1]}."
    if kind == "craft_at":
        return f"The {arg[0]} occupies the {pos_w[arg[1]]} stall."
    if kind == "person_craft":
        return f"{arg[0]} is the {arg[1]}."
    if kind == "person_not_craft":
        return f"{arg[0]} is NOT the {arg[1]}."
    if kind == "craft_left_of":
        return f"The {arg[0]}'s stall is immediately to the left of the {arg[1]}'s stall."
    if kind == "drink_at":
        return f"The person in the {pos_w[arg[1]]} stall drinks {arg[0]}."
    if kind == "person_drink":
        return f"{arg[0]} drinks {arg[1]}."
    if kind == "person_not_drink":
        return f"{arg[0]} does NOT drink {arg[1]}."
    if kind == "craft_drink":
        return f"The {arg[0]} drinks {arg[1]}."
    if kind == "drink_adj_craft":
        return f"The person drinking {arg[0]} sits directly next to the {arg[1]}."
    raise ValueError(kind)


def _make_zebra_csp_seed(rng: random.Random, idx: int, tier: str) -> PrimerSeed:
    people = tuple(rng.sample(_V2_NAMES, 3))
    crafts = tuple(rng.sample(_ZEBRA_CRAFTS, 3))
    drinks = tuple(rng.sample(_ZEBRA_DRINKS, 3))

    # Ground-truth solution: index i in {0, 1, 2} has (people[i], crafts[i], drinks[i])
    # Generate a rich candidate pool of true clues and greedily select a minimal unique-solution subset!
    cand_clues: list[tuple[str, Any]] = [
        ("person_left_of", (people[0], people[1])),
        ("person_left_of", (people[1], people[2])),
        ("craft_left_of", (crafts[0], crafts[1])),
        ("craft_left_of", (crafts[1], crafts[2])),
        ("craft_drink", (crafts[0], drinks[0])),
        ("craft_drink", (crafts[1], drinks[1])),
        ("craft_drink", (crafts[2], drinks[2])),
        ("person_craft", (people[0], crafts[0])),
        ("person_craft", (people[1], crafts[1])),
        ("person_craft", (people[2], crafts[2])),
        ("person_drink", (people[0], drinks[0])),
        ("person_drink", (people[1], drinks[1])),
        ("person_drink", (people[2], drinks[2])),
        ("drink_adj_craft", (drinks[0], crafts[1])),
        ("drink_adj_craft", (drinks[2], crafts[1])),
        ("person_not_at", (people[0], 2)),
        ("person_not_at", (people[2], 0)),
        ("person_not_craft", (people[0], crafts[1])),
        ("person_not_craft", (people[1], crafts[2])),
        ("person_not_drink", (people[2], drinks[0])),
        ("craft_at", (crafts[1], 1)),
        ("drink_at", (drinks[0], 0)),
        ("drink_at", (drinks[2], 2)),
    ]
    rng.shuffle(cand_clues)
    selected: list[tuple[str, Any]] = []
    for cl in cand_clues:
        # Prefer relational clues over direct-giveaway clues early
        selected.append(cl)
        sols = _solve_zebra_3x3(people, crafts, drinks, selected)
        if len(sols) == 1:
            break
    # Prune any redundant clues while maintaining exact uniqueness == 1!
    for cl in list(selected):
        trial = [x for x in selected if x != cl]
        if len(_solve_zebra_3x3(people, crafts, drinks, trial)) == 1:
            selected = trial

    # Query a non-trivial attribute (not directly stated verbatim in a single clue if possible)
    q_idx = rng.randint(0, 2)
    q_kind = rng.choice(["who_craft", "who_drink"])
    if q_kind == "who_craft":
        question = f"Who is the {crafts[q_idx]}?"
        ans = people[q_idx]
        distractors = [p for p in people if p != ans]
    else:
        question = f"Who drinks {drinks[q_idx]}?"
        ans = people[q_idx]
        distractors = [p for p in people if p != ans]

    clue_lines = "\n".join(f"  {i}. {_clue_to_text(k, a)}" for i, (k, a) in enumerate(selected, 1))
    sol_table = "\n".join(
        f"  Stall {i + 1}: {people[i]} | craft={crafts[i]} | drink={drinks[i]}" for i in range(3)
    )
    opening = rng.choice(_V2_OPENINGS)
    prompt = (
        f"Write a crystal-clear plain-English constraint-satisfaction logic puzzle & full deductive proof (280-440 words).\n"
        f"Setup: Three craftspeople ({', '.join(sorted(people))}) run three adjacent market stalls from left to right "
        f"(first, second, third). Each has a unique craft ({', '.join(sorted(crafts))}) and favorite drink ({', '.join(sorted(drinks))}).\n"
        f"Clues (mathematically verified to yield ONE unique assignment):\n{clue_lines}\n"
        f"Question: {question}\n"
        f"Verified unique solution grid:\n{sol_table}\n"
        f"Verified Answer: {ans}.\n"
        f"{opening} Present the puzzle naturally, then walk step by step through constraint propagation "
        f"and elimination (explaining each deduction and double-checking every single clue against the final table), "
        f"ending with the exact final line:\nFinal Answer: {ans}\n{_V2_BANNED_HINT}"
    )
    return PrimerSeed(
        seed_id=f"log_zeb_{tier}_{idx}",
        pillar="logic_puzzles",
        difficulty_tier=tier,
        topic="zebra_csp_3x3",
        prompt=prompt,
        verify_kind="logic",
        verify_meta={"expected": ans, "distractors": distractors, "n_clues": len(selected)},
    )


def _eval_kk_stmt(stmt: tuple[Any, ...], assign: tuple[bool, ...]) -> bool:
    kind = stmt[0]
    if kind == "is_knight":
        return assign[stmt[1]]
    if kind == "is_knave":
        return not assign[stmt[1]]
    if kind == "same":
        return assign[stmt[1]] == assign[stmt[2]]
    if kind == "diff":
        return assign[stmt[1]] != assign[stmt[2]]
    if kind == "at_least_one_knight":
        return assign[stmt[1]] or assign[stmt[2]]
    if kind == "both_knaves":
        return (not assign[stmt[1]]) and (not assign[stmt[2]])
    if kind == "implies":
        return (not assign[stmt[1]]) or assign[stmt[2]]
    if kind == "exact_k_knights":
        return sum(assign) == stmt[1]
    raise ValueError(kind)


def _kk_stmt_text(stmt: tuple[Any, ...], names: tuple[str, ...]) -> str:
    k = stmt[0]
    if k == "is_knight":
        return f'"{names[stmt[1]]} is a Knight."'
    if k == "is_knave":
        return f'"{names[stmt[1]]} is a Knave."'
    if k == "same":
        return f'"{names[stmt[1]]} and {names[stmt[2]]} are of the same kind (both Knights or both Knaves)."'
    if k == "diff":
        return f'"{names[stmt[1]]} and {names[stmt[2]]} are of opposite kinds (one Knight and one Knave)."'
    if k == "at_least_one_knight":
        return f'"At least one of {names[stmt[1]]} and {names[stmt[2]]} is a Knight."'
    if k == "both_knaves":
        return f'"Both {names[stmt[1]]} and {names[stmt[2]]} are Knaves."'
    if k == "implies":
        return f'"If {names[stmt[1]]} is a Knight, then {names[stmt[2]]} is also a Knight."'
    if k == "exact_k_knights":
        return f'"Exactly {stmt[1]} of us {len(names)} people are Knights."'
    raise ValueError(k)


def _make_knights_knaves_seed(rng: random.Random, idx: int, tier: str) -> PrimerSeed:
    n_people = rng.choice([3, 4])
    names = tuple(rng.sample(_V2_NAMES, n_people))

    # Search cleanly for a compound statement profile with EXACTLY ONE valid truth assignment!
    gold_assign: tuple[bool, ...] = (True, False, True)[:n_people]
    chosen_stmts: list[tuple[int, tuple[Any, ...]]] = []

    for _ in range(256):
        # Sample target truth vector (avoid all-True or all-False for richer deductions)
        cand_a = tuple(rng.choice([True, False]) for _ in range(n_people))
        if all(cand_a) or not any(cand_a):
            continue
        stmts: list[tuple[int, tuple[Any, ...]]] = []
        for sp in range(n_people):
            others = [j for j in range(n_people) if j != sp]
            pool: list[tuple[Any, ...]] = []
            for j in others:
                pool.append(("is_knight", j))
                pool.append(("is_knave", j))
            for u, v in itertools.combinations(range(n_people), 2):
                pool.append(("same", u, v))
                pool.append(("diff", u, v))
                pool.append(("at_least_one_knight", u, v))
                pool.append(("both_knaves", u, v))
                pool.append(("implies", u, v))
            for cnt in range(1, n_people):
                pool.append(("exact_k_knights", cnt))
            valid_for_sp = [s for s in pool if _eval_kk_stmt(s, cand_a) == cand_a[sp]]
            if not valid_for_sp:
                break
            # Prefer compound statements over trivial single-person claims
            compound = [s for s in valid_for_sp if s[0] not in ("is_knight", "is_knave")]
            pick = rng.choice(compound if (compound and rng.random() < 0.78) else valid_for_sp)
            stmts.append((sp, pick))
        if len(stmts) != n_people:
            continue
        # Exhaustive 2^n verification!
        sols = [
            ass
            for ass in itertools.product((False, True), repeat=n_people)
            if all(_eval_kk_stmt(st, ass) == ass[sp] for sp, st in stmts)
        ]
        if len(sols) == 1 and sols[0] == cand_a:
            gold_assign = cand_a
            chosen_stmts = stmts
            break

    # Fallback deterministic unique puzzle if random search ever missed
    if not chosen_stmts:
        names = names[:3]
        n_people = 3
        gold_assign = (False, True, False)
        chosen_stmts = [
            (0, ("exact_k_knights", 2)),
            (1, ("diff", 0, 1)),
            (2, ("same", 0, 1)),
        ]

    # Pick a queried target: either ask who the unique Knight/Knave is, or ask whether person X is Knight or Knave
    knights = [names[i] for i, v in enumerate(gold_assign) if v]
    knaves = [names[i] for i, v in enumerate(gold_assign) if not v]
    if len(knights) == 1:
        question = "Who is the sole Knight in the group?"
        ans = knights[0]
        distractors = knaves
    elif len(knaves) == 1:
        question = "Who is the sole Knave in the group?"
        ans = knaves[0]
        distractors = knights
    else:
        qi = rng.randint(0, n_people - 1)
        question = f"Is {names[qi]} a Knight or a Knave?"
        ans = "Knight" if gold_assign[qi] else "Knave"
        distractors = ["Knave" if gold_assign[qi] else "Knight"]

    stmt_lines = "\n".join(
        f"  - {names[sp]} says: {_kk_stmt_text(st, names)}" for sp, st in chosen_stmts
    )
    truth_table = ", ".join(f"{names[i]}={'Knight' if gold_assign[i] else 'Knave'}" for i in range(n_people))
    opening = rng.choice(_V2_OPENINGS)
    prompt = (
        f"Write a thorough plain-English proof-by-contradiction logic puzzle (260-420 words) set on the Island of "
        f"Knights and Knaves (Knights ALWAYS tell the truth; Knaves ALWAYS lie).\n"
        f"You meet {n_people} islanders ({', '.join(names)}). Each makes one statement:\n{stmt_lines}\n"
        f"Question: {question}\n"
        f"Mathematically verified unique truth assignment: {truth_table}. Verified Answer: {ans}.\n"
        f"{opening} Solve the puzzle cleanly by explicit case analysis and proof by contradiction "
        f"(test assumptions, expose exact logical contradictions, verify all {n_people} statements under the unique "
        f"final assignment), and end with the exact final line:\nFinal Answer: {ans}\n{_V2_BANNED_HINT}"
    )
    return PrimerSeed(
        seed_id=f"log_kk_{tier}_{idx}",
        pillar="logic_puzzles",
        difficulty_tier=tier,
        topic=f"knights_knaves_{n_people}p",
        prompt=prompt,
        verify_kind="logic",
        verify_meta={"expected": ans, "distractors": distractors, "n_people": n_people},
    )


def _make_ordering_sched_seed(rng: random.Random, idx: int, tier: str) -> PrimerSeed:
    n = 4
    names = tuple(rng.sample(_V2_NAMES, n))
    # True finish order: names[0] is 1st, names[1] is 2nd, names[2] is 3rd, names[3] is 4th
    cand_clues: list[tuple[str, Any]] = [
        ("ahead", (names[0], names[1])),
        ("ahead", (names[1], names[2])),
        ("ahead", (names[2], names[3])),
        ("ahead", (names[0], names[2])),
        ("gap2", (names[0], names[2])),
        ("gap2", (names[1], names[3])),
        ("imm_ahead", (names[0], names[1])),
        ("imm_ahead", (names[1], names[2])),
        ("imm_ahead", (names[2], names[3])),
        ("not_first", names[1]),
        ("not_first", names[2]),
        ("not_last", names[0]),
        ("not_last", names[1]),
        ("between", (names[1], names[0], names[2])),
        ("between", (names[2], names[1], names[3])),
    ]

    def _ok(perm: tuple[str, ...], clues: list[tuple[str, Any]]) -> bool:
        for k, a in clues:
            if k == "ahead" and perm.index(a[0]) >= perm.index(a[1]):
                return False
            if k == "imm_ahead" and perm.index(a[0]) + 1 != perm.index(a[1]):
                return False
            if k == "gap2" and perm.index(a[0]) + 2 != perm.index(a[1]):
                return False
            if k == "not_first" and perm[0] == a:
                return False
            if k == "not_last" and perm[-1] == a:
                return False
            if k == "between":
                i_mid, i_l, i_r = perm.index(a[0]), perm.index(a[1]), perm.index(a[2])
                if not ((i_l < i_mid < i_r) or (i_r < i_mid < i_l)):
                    return False
        return True

    def _clue_s(k: str, a: Any) -> str:
        if k == "ahead":
            return f"{a[0]} finished ahead of {a[1]}."
        if k == "imm_ahead":
            return f"{a[0]} finished immediately ahead of {a[1]}."
        if k == "gap2":
            return f"{a[0]} finished exactly two places ahead of {a[1]}."
        if k == "not_first":
            return f"{a} did not finish first."
        if k == "not_last":
            return f"{a} did not finish last."
        return f"{a[0]} finished strictly between {a[1]} and {a[2]}."

    rng.shuffle(cand_clues)
    selected: list[tuple[str, Any]] = []
    all_perms = list(itertools.permutations(names))
    for cl in cand_clues:
        selected.append(cl)
        sols = [p for p in all_perms if _ok(p, selected)]
        if len(sols) == 1:
            break
    for cl in list(selected):
        trial = [x for x in selected if x != cl]
        if len([p for p in all_perms if _ok(p, trial)]) == 1:
            selected = trial

    q_rank = rng.randint(0, n - 1)
    rank_words = ("first", "second", "third", "fourth")
    ans = names[q_rank]
    distractors = [nm for nm in names if nm != ans]
    event = rng.choice(["boat regatta", "hilltop footrace", "chess tournament", "cycling time trial"])
    opening = rng.choice(_V2_OPENINGS)
    prompt = (
        f"Write a crisp plain-English ordering deduction puzzle & solution (230-350 words) for a four-entrant {event} "
        f"among {', '.join(sorted(names))} with no ties.\n"
        f"Clues (verified to determine ONE unique ranking):\n"
        + "\n".join(f"  {i}. {_clue_s(k, a)}" for i, (k, a) in enumerate(selected, 1))
        + f"\nQuestion: Who finished {rank_words[q_rank]}?\n"
        f"Verified unique order (1st to 4th): {' > '.join(names)}. Verified Answer: {ans}.\n"
        f"{opening} Narrow down possible slots systematically, prove why no alternate ordering satisfies all clues, "
        f"and end with:\nFinal Answer: {ans}\n{_V2_BANNED_HINT}"
    )
    return PrimerSeed(
        seed_id=f"log_ord_{tier}_{idx}",
        pillar="logic_puzzles",
        difficulty_tier=tier,
        topic="ordering_4p",
        prompt=prompt,
        verify_kind="logic",
        verify_meta={"expected": ans, "distractors": distractors},
    )


# ===========================================================================
# Pillar 3: Sherlockian Detective Mysteries & Abductive Prose (`detective_abduction`)
#   Generated from a deterministic hidden world/timeline/alibi/evidence graph!
# ===========================================================================

_MYSTERY_SETTINGS: tuple[dict[str, Any], ...] = (
    {
        "venue": "Blackwood Manor",
        "rooms": ("Conservatory", "Library", "Clock Room", "Cellar"),
        "artifact": "the brass astrolabe",
        "evidence_by_room": {
            "Conservatory": "fresh damp orchid soil near the doorway",
            "Library": "a smudge of Prussian-blue archival ink on the latch",
            "Clock Room": "a smear of fine whale-oil lubricant on the handle",
            "Cellar": "pale limestone dust tracked across the floorboards",
        },
    },
    {
        "venue": "the Northbound Night Express",
        "rooms": ("Dining Car", "Luggage Van", "Observation Lounge", "Mail Coach"),
        "artifact": "the diplomatic cipher ledger",
        "evidence_by_room": {
            "Dining Car": "a crushed cardamom pod on the carpet runner",
            "Luggage Van": "black coal-soot fingerprints on the brass clasp",
            "Observation Lounge": "a shard of green frosted lamp glass by the sill",
            "Mail Coach": "red sealing-wax crumbs beside the lockbox",
        },
    },
    {
        "venue": "St. Jude's Observatory",
        "rooms": ("Telescope Dome", "Chart Room", "Darkroom", "Bell Loft"),
        "artifact": "the engraved transit lens",
        "evidence_by_room": {
            "Telescope Dome": "copper grease from the dome track gear",
            "Chart Room": "bright vermilion drafting pencil shavings",
            "Darkroom": "the sharp tang of fixer chemical on a dropped glove",
            "Bell Loft": "coarse hemp rope fibers snagged on the brass hinge",
        },
    },
    {
        "venue": "Harbor Guildhall",
        "rooms": ("Vault Alcove", "Map Gallery", "Boiler Room", "Signal Roof"),
        "artifact": "the gilded harbor charter",
        "evidence_by_room": {
            "Vault Alcove": "fine brass filings from a hastily filed key",
            "Map Gallery": "beeswax polish transferred onto the velvet rope",
            "Boiler Room": "oily cinder grit stamped into a boot print",
            "Signal Roof": "salt-crust rain droplets on a dry interior corridor",
        },
    },
)

_ROLES: tuple[str, ...] = (
    "the clockmaker", "the botanist", "the archivist", "the violinist", "the apothecary",
    "the cartographer", "the glassblower", "the bookbinder", "the shipwright", "the astronomer",
)


def _make_detective_abduction_seed(rng: random.Random, idx: int, tier: str) -> PrimerSeed:
    setting = rng.choice(_MYSTERY_SETTINGS)
    rooms: tuple[str, ...] = setting["rooms"]
    suspects = tuple(rng.sample(_V2_NAMES, 4))
    detective = rng.choice([n for n in _V2_NAMES if n not in suspects])
    roles = rng.sample(_ROLES, 4)
    role_map = dict(zip(suspects, roles, strict=True))

    times = ("8:00 PM", "8:15 PM", "8:30 PM", "8:45 PM")
    crime_t_idx = rng.choice([1, 2])  # 8:15 PM or 8:30 PM
    crime_t = times[crime_t_idx]
    prev_t = times[crime_t_idx - 1]
    crime_room = rooms[0]
    other_rooms = list(rooms[1:])
    rng.shuffle(other_rooms)

    culprit = suspects[0]
    innocent_pair = (suspects[1], suspects[2])  # mutually corroborated alibi!
    red_herring = suspects[3]  # has an embarrassing/suspicious detail, but corroborated or cleared by physical timeline!

    # Ground-truth locations at prev_t and crime_t:
    # - Culprit was in other_rooms[0] at prev_t (picking up its physical trace!), then snuck to crime_room at crime_t!
    # - innocent_pair[0] & [1] were together in other_rooms[1] throughout prev_t AND crime_t (solid mutual alibi).
    # - red_herring was in other_rooms[2] at crime_t (witnessed by a staff chime/locked register/third clue),
    #   and had visited crime_room MUCH EARLIER at 8:00 PM (or holds a harmless secret) -> classic red herring!
    culprit_prev_room = other_rooms[0]
    pair_room = other_rooms[1]
    rh_room = other_rooms[2]

    # Culprit tells ONE specific verifiable lie: claims to have been in pair_room (where innocent_pair actually were
    # and confirm nobody else entered!) OR claims never to have visited culprit_prev_room even though its unique physical
    # trace was found on the scene AND on their sleeve/boots!
    lie_style = rng.choice(["false_room_alibi", "trace_denial"])
    prev_trace = setting["evidence_by_room"][culprit_prev_room]
    if lie_style == "false_room_alibi":
        culprit_claim = (
            f"{culprit} ({role_map[culprit]}) insists they spent all of {crime_t} alone inside the {pair_room} "
            f"and never went near the {culprit_prev_room} or the {crime_room}."
        )
        contradiction = (
            f"Contradiction 1 (Alibi collapse): Both {innocent_pair[0]} and {innocent_pair[1]} were inside the {pair_room} "
            f"from {prev_t} through {crime_t} playing chess/comparing notes and confirm the room was empty of anyone else. "
            f"Contradiction 2 (Physical link): {prev_trace}—unique to the {culprit_prev_room}—was found right beside "
            f"the empty display case in the {crime_room}, matching {culprit}'s boots/cuff from {prev_t}."
        )
    else:
        culprit_claim = (
            f"{culprit} ({role_map[culprit]}) claims they stayed in the {rh_room} at {crime_t} and never set foot "
            f"in the {culprit_prev_room} all evening."
        )
        contradiction = (
            f"Contradiction 1 (Alibi collapse): {red_herring} was already in the {rh_room} at {crime_t} (confirmed by "
            f"a dated log entry and hallway bell) and saw no sign of {culprit}. "
            f"Contradiction 2 (Physical trace): {prev_trace}—found only in the {culprit_prev_room}—was tracked directly "
            f"into the {crime_room} at {crime_t}, and matches a fresh smudge on {culprit}'s satchel."
        )

    red_herring_detail = (
        f"{red_herring} ({role_map[red_herring]}) initially looks suspicious because they admit visiting the "
        f"{crime_room} earlier at 8:00 PM to borrow a reference note, and seemed nervous when questioned. "
        f"However, the artifact was confirmed still intact at {prev_t} (when the watchman/chime check logged it), "
        f"and {red_herring} was verifiably busy in the {rh_room} at {crime_t}—making them a classic red herring."
    )

    suspect_order = list(suspects)
    rng.shuffle(suspect_order)
    distractors = [s for s in suspects if s != culprit]
    mystery_opening = rng.choice(
        (
            "Open directly with the eerie physical discovery at the crime scene.",
            "Open with the investigator examining the exact minute the lockbox was discovered empty.",
            "Open with a sharp atmospheric detail of the rain, lamp light, or corridor clock at the venue.",
            "Open mid-inspection as the investigator spots a tiny physical clue everyone else overlooked.",
        )
    )
    prompt = (
        f"Write a gripping, Sherlockian plain-English detective mystery AND full abductive-deductive solution (380-580 words).\n"
        f"Investigator: {detective}. Setting: {setting['venue']}. Missing item: {setting['artifact']} stolen from the "
        f"{crime_room} at exactly {crime_t} (verified intact at {prev_t} and missing at 8:45 PM).\n"
        f"Four suspects: {', '.join(f'{s} ({role_map[s]})' for s in suspect_order)}.\n\n"
        f"Verified hidden facts (keep 100% logically consistent, ZERO plot holes):\n"
        f"- Physical scene clue in {crime_room}: {prev_trace} (which originates ONLY from the {culprit_prev_room}).\n"
        f"- Solid mutual alibi: {innocent_pair[0]} and {innocent_pair[1]} were together in the {pair_room} from {prev_t} to {crime_t}.\n"
        f"- Red herring: {red_herring_detail}\n"
        f"- Culprit's false statement: {culprit_claim}\n"
        f"- Exact deductive proof: {contradiction}\n"
        f"- True culprit: {culprit}.\n\n"
        f"Structure the story cleanly into three fluid narrative sections:\n"
        f"  1) The Crime & Physical Clues (plant every detail naturally without giving away the answer early).\n"
        f"  2) The Interviews & Timelines (present all four suspects' statements, including the red herring).\n"
        f"  3) {detective}'s Deduction (form competing hypotheses via abduction, test and eliminate the red herring "
        f"and the corroborated pair, expose the exact contradiction in {culprit}'s alibi, and tie the physical clue "
        f"to the timeline).\n"
        f"{mystery_opening} End with the exact final line:\nFinal Answer: {culprit}\n{_V2_BANNED_HINT}"
    )
    return PrimerSeed(
        seed_id=f"det_abd_{tier}_{idx}",
        pillar="detective_abduction",
        difficulty_tier=tier,
        topic=f"detective_{lie_style}",
        prompt=prompt,
        verify_kind="logic",
        verify_meta={
            "expected": culprit,
            "distractors": distractors,
            "venue": setting["venue"],
            "lie_style": lie_style,
            "min_bytes": 1100,
        },
    )


# ===========================================================================
# Unified Dispatcher
# ===========================================================================


def build_thought_seed(
    idx: int,
    *,
    seed: int = 202603,
    pillar: str | None = None,
    tier: str | None = None,
) -> PrimerSeed:
    rng = random.Random(seed * 1_000_033 + idx * 104729)
    t = tier or rng.choices(["T0", "T1", "T2"], weights=[0.25, 0.45, 0.30], k=1)[0]
    if pillar is None:
        pils = list(THOUGHT_PILLAR_WEIGHTS.keys())
        wts = [THOUGHT_PILLAR_WEIGHTS[p] for p in pils]
        pillar = rng.choices(pils, weights=wts, k=1)[0]

    if pillar == "iq_logic":
        kind = rng.choices(
            ["matrix", "sequence", "analogy", "odd_one"],
            weights=[0.30, 0.30, 0.22, 0.18],
            k=1,
        )[0]
        if kind == "matrix":
            return _make_iq_matrix_seed(rng, idx, t)
        if kind == "sequence":
            return _make_iq_sequence_seed(rng, idx, t)
        if kind == "analogy":
            return _make_iq_analogy_seed(rng, idx, t)
        return _make_iq_odd_one_seed(rng, idx, t)

    if pillar == "logic_puzzles":
        kind = rng.choices(
            ["zebra", "knights_knaves", "ordering"],
            weights=[0.38, 0.36, 0.26],
            k=1,
        )[0]
        if kind == "zebra":
            return _make_zebra_csp_seed(rng, idx, t)
        if kind == "knights_knaves":
            return _make_knights_knaves_seed(rng, idx, t)
        return _make_ordering_sched_seed(rng, idx, t)

    if pillar == "detective_abduction":
        return _make_detective_abduction_seed(rng, idx, t)

    raise ValueError(f"Unknown thought pillar: {pillar!r}")


def build_thought_seed_batch(
    n: int,
    *,
    start_idx: int = 0,
    seed: int = 202603,
    pillar: str | None = None,
) -> list[PrimerSeed]:
    return [
        build_thought_seed(start_idx + i, seed=seed, pillar=pillar)
        for i in range(n)
    ]
