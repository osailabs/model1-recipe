"""Six grokkable algorithmic & algebraic circuits rendered as plain-English stories (`T0 -> T1 -> T2`).

Every family has a deterministic instance-level holdout split (`is_grok_holdout`) so 15% of
ground-truth instances NEVER enter training and can be used for strict unseen-instance
grokking evaluation:

1. `grok_mod_arith` — Abelian cyclic & polynomial modular algebra (`add`, `sub`, `mul`,
   `quad_sum: (a^2 + b^2) mod p`, `affine2: (a*b + c) mod p`, `chain2: ((a + b) * c) mod p`).
2. `grok_group_sym` — Non-abelian finite group composition (`D_4` tile symmetries, `S_3` 3-cup
   permutations, `Q_8` quaternion gimbal orientations, `S_4` 4-token shuffles).
3. `grok_dyck_stack` — Balanced hierarchical nesting (`Dyck-k`, k in {2, 3, 4}) for LIFO
   stack-depth and next-close tracking.
4. `grok_fsm_ca` — Sequential state tracking: parity-with-distractors, 4-state finite automata,
   and 1D elementary cellular automata (`Rule 30 / 54 / 90 / 110 / 150`).
5. `grok_graph_bind` — Multi-hop directed reachability with dead-end distractors, counterfactual
   DAG interventions, and sequential variable swaps/transfers.
6. `grok_carry_base` — Multi-stage positional carry propagation & base-b packing/conversion.

Strict anti-leakage hygiene: all names, places, and object vocabularies are disjoint from
`experiments/seed_v0_cpt/train_base_rl.py` (`_OOD_ENTITIES`, `_OOD_VALS`, `_OOD_STRS`, `_OOD_VARS`).
"""

from __future__ import annotations

import hashlib
import random
from typing import Any

from experiments.byte_patch_ncm.primer_gen.mod_arith import int_to_english
from experiments.byte_patch_ncm.primer_gen.seeds import PrimerSeed

GROK_FAMILIES: tuple[str, ...] = (
    "grok_mod_arith",
    "grok_group_sym",
    "grok_dyck_stack",
    "grok_fsm_ca",
    "grok_graph_bind",
    "grok_carry_base",
)

GROK_FAMILY_WEIGHTS: dict[str, float] = {
    "grok_mod_arith": 0.18,
    "grok_group_sym": 0.22,
    "grok_dyck_stack": 0.16,
    "grok_fsm_ca": 0.18,
    "grok_graph_bind": 0.14,
    "grok_carry_base": 0.12,
}

# Everyday names & craft settings strictly disjoint from train_base_rl._OOD_*
_V2_NAMES: tuple[str, ...] = (
    "Maya", "Liam", "Nora", "Owen", "Tessa", "Caleb", "Hana", "Leo", "Clara", "Sam",
    "Priya", "Eli", "Rosa", "Jude", "Mina", "Theo", "Anya", "Ben", "Sora", "Dan",
    "Iris", "Noah", "Zara", "Max", "Elena", "Omar", "Lucy", "Kai", "Vera", "Hugo",
    "Talia", "Jack", "Nadia", "Cole", "Freya", "Gabe", "Yuki", "Paul", "Lina", "Evan",
    "Amina", "Mark", "Cora", "Ryan", "Sonia", "Drew", "Kira", "Luke", "Ada", "Finn",
    "Arthur", "Beatrice", "Cedric", "Daphne", "Edmund", "Fiona", "Gideon", "Harriet",
    "Isaac", "Josephine", "Malcolm", "Naomi", "Oliver", "Penelope", "Quentin", "Rachel",
)

_V2_PLACES: tuple[str, ...] = (
    "a harbor clocktower", "a stone windmill", "a botanical glasshouse", "a hillside observatory",
    "a riverboat dock", "a wooden printshop", "a mountain signal station", "a pottery workshop",
    "a coastal lighthouse", "a railway switchyard", "a bookbinding studio", "an instrument maker's loft",
    "a village bell tower", "a wool weaving mill", "a lantern repair shop", "a canal lockhouse",
    "a carpentry barn", "a mapmaker's gallery", "a brass foundry", "a neighborhood bakery",
)

_V2_OPENINGS: tuple[str, ...] = (
    "Begin directly with a physical action or concrete mechanical detail.",
    "Begin mid-task as the craftsperson checks their work against a sharp deadline.",
    "Begin with a crisp spoken remark between two apprentices testing a rule.",
    "Begin with a small mistake someone almost made before tracing the exact rule.",
    "Begin with an immediate concrete observation about the apparatus on the workbench.",
    "Begin with a direct one-sentence question that frames the puzzle cleanly.",
)

_V2_BANNED_HINT = (
    "Never start with 'Once upon a time', 'In a world', 'Imagine', 'Picture this', "
    "'In today's', 'Let's dive', 'Certainly', 'Sure', or 'Here is'. "
    "Output ONLY the story/lesson itself with zero preamble or meta-commentary."
)

_PRIMES_EXT: tuple[int, ...] = (7, 11, 13, 17, 19, 23, 29)


def is_grok_holdout(family: str, key: str, holdout_pct: int = 15) -> bool:
    """Deterministic instance-level train/val holdout split across all grok families."""
    digest = hashlib.blake2b(f"osai_grok_v2:{family}:{key}".encode(), digest_size=8).digest()
    return (int.from_bytes(digest, "little") % 100) < holdout_pct


def _pick_tier(rng: random.Random, tier: str | None) -> str:
    if tier is not None:
        return tier
    return rng.choices(["T0", "T1", "T2"], weights=[0.42, 0.33, 0.25], k=1)[0]


# ===========================================================================
# Family 1: Expanded Modular Arithmetic (`grok_mod_arith`)
# ===========================================================================

_DIAL_OBJS: tuple[tuple[str, str, str], ...] = (
    ("brass gear", "teeth", "clicks forward"),
    ("tidal wheel", "notches", "notches clockwise"),
    ("observatory ring", "brass pins", "pins clockwise"),
    ("music-box drum", "raised pegs", "pegs ahead"),
    ("lighthouse prism ring", "glass panels", "panels forward"),
    ("weaving-loom wheel", "wooden pegs", "pegs forward"),
    ("signal-tower dial", "painted stops", "stops clockwise"),
    ("bell-tower chime wheel", "bronze hammers", "hammers ahead"),
)


def make_grok_mod_arith_seed(
    rng: random.Random,
    idx: int,
    *,
    tier: str | None = None,
    holdout: bool = False,
) -> PrimerSeed:
    t = _pick_tier(rng, tier)
    ops = ("add", "sub", "mul", "quad_sum", "affine2", "chain2")
    primes = _PRIMES_EXT if t != "T2" else (*_PRIMES_EXT, 97)

    op, p, a, b, c = "add", 13, 4, 9, 3
    for _ in range(128):
        cand_op = rng.choice(ops)
        cand_p = rng.choice(primes)
        if t == "T0" and cand_op in ("mul", "quad_sum", "affine2", "chain2") and cand_p > 17:
            cand_p = rng.choice((7, 11, 13, 17))
        cand_a = rng.randint(1, cand_p - 1)
        cand_b = rng.randint(1, cand_p - 1)
        cand_c = rng.randint(1, cand_p - 1) if cand_op in ("affine2", "chain2") else 0
        key = f"{cand_op}:{cand_p}:{cand_a}:{cand_b}:{cand_c}"
        if is_grok_holdout("grok_mod_arith", key, holdout_pct=15) == holdout:
            op, p, a, b, c = cand_op, cand_p, cand_a, cand_b, cand_c
            break

    if op == "add":
        raw = a + b
        ans = raw % p
        expr = f"({a} + {b}) mod {p}"
        py_expr = f"({a} + {b}) % {p}"
    elif op == "sub":
        raw = a - b
        ans = raw % p
        expr = f"({a} - {b}) mod {p}"
        py_expr = f"({a} - {b}) % {p}"
    elif op == "mul":
        raw = a * b
        ans = raw % p
        expr = f"({a} * {b}) mod {p}"
        py_expr = f"({a} * {b}) % {p}"
    elif op == "quad_sum":
        raw = a * a + b * b
        ans = raw % p
        expr = f"({a}^2 + {b}^2) mod {p}"
        py_expr = f"({a}**2 + {b}**2) % {p}"
    elif op == "affine2":
        raw = a * b + c
        ans = raw % p
        expr = f"({a} * {b} + {c}) mod {p}"
        py_expr = f"({a} * {b} + {c}) % {p}"
    else:  # chain2
        s1 = (a + b) % p
        raw = s1 * c
        ans = raw % p
        expr = f"(({a} + {b}) * {c}) mod {p}"
        py_expr = f"(({a} + {b}) * {c}) % {p}"

    name, name2 = rng.sample(_V2_NAMES, 2)
    place = rng.choice(_V2_PLACES)
    obj, unit, step_phrase = rng.choice(_DIAL_OBJS)
    opening = rng.choice(_V2_OPENINGS)
    ans_w = int_to_english(ans)
    distractors = [str((ans + d) % p) for d in (1, 2, p - 1) if (ans + d) % p != ans]

    if t == "T0":
        p_w, pm1_w = int_to_english(p), int_to_english(p - 1)
        a_w, b_w, c_w = int_to_english(a), int_to_english(b), int_to_english(c)
        if op == "add":
            body = (
                f"{name} inspects a {obj} at {place} with {p_w} {unit} labeled zero through {pm1_w}. "
                f"Starting on {a_w}, {name} advances {b_w} {step_phrase}. Plain total is {int_to_english(a + b)}; "
                f"after removing full circles of {p_w}, the pointer lands on {ans_w}."
            )
        elif op == "sub":
            body = (
                f"{name} adjusts a {obj} at {place} with {p_w} {unit} labeled zero through {pm1_w}. "
                f"Starting on {a_w}, {name} steps backward {b_w} {unit}. Wrapping around zero when needed "
                f"lands the pointer on {ans_w}."
            )
        elif op == "mul":
            q = (a * b) // p
            body = (
                f"{name} and {name2} test a {obj} at {place} with {p_w} {unit} labeled zero through {pm1_w}. "
                f"From zero, they take {a_w} equal jumps of {b_w} {unit}, totaling {int_to_english(a * b)} {unit}. "
                f"Dropping {int_to_english(q)} full circles of {p_w} leaves {ans_w}."
            )
        elif op == "quad_sum":
            a2, b2 = a * a, b * b
            q = raw // p
            body = (
                f"{name} tests a two-stage {obj} at {place} with {p_w} {unit} labeled zero through {pm1_w}. "
                f"First, the wheel makes {a_w} jumps of {a_w} {unit} ({int_to_english(a2)} total). "
                f"Second, it adds {b_w} jumps of {b_w} {unit} ({int_to_english(b2)} more), reaching {int_to_english(raw)} {unit}. "
                f"Removing {int_to_english(q)} full circles of {p_w} leaves {ans_w}."
            )
        elif op == "affine2":
            prod = a * b
            q = raw // p
            body = (
                f"{name} calibrates a {obj} at {place} with {p_w} {unit} labeled zero through {pm1_w}. "
                f"Starting at offset {c_w}, the machine performs {a_w} cycles of {b_w} {unit} ({int_to_english(prod)} steps), "
                f"bringing the total travel to {int_to_english(raw)} {unit}. "
                f"Removing {int_to_english(q)} full turns of {p_w} lands on {ans_w}."
            )
        else:
            s1 = (a + b) % p
            q1 = (a + b) // p
            q2 = (s1 * c) // p
            body = (
                f"{name} and {name2} run a two-step test on a {obj} at {place} with {p_w} {unit} labeled zero through {pm1_w}. "
                f"Stage one moves from {a_w} forward by {b_w} ({int_to_english(a + b)}, dropping {int_to_english(q1)} full turns) "
                f"to intermediate stop {int_to_english(s1)}. Stage two multiplies that stop by {c_w} jumps, traveling "
                f"{int_to_english(s1 * c)} {unit}; dropping {int_to_english(q2)} full circles of {p_w} lands on {ans_w}."
            )
        prompt = (
            f"Write a vivid, crystal-clear plain-English story lesson (180-260 words) teaching cyclic wrap-around arithmetic "
            f"from this exact verified scenario:\n{body}\n"
            f"CRITICAL RULE: Spell EVERY single number purely in English words (such as 'seven' or 'twenty-three') "
            f"and include ZERO numeric digits (0-9) anywhere in the entire text. "
            f"{opening} Show every intermediate wrap-around clearly and end with the exact final line:\n"
            f"Final Answer: {ans_w}\n{_V2_BANNED_HINT}"
        )
        return PrimerSeed(
            seed_id=f"gmod_{'val' if holdout else 'tr'}_{t}_{idx}",
            pillar="grok_mod_arith",
            difficulty_tier=t,
            topic=f"mod_{op}_p{p}_words",
            prompt=prompt,
            verify_kind="pure_words",
            verify_meta={"expected_word": ans_w, "expected": ans_w, "op": op, "p": p, "a": a, "b": b, "c": c, "ans": ans, "holdout": holdout},
        )

    if t == "T1":
        prompt = (
            f"Write a clear plain-English math story (200-300 words) at {place} where {name} and {name2} "
            f"bridge a physical {p}-notch {obj} to exact remainder arithmetic for {expr}.\n"
            f"Verified intermediate value: {raw}, final remainder modulo {p}: {ans}.\n"
            f"{opening} Show why full circles of {p} cancel out, verify the calculation step by step, "
            f"and end with the exact final line:\nFinal Answer: {ans}\n{_V2_BANNED_HINT}"
        )
    else:
        prompt = (
            f"Write a crisp formal modular arithmetic & Python `%` handoff lesson (220-320 words) solving {expr}.\n"
            f"Verified arithmetic: raw value = {raw}, remainder modulo {p} = {ans}, Python check: `{py_expr} == {ans}`.\n"
            f"{opening} Show both the algebraic step-by-step modular reduction (reducing intermediates mod {p}) "
            f"and a quick sanity check verifying equivalence, ending with:\nFinal Answer: {ans}\n{_V2_BANNED_HINT}"
        )
    return PrimerSeed(
        seed_id=f"gmod_{'val' if holdout else 'tr'}_{t}_{idx}",
        pillar="grok_mod_arith",
        difficulty_tier=t,
        topic=f"mod_{op}_p{p}_{t}",
        prompt=prompt,
        verify_kind="math",
        verify_meta={"expected": str(ans), "distractors": distractors, "op": op, "p": p, "a": a, "b": b, "c": c, "ans": ans, "holdout": holdout},
    )


# ===========================================================================
# Family 2: Non-Abelian Finite Group Composition (`grok_group_sym`)
#   - D_4 (dihedral square tile symmetries, order 8)
#   - S_3 (3-slot permutations, order 6)
#   - Q_8 (quaternion gimbal orientations, order 8)
#   - S_4 (4-token permutations, order 24)
# ===========================================================================

# D_4: act on 4 corners of a square labeled (TL=0, TR=1, BR=2, BL=3)
# Composition: apply op1 FIRST, then op2 SECOND (left-to-right physical order!).
_D4_ELEMENTS: dict[str, tuple[int, int, int, int]] = {
    "identity": (0, 1, 2, 3),
    "quarter-turn": (3, 0, 1, 2),          # 90 deg clockwise
    "half-turn": (2, 3, 0, 1),             # 180 deg
    "three-quarter-turn": (1, 2, 3, 0),    # 270 deg clockwise
    "horizontal-flip": (1, 0, 3, 2),       # reflect across vertical midline (swap L<->R)
    "vertical-flip": (3, 2, 1, 0),         # reflect across horizontal midline (swap T<->B)
    "main-diagonal-flip": (0, 3, 2, 1),    # keep TL & BR fixed, swap TR<->BL
    "anti-diagonal-flip": (2, 1, 0, 3),    # keep TR & BL fixed, swap TL<->BR
}
_D4_PERM_TO_NAME: dict[tuple[int, int, int, int], str] = {v: k for k, v in _D4_ELEMENTS.items()}
_D4_DESC: dict[str, str] = {
    "identity": "leaving the square tile unchanged",
    "quarter-turn": "rotating the square tile one quarter-turn clockwise",
    "half-turn": "rotating the square tile a half-turn",
    "three-quarter-turn": "rotating the square tile three quarter-turns clockwise (one quarter-turn counterclockwise)",
    "horizontal-flip": "flipping the tile left-to-right across its vertical center line",
    "vertical-flip": "flipping the tile top-to-bottom across its horizontal center line",
    "main-diagonal-flip": "flipping the tile across the diagonal from top-left to bottom-right",
    "anti-diagonal-flip": "flipping the tile across the diagonal from top-right to bottom-left",
}


def compose_perm(state: tuple[int, ...], move: tuple[int, ...]) -> tuple[int, ...]:
    """Apply `move` after `state`: new slot i receives whatever was at slot move[i]."""
    return tuple(state[m] for m in move)


# S_3: 3 slots (left=0, middle=1, right=2)
_S3_ELEMENTS: dict[str, tuple[int, int, int]] = {
    "keep-order": (0, 1, 2),
    "swap-left-middle": (1, 0, 2),
    "swap-middle-right": (0, 2, 1),
    "swap-outer": (2, 1, 0),
    "cycle-right": (2, 0, 1),
    "cycle-left": (1, 2, 0),
}
_S3_PERM_TO_NAME: dict[tuple[int, int, int], str] = {v: k for k, v in _S3_ELEMENTS.items()}
_S3_DESC: dict[str, str] = {
    "keep-order": "keeping all three items in their current slots",
    "swap-left-middle": "swapping the left and middle items",
    "swap-middle-right": "swapping the middle and right items",
    "swap-outer": "swapping the left and right outer items",
    "cycle-right": "shifting every item one slot right (wrapping the right item to the left)",
    "cycle-left": "shifting every item one slot left (wrapping the left item to the right)",
}

# Q_8: Quaternion group {+1, -1, +i, -i, +j, -j, +k, -k}
# Encoded as (sign, axis) where sign in (+1, -1), axis in ("1", "i", "j", "k")
_Q8_NAMES_WORD: dict[tuple[int, str], str] = {
    (1, "1"): "upright-home",
    (-1, "1"): "inverted-home",
    (1, "i"): "positive-pitch",
    (-1, "i"): "negative-pitch",
    (1, "j"): "positive-roll",
    (-1, "j"): "negative-roll",
    (1, "k"): "positive-yaw",
    (-1, "k"): "negative-yaw",
}
_Q8_NAMES_SYM: dict[tuple[int, str], str] = {
    (1, "1"): "+1",
    (-1, "1"): "-1",
    (1, "i"): "+i",
    (-1, "i"): "-i",
    (1, "j"): "+j",
    (-1, "j"): "-j",
    (1, "k"): "+k",
    (-1, "k"): "-k",
}
_Q8_TABLE: dict[tuple[str, str], tuple[int, str]] = {
    ("1", "1"): (1, "1"), ("1", "i"): (1, "i"), ("1", "j"): (1, "j"), ("1", "k"): (1, "k"),
    ("i", "1"): (1, "i"), ("i", "i"): (-1, "1"), ("i", "j"): (1, "k"), ("i", "k"): (-1, "j"),
    ("j", "1"): (1, "j"), ("j", "i"): (-1, "k"), ("j", "j"): (-1, "1"), ("j", "k"): (1, "i"),
    ("k", "1"): (1, "k"), ("k", "i"): (1, "j"), ("k", "j"): (-1, "i"), ("k", "k"): (-1, "1"),
}


def q8_mul(a: tuple[int, str], b: tuple[int, str]) -> tuple[int, str]:
    s, ax = _Q8_TABLE[(a[1], b[1])]
    return (a[0] * b[0] * s, ax)


# S_4 generators for 4-slot physical token stories (words strictly disjoint from train_base_rl._OOD_*)
_S4_TOKENS: tuple[tuple[str, str, str, str], ...] = (
    ("amber", "copper", "willow", "pearl"),
    ("maple", "bronze", "clover", "cobalt"),
    ("alder", "silver", "linen", "jasper"),
    ("apple", "pebble", "walnut", "ribbon"),
)
_S4_MOVES: dict[str, tuple[int, int, int, int]] = {
    "swap-first-two": (1, 0, 2, 3),
    "swap-middle-two": (0, 2, 1, 3),
    "swap-last-two": (0, 1, 3, 2),
    "swap-ends": (3, 1, 2, 0),
    "rotate-right": (3, 0, 1, 2),
    "rotate-left": (1, 2, 3, 0),
    "reverse-all": (3, 2, 1, 0),
    "swap-halves": (2, 3, 0, 1),
}


def make_grok_group_sym_seed(
    rng: random.Random,
    idx: int,
    *,
    tier: str | None = None,
    holdout: bool = False,
) -> PrimerSeed:
    t = _pick_tier(rng, tier)
    group = rng.choice(["D4", "S3", "Q8", "S4"])
    name, name2 = rng.sample(_V2_NAMES, 2)
    place = rng.choice(_V2_PLACES)
    opening = rng.choice(_V2_OPENINGS)

    if group == "D4":
        n_steps = rng.choice([2, 3])
        all_names = list(_D4_ELEMENTS.keys())
        non_id = [k for k in all_names if k != "identity"]
        seq = ["quarter-turn", "horizontal-flip"]
        for _ in range(128):
            cand = [rng.choice(non_id) for _ in range(n_steps)]
            if is_grok_holdout("grok_group_sym", f"D4:{'>'.join(cand)}", holdout_pct=15) == holdout:
                seq = cand
                break
        state = _D4_ELEMENTS["identity"]
        corner_labels = ("North", "East", "South", "West")
        slot_pos = ("top-left", "top-right", "bottom-right", "bottom-left")

        def _fmt_d4(st_t: tuple[int, int, int, int]) -> str:
            return ", ".join(f"{slot_pos[k]}={corner_labels[st_t[k]]}" for k in range(4))

        trace_lines = [f"Start: {_fmt_d4(state)}."]
        for si, mv in enumerate(seq, 1):
            state = compose_perm(state, _D4_ELEMENTS[mv])
            trace_lines.append(f"Step {int_to_english(si)}: apply {mv} ({_D4_DESC[mv]}) -> {_fmt_d4(state)}.")
        ans_name = _D4_PERM_TO_NAME[state]
        distractors = [k for k in all_names if k != ans_name]
        # Note non-commutativity when 2 moves don't commute
        comm_note = ""
        if len(seq) == 2:
            rev = compose_perm(_D4_ELEMENTS[seq[1]], _D4_ELEMENTS[seq[0]])
            rev_name = _D4_PERM_TO_NAME[rev]
            if rev_name != ans_name:
                comm_note = f"Notice order matters here: doing {seq[1]} before {seq[0]} would give {rev_name} instead of {ans_name}."
        digit_rule = (
            "CRITICAL RULE: Use ZERO numeric digits (0-9) anywhere in the entire text; spell all numbers as words. "
            if t == "T0"
            else ""
        )
        prompt = (
            f"Write a crystal-clear plain-English story lesson (200-310 words) at {place} where {name} and {name2} "
            f"compose square-tile symmetries (the dihedral group of a square) by tracking all four labeled corners.\n"
            f"Moves applied in order: {' then '.join(seq)}.\n"
            f"Verified corner trace:\n" + "\n".join(trace_lines) + "\n"
            f"Single equivalent symmetry: {ans_name}. {comm_note}\n"
            f"{digit_rule}{opening} Walk through how each corner moves step by step, verify which single motion matches "
            f"the final corner layout, and end with the exact final line:\nFinal Answer: {ans_name}\n{_V2_BANNED_HINT}"
        )
        return PrimerSeed(
            seed_id=f"ggrp_{'val' if holdout else 'tr'}_{t}_{idx}",
            pillar="grok_group_sym",
            difficulty_tier=t,
            topic=f"D4_{n_steps}step",
            prompt=prompt,
            verify_kind="pure_words" if t == "T0" else "logic",
            verify_meta={
                "expected": ans_name,
                "expected_word": ans_name,
                "distractors": distractors,
                "group": "D4",
                "seq": seq,
                "holdout": holdout,
            },
        )

    if group == "S3":
        n_steps = rng.choice([2, 3])
        non_id = [k for k in _S3_ELEMENTS if k != "keep-order"]
        seq = ["swap-left-middle", "cycle-right"]
        for _ in range(128):
            cand = [rng.choice(non_id) for _ in range(n_steps)]
            if is_grok_holdout("grok_group_sym", f"S3:{'>'.join(cand)}", holdout_pct=15) == holdout:
                seq = cand
                break
        items = rng.choice([("red", "blue", "gold"), ("oak", "clay", "reed"), ("bell", "lamp", "coin")])
        state3 = (0, 1, 2)
        trace_lines = [f"Initial shelf order (left, middle, right): ({items[0]}, {items[1]}, {items[2]})."]
        for si, mv in enumerate(seq, 1):
            state3 = compose_perm(state3, _S3_ELEMENTS[mv])
            cur_l = ", ".join(items[c] for c in state3)
            trace_lines.append(f"Step {int_to_english(si)}: {mv} ({_S3_DESC[mv]}) -> ({cur_l}).")
        ans_name = _S3_PERM_TO_NAME[state3]
        distractors = [k for k in _S3_ELEMENTS if k != ans_name]
        digit_rule = (
            "CRITICAL RULE: Use ZERO numeric digits (0-9) anywhere in the entire text. "
            if t == "T0"
            else ""
        )
        prompt = (
            f"Write a lively plain-English puzzle lesson (190-290 words) at {place} where {name} and {name2} "
            f"compose three-item rearrangements (non-abelian permutation group).\n"
            f"Moves in order: {' then '.join(seq)}.\n"
            f"Verified slot trace:\n" + "\n".join(trace_lines) + "\n"
            f"Single equivalent move from the starting order: {ans_name}.\n"
            f"{digit_rule}{opening} Explain clearly why order matters when composing swaps and shifts, "
            f"trace every slot cleanly, and end with:\nFinal Answer: {ans_name}\n{_V2_BANNED_HINT}"
        )
        return PrimerSeed(
            seed_id=f"ggrp_{'val' if holdout else 'tr'}_{t}_{idx}",
            pillar="grok_group_sym",
            difficulty_tier=t,
            topic=f"S3_{n_steps}step",
            prompt=prompt,
            verify_kind="pure_words" if t == "T0" else "logic",
            verify_meta={
                "expected": ans_name,
                "expected_word": ans_name,
                "distractors": distractors,
                "group": "S3",
                "seq": seq,
                "holdout": holdout,
            },
        )

    if group == "Q8":
        n_steps = rng.choice([2, 3])
        elems = [e for e in _Q8_NAMES_WORD if e != (1, "1")]
        seq_q = [(1, "i"), (1, "j")]
        for _ in range(128):
            cand_q = [rng.choice(elems) for _ in range(n_steps)]
            k_str = ">".join(_Q8_NAMES_SYM[e] for e in cand_q)
            if is_grok_holdout("grok_group_sym", f"Q8:{k_str}", holdout_pct=15) == holdout:
                seq_q = cand_q
                break
        cur = (1, "1")
        name_map = _Q8_NAMES_WORD if t == "T0" else _Q8_NAMES_SYM
        trace_lines = [f"Start at {name_map[cur]}."]
        for si, elem in enumerate(seq_q, 1):
            nxt = q8_mul(cur, elem)
            trace_lines.append(
                f"Step {int_to_english(si)}: compose {name_map[cur]} with {name_map[elem]} -> {name_map[nxt]}."
            )
            cur = nxt
        ans_str = name_map[cur]
        distractors = [v for k, v in name_map.items() if k != cur]
        if t == "T0":
            rules_txt = (
                "Orientation multiplication rules on the three-axis brass gimbal: "
                "pitch times roll gives positive-yaw, roll times yaw gives positive-pitch, yaw times pitch gives positive-roll; "
                "reversing any pair negates the sign; squaring pitch, roll, or yaw gives inverted-home; "
                "multiplying by inverted-home flips the sign."
            )
            prompt = (
                f"Write a clear plain-English story lesson (200-300 words) at {place} where {name} operates a "
                f"three-axis brass gimbal obeying the quaternion orientation rules.\n{rules_txt}\n"
                f"Verified step trace:\n" + "\n".join(trace_lines) + "\n"
                f"CRITICAL RULE: Use ZERO numeric digits (0-9) anywhere in the entire text.\n"
                f"{opening} Trace each anti-commutative composition step cleanly and end with:\n"
                f"Final Answer: {ans_str}\n{_V2_BANNED_HINT}"
            )
            vk = "pure_words"
        else:
            prompt = (
                f"Write a crisp mathematical lesson (210-310 words) on non-abelian quaternion multiplication in Q_8 "
                f"using the rules i^2 = j^2 = k^2 = ijk = -1 (so ij=k, ji=-k, jk=i, kj=-i, ki=j, ik=-j).\n"
                f"Compute the ordered product: {' * '.join(_Q8_NAMES_SYM[e] for e in seq_q)}.\n"
                f"Verified trace:\n" + "\n".join(trace_lines) + "\n"
                f"{opening} Emphasize sign tracking and anti-commutativity, and end with:\n"
                f"Final Answer: {ans_str}\n{_V2_BANNED_HINT}"
            )
            vk = "exact_token"
        return PrimerSeed(
            seed_id=f"ggrp_{'val' if holdout else 'tr'}_{t}_{idx}",
            pillar="grok_group_sym",
            difficulty_tier=t,
            topic=f"Q8_{n_steps}step_{t}",
            prompt=prompt,
            verify_kind=vk,
            verify_meta={
                "expected": ans_str,
                "expected_word": ans_str,
                "distractors": distractors,
                "group": "Q8",
                "seq": [_Q8_NAMES_SYM[e] for e in seq_q],
                "holdout": holdout,
            },
        )

    # S_4: 4-token physical tray shuffling -> ask which token ends in a queried slot!
    n_steps = rng.choice([3, 4])
    move_names = list(_S4_MOVES.keys())
    seq4 = ["swap-first-two", "rotate-right", "swap-middle-two"]
    q_slot = 0
    for _ in range(128):
        cand4 = [rng.choice(move_names) for _ in range(n_steps)]
        cand_slot = rng.randint(0, 3)
        if is_grok_holdout("grok_group_sym", f"S4:{'>'.join(cand4)}:{cand_slot}", holdout_pct=15) == holdout:
            seq4, q_slot = cand4, cand_slot
            break
    toks = rng.choice(_S4_TOKENS)
    slot_names = ("first", "second", "third", "fourth")
    st4 = (0, 1, 2, 3)
    trace4 = [f"Start tray (first, second, third, fourth): {', '.join(toks)}."]
    for si, mv in enumerate(seq4, 1):
        st4 = compose_perm(st4, _S4_MOVES[mv])
        trace4.append(f"Step {int_to_english(si)} ({mv}): {', '.join(toks[i] for i in st4)}.")
    ans_tok = toks[st4[q_slot]]
    distractors = [tk for tk in toks if tk != ans_tok]
    digit_rule = "CRITICAL RULE: Use ZERO numeric digits (0-9) anywhere in the entire text. " if t == "T0" else ""
    prompt = (
        f"Write an engaging plain-English story puzzle (210-320 words) at {place} where {name} rearranges four labeled "
        f"tokens ({', '.join(toks)}) across four slots (first, second, third, fourth).\n"
        f"Exact move trace:\n" + "\n".join(trace4) + "\n"
        f"Question: Which token sits in the {slot_names[q_slot]} slot at the end?\n"
        f"Verified answer: {ans_tok}.\n"
        f"{digit_rule}{opening} Show every intermediate tray layout clearly and end with:\n"
        f"Final Answer: {ans_tok}\n{_V2_BANNED_HINT}"
    )
    return PrimerSeed(
        seed_id=f"ggrp_{'val' if holdout else 'tr'}_{t}_{idx}",
        pillar="grok_group_sym",
        difficulty_tier=t,
        topic=f"S4_{n_steps}step_{t}",
        prompt=prompt,
        verify_kind="pure_words" if t == "T0" else "logic",
        verify_meta={
            "expected": ans_tok,
            "expected_word": ans_tok,
            "distractors": distractors,
            "group": "S4",
            "seq": seq4,
            "q_slot": q_slot,
            "holdout": holdout,
        },
    )


# ===========================================================================
# Family 3: Dyck-k Hierarchical Nesting & LIFO Stack Tracking (`grok_dyck_stack`)
# ===========================================================================

_DYCK_THEMES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("nested storage boxes", ("oak", "brass", "copper", "tin")),
    ("colored archive folders", ("crimson", "emerald", "amber", "silver")),
    ("expedition vault gates", ("north", "east", "south", "west")),
    ("workshop tool cases", ("pine", "walnut", "maple", "poplar")),
)


def make_grok_dyck_stack_seed(
    rng: random.Random,
    idx: int,
    *,
    tier: str | None = None,
    holdout: bool = False,
) -> PrimerSeed:
    t = _pick_tier(rng, tier)
    theme_name, all_types = rng.choice(_DYCK_THEMES)
    k_types = rng.choice([2, 3, 4])
    types = all_types[:k_types]
    q_mode = rng.choice(["next_close", "stack_depth"])
    n_ops = rng.randint(7, 11)

    events: list[tuple[str, str]] = []
    final_stack: list[str] = []
    for _ in range(128):
        st: list[str] = []
        ev: list[tuple[str, str]] = []
        for _step_i in range(n_ops):
            if not st:
                tp = rng.choice(types)
                st.append(tp)
                ev.append(("open", tp))
            elif len(st) >= 4 or (len(st) > 1 and rng.random() < 0.45):
                tp = st.pop()
                ev.append(("close", tp))
            else:
                tp = rng.choice(types)
                st.append(tp)
                ev.append(("open", tp))
        if q_mode == "next_close" and not st:
            tp = rng.choice(types)
            st.append(tp)
            ev.append(("open", tp))
        key = f"{q_mode}:{k_types}:" + ",".join(f"{a[0]}:{b}" for a, b in ev)
        if is_grok_holdout("grok_dyck_stack", key, holdout_pct=15) == holdout:
            events, final_stack = ev, st
            break

    name = rng.choice(_V2_NAMES)
    place = rng.choice(_V2_PLACES)
    opening = rng.choice(_V2_OPENINGS)

    # Build deterministic stack trace
    sim: list[str] = []
    trace_lines: list[str] = []
    for si, (act, tp) in enumerate(events, 1):
        if act == "open":
            sim.append(tp)
            trace_lines.append(
                f"Action {int_to_english(si)}: open a {tp} container -> open stack from outermost to innermost: "
                + ", ".join(sim)
            )
        else:
            sim.pop()
            st_desc = ", ".join(sim) if sim else "empty"
            trace_lines.append(
                f"Action {int_to_english(si)}: close the innermost {tp} container -> open stack: {st_desc}"
            )

    if q_mode == "next_close":
        ans = final_stack[-1]
        distractors = [tp for tp in types if tp != ans]
        question = (
            "Following the strict last-opened, first-closed nesting rule, which type of container MUST be closed next?"
        )
        vk = "pure_words" if t == "T0" else "logic"
        ans_final = ans
    else:
        depth = len(final_stack)
        ans_final = int_to_english(depth) if t == "T0" else str(depth)
        distractors = [
            int_to_english(d) if t == "T0" else str(d)
            for d in range(0, 6)
            if d != depth
        ]
        question = "How many containers are still open on the stack after the final action?"
        vk = "pure_words" if t == "T0" else "math"

    digit_rule = (
        "CRITICAL RULE: Write EVERY number as English words and include ZERO numeric digits (0-9) anywhere in the text. "
        if t == "T0"
        else ""
    )
    bridge_hint = (
        "Connect this physical last-in-first-out nesting rule explicitly to balanced brackets / call stacks in computer science."
        if t == "T2"
        else "Track the exact stack from outermost to innermost after every single action."
    )
    prompt = (
        f"Write a crystal-clear plain-English story lesson (210-320 words) at {place} where {name} works with "
        f"{theme_name} of types ({', '.join(types)}) under a strict last-opened, first-closed nesting rule.\n"
        f"Verified action log:\n" + "\n".join(trace_lines) + "\n"
        f"Question: {question}\nVerified Answer: {ans_final}\n"
        f"{digit_rule}{opening} {bridge_hint} End with the exact final line:\n"
        f"Final Answer: {ans_final}\n{_V2_BANNED_HINT}"
    )
    return PrimerSeed(
        seed_id=f"gdyck_{'val' if holdout else 'tr'}_{t}_{idx}",
        pillar="grok_dyck_stack",
        difficulty_tier=t,
        topic=f"dyck{k_types}_{q_mode}_{t}",
        prompt=prompt,
        verify_kind=vk,
        verify_meta={
            "expected": ans_final,
            "expected_word": ans_final,
            "distractors": distractors,
            "k_types": k_types,
            "q_mode": q_mode,
            "events": events,
            "holdout": holdout,
        },
    )


# ===========================================================================
# Family 4: Finite-State Machines, Parity & 1D Cellular Automata (`grok_fsm_ca`)
# ===========================================================================

_FSM_SPECS: tuple[dict[str, Any], ...] = (
    {
        "machine": "kiln heat controller",
        "states": ("idle", "warming", "firing", "cooling"),
        "events": ("ignite", "boost", "vent", "halt"),
        "trans": {
            ("idle", "ignite"): "warming", ("idle", "boost"): "idle", ("idle", "vent"): "idle", ("idle", "halt"): "idle",
            ("warming", "ignite"): "warming", ("warming", "boost"): "firing", ("warming", "vent"): "cooling", ("warming", "halt"): "idle",
            ("firing", "ignite"): "firing", ("firing", "boost"): "firing", ("firing", "vent"): "cooling", ("firing", "halt"): "cooling",
            ("cooling", "ignite"): "warming", ("cooling", "boost"): "cooling", ("cooling", "vent"): "idle", ("cooling", "halt"): "idle",
        },
    },
    {
        "machine": "canal lock gate",
        "states": ("empty", "filling", "full", "draining"),
        "events": ("open-intake", "seal", "open-drain", "flush"),
        "trans": {
            ("empty", "open-intake"): "filling", ("empty", "seal"): "empty", ("empty", "open-drain"): "empty", ("empty", "flush"): "empty",
            ("filling", "open-intake"): "full", ("filling", "seal"): "full", ("filling", "open-drain"): "draining", ("filling", "flush"): "empty",
            ("full", "open-intake"): "full", ("full", "seal"): "full", ("full", "open-drain"): "draining", ("full", "flush"): "draining",
            ("draining", "open-intake"): "filling", ("draining", "seal"): "empty", ("draining", "open-drain"): "empty", ("draining", "flush"): "empty",
        },
    },
    {
        "machine": "harbor beacon tower",
        "states": ("dark", "steady", "flashing", "storm"),
        "events": ("power", "pulse", "gale", "clear"),
        "trans": {
            ("dark", "power"): "steady", ("dark", "pulse"): "dark", ("dark", "gale"): "storm", ("dark", "clear"): "dark",
            ("steady", "power"): "steady", ("steady", "pulse"): "flashing", ("steady", "gale"): "storm", ("steady", "clear"): "dark",
            ("flashing", "power"): "steady", ("flashing", "pulse"): "flashing", ("flashing", "gale"): "storm", ("flashing", "clear"): "steady",
            ("storm", "power"): "storm", ("storm", "pulse"): "storm", ("storm", "gale"): "storm", ("storm", "clear"): "flashing",
        },
    },
)


def _ca1d_step(bits: list[int], rule: int) -> list[int]:
    n = len(bits)
    out = []
    for i in range(n):
        l_b = bits[(i - 1) % n]
        c_b = bits[i]
        r_b = bits[(i + 1) % n]
        pat = (l_b << 2) | (c_b << 1) | r_b
        out.append((rule >> pat) & 1)
    return out


_CA_RULE_PLAIN: dict[int, str] = {
    90: "a lantern is lit on the next tick if and only if EXACTLY ONE of its left and right neighbors is currently lit (ignoring itself)",
    150: "a lantern is lit on the next tick if and only if an ODD number among itself and its two neighbors are currently lit",
    30: "a lantern is lit on the next tick if its (left, center, right) trio is one of: lit-dark-dark, dark-lit-lit, dark-lit-dark, or dark-dark-lit",
    110: "a lantern is dark on the next tick ONLY if all three (left, center, right) are lit, all three are dark, or only the left neighbor is lit; otherwise it is lit",
}


def make_grok_fsm_ca_seed(
    rng: random.Random,
    idx: int,
    *,
    tier: str | None = None,
    holdout: bool = False,
) -> PrimerSeed:
    t = _pick_tier(rng, tier)
    sub = rng.choice(["fsm", "parity", "ca1d"])
    name = rng.choice(_V2_NAMES)
    place = rng.choice(_V2_PLACES)
    opening = rng.choice(_V2_OPENINGS)
    digit_rule = (
        "CRITICAL RULE: Spell all numbers as English words and include ZERO numeric digits (0-9) anywhere in the text. "
        if t == "T0"
        else ""
    )

    if sub == "fsm":
        spec = rng.choice(_FSM_SPECS)
        states: tuple[str, ...] = spec["states"]
        ev_pool: tuple[str, ...] = spec["events"]
        trans: dict[tuple[str, str], str] = spec["trans"]
        n_steps = rng.randint(5, 8)
        start_s = rng.choice(states)
        seq = [rng.choice(ev_pool) for _ in range(n_steps)]
        for _ in range(128):
            s0 = rng.choice(states)
            cand = [rng.choice(ev_pool) for _ in range(n_steps)]
            if is_grok_holdout("grok_fsm_ca", f"fsm:{spec['machine']}:{s0}:{'>'.join(cand)}", holdout_pct=15) == holdout:
                start_s, seq = s0, cand
                break
        cur = start_s
        trace = [f"Starting state: {cur}."]
        for si, ev in enumerate(seq, 1):
            nxt = trans[(cur, ev)]
            trace.append(f"Step {int_to_english(si)}: event '{ev}' moves state {cur} -> {nxt}.")
            cur = nxt
        rules_summary = "; ".join(
            f"from {s} on {e} -> {ns}" for (s, e), ns in trans.items() if ns != s
        )
        distractors = [s for s in states if s != cur]
        prompt = (
            f"Write a crisp plain-English story lesson (210-320 words) at {place} where {name} tracks a "
            f"{spec['machine']} (a finite-state machine with states {', '.join(states)}).\n"
            f"Active transition rules (any unlisted event keeps the current state): {rules_summary}.\n"
            f"Verified event trace:\n" + "\n".join(trace) + "\n"
            f"Final state: {cur}.\n"
            f"{digit_rule}{opening} State the machine rules naturally, trace every single transition accurately, "
            f"and end with:\nFinal Answer: {cur}\n{_V2_BANNED_HINT}"
        )
        return PrimerSeed(
            seed_id=f"gfsm_{'val' if holdout else 'tr'}_{t}_{idx}",
            pillar="grok_fsm_ca",
            difficulty_tier=t,
            topic=f"fsm_{spec['machine'].replace(' ', '_')}_{t}",
            prompt=prompt,
            verify_kind="pure_words" if t == "T0" else "logic",
            verify_meta={"expected": cur, "expected_word": cur, "distractors": distractors, "sub": "fsm", "holdout": holdout},
        )

    if sub == "parity":
        n_flips = rng.randint(6, 10)
        init_on = rng.choice([True, False])
        flips = [rng.choice([True, False]) for _ in range(n_flips)]
        for _ in range(128):
            i0 = rng.choice([True, False])
            cand_f = [rng.choice([True, False]) for _ in range(n_flips)]
            key = f"par:{int(i0)}:" + "".join("1" if x else "0" for x in cand_f)
            if is_grok_holdout("grok_fsm_ca", key, holdout_pct=15) == holdout:
                init_on, flips = i0, cand_f
                break
        state_on = init_on
        trace = [f"Initial lamp state: {'lit' if state_on else 'dark'}."]
        n_toggles = 0
        for si, did_toggle in enumerate(flips, 1):
            if did_toggle:
                state_on = not state_on
                n_toggles += 1
                trace.append(f"Visit {int_to_english(si)}: flips the switch -> lamp is now {'lit' if state_on else 'dark'}.")
            else:
                trace.append(f"Visit {int_to_english(si)}: checks the log without touching the switch -> stays {'lit' if state_on else 'dark'}.")
        ans = "lit" if state_on else "dark"
        distractors = ["dark" if state_on else "lit"]
        prompt = (
            f"Write a sharp plain-English story lesson (190-280 words) at {place} where {name} tracks a signal lamp "
            f"through {int_to_english(n_flips)} visits (some flip the toggle switch, others are distractions that leave it alone).\n"
            f"Verified trace (total actual toggles: {int_to_english(n_toggles)}):\n" + "\n".join(trace) + "\n"
            f"Notice parity shortcut: an even number of toggles restores the starting state, while an odd number flips it.\n"
            f"{digit_rule}{opening} Show both the step-by-step state log and the parity check, ending with:\n"
            f"Final Answer: {ans}\n{_V2_BANNED_HINT}"
        )
        return PrimerSeed(
            seed_id=f"gfsm_{'val' if holdout else 'tr'}_{t}_{idx}",
            pillar="grok_fsm_ca",
            difficulty_tier=t,
            topic=f"parity_{n_flips}step_{t}",
            prompt=prompt,
            verify_kind="pure_words" if t == "T0" else "logic",
            verify_meta={"expected": ans, "expected_word": ans, "distractors": distractors, "sub": "parity", "holdout": holdout},
        )

    # 1D Elementary Cellular Automaton on a ring of 6 lanterns for 2 ticks -> ask final count of lit lanterns!
    rule = rng.choice([90, 150, 30, 110])
    n_cells = 6
    n_ticks = 2
    bits = [1, 0, 1, 0, 0, 1]
    for _ in range(128):
        cand_b = [rng.randint(0, 1) for _ in range(n_cells)]
        if sum(cand_b) == 0:
            cand_b[0] = 1
        key = f"ca:{rule}:{''.join(map(str, cand_b))}"
        if is_grok_holdout("grok_fsm_ca", key, holdout_pct=15) == holdout:
            bits = cand_b
            break
    pos_names = ("first", "second", "third", "fourth", "fifth", "sixth")
    cur_b = list(bits)
    trace = [
        "Tick zero (ring of six lanterns, sixth wraps back to first): "
        + ", ".join(f"{pos_names[i]}={'lit' if cur_b[i] else 'dark'}" for i in range(n_cells))
    ]
    for tk in range(1, n_ticks + 1):
        cur_b = _ca1d_step(cur_b, rule)
        trace.append(
            f"Tick {int_to_english(tk)}: "
            + ", ".join(f"{pos_names[i]}={'lit' if cur_b[i] else 'dark'}" for i in range(n_cells))
        )
    lit_count = sum(cur_b)
    ans_str = int_to_english(lit_count) if t == "T0" else str(lit_count)
    distractors = [int_to_english(k) if t == "T0" else str(k) for k in range(n_cells + 1) if k != lit_count]
    prompt = (
        f"Write a crystal-clear plain-English story lesson (230-350 words) at {place} where {name} runs a "
        f"circular ring of six signal lanterns updating simultaneously at each clock tick.\n"
        f"Simultaneous update rule: {_CA_RULE_PLAIN[rule]}.\n"
        f"Verified evolution:\n" + "\n".join(trace) + "\n"
        f"Question: After tick two, how many of the six lanterns are lit?\nVerified Answer: {ans_str}.\n"
        f"{digit_rule}{opening} Carefully check every lantern's left and right neighbors simultaneously before updating, "
        f"and end with:\nFinal Answer: {ans_str}\n{_V2_BANNED_HINT}"
    )
    return PrimerSeed(
        seed_id=f"gfsm_{'val' if holdout else 'tr'}_{t}_{idx}",
        pillar="grok_fsm_ca",
        difficulty_tier=t,
        topic=f"ca1d_rule{rule}_{t}",
        prompt=prompt,
        verify_kind="pure_words" if t == "T0" else "math",
        verify_meta={"expected": ans_str, "expected_word": ans_str, "distractors": distractors, "sub": "ca1d", "rule": rule, "holdout": holdout},
    )


# ===========================================================================
# Family 5: Multi-Hop Graph Reachability & Counterfactual Binding (`grok_graph_bind`)
# ===========================================================================

_RELAY_NODES: tuple[str, ...] = (
    "Alder", "Bramble", "Clover", "Dovecote", "Elmwood", "Foxglove", "Hawthorn", "Juniper",
    "Larkspur", "Marigold", "Nettle", "Orchard", "Poppy", "Quince", "Rowan", "Sorrel",
)
_DRAWER_ITEMS: tuple[str, ...] = (
    "compass", "lantern", "chisel", "whistle", "hourglass", "telescope", "caliper", "mallet",
    "ledger", "prism", "spindle", "thimble",
)


def make_grok_graph_bind_seed(
    rng: random.Random,
    idx: int,
    *,
    tier: str | None = None,
    holdout: bool = False,
) -> PrimerSeed:
    t = _pick_tier(rng, tier)
    sub = rng.choice(["multihop", "counterfactual_dag", "swap_chain"])
    name = rng.choice(_V2_NAMES)
    place = rng.choice(_V2_PLACES)
    opening = rng.choice(_V2_OPENINGS)
    digit_rule = (
        "CRITICAL RULE: Spell all numbers as English words and include ZERO numeric digits (0-9) anywhere in the text. "
        if t == "T0"
        else ""
    )

    if sub == "multihop":
        n_hops = rng.choice([3, 4])
        nodes = rng.sample(_RELAY_NODES, n_hops + 3)
        for _ in range(128):
            cand_n = rng.sample(_RELAY_NODES, n_hops + 3)
            key = f"mh:{n_hops}:{'>'.join(cand_n[:n_hops+1])}"
            if is_grok_holdout("grok_graph_bind", key, holdout_pct=15) == holdout:
                nodes = cand_n
                break
        chain = nodes[: n_hops + 1]
        distract_nodes = nodes[n_hops + 1 :]
        edges = [(chain[i], chain[i + 1]) for i in range(n_hops)]
        # Add dead-end distractor edges that do NOT branch from the active chain nodes (keeps out-degree 1 on path!)
        edges.append((distract_nodes[0], distract_nodes[1]))
        edges.append((distract_nodes[1], chain[0]))
        rng.shuffle(edges)
        ans = chain[-1]
        distractors = [n for n in nodes if n != ans]
        edge_txt = "; ".join(f"station {u} forwards every parcel strictly to station {v}" for u, v in edges)
        path_txt = " -> ".join(chain)
        prompt = (
            f"Write a clear plain-English story puzzle (200-310 words) about a rural courier network.\n"
            f"Routing rules (given out of order): {edge_txt}.\n"
            f"{name} drops a sealed blueprint at station {chain[0]}. After {int_to_english(n_hops)} forwarding hops, "
            f"which station holds the blueprint?\n"
            f"Verified hop chain: {path_txt}. Final station: {ans}.\n"
            f"{digit_rule}{opening} Ignore the unused distractor branch, trace each hop cleanly in order, and end with:\n"
            f"Final Answer: {ans}\n{_V2_BANNED_HINT}"
        )
        return PrimerSeed(
            seed_id=f"ggrp_{'val' if holdout else 'tr'}_{t}_{idx}",
            pillar="grok_graph_bind",
            difficulty_tier=t,
            topic=f"multihop_{n_hops}hop_{t}",
            prompt=prompt,
            verify_kind="pure_words" if t == "T0" else "logic",
            verify_meta={"expected": ans, "expected_word": ans, "distractors": distractors, "sub": "multihop", "holdout": holdout},
        )

    if sub == "counterfactual_dag":
        # 5-valve irrigation/circuit DAG with explicit counterfactual jam/bypass!
        gates = rng.sample(_RELAY_NODES, 5)
        g_src, g_a, g_b, g_merge, g_dst = gates
        jam_a = rng.choice([True, False])
        bypass_b = rng.choice([True, False])
        for _ in range(128):
            cg = rng.sample(_RELAY_NODES, 5)
            ja, bb = rng.choice([True, False]), rng.choice([True, False])
            if is_grok_holdout("grok_graph_bind", f"cf:{cg[0]}:{cg[1]}:{int(ja)}:{int(bb)}", holdout_pct=15) == holdout:
                g_src, g_a, g_b, g_merge, g_dst = cg
                jam_a, bypass_b = ja, bb
                break
        # Normal rule: src feeds g_a (open) and g_b (closed). g_merge receives water if EITHER g_a OR g_b flows (OR gate)
        # or if BOTH flow (AND gate) — vary the gate logic!
        merge_kind = rng.choice(["either", "both"])
        a_flows = not jam_a
        b_flows = bypass_b
        dst_flows = (a_flows or b_flows) if merge_kind == "either" else (a_flows and b_flows)
        ans = "yes" if dst_flows else "no"
        distractors = ["no" if dst_flows else "yes"]
        merge_rule = (
            f"basin {g_merge} fills and feeds {g_dst} if AT LEAST ONE of {g_a} or {g_b} delivers water"
            if merge_kind == "either"
            else f"basin {g_merge} only reaches overflow pressure to feed {g_dst} if BOTH {g_a} and {g_b} deliver water together"
        )
        prompt = (
            f"Write a crisp plain-English counterfactual reasoning story (210-320 words) at {place} where {name} "
            f"inspects a five-gate water channel.\n"
            f"Baseline setup: Spring {g_src} supplies pipe {g_a} (normally open) and bypass pipe {g_b} (normally closed). "
            f"Rule: {merge_rule}.\n"
            f"Counterfactual change today: pipe {g_a} is {'jammed shut' if jam_a else 'left open'}, and bypass pipe {g_b} is "
            f"{'opened' if bypass_b else 'kept shut'}.\n"
            f"Verified evaluation: {g_a} flows={a_flows}, {g_b} flows={b_flows} -> {g_dst} receives water={ans}.\n"
            f"Question: Under today's counterfactual setup, does {g_dst} receive water (yes or no)?\n"
            f"{digit_rule}{opening} Trace how the intervention changes each downstream pipe without relying on the baseline default, "
            f"and end with:\nFinal Answer: {ans}\n{_V2_BANNED_HINT}"
        )
        return PrimerSeed(
            seed_id=f"ggrp_{'val' if holdout else 'tr'}_{t}_{idx}",
            pillar="grok_graph_bind",
            difficulty_tier=t,
            topic=f"cf_dag_{merge_kind}_{t}",
            prompt=prompt,
            verify_kind="pure_words" if t == "T0" else "logic",
            verify_meta={"expected": ans, "expected_word": ans, "distractors": distractors, "sub": "counterfactual_dag", "holdout": holdout},
        )

    # swap_chain: 4 labeled drawers holding 4 craft tools, 4-5 swaps, query final holder
    boxes = rng.sample(_RELAY_NODES, 4)
    tools = rng.sample(_DRAWER_ITEMS, 4)
    n_swaps = rng.choice([4, 5])
    swaps: list[tuple[int, int]] = []
    q_box = 0
    for _ in range(128):
        cand_s = [tuple(rng.sample(range(4), 2)) for _ in range(n_swaps)]
        qb = rng.randint(0, 3)
        key = f"sw:{cand_s}:{qb}"
        if is_grok_holdout("grok_graph_bind", key, holdout_pct=15) == holdout:
            swaps, q_box = [(a, b) for a, b in cand_s], qb
            break
    state_t = list(tools)
    trace = [
        "Initial drawers: " + ", ".join(f"{boxes[i]} holds {state_t[i]}" for i in range(4)) + "."
    ]
    for si, (u, v) in enumerate(swaps, 1):
        state_t[u], state_t[v] = state_t[v], state_t[u]
        trace.append(
            f"Swap {int_to_english(si)}: swap contents of {boxes[u]} and {boxes[v]} -> "
            f"{boxes[u]} now holds {state_t[u]}, {boxes[v]} now holds {state_t[v]}."
        )
    ans_tool = state_t[q_box]
    distractors = [tl for tl in tools if tl != ans_tool]
    prompt = (
        f"Write a sharp plain-English variable-tracking story (200-310 words) at {place} where {name} "
        f"reorganizes four labeled drawers ({', '.join(boxes)}) holding four tools ({', '.join(tools)}).\n"
        f"Verified swap trace:\n" + "\n".join(trace) + "\n"
        f"Question: Which tool is inside the {boxes[q_box]} drawer at the end?\nVerified Answer: {ans_tool}.\n"
        f"{digit_rule}{opening} Track each swap carefully without losing state, and end with:\n"
        f"Final Answer: {ans_tool}\n{_V2_BANNED_HINT}"
    )
    return PrimerSeed(
        seed_id=f"ggrp_{'val' if holdout else 'tr'}_{t}_{idx}",
        pillar="grok_graph_bind",
        difficulty_tier=t,
        topic=f"swap_chain_{n_swaps}_{t}",
        prompt=prompt,
        verify_kind="pure_words" if t == "T0" else "logic",
        verify_meta={"expected": ans_tool, "expected_word": ans_tool, "distractors": distractors, "sub": "swap_chain", "holdout": holdout},
    )


# ===========================================================================
# Family 6: Positional Base-b Packing & Carry Propagation (`grok_carry_base`)
# ===========================================================================

_PACK_ITEMS: tuple[tuple[str, str, str, str, str], ...] = (
    ("brass rivets", "pouch", "pouches", "tray", "trays"),
    ("honey biscuits", "sleeve", "sleeves", "tin", "tins"),
    ("glass marbles", "cup", "cups", "box", "boxes"),
    ("oak pegs", "bundle", "bundles", "rack", "racks"),
    ("silver buttons", "card", "cards", "drawer", "drawers"),
)


def _to_base_digits(n: int, base: int) -> list[int]:
    if n == 0:
        return [0]
    ds: list[int] = []
    while n > 0:
        ds.append(n % base)
        n //= base
    return list(reversed(ds))


def make_grok_carry_base_seed(
    rng: random.Random,
    idx: int,
    *,
    tier: str | None = None,
    holdout: bool = False,
) -> PrimerSeed:
    t = _pick_tier(rng, tier)
    base = rng.choice([4, 5, 6, 8, 10])
    mode = rng.choice(["pack_sum", "base_convert"])
    a, b = 17, 29
    for _ in range(128):
        ca = rng.randint(base + 1, min(base * base * 2 - 1, 95))
        cb = rng.randint(base + 1, min(base * base * 2 - 1, 95))
        key = f"{mode}:b{base}:{ca}:{cb}"
        if is_grok_holdout("grok_carry_base", key, holdout_pct=15) == holdout:
            a, b = ca, cb
            break

    name = rng.choice(_V2_NAMES)
    place = rng.choice(_V2_PLACES)
    item, c1, c1p, c2, c2p = rng.choice(_PACK_ITEMS)
    opening = rng.choice(_V2_OPENINGS)
    digit_rule = (
        "CRITICAL RULE: Write EVERY number as English words and include ZERO numeric digits (0-9) anywhere in the text. "
        if t == "T0"
        else ""
    )

    if mode == "pack_sum":
        # Add two quantities already packed into base-b bundles (c2 = base^2, c1 = base, loose = 1), forcing exact carries!
        a2, r = divmod(a, base * base)
        a1, a0 = divmod(r, base)
        b2, r = divmod(b, base * base)
        b1, b0 = divmod(r, base)
        tot = a + b
        t2, r = divmod(tot, base * base)
        t1, t0 = divmod(r, base)
        ask_tier = rng.choice(["crates", "trays", "loose"])
        if ask_tier == "crates":
            ans_int = t2
            q_label = f"full {c2p} (each holding {int_to_english(base * base)} {item})"
        elif ask_tier == "trays":
            ans_int = t1
            q_label = f"remaining {c1p} (each holding {int_to_english(base)} {item})"
        else:
            ans_int = t0
            q_label = f"loose single {item}"
        ans_str = int_to_english(ans_int) if t == "T0" else str(ans_int)
        distractors = [int_to_english(k) if t == "T0" else str(k) for k in range(max(base, t2 + 3)) if k != ans_int][:5]
        c0_carry, rem0 = divmod(a0 + b0, base)
        c1_carry, rem1 = divmod(a1 + b1 + c0_carry, base)
        prompt = (
            f"Write a crystal-clear plain-English carry-propagation story lesson (210-320 words) at {place} where "
            f"{name} packs {item} in base-{int_to_english(base)} containers: {int_to_english(base)} loose {item} fill one {c1}, "
            f"and {int_to_english(base)} {c1p} fill one {c2}.\n"
            f"First shipment: {int_to_english(a2)} {c2p}, {int_to_english(a1)} {c1p}, and {int_to_english(a0)} loose.\n"
            f"Second shipment: {int_to_english(b2)} {c2p}, {int_to_english(b1)} {c1p}, and {int_to_english(b0)} loose.\n"
            f"Verified carry arithmetic (follow these exact numbers without changing them):\n"
            f"- Loose items: {int_to_english(a0)} + {int_to_english(b0)} = {int_to_english(a0 + b0)} -> carry {int_to_english(c0_carry)} {c1}, leave {int_to_english(rem0)} loose.\n"
            f"- {c1p.capitalize()}: {int_to_english(a1)} + {int_to_english(b1)} + carry {int_to_english(c0_carry)} = {int_to_english(a1 + b1 + c0_carry)} -> carry {int_to_english(c1_carry)} {c2}, leave {int_to_english(rem1)} {c1p}.\n"
            f"- {c2p.capitalize()}: {int_to_english(a2)} + {int_to_english(b2)} + carry {int_to_english(c1_carry)} = {int_to_english(t2)} {c2p}.\n"
            f"Question: After combining both shipments and repacking every full group of {int_to_english(base)}, how many {q_label} are there?\n"
            f"Verified Answer: {ans_str}.\n"
            f"{digit_rule}{opening} Explain each upward carry explicitly and end with:\n"
            f"Final Answer: {ans_str}\n{_V2_BANNED_HINT}"
        )
        return PrimerSeed(
            seed_id=f"gcar_{'val' if holdout else 'tr'}_{t}_{idx}",
            pillar="grok_carry_base",
            difficulty_tier=t,
            topic=f"carry_b{base}_{ask_tier}_{t}",
            prompt=prompt,
            verify_kind="pure_words" if t == "T0" else "math",
            verify_meta={"expected": ans_str, "expected_word": ans_str, "distractors": distractors, "base": base, "a": a, "b": b, "holdout": holdout},
        )

    # base_convert: build exact step-by-step repeated-division trace so the LLM NEVER hallucinates bad division!
    val = a + b
    digits = _to_base_digits(val, base)
    div_steps_w: list[str] = []
    div_steps_d: list[str] = []
    cur_v = val
    step_num = 1
    while cur_v > 0:
        q_v, r_v = divmod(cur_v, base)
        div_steps_w.append(
            f"Step {int_to_english(step_num)}: divide {int_to_english(cur_v)} by {int_to_english(base)} -> "
            f"quotient {int_to_english(q_v)}, remainder {int_to_english(r_v)}."
        )
        div_steps_d.append(f"Step {step_num}: {cur_v} = {q_v} * {base} + {r_v} (remainder {r_v}).")
        cur_v = q_v
        step_num += 1

    if t == "T0":
        d_sum = sum(digits)
        ans_str = int_to_english(d_sum)
        distractors = [int_to_english(k) for k in range(1, d_sum + 5) if k != d_sum][:5]
        rep_words = ", ".join(int_to_english(d) for d in digits)
        prompt = (
            f"Write a crystal-clear plain-English story lesson (210-310 words) at {place} where {name} packs "
            f"{int_to_english(val)} {item} into base-{int_to_english(base)} containers ({int_to_english(base)} per {c1}, "
            f"{int_to_english(base * base)} per {c2}).\n"
            f"Exact verified repeated division by {int_to_english(base)} (use ONLY these exact verified quotients and remainders):\n"
            + "\n".join(div_steps_w)
            + f"\nReading remainders from last to first gives place counts (highest to lowest): {rep_words}.\n"
            f"Sum of those place counts: {' + '.join(int_to_english(d) for d in digits)} = {ans_str}.\n"
            f"Question: What is the sum of the base-{int_to_english(base)} place counts?\n"
            f"{digit_rule}{opening} Follow the verified division trace faithfully, verify by multiplying back, and end with:\n"
            f"Final Answer: {ans_str}\n{_V2_BANNED_HINT}"
        )
        vk = "pure_words"
    else:
        rep_str = "".join(str(d) for d in digits)
        ans_str = rep_str
        distractors = []
        expand_terms = " + ".join(f"{d}*{base}^{len(digits) - 1 - k}" for k, d in enumerate(digits))
        prompt = (
            f"Write a clear base-conversion lesson (210-310 words) converting the decimal number {val} into base {base}.\n"
            f"Exact verified division trace:\n" + "\n".join(div_steps_d) + "\n"
            f"Reading remainders from bottom to top gives {rep_str} (base {base}).\n"
            f"Check: {expand_terms} = {val}.\n"
            f"{opening} Walk through each step cleanly and end with the exact base-{base} numeral on the final line:\n"
            f"Final Answer: {ans_str}\n{_V2_BANNED_HINT}"
        )
        vk = "exact_token"
    return PrimerSeed(
        seed_id=f"gcar_{'val' if holdout else 'tr'}_{t}_{idx}",
        pillar="grok_carry_base",
        difficulty_tier=t,
        topic=f"baseconv_b{base}_{t}",
        prompt=prompt,
        verify_kind=vk,
        verify_meta={"expected": ans_str, "expected_word": ans_str, "distractors": distractors, "base": base, "val": val, "holdout": holdout},
    )


# ===========================================================================
# Unified Dispatcher
# ===========================================================================

_FAMILY_BUILDERS = {
    "grok_mod_arith": make_grok_mod_arith_seed,
    "grok_group_sym": make_grok_group_sym_seed,
    "grok_dyck_stack": make_grok_dyck_stack_seed,
    "grok_fsm_ca": make_grok_fsm_ca_seed,
    "grok_graph_bind": make_grok_graph_bind_seed,
    "grok_carry_base": make_grok_carry_base_seed,
}


def build_grok_seed(
    idx: int,
    *,
    seed: int = 202602,
    family: str | None = None,
    tier: str | None = None,
    holdout: bool = False,
) -> PrimerSeed:
    rng = random.Random(seed * 1_000_003 + idx * 7919)
    if family is None:
        fams = list(GROK_FAMILY_WEIGHTS.keys())
        wts = [GROK_FAMILY_WEIGHTS[f] for f in fams]
        family = rng.choices(fams, weights=wts, k=1)[0]
    return _FAMILY_BUILDERS[family](rng, idx, tier=tier, holdout=holdout)


def build_grok_seed_batch(
    n: int,
    *,
    start_idx: int = 0,
    seed: int = 202602,
    family: str | None = None,
    holdout: bool = False,
) -> list[PrimerSeed]:
    return [
        build_grok_seed(start_idx + i, seed=seed, family=family, holdout=holdout)
        for i in range(n)
    ]
