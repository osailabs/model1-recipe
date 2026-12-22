"""Plain-English UTF-8 Modular Arithmetic Grokking seed & verifier module for RFC 0001.

Constructs dense, algebraically structured cyclic-group (`Z_p`) problems across primes
`p in {7, 11, 13, 17, 19, 23, 29}` (plus `97` for T2) with a deterministic 15% held-out
`(op, p, a, b)` grokking split so we can directly test whether a looped Byte-Patch True-NCM
learns generalizing cyclic circuits in pure UTF-8 English:

- `T0` (Pure English Words, Zero Digits): physical dial/clock/wheel stories written purely in
  Latin English number words (`zero`..`ninety-six`), verified strictly for exact word match &
  zero Arabic digits `0-9`.
- `T1` (English-to-Remainder Bridge): connects physical wrap-around intuition to explicit
  division remainder (`a + b = q*p + r`).
- `T2` (Formal Congruence & Python `%` Handoff): `a op b = r (mod p)` and `(a op b) % p == r`.
"""

from __future__ import annotations

import hashlib
import random
import re
from typing import Any

from experiments.byte_patch_ncm.primer_gen.seeds import (
    _BANNED_PHRASES_HINT,
    _NAMES,
    _OPENING_RULES,
    _PLACES,
    PrimerSeed,
)

GROK_PRIMES: tuple[int, ...] = (7, 11, 13, 17, 19, 23, 29)
GROK_OPS: tuple[str, ...] = ("add", "sub", "mul")

_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_TENS = (
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
)

_CYCLIC_OBJECTS: tuple[tuple[str, str, str], ...] = (
    ("brass gear", "teeth", "clicks clockwise"),
    ("wooden dial", "notches", "steps forward"),
    ("harbor tide wheel", "marks", "ticks ahead"),
    ("circular garden path", "stepping stones", "stones forward"),
    ("observatory ring", "brass pins", "pins clockwise"),
    ("pottery wheel", "painted dots", "dots around"),
    ("music box cylinder", "raised pegs", "pegs forward"),
    ("lighthouse lens drum", "glass panels", "panels clockwise"),
    ("ferry signal dial", "numbered stops", "stops forward"),
    ("loom pattern wheel", "wooden pegs", "pegs ahead"),
)


def int_to_english(n: int) -> str:
    """Exact English words for integers in [0, 999] (pure Latin lowercase + hyphen/space)."""
    if n < 0:
        return "minus " + int_to_english(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, o = divmod(n, 10)
        return _TENS[t] if o == 0 else f"{_TENS[t]}-{_ONES[o]}"
    if n < 1000:
        h, rem = divmod(n, 100)
        return f"{_ONES[h]} hundred" if rem == 0 else f"{_ONES[h]} hundred {int_to_english(rem)}"
    return str(n)


def is_grok_holdout_pair(op: str, p: int, a: int, b: int, holdout_pct: int = 15) -> bool:
    """Deterministic pair-level train/val split so held-out `(op, p, a, b)` NEVER enter train."""
    key = f"osai_mod_grok:{op}:{p}:{a}:{b}".encode()
    h = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little")
    return (h % 100) < holdout_pct


def compute_mod_answer(op: str, p: int, a: int, b: int) -> int:
    if op == "add":
        return (a + b) % p
    if op == "sub":
        return (a - b) % p
    if op == "mul":
        return (a * b) % p
    raise ValueError(f"Unknown op={op!r}")


def _sample_pair(rng: random.Random, *, holdout: bool, tier: str) -> tuple[str, int, int, int]:
    # T0 uses primes <= 29 so all English number words stay crisp & natural; T2 also samples p=97
    primes = GROK_PRIMES if tier != "T2" else (*GROK_PRIMES, 97)
    for _ in range(128):
        p = rng.choice(primes)
        op = rng.choice(GROK_OPS if tier != "T0" else ("add", "sub", "mul"))
        if tier == "T0" and op == "mul" and p > 19:
            p = rng.choice((7, 11, 13, 17, 19))
        a = rng.randint(0, p - 1)
        b = rng.randint(1, p - 1)
        if is_grok_holdout_pair(op, p, a, b) == holdout:
            return op, p, a, b
    return "add", 13, 5, 11


def make_mod_arith_seed(
    rng: random.Random,
    idx: int,
    *,
    tier: str | None = None,
    holdout: bool = False,
) -> PrimerSeed:
    """Create one verified plain-English UTF-8 modular arithmetic seed (train or held-out grok eval)."""
    if tier is None:
        tier = rng.choices(["T0", "T1", "T2"], weights=[0.40, 0.35, 0.25], k=1)[0]

    op, p, a, b = _sample_pair(rng, holdout=holdout, tier=tier)
    ans = compute_mod_answer(op, p, a, b)
    name = rng.choice(_NAMES)
    name2 = rng.choice([n for n in _NAMES if n != name])
    place = rng.choice(_PLACES)
    open_rule = rng.choice(_OPENING_RULES)
    obj_name, unit_name, step_phrase = rng.choice(_CYCLIC_OBJECTS)

    if tier == "T0":
        # Pure Latin English words, ZERO Arabic digits 0-9!
        p_w = int_to_english(p)
        pm1_w = int_to_english(p - 1)
        a_w = int_to_english(a)
        b_w = int_to_english(b)
        ans_w = int_to_english(ans)
        if op == "add":
            raw_sum = a + b
            wrap_note = (
                f"Moving from {a_w} by {b_w} reaches {int_to_english(raw_sum)}, "
                + (
                    f"which wraps past one full circle of {p_w} to land on {ans_w}."
                    if raw_sum >= p
                    else f"which stays below {p_w} and lands directly on {ans_w}."
                )
            )
            skeleton = (
                f"{name} inspects a {obj_name} at {place} with {p_w} {unit_name} labeled zero through {pm1_w}. "
                f"Starting at {a_w}, {name} advances {b_w} {step_phrase}. {wrap_note} Exact word answer: {ans_w}."
            )
        elif op == "sub":
            raw_diff = a - b
            wrap_note = (
                f"Stepping backward {b_w} from {a_w} passes zero, so adding one full circle of {p_w} lands on {ans_w}."
                if raw_diff < 0
                else f"Stepping backward {b_w} from {a_w} stays on the dial and lands directly on {ans_w}."
            )
            skeleton = (
                f"{name} turns a {obj_name} at {place} with {p_w} {unit_name} labeled zero through {pm1_w}. "
                f"Starting at {a_w}, {name} steps backward {b_w} {unit_name}. {wrap_note} Exact word answer: {ans_w}."
            )
        else:
            raw_prod = a * b
            q, _r = divmod(raw_prod, p)
            skeleton = (
                f"{name} and {name2} count repeated jumps on a {obj_name} at {place} with {p_w} {unit_name} labeled zero through {pm1_w}. "
                f"Starting from zero, they make {a_w} equal jumps of {b_w} {unit_name} each, traveling {int_to_english(raw_prod)} {unit_name} in total. "
                f"Removing {int_to_english(q)} full circles of {p_w} leaves {ans_w}. Exact word answer: {ans_w}."
            )

        prompt = (
            f"Write a vivid, crystal-clear plain-English story lesson (150-220 words) about cyclic wrap-around arithmetic "
            f"based on this exact verified problem:\n"
            f"{skeleton}\n"
            f"CRITICAL RULE: Write EVERY number purely in English words (like 'seven' or 'twenty-three') and use ZERO numeric digits (0-9) anywhere in the entire text. "
            f"{open_rule} End with a final line formatted exactly as: Final Answer: {ans_w}\n"
            f"{_BANNED_PHRASES_HINT}"
        )
        return PrimerSeed(
            seed_id=f"mod_{'val' if holdout else 'tr'}_{tier}_{idx}",
            pillar="mod_arith",
            difficulty_tier=tier,
            topic=f"mod_{op}_p{p}_words",
            prompt=prompt,
            verify_kind="mod_words",
            verify_meta={
                "expected_word": ans_w,
                "expected_int": ans,
                "op": op,
                "p": p,
                "a": a,
                "b": b,
                "holdout": holdout,
            },
        )

    if tier == "T1":
        if op == "add":
            raw = a + b
            q = raw // p
            skeleton = (
                f"A {obj_name} at {place} has {p} {unit_name} numbered 0 through {p - 1}. "
                f"{name} starts at position {a} and moves forward {b} {step_phrase}. "
                f"Plain total = {a} + {b} = {raw}. Divide by {p}: {raw} = {q} * {p} + {ans}, so the remainder (new position) is {ans}."
            )
        elif op == "sub":
            raw = a - b
            skeleton = (
                f"A {obj_name} at {place} has {p} {unit_name} numbered 0 through {p - 1}. "
                f"{name} starts at position {a} and steps backward {b} {unit_name}. "
                f"Raw difference = {a} - {b} = {raw}. "
                + (
                    f"Because {raw} is negative, add one full cycle of {p}: {raw} + {p} = {ans}."
                    if raw < 0
                    else f"Since {raw} is already between 0 and {p - 1}, the position is {ans}."
                )
            )
        else:
            raw = a * b
            q = raw // p
            skeleton = (
                f"A {obj_name} at {place} has {p} {unit_name} numbered 0 through {p - 1}. "
                f"Starting at 0, {name} makes {a} equal turns of {b} {unit_name} each. "
                f"Total steps = {a} * {b} = {raw}. Full cycles of {p}: {q} * {p} = {q * p}. Remainder = {raw} - {q * p} = {ans}."
            )
        prompt = (
            f"Write a clear plain-English math lesson (170-260 words) bridging a physical wheel/clock story into modular remainder arithmetic:\n"
            f"{skeleton}\n"
            f"{open_rule} Explain why full turns of {p} bring you back to the same spot before computing the remainder cleanly. "
            f"End with a clear final line formatted exactly as: Final Answer: {ans}\n"
            f"{_BANNED_PHRASES_HINT}"
        )
        return PrimerSeed(
            seed_id=f"mod_{'val' if holdout else 'tr'}_{tier}_{idx}",
            pillar="mod_arith",
            difficulty_tier=tier,
            topic=f"mod_{op}_p{p}_bridge",
            prompt=prompt,
            verify_kind="math",
            verify_meta={
                "expected": str(ans),
                "op": op,
                "p": p,
                "a": a,
                "b": b,
                "holdout": holdout,
            },
        )

    # T2: Formal congruence & Python `%` handoff
    sym = {"add": "+", "sub": "-", "mul": "*"}[op]
    raw = a + b if op == "add" else (a - b if op == "sub" else a * b)
    q = raw // p
    skeleton = (
        f"Compute ({a} {sym} {b}) mod {p}. "
        f"Exact integer value before reduction: {a} {sym} {b} = {raw}. "
        f"Euclidean division by {p}: {raw} = ({q}) * {p} + {ans} with 0 <= {ans} < {p}. "
        f"Therefore {a} {sym} {b} = {ans} (mod {p}), matching Python's `({a} {sym} {b}) % {p} == {ans}`."
    )
    prompt = (
        f"Write a crisp, high-clarity plain-English modular arithmetic mini-lesson (200-300 words) solving this exact problem:\n"
        f"{skeleton}\n"
        f"{open_rule} Explain the cyclic group intuition (wrapping around modulo {p}), check the quotient-remainder identity, "
        f"and show the one-line Python `%` verification. End with a clear final line formatted exactly as: Final Answer: {ans}\n"
        f"{_BANNED_PHRASES_HINT}"
    )
    return PrimerSeed(
        seed_id=f"mod_{'val' if holdout else 'tr'}_{tier}_{idx}",
        pillar="mod_arith",
        difficulty_tier=tier,
        topic=f"mod_{op}_p{p}_formal",
        prompt=prompt,
        verify_kind="math",
        verify_meta={
            "expected": str(ans),
            "op": op,
            "p": p,
            "a": a,
            "b": b,
            "holdout": holdout,
        },
    )


def verify_mod_words_doc(text: str, expected_word: str) -> tuple[bool, str]:
    """Verify pure-English T0 modular arithmetic: zero digits 0-9 AND exact word answer."""
    if re.search(r"[0-9]", text):
        return False, "contains_arabic_digit"
    matches = list(re.finditer(r"Final\s+Answer\s*:\s*([^\n]+)", text, flags=re.IGNORECASE))
    if not matches:
        return False, "missing_final_answer_line"
    ans_line = matches[-1].group(1).strip().strip("*`_.").lower()
    exp_l = expected_word.strip().lower()
    # Accept hyphen or space variant (e.g. 'twenty-three' or 'twenty three')
    exp_alt = exp_l.replace("-", " ")
    if (
        ans_line in (exp_l, exp_alt)
        or re.search(rf"\b{re.escape(exp_l)}\b", ans_line)
        or re.search(rf"\b{re.escape(exp_alt)}\b", ans_line)
    ):
        return True, "ok"
    return False, f"mod_word_mismatch:got={ans_line!r},exp={exp_l!r}"


def build_mod_arith_seed_batch(
    n: int,
    *,
    start_idx: int = 0,
    seed: int = 202699,
    holdout: bool = False,
    tier: str | None = None,
) -> list[PrimerSeed]:
    """Deterministically generate `n` plain-English modular arithmetic grokking seeds."""
    rng = random.Random(seed + start_idx * 9973 + (1 if holdout else 0) * 1000003)
    return [make_mod_arith_seed(rng, start_idx + i, tier=tier, holdout=holdout) for i in range(n)]


def build_mod_grok_eval_prompts(per_tier: int = 40, seed: int = 202699) -> list[dict[str, Any]]:
    """Build deterministic unseen `(op, p, a, b)` grokking eval prompts across T0 words & T1/T2 digits."""
    rng = random.Random(seed + 777777)
    out: list[dict[str, Any]] = []
    for tier in ("T0_words", "T2_digits"):
        for _ in range(per_tier):
            op, p, a, b = _sample_pair(rng, holdout=True, tier="T0" if tier == "T0_words" else "T2")
            ans = compute_mod_answer(op, p, a, b)
            if tier == "T0_words":
                op_phrase = {
                    "add": f"starting at {int_to_english(a)} and stepping forward {int_to_english(b)}",
                    "sub": f"starting at {int_to_english(a)} and stepping backward {int_to_english(b)}",
                    "mul": f"making {int_to_english(a)} jumps of {int_to_english(b)} from zero",
                }[op]
                prompt = (
                    f"On a wheel with {int_to_english(p)} notches labeled zero through {int_to_english(p - 1)}, "
                    f"{op_phrase} lands on notch:\nFinal Answer:"
                )
                gold = int_to_english(ans)
            else:
                sym = {"add": "+", "sub": "-", "mul": "*"}[op]
                prompt = f"Compute ({a} {sym} {b}) mod {p}.\nFinal Answer:"
                gold = str(ans)
            out.append({"tier": tier, "op": op, "p": p, "a": a, "b": b, "prompt": prompt, "gold": gold})
    return out
