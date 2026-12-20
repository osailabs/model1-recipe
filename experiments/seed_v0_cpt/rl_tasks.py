"""Multi-domain verifiable RLVR task suite & Cold-Start CoT generators for Model 1.

Domains (strictly separated train vs. held-out test splits):
  1. Math (`math`):
       - Programmatic curriculum (`math_arith`, `math_expr`, `math_algebra`, `math_word`)
       - Real HF `openai/gsm8k` (train + held-out test)
       - Real HF `DigitalLearningGmbH/MATH-lighteval` Level 1-3 (train + held-out test)
  2. Python Code Execution (`code`):
       - Real HF `google-research-datasets/mbpp` (train + held-out test, unit-tested)
       - Programmatic parameterized Python synthesis tasks (`code_synth`, 4 assertions each)
  3. Science Reasoning (`science`):
       - Real HF `allenai/ai2_arc` (`ARC-Easy`, `ARC-Challenge`) & `allenai/sciq`
  4. Formal Logic & Algorithmic Tracing (`logic`):
       - Programmatic Boolean logic (`logic_bool`), sequence deduction (`logic_seq`),
         and Python state tracing (`logic_trace`)
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from experiments.seed_v0_cpt.tokenizer import Model1Tokenizer64K
from model1.rl.envs.verifiers import extract_boxed

# ---------------------------------------------------------------------------
# Unified Native Chat + <think> Prompt Formatting
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RLTask:
    """Single verifiable RLVR task with optional Cold-Start reference CoT solution."""

    task_id: str
    domain: str  # math | code | science | logic
    subtask: str
    difficulty: int  # 1 (easy) .. 3 (hard)
    prompt: str
    answer: str
    reference_cot: str = ""
    tests: tuple[str, ...] = ()
    setup_code: str = ""
    fn_header: str = ""
    valid_letters: tuple[str, ...] = ("A", "B", "C", "D")
    extra: dict[str, Any] = field(default_factory=dict)

    def verifier_metadata(self, response_text: str) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "subtask": self.subtask,
            "response_text": response_text,
            "answer": self.answer,
            "tests": list(self.tests),
            "setup_code": self.setup_code,
            "fn_header": self.fn_header,
            "valid_letters": self.valid_letters,
        }


def encode_prompt_tokens(tok: Model1Tokenizer64K, prompt_text: str) -> list[int]:
    """Encode a user task into Model-1 native `<|im_start|>...<|im_end|><|im_start|>assistant\\n<think>\\n`."""
    im_start = int(tok.special_tokens["<|im_start|>"])
    im_end = int(tok.special_tokens["<|im_end|>"])
    think_open = int(tok.special_tokens["<think>"])
    return [
        im_start,
        *tok.encode_ordinary("user\n" + prompt_text.strip()),
        im_end,
        *tok.encode_ordinary("\n"),
        im_start,
        *tok.encode_ordinary("assistant\n"),
        think_open,
        *tok.encode_ordinary("\n"),
    ]


def encode_sft_example(tok: Model1Tokenizer64K, task: RLTask) -> tuple[list[int], int]:
    """Encode `(full_token_ids, prompt_len)` for Cold-Start RFT on a verified reasoning trace."""
    prompt_ids = encode_prompt_tokens(tok, task.prompt)
    think_close = int(tok.special_tokens["</think>"])
    im_end = int(tok.special_tokens["<|im_end|>"])

    cot = task.reference_cot.strip()
    if task.domain == "code":
        resp_ids = [
            *tok.encode_ordinary(cot + "\n"),
            think_close,
            *tok.encode_ordinary(f"\n```python\n{task.answer.strip()}\n```"),
            im_end,
        ]
    else:
        resp_ids = [
            *tok.encode_ordinary(cot + "\n"),
            think_close,
            *tok.encode_ordinary(f"\n#### {task.answer.strip()}"),
            im_end,
        ]
    return prompt_ids + resp_ids, len(prompt_ids)


def decode_generated_response(tok: Model1Tokenizer64K, response_ids: list[int]) -> str:
    """Decode generated tokens and re-attach the prompt's opening `<think>\\n` tag."""
    im_end = int(tok.special_tokens["<|im_end|>"])
    eod = int(tok.eod_id)
    trimmed: list[int] = []
    for tid in response_ids:
        if tid in (im_end, eod):
            break
        trimmed.append(int(tid))
    return "<think>\n" + tok.decode(trimmed)


# ---------------------------------------------------------------------------
# 1. Programmatic Math Curriculum (Infinite Non-Memorizable Problems + CoT)
# ---------------------------------------------------------------------------


def _gen_math_arith(rng: random.Random, idx: int, difficulty: int) -> RLTask:
    op = rng.choice(["add", "sub", "mul", "div"])
    if difficulty == 1:
        if op == "add":
            a, b = rng.randint(12, 99), rng.randint(12, 99)
            a10, a1 = divmod(a, 10)
            b10, b1 = divmod(b, 10)
            ans = a + b
            cot = (
                f"Break into tens and ones: {a} = {a10 * 10} + {a1} and {b} = {b10 * 10} + {b1}.\n"
                f"Tens: {a10 * 10} + {b10 * 10} = {(a10 + b10) * 10}.\n"
                f"Ones: {a1} + {b1} = {a1 + b1}.\n"
                f"Total: {(a10 + b10) * 10} + {a1 + b1} = {ans}."
            )
            q = f"Compute {a} + {b}."
        elif op == "sub":
            a = rng.randint(40, 199)
            b = rng.randint(11, a - 1)
            b10, b1 = divmod(b, 10)
            mid = a - b10 * 10
            ans = a - b
            cot = (
                f"Subtract tens first: {a} - {b10 * 10} = {mid}.\n"
                f"Then subtract ones: {mid} - {b1} = {ans}."
            )
            q = f"Compute {a} - {b}."
        elif op == "mul":
            a = rng.randint(12, 49)
            b = rng.randint(3, 9)
            a10, a1 = divmod(a, 10)
            ans = a * b
            cot = (
                f"Split {a} = {a10 * 10} + {a1}.\n"
                f"{a10 * 10} * {b} = {a10 * 10 * b}, and {a1} * {b} = {a1 * b}.\n"
                f"Sum: {a10 * 10 * b} + {a1 * b} = {ans}."
            )
            q = f"Compute {a} * {b}."
        else:
            b = rng.randint(3, 12)
            ans = rng.randint(6, 45)
            a = b * ans
            cot = f"Check {b} * {ans} = {a}, so {a} / {b} = {ans}."
            q = f"Compute {a} / {b}."
    else:
        if op == "add":
            a, b = rng.randint(125, 989), rng.randint(125, 989)
            ans = a + b
            a100, ar = divmod(a, 100)
            b100, br = divmod(b, 100)
            cot = (
                f"Hundreds: {a100 * 100} + {b100 * 100} = {(a100 + b100) * 100}.\n"
                f"Remainder: {ar} + {br} = {ar + br}.\n"
                f"Total: {(a100 + b100) * 100} + {ar + br} = {ans}."
            )
            q = f"Compute {a} + {b}."
        elif op == "sub":
            a = rng.randint(250, 999)
            b = rng.randint(105, a - 12)
            ans = a - b
            b100, br = divmod(b, 100)
            m1 = a - b100 * 100
            cot = f"Subtract hundreds: {a} - {b100 * 100} = {m1}.\nThen {m1} - {br} = {ans}."
            q = f"Compute {a} - {b}."
        elif op == "mul":
            a = rng.randint(14, 89)
            b = rng.randint(12, 49)
            b10, b1 = divmod(b, 10)
            p1, p2 = a * b10 * 10, a * b1
            ans = a * b
            cot = (
                f"Split {b} = {b10 * 10} + {b1}.\n"
                f"{a} * {b10 * 10} = {p1}.\n"
                f"{a} * {b1} = {p2}.\n"
                f"Total: {p1} + {p2} = {ans}."
            )
            q = f"Compute {a} * {b}."
        else:
            b = rng.randint(7, 24)
            ans = rng.randint(15, 79)
            a = b * ans
            q10 = (ans // 10) * 10
            rem = a - b * q10
            cot = (
                f"{b} * {q10} = {b * q10}, leaving {a} - {b * q10} = {rem}.\n"
                f"{rem} / {b} = {ans - q10}.\n"
                f"Total quotient: {q10} + {ans - q10} = {ans}."
            )
            q = f"Compute {a} / {b}."

    return RLTask(
        task_id=f"arith_{idx}",
        domain="math",
        subtask="math_arith",
        difficulty=difficulty,
        prompt=f"{q} Give only the final number after ####.",
        answer=str(ans),
        reference_cot=cot,
    )


def _gen_math_expr(rng: random.Random, idx: int, difficulty: int) -> RLTask:
    kind = rng.choice(["order_ops", "percent", "fraction", "mod"])
    if kind == "order_ops":
        a = rng.randint(2, 12 if difficulty == 1 else 25)
        b = rng.randint(3, 25 if difficulty == 1 else 60)
        c = rng.randint(2, 20 if difficulty == 1 else 45)
        d = rng.randint(1, 30 if difficulty == 1 else 90)
        inner = b + c
        prod = a * inner
        ans = prod - d
        q = f"Evaluate the expression: {a} * ({b} + {c}) - {d}."
        cot = (
            f"First compute inside parentheses: {b} + {c} = {inner}.\n"
            f"Multiply: {a} * {inner} = {prod}.\n"
            f"Subtract: {prod} - {d} = {ans}."
        )
        ans_str = str(ans)
    elif kind == "percent":
        pct = rng.choice([10, 15, 20, 25, 30, 40, 50, 60, 75, 80])
        step = 20 if pct % 5 == 0 else 100
        base = rng.randint(2, 25 if difficulty == 1 else 60) * step
        ans = (base * pct) // 100
        q = f"What is {pct}% of {base}?"
        cot = f"{pct}% of {base} = ({pct} / 100) * {base} = {base * pct} / 100 = {ans}."
        ans_str = str(ans)
    elif kind == "fraction":
        d1 = rng.choice([2, 3, 4, 5, 6, 8, 10])
        d2 = rng.choice([2, 3, 4, 5, 6, 8, 10])
        n1 = rng.randint(1, d1 - 1)
        n2 = rng.randint(1, d2 - 1)
        f1 = Fraction(n1, d1)
        f2 = Fraction(n2, d2)
        op_s = rng.choice(["+", "-"])
        res = f1 + f2 if op_s == "+" else f1 - f2
        lcm = math.lcm(d1, d2)
        m1 = n1 * (lcm // d1)
        m2 = n2 * (lcm // d2)
        num_c = m1 + m2 if op_s == "+" else m1 - m2
        q = f"Compute the simplified fraction: {n1}/{d1} {op_s} {n2}/{d2}."
        ans_str = str(res.numerator) if res.denominator == 1 else f"{res.numerator}/{res.denominator}"
        cot = (
            f"Common denominator of {d1} and {d2} is {lcm}.\n"
            f"{n1}/{d1} = {m1}/{lcm} and {n2}/{d2} = {m2}/{lcm}.\n"
            f"{m1}/{lcm} {op_s} {m2}/{lcm} = {num_c}/{lcm}, which simplifies to {ans_str}."
        )
    else:
        a = rng.randint(15, 95)
        b = rng.randint(4, 29)
        m = rng.randint(5, 19)
        ra, rb = a % m, b % m
        ans = (a * b) % m
        q = f"Find the remainder when {a} * {b} is divided by {m}."
        cot = (
            f"{a} mod {m} = {ra}, and {b} mod {m} = {rb}.\n"
            f"({ra} * {rb}) mod {m} = {ra * rb} mod {m} = {ans}."
        )
        ans_str = str(ans)

    return RLTask(
        task_id=f"expr_{idx}",
        domain="math",
        subtask="math_expr",
        difficulty=difficulty,
        prompt=f"{q} Put the final answer after ####.",
        answer=ans_str,
        reference_cot=cot,
    )


def _gen_math_algebra(rng: random.Random, idx: int, difficulty: int) -> RLTask:
    kind = rng.choice(["lin1", "lin2", "sys2", "rect"])
    if kind == "lin1" or difficulty == 1:
        a = rng.randint(2, 12)
        x = rng.randint(-15, 25)
        b = rng.randint(-30, 30)
        c = a * x + b
        b_txt = f"+ {b}" if b >= 0 else f"- {abs(b)}"
        q = f"Solve for x: {a}x {b_txt} = {c}."
        rhs = c - b
        cot = (
            f"Isolate {a}x: {a}x = {c} - ({b}) = {rhs}.\n"
            f"Divide by {a}: x = {rhs} / {a} = {x}."
        )
        ans = x
    elif kind == "lin2":
        a = rng.randint(4, 15)
        c = rng.randint(1, a - 1)
        x = rng.randint(-12, 20)
        b = rng.randint(-25, 25)
        d = (a - c) * x + b
        b_txt = f"+ {b}" if b >= 0 else f"- {abs(b)}"
        d_txt = f"+ {d}" if d >= 0 else f"- {abs(d)}"
        q = f"Solve for x: {a}x {b_txt} = {c}x {d_txt}."
        coef = a - c
        rhs = d - b
        cot = (
            f"Move x terms to the left: ({a} - {c})x = {d} - ({b}).\n"
            f"{coef}x = {rhs}.\n"
            f"Divide by {coef}: x = {rhs} / {coef} = {x}."
        )
        ans = x
    elif kind == "sys2":
        x = rng.randint(2, 25)
        y = rng.randint(1, 20)
        s = x + y
        diff = x - y
        ask = rng.choice(["x", "y"])
        q = f"If x + y = {s} and x - y = {diff}, what is {ask}?"
        if ask == "x":
            ans = x
            cot = f"Add the equations: 2x = {s} + ({diff}) = {s + diff}, so x = {x}."
        else:
            ans = y
            cot = (
                f"Add the equations: 2x = {s + diff}, so x = {x}.\n"
                f"Then y = {s} - {x} = {y}."
            )
    else:
        w = rng.randint(4, 25)
        extra = rng.randint(2, 15)
        length = w + extra
        perim = 2 * (length + w)
        area = length * w
        q = (
            f"A rectangle has perimeter {perim}. Its length is {extra} more than its width. "
            "What is its area?"
        )
        cot = (
            f"Half the perimeter is length + width = {perim} / 2 = {length + w}.\n"
            f"With length = width + {extra}: 2 * width + {extra} = {length + w}, so 2 * width = {2 * w}, width = {w}.\n"
            f"Length = {w} + {extra} = {length}. Area = {length} * {w} = {area}."
        )
        ans = area

    return RLTask(
        task_id=f"alg_{idx}",
        domain="math",
        subtask="math_algebra",
        difficulty=difficulty,
        prompt=f"{q} Give the final numeric answer after ####.",
        answer=str(ans),
        reference_cot=cot,
    )


def _gen_math_word(rng: random.Random, idx: int, difficulty: int) -> RLTask:
    names = ["Maya", "Liam", "Noah", "Ava", "Zoe", "Eli", "Nora", "Owen", "Kira", "Sam"]
    items = ["notebooks", "apples", "markers", "books", "tickets", "boxes", "bottles", "stickers"]
    name = rng.choice(names)
    item = rng.choice(items)
    tmpl = rng.randint(0, 3)

    if tmpl == 0:
        n1 = rng.randint(3, 14)
        p1 = rng.randint(2, 15)
        n2 = rng.randint(2, 10)
        p2 = rng.randint(3, 12)
        paid = ((n1 * p1 + n2 * p2) // 10 + rng.randint(2, 6)) * 10
        cost = n1 * p1 + n2 * p2
        ans = paid - cost
        q = (
            f"{name} buys {n1} {item} at ${p1} each and {n2} pens at ${p2} each. "
            f"If {name} pays with ${paid}, how many dollars of change does {name} receive?"
        )
        cot = (
            f"Cost of {item}: {n1} * {p1} = {n1 * p1}.\n"
            f"Cost of pens: {n2} * {p2} = {n2 * p2}.\n"
            f"Total cost: {n1 * p1} + {n2 * p2} = {cost}.\n"
            f"Change: {paid} - {cost} = {ans}."
        )
    elif tmpl == 1:
        speed1 = rng.randint(35, 75)
        t1 = rng.randint(2, 5)
        speed2 = rng.randint(25, 65)
        t2 = rng.randint(2, 5)
        d1, d2 = speed1 * t1, speed2 * t2
        ans = d1 + d2
        q = (
            f"A train travels at {speed1} km/h for {t1} hours and then at {speed2} km/h for "
            f"{t2} hours. What is the total distance traveled in km?"
        )
        cot = (
            f"First leg: {speed1} * {t1} = {d1} km.\n"
            f"Second leg: {speed2} * {t2} = {d2} km.\n"
            f"Total distance: {d1} + {d2} = {ans} km."
        )
    elif tmpl == 2:
        start = rng.randint(25, 120)
        sold = rng.randint(5, start - 5)
        bought = rng.randint(10, 60)
        packs = rng.randint(2, 6)
        per_pack = rng.randint(4, 12)
        after_sell = start - sold
        added = bought + packs * per_pack
        ans = after_sell + added
        q = (
            f"A shop starts with {start} {item}. It sells {sold}, then receives {bought} loose "
            f"{item} plus {packs} packs of {per_pack} {item} each. How many {item} are in the shop now?"
        )
        cot = (
            f"After selling: {start} - {sold} = {after_sell}.\n"
            f"From packs: {packs} * {per_pack} = {packs * per_pack}.\n"
            f"Total added: {bought} + {packs * per_pack} = {added}.\n"
            f"Final count: {after_sell} + {added} = {ans}."
        )
    else:
        groups = rng.randint(3, 9)
        each = rng.randint(6, 24)
        extra = rng.randint(4, 30)
        total = groups * each + extra
        share_k = rng.randint(2, 5)
        # Ensure divisible
        rem_adj = total % share_k
        extra += (share_k - rem_adj) % share_k
        total = groups * each + extra
        ans = total // share_k
        q = (
            f"{name} packs {groups} crates with {each} {item} in each crate, and has {extra} extra "
            f"{item}. All the {item} are then split equally among {share_k} teams. "
            f"How many {item} does each team get?"
        )
        cot = (
            f"In crates: {groups} * {each} = {groups * each}.\n"
            f"Total {item}: {groups * each} + {extra} = {total}.\n"
            f"Per team: {total} / {share_k} = {ans}."
        )

    return RLTask(
        task_id=f"word_{idx}",
        domain="math",
        subtask="math_word",
        difficulty=difficulty,
        prompt=f"{q} Solve step by step and give the final number after ####.",
        answer=str(ans),
        reference_cot=cot,
    )


def build_atomic_math_tasks(n: int, *, seed: int) -> list[RLTask]:
    """Rung-0 atomic arithmetic & 1-step algebra launchpad for Difficulty-RP curriculum."""
    rng = random.Random(seed)
    out: list[RLTask] = []
    for i in range(n):
        op = i % 5
        if op == 0:
            a, b = rng.randint(2, 29), rng.randint(2, 19)
            ans = a + b
            q = f"Compute {a} + {b}."
            cot = f"{a} + {b} = {ans}."
        elif op == 1:
            a = rng.randint(10, 49)
            b = rng.randint(1, a - 1)
            ans = a - b
            q = f"Compute {a} - {b}."
            cot = f"{a} - {b} = {ans}."
        elif op == 2:
            a, b = rng.randint(2, 12), rng.randint(2, 9)
            ans = a * b
            q = f"Compute {a} * {b}."
            cot = f"{a} * {b} = {ans}."
        elif op == 3:
            b = rng.randint(2, 9)
            ans = rng.randint(2, 12)
            a = b * ans
            q = f"Compute {a} / {b}."
            cot = f"{b} * {ans} = {a}, so {a} / {b} = {ans}."
        else:
            a = rng.randint(2, 9)
            b = rng.randint(2, 9)
            c = rng.randint(1, 15)
            ans = a * b + c
            q = f"Evaluate {a} * {b} + {c}."
            cot = f"First {a} * {b} = {a * b}. Then {a * b} + {c} = {ans}."
        out.append(
            RLTask(
                task_id=f"atomic_{i}",
                domain="math",
                subtask="math_atomic",
                difficulty=1,
                prompt=f"{q} Give only the final number after ####.",
                answer=str(ans),
                reference_cot=cot,
            )
        )
    return out


def build_programmatic_math_tasks(n: int, *, seed: int, difficulty: int = 2) -> list[RLTask]:
    rng = random.Random(seed)
    out: list[RLTask] = []
    gens = [_gen_math_arith, _gen_math_expr, _gen_math_algebra, _gen_math_word]
    for i in range(n):
        d = difficulty if difficulty in (1, 2, 3) else rng.choice([1, 2, 3])
        fn = gens[i % len(gens)]
        out.append(fn(rng, i, d))
    return out


# ---------------------------------------------------------------------------
# 2. Programmatic Formal Logic, Sequences & Python State Tracing
# ---------------------------------------------------------------------------


def _gen_logic_bool(rng: random.Random, idx: int, difficulty: int) -> RLTask:
    a, b, c = rng.choice([True, False]), rng.choice([True, False]), rng.choice([True, False])
    op1 = rng.choice(["and", "or"])
    op2 = rng.choice(["and", "or"])
    neg_b = rng.choice([True, False])
    neg_c = rng.choice([True, False])
    b_val = (not b) if neg_b else b
    c_val = (not c) if neg_c else c
    left = (a and b_val) if op1 == "and" else (a or b_val)
    ans = (left and c_val) if op2 == "and" else (left or c_val)

    b_expr = f"(not {b})" if neg_b else str(b)
    c_expr = f"(not {c})" if neg_c else str(c)
    expr = f"({a} {op1} {b_expr}) {op2} {c_expr}"
    cot = (
        f"Evaluate inner parts: {b_expr} = {b_val}, {c_expr} = {c_val}.\n"
        f"Left side: {a} {op1} {b_val} = {left}.\n"
        f"Final: {left} {op2} {c_val} = {ans}."
    )
    return RLTask(
        task_id=f"bool_{idx}",
        domain="logic",
        subtask="logic_bool",
        difficulty=difficulty,
        prompt=f"Evaluate the Boolean expression: {expr}. Answer True or False after ####.",
        answer=str(ans),
        reference_cot=cot,
    )


def _gen_logic_seq(rng: random.Random, idx: int, difficulty: int) -> RLTask:
    kind = rng.choice(["arith", "quad", "fib", "alt"])
    if kind == "arith":
        a0 = rng.randint(-10, 25)
        d = rng.randint(2, 13) * rng.choice([1, -1])
        seq = [a0 + i * d for i in range(6)]
        cot = (
            f"Consecutive differences are all {d}: "
            f"{seq[1]}-{seq[0]}={d}, {seq[2]}-{seq[1]}={d}.\n"
            f"Next term: {seq[4]} + ({d}) = {seq[5]}."
        )
    elif kind == "quad":
        a = rng.randint(1, 3)
        b = rng.randint(-3, 5)
        c = rng.randint(-5, 10)
        seq = [a * i * i + b * i + c for i in range(1, 7)]
        d1 = [seq[i + 1] - seq[i] for i in range(4)]
        d2 = d1[1] - d1[0]
        next_diff = d1[-1] + d2
        cot = (
            f"First differences: {d1}. Second difference is constant: {d2}.\n"
            f"Next difference: {d1[-1]} + {d2} = {next_diff}.\n"
            f"Next term: {seq[4]} + {next_diff} = {seq[5]}."
        )
    elif kind == "fib":
        x0 = rng.randint(1, 7)
        x1 = rng.randint(2, 9)
        seq = [x0, x1]
        for _ in range(4):
            seq.append(seq[-1] + seq[-2])
        cot = (
            f"Each term is the sum of the previous two: "
            f"{seq[0]}+{seq[1]}={seq[2]}, {seq[1]}+{seq[2]}={seq[3]}, {seq[2]}+{seq[3]}={seq[4]}.\n"
            f"Next term: {seq[3]} + {seq[4]} = {seq[5]}."
        )
    else:
        a0 = rng.randint(1, 15)
        d1 = rng.randint(2, 9)
        d2 = -rng.randint(1, d1 - 1)
        seq = [a0]
        for i in range(5):
            seq.append(seq[-1] + (d1 if i % 2 == 0 else d2))
        next_step = d1 if 4 % 2 == 0 else d2
        cot = (
            f"Differences alternate +{d1} and {d2}.\n"
            f"After {seq[4]}, apply {next_step:+d}: {seq[4]} + ({next_step}) = {seq[5]}."
        )

    shown = ", ".join(str(v) for v in seq[:5])
    return RLTask(
        task_id=f"seq_{idx}",
        domain="logic",
        subtask="logic_seq",
        difficulty=difficulty,
        prompt=f"Find the next number in the sequence: {shown}, ? Give only the number after ####.",
        answer=str(seq[5]),
        reference_cot=cot,
    )


def _gen_logic_trace(rng: random.Random, idx: int, difficulty: int) -> RLTask:
    init = rng.randint(1, 10)
    k = rng.randint(2, 5)
    mod_v = rng.choice([2, 3])
    add_even = rng.randint(2, 7)
    sub_odd = rng.randint(1, 4)
    n_iter = rng.randint(4, 6 if difficulty >= 2 else 5)

    x = init
    steps = [f"Start: x = {x}."]
    for i in range(1, n_iter + 1):
        if i % mod_v == 0:
            x = x + add_even
            steps.append(f"i={i} ({i}%{mod_v}==0): x = {x}.")
        else:
            x = x * k - sub_odd if difficulty >= 3 and i == 2 else x + (i - sub_odd)
            steps.append(f"i={i} (else): x = {x}.")

    if difficulty >= 3:
        code = (
            f"x = {init}\n"
            f"for i in range(1, {n_iter + 1}):\n"
            f"    if i % {mod_v} == 0:\n"
            f"        x += {add_even}\n"
            f"    elif i == 2:\n"
            f"        x = x * {k} - {sub_odd}\n"
            f"    else:\n"
            f"        x += i - {sub_odd}"
        )
    else:
        code = (
            f"x = {init}\n"
            f"for i in range(1, {n_iter + 1}):\n"
            f"    if i % {mod_v} == 0:\n"
            f"        x += {add_even}\n"
            f"    else:\n"
            f"        x += i - {sub_odd}"
        )

    return RLTask(
        task_id=f"trace_{idx}",
        domain="logic",
        subtask="logic_trace",
        difficulty=difficulty,
        prompt=(
            f"Trace the following Python code and find the final value of x:\n"
            f"```python\n{code}\n```\nGive the final value of x after ####."
        ),
        answer=str(x),
        reference_cot="\n".join(steps),
    )


def build_programmatic_logic_tasks(n: int, *, seed: int, difficulty: int = 2) -> list[RLTask]:
    rng = random.Random(seed)
    gens = [_gen_logic_bool, _gen_logic_seq, _gen_logic_trace]
    return [gens[i % len(gens)](rng, i, difficulty) for i in range(n)]


# ---------------------------------------------------------------------------
# 3. Programmatic Python Synthesis Tasks (Unit-Tested Execution)
# ---------------------------------------------------------------------------


def build_programmatic_code_tasks(n: int, *, seed: int, split: str = "train") -> list[RLTask]:
    """Build parameterized unit-tested Python synthesis tasks with disjoint train/test templates."""
    rng = random.Random(seed)
    tasks: list[RLTask] = []

    if split == "test":
        # Strictly held-out problem families unseen in split="train"
        for i in range(n):
            kind = i % 6
            if kind == 0:
                k = rng.randint(2, 6)
                fn = f"prod_gt_{k}"
                header = f"def {fn}(nums):"
                prompt = (
                    f"Write a Python function `{header}` that returns the product of all integers "
                    f"in `nums` strictly greater than {k} (return 1 if none exist)."
                )
                code = (
                    f"def {fn}(nums):\n"
                    "    res = 1\n"
                    "    for x in nums:\n"
                    f"        if x > {k}:\n"
                    "            res *= x\n"
                    "    return res"
                )
                cot = f"Multiply all x in nums where x > {k}, starting from 1."
                tests = (
                    f"assert {fn}([{k - 1}, {k}, {k + 1}, {k + 2}]) == {(k + 1) * (k + 2)}",
                    f"assert {fn}([{k}, 0, -3]) == 1",
                    f"assert {fn}([]) == 1",
                    f"assert {fn}([{k + 3}]) == {k + 3}",
                )
            elif kind == 1:
                fn = "count_vowels"
                header = f"def {fn}(s):"
                prompt = (
                    f"Write a Python function `{header}` that returns the number of vowels "
                    "(a, e, i, o, u, case-insensitive) in string `s`."
                )
                code = f"def {fn}(s):\n    return sum(1 for ch in s.lower() if ch in 'aeiou')"
                cot = "Lowercase s and count characters in 'aeiou'."
                tests = (
                    f"assert {fn}('Hello World') == 3",
                    f"assert {fn}('AEIOU') == 5",
                    f"assert {fn}('rhythm') == 0",
                    f"assert {fn}('') == 0",
                )
            elif kind == 2:
                fn = "unique_ordered"
                header = f"def {fn}(items):"
                prompt = (
                    f"Write a Python function `{header}` that removes duplicates from list `items` "
                    "while preserving first-seen order."
                )
                code = (
                    f"def {fn}(items):\n"
                    "    seen, out = set(), []\n"
                    "    for x in items:\n"
                    "        if x not in seen:\n"
                    "            seen.add(x)\n"
                    "            out.append(x)\n"
                    "    return out"
                )
                cot = "Track seen items in a set and append unseen items to out."
                tests = (
                    f"assert {fn}([3, 1, 2, 1, 3, 4]) == [3, 1, 2, 4]",
                    f"assert {fn}([]) == []",
                    f"assert {fn}(['a', 'a', 'b']) == ['a', 'b']",
                    f"assert {fn}([5]) == [5]",
                )
            elif kind == 3:
                fn = "dot_product"
                header = f"def {fn}(a, b):"
                prompt = (
                    f"Write a Python function `{header}` that returns the dot product of two "
                    "equal-length numeric lists `a` and `b`."
                )
                code = f"def {fn}(a, b):\n    return sum(x * y for x, y in zip(a, b))"
                cot = "Pair corresponding entries with zip(a, b), multiply, and sum."
                tests = (
                    f"assert {fn}([1, 2, 3], [4, 5, 6]) == 32",
                    f"assert {fn}([], []) == 0",
                    f"assert {fn}([-1, 2], [3, 4]) == 5",
                    f"assert {fn}([0, 5], [9, 2]) == 10",
                )
            elif kind == 4:
                fn = "max_adjacent_diff"
                header = f"def {fn}(nums):"
                prompt = (
                    f"Write a Python function `{header}` that returns the maximum absolute "
                    "difference between adjacent elements in `nums` (return 0 if len < 2)."
                )
                code = (
                    f"def {fn}(nums):\n"
                    "    if len(nums) < 2:\n"
                    "        return 0\n"
                    "    return max(abs(nums[i + 1] - nums[i]) for i in range(len(nums) - 1))"
                )
                cot = "Check len < 2 -> 0, else take max of abs(nums[i+1] - nums[i])."
                tests = (
                    f"assert {fn}([1, 4, 2, 9]) == 7",
                    f"assert {fn}([5]) == 0",
                    f"assert {fn}([]) == 0",
                    f"assert {fn}([-3, 5, 2]) == 8",
                )
            else:
                fn = "initials"
                header = f"def {fn}(name):"
                prompt = (
                    f"Write a Python function `{header}` that returns the uppercase initials of "
                    "the words in `name` joined by '.' (e.g. 'ada lovelace' -> 'A.L')."
                )
                code = f"def {fn}(name):\n    return '.'.join(w[0].upper() for w in name.split())"
                cot = "Split name into words, take w[0].upper() for each word, join with '.'."
                tests = (
                    f"assert {fn}('ada lovelace') == 'A.L'",
                    f"assert {fn}('alan mathison turing') == 'A.M.T'",
                    f"assert {fn}('Grace') == 'G'",
                    f"assert {fn}('  john   doe ') == 'J.D'",
                )
            tasks.append(
                RLTask(
                    task_id=f"code_synth_test_{i}",
                    domain="code",
                    subtask="code_synth",
                    difficulty=2,
                    prompt=prompt + "\nReturn the complete Python function inside a ```python code block.",
                    answer=code,
                    reference_cot=cot,
                    tests=tests,
                    fn_header=header,
                )
            )
        return tasks

    for i in range(n):
        kind = i % 16
        if kind == 0:
            k = rng.randint(2, 7)
            fn = f"sum_div_{k}"
            header = f"def {fn}(nums):"
            prompt = (
                f"Write a Python function `{header}` that returns the sum of all integers in "
                f"`nums` that are divisible by {k}."
            )
            code = f"def {fn}(nums):\n    return sum(x for x in nums if x % {k} == 0)"
            cot = f"Iterate over nums, keep x where x % {k} == 0, and return their sum."
            tests = (
                f"assert {fn}([{k}, {k * 2}, {k + 1}, 0]) == {k * 3}",
                f"assert {fn}([{k + 1}, {k + 2}]) == 0",
                f"assert {fn}([]) == 0",
                f"assert {fn}([-{k}, {k * 3}, 1]) == {k * 2}",
            )
        elif kind == 1:
            t = rng.randint(3, 15)
            fn = f"count_gt_{t}"
            header = f"def {fn}(nums):"
            prompt = (
                f"Write a Python function `{header}` that returns how many numbers in `nums` "
                f"are strictly greater than {t}."
            )
            code = f"def {fn}(nums):\n    return sum(1 for x in nums if x > {t})"
            cot = f"Count elements x in nums satisfying x > {t}."
            tests = (
                f"assert {fn}([{t - 1}, {t}, {t + 1}, {t + 5}]) == 2",
                f"assert {fn}([{t}, {t - 2}]) == 0",
                f"assert {fn}([]) == 0",
                f"assert {fn}([{t + 10}, {t + 1}, {t + 2}]) == 3",
            )
        elif kind == 2:
            fn = "reverse_words"
            header = f"def {fn}(s):"
            prompt = (
                f"Write a Python function `{header}` that takes a space-separated string `s` "
                "and returns the words in reverse order joined by a single space."
            )
            code = f"def {fn}(s):\n    return ' '.join(s.split()[::-1])"
            cot = "Split s into words with s.split(), reverse the list with [::-1], and join with ' '."
            tests = (
                f"assert {fn}('hello world') == 'world hello'",
                f"assert {fn}('one two three') == 'three two one'",
                f"assert {fn}('solo') == 'solo'",
                f"assert {fn}('  a   b  c ') == 'c b a'",
            )
        elif kind == 3:
            fn = "is_palindrome"
            header = f"def {fn}(s):"
            prompt = (
                f"Write a Python function `{header}` that returns True if string `s` reads the "
                "same forwards and backwards (case-insensitive, ignoring spaces), else False."
            )
            code = (
                f"def {fn}(s):\n"
                "    cleaned = ''.join(ch.lower() for ch in s if ch != ' ')\n"
                "    return cleaned == cleaned[::-1]"
            )
            cot = "Lowercase and remove spaces from s, then check equality with its reverse."
            tests = (
                f"assert {fn}('racecar') is True",
                f"assert {fn}('Never odd or even') is True",
                f"assert {fn}('python') is False",
                f"assert {fn}('') is True",
            )
        elif kind == 4:
            fn = "second_largest"
            header = f"def {fn}(nums):"
            prompt = (
                f"Write a Python function `{header}` that returns the second largest distinct "
                "number in `nums`, or None if fewer than 2 distinct numbers exist."
            )
            code = (
                f"def {fn}(nums):\n"
                "    uniq = sorted(set(nums), reverse=True)\n"
                "    return uniq[1] if len(uniq) >= 2 else None"
            )
            cot = "Deduplicate nums with set(), sort descending, and return index 1 if length >= 2."
            tests = (
                f"assert {fn}([1, 5, 3, 5, 2]) == 3",
                f"assert {fn}([10, 20]) == 10",
                f"assert {fn}([7, 7, 7]) is None",
                f"assert {fn}([-5, -1, -3]) == -3",
            )
        elif kind == 5:
            fn = "gcd_pair"
            header = f"def {fn}(a, b):"
            prompt = (
                f"Write a Python function `{header}` that computes the greatest common divisor "
                "of two non-negative integers `a` and `b`."
            )
            code = (
                f"def {fn}(a, b):\n"
                "    while b:\n"
                "        a, b = b, a % b\n"
                "    return abs(a)"
            )
            cot = "Use the Euclidean algorithm: repeatedly replace (a, b) with (b, a % b) until b == 0."
            a1, b1 = rng.randint(4, 15) * 6, rng.randint(3, 12) * 6
            g1 = math.gcd(a1, b1)
            tests = (
                f"assert {fn}({a1}, {b1}) == {g1}",
                f"assert {fn}(17, 13) == 1",
                f"assert {fn}(0, 9) == 9",
                f"assert {fn}(48, 18) == 6",
            )
        elif kind == 6:
            fn = "char_freq"
            header = f"def {fn}(s):"
            prompt = (
                f"Write a Python function `{header}` that returns a dictionary mapping each "
                "character in string `s` to its frequency count."
            )
            code = (
                f"def {fn}(s):\n"
                "    counts = {}\n"
                "    for ch in s:\n"
                "        counts[ch] = counts.get(ch, 0) + 1\n"
                "    return counts"
            )
            cot = "Accumulate character counts into a dictionary using counts.get(ch, 0) + 1."
            tests = (
                f"assert {fn}('aab') == {{'a': 2, 'b': 1}}",
                f"assert {fn}('') == {{}}",
                f"assert {fn}('zzz') == {{'z': 3}}",
                f"assert {fn}('abca') == {{'a': 2, 'b': 1, 'c': 1}}",
            )
        elif kind == 7:
            fn = "flatten_once"
            header = f"def {fn}(nested):"
            prompt = (
                f"Write a Python function `{header}` that flattens a list of lists `nested` "
                "by one level and returns a single list."
            )
            code = f"def {fn}(nested):\n    return [x for sub in nested for x in sub]"
            cot = "Use a nested list comprehension over each sublist and its elements."
            tests = (
                f"assert {fn}([[1, 2], [3], [4, 5]]) == [1, 2, 3, 4, 5]",
                f"assert {fn}([[], [1], []]) == [1]",
                f"assert {fn}([]) == []",
                f"assert {fn}([['a'], ['b', 'c']]) == ['a', 'b', 'c']",
            )
        elif kind == 8:
            fn = "running_sum"
            header = f"def {fn}(nums):"
            prompt = (
                f"Write a Python function `{header}` that returns the list of prefix sums of `nums`."
            )
            code = (
                f"def {fn}(nums):\n"
                "    out, total = [], 0\n"
                "    for x in nums:\n"
                "        total += x\n"
                "        out.append(total)\n"
                "    return out"
            )
            cot = "Maintain a running total while iterating through nums and append each partial sum."
            tests = (
                f"assert {fn}([1, 2, 3, 4]) == [1, 3, 6, 10]",
                f"assert {fn}([]) == []",
                f"assert {fn}([5, -2, 3]) == [5, 3, 6]",
                f"assert {fn}([0, 0, 1]) == [0, 0, 1]",
            )
        elif kind == 9:
            fn = "is_prime"
            header = f"def {fn}(n):"
            prompt = (
                f"Write a Python function `{header}` that returns True if integer `n` is prime "
                "and False otherwise."
            )
            code = (
                f"def {fn}(n):\n"
                "    if n < 2:\n"
                "        return False\n"
                "    d = 2\n"
                "    while d * d <= n:\n"
                "        if n % d == 0:\n"
                "            return False\n"
                "        d += 1\n"
                "    return True"
            )
            cot = "Return False for n < 2; otherwise test divisors d from 2 up to floor(sqrt(n))."
            tests = (
                f"assert {fn}(2) is True",
                f"assert {fn}(1) is False",
                f"assert {fn}(29) is True",
                f"assert {fn}(49) is False",
            )
        elif kind == 10:
            c = rng.randint(2, 9)
            fn = f"scale_by_{c}"
            header = f"def {fn}(nums):"
            prompt = (
                f"Write a Python function `{header}` that returns a new list with each element "
                f"of `nums` multiplied by {c}."
            )
            code = f"def {fn}(nums):\n    return [x * {c} for x in nums]"
            cot = f"Multiply every element x in nums by {c} using a list comprehension."
            tests = (
                f"assert {fn}([1, 2, 3]) == [{c}, {2 * c}, {3 * c}]",
                f"assert {fn}([]) == []",
                f"assert {fn}([-1, 0]) == [-{c}, 0]",
                f"assert {fn}([5]) == [{5 * c}]",
            )
        elif kind == 11:
            lo = rng.randint(0, 5)
            hi = lo + rng.randint(5, 15)
            fn = f"clamp_{lo}_{hi}"
            header = f"def {fn}(nums):"
            prompt = (
                f"Write a Python function `{header}` that clamps every number in `nums` into "
                f"the inclusive range [{lo}, {hi}]."
            )
            code = f"def {fn}(nums):\n    return [max({lo}, min({hi}, x)) for x in nums]"
            cot = f"For each x in nums, clamp with max({lo}, min({hi}, x))."
            tests = (
                f"assert {fn}([{lo - 5}, {lo}, {lo + 2}, {hi + 4}]) == [{lo}, {lo}, {lo + 2}, {hi}]",
                f"assert {fn}([]) == []",
                f"assert {fn}([{hi}]) == [{hi}]",
                f"assert {fn}([{lo - 1}, {hi + 1}]) == [{lo}, {hi}]",
            )
        elif kind == 12:
            fn = "range_span"
            header = f"def {fn}(nums):"
            prompt = (
                f"Write a Python function `{header}` that returns max(nums) - min(nums), "
                "or 0 if `nums` is empty."
            )
            code = f"def {fn}(nums):\n    return max(nums) - min(nums) if nums else 0"
            cot = "Return 0 when nums is empty, else compute max(nums) - min(nums)."
            tests = (
                f"assert {fn}([3, 1, 9, 4]) == 8",
                f"assert {fn}([7]) == 0",
                f"assert {fn}([]) == 0",
                f"assert {fn}([-4, 6]) == 10",
            )
        elif kind == 13:
            fn = "fib_n"
            header = f"def {fn}(n):"
            prompt = (
                f"Write a Python function `{header}` that returns the n-th Fibonacci number "
                "(with fib_n(0) == 0 and fib_n(1) == 1)."
            )
            code = (
                f"def {fn}(n):\n"
                "    a, b = 0, 1\n"
                "    for _ in range(n):\n"
                "        a, b = b, a + b\n"
                "    return a"
            )
            cot = "Iteratively advance (a, b) = (b, a + b) n times starting from (0, 1)."
            tests = (
                f"assert {fn}(0) == 0",
                f"assert {fn}(1) == 1",
                f"assert {fn}(7) == 13",
                f"assert {fn}(10) == 55",
            )
        elif kind == 14:
            ch = rng.choice(["a", "e", "s", "t", "r"])
            fn = f"count_letter_{ch}"
            header = f"def {fn}(s):"
            prompt = (
                f"Write a Python function `{header}` that counts occurrences of letter '{ch}' "
                "in string `s` (case-insensitive)."
            )
            code = f"def {fn}(s):\n    return s.lower().count('{ch}')"
            cot = f"Convert s to lowercase and return s.lower().count('{ch}')."
            tests = (
                f"assert {fn}('{ch}{ch.upper()}x') == 2",
                f"assert {fn}('') == 0",
                f"assert {fn}('xyz') == 0",
                f"assert {fn}('{ch}1{ch}2{ch}') == 3",
            )
        else:
            fn = "merge_sum_dicts"
            header = f"def {fn}(d1, d2):"
            prompt = (
                f"Write a Python function `{header}` that merges two numeric dictionaries `d1` "
                "and `d2`, summing values for shared keys."
            )
            code = (
                f"def {fn}(d1, d2):\n"
                "    out = dict(d1)\n"
                "    for k, v in d2.items():\n"
                "        out[k] = out.get(k, 0) + v\n"
                "    return out"
            )
            cot = "Copy d1 into out, then add each (k, v) from d2 into out[k]."
            tests = (
                f"assert {fn}({{'a': 1, 'b': 2}}, {{'b': 3, 'c': 4}}) == {{'a': 1, 'b': 5, 'c': 4}}",
                f"assert {fn}({{}}, {{'x': 9}}) == {{'x': 9}}",
                f"assert {fn}({{'k': 5}}, {{}}) == {{'k': 5}}",
                f"assert {fn}({{'a': -2}}, {{'a': 2}}) == {{'a': 0}}",
            )

        tasks.append(
            RLTask(
                task_id=f"code_synth_{i}",
                domain="code",
                subtask="code_synth",
                difficulty=1 if kind < 4 else 2,
                prompt=prompt + "\nReturn the complete Python function inside a ```python code block.",
                answer=code,
                reference_cot=cot,
                tests=tests,
                fn_header=header,
            )
        )
    return tasks


# ---------------------------------------------------------------------------
# 4. Real Hugging Face Verifiable Benchmark Loaders (GSM8K, MATH, MBPP, ARC, SciQ)
# ---------------------------------------------------------------------------


def _clean_gsm8k_cot(raw_answer: str) -> tuple[str, str]:
    """Parse GSM8K `rationale\\n#### final_ans` into `(clean_cot, answer_str)`."""
    if "####" in raw_answer:
        cot_raw, ans = raw_answer.rsplit("####", 1)
    else:
        cot_raw, ans = raw_answer, ""
    # Strip GSM8K calculator annotations `<<12+5=17>>` cleanly
    cot = re.sub(r"<<[^<>]*>>", "", cot_raw).strip()
    return cot, ans.strip().replace(",", "")


def load_hf_gsm8k(split: str = "train", limit: int | None = None, seed: int = 42) -> list[RLTask]:
    from datasets import load_dataset  # type: ignore[import-not-found]

    ds = load_dataset("openai/gsm8k", "main", split=split)
    idxs = list(range(len(ds)))
    if split == "test" and limit is not None and limit < len(idxs):
        rng = random.Random(seed)
        rng.shuffle(idxs)
        idxs = sorted(idxs[:limit])
    elif limit is not None:
        idxs = idxs[:limit]

    tasks: list[RLTask] = []
    for i in idxs:
        row = ds[int(i)]
        cot, ans = _clean_gsm8k_cot(str(row["answer"]))
        if not ans:
            continue
        tasks.append(
            RLTask(
                task_id=f"gsm8k_{split}_{i}",
                domain="math",
                subtask="gsm8k",
                difficulty=2,
                prompt=(
                    f"{str(row['question']).strip()}\n"
                    "Solve step by step and give the final numerical answer after ####."
                ),
                answer=ans,
                reference_cot=cot,
            )
        )
    return tasks


def load_hf_math_lighteval(
    split: str = "train",
    *,
    levels: tuple[str, ...] = ("Level 1", "Level 2", "Level 3"),
    max_solution_chars: int = 900,
    limit: int | None = None,
    seed: int = 42,
) -> list[RLTask]:
    from datasets import load_dataset  # type: ignore[import-not-found]

    ds = load_dataset("DigitalLearningGmbH/MATH-lighteval", "default", split=split)
    level_set = set(levels)
    tasks: list[RLTask] = []
    for i, row in enumerate(ds):
        lvl = str(row.get("level", ""))
        if level_set and lvl not in level_set:
            continue
        sol = str(row.get("solution", "")).strip()
        ans = extract_boxed(sol)
        if not ans or len(ans) > 32:
            continue
        if split == "train" and len(sol) > max_solution_chars:
            continue
        tasks.append(
            RLTask(
                task_id=f"math_{split}_{i}",
                domain="math",
                subtask="math_comp",
                difficulty=3,
                prompt=(
                    f"{str(row['problem']).strip()}\n"
                    "Solve step by step and give the final answer after ####."
                ),
                answer=ans,
                reference_cot=sol[:max_solution_chars],
            )
        )
    if limit is not None and limit < len(tasks):
        rng = random.Random(seed)
        rng.shuffle(tasks)
        tasks = tasks[:limit]
    return tasks


def _extract_def_header(code: str) -> str:
    for line in code.splitlines():
        s = line.strip()
        if s.startswith("def ") and s.endswith(":"):
            return s
    return ""


def load_hf_mbpp(split: str = "train", limit: int | None = None, seed: int = 42) -> list[RLTask]:
    from datasets import load_dataset  # type: ignore[import-not-found]

    ds = load_dataset("google-research-datasets/mbpp", "full", split=split)
    tasks: list[RLTask] = []
    for i, row in enumerate(ds):
        code = str(row.get("code", "")).strip()
        text = str(row.get("text", "")).strip()
        tests = tuple(str(t).strip() for t in row.get("test_list", []) if str(t).strip())
        setup = str(row.get("test_setup_code", "") or "").strip()
        header = _extract_def_header(code)
        if not code or not tests or not header:
            continue
        tasks.append(
            RLTask(
                task_id=f"mbpp_{split}_{row.get('task_id', i)}",
                domain="code",
                subtask="code_mbpp",
                difficulty=2 if len(code) < 280 else 3,
                prompt=(
                    f"{text}\n"
                    f"Use the exact function signature `{header}` and return the complete Python "
                    "function inside a ```python code block."
                ),
                answer=code,
                reference_cot=f"Implement `{header}` to satisfy the task requirements cleanly.",
                tests=tests,
                setup_code=setup,
                fn_header=header,
            )
        )
    if limit is not None and limit < len(tasks):
        rng = random.Random(seed)
        rng.shuffle(tasks)
        tasks = tasks[:limit]
    return tasks


def _format_arc_row(row: dict[str, Any], split: str, idx: int, subset: str) -> RLTask | None:
    choices = row.get("choices", {})
    labels = list(choices.get("label", []))
    texts = list(choices.get("text", []))
    raw_key = str(row.get("answerKey", "")).strip().upper()
    if len(labels) < 2 or len(labels) != len(texts):
        return None
    # Normalize numeric labels ('1','2','3','4') to ('A','B','C','D')
    num_map = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}
    norm_labels = [num_map.get(str(lb).strip().upper(), str(lb).strip().upper()) for lb in labels]
    gold = num_map.get(raw_key, raw_key)
    if gold not in norm_labels:
        return None
    opt_lines = [f"{lb}) {str(tx).strip()}" for lb, tx in zip(norm_labels, texts, strict=True)]
    gold_idx = norm_labels.index(gold)
    gold_text = str(texts[gold_idx]).strip()
    return RLTask(
        task_id=f"arc_{subset}_{split}_{idx}",
        domain="science",
        subtask=f"arc_{subset.lower()}",
        difficulty=3 if "Challenge" in subset else 1,
        prompt=(
            f"Question: {str(row['question']).strip()}\n"
            + "\n".join(opt_lines)
            + "\nThink carefully and give the single correct option letter after ####."
        ),
        answer=gold,
        reference_cot=f"Evaluating the choices based on scientific principles, option {gold} ({gold_text}) is correct.",
        valid_letters=tuple(norm_labels),
    )


def load_hf_arc(
    subset: str = "ARC-Challenge", split: str = "train", limit: int | None = None, seed: int = 42
) -> list[RLTask]:
    from datasets import load_dataset  # type: ignore[import-not-found]

    ds = load_dataset("allenai/ai2_arc", subset, split=split)
    tasks: list[RLTask] = []
    for i, row in enumerate(ds):
        t = _format_arc_row(dict(row), split, i, subset)
        if t is not None:
            tasks.append(t)
    if limit is not None and limit < len(tasks):
        rng = random.Random(seed)
        rng.shuffle(tasks)
        tasks = tasks[:limit]
    return tasks


def load_hf_sciq(split: str = "train", limit: int | None = None, seed: int = 42) -> list[RLTask]:
    from datasets import load_dataset  # type: ignore[import-not-found]

    ds = load_dataset("allenai/sciq", split=split)
    rng = random.Random(seed)
    tasks: list[RLTask] = []
    letters = ("A", "B", "C", "D")
    for i, row in enumerate(ds):
        q = str(row.get("question", "")).strip()
        correct = str(row.get("correct_answer", "")).strip()
        dists = [
            str(row.get("distractor1", "")).strip(),
            str(row.get("distractor2", "")).strip(),
            str(row.get("distractor3", "")).strip(),
        ]
        if not q or not correct or any(not d for d in dists):
            continue
        opts = [correct, *dists]
        rng.shuffle(opts)
        gold = letters[opts.index(correct)]
        support = str(row.get("support", "") or "").strip()
        cot = (
            (support[:320] + f" Therefore, the answer is {gold} ({correct}).")
            if support
            else f"By scientific fact, {correct} is correct, which is option {gold}."
        )
        opt_lines = [f"{lb}) {tx}" for lb, tx in zip(letters, opts, strict=True)]
        tasks.append(
            RLTask(
                task_id=f"sciq_{split}_{i}",
                domain="science",
                subtask="sciq",
                difficulty=2,
                prompt=(
                    f"Question: {q}\n"
                    + "\n".join(opt_lines)
                    + "\nReason concisely and give the single correct option letter after ####."
                ),
                answer=gold,
                reference_cot=cot,
                valid_letters=letters,
            )
        )
    if limit is not None and limit < len(tasks):
        rng.shuffle(tasks)
        tasks = tasks[:limit]
    return tasks


# ---------------------------------------------------------------------------
# Held-Out Benchmark Suite Builder (Fixed Seeds, Strict Zero Overlap)
# ---------------------------------------------------------------------------


def build_heldout_eval_suite(
    *,
    n_arith_found: int = 80,
    n_arith_hard: int = 80,
    n_gsm8k: int = 120,
    n_math_comp: int = 60,
    n_code_synth: int = 40,
    n_mbpp: int = 80,
    n_arc_c: int = 120,
    n_sciq: int = 120,
    n_logic: int = 80,
    use_hf: bool = True,
) -> dict[str, list[RLTask]]:
    """Construct the fixed, deterministic held-out multi-domain benchmark suite."""
    suite: dict[str, list[RLTask]] = {
        "math_atomic": build_atomic_math_tasks(60, seed=899_999),
        "math_found": build_programmatic_math_tasks(n_arith_found, seed=900_000, difficulty=1),
        "math_hard": build_programmatic_math_tasks(n_arith_hard, seed=900_001, difficulty=2),
        "logic_prog": build_programmatic_logic_tasks(n_logic, seed=900_002, difficulty=2),
        "code_synth": build_programmatic_code_tasks(n_code_synth, seed=900_003, split="test"),
    }
    if use_hf:
        suite["gsm8k_test"] = load_hf_gsm8k("test", limit=n_gsm8k, seed=900_004)
        suite["math_l13_test"] = load_hf_math_lighteval("test", limit=n_math_comp, seed=900_005)
        suite["mbpp_test"] = load_hf_mbpp("test", limit=n_mbpp, seed=900_006)
        suite["arc_challenge_test"] = load_hf_arc(
            "ARC-Challenge", "test", limit=n_arc_c, seed=900_007
        )
        suite["sciq_test"] = load_hf_sciq("test", limit=n_sciq, seed=900_008)
    return suite
