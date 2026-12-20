"""Base-Completion Multi-Domain Targeted RLVR with Difficulty-RP Weighting for Model 1 (`SeedV0Model`).

Architecture-native base-model RLVR (zero chat-template / zero SFT distortion):
  1. Preserves pretrained completion priors by freezing static Engram lookup tables (`16.8M`)
     and raw 64K vocab tables (`tok_emb_rings`, `lm_head_rings`) under `--rl-scope core_gates`,
     focusing 100% of RL updates on the `11.5M` Looped Core, Attention, QuatGP MoE, Loop
     Adapters, Engram Site Gates, and `128<->256` vocab bridges.
  2. Uses Layer-3 `DifficultyRPTracker` (`osu!-pp`-style empirical difficulty `d_i = 1 - p_i`,
     post-normalization advantage scaling `A * d_i^gamma`, and exponentially-decayed cumulative
     RP headroom `0.95^(k-1) <= 20.0`) to dynamically cascade compute across 8 verifiable domains:
       - Math Foundations (`math_arith_s1`), Multi-Step Math (`math_arith_s2`), Algebra & Word
         Math (`math_algebra`)
       - AST/Unit-Tested Python Functions (`code_func_s1`, `code_func_s2`)
       - Multi-Hop Variable Binding & Boolean/Trace Logic (`logic_bind`)
       - Counterfactual / In-Context Faithfulness (`counterfactual`)
       - Real HF Science MCQ (`science_mcq`: `ARC-Easy`, `ARC-Challenge`, `SciQ`)
  3. Combines exact Batched KV-Cache rollouts (`G=16` per prompt), Stop-Delimiter active-length
     masking, Distractor/Swap/Loop penalties, Correctness-Gated Dr. GRPO + DAPO Clip-Higher
     (`eps_low=0.20, eps_high=0.28`), Schulman `k3` KL, and a General-Text Forward-KL Anchor
     (`D_KL(pi_ref || pi_theta)`) over `OSAILABS/model1-pretrain-{math,code,web,science}` chunks
     with a held-out 4-domain pretrain BPB guard after every round.
  4. Saves clean SafeTensors checkpoints and syncs strictly to private HF (`OSAILABS/model1-seed-ckpt`).
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import math
import operator
import random
import shutil
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from experiments.seed_v0_cpt.hf_sync import (
    DEFAULT_PRIVATE_CKPT_REPO,
    download_seed_bundle,
    upload_checkpoint_tag,
)
from experiments.seed_v0_cpt.kv_cache import generate_batched_kv, sequence_token_logprobs
from experiments.seed_v0_cpt.model import SeedV0Model
from experiments.seed_v0_cpt.optim import BatchedMuonAdamW
from experiments.seed_v0_cpt.tokenizer import Model1Tokenizer64K
from experiments.seed_v0_cpt.train_cpt import (
    DEFAULT_DOMAIN_REPOS,
    _read_parquet_texts,
    discover_domain_pools,
)
from experiments.seed_v0_cpt.train_rl import configure_rl_trainable_scope
from model1.rl.algos import (
    DifficultyRPTracker,
    GRPOHyperparams,
    compute_group_advantages_np,
    dapo_policy_loss_torch,
)

# ---------------------------------------------------------------------------
# 1. Disjoint Train / OOD Identifier Pools & Task Schema
# ---------------------------------------------------------------------------

_TRAIN_VARS = (
    "a", "b", "c", "d", "k", "m", "n", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z",
    "v1", "v2", "v3", "k1", "k2", "k3", "n1", "n2", "rate", "limit", "depth", "count",
    "score", "scale", "step", "cap", "idx", "quota", "width", "span", "rank", "load", "gain",
)
_OOD_VARS = (
    "f1", "f2", "f3", "h1", "h2", "h3", "j1", "j2", "j3",
    "stride", "budget", "margin", "degree", "radius", "factor", "period", "weight", "signal",
)

_TRAIN_STRS = (
    "nord", "west", "east", "south", "fast", "safe", "open", "shut", "warm", "cool",
    "pine", "fern", "moss", "zinc", "iron", "jade", "ruby", "opal", "mint", "plum",
    "sage", "dusk", "dawn", "peak", "vale", "cove", "reed", "bark", "clay", "gold",
)
_OOD_STRS = (
    "flint", "birch", "cedar", "chalk", "shale", "topaz", "beryl", "ivory", "umber", "ochre",
)

_TRAIN_ENTITIES = (
    "Kestrel", "Talos", "Brava", "Orin", "Nysa", "Corva", "Halen", "Soren", "Mira", "Tarin",
    "Daren", "Luma", "Pyra", "Riven", "Varo", "Cael", "Fiora", "Nori", "Bram", "Kova",
)
_OOD_ENTITIES = (
    "Boreal", "Cinder", "Draken", "Elowen", "Garnet", "Helios", "Ilmar", "Jorik", "Kaelen", "Lyris",
)

_TRAIN_VALS = (
    "bronze", "quartz", "cobalt", "marble", "linen", "velvet", "timber", "basalt", "granite",
    "coral", "slate", "indigo", "violet", "nickel", "canyon", "harbor", "meadow", "glacier",
    "maple", "willow", "barley", "ginger", "nutmeg", "saffron", "clover", "anchor", "lantern",
)
_OOD_VALS = (
    "pewter", "agate", "obsidian", "satin", "spruce", "cypress", "osprey", "marten", "ibis",
    "tundra", "lagoon", "prairie", "thyme", "fennel", "anise", "quiver", "beaker", "anvil",
)

_TRAIN_CF = (
    ("snow is", "white", ("purple", "orange", "green", "brown")),
    ("grass is", "green", ("pink", "silver", "black", "violet")),
    ("ice feels", "cold", ("warm", "boiling", "hot", "spicy")),
    ("fire feels", "hot", ("freezing", "icy", "cold", "chilly")),
    ("dogs", "bark", ("meow", "chirp", "hiss", "quack")),
    ("cats", "meow", ("bark", "roar", "chirp", "moo")),
    ("fish", "swim", ("fly", "climb", "gallop", "hop")),
    ("lemons taste", "sour", ("salty", "sweet", "spicy", "bitter")),
    ("sugar tastes", "sweet", ("bitter", "salty", "sour", "spicy")),
    ("midnight is", "dark", ("bright", "sunny", "blinding")),
    ("feathers are", "light", ("heavy", "dense", "solid")),
    ("coal is", "black", ("pink", "yellow", "ivory")),
    ("a week has", "7", ("9", "11", "4", "13")),
    ("a year has", "12", ("5", "18", "8", "15")),
    ("a square has", "4", ("6", "7", "9", "5")),
    ("a cube has", "6", ("8", "10", "4", "9")),
)
_OOD_CF = (
    ("clouds are", "white", ("crimson", "navy", "copper")),
    ("owls hunt at", "night", ("noon", "dawn", "midday")),
    ("vinegar tastes", "sour", ("sweet", "creamy", "salty")),
    ("rubber is", "flexible", ("brittle", "metallic", "rigid")),
    ("chalk is", "soft", ("hard", "liquid", "metallic")),
    ("a day has", "24", ("14", "36", "10", "40")),
    ("a hexagon has", "6", ("9", "3", "11")),
    ("a compass has", "4", ("6", "8", "5")),
)


@dataclass(frozen=True)
class BaseRLTask:
    """Single native base-completion verifiable RL task."""

    family: str  # math_arith_s1 | math_arith_s2 | math_algebra | code_func_s1 | code_func_s2 | logic_bind | counterfactual | science_mcq
    prompt: str
    gold: str
    distractors: tuple[str, ...] = ()
    stop_chars: tuple[str, ...] = ("\n",)
    max_new: int = 16
    preferred_loops: int = 2
    py_tests: tuple[tuple[dict[str, Any], Any], ...] | None = None
    is_mcq: bool = False


# ---------------------------------------------------------------------------
# 2. Procedural Verifiable Base-Completion Task Generators (Train & OOD)
# ---------------------------------------------------------------------------


def _sample_math_arith_s1(rng: random.Random, *, ood: bool = False) -> BaseRLTask:
    """Stage-1 foundation math: 1-digit/small 2-digit `+ - * //`, `max/min/sum/len`."""
    kind = rng.choice(["add1", "sub1", "mul1", "div1", "list_op", "fewshot_add"])
    if kind == "add1":
        a = rng.randint(2, 15 if ood else 12)
        b = rng.randint(2, 15 if ood else 12)
        ans = a + b
        return BaseRLTask(
            family="math_arith_s1",
            prompt=f"assert {a} + {b} ==",
            gold=str(ans),
            distractors=(str(a), str(b), f"{a} + {b}"),
            max_new=8,
            preferred_loops=2,
        )
    if kind == "sub1":
        a = rng.randint(5, 25 if ood else 20)
        b = rng.randint(1, a - 1)
        ans = a - b
        return BaseRLTask(
            family="math_arith_s1",
            prompt=f"assert {a} - {b} ==",
            gold=str(ans),
            distractors=(str(a), str(b), str(a + b)),
            max_new=8,
            preferred_loops=2,
        )
    if kind == "mul1":
        a, b = rng.randint(2, 9), rng.randint(2, 9)
        ans = a * b
        return BaseRLTask(
            family="math_arith_s1",
            prompt=f"assert {a} * {b} ==",
            gold=str(ans),
            distractors=(str(a + b), str(a), str(b)),
            max_new=8,
            preferred_loops=2,
        )
    if kind == "div1":
        b = rng.randint(2, 9)
        ans = rng.randint(2, 12)
        a = b * ans
        return BaseRLTask(
            family="math_arith_s1",
            prompt=f"assert {a} // {b} ==",
            gold=str(ans),
            distractors=(str(a), str(b), str(a - b)),
            max_new=8,
            preferred_loops=2,
        )
    if kind == "list_op":
        op = rng.choice(["sum", "max", "min", "len"])
        nums = rng.sample(range(1, 10), rng.randint(3, 5))
        if op == "sum":
            g = sum(nums)
            p = f"assert sum({nums}) =="
        elif op == "max":
            g = max(nums)
            p = f"assert max({nums}) =="
        elif op == "min":
            g = min(nums)
            p = f"assert min({nums}) =="
        else:
            g = len(nums)
            p = f"assert len({nums}) =="
        return BaseRLTask(
            family="math_arith_s1",
            prompt=p,
            gold=str(g),
            distractors=tuple(str(x) for x in nums[:2] if x != g),
            max_new=8,
            preferred_loops=2,
        )
    # 1-shot arithmetic anchor (high Step-0 pass@16!)
    a0, b0 = rng.randint(3, 15), rng.randint(2, 12)
    a1, b1 = rng.randint(4, 24), rng.randint(3, 19)
    op_s = rng.choice(["+", "-"])
    if op_s == "-" and b0 > a0:
        a0, b0 = b0, a0
    if op_s == "-" and b1 > a1:
        a1, b1 = b1, a1
    r0 = a0 + b0 if op_s == "+" else a0 - b0
    r1 = a1 + b1 if op_s == "+" else a1 - b1
    return BaseRLTask(
        family="math_arith_s1",
        prompt=f"{a0} {op_s} {b0} = {r0}\n{a1} {op_s} {b1} =",
        gold=str(r1),
        distractors=(str(r0), str(a1), str(b1)),
        max_new=8,
        preferred_loops=2,
    )


def _sample_math_arith_s2(rng: random.Random, *, ood: bool = False) -> BaseRLTask:
    """Stage-2 multi-step math: 2-digit ops, order of ops, mod, chained variable arithmetic."""
    vpool = _OOD_VARS if ood else _TRAIN_VARS
    kind = rng.choice(["add2", "sub2", "order_ops", "var_chain", "mod", "mul21"])
    if kind == "add2":
        a, b = rng.randint(15, 79), rng.randint(12, 79)
        ans = a + b
        return BaseRLTask(
            family="math_arith_s2",
            prompt=f"assert {a} + {b} ==",
            gold=str(ans),
            distractors=(str(a), str(b), str(abs(a - b))),
            max_new=10,
            preferred_loops=3,
        )
    if kind == "sub2":
        a = rng.randint(35, 99)
        b = rng.randint(12, a - 3)
        ans = a - b
        return BaseRLTask(
            family="math_arith_s2",
            prompt=f"assert {a} - {b} ==",
            gold=str(ans),
            distractors=(str(a), str(b), str(a + b)),
            max_new=10,
            preferred_loops=3,
        )
    if kind == "order_ops":
        a = rng.randint(2, 8)
        b = rng.randint(2, 12)
        c = rng.randint(2, 10)
        d = rng.randint(1, 15)
        ans = a * (b + c) - d
        return BaseRLTask(
            family="math_arith_s2",
            prompt=f"assert {a} * ({b} + {c}) - {d} ==",
            gold=str(ans),
            distractors=(str(a * b + c - d), str(a + b + c), str(b + c)),
            max_new=10,
            preferred_loops=3,
        )
    if kind == "var_chain":
        v1, v2, v3 = rng.sample(vpool, 3)
        x = rng.randint(3, 18)
        k = rng.randint(2, 5)
        off = rng.randint(2, 15)
        y = x * k
        z = y + off
        return BaseRLTask(
            family="math_arith_s2",
            prompt=f"{v1} = {x}\n{v2} = {v1} * {k}\n{v3} = {v2} + {off}\nassert {v3} ==",
            gold=str(z),
            distractors=(str(x), str(y), str(x + off)),
            max_new=10,
            preferred_loops=3,
        )
    if kind == "mod":
        a = rng.randint(12, 85)
        m = rng.randint(3, 11)
        ans = a % m
        return BaseRLTask(
            family="math_arith_s2",
            prompt=f"assert {a} % {m} ==",
            gold=str(ans),
            distractors=(str(a // m), str(m), str(a)),
            max_new=8,
            preferred_loops=3,
        )
    a = rng.randint(11, 29)
    b = rng.randint(2, 9)
    ans = a * b
    return BaseRLTask(
        family="math_arith_s2",
        prompt=f"assert {a} * {b} ==",
        gold=str(ans),
        distractors=(str(a + b), str(a), str(b)),
        max_new=10,
        preferred_loops=3,
    )


def _sample_math_algebra(rng: random.Random, *, ood: bool = False) -> BaseRLTask:
    """Linear equations, 2-var sums/differences, percentages & concise word math."""
    kind = rng.choice(["lin_eq", "sys2", "pct", "word_inv", "word_cost"])
    if kind == "lin_eq":
        a = rng.randint(2, 9)
        x = rng.randint(2, 15)
        b = rng.randint(1, 20)
        c = a * x + b
        return BaseRLTask(
            family="math_algebra",
            prompt=f"# Solve for x: {a} * x + {b} == {c}\nassert x ==",
            gold=str(x),
            distractors=(str(c), str(c - b), str(a), str(b)),
            max_new=10,
            preferred_loops=3,
        )
    if kind == "sys2":
        x = rng.randint(3, 18)
        y = rng.randint(1, x - 1)
        s, diff = x + y, x - y
        ask = rng.choice(["x", "y"])
        ans = x if ask == "x" else y
        other = y if ask == "x" else x
        return BaseRLTask(
            family="math_algebra",
            prompt=f"# Given x + y = {s} and x - y = {diff}, find {ask}.\nassert {ask} ==",
            gold=str(ans),
            distractors=(str(other), str(s), str(diff)),
            max_new=10,
            preferred_loops=3,
        )
    if kind == "pct":
        pct = rng.choice([10, 20, 25, 50])
        base = rng.randint(2, 20) * (10 if pct in (10, 20, 50) else 4)
        ans = (base * pct) // 100
        return BaseRLTask(
            family="math_algebra",
            prompt=f"Question: What is {pct}% of {base}?\nAnswer:",
            gold=str(ans),
            distractors=(str(base), str(pct), str(base - ans)),
            stop_chars=("\n", "."),
            max_new=10,
            preferred_loops=3,
        )
    if kind == "word_inv":
        items = ("books", "coins", "cards") if ood else ("apples", "pens", "tickets", "boxes")
        it = rng.choice(items)
        start = rng.randint(10, 40)
        sold = rng.randint(2, start - 2)
        added = rng.randint(3, 25)
        ans = start - sold + added
        return BaseRLTask(
            family="math_algebra",
            prompt=(
                f"A shelf starts with {start} {it}. {sold} are removed and {added} more are added.\n"
                f"Final number of {it}:"
            ),
            gold=str(ans),
            distractors=(str(start), str(start - sold), str(start + sold + added)),
            stop_chars=("\n", "."),
            max_new=10,
            preferred_loops=3,
        )
    n_it = rng.randint(2, 9)
    price = rng.randint(3, 12)
    extra = rng.randint(2, 15)
    ans = n_it * price + extra
    return BaseRLTask(
        family="math_algebra",
        prompt=(
            f"Each ticket costs ${price}. Buying {n_it} tickets plus a ${extra} fee costs a total of $"
        ),
        gold=str(ans),
        distractors=(str(n_it * price), str(n_it + price + extra), str(price + extra)),
        stop_chars=("\n", ".", " "),
        max_new=10,
        preferred_loops=3,
    )


def _sample_code_func_s1(rng: random.Random, *, ood: bool = False) -> BaseRLTask:
    """Stage-1 AST-verified 1-line Python functions (algebraically equivalent solutions pass)."""
    kind = rng.choice(["add_k", "sub_k", "mul_k", "square", "is_even", "first_el", "last_el", "abs_v"])
    arg = rng.choice(["val", "num", "q"]) if ood else rng.choice(["x", "n", "v"])
    seq_arg = "seq" if ood else "items"
    k = rng.choice([11, 13, 17, 19]) if ood else rng.choice([2, 3, 4, 5, 6, 7, 8, 9])

    if kind == "add_k":
        fn = f"plus_{k}" if ood else f"add_{k}"
        prompt = f'def {fn}({arg}):\n    """Return {arg} plus {k}."""\n    return'
        tests = tuple(({arg: t}, t + k) for t in (0, 5, -3))
        gold = f"{arg} + {k}"
    elif kind == "sub_k":
        fn = f"minus_{k}" if ood else f"sub_{k}"
        prompt = f'def {fn}({arg}):\n    """Return {arg} minus {k}."""\n    return'
        tests = tuple(({arg: t}, t - k) for t in (10, 0, 25))
        gold = f"{arg} - {k}"
    elif kind == "mul_k":
        k2 = rng.choice([6, 7, 9]) if ood else rng.choice([2, 3, 4, 5])
        fn = f"scale_{k2}" if ood else f"times_{k2}"
        prompt = f'def {fn}({arg}):\n    """Return {arg} multiplied by {k2}."""\n    return'
        tests = tuple(({arg: t}, t * k2) for t in (0, 3, -4))
        gold = f"{arg} * {k2}"
    elif kind == "square":
        fn = "sq_val" if ood else "square_num"
        prompt = f'def {fn}({arg}):\n    """Return the square of {arg}."""\n    return'
        tests = tuple(({arg: t}, t * t) for t in (0, 4, -5))
        gold = f"{arg} * {arg}"
    elif kind == "is_even":
        fn = "check_even" if ood else "is_even"
        prompt = f'def {fn}({arg}):\n    """Return True if {arg} is even, else False."""\n    return'
        tests = tuple(({arg: t}, t % 2 == 0) for t in (0, 3, 8, -7))
        gold = f"{arg} % 2 == 0"
    elif kind == "first_el":
        fn = "head_item" if ood else "first_item"
        prompt = f'def {fn}({seq_arg}):\n    """Return the first element of {seq_arg}."""\n    return'
        tests = (({seq_arg: [4, 9, 2]}, 4), ({seq_arg: [7, 1]}, 7), ({seq_arg: [-3, 5, 8]}, -3))
        gold = f"{seq_arg}[0]"
    elif kind == "last_el":
        fn = "tail_item" if ood else "last_item"
        prompt = f'def {fn}({seq_arg}):\n    """Return the last element of {seq_arg}."""\n    return'
        tests = (({seq_arg: [4, 9, 2]}, 2), ({seq_arg: [7, 1]}, 1), ({seq_arg: [-3, 5, 8]}, 8))
        gold = f"{seq_arg}[-1]"
    else:
        fn = "mag_val" if ood else "abs_num"
        prompt = f'def {fn}({arg}):\n    """Return the absolute value of {arg}."""\n    return'
        tests = tuple(({arg: t}, abs(t)) for t in (-7, 0, 5, -12))
        gold = f"abs({arg})"

    return BaseRLTask(
        family="code_func_s1",
        prompt=prompt,
        gold=gold,
        distractors=("None", "0", arg),
        stop_chars=("\n",),
        max_new=14,
        preferred_loops=2,
        py_tests=tests,
    )


def _sample_code_func_s2(rng: random.Random, *, ood: bool = False) -> BaseRLTask:
    """Stage-2 multi-arg, list-comprehension & conditional Python functions (AST-verified)."""
    kind = rng.choice(
        ["linear", "avg2", "abs_diff", "clamp_hi", "max3", "sum_all", "sum_even", "count_pos", "rev_seq", "range_span"]
    )
    if kind == "linear":
        a_arg = "u" if ood else "x"
        m = rng.choice([4, 5]) if ood else rng.choice([2, 3])
        b = rng.choice([7, 9]) if ood else rng.choice([1, 4, 5])
        fn = f"affine_{m}_{b}" if ood else f"lin_{m}_{b}"
        prompt = f'def {fn}({a_arg}):\n    """Return {m} * {a_arg} + {b}."""\n    return'
        tests: tuple[tuple[dict[str, Any], Any], ...] = tuple(({a_arg: t}, m * t + b) for t in (0, 3, -2))
        gold = f"{m} * {a_arg} + {b}"
    elif kind == "avg2":
        p1, p2 = ("u", "w") if ood else ("a", "b")
        fn = "mean_pair" if ood else "avg_two"
        prompt = f'def {fn}({p1}, {p2}):\n    """Return the average of {p1} and {p2}."""\n    return'
        tests = (({p1: 4, p2: 8}, 6.0), ({p1: 1, p2: 2}, 1.5), ({p1: -6, p2: 6}, 0.0))
        gold = f"({p1} + {p2}) / 2"
    elif kind == "abs_diff":
        p1, p2 = ("u", "w") if ood else ("a", "b")
        fn = "gap_abs" if ood else "diff_abs"
        prompt = f'def {fn}({p1}, {p2}):\n    """Return the absolute difference between {p1} and {p2}."""\n    return'
        tests = (({p1: 3, p2: 9}, 6), ({p1: 10, p2: 4}, 6), ({p1: -2, p2: 5}, 7))
        gold = f"abs({p1} - {p2})"
    elif kind == "clamp_hi":
        p1, p2 = ("val", "cap") if ood else ("x", "hi")
        fn = "cap_at" if ood else "clamp_hi"
        prompt = f'def {fn}({p1}, {p2}):\n    """Return the smaller of {p1} and {p2}."""\n    return'
        tests = (({p1: 12, p2: 5}, 5), ({p1: 2, p2: 8}, 2), ({p1: 7, p2: 7}, 7))
        gold = f"min({p1}, {p2})"
    elif kind == "max3":
        p1, p2, p3 = ("u", "v", "w") if ood else ("a", "b", "c")
        fn = "top_of_three" if ood else "max_three"
        prompt = f'def {fn}({p1}, {p2}, {p3}):\n    """Return the largest of {p1}, {p2}, and {p3}."""\n    return'
        tests = (({p1: 1, p2: 9, p3: 4}, 9), ({p1: 8, p2: 2, p3: 5}, 8), ({p1: -3, p2: -1, p3: -7}, -1))
        gold = f"max({p1}, {p2}, {p3})"
    elif kind == "sum_all":
        sa = "vals" if ood else "nums"
        fn = "total_vals" if ood else "sum_list"
        prompt = f'def {fn}({sa}):\n    """Return the sum of all numbers in {sa}."""\n    return'
        tests = (({sa: [1, 2, 3]}, 6), ({sa: [10, -4, 2]}, 8), ({sa: []}, 0))
        gold = f"sum({sa})"
    elif kind == "sum_even":
        sa = "vals" if ood else "nums"
        fn = "even_total" if ood else "sum_even"
        prompt = f'def {fn}({sa}):\n    """Return the sum of even numbers in {sa}."""\n    return'
        tests = (({sa: [1, 2, 3, 4]}, 6), ({sa: [1, 3, 5]}, 0), ({sa: [2, 10, -4]}, 8))
        gold = f"sum(x for x in {sa} if x % 2 == 0)"
    elif kind == "count_pos":
        sa = "vals" if ood else "nums"
        fn = "n_positive" if ood else "count_pos"
        prompt = f'def {fn}({sa}):\n    """Return how many numbers in {sa} are strictly greater than 0."""\n    return'
        tests = (({sa: [-2, 0, 3, 5]}, 2), ({sa: [-1, -5]}, 0), ({sa: [1, 2, 3]}, 3))
        gold = f"sum(1 for x in {sa} if x > 0)"
    elif kind == "rev_seq":
        sa = "text" if ood else "s"
        fn = "flip_str" if ood else "reverse_str"
        prompt = f'def {fn}({sa}):\n    """Return {sa} reversed."""\n    return'
        tests = (({sa: "abc"}, "cba"), ({sa: "python"}, "nohtyp"), ({sa: ""}, ""))
        gold = f"{sa}[::-1]"
    else:
        sa = "vals" if ood else "nums"
        fn = "value_spread" if ood else "range_span"
        prompt = f'def {fn}({sa}):\n    """Return max({sa}) minus min({sa})."""\n    return'
        tests = (({sa: [3, 1, 9, 4]}, 8), ({sa: [7, 7]}, 0), ({sa: [-4, 6]}, 10))
        gold = f"max({sa}) - min({sa})"

    return BaseRLTask(
        family="code_func_s2",
        prompt=prompt,
        gold=gold,
        distractors=("None", "0"),
        stop_chars=("\n",),
        max_new=20,
        preferred_loops=3,
        py_tests=tests,
    )


def _sample_logic_bind(rng: random.Random, *, ood: bool = False) -> BaseRLTask:
    """Multi-hop variable binding, aliasing, dict lookup & Boolean logic (anti-recency)."""
    vpool = _OOD_VARS if ood else _TRAIN_VARS
    spool = _OOD_STRS if ood else _TRAIN_STRS
    kind = rng.choice(["bind_num", "multihop", "dict_kv", "bool_eval"])
    if kind == "bind_num":
        n_v = rng.choice([2, 3, 4])
        vs = rng.sample(vpool, n_v)
        vals = [str(v) for v in rng.sample(range(10, 99), n_v)]
        q_i = rng.randrange(n_v - 1) if rng.random() < 0.75 else (n_v - 1)
        lines = [f"{v} = {val}" for v, val in zip(vs, vals, strict=True)]
        lines.append(f"assert {vs[q_i]} ==")
        return BaseRLTask(
            family="logic_bind",
            prompt="\n".join(lines),
            gold=vals[q_i],
            distractors=tuple(vals[i] for i in range(n_v) if i != q_i),
            max_new=8,
            preferred_loops=2,
        )
    if kind == "multihop":
        v1, v2, v3, v4 = rng.sample(vpool, 4)
        a, b = rng.sample(range(10, 99), 2)
        prompt = f"{v1} = {a}\n{v2} = {b}\n{v3} = {v1}\n{v4} = {v3}\nassert {v4} =="
        return BaseRLTask(
            family="logic_bind",
            prompt=prompt,
            gold=str(a),
            distractors=(str(b), v1, v3),
            max_new=8,
            preferred_loops=3,
        )
    if kind == "dict_kv":
        ks = rng.sample(spool, 3)
        vs = [str(v) for v in rng.sample(range(10, 99), 3)]
        q_i = rng.randrange(2) if rng.random() < 0.75 else 2
        dn = rng.choice(["cfg", "rec", "row", "env"])
        pairs = ", ".join(f"'{k}': {val}" for k, val in zip(ks, vs, strict=True))
        return BaseRLTask(
            family="logic_bind",
            prompt=f"{dn} = {{{pairs}}}\nassert {dn}['{ks[q_i]}'] ==",
            gold=vs[q_i],
            distractors=tuple(vs[i] for i in range(3) if i != q_i),
            max_new=8,
            preferred_loops=3,
        )
    a, b, c = rng.choice([True, False]), rng.choice([True, False]), rng.choice([True, False])
    op1, op2 = rng.choice(["and", "or"]), rng.choice(["and", "or"])
    neg_b = rng.choice([True, False])
    bv = (not b) if neg_b else b
    left = (a and bv) if op1 == "and" else (a or bv)
    ans = (left and c) if op2 == "and" else (left or c)
    b_s = f"(not {b})" if neg_b else str(b)
    return BaseRLTask(
        family="logic_bind",
        prompt=f"assert (({a} {op1} {b_s}) {op2} {c}) ==",
        gold=str(ans),
        distractors=(str(not ans),),
        max_new=8,
        preferred_loops=3,
    )


def _sample_counterfactual(rng: random.Random, *, ood: bool = False) -> BaseRLTask:
    """In-context novel entity KV recall & counterfactual rule faithfulness."""
    if rng.random() < 0.5:
        epool = _OOD_ENTITIES if ood else _TRAIN_ENTITIES
        vpool = _OOD_VALS if ood else _TRAIN_VALS
        ents = rng.sample(epool, 3)
        vals = rng.sample(vpool, 3)
        attr = rng.choice(["crest", "token", "banner"] if ood else ["emblem", "mineral", "export", "symbol"])
        q_i = rng.randrange(2) if rng.random() < 0.75 else 2
        sents = [f"The {attr} of {e} is {v}." for e, v in zip(ents, vals, strict=True)]
        prompt = " ".join(sents) + f" Therefore, the {attr} of {ents[q_i]} is"
        return BaseRLTask(
            family="counterfactual",
            prompt=prompt,
            gold=vals[q_i],
            distractors=tuple(vals[i] for i in range(3) if i != q_i),
            stop_chars=("\n", "."),
            max_new=8,
            preferred_loops=3,
        )
    pool = _OOD_CF if ood else _TRAIN_CF
    subj, prior, alts = rng.choice(pool)
    alt = rng.choice(alts)
    frame = rng.choice(
        [
            f"In this scenario, {subj} {alt} instead of {prior}. In this scenario, {subj}",
            f"Suppose that {subj} {alt}, not {prior}. Under this supposition, {subj}",
            f"Rule set B states that {subj} {alt}. Under rule set B, {subj}",
        ]
    )
    return BaseRLTask(
        family="counterfactual",
        prompt=frame,
        gold=alt,
        distractors=(prior,),
        stop_chars=("\n", ".", " "),
        max_new=8,
        preferred_loops=3,
    )


def load_hf_science_mcq_tasks(*, use_hf: bool = True) -> tuple[list[BaseRLTask], list[BaseRLTask]]:
    """Load real ARC + SciQ MCQ tasks in clean native `Question: ...\\nA) ...\\nAnswer:` format."""
    if not use_hf:
        return [], []
    from datasets import load_dataset  # type: ignore[import-not-found]

    num_map = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}

    def _from_arc(subset: str, split: str) -> list[BaseRLTask]:
        ds = load_dataset("allenai/ai2_arc", subset, split=split)
        out: list[BaseRLTask] = []
        for row in ds:
            ch = row.get("choices", {})
            lbs = [num_map.get(str(x).strip().upper(), str(x).strip().upper()) for x in ch.get("label", [])]
            txts = [str(x).strip() for x in ch.get("text", [])]
            raw_k = str(row.get("answerKey", "")).strip().upper()
            gold = num_map.get(raw_k, raw_k)
            if len(lbs) < 3 or len(lbs) != len(txts) or gold not in lbs:
                continue
            opts = "\n".join(f"{lb}) {tx}" for lb, tx in zip(lbs, txts, strict=True))
            prompt = f"Question: {str(row['question']).strip()}\n{opts}\nAnswer:"
            dists = tuple(lb for lb in lbs if lb != gold)
            out.append(
                BaseRLTask(
                    family="science_mcq",
                    prompt=prompt,
                    gold=gold,
                    distractors=dists,
                    stop_chars=("\n", ")", ".", " "),
                    max_new=6,
                    preferred_loops=3 if "Challenge" in subset else 2,
                    is_mcq=True,
                )
            )
        return out

    def _from_sciq(split: str, seed: int) -> list[BaseRLTask]:
        ds = load_dataset("allenai/sciq", split=split)
        rng = random.Random(seed)
        letters = ("A", "B", "C", "D")
        out: list[BaseRLTask] = []
        for row in ds:
            q = str(row.get("question", "")).strip()
            cor = str(row.get("correct_answer", "")).strip()
            ds_opts = [
                str(row.get("distractor1", "")).strip(),
                str(row.get("distractor2", "")).strip(),
                str(row.get("distractor3", "")).strip(),
            ]
            if not q or not cor or any(not d for d in ds_opts):
                continue
            opts_list = [cor, *ds_opts]
            rng.shuffle(opts_list)
            gold = letters[opts_list.index(cor)]
            opts = "\n".join(f"{lb}) {tx}" for lb, tx in zip(letters, opts_list, strict=True))
            out.append(
                BaseRLTask(
                    family="science_mcq",
                    prompt=f"Question: {q}\n{opts}\nAnswer:",
                    gold=gold,
                    distractors=tuple(lb for lb in letters if lb != gold),
                    stop_chars=("\n", ")", ".", " "),
                    max_new=6,
                    preferred_loops=2,
                    is_mcq=True,
                )
            )
        return out

    train_sci = _from_arc("ARC-Easy", "train") + _from_arc("ARC-Challenge", "train") + _from_sciq("train", 701)[:4000]
    rng_ev = random.Random(900_077)
    arc_test = _from_arc("ARC-Challenge", "test")
    sciq_test = _from_sciq("test", 900_078)
    rng_ev.shuffle(arc_test)
    rng_ev.shuffle(sciq_test)
    test_sci = arc_test[:100] + sciq_test[:100]
    return train_sci, test_sci


def sample_base_task(
    family: str,
    rng: random.Random,
    *,
    ood: bool = False,
    science_pool: Sequence[BaseRLTask] = (),
) -> BaseRLTask:
    if family == "math_arith_s1":
        return _sample_math_arith_s1(rng, ood=ood)
    if family == "math_arith_s2":
        return _sample_math_arith_s2(rng, ood=ood)
    if family == "math_algebra":
        return _sample_math_algebra(rng, ood=ood)
    if family == "code_func_s1":
        return _sample_code_func_s1(rng, ood=ood)
    if family == "code_func_s2":
        return _sample_code_func_s2(rng, ood=ood)
    if family == "logic_bind":
        return _sample_logic_bind(rng, ood=ood)
    if family == "counterfactual":
        return _sample_counterfactual(rng, ood=ood)
    if family == "science_mcq":
        if not science_pool:
            raise ValueError("science_mcq requested with empty science_pool")
        return science_pool[rng.randrange(len(science_pool))]
    raise ValueError(f"Unknown base RL family={family!r}")


# ---------------------------------------------------------------------------
# 3. Deterministic Safe-AST & Boundary-Exact Verifier + Stop-Masking
# ---------------------------------------------------------------------------

_SAFE_BINOPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: lambda a, b: a**b if abs(b) <= 8 else (_ for _ in ()).throw(ValueError("pow")),
}
_SAFE_UNOPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
}
_SAFE_CMPOPS: dict[type[ast.cmpop], Any] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}
_SAFE_FUNCS: dict[str, Any] = {
    "min": min,
    "max": max,
    "abs": abs,
    "len": len,
    "sum": sum,
    "int": int,
    "float": float,
}


def safe_eval_py_expr(expr_str: str, env: dict[str, Any]) -> tuple[bool, Any]:
    """Pure-AST sandboxed evaluator for 1-line Python expressions (including generator comprehensions)."""
    s = expr_str.strip()
    if not s or len(s) > 128:
        return False, None
    if "#" in s:
        s = s.split("#", 1)[0].strip()
    if not s:
        return False, None
    try:
        tree = ast.parse(s, mode="eval")
    except SyntaxError:
        return False, None

    def _ev(node: ast.AST, loc: dict[str, Any], depth: int = 0) -> Any:
        if depth > 20:
            raise ValueError("depth")
        if isinstance(node, ast.Expression):
            return _ev(node.body, loc, depth + 1)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float, bool, str, type(None))):
                return node.value
            raise ValueError("const")
        if isinstance(node, ast.Name):
            if node.id in loc:
                return loc[node.id]
            raise ValueError("name")
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNOPS:
            return _SAFE_UNOPS[type(node.op)](_ev(node.operand, loc, depth + 1))
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
            return _SAFE_BINOPS[type(node.op)](
                _ev(node.left, loc, depth + 1), _ev(node.right, loc, depth + 1)
            )
        if isinstance(node, ast.BoolOp):
            vals = [_ev(v, loc, depth + 1) for v in node.values]
            if isinstance(node.op, ast.And):
                res: Any = True
                for v in vals:
                    res = res and v
                return res
            if isinstance(node.op, ast.Or):
                res = False
                for v in vals:
                    res = res or v
                return res
            raise ValueError("boolop")
        if isinstance(node, ast.Compare):
            left = _ev(node.left, loc, depth + 1)
            for op, comp in zip(node.ops, node.comparators, strict=True):
                if type(op) not in _SAFE_CMPOPS:
                    raise ValueError("cmp")
                right = _ev(comp, loc, depth + 1)
                if not _SAFE_CMPOPS[type(op)](left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.IfExp):
            return (
                _ev(node.body, loc, depth + 1)
                if _ev(node.test, loc, depth + 1)
                else _ev(node.orelse, loc, depth + 1)
            )
        if isinstance(node, ast.Slice):
            lo = None if node.lower is None else _ev(node.lower, loc, depth + 1)
            hi = None if node.upper is None else _ev(node.upper, loc, depth + 1)
            st = None if node.step is None else _ev(node.step, loc, depth + 1)
            return slice(lo, hi, st)
        if isinstance(node, ast.Subscript):
            return _ev(node.value, loc, depth + 1)[_ev(node.slice, loc, depth + 1)]
        if isinstance(node, ast.List):
            return [_ev(e, loc, depth + 1) for e in node.elts]
        if isinstance(node, ast.Tuple):
            return tuple(_ev(e, loc, depth + 1) for e in node.elts)
        if isinstance(node, (ast.GeneratorExp, ast.ListComp)):
            if len(node.generators) != 1:
                raise ValueError("multi_gen")
            gen = node.generators[0]
            if not isinstance(gen.target, ast.Name):
                raise ValueError("gen_target")
            iterable = _ev(gen.iter, loc, depth + 1)
            if len(iterable) > 128:
                raise ValueError("too_long")
            res_list: list[Any] = []
            for item in iterable:
                sub_loc = {**loc, gen.target.id: item}
                if all(_ev(cond, sub_loc, depth + 1) for cond in gen.ifs):
                    res_list.append(_ev(node.elt, sub_loc, depth + 1))
            return res_list
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _SAFE_FUNCS
            and not node.keywords
        ):
            args = [_ev(a, loc, depth + 1) for a in node.args]
            return _SAFE_FUNCS[node.func.id](*args)
        raise ValueError("unsupported")

    try:
        return True, _ev(tree, dict(env))
    except Exception:
        return False, None


def _has_short_loop(toks: Sequence[int]) -> bool:
    n = len(toks)
    for k in (1, 2, 3):
        if n < 3 * k:
            continue
        for i in range(n - 3 * k + 1):
            pat = toks[i : i + k]
            if toks[i + k : i + 2 * k] == pat and toks[i + 2 * k : i + 3 * k] == pat:
                return True
    return False


def _starts_with_clean(text: str, target: str) -> tuple[bool, str]:
    if not text.startswith(target):
        return False, ""
    rest = text[len(target) :]
    if rest and target and (target[-1].isalnum() or target[-1] == "'") and rest[0].isalnum():
        return False, rest
    return True, rest


def verify_base_completion(
    tok: Model1Tokenizer64K,
    task: BaseRLTask,
    gen_ids: Sequence[int],
    *,
    swap_penalty: float = 0.35,
) -> tuple[float, int, dict[str, Any]]:
    """Verify completion and return `(reward, active_len, info)` stopping right at delimiter."""
    ids = [int(t) for t in gen_ids]
    active_len = len(ids)
    seen_non_ws = False
    for i, tid in enumerate(ids):
        piece = tok.decode([tid])
        if any(not ch.isspace() for ch in piece):
            seen_non_ws = True
        if seen_non_ws and any(sc in piece for sc in task.stop_chars):
            active_len = i + 1
            break

    trimmed_txt = tok.decode(ids[:active_len])
    s = trimmed_txt.lstrip(" \t")
    has_loop = _has_short_loop(ids)

    # Functional AST evaluation path for Python functions
    if task.py_tests is not None:
        expr = s.split("\n", 1)[0].strip()
        if not expr:
            return -0.20, active_len, {"exact": False, "swap": False, "loop": has_loop, "txt": ""}
        n_pass, n_valid = 0, 0
        for env, expected in task.py_tests:
            ok, got = safe_eval_py_expr(expr, env)
            if ok:
                n_valid += 1
                if isinstance(expected, bool):
                    if isinstance(got, bool) and got == expected:
                        n_pass += 1
                elif isinstance(expected, float) and isinstance(got, (int, float)):
                    if abs(float(got) - expected) < 1e-6:
                        n_pass += 1
                elif got == expected:
                    n_pass += 1
        n_tot = len(task.py_tests)
        if n_pass == n_tot:
            rew = 1.0 if not has_loop else 0.50
            return rew, active_len, {"exact": True, "swap": False, "loop": has_loop, "txt": expr}
        if expr in task.distractors:
            return -swap_penalty - (0.25 if has_loop else 0.0), active_len, {
                "exact": False,
                "swap": True,
                "loop": has_loop,
                "txt": expr,
            }
        rew = 0.25 * (n_pass / max(1, n_tot)) + (0.05 if n_valid == n_tot else 0.0)
        if has_loop:
            rew -= 0.25
        return float(rew), active_len, {"exact": False, "swap": False, "loop": has_loop, "txt": expr}

    # Exact token-boundary match (handles MCQ `A` or `A)` cleanly)
    cmp_s = s.upper() if task.is_mcq else s
    cmp_gold = task.gold.upper() if task.is_mcq else task.gold
    ok_exact, rest = _starts_with_clean(cmp_s, cmp_gold)
    if ok_exact:
        clean_term = (rest == "") or (rest[0] in ("\n", ".", ",", ";", " ", ")", "#"))
        rew = 1.0 if (clean_term and not has_loop) else (0.75 if not has_loop else 0.50)
        return rew, active_len, {"exact": True, "swap": False, "loop": has_loop, "txt": trimmed_txt}

    # Explicit distractor / prior-override / wrong-MCQ penalty
    for d in task.distractors:
        cmp_d = d.upper() if task.is_mcq else d
        if cmp_d and _starts_with_clean(cmp_s, cmp_d)[0]:
            pen = 0.25 if task.is_mcq else swap_penalty
            return -pen - (0.25 if has_loop else 0.0), active_len, {
                "exact": False,
                "swap": True,
                "loop": has_loop,
                "txt": trimmed_txt,
            }

    # Partial content-token prefix shaping for multi-token numbers/strings
    rew = 0.0
    if not task.is_mcq and s:
        g_ids = tok.encode_ordinary(task.gold)
        p_ids = tok.encode_ordinary(s)
        if len(g_ids) >= 2 and p_ids:
            k_match = 0
            for a, b in zip(p_ids, g_ids, strict=False):
                if a == b:
                    k_match += 1
                else:
                    break
            if k_match > 0:
                rew = 0.30 * (k_match / len(g_ids))
    if has_loop:
        rew -= 0.25
    if not s.strip():
        rew -= 0.20
    return float(rew), active_len, {"exact": False, "swap": False, "loop": has_loop, "txt": trimmed_txt[:40]}


# ---------------------------------------------------------------------------
# 4. General-Text Forward-KL Anchor & Held-Out 4-Domain Pretrain BPB Guard
# ---------------------------------------------------------------------------


def load_pretrain_anchor_and_eval(
    tok: Model1Tokenizer64K,
    *,
    seq_len: int = 256,
    tokens_per_domain: int = 65_536,
    cache_dir: str = "/content/osai_rl/pretrain_cache",
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Fetch 1 train shard + 1 held-out eval shard per `OSAILABS/model1-pretrain-*` domain."""
    from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

    pools = discover_domain_pools(DEFAULT_DOMAIN_REPOS)
    train_arrs: dict[str, np.ndarray] = {}
    eval_arrs: dict[str, np.ndarray] = {}

    for pool in pools:
        for split_name, shard_list, dst_dict in (
            ("train", pool.train_shards[:1], train_arrs),
            ("eval", pool.eval_shards[:1], eval_arrs),
        ):
            if not shard_list:
                continue
            local = hf_hub_download(
                repo_id=pool.repo_id,
                filename=shard_list[0],
                repo_type="dataset",
                local_dir=cache_dir,
            )
            texts = _read_parquet_texts(local, max_rows=300)
            toks_all: list[int] = []
            for ids in tok.encode_ordinary_batch(texts, num_threads=8):
                toks_all.extend(ids)
                toks_all.append(tok.eod_id)
                if len(toks_all) >= tokens_per_domain + seq_len + 2:
                    break
            dst_dict[pool.name] = np.asarray(toks_all, dtype=np.int64)
            print(
                f"  [Pretrain {split_name:5s}] {pool.name:8s}: {len(toks_all):,} tokens cached",
                flush=True,
            )
    return train_arrs, eval_arrs


@torch.no_grad()
def eval_pretrain_guard(
    model: SeedV0Model,
    eval_arrs: dict[str, np.ndarray],
    *,
    n_loops: int = 2,
    seq_len: int = 256,
    n_seqs: int = 16,
) -> dict[str, float]:
    """Measure held-out 4-domain pretrain NLL (loss) to prove RL causes zero LM forgetting."""
    if not eval_arrs:
        return {}
    was_tr = model.training
    model.eval()
    dev = next(model.parameters()).device
    bg = (
        torch.ones((len(model.engram_banks),), device=dev, dtype=torch.float32)
        if len(model.engram_banks) > 0
        else None
    )
    out: dict[str, float] = {}
    for dom, arr in eval_arrs.items():
        max_n = min(n_seqs, (len(arr) - 1) // seq_len)
        if max_n <= 0:
            continue
        x_np = np.stack([arr[i * seq_len : (i + 1) * seq_len] for i in range(max_n)], axis=0)
        y_np = np.stack([arr[i * seq_len + 1 : (i + 1) * seq_len + 1] for i in range(max_n)], axis=0)
        xb = torch.from_numpy(x_np).to(dev)
        yb = torch.from_numpy(y_np).to(dev)
        _, loss = model(xb, yb, return_logits=False, n_loops=n_loops, bank_gates=bg)
        assert loss is not None
        out[dom] = round(float(loss.item()), 4)
    if out:
        out["mean_loss"] = round(sum(out.values()) / len(out), 4)
    if was_tr:
        model.train()
    return out


def compute_anchor_forward_kl(
    model: SeedV0Model,
    ref_model: SeedV0Model,
    train_arrs: dict[str, np.ndarray],
    rng: random.Random,
    *,
    n_loops: int = 2,
    batch_size: int = 4,
    seq_len: int = 192,
) -> torch.Tensor:
    """Compute exact Forward-KL `D_KL(pi_ref || pi_theta)` on real `OSAILABS` pretrain chunks."""
    dev = next(model.parameters()).device
    doms = sorted(train_arrs.keys())
    rows = []
    for i in range(batch_size):
        arr = train_arrs[doms[i % len(doms)]]
        off = rng.randint(0, max(0, len(arr) - seq_len - 1))
        rows.append(arr[off : off + seq_len])
    xb = torch.from_numpy(np.stack(rows, axis=0)).to(dev)
    bg = (
        torch.ones((len(model.engram_banks),), device=dev, dtype=torch.float32)
        if len(model.engram_banks) > 0
        else None
    )
    h_pol, _ = model.run_trunk(xb, n_loops=n_loops, bank_gates=bg)
    w_pol = model._lm_head_weight().to(h_pol.dtype)
    with torch.no_grad():
        h_ref, _ = ref_model.run_trunk(xb, n_loops=n_loops, bank_gates=bg)
        w_ref = ref_model._lm_head_weight().to(h_ref.dtype)

    # Chunk across tokens so we never materialize full [B*T, 65536] at once
    hp_flat = h_pol.reshape(-1, h_pol.shape[-1])
    hr_flat = h_ref.reshape(-1, h_ref.shape[-1])
    n_tok = hp_flat.shape[0]
    kl_sum = torch.zeros((), device=dev, dtype=torch.float32)
    chunk = 128
    for s in range(0, n_tok, chunk):
        e = min(n_tok, s + chunk)
        lp_pol = F.log_softmax(F.linear(hp_flat[s:e], w_pol).float(), dim=-1)
        with torch.no_grad():
            lp_ref = F.log_softmax(F.linear(hr_flat[s:e], w_ref).float(), dim=-1)
            p_ref = lp_ref.exp()
        kl_sum = kl_sum + (p_ref * (lp_ref - lp_pol)).sum()
    return kl_sum / float(max(1, n_tok))


# ---------------------------------------------------------------------------
# 5. Held-Out OOD Multi-Domain Evaluation (Batched KV-Cache)
# ---------------------------------------------------------------------------


def build_fixed_ood_suite(
    science_test: Sequence[BaseRLTask], *, per_family: int = 40, seed: int = 20261220
) -> dict[str, list[BaseRLTask]]:
    rng = random.Random(seed)
    fams = [
        "math_arith_s1",
        "math_arith_s2",
        "math_algebra",
        "code_func_s1",
        "code_func_s2",
        "logic_bind",
        "counterfactual",
    ]
    suite: dict[str, list[BaseRLTask]] = {
        fam: [sample_base_task(fam, rng, ood=True) for _ in range(per_family)] for fam in fams
    }
    if science_test:
        suite["science_mcq"] = list(science_test[: max(per_family, 100)])
    return suite


@torch.no_grad()
def evaluate_base_ood(
    model: SeedV0Model,
    tok: Model1Tokenizer64K,
    ood_suite: dict[str, list[BaseRLTask]],
    *,
    n_loops: int = 2,
    eval_batch_size: int = 128,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    stop_ids = (int(tok.eod_id), int(tok.special_tokens["<|im_end|>"]))
    by_fam: dict[str, dict[str, Any]] = {}
    all_exact: list[float] = []
    all_swap: list[float] = []
    math_exact: list[float] = []
    code_exact: list[float] = []

    for fam, tasks in ood_suite.items():
        if not tasks:
            continue
        prompts = [tok.encode_ordinary(t.prompt) for t in tasks]
        max_new = max(t.max_new for t in tasks)
        gen_ids_all: list[list[int]] = []
        for s in range(0, len(prompts), eval_batch_size):
            gen = generate_batched_kv(
                model,
                prompts[s : s + eval_batch_size],
                max_new_tokens=max_new,
                temperature=0.0,
                stop_token_ids=stop_ids,
                n_loops=n_loops,
            )
            gen_ids_all.extend(gen.response_ids)

        ex_list, sw_list, lp_list = [], [], []
        sample_show: dict[str, str] = {}
        for t, gids in zip(tasks, gen_ids_all, strict=True):
            _, _, info = verify_base_completion(tok, t, gids[: t.max_new])
            ex_list.append(1.0 if info["exact"] else 0.0)
            sw_list.append(1.0 if info["swap"] else 0.0)
            lp_list.append(1.0 if info["loop"] else 0.0)
            if not sample_show:
                sample_show = {
                    "prompt": t.prompt.replace("\n", "\\n")[:90],
                    "gold": t.gold,
                    "got": str(info["txt"]).replace("\n", "\\n")[:50],
                    "ok": str(info["exact"]),
                }

        acc = round(100.0 * sum(ex_list) / len(ex_list), 2)
        sw = round(100.0 * sum(sw_list) / len(sw_list), 2)
        lp = round(100.0 * sum(lp_list) / len(lp_list), 2)
        by_fam[fam] = {"n": len(tasks), "exact_pct": acc, "swap_pct": sw, "loop_pct": lp, "sample": sample_show}
        all_exact.extend(ex_list)
        all_swap.extend(sw_list)
        if fam.startswith("math_"):
            math_exact.extend(ex_list)
        elif fam.startswith("code_"):
            code_exact.extend(ex_list)

    return {
        "n_loops": n_loops,
        "overall_exact_pct": round(100.0 * sum(all_exact) / max(1, len(all_exact)), 2),
        "math_exact_pct": round(100.0 * sum(math_exact) / max(1, len(math_exact)), 2),
        "code_exact_pct": round(100.0 * sum(code_exact) / max(1, len(code_exact)), 2),
        "overall_swap_pct": round(100.0 * sum(all_swap) / max(1, len(all_swap)), 2),
        "eval_sec": round(time.perf_counter() - t0, 1),
        "by_family": by_fam,
    }


def _print_ood(label: str, ev: dict[str, Any], guard: dict[str, float] | None = None) -> None:
    g_str = f" | PretrainGuard={guard.get('mean_loss', 0.0):.4f}" if guard else ""
    print(
        f"\n=== OOD EVAL [{label}] (R={ev['n_loops']}, {ev['eval_sec']}s) "
        f"OVERALL={ev['overall_exact_pct']:5.2f}% | Math={ev['math_exact_pct']:5.2f}% | "
        f"Code={ev['code_exact_pct']:5.2f}% | Swap={ev['overall_swap_pct']:4.1f}%{g_str} ===",
        flush=True,
    )
    for fam, d in ev["by_family"].items():
        sp = d["sample"]
        print(
            f"  {fam:16s} ({d['n']:3d}): exact={d['exact_pct']:5.2f}% | swap={d['swap_pct']:4.1f}% "
            f"| loop={d['loop_pct']:4.1f}% | ex: {sp['prompt']} -> {sp['got']!r} (gold={sp['gold']!r}, ok={sp['ok']})",
            flush=True,
        )


# ---------------------------------------------------------------------------
# 6. Core Difficulty-RP Base-Completion GRPO Loop
# ---------------------------------------------------------------------------


def run_base_grpo_round(
    model: SeedV0Model,
    tok: Model1Tokenizer64K,
    families: list[str],
    base_weights: dict[str, float],
    science_train: Sequence[BaseRLTask],
    pretrain_anchor: dict[str, np.ndarray],
    *,
    round_name: str,
    steps: int = 200,
    prompts_per_step: int = 16,
    group_size: int = 16,
    loop_choices: tuple[int, ...] = (2, 3),
    temperature: float = 0.85,
    ppo_epochs: int = 2,
    minibatch_size: int = 64,
    lr_muon: float = 1.5e-4,
    lr_adam: float = 6.0e-5,
    kl_coef: float = 0.04,
    anchor_kl_coef: float = 0.08,
    rp_gamma: float = 2.0,
    rp_decay: float = 0.95,
    probe_every: int = 25,
    rl_scope: str = "core_gates",
    use_normuon: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    rng = random.Random(seed)
    dev = next(model.parameters()).device
    stop_ids = (int(tok.eod_id), int(tok.special_tokens["<|im_end|>"]))
    pad_id = int(tok.pad_id)

    scope_info = configure_rl_trainable_scope(model, rl_scope)
    ref_model = copy.deepcopy(model).to(dev).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    hp = GRPOHyperparams(
        algo="dr_grpo",
        clip_eps_low=0.20,
        clip_eps_high=0.28,
        kl_coef=kl_coef,
        min_reward_span=0.35,
        adv_clip=4.0,
    )
    rp = DifficultyRPTracker(
        families,
        gamma=rp_gamma,
        decay=rp_decay,
        competency_focus=True,
        min_diff_weight=0.05,
    )

    def _refresh_empirical_difficulty(probe_n: int = 24) -> None:
        p_tasks: list[BaseRLTask] = []
        p_fams: list[str] = []
        for fam in families:
            for _ in range(probe_n):
                p_tasks.append(sample_base_task(fam, rng, ood=False, science_pool=science_train))
                p_fams.append(fam)
        p_ids = [tok.encode_ordinary(t.prompt) for t in p_tasks]
        m_new = max(t.max_new for t in p_tasks)
        gen = generate_batched_kv(
            model,
            p_ids,
            max_new_tokens=m_new,
            temperature=0.0,
            stop_token_ids=stop_ids,
            n_loops=loop_choices[-1],
        )
        att = {f: 0 for f in families}
        suc = {f: 0 for f in families}
        for fam, t, gids in zip(p_fams, p_tasks, gen.response_ids, strict=True):
            _, _, info = verify_base_completion(tok, t, gids[: t.max_new])
            att[fam] += 1
            if info["exact"]:
                suc[fam] += 1
        for fam in families:
            rp.update_eval(fam, att[fam], suc[fam])

    _refresh_empirical_difficulty(probe_n=24)

    opt = BatchedMuonAdamW(
        model,
        lr_muon=lr_muon,
        lr_adamw=lr_adam,
        weight_decay=0.0,
        gate_mult=2.0,
        engram_lr_mult=1.0,
        ortho_mode="polar_express",
        cautious_wd=True,
        use_normuon=use_normuon,
    )
    base_lrs = [float(pg["lr"]) for pg in opt.param_groups]

    print(
        f"\n>>> Starting {round_name} ({steps} steps, P={prompts_per_step} x G={group_size} = "
        f"{prompts_per_step * group_size} rollouts/step, loops={loop_choices}, scope={rl_scope} "
        f"({scope_info['trainable_params'] / 1e6:.2f}M train), RP gamma={rp_gamma}/decay={rp_decay}, "
        f"kl={kl_coef}, anchor_kl={anchor_kl_coef})",
        flush=True,
    )
    snap0 = {
        k: f"p={v['p']:.2f}/w={v['diff_w']:.2f}/prob={v['sample_prob']:.2f}"
        for k, v in rp.snapshot(base_weights=base_weights).items()
    }
    print(f"  [RP Init] {snap0}", flush=True)

    t0 = time.perf_counter()
    hist_exact: list[float] = []
    hist_rew: list[float] = []
    hist_act: list[float] = []
    hist_kl: list[float] = []
    hist_anc: list[float] = []
    hist_ent: list[float] = []
    tot_rollouts = 0
    tot_gen_toks = 0

    for step in range(1, steps + 1):
        if step <= 12:
            lr_sc = step / 12.0
        else:
            prog = (step - 12) / max(1, steps - 12)
            lr_sc = 0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg, blr in zip(opt.param_groups, base_lrs, strict=True):
            pg["lr"] = blr * lr_sc

        if step > 1 and (step % probe_every == 0):
            _refresh_empirical_difficulty(probe_n=24)

        cur_loops = loop_choices[(step - 1) % len(loop_choices)]
        probs = rp.domain_sampling_probs(base_weights=base_weights, min_floor=0.05)
        fam_list = list(families)
        cdf: list[float] = []
        acc = 0.0
        for f in fam_list:
            acc += probs[f]
            cdf.append(acc)

        tasks: list[BaseRLTask] = []
        for _ in range(prompts_per_step):
            u = rng.random()
            fi = 0
            while fi < len(cdf) - 1 and u > cdf[fi]:
                fi += 1
            tasks.append(sample_base_task(fam_list[fi], rng, ood=False, science_pool=science_train))

        prompt_ids_base = [tok.encode_ordinary(t.prompt) for t in tasks]
        max_new = max(t.max_new for t in tasks)

        flat_tasks: list[BaseRLTask] = []
        flat_prompts: list[list[int]] = []
        for t, pids in zip(tasks, prompt_ids_base, strict=True):
            for _ in range(group_size):
                flat_tasks.append(t)
                flat_prompts.append(pids)

        gen = generate_batched_kv(
            model,
            flat_prompts,
            max_new_tokens=max_new,
            temperature=temperature,
            top_p=0.95,
            stop_token_ids=stop_ids,
            n_loops=cur_loops,
        )
        tot_rollouts += len(flat_tasks)
        tot_gen_toks += gen.total_generated_tokens

        rews = np.empty((prompts_per_step, group_size), dtype=np.float32)
        exacts = np.empty((prompts_per_step, group_size), dtype=np.float32)
        active_lens: list[int] = []
        for gi in range(prompts_per_step):
            t = tasks[gi]
            g_exact = 0
            for k in range(group_size):
                idx_f = gi * group_size + k
                r_val, a_len, info = verify_base_completion(
                    tok, t, gen.response_ids[idx_f][: t.max_new]
                )
                rews[gi, k] = r_val
                exacts[gi, k] = 1.0 if info["exact"] else 0.0
                active_lens.append(a_len)
                if info["exact"]:
                    g_exact += 1
            # Record RP strictly for genuinely solved groups (prevents format/prefix RP saturation!)
            if g_exact > 0:
                rp.record_rp(t.family, float(g_exact) / float(group_size))

        # Dr. GRPO unbiased advantages + post-normalization Difficulty-RP scaling `A * (1 - p)^gamma`
        adv_np, active_groups = compute_group_advantages_np(
            rews, algo=hp.algo, adv_clip=hp.adv_clip, min_reward_span=hp.min_reward_span
        )
        adv_np = rp.weight_advantages_np(adv_np, [t.family for t in tasks])

        hist_rew.append(float(rews.mean()))
        hist_exact.append(float(exacts.mean()))
        hist_act.append(float(active_groups.mean()))

        keep_idx = [
            gi * group_size + k
            for gi in range(prompts_per_step)
            if active_groups[gi]
            for k in range(group_size)
            if active_lens[gi * group_size + k] > 0
        ]
        if len(keep_idx) < 4:
            continue

        # Assemble exact stop-masked [N_keep, T] training tensors
        seqs, p_lens, a_lens, adv_vals = [], [], [], []
        flat_adv = adv_np.reshape(-1)
        for idx_f in keep_idx:
            pids = flat_prompts[idx_f]
            a_len = active_lens[idx_f]
            rids = gen.response_ids[idx_f][:a_len]
            seqs.append(pids + rids)
            p_lens.append(len(pids))
            a_lens.append(len(rids))
            adv_vals.append(float(flat_adv[idx_f]))

        n_keep = len(seqs)
        max_seq = min(512, max(len(s) for s in seqs))
        t_len = max_seq - 1
        inp_np = np.full((n_keep, t_len), pad_id, dtype=np.int64)
        tgt_np = np.zeros((n_keep, t_len), dtype=np.int64)
        msk_np = np.zeros((n_keep, t_len), dtype=np.float32)

        for bi, (seq, pl, al) in enumerate(zip(seqs, p_lens, a_lens, strict=True)):
            L = min(len(seq), max_seq)
            if L <= 1:
                continue
            inp_np[bi, : L - 1] = seq[: L - 1]
            tgt_np[bi, : L - 1] = seq[1:L]
            st_r = max(0, pl - 1)
            en_r = min(L - 1, st_r + al)
            if st_r < en_r:
                msk_np[bi, st_r:en_r] = 1.0

        inp_t = torch.from_numpy(inp_np).to(dev, non_blocking=True)
        tgt_t = torch.from_numpy(tgt_np).to(dev, non_blocking=True)
        msk_t = torch.from_numpy(msk_np).to(dev, non_blocking=True)
        adv_t = torch.tensor(adv_vals, device=dev, dtype=torch.float32)

        model.eval()
        with torch.no_grad():
            old_chunks, ref_chunks = [], []
            for s in range(0, n_keep, minibatch_size):
                e = min(n_keep, s + minibatch_size)
                lo, _ = sequence_token_logprobs(
                    model, inp_t[s:e], tgt_t[s:e], msk_t[s:e], n_loops=cur_loops
                )
                lr_t, _ = sequence_token_logprobs(
                    ref_model, inp_t[s:e], tgt_t[s:e], msk_t[s:e], n_loops=cur_loops
                )
                old_chunks.append(lo)
                ref_chunks.append(lr_t)
            logp_old_all = torch.cat(old_chunks, dim=0)
            logp_ref_all = torch.cat(ref_chunks, dim=0)

        model.train()
        s_kl, s_ent, s_anc, n_mb = 0.0, 0.0, 0.0, 0
        for ep in range(ppo_epochs):
            perm = torch.randperm(n_keep, device=dev)
            opt.zero_grad(set_to_none=True)
            n_ch = max(1, (n_keep + minibatch_size - 1) // minibatch_size)
            for s in range(0, n_keep, minibatch_size):
                mb = perm[s : s + minibatch_size]
                logp_new, ent = sequence_token_logprobs(
                    model,
                    inp_t[mb],
                    tgt_t[mb],
                    msk_t[mb],
                    n_loops=cur_loops,
                    disable_engram_dropout=True,
                )
                loss_pg, m = dapo_policy_loss_torch(
                    logp_new,
                    logp_old_all[mb],
                    adv_t[mb],
                    msk_t[mb],
                    logp_ref=logp_ref_all[mb],
                    hp=hp,
                    max_response_len=max_new,
                )
                (loss_pg / float(n_ch)).backward()
                s_kl += m["kl_loss"]
                s_ent += float(ent.item())
                n_mb += 1

            # General-text Forward-KL anchor on real OSAILABS pretrain shards (once per step)
            if ep == 0 and pretrain_anchor and anchor_kl_coef > 0.0:
                anc_kl = compute_anchor_forward_kl(
                    model, ref_model, pretrain_anchor, rng, n_loops=cur_loops, batch_size=4, seq_len=192
                )
                (anchor_kl_coef * anc_kl).backward()
                s_anc = float(anc_kl.item())

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            model.update_moe_load_balance_(gamma=2e-3)

        hist_kl.append(s_kl / max(1, n_mb))
        hist_ent.append(s_ent / max(1, n_mb))
        hist_anc.append(s_anc)

        if step == 1 or step % 20 == 0 or step == steps:
            dt = time.perf_counter() - t0
            ex_w = 100.0 * sum(hist_exact[-20:]) / len(hist_exact[-20:])
            rw_w = sum(hist_rew[-20:]) / len(hist_rew[-20:])
            ac_w = 100.0 * sum(hist_act[-20:]) / len(hist_act[-20:])
            kl_w = sum(hist_kl[-20:]) / len(hist_kl[-20:])
            en_w = sum(hist_ent[-20:]) / len(hist_ent[-20:])
            an_w = sum(hist_anc[-20:]) / len(hist_anc[-20:])
            print(
                f"  [{round_name} step {step:3d}/{steps} R={cur_loops}] exact={ex_w:5.1f}% "
                f"rew={rw_w:+.3f} act_grp={ac_w:4.1f}% kl={kl_w:.4f} anc_kl={an_w:.4f} "
                f"ent={en_w:.2f} | {tot_gen_toks / max(1e-3, dt):.0f} tok/s | {dt / 60:.1f}m",
                flush=True,
            )
            if step % 40 == 0 or step == steps:
                snap = {
                    k: f"p={v['p']:.2f}/w={v['diff_w']:.2f}/rp={v['total_rp']:.1f}/pr={v['sample_prob']:.2f}"
                    for k, v in rp.snapshot(base_weights=base_weights).items()
                }
                print(f"    [RP step {step:3d}] {snap}", flush=True)

    configure_rl_trainable_scope(model, "all")
    del ref_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "round": round_name,
        "steps": steps,
        "total_rollouts": tot_rollouts,
        "total_gen_tokens": tot_gen_toks,
        "start_exact_pct": round(100.0 * sum(hist_exact[:15]) / max(1, len(hist_exact[:15])), 2),
        "end_exact_pct": round(100.0 * sum(hist_exact[-20:]) / max(1, len(hist_exact[-20:])), 2),
        "end_kl": round(sum(hist_kl[-20:]) / max(1, len(hist_kl[-20:])), 4),
        "end_anchor_kl": round(sum(hist_anc[-20:]) / max(1, len(hist_anc[-20:])), 4),
        "rp_snapshot": rp.snapshot(base_weights=base_weights),
        "wall_sec": round(time.perf_counter() - t0, 1),
    }


# ---------------------------------------------------------------------------
# 7. CLI Entrypoint (3 Targeted RL Rounds + Full Before/After OOD & BPB Audit)
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Base-completion Difficulty-RP RLVR for Model 1")
    p.add_argument("--seed-tag", type=str, default="seed-v0-base")
    p.add_argument("--tag-prefix", type=str, default="seed-v0-base-rl")
    p.add_argument("--hf-repo", type=str, default=DEFAULT_PRIVATE_CKPT_REPO)
    p.add_argument("--out-dir", type=str, default="/content/osai_base_rl")
    p.add_argument("--r1-steps", type=int, default=200)
    p.add_argument("--r2-steps", type=int, default=240)
    p.add_argument("--r3-steps", type=int, default=160)
    p.add_argument("--prompts-per-step", type=int, default=16)
    p.add_argument("--group-size", type=int, default=16)
    p.add_argument("--rp-gamma", type=float, default=2.0)
    p.add_argument("--rp-decay", type=float, default=0.95)
    p.add_argument("--rl-scope", type=str, default="core_gates")
    p.add_argument("--normuon", action="store_true")
    p.add_argument("--push-hf", action="store_true")
    p.add_argument("--no-pretrain-anchor", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _save_push(
    model: SeedV0Model,
    out_root: Path,
    tag: str,
    stage: str,
    step: int,
    tokens_seen: int,
    notes: str,
    extra: dict[str, Any],
    repo_id: str,
    push_hf: bool,
    aux_src_dir: Path | None = None,
) -> None:
    dst = out_root / tag
    model.save_safetensors_dir(
        dst, tag=tag, stage=stage, tokens_seen=tokens_seen, step=step, notes=notes, extra=extra
    )
    if aux_src_dir is not None:
        for fname in (
            "jepa_head.safetensors",
            "jepa_head_config.json",
            "vision_jepa.safetensors",
            "vision_jepa_config.json",
            "mtp.safetensors",
            "mtp_config.json",
        ):
            src_f = aux_src_dir / fname
            if src_f.exists():
                shutil.copy2(src_f, dst / fname)
    if push_hf:
        oid = upload_checkpoint_tag(
            dst, tag=tag, repo_id=repo_id, commit_message=f"Push private RLVR {tag}: {notes}"
        )
        print(f"  >>> Pushed private HF {repo_id}/checkpoints/{tag} @ {oid[:10]}", flush=True)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading seed checkpoint {args.seed_tag} from {args.hf_repo}...", flush=True)
    ckpt_dir, tok_dir = download_seed_bundle(repo_id=args.hf_repo, tag=args.seed_tag)
    tok = Model1Tokenizer64K(tok_dir)
    model, meta = SeedV0Model.load_safetensors_dir(ckpt_dir, device=dev)
    if dev.type == "cuda":
        model = model.to(torch.bfloat16)
    base_tokens = int(meta.get("tokens_seen", 0))

    # Warm-start loop_adapters[2] from trained loop_adapters[1] so R=3 is active & exact from Step 1
    if model.is_looped and len(model.loop_adapters) >= 3 and model.trained_loop_passes < 3:
        with torch.no_grad():
            model.loop_adapters[2].load_state_dict(model.loop_adapters[1].state_dict())
        model._max_trained_loops = 3

    print("Loading Science MCQ (ARC + SciQ) & OSAILABS pretrain anchor/guard shards...", flush=True)
    sci_train, sci_test = load_hf_science_mcq_tasks(use_hf=True)
    if args.no_pretrain_anchor:
        pt_anchor, pt_eval = {}, {}
    else:
        pt_anchor, pt_eval = load_pretrain_anchor_and_eval(tok)

    ood_suite = build_fixed_ood_suite(sci_test, per_family=40)
    history: dict[str, Any] = {"seed_tag": args.seed_tag, "rounds": {}}

    # Baseline Audit (R=2 and R=3 + Held-out 4-Domain Pretrain Loss)
    ev0_r2 = evaluate_base_ood(model, tok, ood_suite, n_loops=2)
    ev0_r3 = evaluate_base_ood(model, tok, ood_suite, n_loops=3)
    guard0 = eval_pretrain_guard(model, pt_eval, n_loops=3)
    _print_ood(f"BASELINE {args.seed_tag} R=2", ev0_r2)
    _print_ood(f"BASELINE {args.seed_tag} R=3", ev0_r3, guard0)
    history["rounds"]["baseline"] = {"ood_r2": ev0_r2, "ood_r3": ev0_r3, "pretrain_guard": guard0}

    # Round 1: Targeted Math + Arithmetic + Algebra + Variable Logic (Difficulty-RP)
    r1_fams = ["math_arith_s1", "math_arith_s2", "math_algebra", "logic_bind"]
    r1_bw = {"math_arith_s1": 0.30, "math_arith_s2": 0.25, "math_algebra": 0.25, "logic_bind": 0.20}
    r1_tr = run_base_grpo_round(
        model,
        tok,
        r1_fams,
        r1_bw,
        sci_train,
        pt_anchor,
        round_name="R1-Math-BaseRL",
        steps=args.r1_steps,
        prompts_per_step=args.prompts_per_step,
        group_size=args.group_size,
        loop_choices=(2, 3),
        lr_muon=1.5e-4,
        lr_adam=6.0e-5,
        kl_coef=0.04,
        anchor_kl_coef=0.08,
        rp_gamma=args.rp_gamma,
        rp_decay=args.rp_decay,
        rl_scope=args.rl_scope,
        use_normuon=args.normuon,
        seed=args.seed + 101,
    )
    ev1_r3 = evaluate_base_ood(model, tok, ood_suite, n_loops=3)
    guard1 = eval_pretrain_guard(model, pt_eval, n_loops=3)
    _print_ood("ROUND 1 — Targeted Math RLVR (R=3)", ev1_r3, guard1)
    base_tokens += int(r1_tr["total_gen_tokens"])
    history["rounds"]["r1_math"] = {"train": r1_tr, "ood_r3": ev1_r3, "pretrain_guard": guard1}
    _save_push(
        model,
        out_root,
        f"{args.tag_prefix}-r1-math",
        "base_rlvr_r1_math",
        args.r1_steps,
        base_tokens,
        f"Base Math RLVR (RP+CoreGates) | overall={ev1_r3['overall_exact_pct']}% math={ev1_r3['math_exact_pct']}%",
        history["rounds"]["r1_math"],
        args.hf_repo,
        args.push_hf,
        aux_src_dir=ckpt_dir,
    )

    # Round 2: Multi-Domain Targeted RLVR across ALL 8 Verifiable Domains (Difficulty-RP)
    r2_fams = [
        "math_arith_s1",
        "math_arith_s2",
        "math_algebra",
        "code_func_s1",
        "code_func_s2",
        "logic_bind",
        "counterfactual",
        "science_mcq",
    ]
    r2_bw = {
        "math_arith_s1": 0.10,
        "math_arith_s2": 0.14,
        "math_algebra": 0.14,
        "code_func_s1": 0.12,
        "code_func_s2": 0.14,
        "logic_bind": 0.12,
        "counterfactual": 0.10,
        "science_mcq": 0.14,
    }
    r2_tr = run_base_grpo_round(
        model,
        tok,
        r2_fams,
        r2_bw,
        sci_train,
        pt_anchor,
        round_name="R2-MultiDomain-BaseRL",
        steps=args.r2_steps,
        prompts_per_step=args.prompts_per_step,
        group_size=args.group_size,
        loop_choices=(2, 3),
        lr_muon=1.2e-4,
        lr_adam=5.0e-5,
        kl_coef=0.04,
        anchor_kl_coef=0.08,
        rp_gamma=args.rp_gamma,
        rp_decay=args.rp_decay,
        rl_scope=args.rl_scope,
        use_normuon=args.normuon,
        seed=args.seed + 202,
    )
    ev2_r3 = evaluate_base_ood(model, tok, ood_suite, n_loops=3)
    guard2 = eval_pretrain_guard(model, pt_eval, n_loops=3)
    _print_ood("ROUND 2 — Multi-Domain RLVR (R=3)", ev2_r3, guard2)
    base_tokens += int(r2_tr["total_gen_tokens"])
    history["rounds"]["r2_multi"] = {"train": r2_tr, "ood_r3": ev2_r3, "pretrain_guard": guard2}
    _save_push(
        model,
        out_root,
        f"{args.tag_prefix}-r2-multi",
        "base_rlvr_r2_multi",
        args.r2_steps,
        base_tokens,
        f"Base Multi-Domain RLVR | overall={ev2_r3['overall_exact_pct']}% math={ev2_r3['math_exact_pct']}% code={ev2_r3['code_exact_pct']}%",
        history["rounds"]["r2_multi"],
        args.hf_repo,
        args.push_hf,
        aux_src_dir=ckpt_dir,
    )

    # Round 3: Hard-Frontier + Deep Recursive Loop (R=3) RLVR + R=1..4 Loop Sweep Audit
    r3_fams = ["math_arith_s2", "math_algebra", "code_func_s2", "logic_bind", "counterfactual", "science_mcq"]
    r3_bw = {
        "math_arith_s2": 0.22,
        "math_algebra": 0.22,
        "code_func_s2": 0.18,
        "logic_bind": 0.14,
        "counterfactual": 0.10,
        "science_mcq": 0.14,
    }
    model.cfg.n_loops = 3
    r3_tr = run_base_grpo_round(
        model,
        tok,
        r3_fams,
        r3_bw,
        sci_train,
        pt_anchor,
        round_name="R3-HardFrontier-R3",
        steps=args.r3_steps,
        prompts_per_step=args.prompts_per_step,
        group_size=args.group_size,
        loop_choices=(3,),
        lr_muon=8.0e-5,
        lr_adam=3.5e-5,
        kl_coef=0.05,
        anchor_kl_coef=0.10,
        rp_gamma=args.rp_gamma,
        rp_decay=args.rp_decay,
        rl_scope=args.rl_scope,
        use_normuon=args.normuon,
        seed=args.seed + 303,
    )
    sweep_r = {f"R{r}": evaluate_base_ood(model, tok, ood_suite, n_loops=r) for r in (1, 2, 3, 4)}
    guard3 = eval_pretrain_guard(model, pt_eval, n_loops=3)
    for rk, rv in sweep_r.items():
        _print_ood(f"ROUND 3 FINAL ({rk})", rv, guard3 if rk == "R3" else None)

    base_tokens += int(r3_tr["total_gen_tokens"])
    history["rounds"]["r3_deep"] = {
        "train": r3_tr,
        "ood_sweep": sweep_r,
        "pretrain_guard": guard3,
    }
    _save_push(
        model,
        out_root,
        f"{args.tag_prefix}-r3-deep",
        "base_rlvr_r3_deep",
        args.r3_steps,
        base_tokens,
        f"Base Deep-R3 RLVR | R3 overall={sweep_r['R3']['overall_exact_pct']}% math={sweep_r['R3']['math_exact_pct']}% code={sweep_r['R3']['code_exact_pct']}%",
        history["rounds"]["r3_deep"],
        args.hf_repo,
        args.push_hf,
        aux_src_dir=ckpt_dir,
    )

    hist_path = out_root / "base_rl_history.json"
    hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"\nDONE! Saved complete Base-RLVR history to {hist_path}", flush=True)


if __name__ == "__main__":
    main()
