"""Deterministic 5-Family Multi-Step Reasoning Benchmark for Zero-CoT Latent Recurrence.

Every instance supplies:
  - `prompt_nocot`: Pure problem prompt ending cleanly with ` Answer:` (ZERO CoT tokens).
  - `step_answers`: Exact intermediate single-token answer strings `[s_1, s_2, ..., s_K]`
    representing the ground-truth state after reasoning step `r = 1..K` (so Core pass `r`
    can be directly aligned 1-to-1 with CoT step `r`!).
  - `cot_trace`: Full explicit Chain-of-Thought completion for `Z0_explicit_cot` and Teacher
    distillation (`Z3_nocot_distill_prelude`), ending in ` Answer: <s_K>`.

Five strictly serial, non-shortcuttable families:
  1. `mod_chain`  : Sequential modular arithmetic program (`add`, `sub`, `mul` mod `p`)
  2. `var_track`  : 3-register stateful variable updates (`a, b, c` mod 17), query final register
  3. `graph_hop`  : Pure Markovian K-hop directed graph pointer chasing (100% shift-invariant!)
  4. `sym_chain`  : Non-abelian dihedral group `D4` (square symmetries `0..7`) composition chain
  5. `fsm_trace`  : In-context 4-state Finite Automaton execution given an explicit transition table
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

FAMILIES: tuple[str, ...] = (
    "mod_chain",
    "var_track",
    "graph_hop",
    "sym_chain",
    "fsm_trace",
)

# Exact D4 group Cayley action on states 0..7 (4 rotations x 2 reflections)
_D4_OPS: dict[str, tuple[int, ...]] = {
    "R90": (1, 2, 3, 0, 7, 4, 5, 6),
    "R180": (2, 3, 0, 1, 6, 7, 4, 5),
    "R270": (3, 0, 1, 2, 5, 6, 7, 4),
    "FH": (4, 7, 6, 5, 0, 3, 2, 1),
    "FV": (6, 5, 4, 7, 2, 1, 0, 3),
    "FD": (5, 4, 7, 6, 1, 0, 3, 2),
}
_D4_OP_NAMES: tuple[str, ...] = tuple(_D4_OPS.keys())

_MOD_PRIMES: tuple[int, ...] = (7, 8, 9, 10)
_NODE_LABELS: tuple[str, ...] = tuple(str(i) for i in range(10))
_STATE_LABELS: tuple[str, ...] = ("0", "1", "2", "3")
_SYM_ALPHABET: tuple[str, ...] = ("A", "B", "C")


@dataclass(frozen=True)
class MultiStepExample:
    ex_id: str
    family: str
    n_steps: int
    prompt_nocot: str
    prompt_cot: str
    step_answers: tuple[str, ...]  # len == n_steps; every item is a clean single-token digit string
    final_answer: str
    cot_steps: tuple[str, ...]  # exact per-step trace strings for Teacher step-alignment
    cot_completion: str  # explicit step-by-step trace ending in ` Answer=<final_answer>`


def _gen_mod_chain(rng: random.Random, k: int, ex_id: str) -> MultiStepExample:
    p = rng.choice(_MOD_PRIMES)
    x = rng.randrange(0, p)
    op_descs: list[str] = []
    cot_steps: list[str] = []
    answers: list[str] = []
    cur = x
    for step_i in range(1, k + 1):
        op = rng.choice(("add", "sub", "mul"))
        if op == "add":
            v = rng.randrange(1, p)
            nxt = (cur + v) % p
            op_descs.append(f"Step {step_i}: add {v}.")
            cot_steps.append(f"Step {step_i}: ({cur}+{v})%{p}={nxt}.")
        elif op == "sub":
            v = rng.randrange(1, p)
            nxt = (cur - v) % p
            op_descs.append(f"Step {step_i}: subtract {v}.")
            cot_steps.append(f"Step {step_i}: ({cur}-{v})%{p}={nxt}.")
        else:
            v = rng.randrange(2, min(9, p - 1))
            nxt = (cur * v) % p
            op_descs.append(f"Step {step_i}: multiply by {v}.")
            cot_steps.append(f"Step {step_i}: ({cur}*{v})%{p}={nxt}.")
        cur = nxt
        answers.append(str(cur))
    base_prompt = f"[ModChain mod {p}] Start x={x}. " + " ".join(op_descs)
    prompt = base_prompt + " Answer="
    prompt_cot = base_prompt + " Think:"
    cot = " " + " ".join(cot_steps) + f" Answer={answers[-1]}"
    return MultiStepExample(
        ex_id=ex_id,
        family="mod_chain",
        n_steps=k,
        prompt_nocot=prompt,
        prompt_cot=prompt_cot,
        step_answers=tuple(answers),
        final_answer=answers[-1],
        cot_steps=tuple(cot_steps),
        cot_completion=cot,
    )


def _gen_var_track(rng: random.Random, k: int, ex_id: str) -> MultiStepExample:
    p = 10
    regs = {"a": rng.randrange(0, p), "b": rng.randrange(0, p), "c": rng.randrange(0, p)}
    init_str = f"a={regs['a']}, b={regs['b']}, c={regs['c']}"
    reg_names = ("a", "b", "c")
    op_descs: list[str] = []
    cot_steps: list[str] = []
    answers: list[str] = []
    last_dst = "a"
    for step_i in range(1, k + 1):
        # Ensure each step touches a register and chains dependencies strongly
        dst = rng.choice(reg_names)
        src = rng.choice([r for r in reg_names if r != dst])
        sign = rng.choice(("+", "-"))
        nxt = (regs[dst] + regs[src]) % p if sign == "+" else (regs[dst] - regs[src]) % p
        old_v = regs[dst]
        regs[dst] = nxt
        last_dst = dst
        op_descs.append(f"Step {step_i}: {dst}={dst}{sign}{src}.")
        cot_steps.append(f"Step {step_i}: {dst}=({old_v}{sign}{regs[src]})%{p}={nxt}.")
        answers.append(str(nxt))
    # Query the final updated register so every intermediate step's updated value aligns 1-to-1
    query_reg = last_dst
    base_prompt = f"[VarTrack mod {p}] Init {init_str}. " + " ".join(op_descs) + f" Value of {query_reg}"
    prompt = base_prompt + " Answer="
    prompt_cot = base_prompt + " Think:"
    cot = " " + " ".join(cot_steps) + f" Answer={answers[-1]}"
    return MultiStepExample(
        ex_id=ex_id,
        family="var_track",
        n_steps=k,
        prompt_nocot=prompt,
        prompt_cot=prompt_cot,
        step_answers=tuple(answers),
        final_answer=answers[-1],
        cot_steps=tuple(cot_steps),
        cot_completion=cot,
    )


def _gen_graph_hop(rng: random.Random, k: int, ex_id: str) -> MultiStepExample:
    # Build a random functional directed graph (permutation / cycle-rich) over 10 single-digit nodes
    n_nodes = 10
    nodes = list(_NODE_LABELS[:n_nodes])
    targets = list(nodes)
    rng.shuffle(targets)
    # Avoid self-loops so every hop moves nontrivially
    for i in range(n_nodes):
        if targets[i] == nodes[i]:
            j = (i + 1) % n_nodes
            targets[i], targets[j] = targets[j], targets[i]
    edge_map = dict(zip(nodes, targets, strict=True))
    edge_pairs = list(edge_map.items())
    rng.shuffle(edge_pairs)
    edges_str = ", ".join(f"{u}->{v}" for u, v in edge_pairs)

    start = rng.choice(nodes)
    cur = start
    answers: list[str] = []
    cot_steps: list[str] = []
    for step_i in range(1, k + 1):
        nxt = edge_map[cur]
        cot_steps.append(f"Hop {step_i}: {cur}->{nxt}.")
        cur = nxt
        answers.append(cur)

    base_prompt = f"[GraphHop] Edges: {edges_str}. Start={start}. Hops={k}."
    prompt = base_prompt + " Answer="
    prompt_cot = base_prompt + " Think:"
    cot = " " + " ".join(cot_steps) + f" Answer={answers[-1]}"
    return MultiStepExample(
        ex_id=ex_id,
        family="graph_hop",
        n_steps=k,
        prompt_nocot=prompt,
        prompt_cot=prompt_cot,
        step_answers=tuple(answers),
        final_answer=answers[-1],
        cot_steps=tuple(cot_steps),
        cot_completion=cot,
    )


def _gen_sym_chain(rng: random.Random, k: int, ex_id: str) -> MultiStepExample:
    cur = rng.randrange(0, 8)
    start = cur
    op_descs: list[str] = []
    cot_steps: list[str] = []
    answers: list[str] = []
    for step_i in range(1, k + 1):
        op = rng.choice(_D4_OP_NAMES)
        nxt = _D4_OPS[op][cur]
        op_descs.append(f"Step {step_i}: {op}.")
        cot_steps.append(f"Step {step_i}: {op}({cur})={nxt}.")
        cur = nxt
        answers.append(str(cur))
    base_prompt = f"[SymD4] Start={start}. " + " ".join(op_descs)
    prompt = base_prompt + " Answer="
    prompt_cot = base_prompt + " Think:"
    cot = " " + " ".join(cot_steps) + f" Answer={answers[-1]}"
    return MultiStepExample(
        ex_id=ex_id,
        family="sym_chain",
        n_steps=k,
        prompt_nocot=prompt,
        prompt_cot=prompt_cot,
        step_answers=tuple(answers),
        final_answer=answers[-1],
        cot_steps=tuple(cot_steps),
        cot_completion=cot,
    )


def _gen_fsm_trace(rng: random.Random, k: int, ex_id: str) -> MultiStepExample:
    # Random 4-state x 3-symbol in-context transition table
    table: dict[tuple[str, str], str] = {}
    rules: list[str] = []
    for st in _STATE_LABELS:
        for sym in _SYM_ALPHABET:
            nxt = rng.choice(_STATE_LABELS)
            table[(st, sym)] = nxt
            rules.append(f"{st}+{sym}->{nxt}")
    cur = rng.choice(_STATE_LABELS)
    start = cur
    inputs = [rng.choice(_SYM_ALPHABET) for _ in range(k)]
    op_descs: list[str] = []
    cot_steps: list[str] = []
    answers: list[str] = []
    for step_i, sym in enumerate(inputs, start=1):
        nxt = table[(cur, sym)]
        op_descs.append(f"Step {step_i}: {sym}.")
        cot_steps.append(f"Step {step_i}: {cur}+{sym}->{nxt}.")
        cur = nxt
        answers.append(cur)
    base_prompt = f"[FSM] Rules: {', '.join(rules)}. Start={start}. " + " ".join(op_descs)
    prompt = base_prompt + " Answer="
    prompt_cot = base_prompt + " Think:"
    cot = " " + " ".join(cot_steps) + f" Answer={answers[-1]}"
    return MultiStepExample(
        ex_id=ex_id,
        family="fsm_trace",
        n_steps=k,
        prompt_nocot=prompt,
        prompt_cot=prompt_cot,
        step_answers=tuple(answers),
        final_answer=answers[-1],
        cot_steps=tuple(cot_steps),
        cot_completion=cot,
    )


_GEN_MAP = {
    "mod_chain": _gen_mod_chain,
    "var_track": _gen_var_track,
    "graph_hop": _gen_graph_hop,
    "sym_chain": _gen_sym_chain,
    "fsm_trace": _gen_fsm_trace,
}


def sample_example(family: str, n_steps: int, rng: random.Random, *, split_tag: str, idx: int) -> MultiStepExample:
    gen = _GEN_MAP[family]
    ex_id = f"{split_tag}_{family}_k{n_steps}_{idx}"
    return gen(rng, n_steps, ex_id)


def prompt_hash(ex: MultiStepExample) -> str:
    return hashlib.blake2b(ex.prompt_nocot.encode("utf-8"), digest_size=8).hexdigest()


def build_eval_suite(
    *,
    ks: tuple[int, ...],
    per_family_per_k: int = 24,
    seed: int = 20261223,
    split_tag: str = "eval",
    exclude_hashes: set[str] | None = None,
) -> list[MultiStepExample]:
    """Build deterministic, deduplicated, strictly disjoint evaluation set across all 5 families & depths `ks`."""
    rng = random.Random(seed)
    seen = set(exclude_hashes or ())
    out: list[MultiStepExample] = []
    idx = 0
    for k in ks:
        for fam in FAMILIES:
            got = 0
            while got < per_family_per_k:
                ex = sample_example(fam, k, rng, split_tag=split_tag, idx=idx)
                idx += 1
                h = prompt_hash(ex)
                if h in seen:
                    continue
                seen.add(h)
                out.append(ex)
                got += 1
    return out
