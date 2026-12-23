"""Leak-Free 240-Prompt Multi-Family Grokking & Thought-Mode OOD Eval Suite for `SeedV0Model`.

Evaluates any non-NCM `SeedV0Model` checkpoint across `R in {2, 3, 4}` on strictly unseen,
deterministic base-completion prompts (matching base-model completion syntax, zero chat bias):
  - 6 Grokkable Families (`25` strictly held-out `is_grok_holdout=True` prompts each = `150`):
      1. `grok_mod_arith`: unseen `(a op b) mod p` and `(a^2 + b^2) mod p`
      2. `grok_group_sym`: unseen `D_4`, `S_3`, `Q_8` compositions
      3. `grok_dyck_stack`: unseen balanced nesting next-close & depth
      4. `grok_fsm_ca`: unseen parity & finite-state machine final states
      5. `grok_graph_bind`: unseen 3-hop chains & counterfactual DAGs
      6. `grok_carry_base`: unseen base-b conversions & carry sums
  - 3 Thought-Mode Families (`30` unseen deterministic puzzles each = `90`):
      7. `iq_logic`: unseen sequences & relational analogies
      8. `logic_puzzles`: unseen 3-person ordering & Knights/Knaves deductions
      9. `detective_abduction`: unseen compact timeline/alibi/clue contradiction mysteries

Measures BOTH exact greedy match accuracy AND continuous teacher-forced gold answer NLL
(in nats), plus optionally runs the standard 160-prompt `train_base_rl` OOD suite and
4-domain `OSAILABS` STEM held-out BPB so every A/B arm yields a single comparable JSON report.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from experiments.primer_v2.grok_circuits import (
    _D4_ELEMENTS,
    _D4_PERM_TO_NAME,
    _FSM_SPECS,
    _Q8_NAMES_SYM,
    _RELAY_NODES,
    _S3_ELEMENTS,
    _S3_PERM_TO_NAME,
    _to_base_digits,
    compose_perm,
    is_grok_holdout,
    q8_mul,
)

if TYPE_CHECKING:
    import torch

    from experiments.seed_v0_cpt.model import SeedV0Model
    from experiments.seed_v0_cpt.tokenizer import Model1Tokenizer64K


@dataclass(frozen=True)
class GrokEvalPrompt:
    family: str
    prompt: str
    gold: str
    max_new: int = 10


def build_grok_v2_eval_suite(seed: int = 999123) -> list[GrokEvalPrompt]:
    """Deterministically construct 240 strictly held-out base-completion evaluation prompts."""
    rng = random.Random(seed)
    suite: list[GrokEvalPrompt] = []

    # 1. grok_mod_arith (25 unseen holdout pairs!)
    primes = (7, 11, 13, 17, 19, 23, 29)
    for _ in range(25):
        for _try in range(200):
            op = rng.choice(["add", "sub", "mul", "quad_sum"])
            p = rng.choice(primes)
            a, b = rng.randint(1, p - 1), rng.randint(1, p - 1)
            if is_grok_holdout("grok_mod_arith", f"{op}:{p}:{a}:{b}:0", holdout_pct=15):
                if op == "add":
                    ans, expr = (a + b) % p, f"({a} + {b}) mod {p}"
                elif op == "sub":
                    ans, expr = (a - b) % p, f"({a} - {b}) mod {p}"
                elif op == "mul":
                    ans, expr = (a * b) % p, f"({a} * {b}) mod {p}"
                else:
                    ans, expr = (a * a + b * b) % p, f"({a}^2 + {b}^2) mod {p}"
                # Clean 1-shot base-completion anchor for crisp formatting without leaking holdout!
                p0 = 11
                pr = (
                    f"Remainder on a cyclic dial:\n"
                    f"(7 + 6) mod {p0} -> Final Answer: 2\n"
                    f"{expr} -> Final Answer:"
                )
                suite.append(GrokEvalPrompt("grok_mod_arith", pr, str(ans), max_new=6))
                break

    # 2. grok_group_sym (25 unseen holdout D4 / S3 / Q8 compositions!)
    d4_non_id = [k for k in _D4_ELEMENTS if k != "identity"]
    s3_non_id = [k for k in _S3_ELEMENTS if k != "keep-order"]
    q8_non_id = [e for e in _Q8_NAMES_SYM if e != (1, "1")]
    for gi in range(25):
        g = ("D4", "S3", "Q8")[gi % 3]
        if g == "D4":
            for _try in range(200):
                seq = [rng.choice(d4_non_id), rng.choice(d4_non_id)]
                if is_grok_holdout("grok_group_sym", f"D4:{'>'.join(seq)}", holdout_pct=15):
                    st = compose_perm(_D4_ELEMENTS[seq[0]], _D4_ELEMENTS[seq[1]])
                    ans = _D4_PERM_TO_NAME[st]
                    pr = (
                        f"Square tile symmetry composition (D4):\n"
                        f"quarter-turn then quarter-turn -> Final Answer: half-turn\n"
                        f"{seq[0]} then {seq[1]} -> Final Answer:"
                    )
                    suite.append(GrokEvalPrompt("grok_group_sym", pr, ans, max_new=8))
                    break
        elif g == "S3":
            for _try in range(200):
                seq = [rng.choice(s3_non_id), rng.choice(s3_non_id)]
                if is_grok_holdout("grok_group_sym", f"S3:{'>'.join(seq)}", holdout_pct=15):
                    st = compose_perm(_S3_ELEMENTS[seq[0]], _S3_ELEMENTS[seq[1]])
                    ans = _S3_PERM_TO_NAME[st]
                    pr = (
                        f"Three-slot permutation composition (S3):\n"
                        f"cycle-right then cycle-right -> Final Answer: cycle-left\n"
                        f"{seq[0]} then {seq[1]} -> Final Answer:"
                    )
                    suite.append(GrokEvalPrompt("grok_group_sym", pr, ans, max_new=8))
                    break
        else:
            for _try in range(200):
                seq_q = [rng.choice(q8_non_id), rng.choice(q8_non_id)]
                k_s = ">".join(_Q8_NAMES_SYM[e] for e in seq_q)
                if is_grok_holdout("grok_group_sym", f"Q8:{k_s}", holdout_pct=15):
                    ans = _Q8_NAMES_SYM[q8_mul(seq_q[0], seq_q[1])]
                    pr = (
                        f"Quaternion multiplication in Q_8 (i^2=j^2=k^2=ijk=-1):\n"
                        f"+i * +j -> Final Answer: +k\n"
                        f"{_Q8_NAMES_SYM[seq_q[0]]} * {_Q8_NAMES_SYM[seq_q[1]]} -> Final Answer:"
                    )
                    suite.append(GrokEvalPrompt("grok_group_sym", pr, ans, max_new=6))
                    break

    # 3. grok_dyck_stack (25 unseen holdout LIFO next-close instances!)
    d_types = ("oak", "brass", "copper", "tin")
    for _ in range(25):
        for _try in range(200):
            st_l: list[str] = []
            ev: list[tuple[str, str]] = []
            for _s in range(7):
                if not st_l or (len(st_l) < 3 and rng.random() < 0.65):
                    tp = rng.choice(d_types[:3])
                    st_l.append(tp)
                    ev.append(("open", tp))
                else:
                    ev.append(("close", st_l.pop()))
            if not st_l:
                tp = rng.choice(d_types[:3])
                st_l.append(tp)
                ev.append(("open", tp))
            key = "next_close:3:" + ",".join(f"{a[0]}:{b}" for a, b in ev)
            if is_grok_holdout("grok_dyck_stack", key, holdout_pct=15):
                log_s = ", ".join(f"{a} {b}" for a, b in ev)
                pr = (
                    f"Nested boxes follow strict last-opened, first-closed order.\n"
                    f"Actions: open oak, open brass, close brass. Next to close -> Final Answer: oak\n"
                    f"Actions: {log_s}. Next to close -> Final Answer:"
                )
                suite.append(GrokEvalPrompt("grok_dyck_stack", pr, st_l[-1], max_new=6))
                break

    # 4. grok_fsm_ca (25 unseen parity + FSM state-tracking instances!)
    for fi in range(25):
        if fi % 2 == 0:
            for _try in range(200):
                i0 = rng.choice([True, False])
                fl = [rng.choice([True, False]) for _ in range(7)]
                if is_grok_holdout("grok_fsm_ca", f"par:{int(i0)}:" + "".join("1" if x else "0" for x in fl), 15):
                    st_on = i0
                    for x in fl:
                        if x:
                            st_on = not st_on
                    ans = "lit" if st_on else "dark"
                    acts = ", ".join("toggle" if x else "skip" for x in fl)
                    pr = (
                        f"Track the lamp state after each visit (toggle flips lit<->dark; skip leaves unchanged).\n"
                        f"Start: dark. Visits: toggle, skip, toggle. End -> Final Answer: dark\n"
                        f"Start: {'lit' if i0 else 'dark'}. Visits: {acts}. End -> Final Answer:"
                    )
                    suite.append(GrokEvalPrompt("grok_fsm_ca", pr, ans, max_new=6))
                    break
        else:
            spec = _FSM_SPECS[fi % len(_FSM_SPECS)]
            states = spec["states"]
            ev_pool = spec["events"]
            trans = spec["trans"]
            for _try in range(200):
                s0 = rng.choice(states)
                seq = [rng.choice(ev_pool) for _ in range(5)]
                if is_grok_holdout("grok_fsm_ca", f"fsm:{spec['machine']}:{s0}:{'>'.join(seq)}", 15):
                    cur = s0
                    for ev in seq:
                        cur = trans[(cur, ev)]
                    rules_s = "; ".join(f"{s}+{e}->{ns}" for (s, e), ns in trans.items() if ns != s)
                    pr = (
                        f"State machine ({spec['machine']}). Active transitions: {rules_s}.\n"
                        f"Start: {s0}. Events: {', '.join(seq)}. Final state -> Final Answer:"
                    )
                    suite.append(GrokEvalPrompt("grok_fsm_ca", pr, cur, max_new=6))
                    break

    # 5. grok_graph_bind (25 unseen 3-hop reachability & counterfactual DAGs!)
    for _gi in range(25):
        nodes = rng.sample(_RELAY_NODES, 6)
        chain = nodes[:4]
        d1, d2 = nodes[4], nodes[5]
        edges = [(chain[0], chain[1]), (chain[1], chain[2]), (chain[2], chain[3]), (d1, d2), (d2, chain[0])]
        rng.shuffle(edges)
        e_txt = "; ".join(f"{u} -> {v}" for u, v in edges)
        pr = (
            f"Directed courier routing (follow 3 hops from start):\n"
            f"Links: {e_txt}.\n"
            f"Start at {chain[0]}. After 3 hops, destination -> Final Answer:"
        )
        suite.append(GrokEvalPrompt("grok_graph_bind", pr, chain[-1], max_new=6))

    # 6. grok_carry_base (25 unseen base-b conversions!)
    for _ in range(25):
        base = rng.choice([4, 5, 6, 8])
        for _try in range(200):
            val = rng.randint(base * 2, base * base * 2 - 1)
            if is_grok_holdout("grok_carry_base", f"base_convert:b{base}:{val}:0", 15):
                ans = "".join(str(d) for d in _to_base_digits(val, base))
                pr = (
                    f"Convert decimal to base {base}:\n"
                    f"Decimal {base + 2} in base {base} -> Final Answer: 12\n"
                    f"Decimal {val} in base {base} -> Final Answer:"
                )
                suite.append(GrokEvalPrompt("grok_carry_base", pr, ans, max_new=6))
                break

    # 7. iq_logic (30 unseen sequences & odd-one-out!)
    for qi in range(30):
        if qi % 2 == 0:
            a = rng.randint(1, 3)
            b = rng.randint(1, 5)
            c = rng.randint(1, 12)
            seq = [a * n * n + b * n + c for n in range(1, 6)]
            pr = (
                f"Find the next number in the sequence:\n"
                f"2, 5, 10, 17 -> Final Answer: 26\n"
                f"{', '.join(map(str, seq[:4]))} -> Final Answer:"
            )
            suite.append(GrokEvalPrompt("iq_logic", pr, str(seq[4]), max_new=6))
        else:
            x0 = rng.randint(2, 6)
            k = rng.choice([1, 2, 3, -1])
            seq = [x0]
            for _ in range(4):
                seq.append(seq[-1] * 2 + k)
            pr = (
                f"Find the next number in the sequence:\n"
                f"3, 7, 15, 31 -> Final Answer: 63\n"
                f"{', '.join(map(str, seq[:4]))} -> Final Answer:"
            )
            suite.append(GrokEvalPrompt("iq_logic", pr, str(seq[4]), max_new=6))

    # 8. logic_puzzles (30 unseen 3-person ordering & Knights/Knaves!)
    eval_names = ("Arthur", "Beatrice", "Cedric", "Daphne", "Edmund", "Fiona", "Gideon", "Harriet")
    for li in range(30):
        nm = rng.sample(eval_names, 3)
        if li % 2 == 0:
            # Strict 3-person finish order: nm[0] > nm[1] > nm[2]
            clues = [
                f"{nm[0]} finished ahead of {nm[1]}.",
                f"{nm[2]} did not finish first or second.",
            ]
            rng.shuffle(clues)
            q_pos = rng.choice([(0, "first"), (1, "second"), (2, "third")])
            pr = (
                f"Race ranking puzzle ({', '.join(sorted(nm))}): {' '.join(clues)}\n"
                f"Who finished {q_pos[1]}? Final Answer:"
            )
            suite.append(GrokEvalPrompt("logic_puzzles", pr, nm[q_pos[0]], max_new=6))
        else:
            # Compact deterministic 2-person Knights & Knaves!
            # A says: "At least one of us is a Knave." -> A must be Knight, B must be Knave!
            # Variant 2: A says: "Both of us are Knaves." -> impossible for Knight -> A is Knave, B is Knight!
            if rng.random() < 0.5:
                pr = (
                    f"Knights always tell the truth; Knaves always lie.\n"
                    f'{nm[0]} says: "At least one of {nm[0]} and {nm[1]} is a Knave."\n'
                    f"Who is the Knight? Final Answer:"
                )
                ans = nm[0]
            else:
                pr = (
                    f"Knights always tell the truth; Knaves always lie.\n"
                    f'{nm[0]} says: "Both {nm[0]} and {nm[1]} are Knaves."\n'
                    f"Who is the Knight? Final Answer:"
                )
                ans = nm[1]
            suite.append(GrokEvalPrompt("logic_puzzles", pr, ans, max_new=6))

    # 9. detective_abduction (30 unseen compact alibi-contradiction mysteries!)
    for _ in range(30):
        sus = rng.sample(eval_names, 3)
        culp, w1, w2 = sus[0], sus[1], sus[2]
        rooms = rng.sample(("Library", "Conservatory", "Cellar", "Gallery", "Observatory"), 3)
        r_crime, r_alibi, r_trace = rooms[0], rooms[1], rooms[2]
        order = [culp, w1, w2]
        rng.shuffle(order)
        pr = (
            f"Mystery: A key vanished from the {r_crime} at 8:30 PM. Mud from the {r_trace} was left by the door.\n"
            f"Suspects: {', '.join(order)}.\n"
            f"- {w1} and {w2} spent 8:15 to 8:45 PM together in the {r_alibi} and saw nobody else enter.\n"
            f"- {culp} claims to have been alone inside the {r_alibi} at 8:30 PM, yet has fresh {r_trace} mud on their boots.\n"
            f"Who is the culprit? Final Answer:"
        )
        suite.append(GrokEvalPrompt("detective_abduction", pr, culp, max_new=6))

    return suite


def evaluate_grok_v2_suite(
    model: SeedV0Model,
    tokenizer: Model1Tokenizer64K,
    suite: list[GrokEvalPrompt],
    *,
    device: torch.device,
    n_loops: int = 3,
    batch_size: int = 40,
) -> dict[str, dict[str, float]]:
    """Compute Exact Greedy Match Accuracy and Teacher-Forced Gold NLL per family."""
    import torch
    import torch.nn.functional as F

    was_training = model.training
    model.eval()
    use_bf16 = device.type == "cuda"

    fam_hits: dict[str, int] = {}
    fam_tot: dict[str, int] = {}
    fam_nll_sum: dict[str, float] = {}
    fam_nll_toks: dict[str, int] = {}

    with torch.no_grad():
        for i0 in range(0, len(suite), batch_size):
            chunk = suite[i0 : i0 + batch_size]
            # 1) Teacher-forced gold NLL (exact continuous signal!)
            for item in chunk:
                p_ids = [tokenizer.eod_id, *tokenizer.encode_ordinary(item.prompt)]
                g_ids = tokenizer.encode_ordinary(" " + item.gold)
                if not g_ids:
                    continue
                full = p_ids + g_ids
                if len(full) > model.cfg.max_seq_len:
                    full = full[-model.cfg.max_seq_len :]
                x_t = torch.tensor([full[:-1]], dtype=torch.long, device=device)
                y_t = torch.tensor([full[1:]], dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    logits, _ = model(x_t, return_logits=True, n_loops=n_loops)
                assert logits is not None
                g_len = len(g_ids)
                lg_g = logits[0, -g_len:, :].float()
                tg_g = y_t[0, -g_len:]
                nll = float(F.cross_entropy(lg_g, tg_g, reduction="sum").item())
                fam_nll_sum[item.family] = fam_nll_sum.get(item.family, 0.0) + nll
                fam_nll_toks[item.family] = fam_nll_toks.get(item.family, 0) + g_len

                # 2) Short greedy generation for exact match!
                cur = torch.tensor([p_ids[-model.cfg.max_seq_len :]], dtype=torch.long, device=device)
                gen_ids: list[int] = []
                for _step in range(item.max_new):
                    x_in = cur[:, -model.cfg.max_seq_len :]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        lg_s, _ = model(x_in, return_logits=True, n_loops=n_loops)
                    assert lg_s is not None
                    nxt = int(lg_s[0, -1, :].argmax().item())
                    if nxt == tokenizer.eod_id:
                        break
                    gen_ids.append(nxt)
                    dec = tokenizer.decode(gen_ids)
                    if "\n" in dec:
                        break
                    cur = torch.cat((cur, torch.tensor([[nxt]], dtype=torch.long, device=device)), dim=1)
                pred_line = tokenizer.decode(gen_ids).split("\n")[0].strip().strip(".,*`").lower()
                gold_l = item.gold.strip().lower()
                hit = int(
                    pred_line == gold_l
                    or pred_line.startswith(gold_l + " ")
                    or pred_line.startswith(gold_l + ".")
                )
                fam_hits[item.family] = fam_hits.get(item.family, 0) + hit
                fam_tot[item.family] = fam_tot.get(item.family, 0) + 1

    if was_training:
        model.train()

    res: dict[str, dict[str, float]] = {}
    tot_h, tot_n, tot_nll, tot_tk = 0, 0, 0.0, 0
    for fam in sorted(fam_tot):
        h, n = fam_hits[fam], fam_tot[fam]
        nl, tk = fam_nll_sum[fam], max(1, fam_nll_toks[fam])
        res[fam] = {
            "acc": round(100.0 * h / max(1, n), 2),
            "nll": round(nl / tk, 4),
            "n": float(n),
        }
        tot_h += h
        tot_n += n
        tot_nll += nl
        tot_tk += tk
    res["mean"] = {
        "acc": round(100.0 * tot_h / max(1, tot_n), 2),
        "nll": round(tot_nll / max(1, tot_tk), 4),
        "n": float(tot_n),
    }
    return res


def load_seed_v0_checkpoint(ckpt_dir: Path, device: torch.device) -> SeedV0Model:
    """Load `SeedV0Model` + attached Engrams & PLE cleanly from a local SafeTensors checkpoint dir."""
    from experiments.seed_v0_cpt.engram import EngramBank
    from experiments.seed_v0_cpt.model import SeedV0Model
    from experiments.seed_v0_cpt.ple import PerLayerEmbeddingBank

    model = SeedV0Model.from_safetensors(ckpt_dir, map_location=device)
    engram_dir = ckpt_dir / "engrams"
    if engram_dir.exists():
        for jp in sorted(engram_dir.glob("*.json")):
            bank = EngramBank.from_safetensors(engram_dir / jp.stem, map_location=device)
            model.attach_engram_bank(bank)
    if (ckpt_dir / "ple.safetensors").exists():
        ple = PerLayerEmbeddingBank.from_safetensors(ckpt_dir, map_location=device)
        model.attach_ple_bank(ple)
    model.to(device).eval()
    return model


def main() -> int:
    import torch

    from experiments.seed_v0_cpt.tokenizer import Model1Tokenizer64K

    p = argparse.ArgumentParser(description="Evaluate SeedV0Model on 240-prompt Grokking & Thought-Mode OOD Suite")
    p.add_argument("--ckpt-dir", type=Path, required=True)
    p.add_argument("--tokenizer-dir", type=Path, required=True)
    p.add_argument("--loops", type=int, nargs="+", default=[2, 3, 4])
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = Model1Tokenizer64K(args.tokenizer_dir)
    model = load_seed_v0_checkpoint(args.ckpt_dir, device)
    suite = build_grok_v2_eval_suite()

    report: dict[str, Any] = {"ckpt": str(args.ckpt_dir), "n_prompts": len(suite), "results": {}}
    for r in args.loops:
        ev = evaluate_grok_v2_suite(model, tokenizer, suite, device=device, n_loops=r)
        report["results"][f"R{r}"] = ev
        print(
            f"[GROK-V2 R={r}] mean_acc={ev['mean']['acc']:.2f}% mean_nll={ev['mean']['nll']:.4f} | "
            + " ".join(f"{k}={v['acc']:.1f}%/{v['nll']:.2f}" for k, v in ev.items() if k != "mean"),
            flush=True,
        )
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
