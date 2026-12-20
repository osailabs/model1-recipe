"""Multi-round Targeted RLVR Trainer for OSAI Labs Model 1 (`SeedV0Model`).

Rounds:
  - `eval_only`: Evaluate any private HF checkpoint across the 8-benchmark held-out suite
  - `r0_sft`:    Cold-start multi-domain `<think>...</think>` CoT RFT (prompt-masked Cut CE)
  - `r1_math`:   Targeted Math RLVR (Dr. GRPO + DAPO Clip-Higher + k3 KL + verified RFT anchor)
  - `r2_multi`:  Multi-Domain RLVR (Math + Sandboxed Python Code + Science ARC/SciQ + Logic)
  - `r3_deep`:   Hard-Frontier + Recursive Looped Depth (`R=3`) RLVR + `R=2 vs R=3` / `maj@8` eval
  - `all`:       Full sequential pipeline (`baseline -> r0_sft -> r1_math -> r2_multi -> r3_deep`)

All checkpoints are saved as clean SafeTensors and synced strictly to private Hugging Face
(`OSAILABS/model1-seed-ckpt`, `private=True`).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.seed_v0_cpt.hf_sync import (
    DEFAULT_PRIVATE_CKPT_REPO,
    download_seed_bundle,
    upload_checkpoint_tag,
)
from experiments.seed_v0_cpt.kv_cache import generate_batched_kv, sequence_token_logprobs
from experiments.seed_v0_cpt.model import SeedV0Model
from experiments.seed_v0_cpt.optim import BatchedMuonAdamW
from experiments.seed_v0_cpt.rl_tasks import (
    RLTask,
    build_atomic_math_tasks,
    build_heldout_eval_suite,
    build_programmatic_code_tasks,
    build_programmatic_logic_tasks,
    build_programmatic_math_tasks,
    decode_generated_response,
    encode_prompt_tokens,
    encode_sft_example,
    load_hf_arc,
    load_hf_gsm8k,
    load_hf_math_lighteval,
    load_hf_mbpp,
    load_hf_sciq,
)
from experiments.seed_v0_cpt.tokenizer import Model1Tokenizer64K
from model1.rl.algos import (
    DifficultyRPTracker,
    GRPOHyperparams,
    compute_group_advantages_np,
    dapo_policy_loss_torch,
)
from model1.rl.envs import CompositeVerifier, RewardResult, Trajectory

# ---------------------------------------------------------------------------
# Held-Out Multi-Domain Evaluation (Batched KV-Cache + Parallel Verifiers)
# ---------------------------------------------------------------------------


def _score_batch_parallel(
    verifier: CompositeVerifier,
    tasks: list[RLTask],
    resp_ids_list: list[list[int]],
    resp_texts: list[str],
    *,
    max_workers: int = 16,
) -> list[RewardResult]:
    trajs = [
        Trajectory(
            prompt_token_ids=(),
            response_token_ids=tuple(r_ids),
            metadata=task.verifier_metadata(r_txt),
        )
        for task, r_ids, r_txt in zip(tasks, resp_ids_list, resp_texts, strict=True)
    ]
    has_code = any(t.domain == "code" for t in tasks)
    if has_code and len(trajs) > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            return list(pool.map(verifier.score, trajs))
    return [verifier.score(tr) for tr in trajs]


@torch.no_grad()
def evaluate_suite(
    model: SeedV0Model,
    tok: Model1Tokenizer64K,
    suite: dict[str, list[RLTask]],
    *,
    n_loops: int = 2,
    max_new_tokens: int = 192,
    eval_batch_size: int = 128,
    pass_k: int = 1,
    temperature: float = 0.0,
    show_samples: int = 1,
) -> dict[str, Any]:
    """Evaluate `pass@1` (greedy) or `pass@k` + `maj@k` (sampled) across all held-out benchmarks."""
    t0 = time.perf_counter()
    strict_verifier = CompositeVerifier(strict_eval=True, code_timeout_s=2.5)
    stop_ids = (int(tok.special_tokens["<|im_end|>"]), int(tok.eod_id))

    bench_scores: dict[str, dict[str, Any]] = {}
    domain_passed: dict[str, list[float]] = {"math": [], "code": [], "science": [], "logic": []}
    total_gen_toks = 0

    for name, tasks in suite.items():
        if not tasks:
            continue
        k_samples = max(1, int(pass_k))
        temp = float(temperature) if k_samples > 1 else 0.0
        prompt_ids_base = [encode_prompt_tokens(tok, t.prompt) for t in tasks]

        # Expand prompts k times if evaluating pass@k / maj@k
        flat_tasks: list[RLTask] = []
        flat_prompts: list[list[int]] = []
        for t, pids in zip(tasks, prompt_ids_base, strict=True):
            for _ in range(k_samples):
                flat_tasks.append(t)
                flat_prompts.append(pids)

        all_resp_ids: list[list[int]] = []
        all_resp_texts: list[str] = []
        for s in range(0, len(flat_prompts), eval_batch_size):
            batch_p = flat_prompts[s : s + eval_batch_size]
            gen = generate_batched_kv(
                model,
                batch_p,
                max_new_tokens=max_new_tokens,
                temperature=temp,
                top_p=0.95,
                stop_token_ids=stop_ids,
                n_loops=n_loops,
            )
            total_gen_toks += gen.total_generated_tokens
            all_resp_ids.extend(gen.response_ids)
            all_resp_texts.extend(decode_generated_response(tok, r) for r in gen.response_ids)

        results = _score_batch_parallel(strict_verifier, flat_tasks, all_resp_ids, all_resp_texts)

        # Aggregate per task: pass@1 (first sample), pass@k (any sample), maj@k (majority vote)
        pass1_list: list[float] = []
        passk_list: list[float] = []
        majk_list: list[float] = []
        fmt_ok_list: list[float] = []
        samples_preview: list[dict[str, str]] = []

        for ti, task in enumerate(tasks):
            sl = results[ti * k_samples : (ti + 1) * k_samples]
            txts = all_resp_texts[ti * k_samples : (ti + 1) * k_samples]
            p1 = 1.0 if sl[0].passed else 0.0
            pk = 1.0 if any(r.passed for r in sl) else 0.0
            pass1_list.append(p1)
            passk_list.append(pk)
            fmt_ok_list.append(1.0 if sl[0].diagnostics.get("format_ok", False) else 0.0)

            # Majority vote over extracted predictions (for math / science / logic)
            if k_samples > 1 and task.domain != "code":
                votes = [
                    str(r.diagnostics.get("pred"))
                    for r in sl
                    if r.diagnostics.get("pred") is not None
                ]
                if votes:
                    winner = Counter(votes).most_common(1)[0][0]
                    # Check if any sample with winning pred passed
                    maj_ok = any(
                        r.passed and str(r.diagnostics.get("pred")) == winner for r in sl
                    )
                    majk_list.append(1.0 if maj_ok else 0.0)
                else:
                    majk_list.append(0.0)
            else:
                majk_list.append(p1)

            if len(samples_preview) < show_samples:
                samples_preview.append(
                    {
                        "task_id": task.task_id,
                        "passed": str(sl[0].passed),
                        "gold": task.answer[:80],
                        "pred": str(sl[0].diagnostics.get("pred", ""))[:80],
                        "gen": txts[0][:240].replace("\n", "\\n"),
                    }
                )

        acc1 = round(100.0 * sum(pass1_list) / len(pass1_list), 2)
        acck = round(100.0 * sum(passk_list) / len(passk_list), 2)
        majk = round(100.0 * sum(majk_list) / len(majk_list), 2)
        fmt_pct = round(100.0 * sum(fmt_ok_list) / len(fmt_ok_list), 1)
        dom = tasks[0].domain
        domain_passed.setdefault(dom, []).extend(pass1_list)

        bench_scores[name] = {
            "n": len(tasks),
            "domain": dom,
            "pass1_pct": acc1,
            "passk_pct": acck,
            "majk_pct": majk,
            "fmt_pct": fmt_pct,
            "samples": samples_preview,
        }

    domain_summary = {
        f"{d}_pass1_pct": round(100.0 * sum(vals) / max(1, len(vals)), 2)
        for d, vals in domain_passed.items()
        if vals
    }
    all_vals = [v for vals in domain_passed.values() for v in vals]
    overall = round(100.0 * sum(all_vals) / max(1, len(all_vals)), 2)
    dt = time.perf_counter() - t0
    return {
        "n_loops": n_loops,
        "pass_k": pass_k,
        "overall_pass1_pct": overall,
        **domain_summary,
        "eval_sec": round(dt, 1),
        "gen_tok_s": round(total_gen_toks / max(1e-3, dt), 1),
        "benchmarks": bench_scores,
    }


def _print_eval_summary(label: str, metrics: dict[str, Any]) -> None:
    print(
        f"\n=== EVAL [{label}] (R={metrics['n_loops']}, k={metrics['pass_k']}, "
        f"{metrics['eval_sec']}s, {metrics['gen_tok_s']:.0f} gen tok/s) ===",
        flush=True,
    )
    print(
        f"  OVERALL pass@1: {metrics['overall_pass1_pct']:5.2f}% | "
        f"Math: {metrics.get('math_pass1_pct', 0.0):5.2f}% | "
        f"Code: {metrics.get('code_pass1_pct', 0.0):5.2f}% | "
        f"Science: {metrics.get('science_pass1_pct', 0.0):5.2f}% | "
        f"Logic: {metrics.get('logic_pass1_pct', 0.0):5.2f}%",
        flush=True,
    )
    for bname, b in metrics["benchmarks"].items():
        extra = (
            f" | maj@{metrics['pass_k']}={b['majk_pct']:5.2f}% | pass@{metrics['pass_k']}={b['passk_pct']:5.2f}%"
            if metrics["pass_k"] > 1
            else ""
        )
        print(
            f"    {bname:20s} ({b['n']:3d}): pass@1={b['pass1_pct']:5.2f}%{extra} | fmt={b['fmt_pct']:4.1f}%",
            flush=True,
        )
        for sp in b.get("samples", []):
            print(
                f"      sample [{sp['task_id']}] ok={sp['passed']} gold={sp['gold']!r} pred={sp['pred']!r} :: {sp['gen'][:160]}",
                flush=True,
            )


# ---------------------------------------------------------------------------
# Optimizer Helper (Polar Express Muon + Cautious WD)
# ---------------------------------------------------------------------------


def configure_rl_trainable_scope(model: SeedV0Model, scope: str = "core_gates") -> dict[str, int]:
    """Freeze static lookup tables during RLVR (`core_gates` focuses 100% on Core + Gates).

    Scopes:
      - `core_gates`: freezes static `engram_banks.*.table.weight` and raw 64k `tok_emb_rings` /
        `lm_head_rings`; trains Looped Core, Attention, QuatGP MoE, Loop Adapters, Engram Site
        Gates, and `128<->256` vocab bridges.
      - `all_no_engram_tables`: trains everything except static `engram_banks.*.table.weight`.
      - `all`: trains all parameters (used for Round 0 Cold-Start SFT so special tokens adapt).
    """
    n_train = 0
    n_frozen = 0
    for nm, p in model.named_parameters():
        is_engram_table = (
            nm.startswith("engram_banks.") or nm.startswith("ple_bank.")
        ) and nm.endswith(".table.weight")
        is_raw_vocab = nm.startswith("tok_emb_rings.") or nm.startswith("lm_head_rings.")
        if scope == "core_gates":
            req = not (is_engram_table or is_raw_vocab)
        elif scope == "all_no_engram_tables":
            req = not is_engram_table
        elif scope == "all":
            req = True
        else:
            raise ValueError(f"Unknown rl_scope={scope!r}")
        p.requires_grad_(req)
        if req:
            n_train += p.numel()
        else:
            n_frozen += p.numel()
    return {"trainable_params": n_train, "frozen_params": n_frozen}


def _build_rl_optimizer(
    model: SeedV0Model,
    *,
    lr_muon: float,
    lr_adam: float,
    weight_decay: float = 0.02,
) -> BatchedMuonAdamW:
    return BatchedMuonAdamW(
        model,
        lr_muon=lr_muon,
        lr_adamw=lr_adam,
        weight_decay=weight_decay,
        gate_mult=2.0,
        engram_lr_mult=1.5,
        ortho_mode="polar_express",
        cautious_wd=True,
    )


def _set_lr_scale(opt: BatchedMuonAdamW, base_lrs: list[float], scale: float) -> None:
    for pg, blr in zip(opt.param_groups, base_lrs, strict=True):
        pg["lr"] = blr * scale


# ---------------------------------------------------------------------------
# Round 0: Cold-Start Multi-Domain Reasoning Format & CoT RFT
# ---------------------------------------------------------------------------


def build_train_pools(*, use_hf: bool = True) -> dict[str, list[RLTask]]:
    """Build strictly separated training task pools across all 4 verifiable domains."""
    pools: dict[str, list[RLTask]] = {
        "math_atomic": build_atomic_math_tasks(6000, seed=100_000),
        "math_prog_easy": build_programmatic_math_tasks(6000, seed=100_001, difficulty=1),
        "math_prog_hard": build_programmatic_math_tasks(6000, seed=100_002, difficulty=2),
        "logic_prog": build_programmatic_logic_tasks(4000, seed=100_003, difficulty=2),
        "logic_hard": build_programmatic_logic_tasks(2000, seed=100_004, difficulty=3),
        "code_synth": build_programmatic_code_tasks(2400, seed=100_005, split="train"),
    }
    if use_hf:
        pools["gsm8k_train"] = load_hf_gsm8k("train", seed=100_006)
        pools["math_comp_train"] = load_hf_math_lighteval(
            "train", levels=("Level 1", "Level 2", "Level 3"), seed=100_007
        )
        pools["mbpp_train"] = load_hf_mbpp("train", seed=100_008) + load_hf_mbpp(
            "validation", seed=100_009
        )
        pools["arc_train"] = load_hf_arc("ARC-Easy", "train", seed=100_010) + load_hf_arc(
            "ARC-Challenge", "train", seed=100_011
        )
        pools["sciq_train"] = load_hf_sciq("train", limit=5000, seed=100_012)
    return pools


def run_r0_sft(
    model: SeedV0Model,
    tok: Model1Tokenizer64K,
    pools: dict[str, list[RLTask]],
    *,
    steps: int = 500,
    batch_size: int = 64,
    seq_len: int = 448,
    n_loops: int = 2,
    lr_muon: float = 4.0e-4,
    lr_adam: float = 1.5e-4,
    seed: int = 42,
) -> dict[str, float]:
    """Cold-start CoT RFT so `SeedV0Model` emits clean `<think>...</think>\\n#### <ans><|im_end|>`."""
    rng = random.Random(seed)
    dev = next(model.parameters()).device

    # Pre-tokenize all SFT examples per pool (filtering anything > seq_len)
    weighted_pools: list[tuple[str, float, list[tuple[list[int], int]]]] = []
    weights = [
        ("math_prog_easy", 0.20),
        ("math_prog_hard", 0.16),
        ("gsm8k_train", 0.16),
        ("math_comp_train", 0.05),
        ("code_synth", 0.10),
        ("mbpp_train", 0.06),
        ("arc_train", 0.07),
        ("sciq_train", 0.08),
        ("logic_prog", 0.08),
        ("logic_hard", 0.04),
    ]
    for name, w in weights:
        tasks = pools.get(name, [])
        if not tasks:
            continue
        enc_list: list[tuple[list[int], int]] = []
        for t in tasks:
            ids, p_len = encode_sft_example(tok, t)
            if len(ids) <= seq_len and len(ids) > p_len + 2:
                enc_list.append((ids, p_len))
        if enc_list:
            weighted_pools.append((name, w, enc_list))

    w_sum = sum(w for _, w, _ in weighted_pools)
    cdf: list[float] = []
    acc = 0.0
    for _, w, _ in weighted_pools:
        acc += w / w_sum
        cdf.append(acc)

    print(
        f"\n>>> Starting Round 0 Cold-Start CoT RFT ({steps} steps, bs={batch_size}, "
        f"T={seq_len}, R={n_loops}, pools={[(n, len(e)) for n, _, e in weighted_pools]})",
        flush=True,
    )

    opt = _build_rl_optimizer(model, lr_muon=lr_muon, lr_adam=lr_adam, weight_decay=0.02)
    base_lrs = [float(pg["lr"]) for pg in opt.param_groups]
    model.train()

    pad_id = int(tok.pad_id)
    t0 = time.perf_counter()
    losses: list[float] = []
    tot_resp_toks = 0

    for step in range(1, steps + 1):
        # Warmup 40 steps + cosine decay to 10%
        if step <= 40:
            lr_sc = step / 40.0
        else:
            prog = (step - 40) / max(1, steps - 40)
            lr_sc = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))
        _set_lr_scale(opt, base_lrs, lr_sc)

        batch_ids: list[tuple[list[int], int]] = []
        for _ in range(batch_size):
            u = rng.random()
            pi = 0
            while pi < len(cdf) - 1 and u > cdf[pi]:
                pi += 1
            pool_items = weighted_pools[pi][2]
            batch_ids.append(pool_items[rng.randrange(len(pool_items))])

        max_len = min(seq_len, max(len(ids) for ids, _ in batch_ids))
        # Align length up to multiple of 16 for Tensor Core efficiency
        max_len = min(seq_len, ((max_len + 15) // 16) * 16)
        x_np = np.full((batch_size, max_len), pad_id, dtype=np.int64)
        y_np = np.full((batch_size, max_len), -100, dtype=np.int64)
        for bi, (ids, p_len) in enumerate(batch_ids):
            n_tok = min(len(ids), max_len)
            x_np[bi, :n_tok] = ids[:n_tok]
            # Next-token prediction target shifted by 1; mask all prompt tokens
            for pos in range(max(0, p_len - 1), n_tok - 1):
                y_np[bi, pos] = ids[pos + 1]
                tot_resp_toks += 1

        x_t = torch.from_numpy(x_np).to(dev, non_blocking=True)
        y_t = torch.from_numpy(y_np).to(dev, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        _, loss = model(x_t, y_t, return_logits=False, n_loops=n_loops, ignore_index=-100)
        assert loss is not None
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.update_moe_load_balance_(gamma=5e-3)

        lval = float(loss.item())
        losses.append(lval)
        if step == 1 or step % 50 == 0 or step == steps:
            dt = time.perf_counter() - t0
            mean_l = sum(losses[-50:]) / len(losses[-50:])
            print(
                f"  [R0-SFT step {step:4d}/{steps}] loss={mean_l:.4f} | lr_sc={lr_sc:.3f} | "
                f"resp_tok={tot_resp_toks / 1e6:.2f}M | {dt:.1f}s",
                flush=True,
            )

    return {
        "steps": float(steps),
        "final_loss": round(sum(losses[-25:]) / max(1, len(losses[-25:])), 4),
        "resp_tokens": float(tot_resp_toks),
        "wall_sec": round(time.perf_counter() - t0, 1),
    }


# ---------------------------------------------------------------------------
# Rounds 1-3: Online Targeted RLVR (Dr. GRPO + DAPO Clip-Higher + k3 KL + RFT)
# ---------------------------------------------------------------------------


def _sample_prompt_batch(
    rng: random.Random,
    pools: dict[str, list[RLTask]],
    pool_weights: list[tuple[str, float]],
    num_prompts: int,
) -> tuple[list[RLTask], list[str]]:
    active = [(n, w, pools[n]) for n, w in pool_weights if pools.get(n)]
    w_tot = sum(w for _, w, _ in active)
    cdf: list[float] = []
    acc = 0.0
    for _, w, _ in active:
        acc += w / w_tot
        cdf.append(acc)
    out_tasks: list[RLTask] = []
    out_names: list[str] = []
    for _ in range(num_prompts):
        u = rng.random()
        pi = 0
        while pi < len(cdf) - 1 and u > cdf[pi]:
            pi += 1
        name, _, bucket = active[pi]
        out_tasks.append(bucket[rng.randrange(len(bucket))])
        out_names.append(name)
    return out_tasks, out_names


def run_grpo_round(
    model: SeedV0Model,
    tok: Model1Tokenizer64K,
    pools: dict[str, list[RLTask]],
    pool_weights: list[tuple[str, float]],
    *,
    round_name: str,
    steps: int = 120,
    prompts_per_step: int = 24,
    group_size: int = 8,
    max_new_tokens: int = 192,
    n_loops: int = 2,
    temperature: float = 0.85,
    ppo_epochs: int = 2,
    minibatch_size: int = 32,
    lr_muon: float = 8.0e-5,
    lr_adam: float = 3.0e-5,
    kl_coef: float = 0.02,
    rft_coef: float = 0.12,
    rl_scope: str = "core_gates",
    use_rp_weighting: bool = True,
    rp_gamma: float = 2.0,
    rp_decay: float = 0.95,
    seed: int = 123,
) -> dict[str, Any]:
    """Run one online targeted RLVR round with Batched KV-Cache + Difficulty-RP Dr. GRPO + DAPO."""
    rng = random.Random(seed)
    dev = next(model.parameters()).device
    stop_ids = (int(tok.special_tokens["<|im_end|>"]), int(tok.eod_id))
    pad_id = int(tok.pad_id)

    scope_info = configure_rl_trainable_scope(model, rl_scope)

    # Frozen reference policy for Schulman k3 KL penalty (~90 MB in BF16)
    ref_model = copy.deepcopy(model).to(dev).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    verifier = CompositeVerifier(strict_eval=False, code_timeout_s=2.0)
    hp = GRPOHyperparams(
        algo="dr_grpo",
        clip_eps_low=0.20,
        clip_eps_high=0.28,
        kl_coef=kl_coef,
        min_reward_span=0.40,
        adv_clip=4.0,
    )

    active_pool_names = [n for n, _ in pool_weights if pools.get(n)]
    base_weight_map = {n: w for n, w in pool_weights if pools.get(n)}
    rp_tracker = DifficultyRPTracker(
        active_pool_names,
        gamma=rp_gamma,
        decay=rp_decay,
        competency_focus=True,
        min_diff_weight=0.05,
    )

    # Warm-probe empirical pass rates p_i on 16 tasks per active pool so Step 1 has real d_i^gamma
    if use_rp_weighting and active_pool_names:
        probe_tasks: list[RLTask] = []
        probe_names: list[str] = []
        for pname in active_pool_names:
            bucket = pools[pname]
            for _ in range(min(16, len(bucket))):
                probe_tasks.append(bucket[rng.randrange(len(bucket))])
                probe_names.append(pname)
        probe_prompts = [encode_prompt_tokens(tok, t.prompt) for t in probe_tasks]
        p_gen = generate_batched_kv(
            model,
            probe_prompts,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            stop_token_ids=stop_ids,
            n_loops=n_loops,
        )
        p_texts = [decode_generated_response(tok, r) for r in p_gen.response_ids]
        p_res = _score_batch_parallel(verifier, probe_tasks, p_gen.response_ids, p_texts)
        by_pool_att: dict[str, int] = {n: 0 for n in active_pool_names}
        by_pool_suc: dict[str, int] = {n: 0 for n in active_pool_names}
        for pn, res in zip(probe_names, p_res, strict=True):
            by_pool_att[pn] += 1
            if res.passed:
                by_pool_suc[pn] += 1
        for pn in active_pool_names:
            rp_tracker.update_eval(pn, by_pool_att[pn], by_pool_suc[pn])

    opt = _build_rl_optimizer(model, lr_muon=lr_muon, lr_adam=lr_adam, weight_decay=0.01)
    base_lrs = [float(pg["lr"]) for pg in opt.param_groups]

    print(
        f"\n>>> Starting {round_name} ({steps} steps, P={prompts_per_step} x G={group_size} = "
        f"{prompts_per_step * group_size} rollouts/step, R={n_loops}, scope={rl_scope} "
        f"({scope_info['trainable_params'] / 1e6:.2f}M train), rp_weight={use_rp_weighting} "
        f"(gamma={rp_gamma}, decay={rp_decay}), kl={kl_coef}, rft={rft_coef})",
        flush=True,
    )
    if use_rp_weighting:
        snap0 = {
            k: f"p={v['p']:.2f}/w={v['diff_w']:.2f}/prob={v['sample_prob']:.2f}"
            for k, v in rp_tracker.snapshot(base_weights=base_weight_map).items()
        }
        print(f"  [RP Init] {snap0}", flush=True)

    t0 = time.perf_counter()
    hist_reward: list[float] = []
    hist_pass: list[float] = []
    hist_active: list[float] = []
    hist_kl: list[float] = []
    hist_ent: list[float] = []
    total_rollouts = 0
    total_gen_tokens = 0
    skipped_steps = 0

    for step in range(1, steps + 1):
        # Smooth warmup (10 steps) + cosine decay to 25%
        if step <= 10:
            lr_sc = step / 10.0
        else:
            prog = (step - 10) / max(1, steps - 10)
            lr_sc = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog))
        _set_lr_scale(opt, base_lrs, lr_sc)

        # 1. Sample prompts (Difficulty-RP dynamic probabilities when enabled) & generate G rollouts
        if use_rp_weighting:
            dyn_probs = rp_tracker.domain_sampling_probs(base_weights=base_weight_map)
            cur_weights = [(n, dyn_probs[n]) for n in active_pool_names]
        else:
            cur_weights = pool_weights
        tasks, task_pool_names = _sample_prompt_batch(rng, pools, cur_weights, prompts_per_step)
        prompt_ids_base = [encode_prompt_tokens(tok, t.prompt) for t in tasks]

        flat_tasks: list[RLTask] = []
        flat_prompts: list[list[int]] = []
        for t, pids in zip(tasks, prompt_ids_base, strict=True):
            for _ in range(group_size):
                flat_tasks.append(t)
                flat_prompts.append(pids)

        gen = generate_batched_kv(
            model,
            flat_prompts,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=0.95,
            stop_token_ids=stop_ids,
            n_loops=n_loops,
        )
        total_rollouts += len(flat_tasks)
        total_gen_tokens += gen.total_generated_tokens

        resp_texts = [decode_generated_response(tok, r) for r in gen.response_ids]

        # 2. Verify all rollouts (parallel subprocess pool when Python code is present)
        results = _score_batch_parallel(verifier, flat_tasks, gen.response_ids, resp_texts)
        rewards_np = np.array([r.reward for r in results], dtype=np.float32).reshape(
            prompts_per_step, group_size
        )
        passed_np = np.array([1.0 if r.passed else 0.0 for r in results], dtype=np.float32)

        # Compute unbiased Dr. GRPO advantages, then apply post-normalization Difficulty-RP scaling
        adv_np, active_groups = compute_group_advantages_np(
            rewards_np,
            algo=hp.algo,
            adv_clip=hp.adv_clip,
            min_reward_span=hp.min_reward_span,
        )
        if use_rp_weighting:
            adv_np = rp_tracker.weight_advantages_np(adv_np, task_pool_names)
            # Update online empirical difficulty p_i and cumulative RP headroom per pool
            pool_att: dict[str, int] = {}
            pool_suc: dict[str, int] = {}
            for gi, pname in enumerate(task_pool_names):
                g_res = results[gi * group_size : (gi + 1) * group_size]
                pool_att[pname] = pool_att.get(pname, 0) + len(g_res)
                pool_suc[pname] = pool_suc.get(pname, 0) + sum(1 for r in g_res if r.passed)
                best_r = max(r.reward for r in g_res)
                if best_r > 0.0:
                    rp_tracker.record_rp(pname, best_r)
            for pname, n_a in pool_att.items():
                rp_tracker.update_ema(pname, n_a, pool_suc[pname], window_cap=240)
        active_frac = float(active_groups.mean())
        mean_r = float(rewards_np.mean())
        pass_rate = float(passed_np.mean())
        hist_reward.append(mean_r)
        hist_pass.append(pass_rate)
        hist_active.append(active_frac)

        # Dynamic zero-variance filtering: keep only trajectories from active frontier groups
        keep_indices = [
            gi * group_size + k
            for gi in range(prompts_per_step)
            if active_groups[gi]
            for k in range(group_size)
            if len(gen.response_ids[gi * group_size + k]) > 0
        ]
        if len(keep_indices) < 4:
            skipped_steps += 1
            if step % 10 == 0 or step == steps:
                print(
                    f"  [{round_name} step {step:3d}/{steps}] (skip low-var) "
                    f"reward={mean_r:.3f} pass={pass_rate * 100:5.1f}% active_grp={active_frac * 100:4.1f}%",
                    flush=True,
                )
            continue

        # 3. Assemble padded [N_keep, T_max] sequences for exact old/ref/new logprob computation
        seqs: list[list[int]] = []
        p_lens: list[int] = []
        adv_list: list[float] = []
        rft_flag: list[float] = []
        flat_adv = adv_np.reshape(-1)
        for idx in keep_indices:
            pids = flat_prompts[idx]
            rids = gen.response_ids[idx]
            seqs.append(pids + rids)
            p_lens.append(len(pids))
            adv_list.append(float(flat_adv[idx]))
            # Online verified self-distillation weight on genuinely correct positive-adv rollouts
            rft_flag.append(1.0 if (results[idx].passed and flat_adv[idx] > 0.0) else 0.0)

        n_keep = len(seqs)
        max_seq = min(512, max(len(s) for s in seqs))
        t_len = max_seq - 1  # shifted next-token sequence length
        inp_np = np.full((n_keep, t_len), pad_id, dtype=np.int64)
        tgt_np = np.full((n_keep, t_len), 0, dtype=np.int64)
        msk_np = np.zeros((n_keep, t_len), dtype=np.float32)

        for bi, (seq, pl) in enumerate(zip(seqs, p_lens, strict=True)):
            L = min(len(seq), max_seq)
            if L <= 1:
                continue
            inp_np[bi, : L - 1] = seq[: L - 1]
            tgt_np[bi, : L - 1] = seq[1:L]
            start_r = max(0, pl - 1)
            if start_r < L - 1:
                msk_np[bi, start_r : L - 1] = 1.0

        inp_t = torch.from_numpy(inp_np).to(dev, non_blocking=True)
        tgt_t = torch.from_numpy(tgt_np).to(dev, non_blocking=True)
        msk_t = torch.from_numpy(msk_np).to(dev, non_blocking=True)
        adv_t = torch.tensor(adv_list, device=dev, dtype=torch.float32)
        rft_t = torch.tensor(rft_flag, device=dev, dtype=torch.float32)

        # Compute exact old policy & ref policy logprobs in eval/deterministic mode
        model.eval()
        with torch.no_grad():
            old_lp_chunks: list[torch.Tensor] = []
            ref_lp_chunks: list[torch.Tensor] = []
            for s in range(0, n_keep, minibatch_size):
                e = min(n_keep, s + minibatch_size)
                lp_o, _ = sequence_token_logprobs(
                    model, inp_t[s:e], tgt_t[s:e], msk_t[s:e], n_loops=n_loops
                )
                lp_r, _ = sequence_token_logprobs(
                    ref_model, inp_t[s:e], tgt_t[s:e], msk_t[s:e], n_loops=n_loops
                )
                old_lp_chunks.append(lp_o)
                ref_lp_chunks.append(lp_r)
            logp_old_all = torch.cat(old_lp_chunks, dim=0)
            logp_ref_all = torch.cat(ref_lp_chunks, dim=0)

        # 4. Mini-batched Dr. GRPO + DAPO Clip-Higher + k3 KL + Verified RFT policy update
        model.train()
        step_kl = 0.0
        step_ent = 0.0
        step_clip = 0.0
        n_mb = 0
        for _ep in range(ppo_epochs):
            perm = torch.randperm(n_keep, device=dev)
            opt.zero_grad(set_to_none=True)
            n_chunks = max(1, (n_keep + minibatch_size - 1) // minibatch_size)
            for s in range(0, n_keep, minibatch_size):
                mb = perm[s : s + minibatch_size]
                logp_new, ent = sequence_token_logprobs(
                    model,
                    inp_t[mb],
                    tgt_t[mb],
                    msk_t[mb],
                    n_loops=n_loops,
                    disable_engram_dropout=True,
                )
                loss_pg, m = dapo_policy_loss_torch(
                    logp_new,
                    logp_old_all[mb],
                    adv_t[mb],
                    msk_t[mb],
                    logp_ref=logp_ref_all[mb],
                    hp=hp,
                    max_response_len=max_new_tokens,
                )
                # Verified self-distillation NLL anchor on genuinely solved rollouts
                loss_tot = loss_pg
                if rft_coef > 0.0:
                    rft_mask = msk_t[mb] * rft_t[mb].unsqueeze(-1)
                    rft_denom = rft_mask.sum()
                    if float(rft_denom.item()) > 0.0:
                        loss_rft = -(logp_new * rft_mask).sum() / rft_denom.clamp_min(1.0)
                        loss_tot = loss_tot + rft_coef * loss_rft

                (loss_tot / float(n_chunks)).backward()
                step_kl += m["kl_loss"]
                step_ent += float(ent.item())
                step_clip += m["clip_frac"]
                n_mb += 1

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            model.update_moe_load_balance_(gamma=2e-3)

        mean_kl = step_kl / max(1, n_mb)
        mean_ent = step_ent / max(1, n_mb)
        mean_clip = step_clip / max(1, n_mb)
        hist_kl.append(mean_kl)
        hist_ent.append(mean_ent)

        if step == 1 or step % 10 == 0 or step == steps:
            dt = time.perf_counter() - t0
            r_win = sum(hist_reward[-10:]) / len(hist_reward[-10:])
            p_win = 100.0 * sum(hist_pass[-10:]) / len(hist_pass[-10:])
            a_win = 100.0 * sum(hist_active[-10:]) / len(hist_active[-10:])
            mean_len = total_gen_tokens / max(1, total_rollouts)
            print(
                f"  [{round_name} step {step:3d}/{steps}] rew={r_win:.3f} pass={p_win:5.1f}% "
                f"act_grp={a_win:4.1f}% kl={mean_kl:.4f} ent={mean_ent:.3f} clip={mean_clip:.3f} "
                f"len={mean_len:.0f} | {total_gen_tokens / max(1e-3, dt):.0f} gen tok/s | {dt / 60:.1f}m",
                flush=True,
            )
            if use_rp_weighting and (step % 20 == 0 or step == steps):
                snap = {
                    k: f"p={v['p']:.2f}/w={v['diff_w']:.2f}/rp={v['total_rp']:.1f}"
                    for k, v in rp_tracker.snapshot(base_weights=base_weight_map).items()
                }
                print(f"    [RP step {step:3d}] {snap}", flush=True)

    # Restore full requires_grad cleanly for downstream saving/rounds
    configure_rl_trainable_scope(model, "all")
    del ref_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "round": round_name,
        "steps": steps,
        "n_loops": n_loops,
        "rl_scope": rl_scope,
        "use_rp_weighting": use_rp_weighting,
        "rp_snapshot": rp_tracker.snapshot(base_weights=base_weight_map) if use_rp_weighting else {},
        "total_rollouts": total_rollouts,
        "total_gen_tokens": total_gen_tokens,
        "skipped_steps": skipped_steps,
        "start_pass_pct": round(100.0 * sum(hist_pass[:10]) / max(1, len(hist_pass[:10])), 2),
        "end_pass_pct": round(100.0 * sum(hist_pass[-10:]) / max(1, len(hist_pass[-10:])), 2),
        "end_reward": round(sum(hist_reward[-10:]) / max(1, len(hist_reward[-10:])), 4),
        "end_kl": round(sum(hist_kl[-10:]) / max(1, len(hist_kl[-10:])), 4),
        "end_entropy": round(sum(hist_ent[-10:]) / max(1, len(hist_ent[-10:])), 4),
        "wall_sec": round(time.perf_counter() - t0, 1),
    }


def _save_and_push_round(
    model: SeedV0Model,
    *,
    out_root: Path,
    tag: str,
    stage: str,
    step: int,
    tokens_seen: int,
    notes: str,
    extra: dict[str, Any],
    repo_id: str,
    push_hf: bool,
) -> Path:
    save_dir = out_root / tag
    model.save_safetensors_dir(
        save_dir,
        tag=tag,
        stage=stage,
        tokens_seen=tokens_seen,
        step=step,
        notes=notes,
        extra=extra,
    )
    if push_hf:
        oid = upload_checkpoint_tag(
            save_dir,
            tag=tag,
            repo_id=repo_id,
            commit_message=f"Push private RLVR checkpoint checkpoints/{tag} ({notes})",
            allow_public=False,
        )
        print(f"  >>> Pushed private HF {repo_id}/checkpoints/{tag} @ {oid[:10]}", flush=True)
    return save_dir


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-round targeted RLVR for OSAI Labs Model 1")
    p.add_argument(
        "--round",
        type=str,
        default="all",
        choices=["eval_only", "r0_sft", "r1_math", "r2_multi", "r3_deep", "rl_only", "all"],
    )
    p.add_argument("--seed-tag", type=str, default="seed-v0-base")
    p.add_argument("--hf-repo", type=str, default=DEFAULT_PRIVATE_CKPT_REPO)
    p.add_argument("--out-dir", type=str, default="/content/osai_rl")
    p.add_argument("--push-hf", action="store_true")
    p.add_argument("--no-hf-datasets", action="store_true")
    p.add_argument(
        "--rl-scope",
        type=str,
        default="core_gates",
        choices=["core_gates", "all_no_engram_tables", "all"],
    )
    p.add_argument("--no-rp-weighting", action="store_true")
    p.add_argument("--rp-gamma", type=float, default=2.0)
    p.add_argument("--rp-decay", type=float, default=0.95)

    # Round budgets
    p.add_argument("--sft-steps", type=int, default=1800)
    p.add_argument("--sft-batch-size", type=int, default=64)
    p.add_argument("--r1-steps", type=int, default=140)
    p.add_argument("--r2-steps", type=int, default=140)
    p.add_argument("--r3-steps", type=int, default=80)
    p.add_argument("--prompts-per-step", type=int, default=20)
    p.add_argument("--group-size", type=int, default=12)
    p.add_argument("--max-new-tokens", type=int, default=192)
    p.add_argument("--eval-pass-k", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_hf_ds = not args.no_hf_datasets

    print(f"Downloading seed checkpoint {args.seed_tag} from {args.hf_repo}...", flush=True)
    ckpt_dir, tok_dir = download_seed_bundle(repo_id=args.hf_repo, tag=args.seed_tag)
    tok = Model1Tokenizer64K(tok_dir)
    model, meta = SeedV0Model.load_safetensors_dir(ckpt_dir, device=device)
    if device.type == "cuda":
        model = model.to(torch.bfloat16)

    base_tokens = int(meta.get("tokens_seen", 0))
    print(
        f"Loaded {args.seed_tag}: params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M, "
        f"engrams={len(model.engram_banks)}, device={device}",
        flush=True,
    )

    print("Loading deterministic held-out multi-domain benchmark suite...", flush=True)
    eval_suite = build_heldout_eval_suite(use_hf=use_hf_ds)
    history: dict[str, Any] = {"seed_tag": args.seed_tag, "rounds": {}}

    # Always run clean baseline eval first
    base_eval = evaluate_suite(model, tok, eval_suite, n_loops=2, max_new_tokens=args.max_new_tokens)
    _print_eval_summary(f"BASELINE ({args.seed_tag})", base_eval)
    history["rounds"]["baseline"] = {"eval_r2": base_eval}

    if args.round == "eval_only":
        (out_root / "rl_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        return

    print("Loading strictly separated multi-domain training pools...", flush=True)
    pools = build_train_pools(use_hf=use_hf_ds)
    print(
        "  Train pool sizes:",
        {k: len(v) for k, v in pools.items()},
        flush=True,
    )

    # Round 0: Cold-Start Reasoning Format & Multi-Domain CoT RFT
    if args.round in ("r0_sft", "all"):
        r0_stats = run_r0_sft(
            model,
            tok,
            pools,
            steps=args.sft_steps,
            batch_size=args.sft_batch_size,
            n_loops=2,
            seed=args.seed,
        )
        r0_eval = evaluate_suite(model, tok, eval_suite, n_loops=2, max_new_tokens=args.max_new_tokens)
        _print_eval_summary("ROUND 0 — Cold-Start CoT RFT", r0_eval)
        base_tokens += int(r0_stats["resp_tokens"])
        history["rounds"]["r0_sft"] = {"train": r0_stats, "eval_r2": r0_eval}
        _save_and_push_round(
            model,
            out_root=out_root,
            tag="seed-v0-rl-r0-sft",
            stage="rlvr_r0_cold_start_sft",
            step=args.sft_steps,
            tokens_seen=base_tokens,
            notes=f"Cold-start CoT RFT | overall={r0_eval['overall_pass1_pct']}% math={r0_eval.get('math_pass1_pct')}%",
            extra=history["rounds"]["r0_sft"],
            repo_id=args.hf_repo,
            push_hf=args.push_hf,
        )

    # Round 1: Targeted Math & Logic RLVR (Difficulty-RP + Correctness-Gated Dr. GRPO + DAPO)
    if args.round in ("r1_math", "rl_only", "all"):
        math_weights = [
            ("math_atomic", 0.30),
            ("math_prog_easy", 0.25),
            ("math_prog_hard", 0.15),
            ("gsm8k_train", 0.15),
            ("logic_prog", 0.15),
        ]
        r1_stats = run_grpo_round(
            model,
            tok,
            pools,
            math_weights,
            round_name="R1-Math-RLVR",
            steps=args.r1_steps,
            prompts_per_step=args.prompts_per_step,
            group_size=args.group_size,
            max_new_tokens=args.max_new_tokens,
            n_loops=2,
            lr_muon=1.0e-4,
            lr_adam=4.0e-5,
            kl_coef=0.015,
            rft_coef=0.05,
            rl_scope=args.rl_scope,
            use_rp_weighting=not args.no_rp_weighting,
            rp_gamma=args.rp_gamma,
            rp_decay=args.rp_decay,
            seed=args.seed + 101,
        )
        r1_eval = evaluate_suite(model, tok, eval_suite, n_loops=2, max_new_tokens=args.max_new_tokens)
        _print_eval_summary("ROUND 1 — Targeted Math RLVR", r1_eval)
        base_tokens += int(r1_stats["total_gen_tokens"])
        history["rounds"]["r1_math"] = {"train": r1_stats, "eval_r2": r1_eval}
        _save_and_push_round(
            model,
            out_root=out_root,
            tag="seed-v0-rl-r1-math",
            stage="rlvr_r1_math",
            step=args.r1_steps,
            tokens_seen=base_tokens,
            notes=f"Targeted Math RLVR (RP+CoreGates) | overall={r1_eval['overall_pass1_pct']}% math={r1_eval.get('math_pass1_pct')}%",
            extra=history["rounds"]["r1_math"],
            repo_id=args.hf_repo,
            push_hf=args.push_hf,
        )

    # Round 2: Multi-Domain Targeted RLVR (Math + Sandboxed Code + Science + Logic)
    if args.round in ("r2_multi", "rl_only", "all"):
        multi_weights = [
            ("math_atomic", 0.08),
            ("math_prog_easy", 0.10),
            ("math_prog_hard", 0.10),
            ("gsm8k_train", 0.12),
            ("code_synth", 0.14),
            ("mbpp_train", 0.11),
            ("arc_train", 0.12),
            ("sciq_train", 0.13),
            ("logic_prog", 0.06),
            ("logic_hard", 0.04),
        ]
        r2_stats = run_grpo_round(
            model,
            tok,
            pools,
            multi_weights,
            round_name="R2-MultiDomain-RLVR",
            steps=args.r2_steps,
            prompts_per_step=args.prompts_per_step,
            group_size=args.group_size,
            max_new_tokens=args.max_new_tokens,
            n_loops=2,
            lr_muon=8.0e-5,
            lr_adam=3.0e-5,
            kl_coef=0.02,
            rft_coef=0.05,
            rl_scope=args.rl_scope,
            use_rp_weighting=not args.no_rp_weighting,
            rp_gamma=args.rp_gamma,
            rp_decay=args.rp_decay,
            seed=args.seed + 202,
        )
        r2_eval = evaluate_suite(model, tok, eval_suite, n_loops=2, max_new_tokens=args.max_new_tokens)
        _print_eval_summary("ROUND 2 — Multi-Domain RLVR", r2_eval)
        base_tokens += int(r2_stats["total_gen_tokens"])
        history["rounds"]["r2_multi"] = {"train": r2_stats, "eval_r2": r2_eval}
        _save_and_push_round(
            model,
            out_root=out_root,
            tag="seed-v0-rl-r2-multi",
            stage="rlvr_r2_multidomain",
            step=args.r2_steps,
            tokens_seen=base_tokens,
            notes=(
                f"Multi-Domain RLVR (RP+CoreGates) | overall={r2_eval['overall_pass1_pct']}% "
                f"math={r2_eval.get('math_pass1_pct')}% code={r2_eval.get('code_pass1_pct')}% "
                f"sci={r2_eval.get('science_pass1_pct')}% logic={r2_eval.get('logic_pass1_pct')}%"
            ),
            extra=history["rounds"]["r2_multi"],
            repo_id=args.hf_repo,
            push_hf=args.push_hf,
        )

    # Round 3: Hard-Frontier + Recursive Looped Core Depth (R=3) RLVR + Test-Time Scaling Eval
    if args.round in ("r3_deep", "rl_only", "all"):
        hard_weights = [
            ("math_prog_hard", 0.15),
            ("gsm8k_train", 0.25),
            ("math_comp_train", 0.15),
            ("mbpp_train", 0.15),
            ("arc_train", 0.15),
            ("logic_hard", 0.15),
        ]
        # Warm-start loop adapter 2 from trained adapter 1 and register 3 trained passes
        # so rollout eval mode and GRPO train mode use identical R=3 loop routing from Step 1.
        if model.is_looped and len(model.loop_adapters) >= 3 and model.trained_loop_passes < 3:
            with torch.no_grad():
                model.loop_adapters[2].load_state_dict(model.loop_adapters[1].state_dict())
            model._max_trained_loops = 3
        model.cfg.n_loops = 3
        r3_stats = run_grpo_round(
            model,
            tok,
            pools,
            hard_weights,
            round_name="R3-DeepLoopR3-RLVR",
            steps=args.r3_steps,
            prompts_per_step=args.prompts_per_step,
            group_size=args.group_size,
            max_new_tokens=min(224, args.max_new_tokens + 32),
            n_loops=3,
            lr_muon=4.5e-5,
            lr_adam=2.0e-5,
            kl_coef=0.03,
            rft_coef=0.10,
            rl_scope=args.rl_scope,
            use_rp_weighting=not args.no_rp_weighting,
            rp_gamma=args.rp_gamma,
            rp_decay=args.rp_decay,
            seed=args.seed + 303,
        )
        r3_eval_r2 = evaluate_suite(
            model, tok, eval_suite, n_loops=2, max_new_tokens=min(224, args.max_new_tokens + 32)
        )
        _print_eval_summary("ROUND 3 — Deep RLVR (Eval R=2)", r3_eval_r2)
        r3_eval_r3 = evaluate_suite(
            model, tok, eval_suite, n_loops=3, max_new_tokens=min(224, args.max_new_tokens + 32)
        )
        _print_eval_summary("ROUND 3 — Deep RLVR (Eval R=3)", r3_eval_r3)
        r3_eval_tts = evaluate_suite(
            model,
            tok,
            eval_suite,
            n_loops=3,
            max_new_tokens=min(224, args.max_new_tokens + 32),
            pass_k=args.eval_pass_k,
            temperature=0.7,
            show_samples=0,
        )
        _print_eval_summary(f"ROUND 3 — Test-Time Scaling (R=3, maj@{args.eval_pass_k})", r3_eval_tts)

        base_tokens += int(r3_stats["total_gen_tokens"])
        history["rounds"]["r3_deep"] = {
            "train": r3_stats,
            "eval_r2": r3_eval_r2,
            "eval_r3": r3_eval_r3,
            "eval_tts": r3_eval_tts,
        }
        _save_and_push_round(
            model,
            out_root=out_root,
            tag="seed-v0-rl-r3-deep",
            stage="rlvr_r3_deep_loop",
            step=args.r3_steps,
            tokens_seen=base_tokens,
            notes=(
                f"Deep Loop-R3 RLVR | R3 overall={r3_eval_r3['overall_pass1_pct']}% "
                f"math={r3_eval_r3.get('math_pass1_pct')}% code={r3_eval_r3.get('code_pass1_pct')}% "
                f"sci={r3_eval_r3.get('science_pass1_pct')}% logic={r3_eval_r3.get('logic_pass1_pct')}%"
            ),
            extra=history["rounds"]["r3_deep"],
            repo_id=args.hf_repo,
            push_hf=args.push_hf,
        )

    hist_path = out_root / "rl_history.json"
    hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"\nSaved complete RLVR telemetry to {hist_path}", flush=True)


if __name__ == "__main__":
    main()
