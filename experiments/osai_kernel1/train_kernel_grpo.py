"""Phase-3 Multi-Turn Verifiable RL Trainer (`Dr. GRPO + DAPO Clip-Higher`) for OSAI-Kernel-1.

Online multi-turn RLVR loop combining:
  - **8-Channel `KernelGymVerifier`** (compiler IR/PTX spills, 4-regime accuracy + localized
    BOUNDARY/INTERIOR error attribution, input immutability, determinism, split fwd/bwd
    L2-flushed roofline timing).
  - **Curated + Procedural Curriculum:** `KERNEL_TASK_BANK(split='train')` + `KernelFuzzer`
    (`L1 -> L2 -> L3`) strictly disjoint from `val` and `sealed_model1`.
  - **True Multi-Turn Token-Level Credit Assignment:** Masks out initial prompt tokens and
    environment feedback tokens (`response_mask = 0`) so `Dr. GRPO + DAPO Clip-Higher` +
    Schulman `k3` KL gradients flow strictly through assistant reasoning & Triton code tokens.
  - **80 GB H100-Ready Memory Footprint:** Uses `FusedStochasticBF16FactoredAdamW` (~2 GB
    optimizer state vs 30 GB FP32 AdamW) + chunked Copy-Pointer log-probs so `3.76B` policy +
    frozen reference + 3-turn trajectories fit in ~25 GB, leaving ~55 GB for parallel isolated
    `KernelGym` subprocess verifiers!
  - **Optional Winner RFT Anchor + Auto-Harvesting:** Reinforces verified passing winners and
    auto-saves every kernel beating `torch.compile` (`speedup >= 1.0x`) into `harvested_kernels/`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from model1.rl.algos.grpo import (
    GRPOHyperparams,
    compute_group_advantages_np,
    dapo_policy_loss_torch,
)
from model1.rl.envs.kernel_fuzzer import generate_fuzzed_kernel_tasks
from model1.rl.envs.kernel_gym import (
    GPUHardwareProfile,
    KernelGymVerifier,
    KernelTaskSpec,
    KernelVerifyResult,
    compute_osu_weighted_pp,
    detect_gpu_hardware_profile,
    format_kernel_feedback,
    format_kernel_prompt,
)
from model1.rl.envs.kernel_tasks import list_kernel_tasks
from model1.rl.envs.verifiers import extract_python_code


@dataclass
class MultiTurnEpisode:
    task_id: str
    full_ids: list[int]
    assistant_mask: list[int]  # 1 on assistant-generated tokens, 0 on prompt & KernelGym feedback
    turn_rewards: list[float]
    best_reward: float
    final_reward: float
    osu_episode_reward: float
    osu_grade: str
    osu_accuracy: float
    osu_raw_pp: float
    passed: bool
    best_speedup_compile: float
    turns_used: int
    best_code: str


def _load_model_and_tok(ckpt_dir: Path, *, is_inkling2_graft: bool, device: str) -> tuple[Any, Any]:
    from transformers import AutoModelForCausalLM

    tok = AutoTokenizer.from_pretrained(ckpt_dir)
    if is_inkling2_graft or (ckpt_dir / "graft_config.json").exists():
        from experiments.inkling2_graft.modeling_osai_inkling2_graft import (
            OSAIInkling2GraftedForCausalLM,
        )

        model = OSAIInkling2GraftedForCausalLM.load_grafted_checkpoint(
            ckpt_dir, device=device, experts_implementation="grouped_mm"
        )
        return model, tok
    model = AutoModelForCausalLM.from_pretrained(ckpt_dir, torch_dtype=torch.bfloat16).to(device)
    return model, tok


def _compute_sequence_token_logps(
    model: Any,
    input_ids: torch.Tensor,
    *,
    need_grad: bool,
    slice_t: int = 256,
) -> torch.Tensor:
    """Compute exact per-token log-probabilities `log p(x_{t+1} | x_{<=t})` of shape `[B, T-1]`.

    Supports BOTH `OSAIInkling2GraftedForCausalLM` (chunked softcap + D1 Copy-Pointer unified
    log-prob with low peak VRAM) AND standard HuggingFace `AutoModelForCausalLM`.
    """
    ctx = torch.enable_grad() if need_grad else torch.no_grad()
    with ctx:
        if hasattr(model, "forward_hidden") and hasattr(model, "base"):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_full = model.forward_hidden(input_ids, keep_ctx=need_grad)
            h_s = h_full[:, :-1, :]
            ctx_ids = input_ids[:, :-1]
            tgt = input_ids[:, 1:]
            t_len = int(tgt.shape[1])
            ptr_scores = (
                model.copy_pointer.compute_scores(h_s)
                if getattr(model, "copy_pointer", None) is not None
                else None
            )
            chunks: list[torch.Tensor] = []
            for c0 in range(0, t_len, slice_t):
                c1 = min(t_len, c0 + slice_t)
                v_logits = model.base.logit_softcap(model.base.lm_head(h_s[:, c0:c1, :]).float())
                tgt_c = tgt[:, c0:c1]
                logz_v = torch.logsumexp(v_logits, dim=-1)
                z_y = v_logits.gather(-1, tgt_c.unsqueeze(-1)).squeeze(-1)
                if ptr_scores is not None:
                    p_anch = ptr_scores[:, c0:c1, :] + logz_v.detach().unsqueeze(-1)
                    logz_c = torch.logsumexp(p_anch, dim=-1)
                    logz_tot = torch.logaddexp(logz_v, logz_c)
                    eq_mask = ctx_ids.unsqueeze(1) == tgt_c.unsqueeze(2)
                    pos_q = torch.arange(c0, c1, device=input_ids.device).unsqueeze(1)
                    pos_k = torch.arange(0, t_len, device=input_ids.device).unsqueeze(0)
                    valid_match = eq_mask & (pos_k <= pos_q).unsqueeze(0)
                    has_match = valid_match.any(dim=-1)
                    s_match = torch.logsumexp(p_anch.masked_fill(~valid_match, -1e9), dim=-1)
                    num = torch.where(has_match, torch.logaddexp(z_y, s_match), z_y)
                    chunks.append(num - logz_tot)
                else:
                    chunks.append(z_y - logz_v)
            return torch.cat(chunks, dim=1)

        out = model(input_ids=input_ids[:, :-1], use_cache=False)
        logits = out.logits.float() if hasattr(out, "logits") else out[0].float()
        targets = input_ids[:, 1:]
        log_probs = F.log_softmax(logits, dim=-1)
        return log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def _generate_turn_tokens(
    model: Any,
    tok: Any,
    prefix_ids: list[int],
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    device: str,
) -> list[int]:
    if hasattr(model, "generate_cached_batch"):
        eos = int(tok.eos_token_id if tok.eos_token_id is not None else 199999)
        return list(
            model.generate_cached_batch(
                prefix_ids,
                batch_size=1,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                eos_token_id=eos,
                tok=tok,
                stop_after_code_block=True,
            )[0]
        )
    if hasattr(model, "forward_hidden") and hasattr(model, "base"):
        eos = int(tok.eos_token_id if tok.eos_token_id is not None else 199999)
        ids = torch.tensor([prefix_ids], device=device, dtype=torch.long)
        gen_ids: list[int] = []
        for _ in range(max_new_tokens):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.forward_hidden(ids)
            v_logits = model.base.logit_softcap(model.base.lm_head(h[:, -1:, :]).float()).squeeze(1)
            if getattr(model, "copy_pointer", None) is not None:
                logz_v = torch.logsumexp(v_logits, dim=-1, keepdim=True)
                ptr_s = model.copy_pointer.compute_scores(h)[:, -1, :] + logz_v
                both = torch.cat([v_logits, ptr_s], dim=-1)
                if temperature > 0.0:
                    both = both / temperature
                probs_both = torch.softmax(both, dim=-1)
                probs = probs_both[:, : v_logits.shape[-1]].clone()
                probs.scatter_add_(1, ids, probs_both[:, v_logits.shape[-1] :])
            else:
                logits_t = v_logits / temperature if temperature > 0.0 else v_logits
                probs = torch.softmax(logits_t, dim=-1)
            if temperature <= 0.0:
                nxt = int(probs.argmax(dim=-1).item())
            else:
                sorted_p, sorted_idx = torch.sort(probs[0], descending=True)
                cdf = torch.cumsum(sorted_p, dim=-1)
                keep = cdf <= top_p
                keep[0] = True
                filt_p = sorted_p[keep]
                filt_p = filt_p / filt_p.sum().clamp_min(1e-12)
                choice = int(torch.multinomial(filt_p, 1).item())
                nxt = int(sorted_idx[keep][choice].item())
            if nxt == eos:
                break
            gen_ids.append(nxt)
            ids = torch.cat([ids, torch.tensor([[nxt]], device=device, dtype=torch.long)], dim=1)
        return gen_ids

    inp = torch.tensor([prefix_ids], device=device, dtype=torch.long)
    gen = model.generate(
        input_ids=inp,
        max_new_tokens=max_new_tokens,
        do_sample=temperature > 0.0,
        temperature=max(temperature, 1e-5) if temperature > 0.0 else None,
        top_p=top_p if temperature > 0.0 else None,
        pad_token_id=tok.eos_token_id,
    )
    return [int(x) for x in gen[0, len(prefix_ids) :].tolist()]


def _run_group_multiturn_rollouts(
    *,
    model: Any,
    tok: Any,
    task: KernelTaskSpec,
    hw: GPUHardwareProfile,
    verifier: KernelGymVerifier,
    group_size: int,
    max_turns: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    device: str,
    pool: ThreadPoolExecutor,
    harvest_dir: Path | None = None,
    turn2_top_k: int = 0,
) -> list[MultiTurnEpisode]:
    """Generate `G` parallel multi-turn episodes for one task with concurrent subprocess verification."""
    model.eval()
    prompt_text = format_kernel_prompt(task, hw, include_one_shot_example=True)
    prompt_ids = [int(x) for x in tok.encode(prompt_text, add_special_tokens=True)]

    seq_ids: list[list[int]] = [list(prompt_ids) for _ in range(group_size)]
    seq_masks: list[list[int]] = [[0] * len(prompt_ids) for _ in range(group_size)]
    active = [True] * group_size
    turn_rewards: list[list[float]] = [[] for _ in range(group_size)]
    best_rewards = [0.0] * group_size
    final_rewards = [0.0] * group_size
    best_grades = ["F"] * group_size
    best_accs = [0.0] * group_size
    best_pps = [0.0] * group_size
    best_passed = [False] * group_size
    best_speedups = [0.0] * group_size
    best_codes = [""] * group_size
    turns_used = [0] * group_size

    for turn in range(1, max_turns + 1):
        live_idxs = [g for g in range(group_size) if active[g]]
        if turn >= 2 and turn2_top_k > 0 and len(live_idxs) > turn2_top_k:
            live_idxs = sorted(live_idxs, key=lambda g: best_rewards[g], reverse=True)[:turn2_top_k]
        if not live_idxs:
            break

        replies_text: dict[int, str] = {}
        if turn == 1 and hasattr(model, "generate_cached_batch"):
            eos = int(tok.eos_token_id if tok.eos_token_id is not None else 199999)
            batch_gens = model.generate_cached_batch(
                prompt_ids,
                batch_size=len(live_idxs),
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                eos_token_id=eos,
                tok=tok,
                stop_after_code_block=True,
            )
            for g, new_ids in zip(live_idxs, batch_gens, strict=True):
                seq_ids[g].extend(new_ids)
                seq_masks[g].extend([1] * len(new_ids))
                turns_used[g] = turn
                replies_text[g] = str(tok.decode(new_ids, skip_special_tokens=True))
        else:
            for g in live_idxs:
                new_ids = _generate_turn_tokens(
                    model,
                    tok,
                    seq_ids[g],
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    device=device,
                )
                seq_ids[g].extend(new_ids)
                seq_masks[g].extend([1] * len(new_ids))
                turns_used[g] = turn
                replies_text[g] = str(tok.decode(new_ids, skip_special_tokens=True))

        futs = {g: pool.submit(verifier.verify_code, task, replies_text[g]) for g in live_idxs}
        for g, fut in futs.items():
            res: KernelVerifyResult = fut.result()
            final_rewards[g] = float(res.reward)
            turn_rewards[g].append(float(res.reward))
            if res.reward >= best_rewards[g]:
                best_rewards[g] = float(res.reward)
                best_grades[g] = str(res.osu_grade)
                best_accs[g] = float(res.osu_accuracy)
                best_pps[g] = float(res.osu_raw_pp)
                best_passed[g] = bool(res.passed)
                best_speedups[g] = float(res.speedup_vs_compile)
                best_codes[g] = extract_python_code(replies_text[g])

            if harvest_dir is not None and res.passed and res.speedup_vs_compile >= 1.0:
                harvest_dir.mkdir(parents=True, exist_ok=True)
                tag = f"{task.task_id}_spd{res.speedup_vs_compile:.2f}x_r{res.reward:.2f}_{int(time.time())}.py"
                (harvest_dir / tag).write_text(
                    f"# task={task.task_id} speedup_vs_compile={res.speedup_vs_compile:.3f}x "
                    f"speedup_vs_eager={res.speedup_vs_eager:.3f}x hbm_gbps={res.achieved_hbm_gbps:.1f}\n"
                    + extract_python_code(replies_text[g])
                    + "\n",
                    encoding="utf-8",
                )

            if res.passed and res.osu_grade == "SS":
                active[g] = False
            elif turn < max_turns:
                fb_text = "\n\n" + format_kernel_feedback(res, turn_idx=turn, max_turns=max_turns) + "\n"
                fb_ids = [int(x) for x in tok.encode(fb_text, add_special_tokens=False)]
                seq_ids[g].extend(fb_ids)
                seq_masks[g].extend([0] * len(fb_ids))

    episodes: list[MultiTurnEpisode] = []
    for g in range(group_size):
        tr = turn_rewards[g]
        # osu!-style normalized geometric-decay episode score across sorted turns + comeback improvement bonus
        decay = 0.70
        w_sum = sum(decay**k for k in range(len(tr))) if tr else 1.0
        osu_ep = compute_osu_weighted_pp(tr, decay=decay) / max(w_sum, 1e-6)
        if len(tr) >= 2 and tr[-1] > tr[0] + 0.05:
            osu_ep += 0.08 * min(1.0, (tr[-1] - tr[0]) / 0.5)
        episodes.append(
            MultiTurnEpisode(
                task_id=task.task_id,
                full_ids=seq_ids[g],
                assistant_mask=seq_masks[g],
                turn_rewards=tr,
                best_reward=best_rewards[g],
                final_reward=final_rewards[g],
                osu_episode_reward=round(osu_ep, 4),
                osu_grade=best_grades[g],
                osu_accuracy=best_accs[g],
                osu_raw_pp=best_pps[g],
                passed=best_passed[g],
                best_speedup_compile=best_speedups[g],
                turns_used=turns_used[g],
                best_code=best_codes[g],
            )
        )
    return episodes


def _select_curriculum_tasks(
    step: int,
    total_steps: int,
    base_train: tuple[KernelTaskSpec, ...],
    fuzzed: tuple[KernelTaskSpec, ...],
    curriculum: str = "standard",
) -> tuple[KernelTaskSpec, ...]:
    """Progressive curriculum: standard (`L1 -> L1+L2 -> all`) or competence (`fwd-only/L1 -> L1+L2 -> all`)."""
    frac = float(step) / float(max(1, total_steps))
    if curriculum == "competence":
        # Phase A: focus on curated bwd=False + tight L1 train tasks to break into full PASS & trigger RFT anchoring!
        if frac < 0.40:
            fast_curated = tuple(
                t for t in base_train if (not t.require_backward) or t.tier == "L1_elementwise"
            )
            return fast_curated or base_train
        if frac < 0.70:
            return tuple(t for t in (base_train + fuzzed) if t.tier in ("L1_elementwise", "L2_fused_reduction")) or base_train
        return base_train + fuzzed
    pool = base_train + fuzzed
    if frac < 0.25:
        return tuple(t for t in pool if t.tier == "L1_elementwise") or pool
    if frac < 0.55:
        return tuple(t for t in pool if t.tier in ("L1_elementwise", "L2_fused_reduction")) or pool
    return pool


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase-3 Multi-Turn Dr. GRPO + DAPO Trainer for OSAI-Kernel-1")
    ap.add_argument("--run-name", type=str, default="osai-kernel1-grpo-v1")
    ap.add_argument("--ckpt-dir", type=Path, required=True, help="Starting checkpoint (Phase-1 Midtrain or Phase-2 SFT)")
    ap.add_argument("--inkling2-graft", action="store_true")
    ap.add_argument("--work-dir", type=Path, default=Path.home() / "runs" / "osai_kernel1_grpo")
    ap.add_argument("--out-ckpt-dir", type=Path, default=Path.home() / "checkpoints" / "osai_kernel1_grpo")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--prompts-per-step", type=int, default=2)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=3)
    ap.add_argument("--turn2-top-k", type=int, default=0, help="Limit Turn-2+ sequential refinement to top-K episodes (0 = all)")
    ap.add_argument("--max-new-tokens", type=int, default=1280)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--rft-anchor-coef", type=float, default=0.10, help="Small NLL anchor on verified passing winners")
    ap.add_argument("--fuzzer-count", type=int, default=120)
    ap.add_argument("--curriculum", choices=("standard", "competence"), default="standard")
    ap.add_argument("--verify-workers", type=int, default=2)
    ap.add_argument("--timeout-sec", type=float, default=45.0)
    ap.add_argument("--optimizer", choices=("factored_adamw", "adamw"), default="factored_adamw")
    ap.add_argument("--lr", type=float, default=5.0e-6)
    ap.add_argument("--warmup-steps", type=int, default=5, help="Linear LR warmup steps (prevents Step-1 FactoredAdamW sign shock)")
    ap.add_argument("--kl-coef", type=float, default=0.02)
    ap.add_argument("--max-kl-guard", type=float, default=20.0, help="Skip optimizer step if batch mean k3 KL exceeds guard")
    ap.add_argument("--min-reward-span", type=float, default=0.05)
    ap.add_argument("--save-every", type=int, default=40)
    ap.add_argument("--max-wall-minutes", type=float, default=0.0, help="Graceful wallclock cap in minutes (0 = unlimited)")
    ap.add_argument("--upload-repo", type=str, default="")
    ap.add_argument("--upload-subdir", type=str, default="")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hw = detect_gpu_hardware_profile()

    run_dir = args.work_dir / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    harvest_dir = run_dir / "harvested_kernels"

    print(f"=== Phase-3 OSAI-Kernel-1 Multi-Turn Dr. GRPO + DAPO ({args.run_name}) ===", flush=True)
    print(f"  GPU: {hw.prompt_header()}", flush=True)

    policy, tok = _load_model_and_tok(args.ckpt_dir, is_inkling2_graft=args.inkling2_graft, device=device)
    if hasattr(policy, "base") and hasattr(policy.base, "gradient_checkpointing_enable"):
        policy.base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    elif hasattr(policy, "gradient_checkpointing_enable"):
        policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    ref_model, _ = _load_model_and_tok(args.ckpt_dir, is_inkling2_graft=args.inkling2_graft, device=device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    opt: Any
    if args.optimizer == "factored_adamw":
        from experiments.inkling2_graft.fast_inkling2 import FusedStochasticBF16FactoredAdamW

        pgs = [{"params": [p for p in policy.parameters() if p.requires_grad], "lr": args.lr, "weight_decay": 0.01}]
        opt = FusedStochasticBF16FactoredAdamW(pgs, betas=(0.9, 0.95), weight_decay=0.01, seed=args.seed, cautious_wd=True)
    else:
        opt = torch.optim.AdamW(
            [p for p in policy.parameters() if p.requires_grad],
            lr=args.lr,
            betas=(0.9, 0.95),
            weight_decay=0.01,
        )

    hp = GRPOHyperparams(
        algo="dr_grpo",
        clip_eps_low=0.20,
        clip_eps_high=0.28,
        kl_coef=args.kl_coef,
        min_reward_span=args.min_reward_span,
    )
    verifier = KernelGymVerifier(
        timeout_sec=args.timeout_sec,
        cache_dir=run_dir / "bench_cache",
        hardware_profile=hw,
    )
    base_train = list_kernel_tasks(split="train")
    fuzzed = generate_fuzzed_kernel_tasks(args.fuzzer_count, seed=args.seed)
    log_f = (run_dir / "grpo_metrics.jsonl").open("w", encoding="utf-8")
    t_run_start = time.perf_counter()
    steps_done = 0
    hist_records: list[dict[str, Any]] = []
    task_deck: list[KernelTaskSpec] = []
    deck_pool_key: tuple[str, ...] = ()

    with ThreadPoolExecutor(max_workers=max(1, args.verify_workers)) as pool:
        for step in range(1, args.steps + 1):
            if args.max_wall_minutes > 0.0 and ((time.perf_counter() - t_run_start) / 60.0) >= args.max_wall_minutes:
                print(f"  [GRPO] Reached graceful wallclock cap ({args.max_wall_minutes:.1f}m) at step {step - 1}; saving.", flush=True)
                break
            t0 = time.perf_counter()
            cur_tasks = _select_curriculum_tasks(step, args.steps, base_train, fuzzed, curriculum=args.curriculum)
            cur_key = tuple(t.task_id for t in cur_tasks)
            if cur_key != deck_pool_key:
                deck_pool_key = cur_key
                task_deck = list(cur_tasks)
                rng.shuffle(task_deck)
            batch_tasks: list[KernelTaskSpec] = []
            want_k = min(args.prompts_per_step, len(cur_tasks))
            while len(batch_tasks) < want_k:
                if not task_deck:
                    task_deck = list(cur_tasks)
                    rng.shuffle(task_deck)
                cand = task_deck.pop()
                if all(t.task_id != cand.task_id for t in batch_tasks):
                    batch_tasks.append(cand)

            all_groups: list[list[MultiTurnEpisode]] = []
            rewards_mat = np.zeros((len(batch_tasks), args.group_size), dtype=np.float64)
            for pi, task in enumerate(batch_tasks):
                eps = _run_group_multiturn_rollouts(
                    model=policy,
                    tok=tok,
                    task=task,
                    hw=hw,
                    verifier=verifier,
                    group_size=args.group_size,
                    max_turns=args.max_turns,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    device=device,
                    pool=pool,
                    harvest_dir=harvest_dir,
                    turn2_top_k=args.turn2_top_k,
                )
                all_groups.append(eps)
                for gi, ep in enumerate(eps):
                    rewards_mat[pi, gi] = ep.osu_episode_reward

            adv_mat, active_mask = compute_group_advantages_np(
                rewards_mat, algo=hp.algo, adv_clip=hp.adv_clip, min_reward_span=hp.min_reward_span
            )
            active_frac = float(active_mask.mean())

            pg_acc, kl_acc, clip_acc, n_updates = 0.0, 0.0, 0.0, 0
            if np.any(active_mask):
                active_items: list[tuple[MultiTurnEpisode, float, bool, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
                for pi in range(len(batch_tasks)):
                    if not active_mask[pi]:
                        continue
                    # Cap RFT positive NLL anchoring to at most 1 best passing episode per task group to prevent mode collapse
                    best_pass_gi = -1
                    best_pass_r = -1.0
                    for gi in range(args.group_size):
                        ep_chk = all_groups[pi][gi]
                        if ep_chk.passed and float(adv_mat[pi, gi]) > 0.0 and ep_chk.osu_episode_reward > best_pass_r:
                            best_pass_r = ep_chk.osu_episode_reward
                            best_pass_gi = gi
                    for gi in range(args.group_size):
                        ep = all_groups[pi][gi]
                        if len(ep.full_ids) < 2:
                            continue
                        ids_t = torch.tensor([ep.full_ids], device=device, dtype=torch.long)
                        mask_t = torch.tensor([ep.assistant_mask[1:]], device=device, dtype=torch.float32)
                        if float(mask_t.sum().item()) < 1.0:
                            continue
                        logp_old = _compute_sequence_token_logps(policy, ids_t, need_grad=False)
                        logp_ref = _compute_sequence_token_logps(ref_model, ids_t, need_grad=False)
                        active_items.append((ep, float(adv_mat[pi, gi]), gi == best_pass_gi, ids_t, mask_t, logp_old, logp_ref))

                if active_items:
                    for _pe in range(max(1, args.ppo_epochs)):
                        policy.train()
                        opt.zero_grad(set_to_none=True)
                        lr_scale = min(1.0, float(step) / float(max(1, args.warmup_steps)))
                        for pg in opt.param_groups:
                            pg["lr"] = args.lr * lr_scale
                        ep_kl_sum = 0.0
                        for _ep, adv_val, use_rft, ids_t, mask_t, logp_old, logp_ref in active_items:
                            logp_new = _compute_sequence_token_logps(policy, ids_t, need_grad=True)
                            loss, m = dapo_policy_loss_torch(
                                logp_new,
                                logp_old,
                                torch.tensor([adv_val], device=device, dtype=torch.float32),
                                mask_t,
                                logp_ref=logp_ref,
                                hp=hp,
                                max_response_len=args.max_new_tokens * args.max_turns,
                            )
                            # Optional RFT positive anchor on top-1 verified passing kernel per group
                            if args.rft_anchor_coef > 0.0 and use_rft:
                                nll_pos = -(logp_new * mask_t).sum() / mask_t.sum().clamp_min(1.0)
                                loss = loss + args.rft_anchor_coef * nll_pos
                            (loss / float(len(active_items))).backward()
                            if hasattr(policy, "_ctx"):
                                policy._ctx.clear()
                            pg_acc += m["pg_loss"]
                            kl_acc += m["kl_loss"]
                            ep_kl_sum += m["kl_loss"]
                            clip_acc += m["clip_frac"]
                            n_updates += 1
                        mean_ep_kl = ep_kl_sum / float(len(active_items))
                        if args.max_kl_guard > 0.0 and mean_ep_kl > args.max_kl_guard:
                            print(f"  [GRPO WARN] Skipping PPO epoch {_pe}: mean k3 KL={mean_ep_kl:.2f} > guard {args.max_kl_guard:.1f}", flush=True)
                            opt.zero_grad(set_to_none=True)
                            break
                        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                        opt.step()
                    torch.cuda.empty_cache()

            flat_eps = [ep for grp in all_groups for ep in grp]
            pass_rate = sum(1 for e in flat_eps if e.passed) / max(1, len(flat_eps))
            spds = [e.best_speedup_compile for e in flat_eps if e.passed and e.best_speedup_compile > 0]
            gmean_spd = math.exp(sum(math.log(s) for s in spds) / len(spds)) if spds else 0.0
            batch_pp = compute_osu_weighted_pp([e.osu_raw_pp for e in flat_eps], decay=0.95)
            mean_acc = sum(e.osu_accuracy for e in flat_eps) / max(1, len(flat_eps))
            grades_str = ",".join(e.osu_grade for e in flat_eps)
            task_ids_str = ",".join(t.task_id for t in batch_tasks)
            rec = {
                "step": step,
                "tasks": task_ids_str,
                "wall_s": round(time.perf_counter() - t0, 1),
                "mean_reward": round(float(rewards_mat.mean()), 4),
                "max_reward": round(float(rewards_mat.max()), 4),
                "mean_osu_acc": round(mean_acc, 4),
                "batch_osu_pp": batch_pp,
                "grades": grades_str,
                "pass_rate": round(pass_rate, 4),
                "gmean_spd_compile": round(gmean_spd, 4),
                "active_group_frac": round(active_frac, 4),
                "pg_loss": round(pg_acc / max(1, n_updates), 5),
                "kl_loss": round(kl_acc / max(1, n_updates), 5),
                "clip_frac": round(clip_acc / max(1, n_updates), 4),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            }
            steps_done = step
            hist_records.append(rec)
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            print(
                f"  [GRPO {step:3d}/{args.steps}] ({task_ids_str}) r={rec['mean_reward']:.3f} (max={rec['max_reward']:.3f}) "
                f"acc={rec['mean_osu_acc'] * 100:.1f}% pp={rec['batch_osu_pp']:.1f} [{grades_str}] "
                f"pass={rec['pass_rate'] * 100:.1f}% spd={rec['gmean_spd_compile']:.2f}x "
                f"act={rec['active_group_frac'] * 100:.0f}% kl={rec['kl_loss']:.4f} "
                f"vram={rec['peak_vram_gb']:.1f}GB ({rec['wall_s']:.1f}s)",
                flush=True,
            )
            if args.save_every > 0 and step % args.save_every == 0 and step < args.steps:
                snap_dir = run_dir / f"ckpt_step{step}"
                if snap_dir.exists():
                    shutil.rmtree(snap_dir)
                if hasattr(policy, "save_grafted_checkpoint"):
                    policy.save_grafted_checkpoint(snap_dir, tok)
                else:
                    policy.save_pretrained(snap_dir)
                    tok.save_pretrained(snap_dir)

    log_f.close()
    if args.out_ckpt_dir.exists():
        shutil.rmtree(args.out_ckpt_dir)
    if hasattr(policy, "save_grafted_checkpoint"):
        policy.save_grafted_checkpoint(args.out_ckpt_dir, tok)
        src_mod = Path(__file__).resolve().parents[1] / "inkling2_graft" / "modeling_osai_inkling2_graft.py"
        if src_mod.exists():
            shutil.copy2(src_mod, args.out_ckpt_dir / "modeling_osai_inkling2_graft.py")
    else:
        policy.save_pretrained(args.out_ckpt_dir)
        tok.save_pretrained(args.out_ckpt_dir)

    hf_sha = ""
    if args.upload_repo and args.upload_subdir:
        import os

        from huggingface_hub import HfApi

        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        api = HfApi(token=token)
        api.upload_folder(
            folder_path=str(args.out_ckpt_dir),
            repo_id=args.upload_repo,
            path_in_repo=args.upload_subdir,
            repo_type="model",
            commit_message=f"Upload {args.run_name} ({steps_done} multi-turn osu!-GRPO steps)",
        )
        hf_sha = str(api.model_info(args.upload_repo).sha)

    harvested = sorted(p.name for p in harvest_dir.glob("*.py")) if harvest_dir.exists() else []
    report = {
        "run_name": args.run_name,
        "hardware": hw.__dict__,
        "steps_completed": steps_done,
        "wall_minutes": round((time.perf_counter() - t_run_start) / 60.0, 2),
        "n_harvested_kernels": len(harvested),
        "harvested_kernels": harvested[:50],
        "mean_reward_first5": round(float(np.mean([r["mean_reward"] for r in hist_records[:5]])), 4) if hist_records else 0.0,
        "mean_reward_last5": round(float(np.mean([r["mean_reward"] for r in hist_records[-5:]])), 4) if hist_records else 0.0,
        "pass_rate_first5": round(float(np.mean([r["pass_rate"] for r in hist_records[:5]])), 4) if hist_records else 0.0,
        "pass_rate_last5": round(float(np.mean([r["pass_rate"] for r in hist_records[-5:]])), 4) if hist_records else 0.0,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "out_ckpt": str(args.out_ckpt_dir),
        "hf_sha": hf_sha,
    }
    (run_dir / "grpo_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"=== GRPO COMPLETE -> Saved checkpoint to {args.out_ckpt_dir} ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
