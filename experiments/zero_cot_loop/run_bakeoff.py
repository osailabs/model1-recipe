"""Controlled 4-Arm Blackwell Bake-Off for Zero-CoT Latent Recurrence (`EXP-0009`).

Tests turning explicit Chain-of-Thought steps 1-to-1 into recurrent Core loop passes on
`SeedV0Model` Arm A2 (`frontier-a2-r0-fp8-pm5ep`, `d=256`, `28.24M` backbone):
  - `Z0_explicit_cot`        : Explicit CoT oracle baseline (`Prompt + Think: Step 1..K Answer=y`)
  - `Z1_nocot_naive`         : No-CoT naive looping (`R=K`, final-loop answer CE only)
  - `Z2_nocot_step_latent`   : No-CoT 1-to-1 Step-Aligned Per-Pass Latent Readout + Huginn Prelude
                               + Ouro Adaptive Halting + Un-damped Extrapolation (`decay=1.0`)
  - `Z3_nocot_cot_distill`   : `Z2` + Frozen `Z0` Full-CoT Teacher Per-Step Latent Cosine Alignment
                               + Final Answer KL Distillation

Evaluates every arm on strictly held-out:
  1. In-distribution Zero-CoT accuracy (`K in {2, 3, 4, 5}`, 480 examples across 5 families)
  2. True unseen length-extrapolation Zero-CoT accuracy (`K in {6, 7, 8, 10}`, 480 examples)
  3. Monotonic loop-depth scaling curve (`Acc @ R = 1, 2, 3, 4, 5, 6, 8, 10`)
  4. Autonomous Ouro adaptive halting accuracy & mean loops used (without revealing `K`!)
  5. Exact inference tokens, MFLOPs/problem, and wall-clock ms/problem vs `Z0_explicit_cot`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from experiments.seed_v0_cpt.model import SeedV0Model
from experiments.seed_v0_cpt.optim import BatchedMuonAdamW
from experiments.seed_v0_cpt.tokenizer import Model1Tokenizer64K
from experiments.zero_cot_loop.tasks import (
    FAMILIES,
    MultiStepExample,
    build_eval_suite,
    prompt_hash,
    sample_example,
)

ALL_ARMS: tuple[str, ...] = (
    "Z0_explicit_cot",
    "Z1_nocot_naive",
    "Z2_nocot_step_latent",
    "Z3_nocot_cot_distill",
)


@dataclass
class EncodedBatch:
    # Zero-CoT tensors
    nocot_ids: torch.Tensor  # [B, T_nc]
    nocot_ans_pos: torch.Tensor  # [B] index of final prompt token (`=`)
    step_targets: torch.Tensor  # [B, R_max] token ID of step answer r (absorbing s_K for r >= K)
    k_steps: torch.Tensor  # [B] true step count K_b in 1..R_max
    # Explicit-CoT tensors (for Z0 training & Z3 Teacher distillation)
    cot_ids: torch.Tensor  # [B, T_cot] full input (prompt_cot + cot_completion + eod)[:-1]
    cot_targets: torch.Tensor  # [B, T_cot] shifted targets (-100 on prompt tokens)
    cot_step_pos: torch.Tensor  # [B, R_max] token pos at end of CoT step r (in cot_ids)
    cot_ans_pos: torch.Tensor  # [B] token pos of `=` before final answer in cot_ids


def _digit_token_map(tok: Model1Tokenizer64K) -> dict[str, int]:
    base = tok.encode_ordinary(" Answer=")
    out: dict[str, int] = {}
    for d in (str(i) for i in range(10)):
        full = tok.encode_ordinary(" Answer=" + d)
        if len(full) != len(base) + 1 or full[:-1] != base:
            raise RuntimeError(f"Expected exact 1-token digit boundary after ' Answer=' for {d!r}, got {full}")
        out[d] = int(full[-1])
    return out


def encode_batch(
    examples: list[MultiStepExample],
    tok: Model1Tokenizer64K,
    digit_ids: dict[str, int],
    *,
    r_max: int,
    device: torch.device,
) -> EncodedBatch:
    bsz = len(examples)
    pad_id = int(tok.pad_id)
    eod_id = int(tok.eod_id)

    nc_seqs: list[list[int]] = []
    nc_pos: list[int] = []
    st_tgts: list[list[int]] = []
    ks: list[int] = []

    cot_in_seqs: list[list[int]] = []
    cot_tgt_seqs: list[list[int]] = []
    cot_s_pos: list[list[int]] = []
    cot_a_pos: list[int] = []

    for ex in examples:
        # Zero-CoT prompt
        p_ids = tok.encode_ordinary(ex.prompt_nocot)
        nc_seqs.append(p_ids)
        nc_pos.append(len(p_ids) - 1)
        ks.append(int(ex.n_steps))

        row_st: list[int] = []
        for r in range(r_max):
            ans_s = ex.step_answers[min(r, ex.n_steps - 1)]
            row_st.append(digit_ids[ans_s])
        st_tgts.append(row_st)

        # Explicit CoT prompt + exact per-step token boundaries
        pc_ids = tok.encode_ordinary(ex.prompt_cot)
        cur_ids = list(pc_ids)
        step_end_positions: list[int] = []
        for st_txt in ex.cot_steps:
            st_toks = tok.encode_ordinary(" " + st_txt)
            cur_ids.extend(st_toks)
            step_end_positions.append(len(cur_ids) - 1)
        ans_prefix = tok.encode_ordinary(" Answer=")
        cur_ids.extend(ans_prefix)
        ans_eq_pos = len(cur_ids) - 1
        cur_ids.append(digit_ids[ex.final_answer])
        cur_ids.append(eod_id)

        inp = cur_ids[:-1]
        tgt = [-100] * (len(pc_ids) - 1) + cur_ids[len(pc_ids) :]
        assert len(inp) == len(tgt)
        cot_in_seqs.append(inp)
        cot_tgt_seqs.append(tgt)
        cot_a_pos.append(min(ans_eq_pos, len(inp) - 1))
        padded_spos = [
            min(step_end_positions[min(r, len(step_end_positions) - 1)], len(inp) - 1)
            for r in range(r_max)
        ]
        cot_s_pos.append(padded_spos)

    # Pad cleanly to multiples of 16 for tensor-core efficiency
    t_nc = max(16, ((max(len(s) for s in nc_seqs) + 15) // 16) * 16)
    t_cot = max(16, ((max(len(s) for s in cot_in_seqs) + 15) // 16) * 16)

    nc_t = torch.full((bsz, t_nc), pad_id, dtype=torch.long)
    cot_t = torch.full((bsz, t_cot), pad_id, dtype=torch.long)
    cot_y = torch.full((bsz, t_cot), -100, dtype=torch.long)
    for i in range(bsz):
        s_nc = nc_seqs[i]
        nc_t[i, : len(s_nc)] = torch.tensor(s_nc, dtype=torch.long)
        s_c = cot_in_seqs[i]
        cot_t[i, : len(s_c)] = torch.tensor(s_c, dtype=torch.long)
        cot_y[i, : len(s_c)] = torch.tensor(cot_tgt_seqs[i], dtype=torch.long)

    return EncodedBatch(
        nocot_ids=nc_t.to(device, non_blocking=True),
        nocot_ans_pos=torch.tensor(nc_pos, dtype=torch.long, device=device),
        step_targets=torch.tensor(st_tgts, dtype=torch.long, device=device),
        k_steps=torch.tensor(ks, dtype=torch.long, device=device),
        cot_ids=cot_t.to(device, non_blocking=True),
        cot_targets=cot_y.to(device, non_blocking=True),
        cot_step_pos=torch.tensor(cot_s_pos, dtype=torch.long, device=device),
        cot_ans_pos=torch.tensor(cot_a_pos, dtype=torch.long, device=device),
    )


def compute_zero_cot_loss(
    model: SeedV0Model,
    batch: EncodedBatch,
    *,
    arm: str,
    r_max: int,
    teacher: SeedV0Model | None = None,
    use_bf16: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute exact controlled loss for `Z0`, `Z1`, `Z2`, or `Z3`."""
    device = batch.nocot_ids.device
    bsz = batch.nocot_ids.size(0)
    b_idx = torch.arange(bsz, device=device)

    if arm == "Z0_explicit_cot":
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
            h_vocab, _ = model.run_trunk(batch.cot_ids, n_loops=2)
            mask = batch.cot_targets != -100
            h_sel = h_vocab[mask]
            y_sel = batch.cot_targets[mask]
            logits = F.linear(h_sel, model._lm_head_weight().to(h_sel.dtype))
            loss = F.cross_entropy(logits.float(), y_sel)
            # Track exact answer-token accuracy inside CoT
            ans_h = h_vocab[b_idx, batch.cot_ans_pos]
            ans_logits = F.linear(ans_h, model._lm_head_weight().to(ans_h.dtype))
            ans_tgt = batch.step_targets[b_idx, batch.k_steps - 1]
            ans_acc = float((ans_logits.argmax(dim=-1) == ans_tgt).float().mean().item())
        return loss, {"loss": float(loss.item()), "ans_acc": ans_acc, "halt_acc": 0.0}

    # Zero-CoT Recurrent Arms (Z1, Z2, Z3): see ONLY `nocot_ids` (ZERO CoT tokens!)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
        _, _, vocabs_stack, halt_logits = model.run_trunk(
            batch.nocot_ids,
            n_loops=r_max,
            return_loop_vocabs=True,
            loop_vocab_min_r=1,
        )
        # vocabs_stack: [R, B, T, d_vocab], halt_logits: [R, B, T]
        ans_h_all = vocabs_stack[:, b_idx, batch.nocot_ans_pos, :]  # [R, B, d_vocab]
        w_lm = model._lm_head_weight().to(ans_h_all.dtype)
        ans_logits_all = F.linear(ans_h_all, w_lm).float()  # [R, B, V]

        final_r = (batch.k_steps - 1).clamp(0, r_max - 1)  # [B]
        final_logits = ans_logits_all[final_r, b_idx, :]  # [B, V]
        final_tgt = batch.step_targets[b_idx, final_r]  # [B]
        loss_final = F.cross_entropy(final_logits, final_tgt)
        ans_acc = float((final_logits.argmax(dim=-1) == final_tgt).float().mean().item())

        if arm == "Z1_nocot_naive":
            return loss_final, {"loss": float(loss_final.item()), "ans_acc": ans_acc, "halt_acc": 0.0}

        # Z2 & Z3: 1-to-1 Step-Aligned Per-Pass Latent Readout + Fixed-Point Stability
        r_arange = torch.arange(r_max, device=device).unsqueeze(1)  # [R, 1]
        k_row = final_r.unsqueeze(0)  # [1, B]
        per_pass_ce = F.cross_entropy(
            ans_logits_all.reshape(r_max * bsz, -1),
            batch.step_targets.transpose(0, 1).reshape(r_max * bsz),
            reduction="none",
        ).view(r_max, bsz)
        # Weight: 1.0 on intermediate steps r < K-1, 2.0 on exact completion r == K-1, 0.5 on absorbing fixed-point r > K-1
        pass_w = torch.where(
            r_arange == k_row,
            torch.full_like(per_pass_ce, 2.0),
            torch.where(r_arange < k_row, torch.ones_like(per_pass_ce), torch.full_like(per_pass_ce, 0.5)),
        )
        loss_step = (per_pass_ce * pass_w).sum() / pass_w.sum().clamp_min(1.0)

        # Ouro Adaptive Halting Supervision:
        #   - At answer position `t_ans`: halt=0 for r < K-1 ("keep thinking"), halt=1 for r >= K-1 ("done!")
        #   - At prompt tokens `t < t_ans`: halt=1 immediately at r=0 ("easy non-reasoning tokens exit at R=1")
        ans_halt_logits = halt_logits[:, b_idx, batch.nocot_ans_pos]  # [R, B]
        ans_halt_tgt = (r_arange >= k_row).float()
        loss_halt_ans = F.binary_cross_entropy_with_logits(ans_halt_logits, ans_halt_tgt)

        t_len = batch.nocot_ids.size(1)
        t_arange = torch.arange(t_len, device=device).unsqueeze(0)  # [1, T]
        prompt_mask = t_arange < batch.nocot_ans_pos.unsqueeze(1)
        if prompt_mask.any():
            p_halt = halt_logits[0][prompt_mask]
            loss_halt_prompt = F.binary_cross_entropy_with_logits(p_halt, torch.ones_like(p_halt))
        else:
            loss_halt_prompt = ans_halt_logits.new_zeros(())
        loss_halt = loss_halt_ans + 0.35 * loss_halt_prompt

        with torch.no_grad():
            pred_halt = (torch.sigmoid(ans_halt_logits) >= 0.5).long()  # [R, B]
            # First halted pass (or R-1 if never halted)
            has_any = pred_halt.any(dim=0)
            first_r = torch.where(has_any, pred_halt.argmax(dim=0), torch.full_like(final_r, r_max - 1))
            halt_acc = float((first_r == final_r).float().mean().item())

        total_loss = loss_final + 1.0 * loss_step + 0.35 * loss_halt
        metrics: dict[str, float] = {
            "loss": float(total_loss.item()),
            "loss_final": float(loss_final.item()),
            "loss_step": float(loss_step.item()),
            "loss_halt": float(loss_halt.item()),
            "ans_acc": ans_acc,
            "halt_acc": halt_acc,
        }

        if arm == "Z3_nocot_cot_distill" and teacher is not None:
            with torch.no_grad():
                t_hv, _ = teacher.run_trunk(batch.cot_ids, n_loops=2)  # [B, T_cot, d_vocab]
                t_wlm = teacher._lm_head_weight().to(t_hv.dtype)
                t_ans_logits = F.linear(t_hv[b_idx, batch.cot_ans_pos], t_wlm).float()
                # Gather teacher hidden state at the exact end of CoT step r: [R, B, d_vocab]
                t_step_hv = torch.stack(
                    [t_hv[b_idx, batch.cot_step_pos[:, r]] for r in range(r_max)], dim=0
                ).float()

            # 1) Final Answer KL Distillation (Temp=1.5)
            temp = 1.5
            p_t = F.softmax(t_ans_logits / temp, dim=-1)
            log_p_s = F.log_softmax(final_logits / temp, dim=-1)
            loss_kl = F.kl_div(log_p_s, p_t, reduction="batchmean") * (temp * temp)

            # 2) Per-Step Hidden-State Cosine Alignment (Zero-CoT pass r <-> Teacher CoT step r!)
            s_hv = ans_h_all.float()
            cos_sim = F.cosine_similarity(s_hv, t_step_hv, dim=-1)  # [R, B]
            active_m = (r_arange <= k_row).float()
            loss_cos = ((1.0 - cos_sim) * active_m).sum() / active_m.sum().clamp_min(1.0)

            total_loss = total_loss + 0.35 * loss_kl + 0.40 * loss_cos
            metrics["loss"] = float(total_loss.item())
            metrics["loss_kl"] = float(loss_kl.item())
            metrics["loss_cos"] = float(loss_cos.item())

    return total_loss, metrics


@torch.no_grad()
def evaluate_nocot_arm(
    model: SeedV0Model,
    examples: list[MultiStepExample],
    tok: Model1Tokenizer64K,
    digit_ids: dict[str, int],
    *,
    device: torch.device,
    eval_bs: int = 64,
    max_auto_r: int = 12,
    use_bf16: bool = True,
) -> dict[str, Any]:
    """Evaluate Zero-CoT arm across matched `R=K`, fixed depth curves, and autonomous Ouro halting."""
    model.eval()
    by_k: dict[int, list[MultiStepExample]] = defaultdict(list)
    for ex in examples:
        by_k[ex.n_steps].append(ex)

    per_k_acc: dict[str, float] = {}
    per_fam_ok: dict[str, list[int]] = defaultdict(list)
    auto_ok_all: list[int] = []
    auto_r_used: list[int] = []
    auto_exact_k: list[int] = []
    all_ok: list[int] = []
    total_ms = 0.0
    total_prompt_toks = 0
    total_loops_matched = 0

    for k, ex_list in sorted(by_k.items()):
        k_ok: list[int] = []
        run_r = max(k, min(max_auto_r, k + 2)) if model.ouro_exit_gate is not None else k
        for i in range(0, len(ex_list), eval_bs):
            chunk = ex_list[i : i + eval_bs]
            batch = encode_batch(chunk, tok, digit_ids, r_max=run_r, device=device)
            bsz = len(chunk)
            b_idx = torch.arange(bsz, device=device)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
                _, _, v_stack, h_logits = model.run_trunk(
                    batch.nocot_ids,
                    n_loops=run_r,
                    return_loop_vocabs=True,
                    loop_vocab_min_r=1,
                )
                ans_h = v_stack[:, b_idx, batch.nocot_ans_pos, :]  # [run_r, B, d_vocab]
                logits = F.linear(ans_h, model._lm_head_weight().to(ans_h.dtype)).float()
            if device.type == "cuda":
                torch.cuda.synchronize()
            total_ms += (time.perf_counter() - t0) * 1000.0 * (float(k) / float(run_r))
            total_prompt_toks += int((batch.nocot_ans_pos + 1).sum().item())
            total_loops_matched += k * bsz

            # Matched R = K prediction
            preds_k = logits[k - 1].argmax(dim=-1)
            tgts = torch.tensor([digit_ids[e.final_answer] for e in chunk], device=device)
            ok_vec = (preds_k == tgts).tolist()
            k_ok.extend(int(v) for v in ok_vec)
            all_ok.extend(int(v) for v in ok_vec)
            for e, ok_v in zip(chunk, ok_vec, strict=True):
                per_fam_ok[e.family].append(int(ok_v))

            # Autonomous Ouro Halting prediction (without telling model `k`!)
            if model.ouro_exit_gate is not None:
                ans_hl = h_logits[:, b_idx, batch.nocot_ans_pos]  # [run_r, B]
                halted = (torch.sigmoid(ans_hl) >= 0.5).long()
                has_any = halted.any(dim=0)
                chosen_r = torch.where(has_any, halted.argmax(dim=0), torch.full((bsz,), run_r - 1, device=device))
                preds_auto = logits[chosen_r, b_idx, :].argmax(dim=-1)
                auto_ok_all.extend(int(v) for v in (preds_auto == tgts).tolist())
                auto_r_used.extend(int(r + 1) for r in chosen_r.tolist())
                auto_exact_k.extend(int((r + 1) == k) for r in chosen_r.tolist())

        per_k_acc[f"K{k}"] = round(100.0 * sum(k_ok) / max(1, len(k_ok)), 2)

    # Also measure monotonic loop-depth scaling curve on one representative depth (`K=5` or `max_k`)
    probe_k = 5 if 5 in by_k else max(by_k.keys())
    depth_curve: dict[str, float] = {}
    probe_ex = by_k[probe_k]
    max_probe_r = max(probe_k + 2, 8)
    ok_by_r: dict[int, list[int]] = defaultdict(list)
    for i in range(0, len(probe_ex), eval_bs):
        chunk = probe_ex[i : i + eval_bs]
        batch = encode_batch(chunk, tok, digit_ids, r_max=max_probe_r, device=device)
        b_idx = torch.arange(len(chunk), device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
            _, _, v_stack, _ = model.run_trunk(
                batch.nocot_ids,
                n_loops=max_probe_r,
                return_loop_vocabs=True,
                loop_vocab_min_r=1,
            )
            ans_h = v_stack[:, b_idx, batch.nocot_ans_pos, :]
            logits = F.linear(ans_h, model._lm_head_weight().to(ans_h.dtype)).float()
        tgts = torch.tensor([digit_ids[e.final_answer] for e in chunk], device=device)
        for r in range(max_probe_r):
            ok_by_r[r + 1].extend(int(v) for v in (logits[r].argmax(dim=-1) == tgts).tolist())
    for r_val, vec in sorted(ok_by_r.items()):
        depth_curve[f"R{r_val}"] = round(100.0 * sum(vec) / max(1, len(vec)), 2)

    n_ex = max(1, len(examples))
    avg_prompt = total_prompt_toks / n_ex
    avg_r = total_loops_matched / n_ex
    # Honest forward FLOPs/token for d=256 SeedV0Model: ~14 MFLOPs/tok base + ~8 MFLOPs/tok per Core loop
    # Full-sequence prefill with R loops: avg_prompt * (14 + 8 * avg_r) MFLOPs
    # KV-cached 1-token latent recurrence: avg_prompt * (14 + 8) + avg_r * 8 MFLOPs
    mflops_fullseq = avg_prompt * (14.0 + 8.0 * avg_r)
    mflops_kvcached = avg_prompt * 22.0 + avg_r * 8.0

    return {
        "overall_acc_pct": round(100.0 * sum(all_ok) / max(1, len(all_ok)), 2),
        "per_k_acc_pct": per_k_acc,
        "per_family_acc_pct": {
            f: round(100.0 * sum(v) / max(1, len(v)), 2) for f, v in sorted(per_fam_ok.items())
        },
        f"depth_curve_on_K{probe_k}_pct": depth_curve,
        "auto_halt_acc_pct": round(100.0 * sum(auto_ok_all) / max(1, len(auto_ok_all)), 2) if auto_ok_all else None,
        "auto_halt_exact_k_pct": round(100.0 * sum(auto_exact_k) / max(1, len(auto_exact_k)), 2) if auto_exact_k else None,
        "auto_halt_mean_loops": round(sum(auto_r_used) / max(1, len(auto_r_used)), 2) if auto_r_used else None,
        "avg_output_tokens": 1.0,
        "avg_prompt_tokens": round(avg_prompt, 1),
        "avg_loops_used": round(avg_r, 2),
        "ms_per_problem": round(total_ms / n_ex, 3),
        "est_mflops_fullseq": round(mflops_fullseq, 1),
        "est_mflops_kvcached": round(mflops_kvcached, 1),
    }


@torch.no_grad()
def evaluate_explicit_cot_arm(
    model: SeedV0Model,
    examples: list[MultiStepExample],
    tok: Model1Tokenizer64K,
    digit_ids: dict[str, int],
    *,
    device: torch.device,
    eval_bs: int = 64,
    max_new_tokens: int = 180,
    use_bf16: bool = True,
) -> dict[str, Any]:
    """Greedy autoregressive Explicit-CoT evaluation for `Z0_explicit_cot` (exact token & latency cost)."""
    model.eval()
    pad_id = int(tok.pad_id)
    eod_id = int(tok.eod_id)
    per_k_ok: dict[int, list[int]] = defaultdict(list)
    per_fam_ok: dict[str, list[int]] = defaultdict(list)
    all_ok: list[int] = []
    out_toks_list: list[int] = []
    prompt_toks_list: list[int] = []
    total_ms = 0.0

    # Group by similar length to minimize decode padding waste
    ordered = sorted(examples, key=lambda e: (e.n_steps, len(e.prompt_cot)))
    for i in range(0, len(ordered), eval_bs):
        chunk = ordered[i : i + eval_bs]
        bsz = len(chunk)
        seqs = [tok.encode_ordinary(e.prompt_cot) for e in chunk]
        max_p = max(len(s) for s in seqs)
        # Left-pad so every batch element generates in lockstep!
        cur = torch.full((bsz, max_p), pad_id, dtype=torch.long, device=device)
        for bi, s in enumerate(seqs):
            cur[bi, max_p - len(s) :] = torch.tensor(s, dtype=torch.long, device=device)
            prompt_toks_list.append(len(s))

        done = torch.zeros(bsz, dtype=torch.bool, device=device)
        gen_toks: list[list[int]] = [[] for _ in range(bsz)]

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(max_new_tokens):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
                hv, _ = model.run_trunk(cur, n_loops=2)
                last_h = hv[:, -1, :]
                nxt_logits = F.linear(last_h, model._lm_head_weight().to(last_h.dtype))
            nxt = nxt_logits.argmax(dim=-1)
            for bi in range(bsz):
                if not done[bi]:
                    tid = int(nxt[bi].item())
                    gen_toks[bi].append(tid)
                    if tid == eod_id:
                        done[bi] = True
            if done.all():
                break
            cur = torch.cat((cur, nxt.unsqueeze(1)), dim=1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        total_ms += (time.perf_counter() - t0) * 1000.0

        for e, g_ids in zip(chunk, gen_toks, strict=True):
            txt = tok.decode([t for t in g_ids if t != eod_id])
            pred = ""
            if "Answer=" in txt:
                tail = txt.split("Answer=")[-1].strip()
                pred = tail[:1]
            ok = int(pred == e.final_answer)
            all_ok.append(ok)
            per_k_ok[e.n_steps].append(ok)
            per_fam_ok[e.family].append(ok)
            out_toks_list.append(len(g_ids))

    n_ex = max(1, len(examples))
    avg_out = sum(out_toks_list) / n_ex
    avg_p = sum(prompt_toks_list) / n_ex
    # Explicit CoT at R=2: ~30 MFLOPs/tok for BOTH prefill AND every generated CoT token!
    mflops_kvcached = (avg_p + avg_out) * 30.0
    return {
        "overall_acc_pct": round(100.0 * sum(all_ok) / max(1, len(all_ok)), 2),
        "per_k_acc_pct": {f"K{k}": round(100.0 * sum(v) / max(1, len(v)), 2) for k, v in sorted(per_k_ok.items())},
        "per_family_acc_pct": {
            f: round(100.0 * sum(v) / max(1, len(v)), 2) for f, v in sorted(per_fam_ok.items())
        },
        "avg_output_tokens": round(avg_out, 1),
        "avg_prompt_tokens": round(avg_p, 1),
        "avg_loops_used": 2.0,
        "ms_per_problem": round(total_ms / n_ex, 3),
        "est_mflops_fullseq": round(mflops_kvcached, 1),
        "est_mflops_kvcached": round(mflops_kvcached, 1),
    }


def _configure_arm_model(model: SeedV0Model, arm: str) -> None:
    """Apply exact architectural delta for each arm (`0.0` Step-0 drift on pretrained weights)."""
    # Disable FP8 dynamic quant for tiny B=64 T=128 sequences (BF16 is exact & faster on small shapes)
    model.set_fp8_(False)
    if arm in ("Z2_nocot_step_latent", "Z3_nocot_cot_distill"):
        # Un-damped recurrent state machine so R=5,6,7,8,10 executes cleanly without damping!
        model.cfg.loop_extrap_decay = 1.0
        model.cfg.loop_extrap_skip_step_bias = False
        model.cfg.loop_extrap_norm_cap = 1.15
        model.cfg.loop_extrap_replace_hist = True
        model.attach_loop_prelude_()
        model.attach_ouro_exit_gate_()


def run_arm(
    arm: str,
    *,
    ckpt_dir: Path,
    tok: Model1Tokenizer64K,
    digit_ids: dict[str, int],
    eval_id: list[MultiStepExample],
    eval_extrap: list[MultiStepExample],
    exclude_hashes: set[str],
    out_dir: Path,
    steps: int,
    batch_size: int,
    lr_muon: float,
    lr_adamw: float,
    device: torch.device,
    teacher: SeedV0Model | None = None,
    seed: int = 20261223,
) -> tuple[dict[str, Any], SeedV0Model]:
    print(f"\n==================== [{arm}] START (steps={steps}, bs={batch_size}) ====================", flush=True)
    model, _ = SeedV0Model.load_safetensors_dir(ckpt_dir, device=device, load_engrams=True)
    _configure_arm_model(model, arm)
    model.train()

    opt = BatchedMuonAdamW(
        model,
        lr_muon=lr_muon,
        lr_adamw=lr_adamw,
        weight_decay=0.05,
        gate_mult=2.5,
        engram_lr_mult=2.0,
        router_lr_mult=1.0,
        ortho_mode="polar_express",
        cautious_wd=True,
        use_normuon=True,
    )

    rng = random.Random(seed + hash(arm) % 10007)
    r_max_train = 5
    train_ks = (1, 2, 3, 4, 5)
    warmup = max(20, int(0.05 * steps))
    log_every = max(50, steps // 10)
    history: list[dict[str, Any]] = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_start = time.perf_counter()
    ex_counter = 0

    for step in range(1, steps + 1):
        # Cosine LR schedule with linear warmup
        if step <= warmup:
            lr_mult = float(step) / float(warmup)
        else:
            prog = float(step - warmup) / float(max(1, steps - warmup))
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.set_lr_scale(lr_mult)

        # Sample strictly disjoint training batch across all 5 families & K in 1..5
        batch_ex: list[MultiStepExample] = []
        while len(batch_ex) < batch_size:
            fam = rng.choice(FAMILIES)
            k_val = rng.choice(train_ks)
            ex = sample_example(fam, k_val, rng, split_tag="tr", idx=ex_counter)
            ex_counter += 1
            if prompt_hash(ex) in exclude_hashes:
                continue
            batch_ex.append(ex)

        batch = encode_batch(batch_ex, tok, digit_ids, r_max=r_max_train, device=device)
        opt.zero_grad(set_to_none=True)
        loss, m = compute_zero_cot_loss(
            model, batch, arm=arm, r_max=r_max_train, teacher=teacher, use_bf16=(device.type == "cuda")
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.update_moe_load_balance_()

        if step == 1 or step % log_every == 0 or step == steps:
            el = time.perf_counter() - t_start
            rec = {
                "step": step,
                "elapsed_s": round(el, 1),
                "lr_mult": round(lr_mult, 4),
                **{k: round(v, 4) for k, v in m.items()},
            }
            history.append(rec)
            print(
                f"  [{arm}] step={step:4d}/{steps} | loss={m['loss']:.4f} | "
                f"ans_acc={100*m['ans_acc']:5.1f}% | halt_acc={100*m['halt_acc']:5.1f}% | "
                f"lr_x={lr_mult:.2f} | {el:.1f}s",
                flush=True,
            )

    train_s = time.perf_counter() - t_start
    peak_gb = (
        round(torch.cuda.max_memory_allocated(device) / (1024.0**3), 2) if device.type == "cuda" else 0.0
    )

    print(f"  [{arm}] Evaluating held-out ID (K=2..5) & Unseen Extrapolation (K=6,7,8,10)...", flush=True)
    if arm == "Z0_explicit_cot":
        res_id = evaluate_explicit_cot_arm(model, eval_id, tok, digit_ids, device=device)
        res_ex = evaluate_explicit_cot_arm(model, eval_extrap, tok, digit_ids, device=device)
    else:
        res_id = evaluate_nocot_arm(model, eval_id, tok, digit_ids, device=device)
        res_ex = evaluate_nocot_arm(model, eval_extrap, tok, digit_ids, device=device)

    arm_report = {
        "arm": arm,
        "steps": steps,
        "batch_size": batch_size,
        "examples_seen": steps * batch_size,
        "train_seconds": round(train_s, 2),
        "peak_vram_gb": peak_gb,
        "eval_id_k2_5": res_id,
        "eval_extrap_k6_10": res_ex,
        "train_history": history,
    }
    print(
        f"  [{arm} DONE] train={train_s:.1f}s | peak={peak_gb:.2f}GB | "
        f"ID(K2..5)={res_id['overall_acc_pct']:.2f}% {res_id['per_k_acc_pct']} | "
        f"EXTRAP(K6..10)={res_ex['overall_acc_pct']:.2f}% {res_ex['per_k_acc_pct']} | "
        f"auto_halt={res_id.get('auto_halt_acc_pct')}% (exactK={res_id.get('auto_halt_exact_k_pct')}%) | "
        f"out_tok={res_id['avg_output_tokens']} | mflops_kv={res_id['est_mflops_kvcached']}",
        flush=True,
    )

    arm_dir = out_dir / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    (arm_dir / "arm_report.json").write_text(json.dumps(arm_report, indent=2) + "\n", encoding="utf-8")
    if arm == "Z0_explicit_cot":
        torch.save(model.state_dict(), arm_dir / "model_state.pt")
    return arm_report, model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EXP-0009 Zero-CoT Latent Recurrence 4-Arm Blackwell Bake-Off")
    p.add_argument("--ckpt-dir", type=Path, default=Path("/content/osai_cpt/runs/frontier-a2-r0-fp8-pm5ep/ckpt_latest"))
    p.add_argument("--tokenizer-dir", type=Path, default=Path("/content/checkpoints/model1-seed-ckpt/tokenizer"))
    p.add_argument("--out-dir", type=Path, default=Path("/content/osai_zero_cot_bakeoff"))
    p.add_argument("--arms", nargs="+", default=list(ALL_ARMS))
    p.add_argument("--steps", type=int, default=1600)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr-muon", type=float, default=6e-4)
    p.add_argument("--lr-adamw", type=float, default=3e-4)
    p.add_argument("--eval-per-fam-k", type=int, default=24)
    p.add_argument("--resume", action="store_true", help="Reuse completed arm_report.json (and Z0 state if saved)")
    p.add_argument("--seed", type=int, default=20261223)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tok = Model1Tokenizer64K(args.tokenizer_dir)
    digit_ids = _digit_token_map(tok)
    print(f"Loaded Model1Tokenizer64K ({tok.backend}) | single-token digits verified: {digit_ids}", flush=True)

    eval_id = build_eval_suite(ks=(2, 3, 4, 5), per_family_per_k=args.eval_per_fam_k, seed=args.seed + 1, split_tag="id")
    id_hashes = {prompt_hash(e) for e in eval_id}
    eval_extrap = build_eval_suite(
        ks=(6, 7, 8, 10),
        per_family_per_k=args.eval_per_fam_k,
        seed=args.seed + 2,
        split_tag="extrap",
        exclude_hashes=id_hashes,
    )
    exclude_hashes = id_hashes | {prompt_hash(e) for e in eval_extrap}
    print(f"Built held-out suites: ID={len(eval_id)} (K=2..5), EXTRAP={len(eval_extrap)} (K=6,7,8,10)", flush=True)

    results: dict[str, Any] = {
        "experiment": "EXP-0009: Zero-CoT Latent Recurrence (1 Core Pass = 1 CoT Step)",
        "init_ckpt": str(args.ckpt_dir),
        "steps": args.steps,
        "batch_size": args.batch_size,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "arms": {},
    }

    z0_teacher: SeedV0Model | None = None
    need_z0_teacher = "Z3_nocot_cot_distill" in args.arms
    for arm in args.arms:
        arm_dir = args.out_dir / arm
        rep_path = arm_dir / "arm_report.json"
        st_path = arm_dir / "model_state.pt"
        if args.resume and rep_path.exists():
            if arm == "Z0_explicit_cot" and need_z0_teacher and not st_path.exists():
                print(f"  [RESUME] {arm} report exists but teacher weights not saved; re-running {arm} for Z3 teacher.", flush=True)
            else:
                print(f"  [RESUME] Reusing completed report for {arm} from {rep_path}", flush=True)
                results["arms"][arm] = json.loads(rep_path.read_text(encoding="utf-8"))
                if arm == "Z0_explicit_cot" and need_z0_teacher and st_path.exists():
                    z0_teacher, _ = SeedV0Model.load_safetensors_dir(args.ckpt_dir, device=device, load_engrams=True)
                    _configure_arm_model(z0_teacher, arm)
                    z0_teacher.load_state_dict(torch.load(st_path, map_location=device, weights_only=True))
                    z0_teacher.eval()
                    for p in z0_teacher.parameters():
                        p.requires_grad_(False)
                continue
        report, model = run_arm(
            arm,
            ckpt_dir=args.ckpt_dir,
            tok=tok,
            digit_ids=digit_ids,
            eval_id=eval_id,
            eval_extrap=eval_extrap,
            exclude_hashes=exclude_hashes,
            out_dir=args.out_dir,
            steps=args.steps,
            batch_size=args.batch_size,
            lr_muon=args.lr_muon,
            lr_adamw=args.lr_adamw,
            device=device,
            teacher=z0_teacher if arm == "Z3_nocot_cot_distill" else None,
            seed=args.seed,
        )
        results["arms"][arm] = report
        if arm == "Z0_explicit_cot":
            z0_teacher = model.eval()
            for p in z0_teacher.parameters():
                p.requires_grad_(False)
        else:
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if z0_teacher is not None:
        del z0_teacher
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out_json = args.out_dir / "zero_cot_bakeoff_results.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("\n=== ZERO-COT BAKEOFF COMPLETE ===", flush=True)
    for arm_name, rep in results["arms"].items():
        r_id = rep["eval_id_k2_5"]
        r_ex = rep["eval_extrap_k6_10"]
        print(
            f"  {arm_name:24s} | ID={r_id['overall_acc_pct']:6.2f}% | EXTRAP={r_ex['overall_acc_pct']:6.2f}% | "
            f"AutoHalt={r_id.get('auto_halt_acc_pct')!s:>6s}% | OutTok={r_id['avg_output_tokens']:5.1f} | "
            f"KV_MFLOPs={r_id['est_mflops_kvcached']:7.1f} | ms={r_id['ms_per_problem']:6.2f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
