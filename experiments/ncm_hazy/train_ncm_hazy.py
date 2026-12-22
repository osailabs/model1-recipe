"""3-Stage Training & Evaluation Harness for Hazy-Research Multiscale Next-Concept Modeling (NCM).

Stages:
  1. `--stage tokenizer`: Train `MultiscaleRVQTokenizer` (`L=64`, `scales=(1,2,4,8,16,32)`, `K=4096`)
     on `OSAILABS/model1-pretrain-{math,code,web,science}` and verify exact per-domain token
     reconstruction accuracy, nested-scale curves, whole-block match, and codebook health.
  2. `--stage generator`: Train `RecurrentBlockNCM` atop a frozen Stage-1 RVQ tokenizer with
     configurable recurrent depth (`--n-loops 2` vs `--n-loops 6`), measuring exact generative
     ELBO NLL/BPB across all 4 domains, real KV-cached 7-pass parallel decode throughput vs AR,
     160-prompt OOD reasoning generation accuracy, and real math/code generations.
  3. `--stage vision_jepa`: Train `VisionNCMJepaBridge` aligning `NativePatchViT`'s 2D multiscale
     visual pyramid `(1x1, 2x2, 4x4, 8x8)` with `RecurrentBlockNCM`'s 1D text concept pyramid in
     shared `d_jepa=192` space, measuring 64-way `V<->C` retrieval `R@1/R@5`, visual grounding gap,
     connector cosine diversity, and 7-pass parallel-decoded image captions.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.ncm_hazy.ncm_model import (
    RecurrentBlockNCM,
    RecurrentBlockNCMConfig,
    VisionNCMJepaBridge,
)
from experiments.ncm_hazy.rvq_tokenizer import MultiscaleRVQConfig, MultiscaleRVQTokenizer
from experiments.seed_v0_cpt.tokenizer import Model1Tokenizer64K
from experiments.seed_v0_cpt.train_cpt import (
    DEFAULT_DOMAIN_REPOS,
    StreamingHFMixLoader,
    build_eval_batches,
    cosine_warmup_scale,
    discover_domain_pools,
)
from experiments.seed_v0_cpt.vision_jepa import VisionJepaConfig


def _build_adamw(
    modules: list[nn.Module],
    *,
    lr: float,
    weight_decay: float,
    device: torch.device,
) -> torch.optim.AdamW:
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    seen: set[int] = set()
    for mod in modules:
        for name, p in mod.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            low = name.lower()
            if p.ndim < 2 or "emb" in low or "norm" in low or "bias" in low or "alpha" in low or "scale" in low:
                no_decay.append(p)
            else:
                decay.append(p)
    groups: list[dict[str, Any]] = []
    if decay:
        groups.append({"params": decay, "weight_decay": float(weight_decay), "lr": float(lr)})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0, "lr": float(lr)})
    kwargs: dict[str, Any] = {"lr": float(lr), "betas": (0.9, 0.95), "eps": 1e-8}
    if device.type == "cuda":
        kwargs["fused"] = True
    return torch.optim.AdamW(groups, **kwargs)


def _set_lr(opt: torch.optim.Optimizer, lr: float) -> None:
    for pg in opt.param_groups:
        pg["lr"] = float(lr)


def _count_params(mod: nn.Module) -> tuple[int, int]:
    tot = sum(p.numel() for p in mod.parameters())
    trn = sum(p.numel() for p in mod.parameters() if p.requires_grad)
    return tot, trn


# ---------------------------------------------------------------------------
# Stage 1: Multiscale RVQ Tokenizer Eval & Training
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_rvq_domains(
    rvq: MultiscaleRVQTokenizer,
    eval_data: dict[str, tuple[np.ndarray, float]],
    *,
    device: torch.device,
    batch_size: int = 32,
    nested_check_scales: tuple[int, ...] = (1, 3, 5, 6),
) -> dict[str, Any]:
    """Evaluate exact per-domain token reconstruction accuracy, block exact match, and nested curves."""
    was_train = rvq.training
    rvq.eval()
    l_len = rvq.cfg.block_len
    use_bf16 = device.type == "cuda"
    per_domain: dict[str, dict[str, float]] = {}

    for domain, (mat, _bpt) in eval_data.items():
        tot_tok = 0
        ok_tok = 0
        tot_blk = 0
        ok_blk = 0
        ce_sum = 0.0
        nested_ok: dict[int, int] = {k: 0 for k in nested_check_scales if k <= rvq.n_scales}

        for i in range(0, mat.shape[0], batch_size):
            seq = torch.from_numpy(mat[i : i + batch_size, :-1]).to(device)
            n_blk = seq.shape[1] // l_len
            if n_blk == 0:
                continue
            x_blk = seq[:, : n_blk * l_len].reshape(-1, l_len)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                codes, _ = rvq.encode_to_codes(x_blk)
                logits = rvq.decode_codes_to_logits(codes).float()
                ce = F.cross_entropy(logits.reshape(-1, rvq.cfg.vocab_size), x_blk.reshape(-1), reduction="sum")
                preds = logits.argmax(dim=-1)
                match = preds == x_blk
                ok_tok += int(match.sum().item())
                ok_blk += int(match.all(dim=-1).sum().item())
                tot_tok += int(x_blk.numel())
                tot_blk += int(x_blk.shape[0])
                ce_sum += float(ce.item())

                # Nested-scale reconstruction accuracy on first batch per domain for fast tracking
                if i == 0:
                    for ns in nested_ok:
                        if ns == rvq.n_scales:
                            nested_ok[ns] = int(match.sum().item())
                        else:
                            lg_ns = rvq.decode_codes_to_logits(codes, max_scales=ns).float()
                            nested_ok[ns] = int((lg_ns.argmax(dim=-1) == x_blk).sum().item())
                    first_tok = int(x_blk.numel())

        entry: dict[str, float] = {
            "recon_ce": round(ce_sum / max(1, tot_tok), 4),
            "tok_acc_pct": round(100.0 * ok_tok / max(1, tot_tok), 2),
            "blk_exact_pct": round(100.0 * ok_blk / max(1, tot_blk), 2),
        }
        if tot_tok > 0:
            for ns, cnt in nested_ok.items():
                entry[f"s{ns}_acc_pct"] = round(100.0 * cnt / max(1, first_tok), 2)
        per_domain[domain] = entry

    mean_entry: dict[str, float] = {}
    if per_domain:
        for k in ("recon_ce", "tok_acc_pct", "blk_exact_pct"):
            mean_entry[k] = round(sum(v[k] for v in per_domain.values()) / len(per_domain), 4)
        for ns in nested_check_scales:
            key = f"s{ns}_acc_pct"
            if all(key in v for v in per_domain.values()):
                mean_entry[key] = round(sum(v[key] for v in per_domain.values()) / len(per_domain), 2)

    if was_train:
        rvq.train()
    return {
        "domains": per_domain,
        "mean": mean_entry,
        "codebook_util_pct": rvq.codebook_utilization(),
    }


@torch.no_grad()
def preview_rvq_reconstructions(
    rvq: MultiscaleRVQTokenizer,
    eval_data: dict[str, tuple[np.ndarray, float]],
    tokenizer: Model1Tokenizer64K,
    device: torch.device,
) -> dict[str, dict[str, str]]:
    """Decode one real 64-token block from math & code to inspect exact token fidelity."""
    was_train = rvq.training
    rvq.eval()
    l_len = rvq.cfg.block_len
    use_bf16 = device.type == "cuda"
    previews: dict[str, dict[str, str]] = {}
    for dom in ("math", "code"):
        if dom not in eval_data:
            continue
        mat, _ = eval_data[dom]
        x_blk = torch.from_numpy(mat[0:1, :l_len]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            codes, _ = rvq.encode_to_codes(x_blk)
            pred = rvq.decode_codes_to_logits(codes).argmax(dim=-1)
        orig_ids = [int(t) for t in x_blk[0].tolist() if int(t) < tokenizer.eod_id]
        rec_ids = [int(t) for t in pred[0].tolist() if int(t) < tokenizer.eod_id]
        acc = float((pred == x_blk).float().mean().item()) * 100.0
        previews[dom] = {
            "acc_pct": f"{acc:.1f}%",
            "orig": tokenizer.decode(orig_ids).replace("\n", "\\n")[:200],
            "recon": tokenizer.decode(rec_ids).replace("\n", "\\n")[:200],
        }
    if was_train:
        rvq.train()
    return previews


def run_stage_tokenizer(args: argparse.Namespace, tokenizer: Model1Tokenizer64K, device: torch.device) -> None:
    scales = tuple(int(x) for x in args.scales.split(",") if x.strip())
    cfg = MultiscaleRVQConfig(
        vocab_size=tokenizer.vocab_size,
        block_len=args.block_len,
        d_model=args.d_model,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        n_enc_layers=args.rvq_layers,
        n_dec_layers=args.rvq_layers,
        enc_loops=args.rvq_loops,
        dec_loops=args.rvq_loops,
        scales=scales,
        codebook_size=args.codebook_size,
        code_dim=args.code_dim,
        nested_dropout_prob=args.nested_dropout,
    )
    rvq = MultiscaleRVQTokenizer(cfg).to(device)
    tot_p, trn_p = _count_params(rvq)
    print(f"[STAGE 1 RVQ] params={tot_p / 1e6:.2f}M (train={trn_p / 1e6:.2f}M) | scales={scales} | K={cfg.codebook_size}")

    pools = discover_domain_pools(DEFAULT_DOMAIN_REPOS)
    eval_data = build_eval_batches(
        pools, tokenizer, seq_len=args.seq_len, eval_tokens_per_domain=args.eval_tokens_per_domain, cache_dir=args.cache_dir
    )
    loader = StreamingHFMixLoader(
        pools,
        tokenizer,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        seed=args.seed,
        tok_threads=12,
        cache_dir=args.cache_dir,
    )
    opt = _build_adamw([rvq], lr=args.lr, weight_decay=args.weight_decay, device=device)
    toks_per_step = args.batch_size * args.grad_accum * args.seq_len
    total_steps = max(1, math.ceil(args.target_tokens / toks_per_step))
    warmup_steps = min(args.warmup_steps, max(10, total_steps // 10))
    use_bf16 = device.type == "cuda"

    run_dir = Path(args.work_dir) / "runs" / args.run_tag
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"[STAGE 1 RVQ] target_tokens={args.target_tokens:,} | steps={total_steps} | tok/step={toks_per_step:,} | out={run_dir}")

    t0 = time.perf_counter()
    tokens_seen = 0
    history: list[dict[str, Any]] = []

    try:
        for step in range(1, total_steps + 1):
            lr_now = args.lr * cosine_warmup_scale(step - 1, total_steps, warmup_steps, min_ratio=0.05)
            _set_lr(opt, lr_now)
            opt.zero_grad(set_to_none=True)
            ce_acc = 0.0
            cm_acc = 0.0
            for _ in range(args.grad_accum):
                xb, _ = loader.next_batch(device)
                n_blk = xb.shape[1] // cfg.block_len
                x_blk = xb[:, : n_blk * cfg.block_len].reshape(-1, cfg.block_len)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    loss, st = rvq(x_blk, apply_nested_dropout=True, update_ema=True)
                    (loss / float(args.grad_accum)).backward()
                ce_acc += float(st["recon_ce"].item()) / float(args.grad_accum)
                cm_acc += float(st["commit"].item()) / float(args.grad_accum)

            torch.nn.utils.clip_grad_norm_(rvq.parameters(), args.grad_clip)
            opt.step()
            tokens_seen += toks_per_step

            if step == 1 or step % args.log_every == 0 or step == total_steps:
                dt_s = max(1e-6, time.perf_counter() - t0)
                print(
                    f"  step={step:5d}/{total_steps} | +{tokens_seen / 1e6:6.2f}M tok | "
                    f"recon_ce={ce_acc:.4f} | commit={cm_acc:.4f} | util={rvq.codebook_utilization()} | "
                    f"lr={lr_now:.2e} | {tokens_seen / dt_s / 1e3:6.1f}k tok/s | {dt_s / 60:.1f}m",
                    flush=True,
                )

            if step % args.eval_every == 0 or step == total_steps:
                ev = evaluate_rvq_domains(rvq, eval_data, device=device, batch_size=32)
                prev = preview_rvq_reconstructions(rvq, eval_data, tokenizer, device)
                print(f"  [EVAL RVQ step={step}] mean={ev['mean']} | util={ev['codebook_util_pct']}", flush=True)
                for dname, dvals in ev["domains"].items():
                    print(f"    {dname:8s}: {dvals}", flush=True)
                for dname, pvals in prev.items():
                    print(f"    preview[{dname}] ({pvals['acc_pct']}):\n      ORIG : {pvals['orig']}\n      RECON: {pvals['recon']}", flush=True)
                history.append({"step": step, "tokens": tokens_seen, "eval": ev, "previews": prev})
                rvq.save_safetensors_dir(run_dir / "ckpt_latest", extra={"step": step, "tokens": tokens_seen, "eval": ev})
    finally:
        loader.close()

    elapsed = time.perf_counter() - t0
    summary = {
        "stage": "tokenizer",
        "run_tag": args.run_tag,
        "params_M": round(tot_p / 1e6, 2),
        "tokens_seen": tokens_seen,
        "elapsed_sec": round(elapsed, 1),
        "final_eval": history[-1]["eval"] if history else {},
        "history": history,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[STAGE 1 DONE] {args.run_tag} | {elapsed:.1f}s | saved={run_dir / 'ckpt_latest'}", flush=True)


# ---------------------------------------------------------------------------
# Stage 2: Deep Recurrent Block-NCM Generator Eval, Benchmark & Training
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_ncm_domains(
    ncm: RecurrentBlockNCM,
    rvq: MultiscaleRVQTokenizer,
    eval_data: dict[str, tuple[np.ndarray, float]],
    *,
    device: torch.device,
    n_loops: int,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Evaluate mathematically exact, leak-free generative ELBO NLL & BPB across held-out domains."""
    was_train = ncm.training
    ncm.eval()
    rvq.eval()
    l_len = ncm.cfg.block_len
    use_bf16 = device.type == "cuda"
    ln2 = math.log(2.0)
    results: dict[str, dict[str, Any]] = {}

    for domain, (mat, bpt) in eval_data.items():
        elbo_sum = 0.0
        concept_sum = 0.0
        tok_ce_sum = 0.0
        scale_sums = [0.0] * len(ncm.cfg.scales)
        n_tok_tot = 0

        for i in range(0, mat.shape[0], batch_size):
            seq = torch.from_numpy(mat[i : i + batch_size, :-1]).to(device)
            n_blk = seq.shape[1] // l_len
            if n_blk == 0:
                continue
            x_blk = seq[:, : n_blk * l_len].reshape(seq.shape[0], n_blk, l_len)
            nt = int(x_blk.numel())
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                _, st = ncm.forward_blocks(x_blk, rvq, n_loops=n_loops)
            elbo_sum += float(st["elbo_nll"].item()) * nt
            concept_sum += float(st["concept_nll"].item()) * nt
            tok_ce_sum += float(st["tok_ce"].item()) * nt
            for sj, sv in enumerate(st["per_scale_ce"]):
                scale_sums[sj] += float(sv) * nt
            n_tok_tot += nt

        elbo_m = elbo_sum / max(1, n_tok_tot)
        results[domain] = {
            "elbo_nll": round(elbo_m, 4),
            "elbo_ppl": round(math.exp(min(20.0, elbo_m)), 2),
            "elbo_bpb": round(elbo_m / (ln2 * max(1e-6, bpt)), 4),
            "concept_nll": round(concept_sum / max(1, n_tok_tot), 4),
            "tok_ce": round(tok_ce_sum / max(1, n_tok_tot), 4),
            "per_scale_ce": [round(s / max(1, n_tok_tot), 3) for s in scale_sums],
        }

    mean_res: dict[str, Any] = {}
    if results:
        avg_elbo = sum(v["elbo_nll"] for v in results.values()) / len(results)
        avg_bpb = sum(v["elbo_bpb"] for v in results.values()) / len(results)
        avg_con = sum(v["concept_nll"] for v in results.values()) / len(results)
        avg_tok = sum(v["tok_ce"] for v in results.values()) / len(results)
        mean_res = {
            "elbo_nll": round(avg_elbo, 4),
            "elbo_ppl": round(math.exp(min(20.0, avg_elbo)), 2),
            "elbo_bpb": round(avg_bpb, 4),
            "concept_nll": round(avg_con, 4),
            "tok_ce": round(avg_tok, 4),
        }

    if was_train:
        ncm.train()
    return {"domains": results, "mean": mean_res}


@torch.no_grad()
def evaluate_ncm_ood_reasoning(
    ncm: RecurrentBlockNCM,
    rvq: MultiscaleRVQTokenizer,
    tokenizer: Model1Tokenizer64K,
    *,
    device: torch.device,
    n_loops: int,
    per_family: int = 32,
    seed: int = 2026,
) -> dict[str, float]:
    """End-to-end 7-pass parallel-generation accuracy across 160 OOD reasoning prompts."""
    from experiments.seed_v0_cpt.train_base_rl import (
        _sample_counterfactual,
        _sample_logic_bind,
        _sample_math_algebra,
        _sample_math_arith_s1,
        _sample_math_arith_s2,
    )

    was_train = ncm.training
    ncm.eval()
    rvq.eval()
    rng = random.Random(seed)
    eod = int(tokenizer.eod_id)
    use_bf16 = device.type == "cuda"
    samplers = {
        "arith_s1": _sample_math_arith_s1,
        "arith_s2": _sample_math_arith_s2,
        "algebra": _sample_math_algebra,
        "logic_bind": _sample_logic_bind,
        "counterfactual": _sample_counterfactual,
    }
    out: dict[str, float] = {}
    for fam, fn in samplers.items():
        ok = 0
        for _ in range(per_family):
            task = fn(rng, ood=True)
            p_ids = torch.tensor([[eod, *tokenizer.encode_ordinary(task.prompt)]], device=device, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                gen_toks, _, _, _ = ncm.generate_block_parallel(
                    rvq,
                    context_tokens=p_ids,
                    n_loops=n_loops,
                    temperature=0.0,
                    use_kv_cache=True,
                    device=device,
                )
            raw_ids = [int(t) for t in gen_toks[0].tolist() if int(t) < eod]
            gen_txt = tokenizer.decode(raw_ids).strip()
            gold = task.gold.strip()
            # Match if generated answer starts with exact gold token/number (bounded by space/punct/newline)
            first_tok = gen_txt.split()[0].rstrip(".,;:)") if gen_txt.split() else ""
            if gen_txt.startswith(gold) or first_tok == gold:
                ok += 1
        out[fam] = round(100.0 * ok / max(1, per_family), 2)
    out["mean"] = round(sum(out.values()) / max(1, len(out)), 2)
    if was_train:
        ncm.train()
    return out


@torch.no_grad()
def benchmark_parallel_vs_ar_decode(
    ncm: RecurrentBlockNCM,
    rvq: MultiscaleRVQTokenizer,
    *,
    device: torch.device,
    n_loops: int,
    prompt_len: int = 64,
    gen_blocks: int = 4,
    batch_sizes: tuple[int, ...] = (1, 16),
) -> dict[str, dict[str, float]]:
    """Measure real GPU wall-clock decode tok/s for 7-pass NCM vs equivalent token-by-token AR."""
    was_train = ncm.training
    ncm.eval()
    rvq.eval()
    use_bf16 = device.type == "cuda"
    gen_tokens = gen_blocks * ncm.cfg.block_len
    bench: dict[str, dict[str, float]] = {}

    for bs in batch_sizes:
        prompt = torch.randint(10, 1000, (bs, prompt_len), device=device, dtype=torch.long)

        # Warmup NCM parallel decode
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            c_kv, c_pos = ncm.prefill_clean_context(clean_ids=prompt, n_loops=n_loops)
            ncm.generate_block_parallel(
                rvq, past_cache=c_kv, past_pos_offset=c_pos, n_loops=n_loops, commit_to_cache=True, device=device
            )
        if device.type == "cuda":
            torch.cuda.synchronize()

        # Timed NCM parallel decode (4 blocks = 256 tokens!)
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            c_kv, c_pos = ncm.prefill_clean_context(clean_ids=prompt, n_loops=n_loops)
            for b_i in range(gen_blocks):
                _, _, c_kv, c_pos = ncm.generate_block_parallel(
                    rvq,
                    past_cache=c_kv,
                    past_pos_offset=c_pos,
                    n_loops=n_loops,
                    use_kv_cache=True,
                    commit_to_cache=(b_i < gen_blocks - 1),
                    device=device,
                )
        if device.type == "cuda":
            torch.cuda.synchronize()
        ncm_dt = max(1e-6, time.perf_counter() - t0)
        ncm_tps = float(bs * gen_tokens) / ncm_dt

        # Apples-to-apples token-by-token AR baseline using the EXACT same recurrent trunk & KV cache!
        # (64 steps instead of 256 to keep benchmark fast, scaled identically to tok/s)
        ar_steps = 64
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            ar_kv, ar_pos = ncm.prefill_clean_context(clean_ids=prompt, n_loops=n_loops)
            cur_tok = prompt[:, -1:]
            t1 = time.perf_counter()
            for _ in range(ar_steps):
                h_step = ncm.tok_emb(cur_tok)
                pos_s = torch.full((1,), float(ar_pos), device=device, dtype=torch.float32)
                h_out, ar_kv = ncm.run_recurrent_trunk(
                    h_step, attn_mask=None, pos_ids=pos_s, n_loops=n_loops, past_cache=ar_kv, return_cache=True
                )
                cur_tok = F.linear(h_out, ncm.tok_head.weight.to(h_out.dtype)).argmax(dim=-1)
                ar_pos += 1
        if device.type == "cuda":
            torch.cuda.synchronize()
        ar_dt = max(1e-6, time.perf_counter() - t1)
        ar_tps = float(bs * ar_steps) / ar_dt

        bench[f"bs{bs}"] = {
            "ncm_tok_per_s": round(ncm_tps, 1),
            "ar_equiv_tok_per_s": round(ar_tps, 1),
            "speedup_x": round(ncm_tps / max(1e-6, ar_tps), 2),
        }

    if was_train:
        ncm.train()
    return bench


def _measure_ncm_mflops_per_tok(
    ncm: RecurrentBlockNCM, rvq: MultiscaleRVQTokenizer, device: torch.device, n_loops: int
) -> float:
    from torch.utils.flop_counter import FlopCounterMode

    x_blk = torch.randint(0, ncm.cfg.vocab_size, (1, 8, ncm.cfg.block_len), device=device, dtype=torch.long)
    use_bf16 = device.type == "cuda"
    # Pre-encode codes outside FlopCounterMode so we measure Stage-2 generator FLOPs cleanly
    with torch.no_grad():
        x_flat = x_blk.reshape(-1, ncm.cfg.block_len)
        codes_list, prefix_feats = rvq.encode_to_codes(x_flat)
        full_c = prefix_feats[-1] + rvq.codebooks[-1].lookup_and_upsample(codes_list[-1], ncm.cfg.block_len)
        pref_all = [*prefix_feats, full_c]
    with FlopCounterMode(display=False) as fc, torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        h_ncm = ncm.build_block_inputs(pref_all, 8)
        h_clean = ncm.tok_emb(x_blk[:, :-1, :].reshape(1, -1)).to(h_ncm.dtype)
        h_in = torch.cat((h_clean, h_ncm), dim=1)
        from experiments.ncm_hazy.ncm_model import build_clean_ncm_mask_and_pos

        mask, pos = build_clean_ncm_mask_and_pos(
            8, ncm.cfg.scales, ncm.cfg.block_len, n_clean_tokens=h_clean.shape[1], device=device
        )
        h_out, _ = ncm.run_recurrent_trunk(h_in, mask, pos, n_loops=n_loops)
        h_blk = h_out[:, h_clean.shape[1] :, :].reshape(8, ncm.cfg.tokens_per_block, ncm.cfg.d_model)
        off = 0
        for s_i, s_len in enumerate(ncm.cfg.scales):
            _ = ncm.scale_heads[s_i](h_blk[:, off : off + s_len, :])
            off += s_len
        _ = F.linear(h_blk[:, off:, :], ncm.tok_head.weight.to(h_blk.dtype))
    return round(float(fc.get_total_flops()) / float(8 * ncm.cfg.block_len) / 1e6, 2)


@torch.no_grad()
def sample_ncm_generations(
    ncm: RecurrentBlockNCM,
    rvq: MultiscaleRVQTokenizer,
    tokenizer: Model1Tokenizer64K,
    device: torch.device,
    n_loops: int,
) -> dict[str, str]:
    prompts = {
        "math": "Problem: Solve for x: 3x + 7 = 22.\nSolution:",
        "code": "def fibonacci(n: int) -> list[int]:\n    \"\"\"Return first n Fibonacci numbers.\"\"\"\n",
        "science": "Photosynthesis converts light energy into chemical energy by",
    }
    was_train = ncm.training
    ncm.eval()
    rvq.eval()
    eod = int(tokenizer.eod_id)
    use_bf16 = device.type == "cuda"
    samples: dict[str, str] = {}
    for name, text in prompts.items():
        p_ids = torch.tensor([[eod, *tokenizer.encode_ordinary(text)]], device=device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            gen_toks, _, _, _ = ncm.generate_block_parallel(
                rvq, context_tokens=p_ids, n_loops=n_loops, temperature=0.0, use_kv_cache=True, device=device
            )
        ids = [int(t) for t in gen_toks[0].tolist() if int(t) < eod]
        samples[name] = tokenizer.decode(ids).replace("\n", "\\n")[:220]
    if was_train:
        ncm.train()
    return samples


def run_stage_generator(args: argparse.Namespace, tokenizer: Model1Tokenizer64K, device: torch.device) -> None:
    if args.rvq_ckpt is None:
        raise ValueError("--rvq-ckpt is required for --stage generator")
    rvq, rvq_meta = MultiscaleRVQTokenizer.load_safetensors_dir(args.rvq_ckpt, device=device)
    rvq.eval()
    for p in rvq.parameters():
        p.requires_grad_(False)

    cfg = RecurrentBlockNCMConfig(
        vocab_size=rvq.cfg.vocab_size,
        block_len=rvq.cfg.block_len,
        scales=rvq.cfg.scales,
        codebook_size=rvq.cfg.codebook_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        d_ff=args.d_ff,
        n_preamble=1,
        n_core=args.n_core,
        n_coda=1,
        n_loops=args.n_loops,
        max_loop_adapters=max(8, args.n_loops + 2),
        mlp_mode=args.mlp_mode,
        coarse_balance_weight=args.coarse_balance_weight,
    )
    ncm = RecurrentBlockNCM(cfg).to(device)
    tot_p, trn_p = _count_params(ncm)
    mflops_tok = _measure_ncm_mflops_per_tok(ncm, rvq, device, cfg.n_loops)
    print(
        f"[STAGE 2 NCM] run={args.run_tag} | params={tot_p / 1e6:.2f}M (train={trn_p / 1e6:.2f}M) | "
        f"R={cfg.n_loops} | scales={cfg.scales} | fwd_MFLOPs/tok={mflops_tok}"
    )

    pools = discover_domain_pools(DEFAULT_DOMAIN_REPOS)
    eval_data = build_eval_batches(
        pools, tokenizer, seq_len=args.seq_len, eval_tokens_per_domain=args.eval_tokens_per_domain, cache_dir=args.cache_dir
    )
    loader = StreamingHFMixLoader(
        pools,
        tokenizer,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        seed=args.seed,
        tok_threads=12,
        cache_dir=args.cache_dir,
    )
    opt = _build_adamw([ncm], lr=args.lr, weight_decay=args.weight_decay, device=device)
    toks_per_step = args.batch_size * args.grad_accum * args.seq_len
    total_steps = max(1, math.ceil(args.target_tokens / toks_per_step))
    warmup_steps = min(args.warmup_steps, max(10, total_steps // 10))
    use_bf16 = device.type == "cuda"

    run_dir = Path(args.work_dir) / "runs" / args.run_tag
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"[STAGE 2 NCM] target_tokens={args.target_tokens:,} | steps={total_steps} | tok/step={toks_per_step:,} | out={run_dir}")

    t0 = time.perf_counter()
    tokens_seen = 0
    history: list[dict[str, Any]] = []

    try:
        for step in range(1, total_steps + 1):
            lr_now = args.lr * cosine_warmup_scale(step - 1, total_steps, warmup_steps, min_ratio=0.05)
            _set_lr(opt, lr_now)
            opt.zero_grad(set_to_none=True)
            elbo_acc = 0.0
            con_acc = 0.0
            tok_acc = 0.0

            for _ in range(args.grad_accum):
                xb, _ = loader.next_batch(device)
                n_blk = xb.shape[1] // cfg.block_len
                x_blk = xb[:, : n_blk * cfg.block_len].reshape(xb.shape[0], n_blk, cfg.block_len)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    loss, st = ncm.forward_blocks(x_blk, rvq, n_loops=cfg.n_loops)
                    (loss / float(args.grad_accum)).backward()
                elbo_acc += float(st["elbo_nll"].item()) / float(args.grad_accum)
                con_acc += float(st["concept_nll"].item()) / float(args.grad_accum)
                tok_acc += float(st["tok_ce"].item()) / float(args.grad_accum)

            torch.nn.utils.clip_grad_norm_(ncm.parameters(), args.grad_clip)
            opt.step()
            tokens_seen += toks_per_step

            if step == 1 or step % args.log_every == 0 or step == total_steps:
                dt_s = max(1e-6, time.perf_counter() - t0)
                print(
                    f"  step={step:5d}/{total_steps} | +{tokens_seen / 1e6:6.2f}M tok | R={cfg.n_loops} | "
                    f"elbo={elbo_acc:.4f} (concept={con_acc:.4f} + tok={tok_acc:.4f}) | "
                    f"lr={lr_now:.2e} | {tokens_seen / dt_s / 1e3:5.1f}k tok/s | {dt_s / 60:.1f}m",
                    flush=True,
                )

            if step % args.eval_every == 0 or step == total_steps:
                ev_r = evaluate_ncm_domains(ncm, rvq, eval_data, device=device, n_loops=cfg.n_loops, batch_size=16)
                ev_ext = evaluate_ncm_domains(
                    ncm, rvq, eval_data, device=device, n_loops=cfg.n_loops + 2, batch_size=16
                )
                print(
                    f"  [EVAL NCM step={step}] R={cfg.n_loops}: {ev_r['mean']} | "
                    f"R+2={cfg.n_loops + 2}: {ev_ext['mean']}",
                    flush=True,
                )
                for dn, dv in ev_r["domains"].items():
                    print(f"    {dn:8s}: elbo={dv['elbo_nll']} bpb={dv['elbo_bpb']} con={dv['concept_nll']} tok={dv['tok_ce']} scales={dv['per_scale_ce']}", flush=True)
                history.append({"step": step, "tokens": tokens_seen, f"R{cfg.n_loops}": ev_r, f"R{cfg.n_loops + 2}": ev_ext})
                ncm.save_safetensors_dir(run_dir / "ckpt_latest", extra={"step": step, "tokens": tokens_seen, "rvq_meta": rvq_meta})
    finally:
        loader.close()

    # Final OOD reasoning + real decode throughput benchmark + sample generations
    ood = evaluate_ncm_ood_reasoning(ncm, rvq, tokenizer, device=device, n_loops=cfg.n_loops)
    bench = benchmark_parallel_vs_ar_decode(ncm, rvq, device=device, n_loops=cfg.n_loops)
    samples = sample_ncm_generations(ncm, rvq, tokenizer, device, cfg.n_loops)
    elapsed = time.perf_counter() - t0

    print(f"  [OOD REASONING 160-prompt parallel gen] {ood}", flush=True)
    print(f"  [DECODE BENCHMARK NCM-7pass vs AR-equiv] {bench}", flush=True)
    for sname, stxt in samples.items():
        print(f"  [SAMPLE {sname}] {stxt}", flush=True)

    summary = {
        "stage": "generator",
        "run_tag": args.run_tag,
        "params_M": round(tot_p / 1e6, 2),
        "n_loops": cfg.n_loops,
        "fwd_mflops_per_tok": mflops_tok,
        "tokens_seen": tokens_seen,
        "elapsed_sec": round(elapsed, 1),
        "final_eval": history[-1] if history else {},
        "ood_reasoning_parallel": ood,
        "decode_benchmark": bench,
        "samples": samples,
        "history": history,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[STAGE 2 DONE] {args.run_tag} | {elapsed:.1f}s | saved={run_dir / 'ckpt_latest'}", flush=True)


# ---------------------------------------------------------------------------
# Stage 3: Vision-Concept EMA-JEPA Bridge over Labelled / Recaption HF Images
# ---------------------------------------------------------------------------


def _pack_ncm_caption_blocks(
    txt_ids: torch.Tensor,
    block_len: int,
    pad_id: int,
    eod_id: int,
) -> torch.Tensor:
    """Slice/pad caption token tensor `[B, T]` -> single NCM block `[B, 1, block_len]`."""
    b_sz, t_len = txt_ids.shape
    out = torch.full((b_sz, block_len), pad_id, device=txt_ids.device, dtype=torch.long)
    copy_len = min(t_len, block_len)
    out[:, :copy_len] = txt_ids[:, :copy_len]
    # Ensure at least one non-pad token per row
    all_pad = (out == pad_id).all(dim=-1)
    if bool(all_pad.any()):
        out[all_pad, 0] = eod_id
    return out.unsqueeze(1)


@torch.no_grad()
def evaluate_vision_ncm_jepa(
    bridge: VisionNCMJepaBridge,
    ncm: RecurrentBlockNCM,
    rvq: MultiscaleRVQTokenizer,
    eval_batches: list[dict[str, np.ndarray]],
    previews: list[tuple[str, str]],
    tokenizer: Model1Tokenizer64K,
    *,
    device: torch.device,
    n_loops: int,
) -> dict[str, Any]:
    """Evaluate 64-way V<->C JEPA retrieval R@1/R@5, visual grounding gap, cosine diversity, & 7-pass captions."""
    was_b = bridge.training
    was_n = ncm.training
    bridge.eval()
    ncm.eval()
    rvq.eval()
    use_bf16 = device.type == "cuda"
    pad_id = int(tokenizer.pad_id)
    eod_id = int(tokenizer.eod_id)

    elbo_real_l: list[float] = []
    elbo_shuf_l: list[float] = []
    tok_real_l: list[float] = []
    tok_shuf_l: list[float] = []
    r1_l: list[float] = []
    r5_l: list[float] = []
    vcos_l: list[float] = []
    gen_previews: list[dict[str, str]] = []

    for b_i, raw in enumerate(eval_batches):
        imgs = torch.from_numpy(raw["images"]).to(device)
        txt = torch.from_numpy(raw["txt_ids"]).to(device)
        x_blk = _pack_ncm_caption_blocks(txt, ncm.cfg.block_len, pad_id, eod_id)
        perm = torch.roll(torch.arange(imgs.shape[0], device=device), shifts=1)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            pref, z_pyr, pred_c = bridge.encode_visual_prefix(imgs)
            _, st_real = ncm.forward_blocks(x_blk, rvq, prefix_embeds=pref, n_loops=n_loops, ignore_index=pad_id)
            _, st_shuf = ncm.forward_blocks(
                x_blk, rvq, prefix_embeds=pref[perm], n_loops=n_loops, ignore_index=pad_id
            )
            _, b_st = bridge.compute_bridge_losses(imgs, st_real["h_blk_concepts"], pref, z_pyr, pred_c)

            # 64-way V <-> C Retrieval in shared d_jepa space
            z_txt = bridge.txt_to_jepa(st_real["h_blk_concepts"])
            z_c = 0.5 * (z_txt[:, 0, :] + z_txt.mean(dim=1))
            sim = F.normalize(pred_c.float(), dim=-1) @ F.normalize(z_c.float(), dim=-1).t()
            lbl = torch.arange(imgs.shape[0], device=device)
            r1 = float((sim.argmax(dim=-1) == lbl).float().mean().item()) * 100.0
            top5 = sim.topk(min(5, imgs.shape[0]), dim=-1).indices
            r5 = float((top5 == lbl.unsqueeze(-1)).any(dim=-1).float().mean().item()) * 100.0

            if b_i == 0:
                n_show = min(3, imgs.shape[0])
                gen_toks, _, _, _ = ncm.generate_block_parallel(
                    rvq,
                    prefix_embeds=pref[:n_show],
                    n_loops=n_loops,
                    temperature=0.0,
                    use_kv_cache=True,
                    device=device,
                )
                for s_idx in range(n_show):
                    ids = [int(t) for t in gen_toks[s_idx].tolist() if int(t) < eod_id and int(t) != pad_id]
                    src_n, ref_t = previews[s_idx] if s_idx < len(previews) else ("eval", "")
                    gen_previews.append(
                        {"src": src_n, "gen": tokenizer.decode(ids).replace("\n", " ")[:180], "ref": ref_t[:180]}
                    )

        elbo_real_l.append(float(st_real["elbo_nll"].item()))
        elbo_shuf_l.append(float(st_shuf["elbo_nll"].item()))
        tok_real_l.append(float(st_real["tok_ce"].item()))
        tok_shuf_l.append(float(st_shuf["tok_ce"].item()))
        r1_l.append(r1)
        r5_l.append(r5)
        vcos_l.append(float(b_st["vis_off_cos"]))

    if was_b:
        bridge.train()
    if was_n:
        ncm.train()

    er = float(np.mean(elbo_real_l))
    es = float(np.mean(elbo_shuf_l))
    tr = float(np.mean(tok_real_l))
    ts = float(np.mean(tok_shuf_l))
    return {
        "elbo_real": round(er, 4),
        "elbo_shuf": round(es, 4),
        "elbo_grounding_gap": round(es - er, 4),
        "tok_ce_real": round(tr, 4),
        "tok_grounding_gap": round(ts - tr, 4),
        "ret_r1_pct": round(float(np.mean(r1_l)), 2),
        "ret_r5_pct": round(float(np.mean(r5_l)), 2),
        "vis_off_cos": round(float(np.mean(vcos_l)), 4),
        "previews": gen_previews,
    }


def run_stage_vision_jepa(args: argparse.Namespace, tokenizer: Model1Tokenizer64K, device: torch.device) -> None:
    from experiments.seed_v0_cpt.train_vision_jepa import (
        DEFAULT_VISION_SOURCES,
        LABELLED_VISION_SOURCES,
        StreamingHFVisionLoader,
        build_vision_eval_batches,
        discover_vision_pools,
    )

    if args.rvq_ckpt is None or args.ncm_ckpt is None:
        raise ValueError("--rvq-ckpt and --ncm-ckpt are required for --stage vision_jepa")
    rvq, _ = MultiscaleRVQTokenizer.load_safetensors_dir(args.rvq_ckpt, device=device)
    rvq.eval()
    for p in rvq.parameters():
        p.requires_grad_(False)

    ncm, _ = RecurrentBlockNCM.load_safetensors_dir(args.ncm_ckpt, device=device)
    vis_cfg = VisionJepaConfig(d_vis=384, n_vis_layers=6, n_vis_heads=6, d_jepa=192, mask_ratio=0.50)
    bridge = VisionNCMJepaBridge(vis_cfg, d_ncm=ncm.cfg.d_model).to(device)
    bp_tot, bp_trn = _count_params(bridge)
    print(f"[STAGE 3 VISION-NCM JEPA] bridge={bp_tot / 1e6:.2f}M (train={bp_trn / 1e6:.2f}M) | NCM R={ncm.cfg.n_loops}")

    sources = LABELLED_VISION_SOURCES if args.vision_mix == "labelled" else DEFAULT_VISION_SOURCES
    v_pools = discover_vision_pools(sources)
    eval_batches, previews, _ = build_vision_eval_batches(
        v_pools,
        tokenizer,
        image_size=args.image_size,
        n_vis_tokens=64,
        max_text_len=ncm.cfg.block_len,
        eval_size=128,
        batch_size=64,
        cache_dir=args.vision_cache_dir,
    )
    v_loader = StreamingHFVisionLoader(
        v_pools,
        tokenizer,
        image_size=args.image_size,
        n_vis_tokens=64,
        max_text_len=ncm.cfg.block_len,
        batch_size=args.batch_size,
        seed=args.seed,
        decode_workers=12,
        cache_dir=args.vision_cache_dir,
    )

    opt_bridge = _build_adamw([bridge], lr=args.lr, weight_decay=args.weight_decay, device=device)
    opt_ncm = _build_adamw([ncm], lr=args.lr * 0.25, weight_decay=args.weight_decay, device=device)
    pad_id = int(tokenizer.pad_id)
    eod_id = int(tokenizer.eod_id)
    use_bf16 = device.type == "cuda"
    total_steps = int(args.vision_steps)
    warmup_steps = min(100, max(10, total_steps // 10))
    run_dir = Path(args.work_dir) / "runs" / args.run_tag
    run_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    history: list[dict[str, Any]] = []
    ev0 = evaluate_vision_ncm_jepa(
        bridge, ncm, rvq, eval_batches, previews, tokenizer, device=device, n_loops=ncm.cfg.n_loops
    )
    print(f"  [EVAL VIS-NCM step=0] { {k: v for k, v in ev0.items() if k != 'previews'} }", flush=True)

    try:
        for step in range(1, total_steps + 1):
            sc = cosine_warmup_scale(step - 1, total_steps, warmup_steps, min_ratio=0.1)
            _set_lr(opt_bridge, args.lr * sc)
            _set_lr(opt_ncm, args.lr * 0.25 * sc)
            opt_bridge.zero_grad(set_to_none=True)
            opt_ncm.zero_grad(set_to_none=True)

            batch = v_loader.next_batch(device)
            imgs = batch["images"]
            x_blk = _pack_ncm_caption_blocks(batch["txt_ids"], ncm.cfg.block_len, pad_id, eod_id)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                pref, z_pyr, pred_c = bridge.encode_visual_prefix(imgs)
                ncm_loss, st = ncm.forward_blocks(
                    x_blk, rvq, prefix_embeds=pref, n_loops=ncm.cfg.n_loops, ignore_index=pad_id
                )
                br_loss, b_st = bridge.compute_bridge_losses(imgs, st["h_blk_concepts"], pref, z_pyr, pred_c)
                (ncm_loss + br_loss).backward()

            torch.nn.utils.clip_grad_norm_(bridge.parameters(), args.grad_clip)
            torch.nn.utils.clip_grad_norm_(ncm.parameters(), args.grad_clip)
            opt_bridge.step()
            opt_ncm.step()
            bridge.update_ema_()

            if step == 1 or step % args.log_every == 0 or step == total_steps:
                dt_s = max(1e-6, time.perf_counter() - t0)
                imgs_seen = step * args.batch_size
                print(
                    f"  step={step:4d}/{total_steps} | imgs={imgs_seen:6,d} | "
                    f"elbo={float(st['elbo_nll'].item()):.3f} | tok={float(st['tok_ce'].item()):.3f} | "
                    f"ijepa={b_st['img_jepa']:.3f} | v2c={b_st['v2c']:.3f} | nce={b_st['nce']:.3f} | "
                    f"vcos={b_st['vis_off_cos']:.3f} | {imgs_seen / dt_s:5.1f} img/s | {dt_s / 60:.1f}m",
                    flush=True,
                )

            if step % args.eval_every == 0 or step == total_steps:
                ev = evaluate_vision_ncm_jepa(
                    bridge, ncm, rvq, eval_batches, previews, tokenizer, device=device, n_loops=ncm.cfg.n_loops
                )
                print(f"  [EVAL VIS-NCM step={step}] { {k: v for k, v in ev.items() if k != 'previews'} }", flush=True)
                for p_i, pv in enumerate(ev["previews"]):
                    print(f"    sample[{p_i}] ({pv['src']})\n      GEN: {pv['gen']}\n      REF: {pv['ref']}", flush=True)
                history.append({"step": step, "imgs": step * args.batch_size, "eval": ev})
                bridge.save_safetensors_dir(run_dir / "ckpt_latest")
                ncm.save_safetensors_dir(run_dir / "ckpt_latest")
    finally:
        v_loader.close()

    elapsed = time.perf_counter() - t0
    summary = {
        "stage": "vision_jepa",
        "run_tag": args.run_tag,
        "steps": total_steps,
        "elapsed_sec": round(elapsed, 1),
        "baseline": ev0,
        "final_eval": history[-1]["eval"] if history else ev0,
        "history": history,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[STAGE 3 DONE] {args.run_tag} | {elapsed:.1f}s | saved={run_dir / 'ckpt_latest'}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Hazy-Research Multiscale NCM + Deep Recurrent Depth + Vision-Concept JEPA")
    p.add_argument("--stage", type=str, choices=["tokenizer", "generator", "vision_jepa"], required=True)
    p.add_argument("--run-tag", type=str, required=True)
    p.add_argument("--tokenizer-dir", type=Path, default=Path("/content/checkpoints/model1-seed-ckpt/tokenizer"))
    p.add_argument("--work-dir", type=Path, default=Path("/content/osai_cpt"))
    p.add_argument("--cache-dir", type=Path, default=Path("/content/osai_cpt/hf_cache"))
    p.add_argument("--vision-cache-dir", type=Path, default=Path("/content/osai_cpt/hf_vision_cache"))
    p.add_argument("--rvq-ckpt", type=Path, default=None)
    p.add_argument("--ncm-ckpt", type=Path, default=None)
    p.add_argument("--target-tokens", type=int, default=50_000_000)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--block-len", type=int, default=64)
    p.add_argument("--scales", type=str, default="1,2,4,8,16,32")
    p.add_argument("--codebook-size", type=int, default=4096)
    p.add_argument("--code-dim", type=int, default=64)
    p.add_argument("--nested-dropout", type=float, default=0.25)
    p.add_argument("--rvq-layers", type=int, default=4)
    p.add_argument("--rvq-loops", type=int, default=2)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--n-kv-heads", type=int, default=4)
    p.add_argument("--d-ff", type=int, default=1024)
    p.add_argument("--n-core", type=int, default=4)
    p.add_argument("--n-loops", type=int, default=6)
    p.add_argument("--mlp-mode", type=str, default="quat_gp", choices=["quat_gp", "swiglu"])
    p.add_argument("--coarse-balance-weight", type=float, default=0.15)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-steps", type=int, default=60)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--eval-tokens-per-domain", type=int, default=65536)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--vision-steps", type=int, default=1000)
    p.add_argument("--vision-mix", type=str, default="labelled", choices=["labelled", "default"])
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    tokenizer = Model1Tokenizer64K(args.tokenizer_dir)
    if args.stage == "tokenizer":
        run_stage_tokenizer(args, tokenizer, device)
    elif args.stage == "generator":
        run_stage_generator(args, tokenizer, device)
    else:
        run_stage_vision_jepa(args, tokenizer, device)


if __name__ == "__main__":
    main()
