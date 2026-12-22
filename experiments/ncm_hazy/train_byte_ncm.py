"""3-Stage Training & Evaluation Harness for Teacher-Taught Byte-Level Multiscale NCM.

Stages:
  1. `--stage byte_rvq`: Trains `ByteMultiscaleRVQTokenizer` (`V=260` UTF-8 bytes, `L=256` bytes/block,
     `scales=(1,2,4,8,16,32,64)`, `K=4096`), optionally taught by a frozen 64K-BPE `SeedV0Model`
     teacher (semantic hidden-state distillation + surprisal byte weighting + semantic boundary loss).
  2. `--stage byte_generator`: Trains `RecurrentBlockByteNCM` atop frozen Stage-1 Byte RVQ (`R=2` vs
     `R=6`), reporting exact tokenizer-free `ELBO BPB` across 4 domains, real GPU 8-pass parallel
     decode throughput vs Byte-AR & BPE-AR, 160-prompt OOD reasoning, and real math/code samples.
  3. `--stage byte_vision_jepa`: Bridges `NativePatchViT` 2D pixel pyramid with `RecurrentBlockByteNCM`
     1D byte-concept pyramid via shared `d_jepa=192` EMA-JEPA, reporting 64-way `V<->C` retrieval
     `R@1/R@5`, visual grounding gap, `vis_off_cos`, and 8-pass parallel byte-decoded image captions.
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
import torch.nn.functional as F

from experiments.ncm_hazy.byte_ncm import (
    BYTE_EOD_ID,
    BYTE_PAD_ID,
    BpeToByteAligner,
    ByteMultiscaleRVQConfig,
    ByteMultiscaleRVQTokenizer,
    FrozenBpeTeacher,
    RecurrentBlockByteNCM,
    RecurrentBlockByteNCMConfig,
    decode_byte_ids,
    encode_text_to_bytes,
)
from experiments.ncm_hazy.ncm_model import VisionNCMJepaBridge
from experiments.ncm_hazy.train_ncm_hazy import _build_adamw, _count_params, _set_lr
from experiments.seed_v0_cpt.tokenizer import Model1Tokenizer64K
from experiments.seed_v0_cpt.train_cpt import (
    DEFAULT_DOMAIN_REPOS,
    StreamingHFMixLoader,
    build_eval_batches,
    cosine_warmup_scale,
    discover_domain_pools,
)
from experiments.seed_v0_cpt.vision_jepa import VisionJepaConfig

# ---------------------------------------------------------------------------
# Stage 1: Teacher-Taught Byte RVQ Eval & Training
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_byte_rvq_domains(
    rvq: ByteMultiscaleRVQTokenizer,
    eval_data: dict[str, tuple[np.ndarray, float]],
    aligner: BpeToByteAligner,
    *,
    teacher: FrozenBpeTeacher | None,
    device: torch.device,
    blocks_per_seq: int = 4,
    batch_size: int = 32,
    nested_check_scales: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    was_train = rvq.training
    rvq.eval()
    rvq.reset_utilization_()
    if nested_check_scales is None:
        ns_tot = rvq.n_scales
        nested_check_scales = tuple(sorted({1, max(1, ns_tot // 2), max(1, ns_tot - 1), ns_tot}))
    l_b = rvq.cfg.block_len
    tot_b = blocks_per_seq * l_b
    use_bf16 = device.type == "cuda"
    ln2 = math.log(2.0)
    per_domain: dict[str, dict[str, float]] = {}

    for domain, (mat, _bpt) in eval_data.items():
        tot_valid = 0
        ok_bytes = 0
        tot_blk = 0
        ok_blk = 0
        ce_sum = 0.0
        cos_vals: list[float] = []
        bnd_tp = 0
        bnd_fp = 0
        bnd_fn = 0
        nested_ok: dict[int, int] = {k: 0 for k in nested_check_scales if k <= rvq.n_scales}
        first_valid = 1

        for i in range(0, mat.shape[0], batch_size):
            bpe_np = mat[i : i + batch_size, :-1]
            al = aligner.align_batch(bpe_np, total_bytes=tot_b)
            xb = torch.from_numpy(al["byte_ids"]).to(device).reshape(-1, l_b)
            vm = torch.from_numpy(al["valid_mask"]).to(device).reshape(-1, l_b)
            st_gt = torch.from_numpy(al["is_tok_start"]).to(device).reshape(-1, l_b)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                codes, _ = rvq.encode_to_codes(xb)
                logits = rvq.decode_codes_to_logits(codes).float()
                ce_raw = F.cross_entropy(
                    logits.reshape(-1, rvq.cfg.vocab_size), xb.reshape(-1), ignore_index=BYTE_PAD_ID, reduction="none"
                ).view_as(xb)
                ce_sum += float((ce_raw * vm.float()).sum().item())
                preds = logits.argmax(dim=-1)
                non_empty = vm.any(dim=-1)
                match = (preds == xb) | (~vm)
                ok_bytes += int(((preds == xb) & vm).sum().item())
                ok_blk += int((match.all(dim=-1) & non_empty).sum().item())
                tot_valid += int(vm.sum().item())
                tot_blk += int(non_empty.sum().item())

                if i == 0:
                    first_valid = max(1, int(vm.sum().item()))
                    for ns in nested_ok:
                        if ns == rvq.n_scales:
                            nested_ok[ns] = int(((preds == xb) & vm).sum().item())
                        else:
                            lg_ns = rvq.decode_codes_to_logits(codes, max_scales=ns).float()
                            nested_ok[ns] = int(((lg_ns.argmax(dim=-1) == xb) & vm).sum().item())

                    # Measure boundary F1 and Teacher cosine alignment on first batch
                    h_enc = rvq._encode_dense(xb)
                    bnd_pred = (rvq.boundary_head(h_enc).squeeze(-1) > 0.0) & vm
                    bnd_true = (st_gt > 0.5) & vm
                    bnd_tp += int((bnd_pred & bnd_true).sum().item())
                    bnd_fp += int((bnd_pred & ~bnd_true).sum().item())
                    bnd_fn += int((~bnd_pred & bnd_true).sum().item())

                    if teacher is not None:
                        bpe_t = torch.from_numpy(bpe_np).to(device)
                        p_idx = torch.from_numpy(al["parent_tok_idx"]).to(device)
                        t_len = torch.from_numpy(al["tok_byte_len"]).to(device)
                        th_b, _ = teacher.extract_byte_supervision(bpe_t, p_idx, t_len)
                        th_flat = th_b.reshape(-1, l_b, th_b.size(-1))
                        h_acc = torch.zeros_like(h_enc)
                        for s_i, cb in enumerate(rvq.codebooks):
                            h_acc = h_acc + cb.lookup_and_upsample(codes[s_i], l_b)
                        pq_n = F.rms_norm(rvq.teacher_quant_proj(h_acc).float(), (th_flat.size(-1),))
                        th_n = F.rms_norm(th_flat.float(), (th_flat.size(-1),))
                        cos_vals.append(float(F.cosine_similarity(pq_n, th_n, dim=-1).mean().item()))

        ce_m = ce_sum / max(1, tot_valid)
        f1 = (2.0 * bnd_tp) / max(1.0, float(2 * bnd_tp + bnd_fp + bnd_fn))
        entry: dict[str, float] = {
            "recon_ce_byte": round(ce_m, 4),
            "recon_bpb": round(ce_m / ln2, 4),
            "byte_acc_pct": round(100.0 * ok_bytes / max(1, tot_valid), 2),
            "blk256_exact_pct": round(100.0 * ok_blk / max(1, tot_blk), 2),
            "boundary_f1": round(f1 * 100.0, 1),
        }
        if cos_vals:
            entry["teacher_cos"] = round(float(np.mean(cos_vals)), 4)
        for ns, cnt in nested_ok.items():
            entry[f"s{ns}_acc_pct"] = round(100.0 * cnt / first_valid, 2)
        per_domain[domain] = entry

    mean_entry: dict[str, float] = {}
    if per_domain:
        for k in ("recon_ce_byte", "recon_bpb", "byte_acc_pct", "blk256_exact_pct", "boundary_f1"):
            mean_entry[k] = round(sum(v[k] for v in per_domain.values()) / len(per_domain), 4)
        if all("teacher_cos" in v for v in per_domain.values()):
            mean_entry["teacher_cos"] = round(sum(v["teacher_cos"] for v in per_domain.values()) / len(per_domain), 4)
        for ns in nested_check_scales:
            key = f"s{ns}_acc_pct"
            if all(key in v for v in per_domain.values()):
                mean_entry[key] = round(sum(v[key] for v in per_domain.values()) / len(per_domain), 2)

    if was_train:
        rvq.train()
    return {"domains": per_domain, "mean": mean_entry, "codebook_util_pct": rvq.codebook_utilization()}


@torch.no_grad()
def preview_byte_rvq_reconstructions(
    rvq: ByteMultiscaleRVQTokenizer,
    eval_data: dict[str, tuple[np.ndarray, float]],
    aligner: BpeToByteAligner,
    device: torch.device,
) -> dict[str, dict[str, str]]:
    was_train = rvq.training
    rvq.eval()
    l_b = rvq.cfg.block_len
    use_bf16 = device.type == "cuda"
    out: dict[str, dict[str, str]] = {}
    for dom in ("math", "code"):
        if dom not in eval_data:
            continue
        mat, _ = eval_data[dom]
        al = aligner.align_batch(mat[0:1, :-1], total_bytes=l_b)
        xb = torch.from_numpy(al["byte_ids"]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            codes, _ = rvq.encode_to_codes(xb)
            pred = rvq.decode_codes_to_logits(codes).argmax(dim=-1)
        acc = float((pred == xb).float().mean().item()) * 100.0
        out[dom] = {
            "acc_pct": f"{acc:.1f}%",
            "orig": decode_byte_ids(xb[0]).replace("\n", "\\n")[:220],
            "recon": decode_byte_ids(pred[0]).replace("\n", "\\n")[:220],
        }
    if was_train:
        rvq.train()
    return out


def run_stage_byte_rvq(args: argparse.Namespace, tokenizer: Model1Tokenizer64K, device: torch.device) -> None:
    scales = tuple(int(x) for x in args.scales.split(",") if x.strip())
    use_teacher = args.teacher_ckpt is not None and not args.no_teacher
    teacher = FrozenBpeTeacher(args.teacher_ckpt, device=device, n_loops=2) if use_teacher else None
    d_teacher = teacher.d_teacher if teacher is not None else 512

    cfg = ByteMultiscaleRVQConfig(
        block_len=args.block_bytes,
        d_model=args.d_model,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        n_enc_layers=args.rvq_layers,
        n_dec_layers=args.rvq_layers,
        enc_loops=args.rvq_loops,
        dec_loops=args.rvq_loops,
        scales=scales,
        quant_mode=args.quant_mode,
        codebook_size=args.codebook_size,
        code_dim=args.code_dim,
        nested_dropout_prob=args.nested_dropout,
        d_teacher=d_teacher,
        w_teacher_sem=args.w_teacher_sem if use_teacher else 0.0,
        w_teacher_boundary=args.w_teacher_boundary if use_teacher else 0.0,
        use_teacher_surprisal_weight=use_teacher,
    )
    rvq = ByteMultiscaleRVQTokenizer(cfg).to(device)
    if args.compile and device.type == "cuda":
        rvq._encode_dense = torch.compile(rvq._encode_dense)  # type: ignore[method-assign]
        rvq._decode_from_h = torch.compile(rvq._decode_from_h)  # type: ignore[method-assign]
    aligner = BpeToByteAligner(tokenizer)
    tot_p, trn_p = _count_params(rvq)
    print(
        f"[STAGE 1 BYTE-RVQ] run={args.run_tag} | quant={cfg.quant_mode} | compile={args.compile} | "
        f"teacher={'ON (' + str(args.teacher_ckpt) + ')' if use_teacher else 'OFF (raw-byte)'} | "
        f"params={tot_p / 1e6:.2f}M (train={trn_p / 1e6:.2f}M) | L_bytes={cfg.block_len} | scales={scales} | K={cfg.codebook_size}"
    )

    pools = discover_domain_pools(DEFAULT_DOMAIN_REPOS)
    eval_data = build_eval_batches(
        pools, tokenizer, seq_len=args.seq_len, eval_tokens_per_domain=args.eval_tokens_per_domain, cache_dir=args.cache_dir
    )
    loader = StreamingHFMixLoader(
        pools, tokenizer, seq_len=args.seq_len, batch_size=args.batch_size, seed=args.seed, tok_threads=12, cache_dir=args.cache_dir
    )
    opt = _build_adamw([rvq], lr=args.lr, weight_decay=args.weight_decay, device=device)
    blocks_per_seq = args.blocks_per_seq
    bytes_per_seq = blocks_per_seq * cfg.block_len
    bytes_per_step = args.batch_size * args.grad_accum * bytes_per_seq
    total_steps = max(1, math.ceil(args.target_bytes / bytes_per_step))
    warmup_steps = min(args.warmup_steps, max(10, total_steps // 10))
    use_bf16 = device.type == "cuda"

    run_dir = Path(args.work_dir) / "runs" / args.run_tag
    run_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[STAGE 1 BYTE-RVQ] target_bytes={args.target_bytes:,} | steps={total_steps} | "
        f"bytes/step={bytes_per_step:,} ({blocks_per_seq}x{cfg.block_len}B/seq) | out={run_dir}"
    )

    t0 = time.perf_counter()
    bytes_seen = 0
    history: list[dict[str, Any]] = []

    try:
        for step in range(1, total_steps + 1):
            lr_now = args.lr * cosine_warmup_scale(step - 1, total_steps, warmup_steps, min_ratio=0.05)
            _set_lr(opt, lr_now)
            opt.zero_grad(set_to_none=True)
            ce_acc = 0.0
            ts_acc = 0.0
            tc_acc = 0.0
            bd_acc = 0.0

            for _ in range(args.grad_accum):
                bpe_x, _ = loader.next_batch(device)
                al = aligner.align_batch(bpe_x, total_bytes=bytes_per_seq)
                xb = torch.from_numpy(al["byte_ids"]).to(device, non_blocking=True).reshape(-1, cfg.block_len)
                vm = torch.from_numpy(al["valid_mask"]).to(device, non_blocking=True).reshape(-1, cfg.block_len)
                st_gt = torch.from_numpy(al["is_tok_start"]).to(device, non_blocking=True).reshape(-1, cfg.block_len)

                th_b: torch.Tensor | None = None
                sw_b: torch.Tensor | None = None
                if teacher is not None:
                    p_idx = torch.from_numpy(al["parent_tok_idx"]).to(device, non_blocking=True)
                    t_len = torch.from_numpy(al["tok_byte_len"]).to(device, non_blocking=True)
                    th_raw, sw_raw = teacher.extract_byte_supervision(bpe_x, p_idx, t_len)
                    th_b = th_raw.reshape(-1, cfg.block_len, th_raw.size(-1))
                    sw_b = sw_raw.reshape(-1, cfg.block_len)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    loss, st = rvq(
                        xb,
                        teacher_h=th_b,
                        teacher_surprisal_w=sw_b,
                        is_tok_start=st_gt if use_teacher else None,
                        valid_mask=vm,
                        apply_nested_dropout=True,
                        update_ema=True,
                    )
                    (loss / float(args.grad_accum)).backward()
                ce_acc += float(st["recon_ce"].item()) / float(args.grad_accum)
                ts_acc += float(st["teacher_sem"].item()) / float(args.grad_accum)
                tc_acc += float(st["teacher_cos"].item()) / float(args.grad_accum)
                bd_acc += float(st["boundary"].item()) / float(args.grad_accum)

            torch.nn.utils.clip_grad_norm_(rvq.parameters(), args.grad_clip)
            opt.step()
            bytes_seen += bytes_per_step

            if step == 1 or step % args.log_every == 0 or step == total_steps:
                dt_s = max(1e-6, time.perf_counter() - t0)
                print(
                    f"  step={step:5d}/{total_steps} | +{bytes_seen / 1e6:6.1f}M B | "
                    f"ce_B={ce_acc:.4f} (bpb={ce_acc / math.log(2.0):.3f}) | "
                    f"t_sem={ts_acc:.3f} (cos={tc_acc:.3f}) | bnd={bd_acc:.3f} | "
                    f"util={rvq.codebook_utilization()} | {bytes_seen / dt_s / 1e3:6.1f}k B/s | {dt_s / 60:.1f}m",
                    flush=True,
                )

            if step % args.eval_every == 0 or step == total_steps:
                ev = evaluate_byte_rvq_domains(
                    rvq, eval_data, aligner, teacher=teacher, device=device, blocks_per_seq=blocks_per_seq
                )
                prev = preview_byte_rvq_reconstructions(rvq, eval_data, aligner, device)
                print(f"  [EVAL BYTE-RVQ step={step}] mean={ev['mean']} | util={ev['codebook_util_pct']}", flush=True)
                for dn, dv in ev["domains"].items():
                    print(f"    {dn:8s}: {dv}", flush=True)
                for dn, pv in prev.items():
                    print(f"    preview[{dn}] ({pv['acc_pct']}):\n      ORIG : {pv['orig']}\n      RECON: {pv['recon']}", flush=True)
                history.append({"step": step, "bytes": bytes_seen, "eval": ev, "previews": prev})
                rvq.save_safetensors_dir(run_dir / "ckpt_latest", extra={"step": step, "bytes": bytes_seen, "eval": ev})
    finally:
        loader.close()

    elapsed = time.perf_counter() - t0
    summary = {
        "stage": "byte_rvq",
        "run_tag": args.run_tag,
        "use_teacher": use_teacher,
        "params_M": round(tot_p / 1e6, 2),
        "bytes_seen": bytes_seen,
        "elapsed_sec": round(elapsed, 1),
        "final_eval": history[-1]["eval"] if history else {},
        "history": history,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[STAGE 1 BYTE-RVQ DONE] {args.run_tag} | {elapsed:.1f}s | saved={run_dir / 'ckpt_latest'}", flush=True)


# ---------------------------------------------------------------------------
# Stage 2: Deep Recurrent Byte-NCM Generator Eval, Benchmark & Training
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_byte_ncm_domains(
    ncm: RecurrentBlockByteNCM,
    byte_rvq: ByteMultiscaleRVQTokenizer,
    eval_data: dict[str, tuple[np.ndarray, float]],
    aligner: BpeToByteAligner,
    *,
    device: torch.device,
    n_loops: int,
    blocks_per_seq: int = 8,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Evaluate exact tokenizer-free generative ELBO BPB across held-out domains."""
    was_train = ncm.training
    ncm.eval()
    byte_rvq.eval()
    l_b = ncm.cfg.block_bytes
    tot_b = blocks_per_seq * l_b
    use_bf16 = device.type == "cuda"
    ln2 = math.log(2.0)
    results: dict[str, dict[str, Any]] = {}

    for domain, (mat, _bpt) in eval_data.items():
        elbo_sum = 0.0
        con_sum = 0.0
        byt_sum = 0.0
        scale_sums = [0.0] * len(ncm.cfg.scales)
        n_b_tot = 0

        for i in range(0, mat.shape[0], batch_size):
            bpe_np = mat[i : i + batch_size, :-1]
            al = aligner.align_batch(bpe_np, total_bytes=tot_b)
            xb = torch.from_numpy(al["byte_ids"]).to(device).reshape(bpe_np.shape[0], blocks_per_seq, l_b)
            nb = int((xb != BYTE_PAD_ID).sum().item())
            if nb == 0:
                continue
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                _, st = ncm.forward_blocks(xb, byte_rvq, n_loops=n_loops)
            elbo_sum += float(st["elbo_nll_byte"].item()) * nb
            con_sum += float(st["concept_nll_byte"].item()) * nb
            byt_sum += float(st["byte_ce"].item()) * nb
            for sj, sv in enumerate(st["per_scale_ce"]):
                scale_sums[sj] += float(sv) * nb
            n_b_tot += nb

        em = elbo_sum / max(1, n_b_tot)
        results[domain] = {
            "elbo_nll_byte": round(em, 4),
            "elbo_bpb": round(em / ln2, 4),
            "concept_bpb": round((con_sum / max(1, n_b_tot)) / ln2, 4),
            "byte_head_bpb": round((byt_sum / max(1, n_b_tot)) / ln2, 4),
            "per_scale_ce": [round(s / max(1, n_b_tot), 3) for s in scale_sums],
        }

    mean_res: dict[str, Any] = {}
    if results:
        avg_e = sum(v["elbo_nll_byte"] for v in results.values()) / len(results)
        mean_res = {
            "elbo_nll_byte": round(avg_e, 4),
            "elbo_bpb": round(avg_e / ln2, 4),
            "concept_bpb": round(sum(v["concept_bpb"] for v in results.values()) / len(results), 4),
            "byte_head_bpb": round(sum(v["byte_head_bpb"] for v in results.values()) / len(results), 4),
        }

    if was_train:
        ncm.train()
    return {"domains": results, "mean": mean_res}


@torch.no_grad()
def evaluate_byte_ncm_ood_reasoning(
    ncm: RecurrentBlockByteNCM,
    byte_rvq: ByteMultiscaleRVQTokenizer,
    *,
    device: torch.device,
    n_loops: int,
    per_family: int = 32,
    seed: int = 2026,
) -> dict[str, float]:
    from experiments.seed_v0_cpt.train_base_rl import (
        _sample_counterfactual,
        _sample_logic_bind,
        _sample_math_algebra,
        _sample_math_arith_s1,
        _sample_math_arith_s2,
    )

    was_train = ncm.training
    ncm.eval()
    byte_rvq.eval()
    rng = random.Random(seed)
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
            p_b = [BYTE_EOD_ID, *encode_text_to_bytes(task.prompt)]
            p_t = torch.tensor([p_b], device=device, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                gen_b, _, _, _ = ncm.generate_byte_block_parallel(
                    byte_rvq, context_bytes=p_t, n_loops=n_loops, temperature=0.0, use_kv_cache=True, device=device
                )
            gen_txt = decode_byte_ids(gen_b[0]).strip()
            gold = task.gold.strip()
            first_tok = gen_txt.split()[0].rstrip(".,;:)") if gen_txt.split() else ""
            if gen_txt.startswith(gold) or first_tok == gold:
                ok += 1
        out[fam] = round(100.0 * ok / max(1, per_family), 2)
    out["mean"] = round(sum(out.values()) / max(1, len(out)), 2)
    if was_train:
        ncm.train()
    return out


@torch.no_grad()
def benchmark_byte_ncm_vs_ar_decode(
    ncm: RecurrentBlockByteNCM,
    byte_rvq: ByteMultiscaleRVQTokenizer,
    *,
    device: torch.device,
    n_loops: int,
    prompt_bytes: int = 256,
    gen_blocks: int = 4,
    batch_sizes: tuple[int, ...] = (1, 16),
) -> dict[str, dict[str, float]]:
    """Measure real GPU wall-clock decode bytes/s & BPE-tok-equiv/s for 8-pass Byte-NCM vs Byte-AR & BPE-AR."""
    was_train = ncm.training
    ncm.eval()
    byte_rvq.eval()
    use_bf16 = device.type == "cuda"
    gen_bytes_tot = gen_blocks * ncm.cfg.block_bytes
    bench: dict[str, dict[str, float]] = {}

    for bs in batch_sizes:
        prompt = torch.randint(32, 122, (bs, prompt_bytes), device=device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            c_kv, c_pos = ncm.prefill_clean_bytes(clean_bytes=prompt, n_loops=n_loops)
            ncm.generate_byte_block_parallel(
                byte_rvq, past_cache=c_kv, past_pos_offset=c_pos, n_loops=n_loops, commit_to_cache=True, device=device
            )
        if device.type == "cuda":
            torch.cuda.synchronize()

        # Timed 8-pass Byte-NCM generating 4 blocks = 1,024 UTF-8 bytes (~256 BPE tokens!)
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            c_kv, c_pos = ncm.prefill_clean_bytes(clean_bytes=prompt, n_loops=n_loops)
            for b_i in range(gen_blocks):
                _, _, c_kv, c_pos = ncm.generate_byte_block_parallel(
                    byte_rvq,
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
        ncm_bps = float(bs * gen_bytes_tot) / ncm_dt

        # Same-trunk 1-step-per-token AR baseline (`64` serial passes = `64` bytes for Byte-AR or `256` bytes for 4B-BPE AR!)
        ar_steps = 64
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            ar_kv, ar_pos = ncm.prefill_clean_bytes(clean_bytes=prompt, n_loops=n_loops)
            h_one = torch.randn((bs, 1, ncm.cfg.d_model), device=device, dtype=torch.bfloat16 if use_bf16 else torch.float32)
            t1 = time.perf_counter()
            for _ in range(ar_steps):
                pos_s = torch.full((1,), float(ar_pos), device=device, dtype=torch.float32)
                _, ar_kv = ncm.run_recurrent_trunk(
                    h_one, attn_mask=None, pos_ids=pos_s, n_loops=n_loops, past_cache=ar_kv, return_cache=True
                )
                ar_pos += 1
        if device.type == "cuda":
            torch.cuda.synchronize()
        ar_dt = max(1e-6, time.perf_counter() - t1)
        ar_steps_per_s = float(bs * ar_steps) / ar_dt
        # Byte-AR emits 1 byte/step; 4B/tok BPE-AR emits ~4 bytes/step
        bench[f"bs{bs}"] = {
            "ncm_bytes_per_s": round(ncm_bps, 1),
            "ncm_tok_equiv_per_s": round(ncm_bps / 4.0, 1),
            "byte_ar_bytes_per_s": round(ar_steps_per_s, 1),
            "speedup_vs_byte_ar_x": round(ncm_bps / max(1e-6, ar_steps_per_s), 2),
            "speedup_vs_bpe_ar_x": round((ncm_bps / 4.0) / max(1e-6, ar_steps_per_s), 2),
        }

    if was_train:
        ncm.train()
    return bench


@torch.no_grad()
def sample_byte_ncm_generations(
    ncm: RecurrentBlockByteNCM,
    byte_rvq: ByteMultiscaleRVQTokenizer,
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
    byte_rvq.eval()
    use_bf16 = device.type == "cuda"
    samples: dict[str, str] = {}
    for name, text in prompts.items():
        p_t = torch.tensor([[BYTE_EOD_ID, *encode_text_to_bytes(text)]], device=device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            gen_b, _, _, _ = ncm.generate_byte_block_parallel(
                byte_rvq, context_bytes=p_t, n_loops=n_loops, temperature=0.0, use_kv_cache=True, device=device
            )
        samples[name] = decode_byte_ids(gen_b[0]).replace("\n", "\\n")[:240]
    if was_train:
        ncm.train()
    return samples


def run_stage_byte_generator(args: argparse.Namespace, tokenizer: Model1Tokenizer64K, device: torch.device) -> None:
    if args.byte_rvq_ckpt is None:
        raise ValueError("--byte-rvq-ckpt is required for --stage byte_generator")
    byte_rvq, rvq_meta = ByteMultiscaleRVQTokenizer.load_safetensors_dir(args.byte_rvq_ckpt, device=device)
    byte_rvq.eval()
    for p in byte_rvq.parameters():
        p.requires_grad_(False)

    cfg = RecurrentBlockByteNCMConfig(
        block_bytes=byte_rvq.cfg.block_len,
        patch_size=4,
        scales=byte_rvq.cfg.scales,
        codebook_size=byte_rvq.cfg.codebook_size,
        d_model=args.d_model,
        d_local=256,
        n_local_dec_layers=2,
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
    ncm = RecurrentBlockByteNCM(cfg).to(device)
    aligner = BpeToByteAligner(tokenizer)
    tot_p, trn_p = _count_params(ncm)
    print(
        f"[STAGE 2 BYTE-NCM] run={args.run_tag} | params={tot_p / 1e6:.2f}M (train={trn_p / 1e6:.2f}M) | "
        f"R={cfg.n_loops} | scales={cfg.scales} | block={cfg.block_bytes}B ({cfg.patches_per_block} patches)"
    )

    pools = discover_domain_pools(DEFAULT_DOMAIN_REPOS)
    eval_data = build_eval_batches(
        pools, tokenizer, seq_len=args.seq_len, eval_tokens_per_domain=args.eval_tokens_per_domain, cache_dir=args.cache_dir
    )
    loader = StreamingHFMixLoader(
        pools, tokenizer, seq_len=args.seq_len, batch_size=args.batch_size, seed=args.seed, tok_threads=12, cache_dir=args.cache_dir
    )
    opt = _build_adamw([ncm], lr=args.lr, weight_decay=args.weight_decay, device=device)

    blocks_per_seq = args.blocks_per_seq
    bytes_per_seq = blocks_per_seq * cfg.block_bytes
    bytes_per_step = args.batch_size * args.grad_accum * bytes_per_seq
    total_steps = max(1, math.ceil(args.target_bytes / bytes_per_step))
    warmup_steps = min(args.warmup_steps, max(10, total_steps // 10))
    use_bf16 = device.type == "cuda"

    run_dir = Path(args.work_dir) / "runs" / args.run_tag
    run_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[STAGE 2 BYTE-NCM] target_bytes={args.target_bytes:,} | steps={total_steps} | "
        f"bytes/step={bytes_per_step:,} ({blocks_per_seq}x{cfg.block_bytes}B/seq) | out={run_dir}"
    )

    t0 = time.perf_counter()
    bytes_seen = 0
    history: list[dict[str, Any]] = []

    try:
        for step in range(1, total_steps + 1):
            lr_now = args.lr * cosine_warmup_scale(step - 1, total_steps, warmup_steps, min_ratio=0.05)
            _set_lr(opt, lr_now)
            opt.zero_grad(set_to_none=True)
            bpb_acc = 0.0
            cbpb_acc = 0.0
            bbpb_acc = 0.0

            for _ in range(args.grad_accum):
                bpe_x, _ = loader.next_batch(device)
                al = aligner.align_batch(bpe_x, total_bytes=bytes_per_seq)
                xb = torch.from_numpy(al["byte_ids"]).to(device, non_blocking=True).reshape(
                    bpe_x.shape[0], blocks_per_seq, cfg.block_bytes
                )
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    loss, st = ncm.forward_blocks(xb, byte_rvq, n_loops=cfg.n_loops)
                    (loss / float(args.grad_accum)).backward()
                bpb_acc += float(st["elbo_bpb"].item()) / float(args.grad_accum)
                cbpb_acc += float(st["concept_nll_byte"].item() / math.log(2.0)) / float(args.grad_accum)
                bbpb_acc += float(st["byte_ce"].item() / math.log(2.0)) / float(args.grad_accum)

            torch.nn.utils.clip_grad_norm_(ncm.parameters(), args.grad_clip)
            opt.step()
            bytes_seen += bytes_per_step

            if step == 1 or step % args.log_every == 0 or step == total_steps:
                dt_s = max(1e-6, time.perf_counter() - t0)
                print(
                    f"  step={step:5d}/{total_steps} | +{bytes_seen / 1e6:6.1f}M B | R={cfg.n_loops} | "
                    f"elbo_bpb={bpb_acc:.4f} (concept={cbpb_acc:.3f} + byte={bbpb_acc:.3f}) | "
                    f"lr={lr_now:.2e} | {bytes_seen / dt_s / 1e3:6.1f}k B/s | {dt_s / 60:.1f}m",
                    flush=True,
                )

            if step % args.eval_every == 0 or step == total_steps:
                ev_r = evaluate_byte_ncm_domains(
                    ncm, byte_rvq, eval_data, aligner, device=device, n_loops=cfg.n_loops, blocks_per_seq=blocks_per_seq
                )
                ev_ext = evaluate_byte_ncm_domains(
                    ncm, byte_rvq, eval_data, aligner, device=device, n_loops=cfg.n_loops + 2, blocks_per_seq=blocks_per_seq
                )
                print(
                    f"  [EVAL BYTE-NCM step={step}] R={cfg.n_loops}: {ev_r['mean']} | "
                    f"R+2={cfg.n_loops + 2}: {ev_ext['mean']}",
                    flush=True,
                )
                for dn, dv in ev_r["domains"].items():
                    print(
                        f"    {dn:8s}: bpb={dv['elbo_bpb']} (con={dv['concept_bpb']} + byt={dv['byte_head_bpb']}) scales={dv['per_scale_ce']}",
                        flush=True,
                    )
                history.append({"step": step, "bytes": bytes_seen, f"R{cfg.n_loops}": ev_r, f"R{cfg.n_loops + 2}": ev_ext})
                ncm.save_safetensors_dir(run_dir / "ckpt_latest", extra={"step": step, "bytes": bytes_seen, "rvq_meta": rvq_meta})
    finally:
        loader.close()

    ood = evaluate_byte_ncm_ood_reasoning(ncm, byte_rvq, device=device, n_loops=cfg.n_loops)
    bench = benchmark_byte_ncm_vs_ar_decode(ncm, byte_rvq, device=device, n_loops=cfg.n_loops)
    samples = sample_byte_ncm_generations(ncm, byte_rvq, device, cfg.n_loops)
    elapsed = time.perf_counter() - t0

    print(f"  [OOD REASONING 160-prompt parallel byte gen] {ood}", flush=True)
    print(f"  [DECODE BENCHMARK Byte-NCM-8pass vs AR] {bench}", flush=True)
    for sname, stxt in samples.items():
        print(f"  [SAMPLE {sname}] {stxt}", flush=True)

    summary = {
        "stage": "byte_generator",
        "run_tag": args.run_tag,
        "params_M": round(tot_p / 1e6, 2),
        "n_loops": cfg.n_loops,
        "bytes_seen": bytes_seen,
        "elapsed_sec": round(elapsed, 1),
        "final_eval": history[-1] if history else {},
        "ood_reasoning_parallel": ood,
        "decode_benchmark": bench,
        "samples": samples,
        "history": history,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[STAGE 2 BYTE-NCM DONE] {args.run_tag} | {elapsed:.1f}s | saved={run_dir / 'ckpt_latest'}", flush=True)


# ---------------------------------------------------------------------------
# Stage 3: Unified Raw-Signal Vision <-> Byte-Concept EMA-JEPA
# ---------------------------------------------------------------------------


def _bpe_captions_to_byte_blocks(
    txt_bpe: torch.Tensor,
    aligner: BpeToByteAligner,
    block_bytes: int,
    device: torch.device,
) -> torch.Tensor:
    al = aligner.align_batch(txt_bpe, total_bytes=block_bytes)
    xb = torch.from_numpy(al["byte_ids"]).to(device)
    all_pad = (xb == BYTE_PAD_ID).all(dim=-1)
    if bool(all_pad.any()):
        xb[all_pad, 0] = BYTE_EOD_ID
    return xb.unsqueeze(1)  # [B, 1, block_bytes]


@torch.no_grad()
def evaluate_byte_vision_jepa(
    bridge: VisionNCMJepaBridge,
    ncm: RecurrentBlockByteNCM,
    byte_rvq: ByteMultiscaleRVQTokenizer,
    aligner: BpeToByteAligner,
    eval_batches: list[dict[str, np.ndarray]],
    previews: list[tuple[str, str]],
    *,
    device: torch.device,
    n_loops: int,
) -> dict[str, Any]:
    was_b, was_n = bridge.training, ncm.training
    bridge.eval()
    ncm.eval()
    byte_rvq.eval()
    use_bf16 = device.type == "cuda"

    bpb_r_l, bpb_s_l, byt_r_l, byt_s_l, r1_l, r5_l, vcos_l = [], [], [], [], [], [], []
    gen_previews: list[dict[str, str]] = []

    for b_i, raw in enumerate(eval_batches):
        imgs = torch.from_numpy(raw["images"]).to(device)
        x_blk = _bpe_captions_to_byte_blocks(torch.from_numpy(raw["txt_ids"]), aligner, ncm.cfg.block_bytes, device)
        perm = torch.roll(torch.arange(imgs.shape[0], device=device), shifts=1)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            pref, z_pyr, pred_c = bridge.encode_visual_prefix(imgs)
            _, st_r = ncm.forward_blocks(x_blk, byte_rvq, prefix_embeds=pref, n_loops=n_loops)
            _, st_s = ncm.forward_blocks(x_blk, byte_rvq, prefix_embeds=pref[perm], n_loops=n_loops)
            # Leak-free pure-text pass (prefix_embeds=None!) so V<->C JEPA & retrieval CANNOT echo the visual prefix!
            _, st_txt_only = ncm.forward_blocks(x_blk, byte_rvq, prefix_embeds=None, n_loops=n_loops)
            _, b_st = bridge.compute_bridge_losses(imgs, st_txt_only["h_blk_concepts"], pref, z_pyr, pred_c)

            z_txt = bridge.txt_to_jepa(st_txt_only["h_blk_concepts"])
            z_c = 0.5 * (z_txt[:, 0, :] + z_txt.mean(dim=1))
            sim = F.normalize(pred_c.float(), dim=-1) @ F.normalize(z_c.float(), dim=-1).t()
            lbl = torch.arange(imgs.shape[0], device=device)
            r1 = float((sim.argmax(dim=-1) == lbl).float().mean().item()) * 100.0
            top5 = sim.topk(min(5, imgs.shape[0]), dim=-1).indices
            r5 = float((top5 == lbl.unsqueeze(-1)).any(dim=-1).float().mean().item()) * 100.0

            if b_i == 0:
                n_show = min(3, imgs.shape[0])
                gen_b, _, _, _ = ncm.generate_byte_block_parallel(
                    byte_rvq, prefix_embeds=pref[:n_show], n_loops=n_loops, temperature=0.0, use_kv_cache=True, device=device
                )
                for s_idx in range(n_show):
                    src_n, ref_t = previews[s_idx] if s_idx < len(previews) else ("eval", "")
                    gen_previews.append(
                        {"src": src_n, "gen": decode_byte_ids(gen_b[s_idx]).replace("\n", " ")[:180], "ref": ref_t[:180]}
                    )

        bpb_r_l.append(float(st_r["elbo_bpb"].item()))
        bpb_s_l.append(float(st_s["elbo_bpb"].item()))
        byt_r_l.append(float(st_r["byte_ce"].item()))
        byt_s_l.append(float(st_s["byte_ce"].item()))
        r1_l.append(r1)
        r5_l.append(r5)
        vcos_l.append(float(b_st["vis_off_cos"]))

    if was_b:
        bridge.train()
    if was_n:
        ncm.train()

    br, bs_v = float(np.mean(bpb_r_l)), float(np.mean(bpb_s_l))
    tr, ts = float(np.mean(byt_r_l)), float(np.mean(byt_s_l))
    return {
        "elbo_bpb_real": round(br, 4),
        "elbo_bpb_shuf": round(bs_v, 4),
        "bpb_grounding_gap": round(bs_v - br, 4),
        "byte_ce_real": round(tr, 4),
        "byte_grounding_gap": round(ts - tr, 4),
        "ret_r1_pct": round(float(np.mean(r1_l)), 2),
        "ret_r5_pct": round(float(np.mean(r5_l)), 2),
        "vis_off_cos": round(float(np.mean(vcos_l)), 4),
        "previews": gen_previews,
    }


def run_stage_byte_vision_jepa(args: argparse.Namespace, tokenizer: Model1Tokenizer64K, device: torch.device) -> None:
    from experiments.seed_v0_cpt.train_vision_jepa import (
        DEFAULT_VISION_SOURCES,
        LABELLED_VISION_SOURCES,
        StreamingHFVisionLoader,
        build_vision_eval_batches,
        discover_vision_pools,
    )

    if args.byte_rvq_ckpt is None or args.byte_ncm_ckpt is None:
        raise ValueError("--byte-rvq-ckpt and --byte-ncm-ckpt are required for --stage byte_vision_jepa")
    byte_rvq, _ = ByteMultiscaleRVQTokenizer.load_safetensors_dir(args.byte_rvq_ckpt, device=device)
    byte_rvq.eval()
    for p in byte_rvq.parameters():
        p.requires_grad_(False)

    ncm, _ = RecurrentBlockByteNCM.load_safetensors_dir(args.byte_ncm_ckpt, device=device)
    aligner = BpeToByteAligner(tokenizer)
    vis_cfg = VisionJepaConfig(d_vis=384, n_vis_layers=6, n_vis_heads=6, d_jepa=192, mask_ratio=0.50)
    bridge = VisionNCMJepaBridge(vis_cfg, d_ncm=ncm.cfg.d_model).to(device)
    bp_tot, bp_trn = _count_params(bridge)
    print(f"[STAGE 3 VISION<->BYTE-NCM JEPA] bridge={bp_tot / 1e6:.2f}M (train={bp_trn / 1e6:.2f}M) | Byte-NCM R={ncm.cfg.n_loops}")

    sources = LABELLED_VISION_SOURCES if args.vision_mix == "labelled" else DEFAULT_VISION_SOURCES
    v_pools = discover_vision_pools(sources)
    eval_batches, previews, _ = build_vision_eval_batches(
        v_pools, tokenizer, image_size=args.image_size, n_vis_tokens=64, max_text_len=80,
        eval_size=128, batch_size=64, cache_dir=args.vision_cache_dir,
    )
    v_loader = StreamingHFVisionLoader(
        v_pools, tokenizer, image_size=args.image_size, n_vis_tokens=64, max_text_len=80,
        batch_size=args.batch_size, seed=args.seed, decode_workers=12, cache_dir=args.vision_cache_dir,
    )

    opt_bridge = _build_adamw([bridge], lr=args.lr, weight_decay=args.weight_decay, device=device)
    opt_ncm = _build_adamw([ncm], lr=args.lr * 0.25, weight_decay=args.weight_decay, device=device)
    use_bf16 = device.type == "cuda"
    total_steps = int(args.vision_steps)
    warmup_steps = min(100, max(10, total_steps // 10))
    run_dir = Path(args.work_dir) / "runs" / args.run_tag
    run_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    history: list[dict[str, Any]] = []
    ev0 = evaluate_byte_vision_jepa(
        bridge, ncm, byte_rvq, aligner, eval_batches, previews, device=device, n_loops=ncm.cfg.n_loops
    )
    print(f"  [EVAL VIS-BYTE-NCM step=0] { {k: v for k, v in ev0.items() if k != 'previews'} }", flush=True)

    try:
        for step in range(1, total_steps + 1):
            sc = cosine_warmup_scale(step - 1, total_steps, warmup_steps, min_ratio=0.1)
            _set_lr(opt_bridge, args.lr * sc)
            _set_lr(opt_ncm, args.lr * 0.25 * sc)
            opt_bridge.zero_grad(set_to_none=True)
            opt_ncm.zero_grad(set_to_none=True)

            batch = v_loader.next_batch(device)
            imgs = batch["images"]
            x_blk = _bpe_captions_to_byte_blocks(batch["txt_ids"], aligner, ncm.cfg.block_bytes, device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                pref, z_pyr, pred_c = bridge.encode_visual_prefix(imgs)
                ncm_loss, st = ncm.forward_blocks(x_blk, byte_rvq, prefix_embeds=pref, n_loops=ncm.cfg.n_loops)
                # Leak-free pure-text concepts (prefix_embeds=None) prevent visual self-echo in V<->C JEPA!
                with torch.no_grad():
                    _, st_txt_only = ncm.forward_blocks(x_blk, byte_rvq, prefix_embeds=None, n_loops=ncm.cfg.n_loops)
                br_loss, b_st = bridge.compute_bridge_losses(
                    imgs, st_txt_only["h_blk_concepts"].detach(), pref, z_pyr, pred_c
                )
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
                    f"elbo_bpb={float(st['elbo_bpb'].item()):.3f} | byte_ce={float(st['byte_ce'].item()):.3f} | "
                    f"ijepa={b_st['img_jepa']:.3f} | v2c={b_st['v2c']:.3f} | nce={b_st['nce']:.3f} | "
                    f"vcos={b_st['vis_off_cos']:.3f} | {imgs_seen / dt_s:5.1f} img/s | {dt_s / 60:.1f}m",
                    flush=True,
                )

            if step % args.eval_every == 0 or step == total_steps:
                ev = evaluate_byte_vision_jepa(
                    bridge, ncm, byte_rvq, aligner, eval_batches, previews, device=device, n_loops=ncm.cfg.n_loops
                )
                print(f"  [EVAL VIS-BYTE-NCM step={step}] { {k: v for k, v in ev.items() if k != 'previews'} }", flush=True)
                for p_i, pv in enumerate(ev["previews"]):
                    print(f"    sample[{p_i}] ({pv['src']})\n      GEN: {pv['gen']}\n      REF: {pv['ref']}", flush=True)
                history.append({"step": step, "imgs": step * args.batch_size, "eval": ev})
                bridge.save_safetensors_dir(run_dir / "ckpt_latest")
                ncm.save_safetensors_dir(run_dir / "ckpt_latest")
    finally:
        v_loader.close()

    elapsed = time.perf_counter() - t0
    summary = {
        "stage": "byte_vision_jepa",
        "run_tag": args.run_tag,
        "steps": total_steps,
        "elapsed_sec": round(elapsed, 1),
        "baseline": ev0,
        "final_eval": history[-1]["eval"] if history else ev0,
        "history": history,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[STAGE 3 VIS-BYTE-NCM DONE] {args.run_tag} | {elapsed:.1f}s | saved={run_dir / 'ckpt_latest'}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Teacher-Taught Byte-Level Multiscale NCM + Deep Recurrent Depth + Vision JEPA")
    p.add_argument("--stage", type=str, choices=["byte_rvq", "byte_generator", "byte_vision_jepa"], required=True)
    p.add_argument("--run-tag", type=str, required=True)
    p.add_argument("--tokenizer-dir", type=Path, default=Path("/content/checkpoints/model1-seed-ckpt/tokenizer"))
    p.add_argument(
        "--teacher-ckpt",
        type=Path,
        default=Path("/content/checkpoints/model1-seed-ckpt/checkpoints/seed-v0-d512-tier1-cpt1b-v2"),
    )
    p.add_argument("--no-teacher", action="store_true", help="Disable Teacher distillation (Raw-Byte control arm)")
    p.add_argument("--w-teacher-sem", type=float, default=1.0)
    p.add_argument("--w-teacher-boundary", type=float, default=0.25)
    p.add_argument("--work-dir", type=Path, default=Path("/content/osai_cpt"))
    p.add_argument("--cache-dir", type=Path, default=Path("/content/osai_cpt/hf_cache"))
    p.add_argument("--vision-cache-dir", type=Path, default=Path("/content/osai_cpt/hf_vision_cache"))
    p.add_argument("--byte-rvq-ckpt", type=Path, default=None)
    p.add_argument("--byte-ncm-ckpt", type=Path, default=None)
    p.add_argument("--target-bytes", type=int, default=120_000_000)
    p.add_argument("--seq-len", type=int, default=512, help="BPE loader seq_len (expanded to raw UTF-8 bytes)")
    p.add_argument("--block-bytes", type=int, default=256)
    p.add_argument("--blocks-per-seq", type=int, default=6)
    p.add_argument("--scales", type=str, default="1,2,4,8,16,32,64")
    p.add_argument("--quant-mode", type=str, choices=["fsq", "ema"], default="fsq")
    p.add_argument("--compile", action="store_true", help="torch.compile enc/dec stacks for Blackwell speedup")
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
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--eval-tokens-per-domain", type=int, default=65536)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--vision-steps", type=int, default=800)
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
    if args.stage == "byte_rvq":
        run_stage_byte_rvq(args, tokenizer, device)
    elif args.stage == "byte_generator":
        run_stage_byte_generator(args, tokenizer, device)
    else:
        run_stage_byte_vision_jepa(args, tokenizer, device)


if __name__ == "__main__":
    main()
