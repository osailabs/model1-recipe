"""3-Node Async Off-Policy RLVR Trainer (Weighted RFT + Length-Normalized DPO + RPO + KL Anchor).

Designed for the heterogeneous ``Blackhole p150a + RTX 5070 + H200`` loop:
1. ``devbox`` (Tenstorrent Blackhole ``p150a``) serves ``OSAI-Kernel-1`` over OpenAI HTTP API.
2. Local RTX 5070 (``sm_120``, zero model weights in VRAM) runs parallel ``KernelGymVerifier``
   exams via ``api_exam_runner.py`` and streams ``rft_winners.jsonl``, ``multiturn_comebacks.jsonl``,
   and ``dpo_pairs.jsonl``.
3. Cloudrift ``H200 NVL (141 GB HBM3e)`` runs this trainer to apply verified off-policy
   Weighted RFT + Length-Normalized DPO/RPO updates with a frozen ``pi_ref`` KL anchor, saves
   ``v_{k+1}``, uploads privately to HF, and optionally triggers Blackhole ``POST /admin/reload``.

CPU-safe: imports ``torch`` lazily inside ``main()`` / helpers so repo layering & CPU tests pass.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AsyncSample:
    """One off-policy RLVR training item (either a DPO preference pair or a weighted RFT trajectory)."""

    kind: str  # "dpo_pair" | "rft_winner" | "multiturn_comeback" | "sft_anchor"
    weight: float
    # For single-trajectory items (rft_winner, multiturn_comeback, sft_anchor):
    segments: list[tuple[str, bool]] | None = None
    # For DPO pairs:
    prompt: str = ""
    chosen: str = ""
    rejected: str = ""
    reward_margin: float = 0.0


def load_async_rlvr_bundle(
    exam_dirs: list[Path],
    *,
    anchor_jsonl: list[Path] | None = None,
    anchor_count: int = 120,
    rft_weight: float = 1.0,
    comeback_weight: float = 1.5,
    anchor_weight: float = 0.5,
    min_dpo_margin: float = 0.10,
    seed: int = 42,
) -> list[AsyncSample]:
    """Load and deduplicate winners, multi-turn comebacks, DPO pairs, and optional anchor SFT."""
    rng = random.Random(seed)
    samples: list[AsyncSample] = []
    seen_sigs: set[str] = set()

    def _add_unique(sig: str, sample: AsyncSample) -> bool:
        if sig in seen_sigs:
            return False
        seen_sigs.add(sig)
        samples.append(sample)
        return True

    for ed in exam_dirs:
        # 1. RFT winners
        p_win = ed / "rft_winners.jsonl"
        if p_win.exists():
            with p_win.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    raw_segs = obj.get("segments")
                    if not isinstance(raw_segs, list) or not raw_segs:
                        continue
                    segs = [(str(s[0]), bool(s[1])) for s in raw_segs]
                    rec_w = max(0.35, min(3.0, float(obj.get("weight", 1.0)) * rft_weight))
                    sig = f"win::{obj.get('task_id', '')}::{segs[-1][0][:200]}"
                    _add_unique(sig, AsyncSample(kind="rft_winner", weight=rec_w, segments=segs))

        # 2. Multi-turn comebacks (Turn 1 fail -> Turn k pass!)
        p_cb = ed / "multiturn_comebacks.jsonl"
        if p_cb.exists():
            with p_cb.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    raw_segs = obj.get("segments")
                    if not isinstance(raw_segs, list) or not raw_segs:
                        continue
                    segs = [(str(s[0]), bool(s[1])) for s in raw_segs]
                    rec_w = max(0.5, min(3.5, float(obj.get("weight", 1.0)) * comeback_weight))
                    sig = f"cb::{obj.get('task_id', '')}::{segs[-1][0][:200]}"
                    _add_unique(sig, AsyncSample(kind="multiturn_comeback", weight=rec_w, segments=segs))

        # 3. Same-prompt DPO preference pairs
        p_dpo = ed / "dpo_pairs.jsonl"
        if p_dpo.exists():
            with p_dpo.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    margin = float(obj.get("reward_margin", 0.0))
                    if margin < min_dpo_margin:
                        continue
                    prompt = str(obj.get("prompt", ""))
                    chosen = str(obj.get("chosen", ""))
                    rejected = str(obj.get("rejected", ""))
                    if not prompt or not chosen or not rejected or chosen == rejected:
                        continue
                    w = max(0.5, min(2.0, 0.5 + margin))
                    sig = f"dpo::{obj.get('task_id', '')}::{chosen[:120]}::{rejected[:120]}"
                    _add_unique(
                        sig,
                        AsyncSample(
                            kind="dpo_pair",
                            weight=w,
                            prompt=prompt,
                            chosen=chosen,
                            rejected=rejected,
                            reward_margin=margin,
                        ),
                    )

    # 4. Optional anti-forgetting verified anchor replay (e.g. EXP-0088 verified subset)
    if anchor_jsonl and anchor_count > 0:
        anchor_pool: list[AsyncSample] = []
        for ap in anchor_jsonl:
            if not ap.exists():
                continue
            with ap.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    raw_segs = obj.get("segments")
                    if not isinstance(raw_segs, list) or not raw_segs:
                        continue
                    segs = [(str(s[0]), bool(s[1])) for s in raw_segs]
                    anchor_pool.append(AsyncSample(kind="sft_anchor", weight=anchor_weight, segments=segs))
        rng.shuffle(anchor_pool)
        samples.extend(anchor_pool[:anchor_count])

    return samples


def _encode_segments(tok: Any, segs: list[tuple[str, bool]], eos_id: int) -> tuple[list[int], list[int]]:
    ids: list[int] = []
    mask: list[int] = []
    for si, (txt, is_asst) in enumerate(segs):
        piece = [int(x) for x in tok.encode(txt, add_special_tokens=(si == 0))]
        ids.extend(piece)
        mask.extend([1 if is_asst else 0] * len(piece))
    ids.append(eos_id)
    mask.append(1)
    return ids, mask


def compute_decoupled_dpo_rpo_grads(
    *,
    w_mean: float,
    l_mean: float,
    ref_w_mean: float,
    ref_l_mean: float,
    beta: float,
    rpo_alpha: float,
) -> tuple[float, float, float, float]:
    """Compute exact (loss_val, dL/dw_mean, dL/dl_mean, margin_delta) for Length-Normalized DPO + RPO.

    Decoupling the chosen/rejected backward passes via these exact scalar chain-rule weights keeps
    only a single forward graph live at a time, cutting peak VRAM in half and preserving per-forward
    ``model._ctx`` hooks cleanly under non-reentrant gradient checkpointing.
    """
    dw = w_mean - ref_w_mean
    dl = l_mean - ref_l_mean
    margin_delta = dw - dl
    z = beta * margin_delta
    # Numerically stable softplus(-z) = -log(sigmoid(z)) and sigmoid(-z) = 1 - sigmoid(z)
    if z >= 0.0:
        loss_dpo = math.log1p(math.exp(-min(z, 60.0)))
        sig_neg_z = math.exp(-min(z, 60.0)) / (1.0 + math.exp(-min(z, 60.0)))
    else:
        ez = math.exp(max(z, -60.0))
        loss_dpo = -z + math.log1p(ez)
        sig_neg_z = 1.0 / (1.0 + ez)
    loss_rpo = -rpo_alpha * w_mean
    loss_val = loss_dpo + loss_rpo
    grad_w = -beta * sig_neg_z - rpo_alpha
    grad_l = beta * sig_neg_z
    return loss_val, grad_w, grad_l, margin_delta


def trigger_blackhole_reload(reload_url: str, model_dir: str, cache_dir: str | None = None) -> dict[str, Any]:
    """Notify ``serve_openai.py`` on ``devbox`` to hot-reload the updated checkpoint."""
    payload: dict[str, Any] = {"model_dir": model_dir}
    if cache_dir:
        payload["cache_dir"] = cache_dir
    req = urllib.request.Request(
        reload_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180.0) as resp:
        return dict(json.loads(resp.read().decode("utf-8")))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="3-Node Async Off-Policy RLVR (Weighted RFT + DPO/RPO + KL Anchor)")
    ap.add_argument("--run-name", type=str, required=True)
    ap.add_argument("--ckpt-dir", type=Path, required=True, help="Current policy checkpoint dir")
    ap.add_argument("--ref-ckpt-dir", type=Path, default=None, help="Frozen reference checkpoint (defaults to --ckpt-dir)")
    ap.add_argument("--exam-dirs", type=Path, nargs="+", required=True, help="Output dirs from api_exam_runner.py")
    ap.add_argument("--anchor-jsonl", type=Path, nargs="*", default=[], help="Optional verified anchor JSONL(s)")
    ap.add_argument("--anchor-count", type=int, default=80)
    ap.add_argument("--out-ckpt-dir", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, default=Path.home() / "runs" / "osai_kernel1_async_rlvr")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--warmup-frac", type=float, default=0.10)
    ap.add_argument("--dpo-beta", type=float, default=0.15)
    ap.add_argument("--rpo-alpha", type=float, default=0.35, help="Positive NLL weight on DPO chosen completions")
    ap.add_argument("--rft-weight", type=float, default=1.0)
    ap.add_argument("--comeback-weight", type=float, default=1.5)
    ap.add_argument("--anchor-weight", type=float, default=0.5)
    ap.add_argument("--kl-coef", type=float, default=0.04)
    ap.add_argument("--max-kl-guard", type=float, default=0.80)
    ap.add_argument("--min-dpo-margin", type=float, default=0.10)
    ap.add_argument("--max-seq-len", type=int, default=4608)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--upload-repo", type=str, default="")
    ap.add_argument("--upload-subdir", type=str, default="")
    ap.add_argument("--reload-url", type=str, default="", help="Optional http://devbox:8000/admin/reload")
    ap.add_argument("--reload-model-dir", type=str, default="")
    ap.add_argument("--reload-cache-dir", type=str, default="")
    args = ap.parse_args(argv)

    import torch
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer

    from experiments.inkling2_graft.fast_inkling2 import FusedStochasticBF16FactoredAdamW
    from experiments.inkling2_graft.modeling_osai_inkling2_graft import (
        OSAIInkling2GraftedForCausalLM,
    )
    from experiments.osai_kernel1.train_kernel_grpo import _compute_sequence_token_logps

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = args.work_dir / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    raw_samples = load_async_rlvr_bundle(
        args.exam_dirs,
        anchor_jsonl=args.anchor_jsonl,
        anchor_count=args.anchor_count,
        rft_weight=args.rft_weight,
        comeback_weight=args.comeback_weight,
        anchor_weight=args.anchor_weight,
        min_dpo_margin=args.min_dpo_margin,
        seed=args.seed,
    )
    by_kind: dict[str, int] = {}
    for s in raw_samples:
        by_kind[s.kind] = by_kind.get(s.kind, 0) + 1
    print(f"=== Async Off-Policy RLVR ({args.run_name}) ===", flush=True)
    print(f"Loaded {len(raw_samples)} items: {by_kind}", flush=True)
    if not raw_samples:
        raise RuntimeError("No valid training items found in --exam-dirs / --anchor-jsonl.")

    tok = AutoTokenizer.from_pretrained(args.ckpt_dir)
    eos_id = int(tok.eos_token_id if tok.eos_token_id is not None else 199999)

    # Encode all items and filter by max_seq_len
    encoded_items: list[dict[str, Any]] = []
    n_dropped = 0
    for s in raw_samples:
        if s.kind == "dpo_pair":
            w_ids, w_mask = _encode_segments(tok, [(s.prompt, False), (s.chosen, True)], eos_id)
            l_ids, l_mask = _encode_segments(tok, [(s.prompt, False), (s.rejected, True)], eos_id)
            if (
                len(w_ids) <= args.max_seq_len
                and len(l_ids) <= args.max_seq_len
                and sum(w_mask[1:]) > 0
                and sum(l_mask[1:]) > 0
            ):
                encoded_items.append(
                    {
                        "kind": "dpo_pair",
                        "weight": s.weight,
                        "w_ids": w_ids,
                        "w_mask": w_mask,
                        "l_ids": l_ids,
                        "l_mask": l_mask,
                    }
                )
            else:
                n_dropped += 1
        else:
            assert s.segments is not None
            ids, mask = _encode_segments(tok, s.segments, eos_id)
            if len(ids) <= args.max_seq_len and sum(mask[1:]) > 0:
                encoded_items.append({"kind": s.kind, "weight": s.weight, "ids": ids, "mask": mask})
            else:
                n_dropped += 1

    print(f"Encoded {len(encoded_items)} items (dropped {n_dropped} > {args.max_seq_len} tok).", flush=True)
    if not encoded_items:
        raise RuntimeError("All items exceeded --max-seq-len.")

    # Phase A: Precompute frozen reference log-probs once so backward pass needs only 1 model in VRAM
    ref_dir = args.ref_ckpt_dir if args.ref_ckpt_dir is not None else args.ckpt_dir
    t0 = time.perf_counter()
    print(f"[REF] Precomputing frozen pi_ref log-probs from {ref_dir}...", flush=True)
    ref_model = OSAIInkling2GraftedForCausalLM.load_grafted_checkpoint(
        ref_dir, device=device, experts_implementation="grouped_mm"
    )
    ref_model.eval()
    with torch.no_grad():
        for item in encoded_items:
            if item["kind"] == "dpo_pair":
                w_t = torch.tensor([item["w_ids"]], device=device, dtype=torch.long)
                l_t = torch.tensor([item["l_ids"]], device=device, dtype=torch.long)
                w_m = torch.tensor([item["w_mask"][1:]], device=device, dtype=torch.float32)
                l_m = torch.tensor([item["l_mask"][1:]], device=device, dtype=torch.float32)
                ref_w = _compute_sequence_token_logps(ref_model, w_t, need_grad=False)
                ref_l = _compute_sequence_token_logps(ref_model, l_t, need_grad=False)
                item["ref_w_mean"] = float(((ref_w * w_m).sum() / w_m.sum().clamp_min(1.0)).item())
                item["ref_l_mean"] = float(((ref_l * l_m).sum() / l_m.sum().clamp_min(1.0)).item())
                if hasattr(ref_model, "_ctx"):
                    ref_model._ctx.clear()
            else:
                ids_t = torch.tensor([item["ids"]], device=device, dtype=torch.long)
                ref_lp = _compute_sequence_token_logps(ref_model, ids_t, need_grad=False)
                item["ref_logp"] = ref_lp.detach().cpu()
                if hasattr(ref_model, "_ctx"):
                    ref_model._ctx.clear()
    print(f"[REF] Done precomputing {len(encoded_items)} ref log-probs in {time.perf_counter() - t0:.1f}s.", flush=True)

    # Reuse weights directly if ref_dir == ckpt_dir, else swap to policy weights
    if ref_dir.resolve() == args.ckpt_dir.resolve():
        model = ref_model
    else:
        del ref_model
        torch.cuda.empty_cache()
        model = OSAIInkling2GraftedForCausalLM.load_grafted_checkpoint(
            args.ckpt_dir, device=device, experts_implementation="grouped_mm"
        )

    if hasattr(model.base, "gradient_checkpointing_enable"):
        model.base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    pgs = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lr, "weight_decay": 0.01}]
    opt = FusedStochasticBF16FactoredAdamW(pgs, betas=(0.9, 0.95), weight_decay=0.01, seed=args.seed, cautious_wd=True)

    steps_per_epoch = max(1, math.ceil(len(encoded_items) / float(args.grad_accum)))
    total_opt_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = max(1, round(total_opt_steps * float(args.warmup_frac)))
    step = 0
    kl_aborted = False
    log_f = (run_dir / "async_rlvr_metrics.jsonl").open("w", encoding="utf-8")

    for ep in range(1, args.epochs + 1):
        if kl_aborted:
            break
        rng.shuffle(encoded_items)
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        kl_acc = 0.0
        dpo_hits = 0
        dpo_cnt = 0
        n_mb = 0
        n_total_ep = len(encoded_items)

        for idx_item, item in enumerate(encoded_items):
            rem_in_bucket = min(args.grad_accum, n_total_ep - (idx_item - n_mb))
            bucket_denom = float(max(1, rem_in_bucket))
            model.train()
            if item["kind"] == "dpo_pair":
                w_t = torch.tensor([item["w_ids"]], device=device, dtype=torch.long)
                l_t = torch.tensor([item["l_ids"]], device=device, dtype=torch.long)
                w_m = torch.tensor([item["w_mask"][1:]], device=device, dtype=torch.float32)
                l_m = torch.tensor([item["l_mask"][1:]], device=device, dtype=torch.float32)

                # Pass 1 (no_grad): obtain exact l_mean value cleanly before any checkpointed backward
                with torch.no_grad():
                    lp_l_det = _compute_sequence_token_logps(model, l_t, need_grad=False)
                    l_mean_val = float(((lp_l_det * l_m).sum() / l_m.sum().clamp_min(1.0)).item())
                    if hasattr(model, "_ctx"):
                        model._ctx.clear()

                # Pass 2 (chosen grad): forward + immediate decoupled backward (1 live graph only)
                lp_w = _compute_sequence_token_logps(model, w_t, need_grad=True)
                w_mean = (lp_w * w_m).sum() / w_m.sum().clamp_min(1.0)
                w_mean_val = float(w_mean.item())
                loss_base, grad_w_base, grad_l_base, margin_delta = compute_decoupled_dpo_rpo_grads(
                    w_mean=w_mean_val,
                    l_mean=l_mean_val,
                    ref_w_mean=float(item["ref_w_mean"]),
                    ref_l_mean=float(item["ref_l_mean"]),
                    beta=float(args.dpo_beta),
                    rpo_alpha=float(args.rpo_alpha),
                )
                w_scale = float(item["weight"]) / bucket_denom
                (w_mean * (grad_w_base * w_scale)).backward()
                if hasattr(model, "_ctx"):
                    model._ctx.clear()

                # Pass 3 (rejected grad): forward + immediate decoupled backward (1 live graph only)
                lp_l = _compute_sequence_token_logps(model, l_t, need_grad=True)
                l_mean = (lp_l * l_m).sum() / l_m.sum().clamp_min(1.0)
                (l_mean * (grad_l_base * w_scale)).backward()
                if hasattr(model, "_ctx"):
                    model._ctx.clear()

                loss_acc += float(loss_base * float(item["weight"]))
                kl_acc += abs(w_mean_val - float(item["ref_w_mean"]))
                dpo_cnt += 1
                if margin_delta > 0.0:
                    dpo_hits += 1
            else:
                ids_t = torch.tensor([item["ids"]], device=device, dtype=torch.long)
                mask_t = torch.tensor([item["mask"][1:]], device=device, dtype=torch.float32)
                ref_lp = item["ref_logp"].to(device=device, dtype=torch.float32)

                cur_lp = _compute_sequence_token_logps(model, ids_t, need_grad=True)
                nll = -(cur_lp * mask_t).sum() / mask_t.sum().clamp_min(1.0)
                # Clamped k3 KL penalty to anchor against pi_ref
                delta = (ref_lp - cur_lp).clamp(-10.0, 10.0)
                kl_tok = (torch.exp(delta) - delta - 1.0).clamp(0.0, 100.0)
                kl_mean = (kl_tok * mask_t).sum() / mask_t.sum().clamp_min(1.0)
                loss = (nll + float(args.kl_coef) * kl_mean) * float(item["weight"])
                (loss / bucket_denom).backward()
                if hasattr(model, "_ctx"):
                    model._ctx.clear()

                loss_acc += float(nll.item())
                kl_acc += float(kl_mean.item())

            n_mb += 1
            is_last_item = idx_item == (n_total_ep - 1)
            if n_mb >= args.grad_accum or is_last_item:
                step += 1
                mean_kl = kl_acc / float(n_mb)
                if mean_kl > float(args.max_kl_guard):
                    print(
                        f"  [KL GUARD TRIGGERED at step={step}] mean_kl={mean_kl:.4f} > {args.max_kl_guard}; stopping cleanly!",
                        flush=True,
                    )
                    opt.zero_grad(set_to_none=True)
                    kl_aborted = True
                    break

                if step <= warmup_steps:
                    lr_cur = args.lr * (float(step) / float(warmup_steps))
                else:
                    prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
                    lr_cur = args.lr * (0.10 + 0.45 * (1.0 + math.cos(math.pi * min(1.0, prog))))
                for pg in opt.param_groups:
                    pg["lr"] = lr_cur
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                opt.step()
                opt.zero_grad(set_to_none=True)

                rec = {
                    "epoch": ep,
                    "step": step,
                    "loss": round(loss_acc / n_mb, 4),
                    "kl": round(mean_kl, 4),
                    "dpo_acc": round(dpo_hits / dpo_cnt, 4) if dpo_cnt > 0 else None,
                    "grad_norm": round(gn, 3),
                    "lr": round(lr_cur, 8),
                    "vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                }
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
                if step == 1 or step % 5 == 0 or step == total_opt_steps:
                    print(
                        f"  [ASYNC-RLVR ep={ep} step={step:3d}/{total_opt_steps}] loss={rec['loss']:.4f} "
                        f"kl={rec['kl']:.4f} dpo_acc={rec['dpo_acc']} gn={rec['grad_norm']:.2f} "
                        f"lr={rec['lr']:.2e} vram={rec['vram_gb']:.1f}GB",
                        flush=True,
                    )
                loss_acc = 0.0
                kl_acc = 0.0
                dpo_hits = 0
                dpo_cnt = 0
                n_mb = 0

    log_f.close()
    if args.out_ckpt_dir.exists():
        shutil.rmtree(args.out_ckpt_dir)
    model.save_grafted_checkpoint(args.out_ckpt_dir, tok)
    shutil.copy2(
        Path(__file__).resolve().parents[1] / "inkling2_graft" / "modeling_osai_inkling2_graft.py",
        args.out_ckpt_dir / "modeling_osai_inkling2_graft.py",
    )

    hf_sha = ""
    if args.upload_repo and args.upload_subdir:
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        api = HfApi(token=token)
        api.upload_folder(
            folder_path=str(args.out_ckpt_dir),
            repo_id=args.upload_repo,
            path_in_repo=args.upload_subdir,
            repo_type="model",
            commit_message=f"Upload {args.run_name} ({len(encoded_items)} async RLVR items, steps={step})",
        )
        hf_sha = str(api.model_info(args.upload_repo).sha)

    reload_resp: dict[str, Any] | None = None
    if args.reload_url and args.reload_model_dir:
        reload_resp = trigger_blackhole_reload(
            args.reload_url, args.reload_model_dir, args.reload_cache_dir or None
        )

    report = {
        "run_name": args.run_name,
        "counts_by_kind": by_kind,
        "n_encoded": len(encoded_items),
        "steps": step,
        "kl_aborted": kl_aborted,
        "wall_minutes": round((time.perf_counter() - t0) / 60.0, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "out_ckpt": str(args.out_ckpt_dir),
        "hf_sha": hf_sha,
        "blackhole_reload": reload_resp,
    }
    (run_dir / "async_rlvr_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== ASYNC OFF-POLICY RLVR COMPLETE ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
