"""High-throughput Blackwell GPU generator, deterministic verifier & HF publisher for RFC 0001.

Synthesizes the 5-pillar STEM-in-Plain-English warming corpus (`prose`, `math`, `code`, `science`,
`logic` across `T0/T1/T2`), runs 100% deterministic verification (`math` rational match, `code` AST +
step-guarded sandboxed unit tests, `logic` exact conclusion + zero-distractor check, anti-slop
hygiene), applies BLAKE2b + 64-hash MinHash LSH near-deduplication, writes Zstd Parquet `train/` &
`val/` shards, supports both `vllm` (continuous PagedAttention batching + prefix caching) and
`transformers` backends with incremental `--resume`, optionally runs a non-destructive diagnostic
comparison against `TinyStories` via `OSAILABS/model1-quality-classifier-v1`, and uploads privately
to `OSAILABS/model1-primer-v1`.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from experiments.byte_patch_ncm.primer_gen.mod_arith import build_mod_arith_seed_batch
from experiments.byte_patch_ncm.primer_gen.seeds import PrimerSeed, build_seed_batch
from experiments.byte_patch_ncm.primer_gen.verify import (
    MinHashDeduper,
    VerifyResult,
    verify_document,
)

PRIMER_SCHEMA = pa.schema(
    [
        ("doc_id", pa.string()),
        ("pillar", pa.string()),
        ("difficulty_tier", pa.string()),
        ("topic", pa.string()),
        ("verified", pa.bool_()),
        ("text", pa.string()),
        ("n_bytes", pa.int32()),
        ("n_chars", pa.int32()),
        ("generator_model", pa.string()),
    ]
)

DEFAULT_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
DEFAULT_HF_REPO = "OSAILABS/model1-primer-v1"
CLASSIFIER_REPO = "OSAILABS/model1-quality-classifier-v1"
CLASSIFIER_REV = "b9c962ab908082aa404f492c7386c231d82dda49"


def _is_val_doc(doc_id: str, val_mod: int = 100) -> bool:
    if val_mod <= 0:
        return False
    d = hashlib.blake2b(doc_id.encode("utf-8"), digest_size=8).digest()
    return (int.from_bytes(d, "little") % val_mod) == 0


def _empty_buf() -> dict[str, list[Any]]:
    return {f.name: [] for f in PRIMER_SCHEMA}


def _flush_shard(buf: dict[str, list[Any]], out_dir: Path, shard_idx: int) -> tuple[Path | None, int]:
    if not buf["text"]:
        return None, shard_idx
    out_dir.mkdir(parents=True, exist_ok=True)
    sp = out_dir / f"shard_{shard_idx:05d}.parquet"
    tmp = sp.with_suffix(".parquet.tmp")
    pq.write_table(
        pa.table(buf, schema=PRIMER_SCHEMA),
        tmp,
        compression="zstd",
        compression_level=3,
    )
    tmp.replace(sp)
    for vals in buf.values():
        vals.clear()
    return sp, shard_idx + 1


class _VllmGenerator:
    """Continuous-batching PagedAttention generator backed by vLLM."""

    def __init__(
        self,
        model_id: str,
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        gpu_memory_utilization: float = 0.90,
        max_model_len: int = 1024,
        max_num_seqs: int = 2048,
        max_num_batched_tokens: int = 32768,
        attn_backend: str = "TRITON_ATTN",
    ) -> None:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        self.tok = AutoTokenizer.from_pretrained(model_id)
        llm_kwargs: dict[str, Any] = {
            "model": model_id,
            "dtype": "bfloat16",
            "gpu_memory_utilization": float(gpu_memory_utilization),
            "max_model_len": int(max_model_len),
            "max_num_seqs": int(max_num_seqs),
            "max_num_batched_tokens": int(max_num_batched_tokens),
            "enable_prefix_caching": True,
            "disable_log_stats": True,
        }
        if attn_backend and attn_backend.lower() != "auto":
            from vllm.config import AttentionConfig
            from vllm.v1.attention.backends.registry import AttentionBackendEnum

            llm_kwargs["attention_config"] = AttentionConfig(
                backend=AttentionBackendEnum[attn_backend.upper()]
            )
        self.llm = LLM(**llm_kwargs)
        self.sampling = SamplingParams(
            temperature=float(temperature),
            top_p=float(top_p),
            max_tokens=int(max_new_tokens),
        )

    def generate_batch(self, seeds: list[PrimerSeed]) -> list[str]:
        prompts = [
            self.tok.apply_chat_template(
                [{"role": "user", "content": s.prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for s in seeds
        ]
        outputs = self.llm.generate(prompts, self.sampling, use_tqdm=False)
        return [o.outputs[0].text if o.outputs else "" for o in outputs]

    def close(self) -> None:
        import gc

        import torch

        try:
            eng = getattr(self.llm, "llm_engine", None)
            ec = getattr(eng, "engine_core", None)
            if ec is not None and hasattr(ec, "shutdown"):
                ec.shutdown()
        except Exception:
            pass
        del self.llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class _TransformersGenerator:
    """Length-sorted batched SDPA BF16 fallback generator using `transformers`."""

    def __init__(
        self,
        model_id: str,
        *,
        device: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=torch.bfloat16 if device == "cuda" else torch.float32,
                attn_implementation="sdpa",
            )
            .to(device)
            .eval()
        )

    def generate_batch(self, seeds: list[PrimerSeed]) -> list[str]:
        import torch

        formatted = [
            self.tok.apply_chat_template(
                [{"role": "user", "content": s.prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for s in seeds
        ]
        order = sorted(range(len(seeds)), key=lambda i: len(formatted[i]))
        prompts_ord = [formatted[i] for i in order]
        inp = self.tok(prompts_ord, return_tensors="pt", padding=True).to(self.device)
        prompt_w = int(inp["input_ids"].shape[1])
        with torch.no_grad():
            out = self.model.generate(
                **inp,
                max_new_tokens=self.max_new_tokens,
                do_sample=True,
                temperature=self.temperature,
                top_p=self.top_p,
                use_cache=True,
                pad_token_id=int(self.tok.pad_token_id),
            )
        decoded_ord = self.tok.batch_decode(out[:, prompt_w:], skip_special_tokens=True)
        res = [""] * len(seeds)
        for idx, txt in zip(order, decoded_ord, strict=True):
            res[idx] = txt
        return res

    def close(self) -> None:
        import gc

        import torch

        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_diagnostic_classifier_audit(
    train_shards: list[Path],
    *,
    max_primer_docs: int = 1500,
    max_tinystories_docs: int = 800,
    device: str = "cuda",
) -> dict[str, Any]:
    """Non-destructive diagnostic comparison of generated primer vs TinyStories using OSAI classifier."""
    import torch
    from huggingface_hub import HfApi, hf_hub_download

    mod_path = hf_hub_download(
        repo_id=CLASSIFIER_REPO,
        filename="modeling_quality_classifier.py",
        revision=CLASSIFIER_REV,
    )
    spec = importlib.util.spec_from_file_location("osailabs_quality_classifier", mod_path)
    assert spec is not None and spec.loader is not None
    cmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cmod)
    cmodel, enc, _, _ = cmod.load_from_hf(
        repo_id=CLASSIFIER_REPO, revision=CLASSIFIER_REV, device=device
    )

    def _score_texts(texts: list[str]) -> dict[str, float]:
        rows, lens = [], []
        for t in texts:
            toks = enc.encode(t[:6500], disallowed_special=())
            tl = min(len(toks), 512)
            if tl < 24:
                continue
            rows.append(toks[:tl] + [cmod.PAD_ID] * (512 - tl))
            lens.append(tl)
        if not rows:
            return {"n": 0}
        x_t = torch.tensor(rows, dtype=torch.int32)
        l_t = torch.tensor(lens, dtype=torch.int32)
        pr_l, rp_l, ed_l, ct_l, bp_l = [], [], [], [], []
        bs = 512
        with torch.no_grad():
            for i in range(0, len(rows), bs):
                xb = x_t[i : i + bs].to(device)
                lb = l_t[i : i + bs].to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                    pr, rp, edu, ct, pp = cmodel.predict_all(xb, lb)
                n_p = 512 // 8
                p_lens = ((lb.long() + 7) // 8).clamp(min=4, max=n_p)
                pm = torch.arange(n_p, device=device).unsqueeze(0) < p_lens.unsqueeze(1)
                bpf = ((pp[:, :, 0] < 0.30) & pm).float().sum(dim=1) / pm.float().sum(dim=1).clamp(min=1.0)
                pr_l.append(pr.float().cpu().numpy())
                rp_l.append(rp.float().cpu().numpy())
                ed_l.append(edu.float().cpu().numpy())
                ct_l.append(ct.float().cpu().numpy())
                bp_l.append(bpf.float().cpu().numpy())
        p_arr = np.concatenate(pr_l, axis=0)
        rp_arr = np.concatenate(rp_l, axis=0)
        e_arr = np.concatenate(ed_l, axis=0)
        c_arr = np.concatenate(ct_l, axis=0)
        b_arr = np.concatenate(bp_l, axis=0)
        dv_arr = cmod.compute_data_value(p_arr, rp_arr, e_arr, c_arr)
        reg = rp_arr.argmax(axis=-1)
        return {
            "n": len(e_arr),
            "edu": round(float(e_arr.mean()), 3),
            "dv": round(float(dv_arr.mean()), 3),
            "nll": round(float(p_arr[:, 0].mean()), 3),
            "ic_drop": round(float(p_arr[:, 1].mean()), 3),
            "boil_frac": round(float(b_arr.mean()), 3),
            "pct_goldilocks": round(100.0 * float((reg == 1).mean()), 1),
            "pct_boiler": round(100.0 * float((reg == 0).mean()), 1),
        }

    by_pillar: dict[str, list[str]] = {}
    all_primer: list[str] = []
    for sp in train_shards:
        tbl = pq.read_table(sp, columns=["pillar", "difficulty_tier", "text"])
        for pil, tier, txt in zip(
            tbl["pillar"].to_pylist(),
            tbl["difficulty_tier"].to_pylist(),
            tbl["text"].to_pylist(),
            strict=True,
        ):
            if len(all_primer) >= max_primer_docs:
                break
            all_primer.append(txt)
            by_pillar.setdefault(pil, []).append(txt)
            by_pillar.setdefault(f"tier_{tier}", []).append(txt)
        if len(all_primer) >= max_primer_docs:
            break

    report: dict[str, Any] = {"primer_all": _score_texts(all_primer)}
    for k, txts in sorted(by_pillar.items()):
        report[k] = _score_texts(txts)

    try:
        files = sorted(
            f for f in HfApi().list_repo_files("roneneldan/TinyStories", repo_type="dataset") if f.endswith(".parquet")
        )
        val_f = next((f for f in files if "val" in f.lower()), files[-1])
        ts_path = hf_hub_download("roneneldan/TinyStories", filename=val_f, repo_type="dataset")
        ts_texts = [
            t
            for t in pq.read_table(ts_path, columns=["text"])["text"].to_pylist()[:max_tinystories_docs]
            if isinstance(t, str) and t
        ]
        report["tinystories_ref"] = _score_texts(ts_texts)
    except Exception as exc:
        report["tinystories_ref_err"] = str(exc)

    return report


def push_primer_to_hf(
    out_dir: Path,
    *,
    repo_id: str,
    summary: dict[str, Any],
    private: bool = True,
) -> str:
    """Upload curated primer Parquet shards + Dataset Card to HF (`private=True` unless `--public`)."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    info = api.dataset_info(repo_id)
    if private and not bool(info.private):
        raise RuntimeError(f"Refusing to push primer to non-private repo {repo_id!r} without --public")
    if (not private) and bool(info.private):
        api.update_repo_settings(repo_id=repo_id, private=False, repo_type="dataset")

    card = f"""---
license: cc-by-4.0
task_categories:
- text-generation
language:
- en
pretty_name: OSAI Labs Model 1 Developmental STEM-in-Plain-English Primer v1
---

# `OSAILABS/model1-primer-v1` (RFC 0001 Developmental Warming Corpus)

5-pillar verified STEM-in-Plain-English raw UTF-8 warming corpus (`prose`, `math`, `code`, `science`, `logic`) across internal difficulty tiers `T0 -> T1 -> T2` for zero-shock Byte-Patch True-NCM developmental rung training (`Rung 0 -> Rung 1 -> Rung 2+`).

## Summary
```json
{json.dumps(summary, indent=2)}
```
"""
    (out_dir / "README.md").write_text(card, encoding="utf-8")
    (out_dir / "primer_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    commit = api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(out_dir),
        commit_message=(
            f"Upload model1-primer-v1: {summary['kept_docs']:,} verified docs "
            f"({summary['kept_bytes']/1e6:.1f}M UTF-8 bytes)"
        ),
    )
    return str(commit.oid)


def _load_existing_state(
    train_dir: Path, val_dir: Path, deduper: MinHashDeduper
) -> tuple[list[Path], list[Path], int, int, int, int, Counter[str], Counter[str]]:
    """Reload previously flushed shards when `--resume` is enabled."""
    saved_tr = sorted(train_dir.glob("shard_*.parquet")) if train_dir.exists() else []
    saved_va = sorted(val_dir.glob("shard_*.parquet")) if val_dir.exists() else []
    kept_docs, kept_bytes, val_docs, val_bytes = 0, 0, 0, 0
    pillar_kept: Counter[str] = Counter()
    tier_kept: Counter[str] = Counter()
    for is_va, sp_list in ((False, saved_tr), (True, saved_va)):
        for sp in sp_list:
            tbl = pq.read_table(sp, columns=["pillar", "difficulty_tier", "text", "n_bytes"])
            for pil, tier, txt, nb in zip(
                tbl["pillar"].to_pylist(),
                tbl["difficulty_tier"].to_pylist(),
                tbl["text"].to_pylist(),
                tbl["n_bytes"].to_pylist(),
                strict=True,
            ):
                deduper.is_duplicate_and_add(txt)
                pillar_kept[pil] += 1
                tier_kept[tier] += 1
                if is_va:
                    val_docs += 1
                    val_bytes += int(nb)
                else:
                    kept_docs += 1
                    kept_bytes += int(nb)
    return saved_tr, saved_va, kept_docs, kept_bytes, val_docs, val_bytes, pillar_kept, tier_kept


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate RFC-0001 STEM-in-Plain-English Warming Corpus")
    p.add_argument("--out-dir", type=Path, default=Path("/content/osai_primer_v1"))
    p.add_argument("--mode", type=str, default="primer", choices=["primer", "mod_arith"])
    p.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    p.add_argument("--backend", type=str, default="auto", choices=["auto", "vllm", "transformers"])
    p.add_argument("--vllm-attn-backend", type=str, default="TRITON_ATTN")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--max-model-len", type=int, default=1024)
    p.add_argument("--max-num-seqs", type=int, default=2048)
    p.add_argument("--max-num-batched-tokens", type=int, default=32768)
    p.add_argument("--target-bytes", type=int, default=230_000_000)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--max-new-tokens", type=int, default=460)
    p.add_argument("--temperature", type=float, default=0.85)
    p.add_argument("--top-p", type=float, default=0.92)
    p.add_argument("--rows-per-shard", type=int, default=16384)
    p.add_argument("--val-mod", type=int, default=100)
    p.add_argument("--verify-workers", type=int, default=24)
    p.add_argument("--seed", type=int, default=202601)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit-classifier", action="store_true")
    p.add_argument("--push-hf", action="store_true")
    p.add_argument("--public", action="store_true", help="Publish HF dataset as public (default: private)")
    p.add_argument("--hf-repo", type=str, default=DEFAULT_HF_REPO)
    p.add_argument("--save-samples", type=int, default=6)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_dir = args.out_dir / "data" / "train"
    val_dir = args.out_dir / "data" / "val"

    backend = args.backend
    if backend == "auto":
        backend = "vllm" if importlib.util.find_spec("vllm") is not None else "transformers"

    if backend == "vllm":
        # Avoid initializing CUDA in parent process before vLLM V1 forks EngineCore
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        device = "cuda"
    else:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    print(f"=== Loading generator [{args.model_id}] backend={backend} on {device} ===", flush=True)
    t_load = time.perf_counter()
    gen: _VllmGenerator | _TransformersGenerator
    if backend == "vllm":
        gen = _VllmGenerator(
            args.model_id,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
            max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=args.max_num_batched_tokens,
            attn_backend=args.vllm_attn_backend,
        )
    else:
        gen = _TransformersGenerator(
            args.model_id,
            device=device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )
    print(f"Loaded [{args.model_id}] ({backend}) in {time.perf_counter() - t_load:.1f}s", flush=True)

    deduper = MinHashDeduper(n_bands=8)
    buf_tr = _empty_buf()
    buf_va = _empty_buf()
    saved_tr: list[Path] = []
    saved_va: list[Path] = []
    kept_docs, kept_bytes, val_docs, val_bytes = 0, 0, 0, 0
    pillar_kept: Counter[str] = Counter()
    tier_kept: Counter[str] = Counter()

    if args.resume:
        (
            saved_tr,
            saved_va,
            kept_docs,
            kept_bytes,
            val_docs,
            val_bytes,
            pillar_kept,
            tier_kept,
        ) = _load_existing_state(train_dir, val_dir, deduper)
        print(
            f"[RESUME] Loaded {len(saved_tr)} train + {len(saved_va)} val shards "
            f"({kept_docs:,} tr / {kept_bytes/1e6:.2f}M B, {val_docs:,} va)",
            flush=True,
        )

    tr_shard_idx = len(saved_tr)
    va_shard_idx = len(saved_va)
    attempted_docs = 0
    # Start fresh seed offset on resume so we never regenerate already-attempted seed IDs
    seed_cursor = (kept_docs + val_docs) * 2
    pillar_att: Counter[str] = Counter()
    pillar_kept_session: Counter[str] = Counter()
    reject_reasons: Counter[str] = Counter()
    samples_by_pillar: dict[str, list[str]] = {}

    t0 = time.perf_counter()
    session_bytes = 0
    session_kept = 0
    pool = ThreadPoolExecutor(max_workers=max(1, int(args.verify_workers)))

    try:
        while kept_bytes < int(args.target_bytes):
            if args.mode == "mod_arith":
                # Keep 15% pair-disjoint holdout purely for val, 85% strictly for train!
                seeds = build_mod_arith_seed_batch(
                    int(args.batch_size), start_idx=seed_cursor, seed=int(args.seed), holdout=False
                )
            else:
                seeds = build_seed_batch(
                    int(args.batch_size), start_idx=seed_cursor, seed=int(args.seed)
                )
            seed_cursor += len(seeds)

            t_b = time.perf_counter()
            raw_texts = gen.generate_batch(seeds)
            dt_gen = time.perf_counter() - t_b

            vres_list: list[VerifyResult] = list(pool.map(verify_document, raw_texts, seeds))

            batch_kept = 0
            batch_bytes = 0
            for sd, vr in zip(seeds, vres_list, strict=True):
                attempted_docs += 1
                pillar_att[sd.pillar] += 1
                if not vr.ok:
                    reject_reasons[vr.reason.split(":")[0]] += 1
                    continue
                is_dup, dup_kind = deduper.is_duplicate_and_add(vr.cleaned_text)
                if is_dup:
                    reject_reasons[f"dup_{dup_kind}"] += 1
                    continue

                is_val = False if args.mode == "mod_arith" else _is_val_doc(sd.seed_id, int(args.val_mod))
                tbuf = buf_va if is_val else buf_tr
                tbuf["doc_id"].append(sd.seed_id)
                tbuf["pillar"].append(sd.pillar)
                tbuf["difficulty_tier"].append(sd.difficulty_tier)
                tbuf["topic"].append(sd.topic)
                tbuf["verified"].append(sd.verify_kind != "hygiene")
                tbuf["text"].append(vr.cleaned_text)
                tbuf["n_bytes"].append(vr.n_bytes)
                tbuf["n_chars"].append(len(vr.cleaned_text))
                tbuf["generator_model"].append(args.model_id)

                pillar_kept[sd.pillar] += 1
                pillar_kept_session[sd.pillar] += 1
                tier_kept[sd.difficulty_tier] += 1
                if is_val:
                    val_docs += 1
                    val_bytes += vr.n_bytes
                else:
                    kept_docs += 1
                    kept_bytes += vr.n_bytes
                session_kept += 1
                session_bytes += vr.n_bytes
                batch_kept += 1
                batch_bytes += vr.n_bytes

                if len(samples_by_pillar.get(sd.pillar, [])) < int(args.save_samples):
                    samples_by_pillar.setdefault(sd.pillar, []).append(
                        f"[{sd.difficulty_tier} | {sd.topic}]\n{vr.cleaned_text}"
                    )

                if len(buf_tr["text"]) >= int(args.rows_per_shard):
                    sp, tr_shard_idx = _flush_shard(buf_tr, train_dir, tr_shard_idx)
                    if sp is not None:
                        saved_tr.append(sp)
                if len(buf_va["text"]) >= int(args.rows_per_shard):
                    sp, va_shard_idx = _flush_shard(buf_va, val_dir, va_shard_idx)
                    if sp is not None:
                        saved_va.append(sp)

            dt = max(1e-3, time.perf_counter() - t0)
            pass_rate = 100.0 * session_kept / max(1, attempted_docs)
            pil_pass = {
                p: round(100.0 * pillar_kept_session[p] / max(1, pillar_att[p]), 1)
                for p in sorted(pillar_att)
            }
            print(
                f"  [GEN] kept={kept_bytes/1e6:6.2f}/{args.target_bytes/1e6:5.1f}M B "
                f"({kept_docs:6,d} tr + {val_docs:4,d} va) | pass={pass_rate:5.1f}% "
                f"(batch={batch_kept}/{len(seeds)}, +{batch_bytes/1024:.0f}KB in {dt_gen:.1f}s) | "
                f"net={session_bytes/dt/1024:6.1f} KB/s ({session_bytes/dt*3600/1e6:5.1f} MB/hr) | "
                f"pillar_pass={pil_pass} | {dt/60:.1f}m",
                flush=True,
            )
    finally:
        pool.shutdown(wait=True)

    sp, tr_shard_idx = _flush_shard(buf_tr, train_dir, tr_shard_idx)
    if sp is not None:
        saved_tr.append(sp)
    sp, va_shard_idx = _flush_shard(buf_va, val_dir, va_shard_idx)
    if sp is not None:
        saved_va.append(sp)

    elapsed = time.perf_counter() - t0
    audit: dict[str, Any] | None = None
    if args.audit_classifier and saved_tr:
        gen.close()
        print("\n=== Running Non-Destructive Diagnostic Classifier Audit vs TinyStories ===", flush=True)
        audit = run_diagnostic_classifier_audit(saved_tr, device=device)
        for k, v in audit.items():
            print(f"  [AUDIT {k:18s}] {v}", flush=True)

    summary: dict[str, Any] = {
        "generator_model": args.model_id,
        "backend": backend,
        "target_bytes": int(args.target_bytes),
        "kept_docs": kept_docs,
        "kept_bytes": kept_bytes,
        "val_docs": val_docs,
        "val_bytes": val_bytes,
        "attempted_docs": attempted_docs,
        "overall_pass_pct": round(100.0 * session_kept / max(1, attempted_docs), 2),
        "pillar_kept": dict(pillar_kept),
        "pillar_pass_pct": {
            p: round(100.0 * pillar_kept_session[p] / max(1, pillar_att[p]), 1) for p in sorted(pillar_att)
        },
        "tier_kept": dict(tier_kept),
        "top_rejections": dict(reject_reasons.most_common(15)),
        "train_shards": [p.name for p in saved_tr],
        "val_shards": [p.name for p in saved_va],
        "elapsed_sec": round(elapsed, 1),
        "net_mb_per_hr": round(session_bytes / max(1e-3, elapsed) * 3600.0 / 1e6, 1),
        "diagnostic_audit": audit,
    }
    (args.out_dir / "primer_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "samples_preview.txt").write_text(
        "\n\n"
        + ("=" * 80 + "\n\n").join(
            f"=== PILLAR: {pil.upper()} ===\n\n" + "\n\n---\n\n".join(txts)
            for pil, txts in sorted(samples_by_pillar.items())
        ),
        encoding="utf-8",
    )
    print("\n=== PRIMER GENERATION COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    if args.push_hf:
        oid = push_primer_to_hf(
            args.out_dir, repo_id=args.hf_repo, summary=summary, private=not args.public
        )
        vis = "public" if args.public else "private"
        print(f">>> Pushed {vis} primer dataset to {args.hf_repo} @ {oid[:10]}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
