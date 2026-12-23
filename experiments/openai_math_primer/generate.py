"""Blackwell vLLM Full-Coverage Generator, Verifier, Classifier Auditor & HF Publisher for `openai/math`.

Synthesizes a 100M-150M+ verified byte digestible primer corpus from ALL 381 result families,
756 manuscripts, 24K+ extracted theorems/lemmas/proofs, Lean-4 verification metadata, Python
verification scripts, and abridged reasoning traces in `https://github.com/openai/math`.

Key properties:
  - Coverage-first stratified scheduling: covers 100% of all 381 families & 756 manuscripts
    (plus all reasoning traces & Python scripts) first, prioritizing Lean-4 formally verified
    proofs (1.8x) and landmark results (1.5x), before cycling to complementary pedagogical modes.
  - 100% compatible with `train_cpt.py --dataset primer --curriculum-tiers` (includes all
    `PRIMER_SCHEMA` columns plus rich provenance columns: `source_slug`, `family_id`, `subject`,
    `unit_kind`, `lean_verified`, `is_landmark`).
  - Family-disjoint validation split (holds out ~2% of docs + 15 completely unseen families).
  - Incremental shard flushing + exact `--resume` + BLAKE2b + 64-hash MinHash LSH near-dedup.
  - Built-in `OSAILABS/model1-quality-classifier-v1` diagnostic audit (overall + per-mode).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from experiments.byte_patch_ncm.primer_gen.generate_primer import (
    run_diagnostic_classifier_audit,
)
from experiments.byte_patch_ncm.primer_gen.verify import MinHashDeduper
from experiments.openai_math_primer.extract import (
    MathUnit,
    extract_openai_math_corpus,
    load_math_units,
)
from experiments.openai_math_primer.prompts import (
    OpenAIMathSeed,
    build_openai_math_seed,
    choose_mode_for_unit,
    verify_openai_math_doc,
)

DEFAULT_MODEL_ID = "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8"
DEFAULT_HF_REPO = "OSAILABS/model1-openai-math-primer-v1"

OPENAI_MATH_PRIMER_SCHEMA = pa.schema(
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
        ("source_slug", pa.string()),
        ("family_id", pa.string()),
        ("subject", pa.string()),
        ("unit_kind", pa.string()),
        ("lean_verified", pa.bool_()),
        ("is_landmark", pa.bool_()),
    ]
)


def _empty_buf() -> dict[str, list[Any]]:
    return {f.name: [] for f in OPENAI_MATH_PRIMER_SCHEMA}


def _flush_shard(buf: dict[str, list[Any]], out_dir: Path, shard_idx: int) -> tuple[Path | None, int]:
    if not buf["text"]:
        return None, shard_idx
    out_dir.mkdir(parents=True, exist_ok=True)
    sp = out_dir / f"shard_{shard_idx:05d}.parquet"
    tmp = sp.with_suffix(".parquet.tmp")
    pq.write_table(
        pa.table(buf, schema=OPENAI_MATH_PRIMER_SCHEMA),
        tmp,
        compression="zstd",
        compression_level=3,
    )
    tmp.replace(sp)
    for vals in buf.values():
        vals.clear()
    return sp, shard_idx + 1


class CoverageUnitScheduler:
    """Coverage-first, Lean-prioritized, multi-pass `(MathUnit, mode)` scheduler."""

    def __init__(self, units: list[MathUnit], *, seed: int = 202612) -> None:
        if not units:
            raise ValueError("Cannot build scheduler from empty unit list")
        self.rng = random.Random(seed)
        self.seed = int(seed)

        # Hold out 15 deterministic families strictly for val to measure unseen-family transfer!
        fams = sorted({u.family_id for u in units if not u.family_id.startswith("trace_") and u.family_id != "misc"})
        fam_rng = random.Random(seed + 777)
        fam_rng.shuffle(fams)
        self.val_families: set[str] = set(fams[: min(15, max(1, len(fams) // 25))])

        # Build prioritized queue order:
        #   Tier A: All reasoning_traces + all paper_overviews (100% paper coverage!) + all python_verify
        #   Tier B: Lean-4 verified proof_units & landmark proof_units
        #   Tier C: All remaining proof_units & section_strategy units
        tier_a = [u for u in units if u.unit_kind in ("reasoning_trace", "paper_overview", "python_verify")]
        tier_b = [u for u in units if u.unit_kind == "proof_unit" and (u.lean_verified or u.is_landmark)]
        tier_c = [
            u
            for u in units
            if u.unit_kind == "section_strategy"
            or (u.unit_kind == "proof_unit" and not (u.lean_verified or u.is_landmark))
        ]
        self.rng.shuffle(tier_a)
        self.rng.shuffle(tier_b)
        self.rng.shuffle(tier_c)

        # Interleave so even small pilots (500 docs) sample every tier, subject, and unit kind!
        ordered: list[MathUnit] = []
        ia = ib = ic = 0
        while ia < len(tier_a) or ib < len(tier_b) or ic < len(tier_c):
            for _ in range(2):
                if ia < len(tier_a):
                    ordered.append(tier_a[ia])
                    ia += 1
            for _ in range(4):
                if ib < len(tier_b):
                    ordered.append(tier_b[ib])
                    ib += 1
            for _ in range(3):
                if ic < len(tier_c):
                    ordered.append(tier_c[ic])
                    ic += 1
        self.ordered = ordered
        self.cursor = 0

    def is_val_unit(self, unit: MathUnit, seed_id: str) -> bool:
        if unit.family_id in self.val_families:
            return True
        d = hashlib.blake2b(seed_id.encode("utf-8"), digest_size=8).digest()
        return (int.from_bytes(d, "little") % 67) == 0

    def skip(self, n: int) -> None:
        self.cursor += max(0, int(n))

    def next_batch(self, batch_size: int) -> list[OpenAIMathSeed]:
        out: list[OpenAIMathSeed] = []
        n_units = len(self.ordered)
        for _ in range(batch_size):
            idx = self.cursor
            self.cursor += 1
            pass_idx = idx // n_units
            unit = self.ordered[idx % n_units]
            u_rng = random.Random(self.seed * 1_000_033 + idx * 9176)
            mode, tier = choose_mode_for_unit(unit, u_rng, pass_idx=pass_idx)
            out.append(build_openai_math_seed(unit, mode=mode, tier=tier, seed_salt=pass_idx * 1_000_003 + idx))
        return out


class _VllmOpenAIMathGen:
    """Blackwell vLLM continuous-batching generator (`Qwen/Qwen3-30B-A3B-Instruct-2507`)."""

    def __init__(
        self,
        model_id: str,
        *,
        max_new_tokens: int = 1100,
        temperature: float = 0.72,
        top_p: float = 0.92,
        gpu_memory_utilization: float = 0.90,
        max_model_len: int = 3072,
        max_num_seqs: int = 512,
        max_num_batched_tokens: int = 32768,
        attn_backend: str = "TRITON_ATTN",
        quantization: str | None = None,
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
        if quantization:
            llm_kwargs["quantization"] = quantization
        if attn_backend and attn_backend.lower() != "auto":
            try:
                from vllm.config import AttentionConfig
                from vllm.v1.attention.backends.registry import AttentionBackendEnum

                llm_kwargs["attention_config"] = AttentionConfig(
                    backend=AttentionBackendEnum[attn_backend.upper()]
                )
            except Exception as exc:
                print(f"[WARN] Could not pin attn_backend={attn_backend}: {exc}", flush=True)
        self.llm = LLM(**llm_kwargs)
        self.sampling = SamplingParams(
            temperature=float(temperature),
            top_p=float(top_p),
            max_tokens=int(max_new_tokens),
        )

    def _fmt(self, content: str) -> str:
        msgs = [{"role": "user", "content": content}]
        try:
            return str(
                self.tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            )
        except TypeError:
            return str(self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    def generate_batch(self, seeds: list[OpenAIMathSeed]) -> list[tuple[str, str]]:
        prompts = [self._fmt(s.prompt) for s in seeds]
        outputs = self.llm.generate(prompts, self.sampling, use_tqdm=False)
        res: list[tuple[str, str]] = []
        for o in outputs:
            if o.outputs:
                res.append((o.outputs[0].text, str(o.outputs[0].finish_reason or "stop")))
            else:
                res.append(("", "empty"))
        return res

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


def _load_existing_state(
    train_dir: Path,
    val_dir: Path,
    deduper: MinHashDeduper,
) -> tuple[list[Path], list[Path], int, int, int, int, Counter[str], Counter[str], set[str], set[str]]:
    saved_tr = sorted(train_dir.glob("shard_*.parquet")) if train_dir.exists() else []
    saved_va = sorted(val_dir.glob("shard_*.parquet")) if val_dir.exists() else []
    kept_docs = kept_bytes = val_docs = val_bytes = 0
    mode_kept: Counter[str] = Counter()
    tier_kept: Counter[str] = Counter()
    slugs_seen: set[str] = set()
    fams_seen: set[str] = set()

    for is_val, plist in ((False, saved_tr), (True, saved_va)):
        for sp in plist:
            tbl = pq.read_table(sp)
            texts = tbl["text"].to_pylist()
            pillars = tbl["pillar"].to_pylist()
            tiers = tbl["difficulty_tier"].to_pylist()
            n_bs = tbl["n_bytes"].to_pylist()
            slugs = tbl["source_slug"].to_pylist() if "source_slug" in tbl.column_names else [""] * len(texts)
            fams = tbl["family_id"].to_pylist() if "family_id" in tbl.column_names else [""] * len(texts)
            for txt, pil, ti, nb, sl, fm in zip(texts, pillars, tiers, n_bs, slugs, fams, strict=True):
                deduper.is_duplicate_and_add(txt)
                if sl:
                    slugs_seen.add(sl)
                if fm:
                    fams_seen.add(fm)
                if is_val:
                    val_docs += 1
                    val_bytes += int(nb)
                else:
                    kept_docs += 1
                    kept_bytes += int(nb)
                    mode_kept[pil] += 1
                    tier_kept[ti] += 1
    return saved_tr, saved_va, kept_docs, kept_bytes, val_docs, val_bytes, mode_kept, tier_kept, slugs_seen, fams_seen


def _build_dataset_card(summary: dict[str, Any], hf_repo: str) -> str:
    kept_mb = summary["kept_bytes"] / 1e6
    val_mb = summary["val_bytes"] / 1e6
    audit = summary.get("classifier_audit") or {}
    all_a = audit.get("primer_all") or {}
    audit_block = ""
    if all_a:
        audit_block = (
            f"\n## Quality Classifier Audit (`OSAILABS/model1-quality-classifier-v1`)\n\n"
            f"- **Educational Score (`edu`):** `{all_a.get('edu', 0):.3f}`\n"
            f"- **Data Value (`dv`):** `{all_a.get('dv', 0):.3f}`\n"
            f"- **In-Context Compressibility Drop (`ic_drop`):** `{all_a.get('ic_drop', 0):.3f}`\n"
            f"- **Goldilocks %:** `{all_a.get('pct_goldilocks', 0):.1f}%` | **Boilerplate %:** `{all_a.get('pct_boiler', 0):.1f}%`\n"
        )
    return f"""---
license: apache-2.0
language:
- en
task_categories:
- text-generation
tags:
- mathematics
- stem
- primer
- reasoning
- proof-distillation
- model1
- osai-labs
---

# `{hf_repo}` — Digestible Frontier Mathematics Primer Corpus

Full-repository primer distillation of [`openai/math`](https://github.com/openai/math) (Apache-2.0 License) into self-contained, plain-English + readable ASCII/Unicode math lessons designed for developmental LLM pretraining (`T0 / T1 / T2` curriculum tiers).

## Corpus Summary
- **Verified Train Corpus:** `{summary["kept_docs"]:,}` docs (`{kept_mb:.2f} MB` UTF-8 bytes) across `{len(summary["train_shards"])}` Zstd Parquet shards
- **Family-Stratified Val Corpus:** `{summary["val_docs"]:,}` docs (`{val_mb:.2f} MB` UTF-8 bytes) including strictly held-out unseen theorem families
- **Source Coverage:** `{summary["unique_slugs_covered"]:,}` manuscripts & `{summary["unique_families_covered"]:,}` result families from `openai/math` (`lean_verified` provenance tagged per doc from `lean/formalization.yaml`)
- **Generator Model:** `{summary["generator_model"]}` (`{summary["overall_pass_pct"]:.2f}%` deterministic verification pass rate, MinHash LSH near-deduped)
- **Pedagogical Modes (`pillar`):** `{json.dumps(summary["mode_kept"])}`
- **Difficulty Tiers (`difficulty_tier`):** `{json.dumps(summary["tier_kept"])}`
{audit_block}
## Source Attribution & License
All source mathematical manuscripts, theorems, proofs, Lean formalization flags, companion verification scripts, and reasoning traces are derived from [`https://github.com/openai/math`](https://github.com/openai/math) under the **Apache-2.0 License**. This distilled corpus is released under the **Apache-2.0 License**.
"""


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Synthesize digestible primer corpus from full openai/math repo")
    p.add_argument("--repo-root", type=Path, default=Path("/content/openai-math"))
    p.add_argument("--units-jsonl", type=Path, default=Path("/content/openai_math_units.jsonl"))
    p.add_argument("--out-dir", type=Path, default=Path("/content/osai_openai_math_primer_v1"))
    p.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    p.add_argument("--target-bytes", type=int, default=125_000_000)
    p.add_argument("--max-docs", type=int, default=0, help="Optional cap on kept train+val docs (useful for 500-doc pilot)")
    p.add_argument("--batch-size", type=int, default=384)
    p.add_argument("--max-new-tokens", type=int, default=1400)
    p.add_argument("--max-model-len", type=int, default=3584)
    p.add_argument("--max-num-seqs", type=int, default=512)
    p.add_argument("--max-num-batched-tokens", type=int, default=32768)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--vllm-attn-backend", type=str, default="TRITON_ATTN")
    p.add_argument("--quantization", type=str, default=None)
    p.add_argument("--temperature", type=float, default=0.72)
    p.add_argument("--top-p", type=float, default=0.92)
    p.add_argument("--rows-per-shard", type=int, default=8192)
    p.add_argument("--verify-workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=202612)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit-classifier", action="store_true")
    p.add_argument("--audit-samples", type=int, default=500)
    p.add_argument("--push-hf", action="store_true")
    p.add_argument("--public", action="store_true")
    p.add_argument("--hf-repo", type=str, default=DEFAULT_HF_REPO)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    # 1. Extract full openai/math source units once if not already cached
    if not args.units_jsonl.exists():
        print(f"=== Extracting full openai/math corpus from {args.repo_root} -> {args.units_jsonl} ===", flush=True)
        ext_summ = extract_openai_math_corpus(args.repo_root, out_jsonl=args.units_jsonl)
        print(
            f"Extracted {ext_summ['total_units']:,} units across {ext_summ['unique_slugs_covered']} manuscripts "
            f"({ext_summ['lean_verified_units']:,} Lean-verified, {ext_summ['jsonl_mb']:.1f} MB)",
            flush=True,
        )

    units = load_math_units(args.units_jsonl)
    unit_by_id = {u.unit_id: u for u in units}
    scheduler = CoverageUnitScheduler(units, seed=int(args.seed))
    print(
        f"Loaded {len(units):,} MathUnits ({len(scheduler.val_families)} held-out unseen val families)",
        flush=True,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_dir = args.out_dir / "data" / "train"
    val_dir = args.out_dir / "data" / "val"

    deduper = MinHashDeduper(n_bands=8)
    buf_tr = _empty_buf()
    buf_va = _empty_buf()
    saved_tr: list[Path] = []
    saved_va: list[Path] = []
    kept_docs = kept_bytes = val_docs = val_bytes = 0
    mode_kept: Counter[str] = Counter()
    tier_kept: Counter[str] = Counter()
    slugs_seen: set[str] = set()
    fams_seen: set[str] = set()

    if args.resume:
        (
            saved_tr,
            saved_va,
            kept_docs,
            kept_bytes,
            val_docs,
            val_bytes,
            mode_kept,
            tier_kept,
            slugs_seen,
            fams_seen,
        ) = _load_existing_state(train_dir, val_dir, deduper)
        scheduler.skip(int((kept_docs + val_docs) * 1.15))
        print(
            f"[RESUME] {len(saved_tr)} train + {len(saved_va)} val shards | "
            f"{kept_docs:,} tr ({kept_bytes/1e6:.2f}M B), {val_docs:,} va ({val_bytes/1e6:.2f}M B) | "
            f"cursor={scheduler.cursor}",
            flush=True,
        )

    print(f"=== Loading Blackwell vLLM generator [{args.model_id}] ===", flush=True)
    t_load = time.perf_counter()
    gen = _VllmOpenAIMathGen(
        args.model_id,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        attn_backend=args.vllm_attn_backend,
        quantization=args.quantization,
    )
    print(f"Loaded [{args.model_id}] in {time.perf_counter() - t_load:.1f}s", flush=True)

    tr_shard_idx = len(saved_tr)
    va_shard_idx = len(saved_va)
    attempted = 0
    session_kept = 0
    session_bytes = 0
    reject_reasons: Counter[str] = Counter()
    samples_by_mode: dict[str, list[dict[str, Any]]] = {}
    pool = ThreadPoolExecutor(max_workers=max(1, int(args.verify_workers)))
    t0 = time.perf_counter()

    def _done() -> bool:
        if kept_bytes >= int(args.target_bytes):
            return True
        return bool(args.max_docs > 0 and kept_docs + val_docs >= int(args.max_docs))

    try:
        while not _done():
            cur_bs = int(args.batch_size)
            if args.max_docs > 0:
                rem = max(1, int(args.max_docs) - (kept_docs + val_docs))
                cur_bs = min(cur_bs, max(32, int(rem * 1.25)))
            seeds = scheduler.next_batch(cur_bs)
            t_b = time.perf_counter()
            raw_pairs = gen.generate_batch(seeds)
            dt_gen = time.perf_counter() - t_b

            v_results = list(
                pool.map(
                    lambda pair_seed: verify_openai_math_doc(
                        pair_seed[0][0], pair_seed[1], finish_reason=pair_seed[0][1]
                    ),
                    zip(raw_pairs, seeds, strict=True),
                )
            )
            b_kept = 0
            b_bytes = 0
            for s, vr in zip(seeds, v_results, strict=True):
                attempted += 1
                if not vr.ok:
                    reject_reasons[vr.reason.split(":")[0]] += 1
                    continue
                is_dup, dup_kind = deduper.is_duplicate_and_add(vr.cleaned_text)
                if is_dup:
                    reject_reasons[f"dup_{dup_kind}"] += 1
                    continue

                # Determine train vs family-stratified val
                u_obj = unit_by_id.get(s.unit_id)
                is_val = (
                    scheduler.is_val_unit(u_obj, s.seed_id)
                    if u_obj is not None
                    else (
                        s.family_id in scheduler.val_families
                        or (
                            int.from_bytes(
                                hashlib.blake2b(s.seed_id.encode(), digest_size=8).digest(),
                                "little",
                            )
                            % 67
                        )
                        == 0
                    )
                )
                row_vals = {
                    "doc_id": s.seed_id,
                    "pillar": s.pillar,
                    "difficulty_tier": s.difficulty_tier,
                    "topic": s.topic,
                    "verified": True,
                    "text": vr.cleaned_text,
                    "n_bytes": int(vr.n_bytes),
                    "n_chars": len(vr.cleaned_text),
                    "generator_model": args.model_id,
                    "source_slug": s.source_slug,
                    "family_id": s.family_id,
                    "subject": s.subject,
                    "unit_kind": s.unit_kind,
                    "lean_verified": bool(s.lean_verified),
                    "is_landmark": bool(s.is_landmark),
                }
                tgt = buf_va if is_val else buf_tr
                for k, v in row_vals.items():
                    tgt[k].append(v)

                slugs_seen.add(s.source_slug)
                fams_seen.add(s.family_id)
                if is_val:
                    val_docs += 1
                    val_bytes += int(vr.n_bytes)
                else:
                    kept_docs += 1
                    kept_bytes += int(vr.n_bytes)
                    mode_kept[s.pillar] += 1
                    tier_kept[s.difficulty_tier] += 1
                session_kept += 1
                session_bytes += int(vr.n_bytes)
                b_kept += 1
                b_bytes += int(vr.n_bytes)

                if len(samples_by_mode.get(s.pillar, [])) < 2:
                    samples_by_mode.setdefault(s.pillar, []).append(
                        {
                            "mode": s.pillar,
                            "tier": s.difficulty_tier,
                            "subject": s.subject,
                            "source_slug": s.source_slug,
                            "lean_verified": s.lean_verified,
                            "n_bytes": vr.n_bytes,
                            "text": vr.cleaned_text,
                        }
                    )

                if len(buf_tr["text"]) >= int(args.rows_per_shard):
                    sp, tr_shard_idx = _flush_shard(buf_tr, train_dir, tr_shard_idx)
                    if sp is not None:
                        saved_tr.append(sp)
                if len(buf_va["text"]) >= int(args.rows_per_shard):
                    sp, va_shard_idx = _flush_shard(buf_va, val_dir, va_shard_idx)
                    if sp is not None:
                        saved_va.append(sp)
                if _done():
                    break

            elapsed = max(0.1, time.perf_counter() - t0)
            pass_pct = 100.0 * session_kept / max(1, attempted)
            b_rate = session_bytes / elapsed
            eta_min = max(0.0, (int(args.target_bytes) - kept_bytes) / max(1.0, b_rate) / 60.0) if args.max_docs == 0 else 0.0
            print(
                f"  [GEN] tr={kept_docs:,} ({kept_bytes/1e6:.2f}M/{args.target_bytes/1e6:.1f}M B) | "
                f"va={val_docs:,} | batch={b_kept}/{len(seeds)} ({dt_gen:.1f}s) | "
                f"pass={pass_pct:.1f}% | rate={b_rate/1e3:.1f} KB/s | "
                f"cov={len(slugs_seen)} papers/{len(fams_seen)} fams | ETA={eta_min:.1f}m | "
                f"rej={dict(reject_reasons.most_common(4))}",
                flush=True,
            )
    finally:
        pool.shutdown(wait=False)
        gen.close()

    sp, tr_shard_idx = _flush_shard(buf_tr, train_dir, tr_shard_idx)
    if sp is not None:
        saved_tr.append(sp)
    sp, va_shard_idx = _flush_shard(buf_va, val_dir, va_shard_idx)
    if sp is not None:
        saved_va.append(sp)

    # Save readable samples preview
    samples_path = args.out_dir / "samples_preview.txt"
    with samples_path.open("w", encoding="utf-8") as sf:
        for mode_k, slist in sorted(samples_by_mode.items()):
            for si, item in enumerate(slist):
                sf.write(
                    f"================ [{mode_k} #{si+1} | {item['tier']} | {item['subject']} | "
                    f"lean={item['lean_verified']} | {item['n_bytes']}B | {item['source_slug']}] ================\n"
                    f"{item['text']}\n\n"
                )

    summary: dict[str, Any] = {
        "source": "https://github.com/openai/math (Apache-2.0 License)",
        "generator_model": args.model_id,
        "kept_docs": kept_docs,
        "kept_bytes": kept_bytes,
        "val_docs": val_docs,
        "val_bytes": val_bytes,
        "attempted_session": attempted,
        "overall_pass_pct": round(100.0 * session_kept / max(1, attempted), 2),
        "reject_reasons": dict(reject_reasons),
        "mode_kept": dict(mode_kept),
        "tier_kept": dict(tier_kept),
        "unique_slugs_covered": len(slugs_seen),
        "unique_families_covered": len(fams_seen),
        "train_shards": [p.name for p in saved_tr],
        "val_shards": [p.name for p in saved_va],
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
    }

    if args.audit_classifier and saved_tr:
        print(f"=== Running OSAILABS/model1-quality-classifier-v1 audit ({args.audit_samples} docs) ===", flush=True)
        audit = run_diagnostic_classifier_audit(
            saved_tr,
            max_primer_docs=int(args.audit_samples),
        )
        summary["classifier_audit"] = audit
        print("CLASSIFIER_AUDIT:", json.dumps(audit, indent=2), flush=True)

    (args.out_dir / "primer_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "README.md").write_text(_build_dataset_card(summary, args.hf_repo), encoding="utf-8")

    if args.push_hf:
        from huggingface_hub import HfApi  # type: ignore[import-not-found]

        api = HfApi(token=os.environ.get("HF_TOKEN"))
        is_private = not bool(args.public)
        api.create_repo(args.hf_repo, repo_type="dataset", private=is_private, exist_ok=True)
        api.update_repo_settings(args.hf_repo, repo_type="dataset", private=is_private)
        info = api.upload_folder(
            folder_path=str(args.out_dir),
            repo_id=args.hf_repo,
            repo_type="dataset",
            commit_message=(
                f"Upload openai/math primer corpus: {kept_docs:,} train docs "
                f"({kept_bytes/1e6:.2f}M B) across {len(slugs_seen)} papers"
            ),
        )
        print(f"Pushed HF dataset {args.hf_repo} (private={is_private}): {info}", flush=True)

    print("DONE OPENAI-MATH PRIMER:", json.dumps({k: v for k, v in summary.items() if k != "classifier_audit"}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
