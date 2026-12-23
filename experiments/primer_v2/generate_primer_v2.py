"""Recipe-driven Blackwell GPU generator, modular pool mixer, verifier & HF publisher for Primer v2.

Supports BOTH direct recipe synthesis AND zero-waste modular pool mixing:
  1. Generate pure verified component pools once (`grok_only`, `thought_only`,
     `frontier_math_only`, `core_v2_only`), each audited with `OSAILABS/model1-quality-classifier-v1`.
  2. Assemble arbitrary experimental A/B recipe mixtures (`grok_heavy`, `thought_heavy`,
     `frontier_math_rich`, `v2_balanced`) in seconds via `--mix-pools` with exact byte budgets
     and zero duplicate GPU generation cost!
  3. Scale the winning recipe directly to `OSAILABS/model1-primer-v2` (default `private=True`).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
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
    DEFAULT_MODEL_ID,
    PRIMER_SCHEMA,
    run_diagnostic_classifier_audit,
)
from experiments.byte_patch_ncm.primer_gen.seeds import PrimerSeed
from experiments.primer_v2.core_v2 import (
    make_code_v2_seed,
    make_math_v2_seed,
    make_science_v2_seed,
)
from experiments.primer_v2.frontier_math import (
    build_frontier_math_seed,
    load_frontier_math_catalog,
)
from experiments.primer_v2.grok_circuits import build_grok_seed
from experiments.primer_v2.thought_modes import build_thought_seed
from experiments.primer_v2.verify_v2 import (
    MinHashDeduper,
    VerifyResult,
    verify_document_v2,
)

DEFAULT_HF_REPO_V2 = "OSAILABS/model1-primer-v2"

RECIPES: dict[str, dict[str, float]] = {
    "grok_only": {
        "grok": 1.00,
    },
    "thought_only": {
        "iq_logic": 0.32,
        "logic_puzzles": 0.34,
        "detective_abduction": 0.34,
    },
    "frontier_math_only": {
        "frontier_math": 1.00,
    },
    "core_v2_only": {
        "code_v2": 0.45,
        "math_v2": 0.35,
        "science_v2": 0.20,
    },
    "grok_heavy": {
        "grok": 0.55,
        "code_v2": 0.20,
        "math_v2": 0.15,
        "science_v2": 0.10,
    },
    "thought_heavy": {
        "iq_logic": 0.18,
        "logic_puzzles": 0.18,
        "detective_abduction": 0.19,
        "code_v2": 0.20,
        "math_v2": 0.15,
        "science_v2": 0.10,
    },
    "frontier_math_rich": {
        "frontier_math": 0.40,
        "code_v2": 0.25,
        "math_v2": 0.20,
        "science_v2": 0.15,
    },
    "v2_balanced": {
        "grok": 0.30,
        "iq_logic": 0.08,
        "logic_puzzles": 0.08,
        "detective_abduction": 0.09,
        "frontier_math": 0.15,
        "code_v2": 0.14,
        "math_v2": 0.10,
        "science_v2": 0.06,
    },
}


def _is_val_doc(doc_id: str, val_mod: int = 50) -> bool:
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


def build_v2_seed_batch(
    n: int,
    *,
    recipe: str,
    start_idx: int,
    seed: int,
    fmath_catalog: list[dict[str, Any]] | None = None,
) -> list[PrimerSeed]:
    weights_map = RECIPES[recipe]
    cats = list(weights_map.keys())
    wts = [weights_map[c] for c in cats]
    if "frontier_math" in weights_map and not fmath_catalog:
        raise ValueError(f"Recipe {recipe!r} requires --fmath-catalog JSON path!")

    out: list[PrimerSeed] = []
    for i in range(n):
        idx = start_idx + i
        rng = random.Random(seed * 1_000_081 + idx * 65537)
        cat = rng.choices(cats, weights=wts, k=1)[0]
        if cat == "grok":
            out.append(build_grok_seed(idx, seed=seed, holdout=False))
        elif cat in ("iq_logic", "logic_puzzles", "detective_abduction"):
            out.append(build_thought_seed(idx, seed=seed, pillar=cat))
        elif cat == "frontier_math":
            assert fmath_catalog is not None
            out.append(build_frontier_math_seed(idx, fmath_catalog, seed=seed))
        elif cat == "code_v2":
            out.append(make_code_v2_seed(rng, idx))
        elif cat == "math_v2":
            out.append(make_math_v2_seed(rng, idx))
        elif cat == "science_v2":
            out.append(make_science_v2_seed(rng, idx))
        else:
            raise ValueError(f"Unknown category {cat!r}")
    return out


class _VllmGeneratorV2:
    """Continuous-batching PagedAttention generator with Qwen3 non-thinking template support."""

    def __init__(
        self,
        model_id: str,
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        gpu_memory_utilization: float = 0.90,
        max_model_len: int = 2048,
        max_num_seqs: int = 1024,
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
                print(f"[WARN] Could not pin attn_backend={attn_backend}: {exc}; falling back to auto", flush=True)
        self.llm = LLM(**llm_kwargs)
        self.sampling = SamplingParams(
            temperature=float(temperature),
            top_p=float(top_p),
            max_tokens=int(max_new_tokens),
        )

    def _format_prompt(self, content: str) -> str:
        msgs = [{"role": "user", "content": content}]
        try:
            return str(
                self.tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            )
        except TypeError:
            return str(self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    def generate_batch(self, seeds: list[PrimerSeed]) -> list[str]:
        prompts = [self._format_prompt(s.prompt) for s in seeds]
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


def mix_pools_to_dataset(
    pool_specs: list[str],
    out_dir: Path,
    *,
    target_bytes: int,
    seed: int = 202605,
    rows_per_shard: int = 16384,
) -> dict[str, Any]:
    """Assemble a clean shuffled train/val Parquet dataset from pre-generated component pools.

    Each entry in `pool_specs` has format `path:weight` (e.g. `/content/pools/grok:0.55`).
    """
    rng = random.Random(seed)
    parsed: list[tuple[Path, float]] = []
    for spec in pool_specs:
        p_str, w_str = spec.rsplit(":", 1)
        parsed.append((Path(p_str), float(w_str)))
    tot_w = sum(w for _, w in parsed)
    norm = [(p, w / tot_w) for p, w in parsed]

    def _read_rows(dir_path: Path) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for sp in sorted(dir_path.glob("*.parquet")):
            tbl = pq.read_table(sp)
            cols = tbl.column_names
            py = {c: tbl[c].to_pylist() for c in cols}
            n = len(py["text"])
            for i in range(n):
                rows.append({c: py[c][i] for c in cols})
        return rows

    tr_rows: list[dict[str, Any]] = []
    va_rows: list[dict[str, Any]] = []
    pool_stats: dict[str, dict[str, Any]] = {}

    for p_dir, w in norm:
        pool_tr = _read_rows(p_dir / "data" / "train")
        pool_va = _read_rows(p_dir / "data" / "val")
        rng.shuffle(pool_tr)
        rng.shuffle(pool_va)
        budget = round(target_bytes * w)
        acc_b = 0
        picked_tr: list[dict[str, Any]] = []
        # Cycle cleanly only if pool is slightly smaller than requested budget (avoid excess repeats)
        idx = 0
        while acc_b < budget and pool_tr:
            row = pool_tr[idx % len(pool_tr)]
            picked_tr.append(row)
            acc_b += int(row["n_bytes"])
            idx += 1
            if idx >= len(pool_tr) * 2:
                break
        tr_rows.extend(picked_tr)
        va_take = max(10, round(len(pool_va) * w)) if pool_va else 0
        va_rows.extend(pool_va[: max(va_take, min(len(pool_va), 200))])
        pool_stats[p_dir.name] = {
            "weight": round(w, 4),
            "picked_docs": len(picked_tr),
            "picked_bytes": acc_b,
            "available_docs": len(pool_tr),
        }

    rng.shuffle(tr_rows)
    rng.shuffle(va_rows)

    train_dir = out_dir / "data" / "train"
    val_dir = out_dir / "data" / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    # Clean previous shards in out_dir so re-mixing is idempotent
    for old in list(train_dir.glob("*.parquet")) + list(val_dir.glob("*.parquet")):
        old.unlink()

    def _write_rows(rows: list[dict[str, Any]], dst: Path) -> list[str]:
        saved: list[str] = []
        buf = _empty_buf()
        s_idx = 0
        for r in rows:
            for f in PRIMER_SCHEMA:
                buf[f.name].append(r[f.name])
            if len(buf["text"]) >= rows_per_shard:
                sp, s_idx = _flush_shard(buf, dst, s_idx)
                if sp is not None:
                    saved.append(sp.name)
        sp, s_idx = _flush_shard(buf, dst, s_idx)
        if sp is not None:
            saved.append(sp.name)
        return saved

    tr_shards = _write_rows(tr_rows, train_dir)
    va_shards = _write_rows(va_rows, val_dir)
    pil_counts = Counter(r["pillar"] for r in tr_rows)
    tier_counts = Counter(r["difficulty_tier"] for r in tr_rows)
    tot_tr_bytes = sum(int(r["n_bytes"]) for r in tr_rows)
    tot_va_bytes = sum(int(r["n_bytes"]) for r in va_rows)

    summary = {
        "mode": "mixed_pools",
        "kept_docs": len(tr_rows),
        "kept_bytes": tot_tr_bytes,
        "val_docs": len(va_rows),
        "val_bytes": tot_va_bytes,
        "pillar_kept": dict(pil_counts),
        "tier_kept": dict(tier_counts),
        "pools": pool_stats,
        "train_shards": tr_shards,
        "val_shards": va_shards,
    }
    (out_dir / "primer_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def push_primer_v2_to_hf(
    out_dir: Path,
    *,
    repo_id: str,
    summary: dict[str, Any],
    private: bool = True,
) -> str:
    """Upload Primer v2 Parquet shards + Dataset Card to HF (`private=True` unless `--public`)."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    info = api.dataset_info(repo_id)
    if private and not bool(info.private):
        raise RuntimeError(f"Refusing to push to non-private repo {repo_id!r} without --public")
    if (not private) and bool(info.private):
        api.update_repo_settings(repo_id=repo_id, private=False, repo_type="dataset")

    card = f"""---
license: apache-2.0
task_categories:
- text-generation
language:
- en
pretty_name: OSAI Labs Model 1 Developmental Primer v2
---

# `{repo_id}` (Model 1 Developmental Primer v2)

High-variety, deterministically verified developmental warming corpus featuring:
- **6 Grokkable Algorithmic Story Families** (`grok_mod_arith`, `grok_group_sym` [$D_4/S_3/Q_8/S_4$], `grok_dyck_stack`, `grok_fsm_ca`, `grok_graph_bind`, `grok_carry_base`) with 15% instance-level holdouts
- **Rich Thought Modes** (`iq_logic` 3x3 matrices/sequences/analogies/odd-one-out, solver-verified unique-solution `logic_puzzles` [Zebra CSP, Knights & Knaves, Ordering], and deterministic `detective_abduction` Sherlockian mysteries)
- **Frontier Math Concept Stories** (`frontier_math` distilled from `openai/math`, Apache-2.0 License)
- **Upgraded High-`ic_drop` Core STEM** (`code_v2` AST+unit-test verified + Bug-Hunt/Repair, `math_v2` self-checking, `science_v2` diagnostic causal mysteries)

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
            f"Upload primer-v2: {summary['kept_docs']:,} verified docs "
            f"({summary['kept_bytes']/1e6:.1f}M UTF-8 bytes)"
        ),
    )
    return str(commit.oid)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Primer v2 Blackwell vLLM Generator & Modular Pool Mixer")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--recipe", type=str, default="v2_balanced", choices=sorted(RECIPES.keys()))
    p.add_argument("--fmath-catalog", type=Path, default=None, help="Path to openai_math_catalog.json")
    p.add_argument("--mix-pools", nargs="+", default=None, help="Mix existing pools (`dir:weight ...`) without running LLM")
    p.add_argument(
        "--batch-recipes",
        nargs="+",
        default=None,
        help="Generate multiple named pools in ONE vLLM session (`name:recipe:target_bytes ...` saved under `--out-dir/<name>`)",
    )
    p.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    p.add_argument("--quantization", type=str, default=None, help="Optional vLLM quantization (e.g. fp8)")
    p.add_argument("--vllm-attn-backend", type=str, default="TRITON_ATTN")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--max-model-len", type=int, default=2048)
    p.add_argument("--max-num-seqs", type=int, default=1024)
    p.add_argument("--max-num-batched-tokens", type=int, default=32768)
    p.add_argument("--target-bytes", type=int, default=35_000_000)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--max-new-tokens", type=int, default=850)
    p.add_argument("--temperature", type=float, default=0.82)
    p.add_argument("--top-p", type=float, default=0.92)
    p.add_argument("--rows-per-shard", type=int, default=16384)
    p.add_argument("--val-mod", type=int, default=50)
    p.add_argument("--verify-workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=202611)
    p.add_argument("--resume", action="store_true", help="Resume from existing train/val shards in --out-dir")
    p.add_argument("--audit-classifier", action="store_true")
    p.add_argument("--push-hf", action="store_true")
    p.add_argument("--public", action="store_true")
    p.add_argument("--hf-repo", type=str, default=DEFAULT_HF_REPO_V2)
    p.add_argument("--save-samples", type=int, default=4)
    return p.parse_args()


def _generate_one_pool(
    gen: _VllmGeneratorV2,
    *,
    out_dir: Path,
    recipe: str,
    target_bytes: int,
    args: argparse.Namespace,
    fmath_cat: list[dict[str, Any]] | None,
    seed_offset: int = 0,
) -> tuple[dict[str, Any], list[Path]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    train_dir = out_dir / "data" / "train"
    val_dir = out_dir / "data" / "val"
    deduper = MinHashDeduper(n_bands=8)
    buf_tr = _empty_buf()
    buf_va = _empty_buf()
    saved_tr: list[Path] = []
    saved_va: list[Path] = []
    tr_shard_idx, va_shard_idx = 0, 0
    kept_docs, kept_bytes, val_docs, val_bytes = 0, 0, 0, 0
    attempted_docs = 0
    seed_cursor = 0
    pillar_att: Counter[str] = Counter()
    pillar_kept: Counter[str] = Counter()
    tier_kept: Counter[str] = Counter()
    reject_reasons: Counter[str] = Counter()
    samples_by_pillar: dict[str, list[str]] = {}

    if args.resume:
        saved_tr = sorted(train_dir.glob("shard_*.parquet")) if train_dir.exists() else []
        saved_va = sorted(val_dir.glob("shard_*.parquet")) if val_dir.exists() else []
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
        tr_shard_idx = len(saved_tr)
        va_shard_idx = len(saved_va)
        seed_cursor = (kept_docs + val_docs) * 2
        print(
            f"[RESUME {out_dir.name}] {len(saved_tr)} tr + {len(saved_va)} va shards "
            f"({kept_docs:,} tr / {kept_bytes/1e6:.2f}M B)",
            flush=True,
        )

    t0 = time.perf_counter()
    session_bytes = 0
    session_kept = 0
    pool = ThreadPoolExecutor(max_workers=max(1, int(args.verify_workers)))
    try:
        while kept_bytes < int(target_bytes):
            seeds = build_v2_seed_batch(
                int(args.batch_size),
                recipe=recipe,
                start_idx=seed_cursor,
                seed=int(args.seed) + seed_offset,
                fmath_catalog=fmath_cat,
            )
            seed_cursor += len(seeds)

            t_b = time.perf_counter()
            raw_texts = gen.generate_batch(seeds)
            dt_gen = time.perf_counter() - t_b

            vres_list: list[VerifyResult] = list(pool.map(verify_document_v2, raw_texts, seeds))

            b_kept, b_bytes = 0, 0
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

                is_val = _is_val_doc(sd.seed_id, int(args.val_mod))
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
                tier_kept[sd.difficulty_tier] += 1
                if is_val:
                    val_docs += 1
                    val_bytes += vr.n_bytes
                else:
                    kept_docs += 1
                    kept_bytes += vr.n_bytes
                session_kept += 1
                session_bytes += vr.n_bytes
                b_kept += 1
                b_bytes += vr.n_bytes

                if len(samples_by_pillar.get(sd.pillar, [])) < int(args.save_samples):
                    samples_by_pillar.setdefault(sd.pillar, []).append(
                        f"[{sd.difficulty_tier} | {sd.topic} | {vr.n_bytes} B]\n{vr.cleaned_text}"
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
            pass_pct = 100.0 * session_kept / max(1, attempted_docs)
            pil_pass = {
                p: round(100.0 * pillar_kept[p] / max(1, pillar_att[p]), 1) for p in sorted(pillar_att)
            }
            print(
                f"  [V2-GEN {out_dir.name}] kept={kept_bytes/1e6:6.2f}/{target_bytes/1e6:5.1f}M B "
                f"({kept_docs:6,d} tr + {val_docs:4,d} va) | pass={pass_pct:5.1f}% "
                f"(batch={b_kept}/{len(seeds)}, +{b_bytes/1024:.0f}KB in {dt_gen:.1f}s) | "
                f"net={session_bytes/dt/1024:6.1f} KB/s ({session_bytes/dt*3600/1e6:5.1f} MB/hr) | "
                f"pil_pass={pil_pass} | top_rej={dict(reject_reasons.most_common(4))} | {dt/60:.1f}m",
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
    summary: dict[str, Any] = {
        "recipe": recipe,
        "generator_model": args.model_id,
        "target_bytes": int(target_bytes),
        "kept_docs": kept_docs,
        "kept_bytes": kept_bytes,
        "val_docs": val_docs,
        "val_bytes": val_bytes,
        "mean_bytes_per_doc": round((kept_bytes + val_bytes) / max(1, kept_docs + val_docs), 1),
        "attempted_docs": attempted_docs,
        "overall_pass_pct": round(100.0 * session_kept / max(1, attempted_docs), 2),
        "pillar_kept": dict(pillar_kept),
        "pillar_pass_pct": {
            p: round(100.0 * pillar_kept[p] / max(1, pillar_att[p]), 1) for p in sorted(pillar_att)
        },
        "tier_kept": dict(tier_kept),
        "top_rejections": dict(reject_reasons.most_common(12)),
        "train_shards": [p.name for p in saved_tr],
        "val_shards": [p.name for p in saved_va],
        "elapsed_sec": round(elapsed, 1),
        "net_mb_per_hr": round(session_bytes / max(1e-3, elapsed) * 3600.0 / 1e6, 1),
    }
    (out_dir / "primer_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "samples_preview.txt").write_text(
        "\n\n"
        + ("=" * 80 + "\n\n").join(
            f"=== PILLAR: {pil.upper()} ===\n\n" + "\n\n---\n\n".join(txts)
            for pil, txts in sorted(samples_by_pillar.items())
        ),
        encoding="utf-8",
    )
    return summary, saved_tr


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Fast modular pool-mixing mode (no GPU generation required!)
    if args.mix_pools:
        summary = mix_pools_to_dataset(
            args.mix_pools,
            args.out_dir,
            target_bytes=int(args.target_bytes),
            seed=int(args.seed),
            rows_per_shard=int(args.rows_per_shard),
        )
        if args.audit_classifier:
            tr_shards = sorted((args.out_dir / "data" / "train").glob("*.parquet"))
            audit = run_diagnostic_classifier_audit(tr_shards, device="cuda")
            summary["diagnostic_audit"] = audit
            (args.out_dir / "primer_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)
        if args.push_hf:
            oid = push_primer_v2_to_hf(args.out_dir, repo_id=args.hf_repo, summary=summary, private=not args.public)
            print(f">>> Pushed to {args.hf_repo} @ {oid[:10]}", flush=True)
        return 0

    fmath_cat = load_frontier_math_catalog(args.fmath_catalog) if args.fmath_catalog else None

    if importlib.util.find_spec("vllm") is None:
        raise RuntimeError("vllm is required for Primer v2 synthesis; run with /content/vllm_venv/bin/python")
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    # Build list of (pool_dir, recipe_name, target_bytes) jobs
    jobs: list[tuple[Path, str, int]] = []
    if args.batch_recipes:
        for spec in args.batch_recipes:
            name, rec, tb_s = spec.split(":")
            if rec not in RECIPES:
                raise ValueError(f"Unknown recipe {rec!r} in --batch-recipes")
            jobs.append((args.out_dir / name, rec, int(tb_s)))
    else:
        jobs.append((args.out_dir, args.recipe, int(args.target_bytes)))

    print(
        f"=== Primer v2 Synthesis | {len(jobs)} job(s) | model={args.model_id} ===",
        flush=True,
    )
    t_load = time.perf_counter()
    gen = _VllmGeneratorV2(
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

    results: list[tuple[Path, dict[str, Any], list[Path]]] = []
    for ji, (p_dir, rec, tb) in enumerate(jobs):
        print(f"\n--- Starting pool [{p_dir.name}] recipe={rec} target={tb/1e6:.1f}M B ---", flush=True)
        summ, saved_tr = _generate_one_pool(
            gen,
            out_dir=p_dir,
            recipe=rec,
            target_bytes=tb,
            args=args,
            fmath_cat=fmath_cat,
            seed_offset=ji * 1009,
        )
        results.append((p_dir, summ, saved_tr))

    gen.close()

    for p_dir, summ, saved_tr in results:
        if args.audit_classifier and saved_tr:
            print(f"\n=== Diagnostic Quality Classifier Audit [{p_dir.name}] ===", flush=True)
            audit = run_diagnostic_classifier_audit(saved_tr, max_primer_docs=1200, device="cuda")
            summ["diagnostic_audit"] = audit
            (p_dir / "primer_summary.json").write_text(json.dumps(summ, indent=2) + "\n", encoding="utf-8")
            for k, v in audit.items():
                print(f"  [AUDIT {p_dir.name}:{k:18s}] {v}", flush=True)
        print(f"\n=== POOL COMPLETE [{p_dir.name}] ===", flush=True)
        print(json.dumps({k: v for k, v in summ.items() if k != "diagnostic_audit"}, indent=2), flush=True)
        if args.push_hf and len(results) == 1:
            oid = push_primer_v2_to_hf(
                p_dir, repo_id=args.hf_repo, summary=summ, private=not args.public
            )
            print(f">>> Pushed primer-v2 to {args.hf_repo} @ {oid[:10]}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
