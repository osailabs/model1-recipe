"""Fast Wave-2 Continued Pretraining (CPT) Engine for `OSAIInkling2GraftedForCausalLM` (`3.76B`).

Starts cleanly from `OSAILABS/model1-seed-ckpt/checkpoints/inkling2-3.6b-osai-graft-v1` (NEVER touches
`OSAILABS/Inkling-2-3.6B-Base`) and trains on our expanded ~1 TB CompressNet-v4.1 classified Wave-2
corpora (`OSAILABS/model1-pretrain-{code,math,science,web}`):

  - **Strict zero-leakage Wave-2 eval holdout:** deterministically reserves the final shard of every
    source slug exclusively for `val_wave2_tokens.pt` (`4` domains x `64` seqs = `262K` tokens).
  - **High-throughput Blackwell engine (`FastGraftedInkling2Engine` + `FusedStochasticBF16FactoredAdamW`):**
    sustains `3-4x+` higher `tok/s` than eager `run_graft_experiment.py` with verified `<2e-3` parity,
    zero-sync chunked `[200K + D1 Copy-Pointer]` loss, and persistent `TORCHINDUCTOR_FX_GRAPH_CACHE`.
  - **ReiShI-native telemetry:** logs per-step `train_metrics.jsonl` (steady `tok/s`, `mfu_pct`,
    `peak_vram_gb`, `step_ms`, `opt_ms`, `nll`, `copy_mass`, router balance) and `cpt_report.json`
    (pre/post 4-domain NLL, BPB, PPL, repeat/novel NLL, graft diagnostics, greedy probes, exact FLOPs).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from transformers import AutoTokenizer

from experiments.inkling2_graft.fast_inkling2 import (
    CpuSwaAverager,
    FastGraftedInkling2Engine,
    FusedPolarExpressNorMuonSR,
    FusedStochasticBF16FactoredAdamW,
    compute_inkling2_exact_flops_per_token,
    compute_inkling2_kv_bytes_per_token,
)
from experiments.inkling2_graft.modeling_osai_inkling2_graft import OSAIInkling2GraftedForCausalLM

DOMAIN_REPOS: dict[str, str] = {
    "code": "OSAILABS/model1-pretrain-code",
    "math": "OSAILABS/model1-pretrain-math",
    "science": "OSAILABS/model1-pretrain-science",
    "web": "OSAILABS/model1-pretrain-web",
}


def _split_train_and_holdout_shards(all_files: list[str]) -> tuple[list[str], list[str]]:
    """Deterministically reserve the LAST shard of every `(source_slug, tier)` group strictly for eval."""
    by_group: dict[str, list[str]] = {}
    for f in sorted(all_files):
        if not f.endswith(".parquet") or not f.startswith("data/"):
            continue
        grp = "/".join(f.split("/")[:-1])
        by_group.setdefault(grp, []).append(f)

    train_s: list[str] = []
    train_a: list[str] = []
    holdout: list[str] = []
    for grp, flist in sorted(by_group.items()):
        if len(flist) >= 2:
            holdout.append(flist[-1])
            rest = flist[:-1]
        else:
            # Single-shard groups stay train-only to never leak across train/eval
            rest = flist
        if "/tier_s" in grp:
            train_s.extend(rest)
        else:
            train_a.extend(rest)
    return train_s + train_a, holdout


def _round_robin_by_slug(shard_list: list[str], rng: random.Random) -> list[str]:
    """Shuffle within each source_slug and interleave round-robin so every domain pack covers all slugs."""
    by_slug: dict[str, list[str]] = {}
    for f in shard_list:
        parts = f.split("/")
        slug = parts[1] if len(parts) >= 3 else f
        by_slug.setdefault(slug, []).append(f)
    slugs = sorted(by_slug.keys())
    rng.shuffle(slugs)
    for s in slugs:
        rng.shuffle(by_slug[s])
    out: list[str] = []
    idx = 0
    while True:
        added = False
        for s in slugs:
            if idx < len(by_slug[s]):
                out.append(by_slug[s][idx])
                added = True
        if not added:
            break
        idx += 1
    return out


def _percentile_ranks(vals: np.ndarray) -> np.ndarray:
    """Return `[0, 1]` percentile ranks for a 1D float array."""
    n = vals.size
    if n <= 1:
        return np.ones(n, dtype=np.float64)
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(n, dtype=np.float64) / float(n - 1)
    return ranks


def select_within_shard_goldilocks(
    *,
    texts: list[Any],
    data_value: list[Any] | None,
    ic_drop: list[Any] | None,
    edu_score: list[Any] | None,
    p_trivia: list[Any] | None,
    boil_patch_frac: list[Any] | None,
    top_frac: float = 0.40,
    max_boil: float = 0.05,
    max_trivia: float = 0.25,
    min_chars: int = 160,
    rng: random.Random | None = None,
) -> list[int]:
    """Within-shard CompressNet-v4.1 Goldilocks selection with zero domain/slug starvation.

    1. Applies hard cleanliness guards (boilerplate & trivia removal, auto-relaxing `max_boil`
       to `0.10` if fewer than 25% of valid-length docs survive).
    2. Rank-normalizes `data_value`, `ic_drop`, `edu_score`, and `p_trivia` *within* the shard
       so different domains/slugs are never starved by cross-domain score scale shifts.
    3. Keeps the top `top_frac` Goldilocks slice and shuffles inside that slice so shard sampling
       stays representative rather than collapsing onto extreme top-1% length outliers.
    """
    valid_len: list[int] = [i for i, t in enumerate(texts) if t and len(str(t).strip()) >= min_chars]
    if not valid_len:
        return []

    def _filter_clean(boil_cap: float) -> list[int]:
        out: list[int] = []
        for i in valid_len:
            if boil_patch_frac is not None and boil_patch_frac[i] is not None and float(boil_patch_frac[i]) > boil_cap:
                continue
            if p_trivia is not None and p_trivia[i] is not None and float(p_trivia[i]) > max_trivia:
                continue
            out.append(i)
        return out

    clean = _filter_clean(max_boil)
    if len(clean) < max(32, int(0.25 * len(valid_len))):
        clean = _filter_clean(max(max_boil, 0.10))
    if not clean:
        clean = valid_len

    m = len(clean)
    score = np.zeros(m, dtype=np.float64)
    has_signal = False
    for col, w in (
        (data_value, 0.45),
        (ic_drop, 0.35),
        (edu_score, 0.20),
        (p_trivia, -0.15),
    ):
        if col is None:
            continue
        arr = np.array([float(col[i]) if col[i] is not None else float("nan") for i in clean], dtype=np.float64)
        finite = np.isfinite(arr)
        if not finite.any():
            continue
        med = float(np.median(arr[finite]))
        arr = np.where(finite, arr, med)
        score += w * _percentile_ranks(arr)
        has_signal = True

    if has_signal and 0.0 < top_frac < 1.0:
        keep_k = max(1, round(m * top_frac))
        top_local = np.argsort(score, kind="mergesort")[-keep_k:]
        selected = [clean[int(j)] for j in top_local]
    else:
        selected = list(clean)

    if rng is not None:
        rng.shuffle(selected)
    return selected


def pack_band_limited_iclm(
    docs: list[list[int]],
    *,
    seq_len: int,
    eos_id: int,
    iclm_frac: float = 0.80,
    min_cos: float = 0.05,
    max_cos: float = 0.65,
    sig_tokens: int = 24,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, float]]:
    """0%-GPU-FLOP Band-Limited Online Semantic Packing (ICLM) + Random Boundary Mix.

    Chains `iclm_frac` of documents greedily along rare-token cosine neighbors strictly within
    `[min_cos, max_cos]` (promoting cross-document topical/structural transfer while rejecting
    `> max_cos` near-duplicates), and mixes `1 - iclm_frac` random-order packed windows to
    preserve cross-document boundary independence.
    """
    clean_docs: list[list[int]] = []
    for d in docs:
        if len(d) < 32:
            continue
        clean_docs.append(list(d) if d[-1] == eos_id else [*d, eos_id])
    if not clean_docs:
        return np.zeros((0, seq_len), dtype=np.int32), {
            "n_docs": 0.0,
            "iclm_chain_hit_rate": 0.0,
            "iclm_mean_cos": 0.0,
            "iclm_neardup_skipped": 0.0,
        }

    rng = random.Random(seed)
    idx_all = list(range(len(clean_docs)))
    rng.shuffle(idx_all)
    n_iclm = round(len(idx_all) * max(0.0, min(1.0, iclm_frac)))
    iclm_docs = [clean_docs[i] for i in idx_all[:n_iclm]]
    rand_docs = [clean_docs[i] for i in idx_all[n_iclm:]]

    def _stream_pack(doc_list: list[list[int]]) -> list[list[int]]:
        chunks: list[list[int]] = []
        buf: list[int] = []
        for d in doc_list:
            buf.extend(d)
            while len(buf) >= seq_len:
                chunks.append(buf[:seq_len])
                buf = buf[seq_len:]
        return chunks

    chain_hits = 0
    chain_steps = 0
    cos_sum = 0.0
    neardup_skipped = 0

    ordered_iclm: list[list[int]] = []
    n_d = len(iclm_docs)
    if n_d <= 2:
        ordered_iclm = iclm_docs
    else:
        df: Counter[int] = Counter()
        doc_sets: list[set[int]] = []
        for ids in iclm_docs:
            s = {tid for tid in ids[:512] if tid >= 256 and tid != eos_id}
            if not s:
                s = {tid for tid in ids[:128] if tid != eos_id}
            doc_sets.append(s)
            for tid in s:
                df[tid] += 1

        max_df = max(2, int(0.25 * n_d))
        inv_idx: dict[int, list[int]] = defaultdict(list)
        doc_sigs: list[frozenset[int]] = []
        for di, s in enumerate(doc_sets):
            cands = [tid for tid in s if 2 <= df[tid] <= max_df]
            if len(cands) > sig_tokens:
                cands.sort(key=lambda tid: (df[tid], -tid))
                cands = cands[:sig_tokens]
            sig = frozenset(cands)
            doc_sigs.append(sig)
            for tid in sig:
                inv_idx[tid].append(di)

        visited = [False] * n_d
        next_unvisited = 0
        order: list[int] = []
        while len(order) < n_d:
            while next_unvisited < n_d and visited[next_unvisited]:
                next_unvisited += 1
            if next_unvisited >= n_d:
                break
            cur = next_unvisited
            while True:
                visited[cur] = True
                order.append(cur)
                cur_sig = doc_sigs[cur]
                if not cur_sig:
                    break
                overlap: Counter[int] = Counter()
                for tid in cur_sig:
                    for nb in inv_idx[tid]:
                        if not visited[nb]:
                            overlap[nb] += 1
                if not overlap:
                    break
                chain_steps += 1
                cur_sz = len(cur_sig)
                best_nb = -1
                best_cos = -1.0
                for nb, ov in overlap.items():
                    c = ov / math.sqrt(float(cur_sz * max(1, len(doc_sigs[nb]))))
                    if c > max_cos:
                        neardup_skipped += 1
                        continue
                    if c >= min_cos and c > best_cos:
                        best_cos = c
                        best_nb = nb
                if best_nb < 0:
                    break
                chain_hits += 1
                cos_sum += best_cos
                cur = best_nb
        ordered_iclm = [iclm_docs[i] for i in order]

    packed = _stream_pack(ordered_iclm) + _stream_pack(rand_docs)
    arr = np.asarray(packed, dtype=np.int32) if packed else np.zeros((0, seq_len), dtype=np.int32)
    stats = {
        "n_docs": float(len(clean_docs)),
        "n_seqs": float(arr.shape[0]),
        "iclm_frac": float(iclm_frac),
        "iclm_chain_hit_rate": round(chain_hits / max(1, chain_steps), 4),
        "iclm_mean_cos": round(cos_sum / max(1, chain_hits), 4),
        "iclm_neardup_skipped": float(neardup_skipped),
    }
    return arr, stats


def _tokenize_shard_list(
    *,
    repo_id: str,
    shard_list: list[str],
    tok: AutoTokenizer,
    target_tokens: int,
    tmp_dir: Path,
    token: str | None,
    data_mode: str = "uniform",
    min_dv: float = 0.0,
    max_boil: float = 1.0,
    goldilocks_top_frac: float = 0.40,
    max_doc_tokens: int = 0,
    compute_bytes: bool = False,
    max_tokens_per_shard: int | None = None,
    return_docs: bool = False,
    seed: int = 42,
) -> tuple[np.ndarray, int, list[list[int]], dict[str, float]]:
    eos = int(tok.eos_token_id if tok.eos_token_id is not None else 199999)
    buf: list[np.ndarray] = []
    docs_out: list[list[int]] = []
    tot = 0
    total_utf8_bytes = 0
    tmp_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    # Track exact CompressNet-v4.1 corpus telemetry on kept documents
    stat_sums: dict[str, float] = {
        "data_value": 0.0,
        "ic_drop": 0.0,
        "edu_score": 0.0,
        "p_gold": 0.0,
        "boil_patch_frac": 0.0,
    }
    stat_cnts: dict[str, int] = {k: 0 for k in stat_sums}
    n_scanned = 0
    n_kept_docs = 0

    for sh_i, rel in enumerate(shard_list):
        if tot >= target_tokens:
            break
        shard_tot = 0
        shard_cap = max_tokens_per_shard if max_tokens_per_shard is not None else target_tokens
        local_p = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=rel,
                repo_type="dataset",
                local_dir=str(tmp_dir),
                token=token,
            )
        )
        try:
            pf = pq.ParquetFile(local_p)
            avail_cols = set(pf.schema_arrow.names)
            want_cols = ["text"]
            for c in ("data_value", "ic_drop", "edu_score", "p_gold", "p_trivia", "boil_patch_frac", "regime"):
                if c in avail_cols:
                    want_cols.append(c)

            if data_mode == "goldilocks_iclm":
                # Read entire shard once so within-shard percentile ranking covers all 32K docs cleanly
                tbl = pf.read(columns=want_cols).to_pydict()
                texts = tbl["text"]
                n_scanned += len(texts)
                sel_idx = select_within_shard_goldilocks(
                    texts=texts,
                    data_value=tbl.get("data_value"),
                    ic_drop=tbl.get("ic_drop"),
                    edu_score=tbl.get("edu_score"),
                    p_trivia=tbl.get("p_trivia"),
                    boil_patch_frac=tbl.get("boil_patch_frac"),
                    top_frac=goldilocks_top_frac,
                    max_boil=max_boil,
                    rng=random.Random(seed + sh_i * 1009),
                )
                for s0 in range(0, len(sel_idx), 1024):
                    if tot >= target_tokens or shard_tot >= shard_cap:
                        break
                    idx_chunk = sel_idx[s0 : s0 + 1024]
                    chunk = [str(texts[i]).strip() for i in idx_chunk]
                    enc = tok(chunk, add_special_tokens=False)["input_ids"]
                    flat: list[int] = []
                    for row_i, text_i, seq in zip(idx_chunk, chunk, enc, strict=True):
                        if tot >= target_tokens or shard_tot >= shard_cap:
                            break
                        if len(seq) < 32:
                            continue
                        if max_doc_tokens > 0 and len(seq) > max_doc_tokens:
                            seq = seq[:max_doc_tokens]
                        doc_toks = [*seq, eos]
                        if return_docs:
                            docs_out.append(doc_toks)
                        flat.extend(doc_toks)
                        n_kept_docs += 1
                        for k in stat_sums:
                            col_v = tbl.get(k)
                            if col_v is not None and col_v[row_i] is not None:
                                v = float(col_v[row_i])
                                if math.isfinite(v):
                                    stat_sums[k] += v
                                    stat_cnts[k] += 1
                        if compute_bytes:
                            total_utf8_bytes += len(text_i.encode("utf-8")) + 1
                        tot += len(doc_toks)
                        shard_tot += len(doc_toks)
                    if flat:
                        buf.append(np.asarray(flat, dtype=np.int32))
            else:
                for rg in range(pf.num_row_groups):
                    if tot >= target_tokens or shard_tot >= shard_cap:
                        break
                    tbl = pf.read_row_group(rg, columns=want_cols).to_pydict()
                    texts = tbl["text"]
                    n_scanned += len(texts)
                    dvs = tbl.get("data_value")
                    boils = tbl.get("boil_patch_frac")
                    clean_idx: list[int] = []
                    for i, raw in enumerate(texts):
                        if not raw:
                            continue
                        s = str(raw).strip()
                        if len(s) < 160:
                            continue
                        if data_mode == "goldilocks":
                            if dvs is not None and dvs[i] is not None and float(dvs[i]) < min_dv:
                                continue
                            if boils is not None and boils[i] is not None and float(boils[i]) > max_boil:
                                continue
                        clean_idx.append(i)
                    if not clean_idx:
                        continue
                    for s0 in range(0, len(clean_idx), 1024):
                        if tot >= target_tokens or shard_tot >= shard_cap:
                            break
                        idx_chunk = clean_idx[s0 : s0 + 1024]
                        chunk = [str(texts[i]).strip() for i in idx_chunk]
                        enc = tok(chunk, add_special_tokens=False)["input_ids"]
                        flat = []
                        for row_i, text_i, seq in zip(idx_chunk, chunk, enc, strict=True):
                            if tot >= target_tokens or shard_tot >= shard_cap:
                                break
                            if len(seq) >= 32:
                                doc_toks = [*seq, eos]
                                if return_docs:
                                    docs_out.append(doc_toks)
                                flat.extend(doc_toks)
                                n_kept_docs += 1
                                for k in stat_sums:
                                    col_v = tbl.get(k)
                                    if col_v is not None and col_v[row_i] is not None:
                                        v = float(col_v[row_i])
                                        if math.isfinite(v):
                                            stat_sums[k] += v
                                            stat_cnts[k] += 1
                                if compute_bytes:
                                    total_utf8_bytes += len(text_i.encode("utf-8")) + 1
                                tot += len(doc_toks)
                                shard_tot += len(doc_toks)
                        if flat:
                            buf.append(np.asarray(flat, dtype=np.int32))
        finally:
            local_p.unlink(missing_ok=True)
            _ = rng  # deterministic rng retained for future extensions

    shutil.rmtree(tmp_dir, ignore_errors=True)
    if not buf:
        raise RuntimeError(f"Collected 0 tokens from {repo_id} (mode={data_mode})")
    merged = np.concatenate(buf, axis=0)
    if merged.size > target_tokens and compute_bytes and merged.size > 0:
        total_utf8_bytes = round(total_utf8_bytes * (target_tokens / merged.size))
    c_stats: dict[str, float] = {
        "n_scanned": float(n_scanned),
        "n_kept_docs": float(n_kept_docs),
    }
    for k in stat_sums:
        if stat_cnts[k] > 0:
            c_stats[f"mean_{k}"] = round(stat_sums[k] / float(stat_cnts[k]), 4)
    return merged[:target_tokens], total_utf8_bytes, docs_out, c_stats


def prepare_wave2_pack(
    *,
    data_dir: Path,
    tok: AutoTokenizer,
    seq_len: int,
    train_tokens_m: float,
    val_seqs_per_domain: int = 64,
    data_mode: str = "uniform",
    goldilocks_top_frac: float = 0.40,
    iclm_frac: float = 0.80,
    max_doc_tokens: int = 6144,
    seed: int = 42,
    token: str | None = None,
) -> tuple[Path, Path]:
    """Build or reuse cached zero-leakage Wave-2 train & eval token packs on NVMe."""
    data_dir.mkdir(parents=True, exist_ok=True)
    val_path = data_dir / f"val_wave2_t{seq_len}_s{val_seqs_per_domain}.pt"
    train_path = data_dir / f"train_wave2_{data_mode}_t{seq_len}_{train_tokens_m:.1f}m_seed{seed}.pt"

    api = HfApi(token=token)
    rng = random.Random(seed)
    tmp_root = data_dir / "_tmp_dl"
    eos_id = int(tok.eos_token_id if tok.eos_token_id is not None else 199999)

    # Build frozen zero-leakage eval pack ONCE
    if not val_path.exists():
        print(f"Building frozen zero-leakage Wave-2 eval pack ({val_seqs_per_domain} seqs/domain) ...", flush=True)
        val_by_dom: dict[str, torch.Tensor] = {}
        bpt_by_dom: dict[str, float] = {}
        val_toks = val_seqs_per_domain * seq_len
        for dom, repo_id in sorted(DOMAIN_REPOS.items()):
            all_f = api.list_repo_files(repo_id, repo_type="dataset")
            _, holdout = _split_train_and_holdout_shards(all_f)
            # Prioritize tier_s holdout shards evenly across slugs
            rng_ev = random.Random(1000 + hash(dom) % 997)
            tier_s_h = _round_robin_by_slug([f for f in holdout if "/tier_s/" in f], rng_ev)
            tier_a_h = _round_robin_by_slug([f for f in holdout if "/tier_a/" in f], rng_ev)
            ev_shards = tier_s_h + tier_a_h
            arr, n_bytes, _, _ = _tokenize_shard_list(
                repo_id=repo_id,
                shard_list=ev_shards,
                tok=tok,
                target_tokens=val_toks,
                tmp_dir=tmp_root / f"val_{dom}",
                token=token,
                data_mode="uniform",
                compute_bytes=True,
                max_tokens_per_shard=max(seq_len * 8, val_toks // max(1, min(len(ev_shards), 6))),
            )
            n_seq = arr.size // seq_len
            val_by_dom[dom] = torch.from_numpy(arr[: n_seq * seq_len].reshape(n_seq, seq_len).copy())
            bpt_by_dom[dom] = float(n_bytes) / max(1.0, float(arr.size))
            print(f"  [VAL {dom:7s}] {n_seq} seqs ({arr.size/1e3:.0f}K tok, {bpt_by_dom[dom]:.3f} B/tok)", flush=True)
        torch.save({"by_domain": val_by_dom, "bytes_per_token": bpt_by_dom, "seq_len": seq_len}, val_path)

    # Build train pack (strictly non-holdout shards!)
    if not train_path.exists():
        print(f"Building Wave-2 train pack ({train_tokens_m:.1f}M tok, mode={data_mode}) ...", flush=True)
        t0 = time.perf_counter()
        seqs_per_dom_target = int((train_tokens_m * 1e6) // 4) // seq_len
        toks_per_dom = seqs_per_dom_target * seq_len
        use_iclm = data_mode == "goldilocks_iclm"
        # Over-collect ~3% buffer for ICLM carry leftovers so each domain hits exact seqs_per_dom_target
        collect_toks = int(toks_per_dom * 1.04) if use_iclm else toks_per_dom
        parts: list[torch.Tensor] = []
        corpus_stats: dict[str, Any] = {}
        for dom_i, (dom, repo_id) in enumerate(sorted(DOMAIN_REPOS.items())):
            all_f = api.list_repo_files(repo_id, repo_type="dataset")
            train_sh, _ = _split_train_and_holdout_shards(all_f)
            tier_s = _round_robin_by_slug([f for f in train_sh if "/tier_s/" in f], rng)
            tier_a = _round_robin_by_slug([f for f in train_sh if "/tier_a/" in f], rng)
            # Round-robin across diverse source slugs (Tier-S prioritized, capped per shard)
            shards = tier_s + tier_a
            arr, _, docs_list, c_stats = _tokenize_shard_list(
                repo_id=repo_id,
                shard_list=shards,
                tok=tok,
                target_tokens=collect_toks,
                tmp_dir=tmp_root / f"tr_{dom}",
                token=token,
                data_mode=data_mode,
                min_dv=0.8 if data_mode == "goldilocks" else 0.0,
                max_boil=0.05 if data_mode in ("goldilocks", "goldilocks_iclm") else 1.0,
                goldilocks_top_frac=goldilocks_top_frac,
                max_doc_tokens=max_doc_tokens if use_iclm else 0,
                max_tokens_per_shard=max(seq_len * 64, collect_toks // max(1, min(len(shards), 8))),
                return_docs=use_iclm,
                seed=seed + dom_i * 97,
            )
            if use_iclm:
                packed_np, iclm_stats = pack_band_limited_iclm(
                    docs_list,
                    seq_len=seq_len,
                    eos_id=eos_id,
                    iclm_frac=iclm_frac,
                    min_cos=0.05,
                    max_cos=0.65,
                    sig_tokens=24,
                    seed=seed + dom_i * 131,
                )
                packed_np = packed_np[:seqs_per_dom_target]
                n_seq = int(packed_np.shape[0])
                parts.append(torch.from_numpy(packed_np.copy()))
                c_stats.update(iclm_stats)
                print(
                    f"  [TRN {dom:7s}] {n_seq} seqs ({n_seq * seq_len / 1e6:.2f}M tok, "
                    f"docs={int(c_stats['n_kept_docs'])}, dv={c_stats.get('mean_data_value', 0):.3f}, "
                    f"ic={c_stats.get('mean_ic_drop', 0):.3f}, edu={c_stats.get('mean_edu_score', 0):.3f}, "
                    f"iclm_hit={iclm_stats['iclm_chain_hit_rate'] * 100:.1f}%, cos={iclm_stats['iclm_mean_cos']:.3f})",
                    flush=True,
                )
            else:
                n_seq = arr.size // seq_len
                parts.append(torch.from_numpy(arr[: n_seq * seq_len].reshape(n_seq, seq_len).copy()))
                print(f"  [TRN {dom:7s}] {n_seq} seqs ({arr.size/1e6:.2f}M tok)", flush=True)
            corpus_stats[dom] = c_stats

        merged_t = torch.cat(parts, dim=0)
        g = torch.Generator().manual_seed(seed)
        merged_t = merged_t[torch.randperm(merged_t.shape[0], generator=g)]
        torch.save(
            {
                "tokens": merged_t,
                "seq_len": seq_len,
                "data_mode": data_mode,
                "corpus_stats": corpus_stats,
            },
            train_path,
        )
        print(f"  Saved {train_path.name}: {tuple(merged_t.shape)} in {time.perf_counter() - t0:.1f}s", flush=True)

    shutil.rmtree(tmp_root, ignore_errors=True)
    return train_path, val_path


@torch.no_grad()
def eval_4domain_fast(
    engine: FastGraftedInkling2Engine,
    val_by_domain: dict[str, torch.Tensor],
    bpt_by_domain: dict[str, float],
    *,
    device: str = "cuda",
    bs: int = 8,
    max_seqs_per_domain: int = 64,
) -> dict[str, Any]:
    engine.model.eval()
    per_dom: dict[str, dict[str, float]] = {}
    all_nll: list[float] = []
    all_bpb: list[float] = []
    all_rep: list[float] = []
    all_nov: list[float] = []
    all_cm: list[float] = []
    ln2 = math.log(2.0)

    for dom, seqs in sorted(val_by_domain.items()):
        sub = seqs[:max_seqs_per_domain]
        nll_s = rep_s = nov_s = cm_s = 0.0
        n_b = 0
        for s0 in range(0, sub.shape[0], bs):
            xb = sub[s0 : s0 + bs].to(device, dtype=torch.long, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                m = engine.compute_exact_loss_and_metrics(xb, slice_t=512, do_backward=False)
            nll_s += m["nll"]
            rep_s += m["rep_nll"]
            nov_s += m["nov_nll"]
            cm_s += m["copy_mass"]
            n_b += 1
        nll = nll_s / max(1, n_b)
        bpt = float(bpt_by_domain.get(dom, 3.8))
        bpb = nll / (ln2 * bpt)
        per_dom[dom] = {
            "nll": round(nll, 4),
            "bpb": round(bpb, 4),
            "ppl": round(math.exp(min(nll, 20.0)), 2),
            "rep_nll": round(rep_s / max(1, n_b), 4),
            "nov_nll": round(nov_s / max(1, n_b), 4),
            "copy_mass": round(cm_s / max(1, n_b), 4),
            "bytes_per_token": round(bpt, 4),
        }
        all_nll.append(nll)
        all_bpb.append(bpb)
        all_rep.append(rep_s / max(1, n_b))
        all_nov.append(nov_s / max(1, n_b))
        all_cm.append(cm_s / max(1, n_b))

    mean_nll = sum(all_nll) / max(1, len(all_nll))
    mean_bpb = sum(all_bpb) / max(1, len(all_bpb))
    return {
        "mean_nll": round(mean_nll, 4),
        "mean_bpb": round(mean_bpb, 4),
        "mean_ppl": round(math.exp(min(mean_nll, 20.0)), 2),
        "rep_nll": round(sum(all_rep) / max(1, len(all_rep)), 4),
        "nov_nll": round(sum(all_nov) / max(1, len(all_nov)), 4),
        "copy_mass": round(sum(all_cm) / max(1, len(all_cm)), 4),
        "by_domain": per_dom,
    }


def get_step_loop_passes(
    step: int,
    total_steps: int,
    *,
    full_passes: int = 3,
    loop_schedule: str = "fixed",
    r2_frac: float = 0.70,
    r3_anchor_every: int = 8,
) -> int:
    """Return active recurrent core pass count `R` for a training step.

    Under `progressive` (Anchored Progressive Loop-Depth Curriculum):
      - Step 1 runs at `full_passes` (`R=3`) to validate peak VRAM & warm all Pass-2 buffers upfront.
      - Steps `2 .. round(total_steps * r2_frac)` run at `R=2` (`-21.7%` FLOPs/tok) with periodic
        `1-in-r3_anchor_every` `R=3` anchor steps so `Coda` and `loop_router_bias[2]` stay aligned.
      - Final cooldown steps run continuously at `full_passes` (`R=3`) so 3-pass equilibrium locks in.
    """
    if loop_schedule != "progressive" or full_passes <= 2:
        return full_passes
    r2_end = round(total_steps * max(0.0, min(1.0, r2_frac)))
    if step == 1 or step > r2_end:
        return full_passes
    if r3_anchor_every > 0 and (step % r3_anchor_every == 0):
        return full_passes
    return 2


def main() -> None:
    ap = argparse.ArgumentParser(description="High-throughput Wave-2 CPT for Inkling-2-3.76B-Grafted")
    ap.add_argument("--run-name", type=str, default="inkling2-3.76b-fast-wave2-10m")
    ap.add_argument("--ckpt-dir", type=Path, default=Path("/content/ckpts/inkling2-3.6b-osai-graft-v1"))
    ap.add_argument("--work-dir", type=Path, default=Path("/content/osai_inkling2_cpt"))
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--target-tokens-m", type=float, default=10.0)
    ap.add_argument("--data-mode", choices=("uniform", "goldilocks", "goldilocks_iclm"), default="uniform")
    ap.add_argument("--goldilocks-top-frac", type=float, default=0.40)
    ap.add_argument("--iclm-frac", type=float, default=0.80)
    ap.add_argument("--max-doc-tokens", type=int, default=6144)
    ap.add_argument("--micro-bs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--ckpt-mode", choices=("none", "hybrid", "sac", "full"), default="hybrid")
    ap.add_argument("--ckpt-fraction", type=float, default=0.12)
    ap.add_argument("--fp8-linear", action="store_true")
    ap.add_argument("--fp8-moe", action="store_true")
    ap.add_argument("--nvfp4-linear", action="store_true")
    ap.add_argument("--nvfp4-moe", action="store_true")
    ap.add_argument("--nvfp4-dw-precision", choices=("fp8", "nvfp4"), default="fp8")
    ap.add_argument("--nvfp4-skip-edge-layers", type=int, default=1)
    ap.add_argument("--fp8-lm-head", action="store_true")
    ap.add_argument("--fast-rpb-attn", action="store_true")
    ap.add_argument("--cuda-graphs", action="store_true")
    ap.add_argument("--no-fp8-weight-cache", action="store_true")
    ap.add_argument("--engram-ple", action="store_true")
    ap.add_argument("--engram-ple-d-head", type=int, default=64)
    ap.add_argument("--engram-ple-d-ple", type=int, default=64)
    ap.add_argument("--engram-kv", action="store_true")
    ap.add_argument("--engram-kv-d-head", type=int, default=64)
    ap.add_argument("--engram-kv-stage-rank", type=int, default=64)
    ap.add_argument("--engram-kv-no-share-p2", action="store_true")
    ap.add_argument("--lr-sparse-bank", type=float, default=3.0e-4)
    ap.add_argument("--loop-schedule", choices=("fixed", "progressive"), default="fixed")
    ap.add_argument("--loop-r2-frac", type=float, default=0.70)
    ap.add_argument("--loop-r3-anchor-every", type=int, default=8)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--optimizer", choices=("factored_adamw", "normuon"), default="factored_adamw")
    ap.add_argument("--cautious-wd", action="store_true")
    ap.add_argument("--muon-beta1", type=float, default=0.95)
    ap.add_argument("--muon-ns-steps", type=int, default=5)
    ap.add_argument("--muon-rms-target", type=float, default=0.20)
    ap.add_argument("--swa-start-frac", type=float, default=0.0)
    ap.add_argument("--swa-every", type=int, default=8)
    ap.add_argument("--lr-base", type=float, default=1.0e-4)
    ap.add_argument("--lr-graft", type=float, default=1.0e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--val-seqs-per-domain", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-ckpt", action="store_true")
    ap.add_argument("--upload-repo", type=str, default="")
    ap.add_argument("--upload-subdir", type=str, default="")
    args = ap.parse_args()

    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(args.work_dir / "inductor_cache"))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch._dynamo.config.cache_size_limit = 128
    if hasattr(torch._dynamo.config, "recompile_limit"):
        torch._dynamo.config.recompile_limit = 128
    if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
        torch._dynamo.config.accumulated_cache_size_limit = 512

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Auto-download grafted 3.76B seed checkpoint if missing
    if not (args.ckpt_dir / "config.json").exists():
        print(f"Downloading OSAILABS/model1-seed-ckpt -> {args.ckpt_dir} ...", flush=True)
        tmp_dl = args.work_dir / "_seed_dl"
        snap = snapshot_download(
            repo_id="OSAILABS/model1-seed-ckpt",
            allow_patterns=["checkpoints/inkling2-3.6b-osai-graft-v1/*"],
            local_dir=str(tmp_dl),
            token=token,
        )
        args.ckpt_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(Path(snap) / "checkpoints/inkling2-3.6b-osai-graft-v1"), str(args.ckpt_dir))
        shutil.rmtree(tmp_dl, ignore_errors=True)

    run_dir = args.work_dir / "runs" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.ckpt_dir)

    train_path, val_path = prepare_wave2_pack(
        data_dir=args.work_dir / "data",
        tok=tok,
        seq_len=args.seq_len,
        train_tokens_m=max(args.target_tokens_m + 0.5, 10.5),
        val_seqs_per_domain=args.val_seqs_per_domain,
        data_mode=args.data_mode,
        goldilocks_top_frac=args.goldilocks_top_frac,
        iclm_frac=args.iclm_frac,
        max_doc_tokens=args.max_doc_tokens,
        seed=args.seed,
        token=token,
    )
    train_pack_d = torch.load(train_path, weights_only=False)
    train_tokens: torch.Tensor = train_pack_d["tokens"]
    corpus_stats: dict[str, Any] = dict(train_pack_d.get("corpus_stats") or {})
    val_d = torch.load(val_path, weights_only=False)
    val_by_dom: dict[str, torch.Tensor] = val_d["by_domain"]
    bpt_by_dom: dict[str, float] = val_d["bytes_per_token"]

    print(f"\n=== Loading Grafted 3.76B Checkpoint from {args.ckpt_dir} ===", flush=True)
    model = OSAIInkling2GraftedForCausalLM.load_grafted_checkpoint(
        args.ckpt_dir,
        device=device,
        experts_implementation="grouped_mm",
        upgrade_to_engram_ple=args.engram_ple,
        engram_ple_d_head=args.engram_ple_d_head,
        engram_ple_d_ple=args.engram_ple_d_ple,
        upgrade_to_engram_kv=args.engram_kv,
        engram_kv_d_head=args.engram_kv_d_head,
        engram_kv_stage_rank=args.engram_kv_stage_rank,
        engram_kv_share_pass2=not args.engram_kv_no_share_p2,
    )
    n_base = sum(p.numel() for p in model.base_parameters())
    n_graft = sum(p.numel() for p in model.graft_parameters())
    full_passes = int(model.base.config.loop_num_passes)
    flops_per_tok_by_r: dict[int, float] = {
        r: compute_inkling2_exact_flops_per_token(model.base.config, model.graft_cfg, args.seq_len, n_passes_override=r)
        for r in range(1, full_passes + 1)
    }
    flops_per_tok = flops_per_tok_by_r[full_passes]
    kv_stats = compute_inkling2_kv_bytes_per_token(model.base.config, model.graft_cfg)

    engine = FastGraftedInkling2Engine(
        model,
        seq_len=args.seq_len,
        compile_layers=not args.no_compile,
        ckpt_mode=args.ckpt_mode,
        ckpt_fraction=args.ckpt_fraction,
        use_fp8_linear=args.fp8_linear,
        use_fp8_moe=args.fp8_moe,
        use_nvfp4_linear=args.nvfp4_linear,
        use_nvfp4_moe=args.nvfp4_moe,
        nvfp4_dw_precision=args.nvfp4_dw_precision,
        nvfp4_skip_edge_layers=args.nvfp4_skip_edge_layers,
        use_fp8_lm_head=args.fp8_lm_head,
        use_fast_rpb_attn=args.fast_rpb_attn,
        use_cuda_graphs=args.cuda_graphs,
        cache_fp8_weights=not args.no_fp8_weight_cache,
        router_bias_gamma=1e-3,
    )
    if args.cuda_graphs:
        engine.preallocate_static_grads()

    opt: Any
    if args.optimizer == "normuon":
        opt = FusedPolarExpressNorMuonSR(
            model,
            lr_base=args.lr_base,
            lr_graft=args.lr_graft,
            lr_sparse_bank=args.lr_sparse_bank,
            weight_decay=args.weight_decay,
            muon_beta1=args.muon_beta1,
            muon_beta2=0.95,
            adam_betas=(0.9, 0.95),
            ns_steps=args.muon_ns_steps,
            nesterov=True,
            rms_target=args.muon_rms_target,
            cautious_wd=args.cautious_wd,
            seed=args.seed,
        )
        opt_desc = (
            f"FusedPolarExpressNorMuonSR(muon={opt.n_muon_params / 1e9:.3f}B, "
            f"adam={opt.n_adam_params / 1e9:.3f}B, lr_sparse={args.lr_sparse_bank:.1e}, "
            f"ns={args.muon_ns_steps}, rms={args.muon_rms_target}, cwd={args.cautious_wd})"
        )
    else:
        pgs: list[dict[str, Any]] = [
            {"params": model.base_parameters(), "lr": args.lr_base, "lr_mult": 1.0, "weight_decay": args.weight_decay}
        ]
        if n_graft > 0:
            pgs.append(
                {
                    "params": model.graft_parameters(),
                    "lr": args.lr_graft,
                    "lr_mult": args.lr_graft / args.lr_base,
                    "weight_decay": args.weight_decay,
                }
            )
        opt = FusedStochasticBF16FactoredAdamW(
            pgs, betas=(0.9, 0.95), weight_decay=args.weight_decay, seed=args.seed, cautious_wd=args.cautious_wd
        )
        opt_desc = f"FusedStochasticBF16FactoredAdamW(cwd={args.cautious_wd})"

    toks_per_step = args.micro_bs * args.grad_accum * args.seq_len
    total_steps = max(1, round((args.target_tokens_m * 1e6) / toks_per_step))
    warmup_steps = max(8, int(total_steps * 0.08))
    swa_start_step = round(total_steps * args.swa_start_frac) if args.swa_start_frac > 0.0 else total_steps + 1
    swa: CpuSwaAverager | None = CpuSwaAverager(model) if args.swa_start_frac > 0.0 else None
    print(
        f"=== RUN [{args.run_name}] | {(n_base + n_graft) / 1e9:.3f}B params "
        f"(base={n_base / 1e9:.3f}B + graft={n_graft / 1e6:.2f}M) | {flops_per_tok / 1e9:.2f} GFLOPs/tok (R={full_passes}) ===\n"
        f"  steps={total_steps} | tok/step={toks_per_step:,} (B={args.micro_bs} x ga={args.grad_accum} x T={args.seq_len}) | "
        f"target={total_steps * toks_per_step / 1e6:.2f}M tok | ckpt={args.ckpt_mode}({args.ckpt_fraction}) | "
        f"fp8_linear={args.fp8_linear} fp8_moe={args.fp8_moe} "
        f"nvfp4_linear={args.nvfp4_linear} nvfp4_moe={args.nvfp4_moe} "
        f"(dw={args.nvfp4_dw_precision}, skip_edge={args.nvfp4_skip_edge_layers}) "
        f"fp8_lm_head={args.fp8_lm_head} fast_rpb={args.fast_rpb_attn} cuda_graphs={args.cuda_graphs} "
        f"fp8_cache={not args.no_fp8_weight_cache} | engram_kv={model.graft_cfg.enable_engram_kv}"
        f"(p2_share={model.graft_cfg.engram_kv_share_pass2}, r={model.graft_cfg.engram_kv_stage_rank}, "
        f"kv={kv_stats['kv_bytes_per_tok'] / 1024:.1f}KB/tok [{-kv_stats['kv_savings_pct']:+.1f}%]) | "
        f"data={args.data_mode} | loop={args.loop_schedule}"
        f"(r2_frac={args.loop_r2_frac}, anc={args.loop_r3_anchor_every}) | swa_start={swa_start_step}\n"
        f"  opt={opt_desc}",
        flush=True,
    )

    t_ev0 = time.perf_counter()
    pre_ev = eval_4domain_fast(
        engine, val_by_dom, bpt_by_dom, device=device, bs=min(8, args.micro_bs), max_seqs_per_domain=args.val_seqs_per_domain
    )
    print(
        f"  [EVAL step=  0] mean_nll={pre_ev['mean_nll']:.4f} | mean_bpb={pre_ev['mean_bpb']:.4f} "
        f"(PPL {pre_ev['mean_ppl']:.2f}) | rep={pre_ev['rep_nll']:.4f} nov={pre_ev['nov_nll']:.4f} "
        f"cm={pre_ev['copy_mass'] * 100:.2f}% | ({time.perf_counter() - t_ev0:.1f}s)\n"
        f"    by_dom={ {k: {'nll': v['nll'], 'bpb': v['bpb']} for k, v in pre_ev['by_domain'].items()} }",
        flush=True,
    )

    metrics_f = (run_dir / "train_metrics.jsonl").open("w", encoding="utf-8")
    eval_hist: list[dict[str, Any]] = [{"step": 0, "tokens_m": 0.0, **pre_ev}]
    torch.cuda.reset_peak_memory_stats()
    t_run_start = time.perf_counter()
    t_steady_start: float | None = None
    steady_tok_start = 0
    steady_flops_start = 0.0
    steady_eval_sec = 0.0
    cum_direct_flops = 0.0
    r2_steps = 0
    r3_steps = 0
    step_ms_hist: list[float] = []
    opt_ms_hist: list[float] = []
    ptr = 0
    n_seqs = train_tokens.shape[0]
    peak_tflops_bf16 = 504.0

    try:
        for step in range(1, total_steps + 1):
            step_r = get_step_loop_passes(
                step,
                total_steps,
                full_passes=full_passes,
                loop_schedule=args.loop_schedule,
                r2_frac=args.loop_r2_frac,
                r3_anchor_every=args.loop_r3_anchor_every,
            )
            step_fpt = flops_per_tok_by_r[step_r]
            if step_r == 2:
                r2_steps += 1
            else:
                r3_steps += 1

            if step <= warmup_steps:
                lr_cur = args.lr_base * (step / warmup_steps)
            else:
                prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                lr_cur = args.lr_base * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr_cur * float(pg.get("lr_mult", 1.0))

            model.train()
            opt.zero_grad(set_to_none=not args.cuda_graphs)
            torch.cuda.synchronize()
            ts0 = time.perf_counter()

            nll_acc = torch.zeros((), device=device, dtype=torch.float32)
            cm_acc = torch.zeros((), device=device, dtype=torch.float32)
            for _ in range(args.grad_accum):
                if ptr + args.micro_bs > n_seqs:
                    ptr = 0
                xb = train_tokens[ptr : ptr + args.micro_bs].to(device, dtype=torch.long, non_blocking=True)
                ptr += args.micro_bs
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    res = engine.compute_exact_loss_and_metrics(
                        xb,
                        slice_t=512,
                        grad_accum=args.grad_accum,
                        do_backward=True,
                        return_gpu_tensors=True,
                        n_passes=step_r,
                    )
                nll_acc = nll_acc + res["nll"]
                cm_acc = cm_acc + res["copy_mass"]

            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            torch.cuda.synchronize()
            t_opt0 = time.perf_counter()
            opt.step()
            engine.refresh_fp8_weight_cache()
            torch.cuda.synchronize()
            opt_ms = (time.perf_counter() - t_opt0) * 1000.0
            bal = engine.update_router_biases()
            torch.cuda.synchronize()
            step_ms = (time.perf_counter() - ts0) * 1000.0
            step_flops = float(toks_per_step) * step_fpt
            cum_direct_flops += step_flops

            # Start steady-state clock after step 2 (excludes 1-time TorchInductor compile warmup!)
            if step == 2:
                t_steady_start = time.perf_counter()
                steady_tok_start = step * toks_per_step
                steady_flops_start = cum_direct_flops

            s_nll, s_cm = (torch.stack([nll_acc, cm_acc]) / float(args.grad_accum)).tolist()
            tok_seen = step * toks_per_step
            inst_tps = toks_per_step / max(1e-4, step_ms / 1000.0)
            if t_steady_start is not None and step > 2:
                steady_dt = max(1e-3, (time.perf_counter() - t_steady_start) - steady_eval_sec)
                steady_tps = (tok_seen - steady_tok_start) / steady_dt
                mfu_pct = ((cum_direct_flops - steady_flops_start) / steady_dt) / (peak_tflops_bf16 * 1e12) * 100.0
                step_ms_hist.append(step_ms)
                opt_ms_hist.append(opt_ms)
            else:
                steady_tps = inst_tps
                mfu_pct = (inst_tps * step_fpt) / (peak_tflops_bf16 * 1e12) * 100.0
            peak_gb = torch.cuda.max_memory_allocated() / 1e9

            rec = {
                "step": step,
                "tokens": tok_seen,
                "n_passes": step_r,
                "step_flops": step_flops,
                "cum_direct_flops": cum_direct_flops,
                "nll": round(float(s_nll), 4),
                "copy_mass": round(float(s_cm), 4),
                "lr_base": lr_cur,
                "grad_norm": round(gn, 3),
                "step_ms": round(step_ms, 1),
                "opt_ms": round(opt_ms, 1),
                "inst_tok_per_s": round(inst_tps, 1),
                "steady_tok_per_s": round(steady_tps, 1),
                "mfu_pct": round(mfu_pct, 2),
                "peak_vram_gb": round(peak_gb, 2),
                **bal,
            }
            metrics_f.write(json.dumps(rec) + "\n")
            metrics_f.flush()

            if step <= 3 or step % 20 == 0 or step == total_steps:
                wall_m = (time.perf_counter() - t_run_start) / 60.0
                print(
                    f"  step={step:3d}/{total_steps} [R={step_r}] | +{tok_seen / 1e6:5.2f}M tok | "
                    f"nll={s_nll:.4f} cm={s_cm * 100:4.2f}% | "
                    f"exp={bal['active_exp_mean']:.1f}/32 [{bal['max_exp_share'] * 100:.1f}%] | "
                    f"gn={gn:.2f} | {inst_tps / 1e3:5.2f}k ({steady_tps / 1e3:5.2f}k stdy) tok/s | "
                    f"MFU={mfu_pct:4.1f}% | opt={opt_ms:4.0f}ms | vram={peak_gb:.1f}GB | {wall_m:.1f}m",
                    flush=True,
                )

            if swa is not None and step >= swa_start_step and ((step - swa_start_step) % args.swa_every == 0 or step == total_steps):
                t_sw0 = time.perf_counter()
                n_snaps = swa.update(model)
                if t_steady_start is not None:
                    steady_eval_sec += time.perf_counter() - t_sw0
                if n_snaps == 1 or step == total_steps:
                    print(f"  [CPU-SWA] snapshot #{n_snaps} at step={step} ({time.perf_counter() - t_sw0:.2f}s)", flush=True)

            if step % args.eval_every == 0 or step == total_steps:
                te0 = time.perf_counter()
                ev = eval_4domain_fast(
                    engine,
                    val_by_dom,
                    bpt_by_dom,
                    device=device,
                    bs=min(8, args.micro_bs),
                    max_seqs_per_domain=args.val_seqs_per_domain,
                )
                if t_steady_start is not None:
                    steady_eval_sec += time.perf_counter() - te0
                eval_hist.append(
                    {
                        "step": step,
                        "tokens_m": round(tok_seen / 1e6, 2),
                        "cum_direct_flops": cum_direct_flops,
                        **ev,
                    }
                )
                print(
                    f"  [EVAL step={step:3d}] mean_nll={ev['mean_nll']:.4f} (Δ={ev['mean_nll'] - pre_ev['mean_nll']:+.4f}) | "
                    f"mean_bpb={ev['mean_bpb']:.4f} (PPL {ev['mean_ppl']:.2f}) | "
                    f"rep={ev['rep_nll']:.4f} nov={ev['nov_nll']:.4f} cm={ev['copy_mass'] * 100:.2f}%",
                    flush=True,
                )
    finally:
        metrics_f.close()

    post_eval_raw = eval_hist[-1]
    post_eval_swa: dict[str, Any] | None = None
    swa_selected = False
    if swa is not None and swa.n_snapshots >= 2:
        swa.swap_in(model)
        engine.refresh_fp8_weight_cache()
        ev_swa = eval_4domain_fast(
            engine,
            val_by_dom,
            bpt_by_dom,
            device=device,
            bs=min(8, args.micro_bs),
            max_seqs_per_domain=args.val_seqs_per_domain,
        )
        post_eval_swa = {"step": total_steps, "tokens_m": round(total_steps * toks_per_step / 1e6, 2), "is_swa": True, "swa_snapshots": swa.n_snapshots, **ev_swa}
        print(
            f"  [EVAL SWA ({swa.n_snapshots} snaps)] mean_nll={ev_swa['mean_nll']:.4f} "
            f"(Δ_pre={ev_swa['mean_nll'] - pre_ev['mean_nll']:+.4f}, Δ_raw={ev_swa['mean_nll'] - post_eval_raw['mean_nll']:+.4f}) | "
            f"mean_bpb={ev_swa['mean_bpb']:.4f} (PPL {ev_swa['mean_ppl']:.2f}) | "
            f"by_dom={ {k: {'nll': v['nll'], 'bpb': v['bpb']} for k, v in ev_swa['by_domain'].items()} }",
            flush=True,
        )
        if ev_swa["mean_bpb"] <= post_eval_raw["mean_bpb"]:
            swa_selected = True
        else:
            swa.restore(model)
            engine.refresh_fp8_weight_cache()

    final_ev = post_eval_swa if (swa_selected and post_eval_swa is not None) else post_eval_raw

    # When training in FP8/NVFP4, also verify final Wave-2 holdout in exact pure BF16 for apples-to-apples frontier parity!
    post_eval_exact_bf16: dict[str, Any] | None = None
    if args.fp8_linear or args.fp8_moe or args.nvfp4_linear or args.nvfp4_moe or args.fp8_lm_head:
        bf16_eval_eng = FastGraftedInkling2Engine(
            model,
            seq_len=args.seq_len,
            compile_layers=False,
            ckpt_mode="none",
            ckpt_fraction=0.0,
            use_fp8_linear=False,
            use_fp8_moe=False,
            use_nvfp4_linear=False,
            use_nvfp4_moe=False,
            use_fp8_lm_head=False,
            use_fast_rpb_attn=True,
            cache_fp8_weights=False,
        )
        post_eval_exact_bf16 = eval_4domain_fast(
            bf16_eval_eng,
            val_by_dom,
            bpt_by_dom,
            device=device,
            bs=min(8, args.micro_bs),
            max_seqs_per_domain=args.val_seqs_per_domain,
        )
        print(
            f"  [EVAL FINAL EXACT-BF16] mean_nll={post_eval_exact_bf16['mean_nll']:.4f} "
            f"(Δ_fp8={post_eval_exact_bf16['mean_nll'] - final_ev['mean_nll']:+.4f}) | "
            f"mean_bpb={post_eval_exact_bf16['mean_bpb']:.4f} (PPL {post_eval_exact_bf16['mean_ppl']:.2f}) | "
            f"by_dom={ {k: {'nll': v['nll'], 'bpb': v['bpb']} for k, v in post_eval_exact_bf16['by_domain'].items()} }",
            flush=True,
        )
        del bf16_eval_eng

    diag = model.graft_diagnostics()
    wall_total_s = time.perf_counter() - t_run_start
    steady_dt_final = max(1e-3, ((time.perf_counter() - t_steady_start) - steady_eval_sec) if t_steady_start else wall_total_s)
    steady_toks = (total_steps * toks_per_step - steady_tok_start) if t_steady_start else (total_steps * toks_per_step)
    steady_flops = (cum_direct_flops - steady_flops_start) if t_steady_start else cum_direct_flops
    final_steady_tps = steady_toks / steady_dt_final
    final_mfu = (steady_flops / steady_dt_final) / (peak_tflops_bf16 * 1e12) * 100.0
    total_direct_flops = cum_direct_flops
    full_r3_direct_flops = float(total_steps * toks_per_step) * flops_per_tok
    effective_flops_per_tok = total_direct_flops / max(1.0, float(total_steps * toks_per_step))
    flop_savings_pct = (1.0 - total_direct_flops / max(1.0, full_r3_direct_flops)) * 100.0

    # Greedy generation probes (using clean eager model.generate_greedy)
    prompts = {
        "code": 'def binary_search(arr: list[int], target: int) -> int:\n    """Return index of target in sorted arr, or -1 if absent."""\n',
        "math": "Problem: Solve for x: 3x + 7 = 22. Show your steps.\nSolution:\n",
        "science": "In thermodynamics, the second law states that the total entropy of an isolated system",
        "copy_test": "Context: The verification code for station Alpha is XQ-9471-ZETA.\nQuestion: What is the verification code for station Alpha?\nAnswer: The verification code for station Alpha is",
    }
    samples: dict[str, str] = {}
    for k, pr in prompts.items():
        samples[k] = model.generate_greedy(tok, pr, max_new_tokens=48)
        print(f"  [GEN {k:9s}] {samples[k]!r}", flush=True)

    ckpt_out_str: str | None = None
    hf_sha: str | None = None
    if args.save_ckpt:
        ckpt_dir = Path("/tmp") / f"{args.run_name}_hf"
        if ckpt_dir.exists():
            shutil.rmtree(ckpt_dir)
        model.save_grafted_checkpoint(ckpt_dir, tok)
        shutil.copy2(
            Path(__file__).parent / "modeling_osai_inkling2_graft.py",
            ckpt_dir / "modeling_osai_inkling2_graft.py",
        )
        ckpt_out_str = str(ckpt_dir)
        if args.upload_repo and args.upload_subdir:
            api = HfApi(token=token)
            api.upload_folder(
                folder_path=str(ckpt_dir),
                repo_id=args.upload_repo,
                path_in_repo=args.upload_subdir,
                repo_type="model",
                commit_message=(
                    f"Upload {args.run_name} ({total_steps * toks_per_step / 1e6:.2f}M Wave-2 tok, "
                    f"NLL {pre_ev['mean_nll']:.4f} -> {final_ev['mean_nll']:.4f}, {final_steady_tps:.0f} tok/s)"
                ),
            )
            hf_sha = str(api.model_info(args.upload_repo).sha)
            print(f"PUBLISHED {args.upload_repo}/{args.upload_subdir} @ {hf_sha}", flush=True)

    report = {
        "run_name": args.run_name,
        "init_checkpoint": "OSAILABS/model1-seed-ckpt/checkpoints/inkling2-3.6b-osai-graft-v1",
        "n_base_params": n_base,
        "n_graft_params": n_graft,
        "n_total_params": n_base + n_graft,
        "flops_per_token": effective_flops_per_tok,
        "full_r3_flops_per_token": flops_per_tok,
        "r2_flops_per_token": flops_per_tok_by_r.get(2, flops_per_tok),
        "total_tokens": total_steps * toks_per_step,
        "total_direct_flops": total_direct_flops,
        "full_r3_direct_flops": full_r3_direct_flops,
        "flop_savings_pct": round(flop_savings_pct, 2),
        "loop_schedule": args.loop_schedule,
        "loop_r2_frac": args.loop_r2_frac,
        "loop_r3_anchor_every": args.loop_r3_anchor_every,
        "r2_steps": r2_steps,
        "r3_steps": r3_steps,
        "seq_len": args.seq_len,
        "micro_bs": args.micro_bs,
        "grad_accum": args.grad_accum,
        "ckpt_mode": args.ckpt_mode,
        "ckpt_fraction": args.ckpt_fraction,
        "fp8_linear": args.fp8_linear,
        "fp8_moe": args.fp8_moe,
        "nvfp4_linear": args.nvfp4_linear,
        "nvfp4_moe": args.nvfp4_moe,
        "nvfp4_dw_precision": args.nvfp4_dw_precision,
        "nvfp4_skip_edge_layers": args.nvfp4_skip_edge_layers,
        "fp8_lm_head": args.fp8_lm_head,
        "fast_rpb_attn": args.fast_rpb_attn,
        "cuda_graphs": args.cuda_graphs,
        "fp8_weight_cache": not args.no_fp8_weight_cache,
        "engram_ple": bool(model.graft_cfg.enable_engram_ple),
        "engram_kv": bool(model.graft_cfg.enable_engram_kv),
        "engram_kv_share_pass2": bool(model.graft_cfg.engram_kv_share_pass2),
        "engram_kv_stage_rank": int(model.graft_cfg.engram_kv_stage_rank),
        "lr_sparse_bank": float(args.lr_sparse_bank),
        **kv_stats,
        "data_mode": args.data_mode,
        "goldilocks_top_frac": args.goldilocks_top_frac,
        "iclm_frac": args.iclm_frac,
        "max_doc_tokens": args.max_doc_tokens,
        "corpus_stats": corpus_stats,
        "optimizer": args.optimizer,
        "cautious_wd": args.cautious_wd,
        "swa_start_frac": args.swa_start_frac,
        "swa_selected": swa_selected,
        "wall_minutes": round(wall_total_s / 60.0, 2),
        "steady_tok_per_s": round(final_steady_tps, 1),
        "speedup_vs_baseline_1843": round(final_steady_tps / 1843.4, 2),
        "mfu_pct": round(final_mfu, 2),
        "median_step_ms": round(float(np.median(step_ms_hist)) if step_ms_hist else 0.0, 1),
        "median_opt_ms": round(float(np.median(opt_ms_hist)) if opt_ms_hist else 0.0, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "pre_eval": pre_ev,
        "post_eval_raw": post_eval_raw,
        "post_eval_swa": post_eval_swa,
        "post_eval_exact_bf16": post_eval_exact_bf16,
        "post_eval": final_ev,
        "delta_nll": round(final_ev["mean_nll"] - pre_ev["mean_nll"], 4),
        "delta_bpb": round(final_ev["mean_bpb"] - pre_ev["mean_bpb"], 4),
        "eval_history": eval_hist,
        "graft_diagnostics": diag,
        "samples": samples,
        "ckpt_dir": ckpt_out_str,
        "hf_sha": hf_sha,
    }
    (run_dir / "cpt_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== CPT RUN COMPLETE ===", flush=True)
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "run_name",
                    "total_tokens",
                    "wall_minutes",
                    "steady_tok_per_s",
                    "speedup_vs_baseline_1843",
                    "mfu_pct",
                    "peak_vram_gb",
                    "delta_nll",
                    "delta_bpb",
                    "graft_diagnostics",
                )
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
