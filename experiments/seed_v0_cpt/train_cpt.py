"""Streaming Continued Pretraining (CPT) for Model 1 Seed-v0 over curated `OSAILABS` HF shards.

Features:
  - Loads private `OSAILABS/model1-seed-ckpt` (SafeTensors backbone + Engrams + JEPA head + 64K tokenizer)
  - Streams curated Parquet shards directly from `OSAILABS/model1-pretrain-{math,code,web,science}`
    with domain mixing weights, async background shard prefetching, and multi-threaded Rust `tiktoken`
  - Uses each repo's deterministic 1% `eval/` holdout shards for leak-free per-domain validation
  - Supports joint CE + Multi-Span EMA-JEPA, variable loop-depth curriculum, Engram bank dropout,
    aux-free MoE `router_bias` load balancing, Batched Muon + AdamW, and periodic **private** HF sync

Usage (Colab Blackwell G4):
    python -m experiments.seed_v0_cpt.train_cpt \
        --seed-tag seed-v0-rl \
        --run-tag cpt-v1-500m \
        --target-tokens 500000000 \
        --use-jepa \
        --hf-push-every 2000
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import random
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.seed_v0_cpt.engram import EngramBank, EngramBankSpec
from experiments.seed_v0_cpt.geometry import EigenSWATracker, teleport_quat_gp_
from experiments.seed_v0_cpt.hf_sync import (
    DEFAULT_PRIVATE_CKPT_REPO,
    download_seed_bundle,
    upload_checkpoint_tag,
)
from experiments.seed_v0_cpt.jepa import MultiSpanJepaConfig, MultiSpanJepaHead
from experiments.seed_v0_cpt.kernels import (
    build_coarse_doc_block_mask,
    build_doc_block_mask,
    chunked_linear_ce,
    chunked_weighted_linear_ce,
)
from experiments.seed_v0_cpt.model import SeedV0Budget, SeedV0Config, SeedV0Model
from experiments.seed_v0_cpt.mtp import (
    MTPConfig,
    MultiTokenPredictionHead,
    build_best_fit_packed_sequences,
    build_iclm_packed_sequences,
)
from experiments.seed_v0_cpt.optim import BatchedMuonAdamW
from experiments.seed_v0_cpt.ple import PerLayerEmbeddingBank, PLEConfig
from experiments.seed_v0_cpt.tokenizer import Model1Tokenizer64K
from experiments.seed_v0_cpt.vision_jepa import VisionJepaBridge, VisionJepaConfig

DEFAULT_DOMAIN_REPOS: dict[str, tuple[str, float]] = {
    "math": ("OSAILABS/model1-pretrain-math", 0.35),
    "code": ("OSAILABS/model1-pretrain-code", 0.25),
    "web": ("OSAILABS/model1-pretrain-web", 0.25),
    "science": ("OSAILABS/model1-pretrain-science", 0.15),
}


@dataclass(frozen=True)
class DomainShardPool:
    name: str
    repo_id: str
    weight: float
    train_shards: list[str]
    eval_shards: list[str]


def discover_domain_pools(
    domain_spec: dict[str, tuple[str, float]],
    *,
    tier_filter: str = "all",
) -> list[DomainShardPool]:
    """List train and 1%-holdout eval Parquet shards across `OSAILABS/model1-pretrain-*`."""
    from huggingface_hub import HfApi  # type: ignore[import-not-found]

    api = HfApi()
    pools: list[DomainShardPool] = []
    for name, (repo_id, weight) in domain_spec.items():
        if weight <= 0.0:
            continue
        info = api.dataset_info(repo_id)
        all_parquets = sorted(
            s.rfilename for s in (info.siblings or []) if s.rfilename.endswith(".parquet")
        )
        eval_shards = [p for p in all_parquets if "/eval/" in p or p.startswith("eval/")]
        train_shards = [p for p in all_parquets if p not in set(eval_shards)]
        if tier_filter == "tier_s":
            tier_s = [p for p in train_shards if "/tier_s/" in p or "tier_s" in p]
            if tier_s:
                train_shards = tier_s
        if not eval_shards and len(train_shards) >= 2:
            # Deterministically reserve the final shard of each domain strictly for held-out eval
            eval_shards = [train_shards[-1]]
            train_shards = train_shards[:-1]
        if not train_shards:
            continue
        pools.append(
            DomainShardPool(
                name=name,
                repo_id=repo_id,
                weight=float(weight),
                train_shards=train_shards,
                eval_shards=eval_shards,
            )
        )
    if not pools:
        raise RuntimeError("No training Parquet shards discovered from configured HF datasets.")
    return pools


def _read_parquet_texts(local_path: str, max_rows: int | None = None) -> list[str]:
    import pyarrow.parquet as pq  # type: ignore[import-not-found]

    pf = pq.ParquetFile(local_path)
    cols = pf.schema_arrow.names
    text_col = "text" if "text" in cols else cols[0]
    texts: list[str] = []
    for batch in pf.iter_batches(batch_size=4096, columns=[text_col]):
        col = batch.column(0).to_pylist()
        for val in col:
            if isinstance(val, str) and val:
                texts.append(val)
                if max_rows is not None and len(texts) >= max_rows:
                    return texts
    return texts


def partition_domain_shards(
    train_shards: list[str],
    *,
    min_cursors: int = 4,
    rng: random.Random | None = None,
) -> list[list[str]]:
    """Group shards by sub-corpus prefix and split large single-prefix pools across `>= min_cursors`.

    Prevents single-prefix domains (such as 24-shard `OSAILABS/model1-pretrain-code`) from reading
    hundreds of millions of tokens from one shard sequentially, eliminating mid-run domain oscillation.
    """
    from collections import defaultdict

    grouped: dict[str, list[str]] = defaultdict(list)
    for s in train_shards:
        parts = s.split("/")
        # Group strictly by directory prefix (up to 2 levels), never by the leaf parquet filename
        dir_parts = parts[:-1]
        prefix = "/".join(dir_parts[:2]) if dir_parts else ""
        grouped[prefix].append(s)

    groups = [list(sh_list) for _, sh_list in sorted(grouped.items())]
    target = max(1, int(min_cursors))
    if len(groups) >= target or len(train_shards) <= 1:
        return groups

    max_possible = min(target, len(train_shards))
    while len(groups) < max_possible:
        big_i = max(range(len(groups)), key=lambda i: len(groups[i]))
        big = groups[big_i]
        if len(big) <= 1:
            break
        if rng is not None:
            rng.shuffle(big)
        n_parts = min(len(big), 1 + (max_possible - len(groups)))
        splits = [big[k::n_parts] for k in range(n_parts)]
        groups[big_i : big_i + 1] = [sp for sp in splits if sp]
    return groups


def filter_sluice_batch(
    texts: list[Any],
    *,
    data_values: list[Any] | None = None,
    ic_drops: list[Any] | None = None,
    boil_fracs: list[Any] | None = None,
    regimes: list[Any] | None = None,
    top_frac: float = 1.0,
    exclude_incompressible: bool = False,
    min_keep: int = 32,
) -> list[str]:
    """Filter a Parquet row batch by pre-computed Sluice density metadata (`data_value`, `ic_drop`).

    Drops `regime == 'Incompressible'` (when enabled and enough clean docs remain) and keeps the
    highest-density `top_frac` slice ranked by `data_value + 0.5 * ic_drop - 0.5 * boil_patch_frac`.
    """
    n = len(texts)
    valid_idxs = [i for i in range(n) if isinstance(texts[i], str) and texts[i]]
    if not valid_idxs:
        return []

    if exclude_incompressible and regimes is not None:
        clean_idxs = [
            i for i in valid_idxs if str(regimes[i] or "").strip().lower() != "incompressible"
        ]
        if len(clean_idxs) >= min(min_keep, len(valid_idxs)):
            valid_idxs = clean_idxs

    frac = float(top_frac)
    if frac >= 0.999 or (data_values is None and ic_drops is None):
        return [str(texts[i]) for i in valid_idxs]

    def _fval(arr: list[Any] | None, idx: int) -> float:
        if arr is None:
            return 0.0
        v = arr[idx]
        if v is None:
            return 0.0
        fv = float(v)
        return fv if math.isfinite(fv) else 0.0

    scored = [
        (
            _fval(data_values, i) + 0.5 * _fval(ic_drops, i) - 0.5 * _fval(boil_fracs, i),
            i,
        )
        for i in valid_idxs
    ]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    k = max(min(min_keep, len(scored)), round(len(scored) * max(0.05, min(1.0, frac))))
    return [str(texts[i]) for _, i in scored[:k]]


class StreamingHFMixLoader:
    """Background-prefetched, domain-weighted, EOD-packed token sequence streamer."""

    def __init__(
        self,
        pools: list[DomainShardPool],
        tokenizer: Model1Tokenizer64K,
        *,
        seq_len: int = 512,
        batch_size: int = 64,
        seed: int = 42,
        tok_threads: int = 16,
        prefetch_batches: int = 16,
        pack_docs: bool = False,
        iclm_pack: bool = False,
        iclm_mix_prob: float = 1.0,
        mask_eod_cross_doc: bool = False,
        min_cursors_per_domain: int = 4,
        sluice_top_frac: float = 1.0,
        sluice_exclude_incompressible: bool = False,
        cache_dir: str | Path = "/content/osai_cpt/hf_cache",
    ) -> None:
        self.pools = pools
        self.tokenizer = tokenizer
        self.seq_len = int(seq_len)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.tok_threads = int(tok_threads)
        self.pack_docs = bool(pack_docs)
        self.iclm_pack = bool(iclm_pack)
        self.iclm_mix_prob = max(0.0, min(1.0, float(iclm_mix_prob)))
        self.mask_eod_cross_doc = bool(mask_eod_cross_doc)
        self.min_cursors_per_domain = max(1, int(min_cursors_per_domain))
        self.sluice_top_frac = float(sluice_top_frac)
        self.sluice_exclude_incompressible = bool(sluice_exclude_incompressible)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._queue: queue.Queue[tuple[np.ndarray, np.ndarray]] = queue.Queue(
            maxsize=max(2, int(prefetch_batches))
        )
        self._pin_ring: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        self._pin_idx = 0
        self._stop = threading.Event()
        self._err: BaseException | None = None
        self._domain_tokens: dict[str, int] = {p.name: 0 for p in pools}
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

        try:
            rng = random.Random(self.seed)
            eod = self.tokenizer.eod_id
            chunk_len = self.seq_len + 1
            weights = [p.weight for p in self.pools]
            w_sum = sum(weights)
            norm_weights = [w / w_sum for w in weights]

            sluice_top_frac = self.sluice_top_frac
            sluice_excl_incomp = self.sluice_exclude_incompressible
            use_sluice_filter = (sluice_top_frac < 0.999) or sluice_excl_incomp

            class _SubCorpusCursor:
                def __init__(self, repo_id: str, shards: list[str], cache_dir: Path) -> None:
                    self.repo_id = repo_id
                    self.shards = list(shards)
                    rng.shuffle(self.shards)
                    self.cache_dir = cache_dir
                    self.shard_idx = 0
                    self._batch_iter: Any = None
                    self._col_names: list[str] = []
                    self._doc_buf: list[str] = []

                def _open_next_shard(self) -> None:
                    if self.shard_idx >= len(self.shards):
                        rng.shuffle(self.shards)
                        self.shard_idx = 0
                    shard = self.shards[self.shard_idx]
                    self.shard_idx += 1
                    local_path = hf_hub_download(
                        repo_id=self.repo_id,
                        repo_type="dataset",
                        filename=shard,
                        cache_dir=str(self.cache_dir),
                    )
                    pf = pq.ParquetFile(local_path)
                    cols = pf.schema_arrow.names
                    text_col = "text" if "text" in cols else cols[0]
                    read_cols = [text_col]
                    if use_sluice_filter:
                        for mc in ("data_value", "ic_drop", "boil_patch_frac", "regime"):
                            if mc in cols:
                                read_cols.append(mc)
                    self._col_names = read_cols
                    self._batch_iter = pf.iter_batches(batch_size=1024, columns=read_cols)

                def take_docs(self, n_docs: int) -> list[str]:
                    while len(self._doc_buf) < n_docs:
                        if self._batch_iter is None:
                            self._open_next_shard()
                        try:
                            batch = next(self._batch_iter)
                        except StopIteration:
                            self._batch_iter = None
                            continue
                        if use_sluice_filter and len(self._col_names) > 1:
                            col_map = {
                                name: batch.column(ci).to_pylist()
                                for ci, name in enumerate(self._col_names)
                            }
                            col = filter_sluice_batch(
                                col_map[self._col_names[0]],
                                data_values=col_map.get("data_value"),
                                ic_drops=col_map.get("ic_drop"),
                                boil_fracs=col_map.get("boil_patch_frac"),
                                regimes=col_map.get("regime"),
                                top_frac=sluice_top_frac,
                                exclude_incompressible=sluice_excl_incomp,
                            )
                        else:
                            col = [
                                v for v in batch.column(0).to_pylist() if isinstance(v, str) and v
                            ]
                        if col:
                            rng.shuffle(col)
                            self._doc_buf.extend(col)
                    out = self._doc_buf[:n_docs]
                    del self._doc_buf[:n_docs]
                    return out

            # Per-domain interleaved sub-corpus streams so every batch matches exact token weights
            # across all domains & sub-corpora (preventing 30M-186M-token single-shard drift).
            domain_substreams: dict[str, list[_SubCorpusCursor]] = {}
            domain_sub_idx: dict[str, int] = {}
            domain_pack_pools: dict[str, list[list[int]]] = {}
            domain_tok_bufs: dict[str, list[int]] = {}
            domain_ready_seqs: dict[str, list[list[int]]] = {}

            for p in self.pools:
                shard_groups = partition_domain_shards(
                    p.train_shards,
                    min_cursors=self.min_cursors_per_domain,
                    rng=rng,
                )
                streams = [
                    _SubCorpusCursor(p.repo_id, sh_list, self.cache_dir)
                    for sh_list in shard_groups
                ]
                domain_substreams[p.name] = streams
                domain_sub_idx[p.name] = 0
                domain_pack_pools[p.name] = []
                domain_tok_bufs[p.name] = []
                domain_ready_seqs[p.name] = []

            def _refill_domain(name: str, min_seqs: int) -> None:
                streams = domain_substreams[name]
                ready = domain_ready_seqs[name]
                buf_target = 512 if self.iclm_pack else 192
                per_sub_docs = max(32, buf_target // max(1, len(streams)))
                while len(ready) < min_seqs and not self._stop.is_set():
                    docs: list[str] = []
                    for _ in range(len(streams)):
                        s_i = domain_sub_idx[name] % len(streams)
                        domain_sub_idx[name] = s_i + 1
                        docs.extend(streams[s_i].take_docs(per_sub_docs))
                    rng.shuffle(docs)
                    encoded = self.tokenizer.encode_ordinary_batch(docs, num_threads=self.tok_threads)
                    if self.iclm_pack and (
                        self.iclm_mix_prob >= 0.999 or rng.random() < self.iclm_mix_prob
                    ):
                        pp = domain_pack_pools[name]
                        for ids in encoded:
                            if ids:
                                pp.append(ids)
                        packed, leftovers = build_iclm_packed_sequences(
                            pp, seq_len=self.seq_len, eod_id=eod
                        )
                        domain_pack_pools[name] = leftovers
                        if packed:
                            rng.shuffle(packed)
                            ready.extend(packed)
                    elif self.pack_docs or self.iclm_pack:
                        pp = domain_pack_pools[name]
                        for ids in encoded:
                            if ids:
                                pp.append(ids)
                        packed, leftovers = build_best_fit_packed_sequences(
                            pp, seq_len=self.seq_len, eod_id=eod
                        )
                        domain_pack_pools[name] = leftovers
                        if packed:
                            rng.shuffle(packed)
                            ready.extend(packed)
                    else:
                        buf = domain_tok_bufs[name]
                        for ids in encoded:
                            if ids:
                                buf.extend(ids)
                                buf.append(eod)
                        n_full = len(buf) // chunk_len
                        if n_full > 0:
                            seqs = [
                                buf[k * chunk_len : (k + 1) * chunk_len] for k in range(n_full)
                            ]
                            del buf[: n_full * chunk_len]
                            rng.shuffle(seqs)
                            ready.extend(seqs)

            def _emit_batch(arr: np.ndarray) -> None:
                xb = arr[:, :-1].copy()
                yb = arr[:, 1:].copy()
                if self.mask_eod_cross_doc:
                    yb[xb == eod] = -100
                while not self._stop.is_set():
                    try:
                        self._queue.put((xb, yb), timeout=0.5)
                        break
                    except queue.Full:
                        continue

            # Compute deterministic integer per-batch quotas matching exact token weights
            raw_counts = [w * self.batch_size for w in norm_weights]
            base_counts = [math.floor(c) for c in raw_counts]
            rem_slots = self.batch_size - sum(base_counts)
            fracs = sorted(
                range(len(self.pools)), key=lambda idx: raw_counts[idx] - base_counts[idx], reverse=True
            )
            for idx in fracs[:rem_slots]:
                base_counts[idx] += 1

            while not self._stop.is_set():
                batch_rows: list[list[int]] = []
                for p, cnt in zip(self.pools, base_counts, strict=True):
                    if cnt <= 0:
                        continue
                    _refill_domain(p.name, cnt)
                    if self._stop.is_set():
                        return
                    ready = domain_ready_seqs[p.name]
                    batch_rows.extend(ready[:cnt])
                    del ready[:cnt]
                    self._domain_tokens[p.name] += cnt * self.seq_len
                rng.shuffle(batch_rows)
                arr = np.asarray(batch_rows, dtype=np.int64)
                _emit_batch(arr)
        except BaseException as exc:
            self._err = exc

    def next_batch(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        while True:
            if self._err is not None:
                raise RuntimeError("StreamingHFMixLoader worker failed") from self._err
            try:
                xb, yb = self._queue.get(timeout=0.5)
                if device.type == "cuda":
                    if self._pin_ring is None or self._pin_ring[0][0].shape != xb.shape:
                        self._pin_ring = [
                            (
                                torch.empty(xb.shape, dtype=torch.int64, pin_memory=True),
                                torch.empty(yb.shape, dtype=torch.int64, pin_memory=True),
                            )
                            for _ in range(2)
                        ]
                    px, py = self._pin_ring[self._pin_idx & 1]
                    self._pin_idx += 1
                    px.copy_(torch.from_numpy(xb))
                    py.copy_(torch.from_numpy(yb))
                    return px.to(device, non_blocking=True), py.to(device, non_blocking=True)
                return torch.from_numpy(xb).to(device), torch.from_numpy(yb).to(device)
            except queue.Empty:
                continue

    def domain_mix_summary(self) -> dict[str, float]:
        tot = max(1, sum(self._domain_tokens.values()))
        return {k: round(100.0 * v / tot, 1) for k, v in self._domain_tokens.items()}

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)


def build_eval_batches(
    pools: list[DomainShardPool],
    tokenizer: Model1Tokenizer64K,
    *,
    seq_len: int = 512,
    eval_tokens_per_domain: int = 131072,
    cache_dir: str | Path = "/content/osai_cpt/hf_cache",
) -> dict[str, tuple[np.ndarray, float]]:
    """Build deterministic per-domain held-out eval slices `(token_matrix [N, S+1], bytes_per_tok)`."""
    from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

    eval_data: dict[str, tuple[np.ndarray, float]] = {}
    eod = tokenizer.eod_id
    chunk_len = seq_len + 1

    for pool in pools:
        if not pool.eval_shards:
            continue
        shard = pool.eval_shards[0]
        local_path = hf_hub_download(
            repo_id=pool.repo_id,
            repo_type="dataset",
            filename=shard,
            cache_dir=str(cache_dir),
        )
        texts = _read_parquet_texts(local_path, max_rows=2000)
        toks: list[int] = []
        n_bytes = 0
        encoded = tokenizer.encode_ordinary_batch(texts, num_threads=8)
        for text, ids in zip(texts, encoded, strict=False):
            if not ids:
                continue
            toks.extend(ids)
            toks.append(eod)
            n_bytes += len(text.encode("utf-8")) + 2
            if len(toks) >= eval_tokens_per_domain + chunk_len:
                break
        n_seq = len(toks) // chunk_len
        if n_seq == 0:
            continue
        mat = np.asarray(toks[: n_seq * chunk_len], dtype=np.int64).reshape(n_seq, chunk_len)
        bpt = float(n_bytes) / max(1.0, float(len(toks)))
        eval_data[pool.name] = (mat, bpt)
    return eval_data


@torch.no_grad()
def _primer_taper_ratio(step: int, total_steps: int, start: float, end: float) -> float:
    if start <= 0.0 and end <= 0.0:
        return 0.0
    t = min(1.0, max(0.0, float(step) / float(max(1, total_steps))))
    return float(end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * t)))


def _discover_dev_shards(
    *,
    dataset: str,
    primer_dir: Path | None = None,
    primer_repo: str = "OSAILABS/model1-primer-v1",
) -> tuple[list[str], list[str], bool, str]:
    """Return `(train_shards, val_shards, is_local, repo_id)` for `tinystories` or `primer`."""
    if dataset == "tinystories":
        from huggingface_hub import HfApi  # type: ignore[import-not-found]

        repo_id = "roneneldan/TinyStories"
        files = sorted(f for f in HfApi().list_repo_files(repo_id, repo_type="dataset") if f.endswith(".parquet"))
        tr = [f for f in files if "train" in Path(f).name.lower()]
        va = [f for f in files if "val" in Path(f).name.lower() or "test" in Path(f).name.lower()]
        if not va and len(tr) > 1:
            va = [tr.pop()]
        return tr, va, False, repo_id

    if primer_dir is not None and primer_dir.exists():
        tr = sorted(str(p) for p in (primer_dir / "data" / "train").glob("*.parquet"))
        va = sorted(str(p) for p in (primer_dir / "data" / "val").glob("*.parquet"))
        if not tr:
            tr = sorted(str(p) for p in primer_dir.glob("*.parquet"))
        if not va and tr:
            va = [tr[-1]]
        if not tr:
            raise FileNotFoundError(f"No primer parquet shards found under {primer_dir}")
        return tr, va, True, str(primer_dir)

    from huggingface_hub import HfApi  # type: ignore[import-not-found]

    files = sorted(f for f in HfApi().list_repo_files(primer_repo, repo_type="dataset") if f.endswith(".parquet"))
    tr = [f for f in files if "/train/" in f or "/mod_arith/" in f]
    va = [f for f in files if "/val/" in f]
    if not va and len(tr) > 1:
        va = [tr.pop()]
    return tr, va, False, primer_repo


class StreamingParquetTokenLoader:
    """Async 64K-BPE token streamer for developmental `tinystories` or `primer` corpora."""

    def __init__(
        self,
        *,
        dataset: str,
        tokenizer: Model1Tokenizer64K,
        seq_len: int = 512,
        batch_size: int = 64,
        seed: int = 42,
        tok_threads: int = 16,
        pack_docs: bool = True,
        mask_eod_cross_doc: bool = True,
        primer_dir: Path | None = None,
        primer_repo: str = "OSAILABS/model1-primer-v1",
        curriculum_tiers: bool = False,
        total_batches_hint: int = 2000,
        cache_dir: str | Path = "/content/osai_cpt/hf_cache",
    ) -> None:
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.seq_len = int(seq_len)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.tok_threads = int(tok_threads)
        self.pack_docs = bool(pack_docs)
        self.mask_eod_cross_doc = bool(mask_eod_cross_doc)
        self.curriculum_tiers = bool(curriculum_tiers)
        self.total_batches_hint = max(1, int(total_batches_hint))
        self.cache_dir = Path(cache_dir)
        self.train_shards, self.val_shards, self.is_local, self.repo_id = _discover_dev_shards(
            dataset=dataset, primer_dir=primer_dir, primer_repo=primer_repo
        )
        self._queue: queue.Queue[tuple[np.ndarray, np.ndarray]] = queue.Queue(maxsize=32)
        self._pin_ring: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        self._pin_idx = 0
        self._stop = threading.Event()
        self._err: BaseException | None = None
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    @staticmethod
    def _tier_keep_prob(tier: str, progress: float) -> float:
        if progress < 0.25:
            return {"T0": 1.0, "T1": 0.25, "T2": 0.05}.get(tier, 1.0)
        if progress < 0.60:
            return {"T0": 0.70, "T1": 1.0, "T2": 0.50}.get(tier, 1.0)
        return {"T0": 0.50, "T1": 0.85, "T2": 1.0}.get(tier, 1.0)

    def _serve_local_in_memory(self) -> bool:
        """Pre-tokenize small local primer shards (<=256 MB) ONCE into RAM for zero-GIL epochs."""
        if not self.is_local:
            return False
        total_disk = sum(Path(sh).stat().st_size for sh in self.train_shards if Path(sh).exists())
        if total_disk > 256 * 1024 * 1024:
            return False

        import pyarrow.parquet as pq  # type: ignore[import-not-found]

        rng = random.Random(self.seed)
        eod = self.tokenizer.eod_id
        chunk_len = self.seq_len + 1
        # Tokenize every document ONCE across all local shards, grouped by difficulty tier
        docs_by_tier: dict[str, list[list[int]]] = {}
        for sh in self.train_shards:
            pf = pq.ParquetFile(sh)
            cols = pf.schema_arrow.names
            text_col = "text" if "text" in cols else cols[0]
            has_tier = self.curriculum_tiers and ("difficulty_tier" in cols)
            read_cols = [text_col, "difficulty_tier"] if has_tier else [text_col]
            tbl = pf.read(columns=read_cols)
            texts = tbl.column(0).to_pylist()
            tiers = tbl.column(1).to_pylist() if has_tier else None
            valid_texts: list[str] = []
            valid_tiers: list[str] = []
            for idx_r, txt in enumerate(texts):
                if isinstance(txt, str) and txt:
                    valid_texts.append(txt)
                    valid_tiers.append(str(tiers[idx_r]) if tiers is not None else "ALL")
            if not valid_texts:
                continue
            encoded = self.tokenizer.encode_ordinary_batch(valid_texts, num_threads=self.tok_threads)
            for ids, tr_lbl in zip(encoded, valid_tiers, strict=True):
                if ids:
                    docs_by_tier.setdefault(tr_lbl, []).append(ids)

        # Pack each tier pool ONCE into contiguous int32 sequences -> near-zero RAM & <0.1ms/batch!
        packed_by_tier: dict[str, np.ndarray] = {}
        for tr_lbl, id_lists in docs_by_tier.items():
            rng.shuffle(id_lists)
            if self.pack_docs:
                seqs, leftovers = build_best_fit_packed_sequences(id_lists, seq_len=self.seq_len, eod_id=eod)
                if leftovers:
                    flat: list[int] = []
                    for it in leftovers:
                        flat.extend(it)
                        flat.append(eod)
                    for k in range(len(flat) // chunk_len):
                        seqs.append(flat[k * chunk_len : (k + 1) * chunk_len])
            else:
                flat = []
                for it in id_lists:
                    flat.extend(it)
                    flat.append(eod)
                seqs = [flat[k * chunk_len : (k + 1) * chunk_len] for k in range(len(flat) // chunk_len)]
            if seqs:
                packed_by_tier[tr_lbl] = np.asarray(seqs, dtype=np.int32)

        if not packed_by_tier:
            return False

        tier_names = sorted(packed_by_tier.keys())
        np_rng = np.random.default_rng(self.seed)
        emitted = 0
        while not self._stop.is_set():
            prog = min(1.0, float(emitted) / float(self.total_batches_hint))
            weights = np.array(
                [
                    packed_by_tier[tn].shape[0]
                    * (self._tier_keep_prob(tn, prog) if self.curriculum_tiers else 1.0)
                    for tn in tier_names
                ],
                dtype=np.float64,
            )
            w_sum = float(weights.sum())
            probs = (weights / w_sum) if w_sum > 0 else np.full(len(tier_names), 1.0 / len(tier_names))
            counts = np_rng.multinomial(self.batch_size, probs)
            parts: list[np.ndarray] = []
            for tn, cnt in zip(tier_names, counts, strict=True):
                if cnt <= 0:
                    continue
                mat = packed_by_tier[tn]
                sel = np_rng.integers(0, mat.shape[0], size=int(cnt))
                parts.append(mat[sel])
            arr = np.concatenate(parts, axis=0)
            np_rng.shuffle(arr, axis=0)
            arr64 = arr.astype(np.int64, copy=False)
            xb = arr64[:, :-1].copy()
            yb = arr64[:, 1:].copy()
            if self.mask_eod_cross_doc:
                yb[xb == eod] = -100
            emitted += 1
            while not self._stop.is_set():
                try:
                    self._queue.put((xb, yb), timeout=0.5)
                    break
                except queue.Full:
                    continue
        return True

    def _serve_disk_memmap_cache(self) -> bool:
        """Build once and serve HF dev corpora (`tinystories`/`primer`) from uint16 disk memmap.

        Supports both flat (`curriculum_tiers=False`) and tier-stratified (`curriculum_tiers=True`)
        caches with per-tier shuffled ring cursors, eliminating per-epoch Parquet decoding, Python
        GIL contention, and repeated Best-Fit packing so Blackwell GPUs stay 99% saturated.
        """
        if self.is_local or self.dataset not in ("tinystories", "primer"):
            return False

        import hashlib

        import pyarrow.parquet as pq  # type: ignore[import-not-found]
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

        key_src = (
            f"{self.dataset}|{self.repo_id}|{','.join(self.train_shards)}|"
            f"v={self.tokenizer.vocab_size}|s={self.seq_len}|p={int(self.pack_docs)}"
        )
        if self.curriculum_tiers:
            key_src += "|tiers=1"
        key_hash = hashlib.blake2b(key_src.encode("utf-8"), digest_size=8).hexdigest()
        cache_root = self.cache_dir / "packed_memmap"
        cache_root.mkdir(parents=True, exist_ok=True)
        dt_np = np.uint16 if self.tokenizer.vocab_size <= 65536 else np.int32

        if self.curriculum_tiers:
            manifest_path = cache_root / f"{self.dataset}_{key_hash}_tiers.json"
            if not manifest_path.exists():
                eod = self.tokenizer.eod_id
                chunk_len = self.seq_len + 1
                t0 = time.perf_counter()
                print(
                    f"  [MEMMAP] Building one-time tier-stratified Best-Fit token cache for {self.dataset} "
                    f"({len(self.train_shards)} shards) -> {manifest_path.name} ...",
                    flush=True,
                )
                docs_by_tier: dict[str, list[list[int]]] = {}
                for sh in self.train_shards:
                    if self._stop.is_set():
                        return True
                    local_path = hf_hub_download(
                        repo_id=self.repo_id,
                        repo_type="dataset",
                        filename=sh,
                        cache_dir=str(self.cache_dir),
                    )
                    pf = pq.ParquetFile(local_path)
                    cols = pf.schema_arrow.names
                    text_col = "text" if "text" in cols else cols[0]
                    has_tier = "difficulty_tier" in cols
                    read_cols = [text_col, "difficulty_tier"] if has_tier else [text_col]
                    for rg_i in range(pf.num_row_groups):
                        if self._stop.is_set():
                            return True
                        tbl = pf.read_row_group(rg_i, columns=read_cols)
                        texts = tbl.column(0).to_pylist()
                        tiers = tbl.column(1).to_pylist() if has_tier else None
                        valid_t: list[str] = []
                        valid_l: list[str] = []
                        for idx_r, v in enumerate(texts):
                            if isinstance(v, str) and v:
                                valid_t.append(v)
                                valid_l.append(str(tiers[idx_r]) if tiers is not None else "ALL")
                        for b0 in range(0, len(valid_t), 4096):
                            enc = self.tokenizer.encode_ordinary_batch(
                                valid_t[b0 : b0 + 4096], num_threads=self.tok_threads
                            )
                            for ids, tr_lbl in zip(enc, valid_l[b0 : b0 + 4096], strict=True):
                                if ids:
                                    docs_by_tier.setdefault(tr_lbl, []).append(ids)

                rng_pack = np.random.default_rng(self.seed)
                tier_files: dict[str, str] = {}
                total_seqs = 0
                total_mb = 0.0
                for tr_lbl in sorted(docs_by_tier.keys()):
                    id_lists = docs_by_tier[tr_lbl]
                    order_d = rng_pack.permutation(len(id_lists))
                    id_lists = [id_lists[int(i)] for i in order_d]
                    if self.pack_docs:
                        seqs, leftovers = build_best_fit_packed_sequences(
                            id_lists, seq_len=self.seq_len, eod_id=eod
                        )
                        if leftovers:
                            flat_r: list[int] = []
                            for it in leftovers:
                                flat_r.extend(it)
                                flat_r.append(eod)
                            for k in range(len(flat_r) // chunk_len):
                                seqs.append(flat_r[k * chunk_len : (k + 1) * chunk_len])
                    else:
                        flat_r = []
                        for it in id_lists:
                            flat_r.extend(it)
                            flat_r.append(eod)
                        seqs = [
                            flat_r[k * chunk_len : (k + 1) * chunk_len]
                            for k in range(len(flat_r) // chunk_len)
                        ]
                    if not seqs:
                        continue
                    mat_t = np.asarray(seqs, dtype=dt_np)
                    mat_t = np.ascontiguousarray(mat_t[rng_pack.permutation(mat_t.shape[0])])
                    safe_lbl = "".join(c if c.isalnum() or c in "-_" else "_" for c in tr_lbl)
                    fn_t = f"{self.dataset}_{key_hash}_tier_{safe_lbl}.npy"
                    dst_t = cache_root / fn_t
                    tmp_t = cache_root / f"{dst_t.stem}.tmp.{threading.get_ident()}.npy"
                    np.save(tmp_t, mat_t)
                    tmp_t.replace(dst_t)
                    tier_files[tr_lbl] = fn_t
                    total_seqs += int(mat_t.shape[0])
                    total_mb += dst_t.stat().st_size / 1e6
                if not tier_files:
                    return False
                tmp_m = cache_root / f"{manifest_path.stem}.tmp.{threading.get_ident()}.json"
                tmp_m.write_text(json.dumps({"tiers": tier_files}, indent=2), encoding="utf-8")
                tmp_m.replace(manifest_path)
                print(
                    f"  [MEMMAP] Cached {total_seqs:,} tier-packed sequences "
                    f"({total_seqs * self.seq_len / 1e6:.1f}M tok, {total_mb:.1f} MB, "
                    f"tiers={sorted(tier_files.keys())}) in {time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
            else:
                print(f"  [MEMMAP] Reusing tier-stratified token cache: {manifest_path.name}", flush=True)

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            tier_mmaps: dict[str, np.ndarray] = {}
            for tr_lbl, fn_t in sorted((manifest.get("tiers") or {}).items()):
                p_t = cache_root / fn_t
                if p_t.exists():
                    mm_t = np.load(p_t, mmap_mode="r")
                    if mm_t.shape[0] > 0:
                        tier_mmaps[tr_lbl] = mm_t
            if not tier_mmaps:
                return False

            eod = self.tokenizer.eod_id
            tier_names = sorted(tier_mmaps.keys())
            np_rng = np.random.default_rng(self.seed)
            perms: dict[str, np.ndarray] = {
                tn: np_rng.permutation(int(tier_mmaps[tn].shape[0])) for tn in tier_names
            }
            cursors: dict[str, int] = {tn: 0 for tn in tier_names}
            emitted = 0
            while not self._stop.is_set():
                prog = min(1.0, float(emitted) / float(self.total_batches_hint))
                weights = np.array(
                    [
                        tier_mmaps[tn].shape[0] * self._tier_keep_prob(tn, prog)
                        for tn in tier_names
                    ],
                    dtype=np.float64,
                )
                w_sum = float(weights.sum())
                probs = (weights / w_sum) if w_sum > 0 else np.full(len(tier_names), 1.0 / len(tier_names))
                counts = np_rng.multinomial(self.batch_size, probs)
                parts: list[np.ndarray] = []
                for tn, cnt_i in zip(tier_names, counts, strict=True):
                    need = int(cnt_i)
                    if need <= 0:
                        continue
                    mm_t = tier_mmaps[tn]
                    n_t = int(mm_t.shape[0])
                    chosen: list[np.ndarray] = []
                    while need > 0:
                        rem = n_t - cursors[tn]
                        if rem <= 0:
                            perms[tn] = np_rng.permutation(n_t)
                            cursors[tn] = 0
                            rem = n_t
                        take = min(need, rem)
                        idx_slice = perms[tn][cursors[tn] : cursors[tn] + take]
                        cursors[tn] += take
                        chosen.append(np.asarray(mm_t[idx_slice], dtype=np.int64))
                        need -= take
                    parts.append(chosen[0] if len(chosen) == 1 else np.concatenate(chosen, axis=0))
                arr64 = np.concatenate(parts, axis=0)
                np_rng.shuffle(arr64, axis=0)
                xb = arr64[:, :-1].copy()
                yb = arr64[:, 1:].copy()
                if self.mask_eod_cross_doc:
                    yb[xb == eod] = -100
                emitted += 1
                while not self._stop.is_set():
                    try:
                        self._queue.put((xb, yb), timeout=0.5)
                        break
                    except queue.Full:
                        continue
            return True

        npy_path = cache_root / f"{self.dataset}_{key_hash}.npy"

        if not npy_path.exists():
            eod = self.tokenizer.eod_id
            chunk_len = self.seq_len + 1
            all_seqs: list[np.ndarray] = []
            pack_pool: list[list[int]] = []
            tok_buf: list[int] = []
            t0 = time.perf_counter()
            print(
                f"  [MEMMAP] Building one-time Best-Fit packed token cache for {self.dataset} "
                f"({len(self.train_shards)} shards) -> {npy_path.name} ...",
                flush=True,
            )
            for sh in self.train_shards:
                if self._stop.is_set():
                    return True
                local_path = hf_hub_download(
                    repo_id=self.repo_id,
                    repo_type="dataset",
                    filename=sh,
                    cache_dir=str(self.cache_dir),
                )
                pf = pq.ParquetFile(local_path)
                cols = pf.schema_arrow.names
                text_col = "text" if "text" in cols else cols[0]
                for rg_i in range(pf.num_row_groups):
                    if self._stop.is_set():
                        return True
                    tbl = pf.read_row_group(rg_i, columns=[text_col])
                    texts = [v for v in tbl.column(0).to_pylist() if isinstance(v, str) and v]
                    if not texts:
                        continue
                    for b0 in range(0, len(texts), 4096):
                        encoded = self.tokenizer.encode_ordinary_batch(
                            texts[b0 : b0 + 4096], num_threads=self.tok_threads
                        )
                        if self.pack_docs:
                            for ids in encoded:
                                if ids:
                                    pack_pool.append(ids)
                            packed, pack_pool = build_best_fit_packed_sequences(
                                pack_pool, seq_len=self.seq_len, eod_id=eod
                            )
                            if packed:
                                all_seqs.append(np.asarray(packed, dtype=dt_np))
                        else:
                            for ids in encoded:
                                if ids:
                                    tok_buf.extend(ids)
                                    tok_buf.append(eod)
                            n_full = len(tok_buf) // chunk_len
                            if n_full > 0:
                                arr_c = np.asarray(
                                    tok_buf[: n_full * chunk_len], dtype=dt_np
                                ).reshape(n_full, chunk_len)
                                del tok_buf[: n_full * chunk_len]
                                all_seqs.append(arr_c)
            if pack_pool:
                flat: list[int] = []
                for it in pack_pool:
                    flat.extend(it)
                    flat.append(eod)
                n_rem = len(flat) // chunk_len
                if n_rem > 0:
                    all_seqs.append(
                        np.asarray(flat[: n_rem * chunk_len], dtype=dt_np).reshape(n_rem, chunk_len)
                    )
            if not all_seqs:
                return False
            mat = np.concatenate(all_seqs, axis=0)
            perm = np.random.default_rng(self.seed).permutation(mat.shape[0])
            mat = np.ascontiguousarray(mat[perm])
            tmp_path = cache_root / f"{npy_path.stem}.tmp.{threading.get_ident()}.npy"
            np.save(tmp_path, mat)
            tmp_path.replace(npy_path)
            print(
                f"  [MEMMAP] Cached {mat.shape[0]:,} sequences "
                f"({mat.shape[0] * self.seq_len / 1e6:.1f}M tok, "
                f"{npy_path.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t0:.1f}s",
                flush=True,
            )
            del mat, all_seqs, perm
        else:
            print(f"  [MEMMAP] Reusing packed token cache: {npy_path.name}", flush=True)

        mm = np.load(npy_path, mmap_mode="r")
        n_seqs = int(mm.shape[0])
        if n_seqs < self.batch_size:
            return False
        eod = self.tokenizer.eod_id
        np_rng = np.random.default_rng(self.seed)
        epoch_perm = np_rng.permutation(n_seqs)
        cursor = 0
        while not self._stop.is_set():
            if cursor + self.batch_size > n_seqs:
                epoch_perm = np_rng.permutation(n_seqs)
                cursor = 0
            idx_b = epoch_perm[cursor : cursor + self.batch_size]
            cursor += self.batch_size
            arr64 = np.asarray(mm[idx_b], dtype=np.int64)
            xb = arr64[:, :-1].copy()
            yb = arr64[:, 1:].copy()
            if self.mask_eod_cross_doc:
                yb[xb == eod] = -100
            while not self._stop.is_set():
                try:
                    self._queue.put((xb, yb), timeout=0.5)
                    break
                except queue.Full:
                    continue
        return True

    def _worker(self) -> None:
        try:
            if self._serve_local_in_memory():
                return
            if self._serve_disk_memmap_cache():
                return
            import pyarrow.parquet as pq  # type: ignore[import-not-found]
            from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

            rng = random.Random(self.seed)
            eod = self.tokenizer.eod_id
            chunk_len = self.seq_len + 1
            pack_pool: list[list[int]] = []
            tok_buf: list[int] = []
            ready: list[list[int]] = []
            emitted = 0

            while not self._stop.is_set():
                order = list(self.train_shards)
                rng.shuffle(order)
                for sh in order:
                    if self._stop.is_set():
                        return
                    local_path = (
                        sh
                        if self.is_local
                        else hf_hub_download(
                            repo_id=self.repo_id,
                            repo_type="dataset",
                            filename=sh,
                            cache_dir=str(self.cache_dir),
                        )
                    )
                    pf = pq.ParquetFile(local_path)
                    cols = pf.schema_arrow.names
                    text_col = "text" if "text" in cols else cols[0]
                    has_tier = self.curriculum_tiers and ("difficulty_tier" in cols)
                    read_cols = [text_col, "difficulty_tier"] if has_tier else [text_col]
                    for rg_i in range(pf.num_row_groups):
                        if self._stop.is_set():
                            return
                        tbl = pf.read_row_group(rg_i, columns=read_cols)
                        texts = tbl.column(0).to_pylist()
                        tiers = tbl.column(1).to_pylist() if has_tier else None
                        idxs = list(range(len(texts)))
                        rng.shuffle(idxs)
                        for b0 in range(0, len(idxs), 512):
                            if self._stop.is_set():
                                return
                            docs: list[str] = []
                            prog = min(1.0, float(emitted) / float(self.total_batches_hint))
                            for i in idxs[b0 : b0 + 512]:
                                txt = texts[i]
                                if not isinstance(txt, str) or not txt:
                                    continue
                                if tiers is not None and rng.random() > self._tier_keep_prob(str(tiers[i]), prog):
                                    continue
                                docs.append(txt)
                            if not docs:
                                continue
                            encoded = self.tokenizer.encode_ordinary_batch(docs, num_threads=self.tok_threads)
                            if self.pack_docs:
                                for ids in encoded:
                                    if ids:
                                        pack_pool.append(ids)
                                packed, pack_pool = build_best_fit_packed_sequences(
                                    pack_pool, seq_len=self.seq_len, eod_id=eod
                                )
                                if packed:
                                    rng.shuffle(packed)
                                    ready.extend(packed)
                            else:
                                for ids in encoded:
                                    if ids:
                                        tok_buf.extend(ids)
                                        tok_buf.append(eod)
                                n_full = len(tok_buf) // chunk_len
                                if n_full > 0:
                                    seqs = [tok_buf[k * chunk_len : (k + 1) * chunk_len] for k in range(n_full)]
                                    del tok_buf[: n_full * chunk_len]
                                    rng.shuffle(seqs)
                                    ready.extend(seqs)
                            while len(ready) >= self.batch_size:
                                rows = ready[: self.batch_size]
                                del ready[: self.batch_size]
                                arr = np.asarray(rows, dtype=np.int64)
                                xb = arr[:, :-1].copy()
                                yb = arr[:, 1:].copy()
                                if self.mask_eod_cross_doc:
                                    yb[xb == eod] = -100
                                emitted += 1
                                while not self._stop.is_set():
                                    try:
                                        self._queue.put((xb, yb), timeout=0.5)
                                        break
                                    except queue.Full:
                                        continue
        except BaseException as exc:  # pragma: no cover
            self._err = exc

    def next_batch(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        while True:
            if self._err is not None:
                raise RuntimeError(f"StreamingParquetTokenLoader({self.dataset}) failed") from self._err
            try:
                xb, yb = self._queue.get(timeout=0.5)
                if device.type == "cuda":
                    if self._pin_ring is None or self._pin_ring[0][0].shape != xb.shape:
                        self._pin_ring = [
                            (
                                torch.empty(xb.shape, dtype=torch.int64, pin_memory=True),
                                torch.empty(yb.shape, dtype=torch.int64, pin_memory=True),
                            )
                            for _ in range(2)
                        ]
                    px, py = self._pin_ring[self._pin_idx & 1]
                    self._pin_idx += 1
                    px.copy_(torch.from_numpy(xb))
                    py.copy_(torch.from_numpy(yb))
                    return px.to(device, non_blocking=True), py.to(device, non_blocking=True)
                return torch.from_numpy(xb).to(device), torch.from_numpy(yb).to(device)
            except queue.Empty:
                continue

    def domain_mix_summary(self) -> dict[str, float]:
        return {self.dataset: 100.0}

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)


def build_dev_eval_batch(
    *,
    dataset: str,
    tokenizer: Model1Tokenizer64K,
    seq_len: int = 512,
    eval_tokens: int = 131072,
    primer_dir: Path | None = None,
    primer_repo: str = "OSAILABS/model1-primer-v1",
    cache_dir: str | Path = "/content/osai_cpt/hf_cache",
) -> dict[str, tuple[np.ndarray, float]]:
    from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

    _, val_shards, is_local, repo_id = _discover_dev_shards(
        dataset=dataset, primer_dir=primer_dir, primer_repo=primer_repo
    )
    def _pack_eval_shards(shards: list[str]) -> tuple[np.ndarray, float]:
        texts: list[str] = []
        for sh in shards:
            lp = (
                sh
                if is_local
                else hf_hub_download(
                    repo_id=repo_id,
                    repo_type="dataset",
                    filename=sh,
                    cache_dir=str(cache_dir),
                )
            )
            texts.extend(_read_parquet_texts(lp, max_rows=2000))
        eod = tokenizer.eod_id
        chunk_len = seq_len + 1
        toks: list[int] = []
        n_bytes = 0
        for text, ids in zip(texts, tokenizer.encode_ordinary_batch(texts, num_threads=8), strict=False):
            if not ids:
                continue
            toks.extend(ids)
            toks.append(eod)
            n_bytes += len(text.encode("utf-8")) + 2
            if len(toks) >= eval_tokens + chunk_len:
                break
        n_seq = max(1, len(toks) // chunk_len)
        mat = np.asarray(toks[: n_seq * chunk_len], dtype=np.int64).reshape(n_seq, chunk_len)
        bpt = float(n_bytes) / max(1.0, float(len(toks)))
        return mat, bpt

    out: dict[str, tuple[np.ndarray, float]] = {dataset: _pack_eval_shards([val_shards[0]])}
    if dataset == "primer" and len(val_shards) > 1:
        out[f"{dataset}_v1_1"] = _pack_eval_shards(val_shards[1:])
    return out


@torch.no_grad()
def sample_seed_generations(
    model: SeedV0Model,
    tokenizer: Model1Tokenizer64K,
    *,
    device: torch.device,
    n_loops: int = 3,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    loop_plan_fn: Any = None,
) -> dict[str, str]:
    """Generate 4 quick Story/Math/Code/Science completions to audit output fluency & non-repetition."""
    prompts = {
        "story": "Once upon a time, a little girl named Lily found a",
        "math": "Problem: Solve for x: 3x + 7 = 22.\nSolution:",
        "code": 'def fibonacci(n: int) -> list[int]:\n    """Return first n Fibonacci numbers."""\n',
        "science": "Photosynthesis converts light energy into chemical energy by",
    }
    was_training = model.training
    model.eval()
    use_bf16 = device.type == "cuda"
    out: dict[str, str] = {}
    for k, text in prompts.items():
        ids = [tokenizer.eod_id, *tokenizer.encode_ordinary(text)]
        cur = torch.tensor([ids], dtype=torch.long, device=device)
        gen_ids: list[int] = []
        for _ in range(max_new_tokens):
            x_in = cur[:, -model.cfg.max_seq_len :]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits, _ = model(x_in, return_logits=True, n_loops=n_loops, loop_plan_fn=loop_plan_fn)
            assert logits is not None
            nxt_lg = logits[0, -1, :].float()
            if temperature <= 0.0:
                nxt = int(nxt_lg.argmax().item())
            else:
                probs = F.softmax(nxt_lg / temperature, dim=-1)
                top_p_v, top_p_i = torch.sort(probs, descending=True)
                csum = torch.cumsum(top_p_v, dim=-1)
                keep = csum <= 0.92
                keep[0] = True
                filt = top_p_v * keep.float()
                filt = filt / filt.sum().clamp_min(1e-8)
                nxt = int(top_p_i[int(torch.multinomial(filt, 1).item())].item())
            if nxt == tokenizer.eod_id:
                break
            gen_ids.append(nxt)
            cur = torch.cat((cur, torch.tensor([[nxt]], dtype=torch.long, device=device)), dim=1)
        out[k] = tokenizer.decode(gen_ids).replace("\n", "\\n")
    if was_training:
        model.train()
    return out


def evaluate_domains(
    model: SeedV0Model,
    eval_data: dict[str, tuple[np.ndarray, float]],
    *,
    device: torch.device,
    n_loops: int = 2,
    batch_size: int = 32,
    loop_plan_fn: Any = None,
) -> dict[str, dict[str, float]]:
    """Evaluate CE loss, perplexity, and bits-per-byte (BPB) across held-out domain splits."""
    was_training = model.training
    model.eval()
    results: dict[str, dict[str, float]] = {}
    use_bf16 = device.type == "cuda"
    ln2 = math.log(2.0)

    for domain, (mat, bpt) in eval_data.items():
        total_loss = 0.0
        total_tok = 0
        for i in range(0, mat.shape[0], batch_size):
            batch = torch.from_numpy(mat[i : i + batch_size]).to(device)
            xb, yb = batch[:, :-1], batch[:, 1:]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                _, loss = model(
                    xb,
                    targets=yb,
                    return_logits=False,
                    n_loops=n_loops,
                    loop_plan_fn=loop_plan_fn,
                )
            assert loss is not None
            n_tok = int(yb.numel())
            total_loss += float(loss.item()) * n_tok
            total_tok += n_tok
        mean_loss = total_loss / max(1, total_tok)
        results[domain] = {
            "loss": round(mean_loss, 4),
            "ppl": round(math.exp(min(20.0, mean_loss)), 2),
            "bpb": round(mean_loss / (ln2 * max(1e-6, bpt)), 4),
        }

    if results:
        avg_loss = sum(v["loss"] for v in results.values()) / len(results)
        avg_bpb = sum(v["bpb"] for v in results.values()) / len(results)
        results["mean"] = {
            "loss": round(avg_loss, 4),
            "ppl": round(math.exp(min(20.0, avg_loss)), 2),
            "bpb": round(avg_bpb, 4),
        }

    if was_training:
        model.train()
    return results


@torch.no_grad()
def evaluate_ouro_adaptive(
    model: SeedV0Model,
    eval_data: dict[str, tuple[np.ndarray, float]],
    *,
    device: torch.device,
    max_loops: int = 4,
    min_loop: int = 2,
    batch_size: int = 32,
    loop_plan_fn: Any = None,
) -> dict[str, Any]:
    """Evaluate Ouro per-token argmax exit routing across `R in [min_loop, max_loops]`."""
    was_training = model.training
    model.eval()
    use_bf16 = device.type == "cuda"
    ln2 = math.log(2.0)
    w_lm = model._lm_head_weight()
    n_cands = max(1, int(max_loops) - int(min_loop) + 1)
    route_counts = torch.zeros((n_cands,), device=device, dtype=torch.float64)
    results: dict[str, Any] = {}

    for domain, (mat, bpt) in eval_data.items():
        total_loss = 0.0
        total_tok = 0
        for i in range(0, mat.shape[0], batch_size):
            batch = torch.from_numpy(mat[i : i + batch_size]).to(device)
            xb, yb = batch[:, :-1], batch[:, 1:]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                _, _, loop_vocabs, exit_logits = model.run_trunk(
                    xb,
                    n_loops=max_loops,
                    loop_plan_fn=loop_plan_fn,
                    return_loop_vocabs=True,
                    loop_vocab_min_r=min_loop,
                )
                best_k = exit_logits.argmax(dim=0)  # [B, T]
                idx_gather = best_k.unsqueeze(0).unsqueeze(-1).expand(1, -1, -1, loop_vocabs.size(-1))
                h_adap = loop_vocabs.gather(0, idx_gather).squeeze(0)
                loss = chunked_linear_ce(h_adap, w_lm, yb)
            n_tok = int(yb.numel())
            total_loss += float(loss.item()) * n_tok
            total_tok += n_tok
            for k in range(n_cands):
                route_counts[k] += float((best_k == k).sum().item())
        mean_loss = total_loss / max(1, total_tok)
        results[domain] = {
            "loss": round(mean_loss, 4),
            "ppl": round(math.exp(min(20.0, mean_loss)), 2),
            "bpb": round(mean_loss / (ln2 * max(1e-6, bpt)), 4),
        }

    tot_r = float(route_counts.sum().item())
    route_pct = {
        f"R{min_loop + k}": round(100.0 * float(route_counts[k].item()) / max(1.0, tot_r), 1)
        for k in range(n_cands)
    }
    mean_loops = sum(
        (min_loop + k) * float(route_counts[k].item()) for k in range(n_cands)
    ) / max(1.0, tot_r)
    if results:
        avg_loss = sum(v["loss"] for v in results.values()) / len(results)
        avg_bpb = sum(v["bpb"] for v in results.values()) / len(results)
        results["mean"] = {
            "loss": round(avg_loss, 4),
            "ppl": round(math.exp(min(20.0, avg_loss)), 2),
            "bpb": round(avg_bpb, 4),
            "mean_loops": round(mean_loops, 3),
            "route_pct": route_pct,
        }

    if was_training:
        model.train()
    return results


def build_reasoning_probe_suite(
    tokenizer: Model1Tokenizer64K,
    *,
    per_family: int = 32,
    seed: int = 2026,
) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Build deterministic OOD base-completion reasoning probes (math, algebra, logic, counterfactual)."""
    from experiments.seed_v0_cpt.train_base_rl import (
        _sample_counterfactual,
        _sample_logic_bind,
        _sample_math_algebra,
        _sample_math_arith_s1,
        _sample_math_arith_s2,
    )

    rng = random.Random(seed)
    pad_id = int(tokenizer.pad_id)
    eod_id = int(tokenizer.eod_id)
    samplers = {
        "arith_s1": _sample_math_arith_s1,
        "arith_s2": _sample_math_arith_s2,
        "algebra": _sample_math_algebra,
        "logic_bind": _sample_logic_bind,
        "counterfactual": _sample_counterfactual,
    }
    suite: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for fam, fn in samplers.items():
        seqs: list[list[int]] = []
        a_starts: list[int] = []
        for _ in range(int(per_family)):
            task = fn(rng, ood=True)
            p_ids = [eod_id, *tokenizer.encode_ordinary(task.prompt)]
            a_ids = tokenizer.encode_ordinary(" " + task.gold.strip())
            if not a_ids:
                continue
            seqs.append(p_ids + a_ids)
            a_starts.append(len(p_ids))
        if not seqs:
            continue
        t_len = max(len(s) for s in seqs) - 1
        inp = torch.full((len(seqs), t_len), pad_id, dtype=torch.long)
        tgt = torch.full((len(seqs), t_len), pad_id, dtype=torch.long)
        amask = torch.zeros((len(seqs), t_len), dtype=torch.bool)
        for i, (s, a0) in enumerate(zip(seqs, a_starts, strict=True)):
            L = len(s) - 1
            inp[i, :L] = torch.tensor(s[:-1], dtype=torch.long)
            tgt[i, :L] = torch.tensor(s[1:], dtype=torch.long)
            amask[i, max(0, a0 - 1) : L] = True
        suite[fam] = (inp, tgt, amask)
    return suite


@torch.no_grad()
def evaluate_reasoning_probes(
    model: SeedV0Model,
    probe_suite: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    device: torch.device,
    n_loops: int = 2,
    loop_plan_fn: Any = None,
) -> dict[str, dict[str, float]]:
    """Fast teacher-forced answer NLL & exact greedy answer-span match across OOD reasoning probes."""
    was_training = model.training
    model.eval()
    use_bf16 = device.type == "cuda"
    w_lm = model._lm_head_weight()
    out: dict[str, dict[str, float]] = {}

    for fam, (inp_cpu, tgt_cpu, mask_cpu) in probe_suite.items():
        xb = inp_cpu.to(device)
        yb = tgt_cpu.to(device)
        mb = mask_cpu.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            h_v, _ = model.run_trunk(xb, n_loops=n_loops, loop_plan_fn=loop_plan_fn)
            h_act = h_v[mb]
            y_act = yb[mb]
            logits = F.linear(h_act, w_lm.to(h_act.dtype)).float()
            loss = float(F.cross_entropy(logits, y_act).item())
            tok_ok = logits.argmax(dim=-1) == y_act
            ok_grid = torch.ones_like(mb, dtype=torch.bool)
            ok_grid[mb] = tok_ok
            exact_acc = float(ok_grid.all(dim=1).float().mean().item())
        out[fam] = {"acc": round(exact_acc * 100.0, 2), "nll": round(loss, 4)}

    if out:
        out["mean"] = {
            "acc": round(sum(v["acc"] for v in out.values()) / len(out), 2),
            "nll": round(sum(v["nll"] for v in out.values()) / len(out), 4),
        }
    if was_training:
        model.train()
    return out


def sample_loop_count(rng: random.Random, choices: tuple[int, ...], probs: tuple[float, ...]) -> int:
    return rng.choices(choices, weights=probs, k=1)[0]


def cosine_warmup_scale(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(1.0, max(0.0, prog))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))


def wsd_warmup_scale(
    step: int,
    total_steps: int,
    warmup_steps: int,
    *,
    decay_frac: float = 0.15,
    min_ratio: float = 0.02,
) -> float:
    """Warmup-Stable-Decay schedule with `1 - sqrt(progress)` cooldown tail."""
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    decay_steps = max(1, round(total_steps * max(0.01, min(0.95, float(decay_frac)))))
    decay_start = max(warmup_steps, total_steps - decay_steps)
    if step < decay_start:
        return 1.0
    prog = float(step - decay_start) / float(max(1, total_steps - decay_start))
    prog = min(1.0, max(0.0, prog))
    return float(min_ratio) + (1.0 - float(min_ratio)) * (1.0 - math.sqrt(prog))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Model 1 Seed-v0 Continued Pretraining over OSAILABS HF datasets")
    p.add_argument("--hf-ckpt-repo", type=str, default=DEFAULT_PRIVATE_CKPT_REPO)
    p.add_argument("--seed-tag", type=str, default="seed-v0-rl")
    p.add_argument("--run-tag", type=str, default="cpt-v1")
    p.add_argument("--work-dir", type=Path, default=Path("/content/osai_cpt"))
    p.add_argument("--local-ckpt-root", type=Path, default=Path("/content/checkpoints/model1-seed-ckpt"))
    p.add_argument("--target-tokens", type=int, default=250_000_000)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr-muon", type=float, default=9e-4)
    p.add_argument("--lr-adamw", type=float, default=4.5e-4)
    p.add_argument("--lr-jepa", type=float, default=1.5e-3)
    p.add_argument("--gate-lr-mult", type=float, default=4.0)
    p.add_argument("--engram-lr-mult", type=float, default=4.0)
    p.add_argument("--router-lr-mult", type=float, default=1.0, help="LR multiplier for MoE router_rings")
    p.add_argument("--lr-plan", type=float, default=1.5e-3, help="Base LR for isolated JEPA Plan Bridge optimizer")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument(
        "--ortho-mode",
        type=str,
        choices=["polar_express", "ns5"],
        default="polar_express",
        help="Muon orthogonalization schedule (polar_express optimal minimax vs ns5)",
    )
    p.add_argument(
        "--cautious-wd",
        action="store_true",
        help="Enable Cautious Weight Decay (decay only where update * param > 0)",
    )
    p.add_argument(
        "--normuon",
        action="store_true",
        help="Enable NorMuon neuron-wise adaptive normalization on top of Polar Express / NS-5 Muon",
    )
    p.add_argument("--normuon-beta2", type=float, default=0.95, help="NorMuon neuron second-moment EMA beta2")
    p.add_argument(
        "--composite-muon",
        action="store_true",
        help="Assemble ring- and hub-split linear operators into full composite matrices before Polar Express / SOAP",
    )
    p.add_argument(
        "--muon-routers",
        action="store_true",
        help="Optimize MoE router_rings with Polar Express / SOAP instead of AdamW (INTELLECT-4 Sec. 3.3)",
    )
    p.add_argument(
        "--opt-mode",
        type=str,
        choices=["muon", "soap"],
        default="muon",
        help="2D matrix optimizer geometry: 'muon' (Polar Express / NS-5) or 'soap' (Kronecker-eigenbasis Adam)",
    )
    p.add_argument(
        "--soap-precond-every",
        type=int,
        default=10,
        help="Steps between SOAP Kronecker QR power-iteration eigenbasis refreshes",
    )
    p.add_argument("--soap-beta2", type=float, default=0.95, help="SOAP Kronecker & rotated second-moment beta2")
    p.add_argument("--warmup-steps", type=int, default=300)
    p.add_argument(
        "--lr-schedule",
        type=str,
        choices=["cosine", "wsd"],
        default="cosine",
        help="LR decay schedule: cosine (default) or WSD (stable plateau + 1-sqrt cooldown)",
    )
    p.add_argument(
        "--wsd-decay-frac",
        type=float,
        default=0.15,
        help="Fraction of total steps spent in WSD cooldown tail when --lr-schedule=wsd",
    )
    p.add_argument(
        "--min-lr-ratio",
        type=float,
        default=-1.0,
        help="Minimum LR ratio at end of schedule (<0 uses 0.1 for cosine, 0.02 for wsd)",
    )
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument(
        "--finite-check-every",
        type=int,
        default=10,
        help="Check loss/grad finiteness every N steps (avoids per-step CUDA stream sync stalls; 1=every step)",
    )
    p.add_argument("--moe-lb-gamma", type=float, default=1e-2)
    p.add_argument("--use-jepa", action="store_true", help="Enable joint Multi-Span EMA-JEPA loss")
    p.add_argument(
        "--jepa-every",
        type=int,
        default=1,
        help="Run Multi-Span EMA-JEPA every N training steps (e.g. 4 amortizes JEPA overhead by 75%%)",
    )
    p.add_argument(
        "--jepa-batch-frac",
        type=float,
        default=1.0,
        help="Fraction of each microbatch passed to JEPA head (e.g. 0.5 at bs=256 keeps 65k JEPA tokens/call)",
    )
    p.add_argument("--attach-ple", action="store_true", help="Attach zero-shock Per-Layer Embeddings (PLE)")
    p.add_argument("--ple-dim", type=int, default=64, help="Per-layer embedding width (d_ple)")
    p.add_argument("--ple-dropout", type=float, default=0.10, help="Training PLE dropout probability")
    p.add_argument(
        "--attach-pin4",
        action="store_true",
        help="Attach zero-shock fused Pin(4) chiral reflection bridges to all layer RMSNorms",
    )
    p.add_argument(
        "--attach-attn-gate",
        action="store_true",
        help="Attach zero-shock Qwen3 sigmoid attention output gates (`2 * sigmoid(W_g x + b_g)`)",
    )
    p.add_argument(
        "--attn-gate-mode",
        type=str,
        choices=["headwise", "elementwise"],
        default="headwise",
        help="Qwen3 attention output gate granularity when --attach-attn-gate is enabled",
    )
    p.add_argument(
        "--attach-canon",
        action="store_true",
        help="Attach zero-shock Canon-A (pre-attn) & Canon-C (pre-MoE) causal depthwise short-convs",
    )
    p.add_argument("--canon-kernel", type=int, default=4, help="Canon causal depthwise conv kernel width (1..4)")
    p.add_argument(
        "--attach-x0-res",
        action="store_true",
        help="Attach zero-shock per-ring X_0 embedding residual anchors across all layers",
    )
    p.add_argument(
        "--attach-backout",
        action="store_true",
        help="Attach zero-shock mid-trunk Backout residual subtraction before final_norm",
    )
    p.add_argument(
        "--attach-mhc",
        action="store_true",
        help="Attach zero-shock Sinkhorn-Knopp doubly-stochastic mHC cross-ring residual mixers",
    )
    p.add_argument("--mhc-dyn-dim", type=int, default=8, help="Low-rank dynamic logit width for RingMHCMixer")
    p.add_argument(
        "--min-shard-cursors",
        type=int,
        default=4,
        help="Minimum concurrent shard cursors per domain in StreamingHFMixLoader",
    )
    p.add_argument(
        "--tier1-multipliers",
        action="store_true",
        help=(
            "Enable the proven Tier-1 Compute Multiplier Bundle (Arm C winner): NorMuon + Cautious WD + "
            "Qwen3 Attn Gate + Canon-A/C + X0 + Backout + mHC + Teleport-250 + Eigen-SWA"
        ),
    )
    p.add_argument(
        "--unlock-dead-gates",
        action="store_true",
        help="Break multiplicative 0*0 gate saddles (e.g. dead core attention/hub gates) with 0.0 Step-0 drift",
    )
    p.add_argument(
        "--grow-width",
        type=int,
        default=0,
        help="Zero-shock trunk ring expansion (`n_rings += N`, e.g. 1 grows d_model 256 -> 512)",
    )
    p.add_argument(
        "--graft-experts",
        action="store_true",
        help="Zero-shock graft routed MoE experts to span all `n_rings` after width growth",
    )
    p.add_argument(
        "--grow-heads",
        type=int,
        default=0,
        help="Zero-shock attention head-group expansion (`n_head_groups += N`, e.g. 1 grows 4 -> 8 heads)",
    )
    p.add_argument(
        "--grow-hub",
        type=int,
        default=0,
        help="Zero-shock shared QuatGP hub chunk expansion (`k_hub += N`, e.g. 1 grows d_hub_eff 128 -> 256)",
    )
    p.add_argument(
        "--grow-vocab-rank",
        type=int,
        default=0,
        help="Zero-shock vocabulary rank expansion (`n_vocab_rings += N`, e.g. 1 grows d_vocab_eff 128 -> 256)",
    )
    p.add_argument(
        "--grow-depth-core",
        type=int,
        default=0,
        help="Zero-shock Core physical depth expansion (`n_core += N`, 0.0 Step-0 drift incl. PLE)",
    )
    p.add_argument(
        "--add-experts",
        type=int,
        default=0,
        help="Zero-shock append N routed MoE experts per layer (`n_experts += N`, 0.0 Step-0 drift)",
    )
    p.add_argument(
        "--split-experts-factor",
        type=int,
        default=1,
        help="Zero-shock fine-grained MoE split factor (e.g. 2 splits 8x256 top-1 -> 16x128 top-2 at exact same FLOPs/params)",
    )
    p.add_argument(
        "--split-router-noise",
        type=float,
        default=0.0,
        help="Orthogonal anti-correlated sibling router perturbation std at split time (e.g. 0.06 unlocks cross-pair routing)",
    )
    p.add_argument(
        "--attach-skip-engram",
        action="store_true",
        help="Attach zero-shock skip-bigram conditional memory bank ((0,2) and (0,3) gapped n-grams)",
    )
    p.add_argument(
        "--select-min-nll",
        type=float,
        default=0.0,
        help="Online selective Cut-CE lower NLL threshold (0 disables; e.g. 0.20 downsamples memorized boilerplate)",
    )
    p.add_argument(
        "--select-max-nll",
        type=float,
        default=0.0,
        help="Online selective Cut-CE upper NLL cap (0 disables; e.g. 10.0 masks irreducible noise outliers)",
    )
    p.add_argument(
        "--select-easy-keep",
        type=float,
        default=0.20,
        help="Stochastic keep probability for trivial tokens below --select-min-nll (prevents drift/forgetting)",
    )
    p.add_argument(
        "--loop-supervise",
        action="store_true",
        help="Enable deep-loop supervision + zero-HBM R_max -> R_early hidden self-distillation on penultimate loop pass",
    )
    p.add_argument("--loop-sup-min-loops", type=int, default=3, help="Minimum cur_r to trigger deep-loop supervision (3 avoids untrained R=1)")
    p.add_argument("--loop-sup-ce-weight", type=float, default=0.05, help="Weight on penultimate loop auxiliary Cut-CE")
    p.add_argument("--loop-sup-kd-weight", type=float, default=0.08, help="Weight on R_max -> R_early pre-logit self-distillation")
    p.add_argument(
        "--loop-sup-batch-frac",
        type=float,
        default=0.25,
        help="Microbatch slice fraction supervised on penultimate loop pass (default 0.25 -> <3%% overhead)",
    )
    p.add_argument(
        "--jepa-plan-bridge",
        action="store_true",
        help="Enable zero-shock closed-loop JEPA plan bridge injecting causal z_plan - z into loops r>=1",
    )
    p.add_argument(
        "--jepa-plan-multi-horizon",
        action="store_true",
        help="Use fused multi-horizon ([1..5] + [5..13]) semantic displacement in JEPA Plan Bridge",
    )
    p.add_argument(
        "--attach-loop-prelude",
        action="store_true",
        help="Attach zero-shock Huginn contextualized Preamble re-injector for loop passes r>=1",
    )
    p.add_argument(
        "--attach-ouro-exit",
        action="store_true",
        help="Attach zero-shock Ouro per-token loop exit gate + entropy-regularized weighted-exit loss",
    )
    p.add_argument(
        "--ouro-entropy-beta",
        type=float,
        default=0.04,
        help="Ouro per-token exit entropy bonus weight (-beta * H(q))",
    )
    p.add_argument(
        "--ouro-balance-weight",
        type=float,
        default=0.02,
        help="Ouro batch-mean depth balance KL weight (prevents premature all-token collapse)",
    )
    p.add_argument(
        "--ouro-min-loop",
        type=int,
        default=2,
        help="Minimum loop depth eligible for Ouro per-token exit (default 2)",
    )
    p.add_argument(
        "--sluice-top-frac",
        type=float,
        default=1.0,
        help="Keep top fraction of documents per batch ranked by Sluice data_value + 0.5*ic_drop (1.0 disables)",
    )
    p.add_argument(
        "--sluice-exclude-incompressible",
        action="store_true",
        help="Drop documents marked regime=='Incompressible' in curated OSAILABS Parquet metadata",
    )
    p.add_argument(
        "--eval-reasoning",
        action="store_true",
        help="Evaluate deterministic OOD zero-shot reasoning probes (math/algebra/logic/counterfactual) at R=2,3,4",
    )
    p.add_argument(
        "--attach-spin4-heads",
        type=int,
        default=0,
        help="Attach zero-shock non-abelian Spin(4) dynamic rotor heads to trailing N query heads (0 disables)",
    )
    p.add_argument(
        "--from-scratch",
        action="store_true",
        help="Initialize a fresh Tier-1 SeedV0Model from scratch (reusing tokenizer from --seed-tag) for clean iso-FLOP architecture bake-offs",
    )
    p.add_argument("--init-ckpt-dir", type=Path, default=None, help="Load local SeedV0Model SafeTensors dir (e.g. Rung 0 -> Rung 1)")
    p.add_argument("--scratch-rings", type=int, default=2, help="Initial trunk rings for --from-scratch (1=d256 Rung 0, 2=d512 Rung 1)")
    p.add_argument("--scratch-head-groups", type=int, default=2, help="Initial attention head groups for --from-scratch")
    p.add_argument("--scratch-k-hub", type=int, default=2, help="Initial shared QuatGP hub slices for --from-scratch")
    p.add_argument("--scratch-n-experts", type=int, default=8, help="Initial routed MoE expert count for --from-scratch")
    p.add_argument("--scratch-active-k", type=int, default=1, help="Initial routed MoE top-k active experts for --from-scratch")
    p.add_argument("--scratch-d-exp", type=int, default=256, help="Initial routed MoE expert inner dim for --from-scratch")
    p.add_argument(
        "--moe-gate-mode",
        type=str,
        choices=["softmax", "sigmoid"],
        default="softmax",
        help="MoE top-k gating function: 'softmax' (legacy) or 'sigmoid' (DeepSeek-V3 variance-preserving sigmoid)",
    )
    p.add_argument(
        "--skip-canon-a-on-convnext",
        action="store_true",
        help="Skip redundant K=4 Canon-A conv immediately before K=7+d4 RingConvNeXt1D layers",
    )
    p.add_argument(
        "--core-hourglass-stride",
        type=int,
        default=1,
        help="Strictly causal 1D Hourglass Core compression stride P (1=flat token res, 2 or 4=P-fold Core FLOP reduction)",
    )
    p.add_argument(
        "--loop-bptt-depth",
        type=int,
        default=0,
        help="Huginn truncated depth-BPTT window (0=full BPTT, 2=backprop only final 2 loop passes while keeping Preamble direct grads)",
    )
    p.add_argument("--scratch-spin4-heads", type=int, default=2, help="Initial Spin(4) rotor query heads per group for --from-scratch (0, 2, or 4)")
    p.add_argument("--scratch-d-vocab", type=int, default=256, help="Per-ring vocab rank d_vocab for --from-scratch (128 smallest scalable rung, 256 legacy)")
    p.add_argument("--unbounded-growth", action="store_true", help="Use unlimited SeedV0Budget (0=unbounded across all 6+ growth axes)")
    p.add_argument("--dataset", type=str, default="osailabs", choices=["osailabs", "tinystories", "primer"])
    p.add_argument("--primer-dir", type=Path, default=None, help="Local RFC-0001 primer dir (data/train, data/val)")
    p.add_argument("--primer-repo", type=str, default="OSAILABS/model1-primer-v1")
    p.add_argument(
        "--replay-primer-repo",
        type=str,
        default=None,
        help="Optional secondary HF primer repo to interleave via --primer-ratio-start/--primer-ratio-end (e.g. primer-v1 replay during Stage-2b openai-math-primer CPT)",
    )
    p.add_argument("--curriculum-tiers", action="store_true", help="Ramp primer T0 -> T1 -> T2 during Rung 0")
    p.add_argument("--primer-ratio-start", type=float, default=0.0, help="Initial primer replay ratio during osailabs or Stage-2b primer runs")
    p.add_argument("--primer-ratio-end", type=float, default=0.0, help="Final primer replay ratio during osailabs or Stage-2b primer runs")
    p.add_argument("--eval-primer", action="store_true", help="Also evaluate held-out Primer retention BPB during STEM runs")
    p.add_argument("--sample-generations", action="store_true", help="Print Story/Math/Code/Science completions at end")
    p.add_argument(
        "--attn-pattern",
        type=str,
        choices=[
            "gqa",
            "hybrid_3_1",
            "all_spin_delta",
            "ncm_3_1",
            "all_ncm",
            "ncm_spin_delta",
            "ncm_spin_211",
            "convnext_3_1",
        ],
        default="gqa",
        help="Attention pattern for --from-scratch models",
    )
    p.add_argument(
        "--convnext-expand",
        type=float,
        default=1.0,
        help="Channel expansion ratio d_mix / d_base for RingConvNeXt1D (1.0=param-matched 3d^2, 1.5=wider FLOP reinvest)",
    )
    p.add_argument(
        "--use-gaussian-lens",
        action="store_true",
        help="Enable Joint Content-RBF + Moving Time-Window Gaussian-Lens FlashAttention on GQA & NCM concept space",
    )
    p.add_argument(
        "--use-oca-freeslot",
        action="store_true",
        help="Enable Free-Slot Orbital Covalent Attention (OCA-v1: 2D Hamiltonian energy resonance + valence salience in 0%%-FLOP Gaussian-Lens pad slots)",
    )
    p.add_argument(
        "--attach-canon-d",
        action="store_true",
        help="Attach zero-shock Canon-D causal depthwise short-conv inside SharedQuatHub (completes Canon-ABCD)",
    )
    p.add_argument(
        "--use-loop-moe-bias",
        action="store_true",
        help="Enable 0%%-FLOP per-loop-pass MoE router biases for depth-specialized expert routing",
    )
    p.add_argument(
        "--iclm-pack",
        action="store_true",
        help="Enable 0%%-GPU-FLOP online semantic buffer packing (ICLM rare-token topical chaining before chunking)",
    )
    p.add_argument(
        "--iclm-mix-prob",
        type=float,
        default=1.0,
        help="Probability of using ICLM topical chaining vs Best-Fit Decreasing per refill batch when --iclm-pack is active (e.g. 0.75 for 75/25 ablation)",
    )
    p.add_argument(
        "--ncm-chunk-size",
        type=int,
        default=4,
        help="Concept stride R_c for NCM-Attention (default 4)",
    )
    p.add_argument(
        "--ncm-local-window",
        type=int,
        default=32,
        help="Bottom-up local causal sliding window size W for NCM-Attention",
    )
    p.add_argument(
        "--ncm-plan-steer",
        action="store_true",
        help="Enable Full-Backbone True-NCM: persistent loop-refined Next-Concept Plan steering Attention queries, MoE routing & Coda LM-head FiLM",
    )
    p.add_argument(
        "--ncm-hypotheses",
        type=int,
        default=1,
        help="Number of Mixture-of-Concepts (MoC) Next-Concept hypotheses K (1=single, 4=multi-modal winner-takes-all)",
    )
    p.add_argument(
        "--ncm-sharp-loss",
        action="store_true",
        help="Enable sharp multi-modal NCM objective (Contrastive InfoNCE + Multi-Horizon +2 lookahead + Blackwell Triton SIGReg)",
    )
    p.add_argument(
        "--ncm-loss-weight",
        type=float,
        default=0.05,
        help="Weight on self-supervised Next-Concept Modeling (NCM) latent prediction + compression loss",
    )
    p.add_argument(
        "--delta-rank",
        type=int,
        choices=[1, 2],
        default=1,
        help="Householder rank for Spin(4)-DeltaNet layers (1=Spin-DeltaNet, 2=Rank-2 Spin-DeltaProduct)",
    )
    p.add_argument(
        "--spin-delta-rotors",
        type=int,
        default=4,
        help="Number of SU(2) non-abelian rotors/head for Spin(4)-DeltaNet (0=plain Gated DeltaNet ablation)",
    )
    p.add_argument(
        "--attach-canon-b",
        action="store_true",
        help="Attach zero-shock Canon-B Q/K/V phrase short-conv to GQA layers",
    )
    p.add_argument(
        "--attach-key-res",
        action="store_true",
        help="Attach zero-shock Layer-0 Key Residual (k_0) to GQA layers",
    )
    p.add_argument(
        "--attach-diff-attn",
        action="store_true",
        help="Attach zero-shock paired Differential Attention noise-canceling to GQA layers",
    )
    p.add_argument(
        "--attach-cross-loop-attn",
        action="store_true",
        help="Attach zero-shock Cross-Loop iterative Q/K refinement across looped Core passes",
    )
    p.add_argument(
        "--osai-softmax",
        action="store_true",
        help="Shorthand enabling all 4 Track-A OSAI-Softmax upgrades (Canon-B + k_0 + DiffAttn + Cross-Loop Q/K)",
    )
    p.add_argument(
        "--spin4-pos-mode",
        type=str,
        choices=["hybrid_rope", "spin4_subgroup"],
        default="hybrid_rope",
        help="Positional geometry for Spin(4) heads (hybrid_rope preserves 0.0 Step-0 drift on pretrained ckpts)",
    )
    p.add_argument(
        "--teleport-every",
        type=int,
        default=0,
        help="Run exact Block-4 QuatGP loss-preserving symmetry teleportation every N steps (0 disables)",
    )
    p.add_argument("--teleport-alpha", type=float, default=0.5, help="Symmetry teleportation damping exponent")
    p.add_argument(
        "--use-eigen-swa",
        action="store_true",
        help="Apply curvature-filtered Eigen-SWA + RMS-65 over the trailing training window before final save",
    )
    p.add_argument("--eigen-swa-frac", type=float, default=0.20, help="Trailing step fraction for Eigen-SWA")
    p.add_argument(
        "--eigen-swa-gram-every",
        type=int,
        default=10,
        help="Steps between lightweight Muon Kronecker Gram EMA updates inside the Eigen-SWA window",
    )
    p.add_argument("--eigen-swa-rms-strength", type=float, default=0.65, help="RMS row-norm restoration strength")
    p.add_argument(
        "--mtp-depth",
        type=int,
        default=0,
        help="Attach zero-shock DeepSeek-V3 Multi-Token Prediction head of depth K (0 disables)",
    )
    p.add_argument("--mtp-weight", type=float, default=0.3, help="Weight on auxiliary MTP loss")
    p.add_argument(
        "--mtp-batch-frac",
        type=float,
        default=1.0,
        help="Microbatch slice fraction passed to compiled MTP head (e.g. 0.25 cuts MTP overhead by 4x)",
    )
    p.add_argument("--pack-docs", action="store_true", help="Use Best-Fit Decreasing document bin packing")
    p.add_argument(
        "--mask-eod-cross-doc",
        action="store_true",
        help="Mask CE loss at EOD tokens so unrelated cross-doc first tokens are ignored",
    )
    p.add_argument(
        "--doc-mask",
        action="store_true",
        help="Enable document-isolated causal FlexAttention across EOD boundaries",
    )
    p.add_argument("--attach-vision-jepa", action="store_true", help="Attach/load Vision Tower + Vision-Text JEPA bridge")
    p.add_argument("--loop-choices", type=str, default="2,3,4")
    p.add_argument("--loop-probs", type=str, default="0.5,0.35,0.15")
    p.add_argument("--tier-filter", type=str, choices=["all", "tier_s"], default="all")
    p.add_argument("--math-weight", type=float, default=0.35)
    p.add_argument("--code-weight", type=float, default=0.25)
    p.add_argument("--web-weight", type=float, default=0.25)
    p.add_argument("--science-weight", type=float, default=0.15)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--hf-push-every", type=int, default=2000, help="Push private checkpoint every N steps (0=end only)")
    p.add_argument("--no-hf-push", action="store_true", help="Disable private HF checkpoint upload")
    p.add_argument(
        "--max-val-regression",
        type=float,
        default=0.35,
        help="Abort training (saving GPU credits) if held-out R2 eval loss regresses > this many nats above best (0 disables)",
    )
    p.add_argument(
        "--fp8",
        action="store_true",
        help="Enable Blackwell Rowwise FP8 Linear + 1x64 Blockwise FP8 Grouped MoE GEMMs (exact FP32 bwd accum + BF16 Cut-CE LM head)",
    )
    p.add_argument(
        "--fp8-lm-head",
        action="store_true",
        help="Experimental: per-tensor Blackwell FP8 Cut CE (keep disabled / exact BF16 Cut CE for sharp pretrained logits)",
    )
    p.add_argument(
        "--compile",
        action="store_true",
        help="Enable zero-graph-break torch.compile over the training forward/backward graph",
    )
    p.add_argument(
        "--compile-mode",
        type=str,
        choices=["default", "reduce-overhead", "max-autotune-no-cudagraphs"],
        default="default",
        help="torch.compile Inductor mode when --compile is enabled",
    )
    p.add_argument("--eval-only", action="store_true", help="Only evaluate seed checkpoint on HF val splits")
    p.add_argument("--tok-threads", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.osai_softmax:
        args.attach_canon_b = True
        args.attach_key_res = True
        args.attach_diff_attn = True
        args.attach_cross_loop_attn = True
    if args.tier1_multipliers:
        args.normuon = True
        args.cautious_wd = True
        args.attach_attn_gate = True
        args.attach_canon = True
        args.attach_x0_res = True
        args.attach_backout = True
        args.attach_mhc = True
        args.use_eigen_swa = True
        if args.teleport_every <= 0:
            args.teleport_every = 250
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        print(f"Device: {torch.cuda.get_device_name(0)} (sm_{torch.cuda.get_device_capability(0)[0]}{torch.cuda.get_device_capability(0)[1]})")
    else:
        print("Device: CPU")

    # 1. Load seed checkpoint + tokenizer (download from private HF if not already cached locally)
    ckpt_dir = args.init_ckpt_dir if args.init_ckpt_dir is not None else (args.local_ckpt_root / "checkpoints" / args.seed_tag)
    tok_dir = args.local_ckpt_root / "tokenizer"
    need_seed_weights = (not args.from_scratch) and (args.init_ckpt_dir is None)
    if (need_seed_weights and not (ckpt_dir / "model.safetensors").exists()) or not (tok_dir / "tokenizer_config.json").exists():
        print(f"Downloading private seed {args.hf_ckpt_repo} [{args.seed_tag}]...")
        dl_ckpt, tok_dir = download_seed_bundle(
            repo_id=args.hf_ckpt_repo, tag=args.seed_tag, local_dir=args.local_ckpt_root
        )
        if args.init_ckpt_dir is None:
            ckpt_dir = dl_ckpt

    tokenizer = Model1Tokenizer64K(tok_dir)
    print(f"Tokenizer loaded: vocab={tokenizer.vocab_size}, eod={tokenizer.eod_id}, backend={tokenizer.backend}")
    if args.from_scratch and args.select_max_nll > 0.0:
        min_safe_cap = math.log(float(tokenizer.vocab_size)) + 2.0
        if float(args.select_max_nll) < min_safe_cap:
            raise ValueError(
                f"--select-max-nll={args.select_max_nll} is unsafe for --from-scratch "
                f"(initial uniform CE is ln({tokenizer.vocab_size})={math.log(float(tokenizer.vocab_size)):.2f}; "
                f"capping below {min_safe_cap:.2f} permanently self-censors ~90% of vocab on Step 1 — ReiShI INC-0002). "
                "Use --select-max-nll=0 on cold-start or apply only to converged CPT checkpoints."
            )

    if args.from_scratch:
        # Fresh Tier-1 Model 1 architecture (d=256 Rung-0 or d=512 Rung-1) for clean iso-FLOP A/Bs
        scratch_cfg = SeedV0Config(
            vocab_size=tokenizer.vocab_size,
            d_vocab=int(args.scratch_d_vocab),
            n_vocab_rings=1,
            n_rings=int(args.scratch_rings),
            d_ring=256,
            n_heads=4,
            n_kv_heads=2,
            n_head_groups=int(args.scratch_head_groups),
            k_hub=int(args.scratch_k_hub),
            d_hub=128,
            n_experts=int(args.scratch_n_experts),
            active_k=int(args.scratch_active_k),
            d_exp=int(args.scratch_d_exp),
            max_seq_len=max(512, int(args.seq_len)),
            mlp_mode="quat_gp",
            moe_every=1,
            n_preamble=1,
            n_core=4,
            n_coda=1,
            n_loops=2,
            max_loop_adapters=4,
            use_value_residual=True,
            use_pin4_norm=True,
            n_spin4_heads=int(args.scratch_spin4_heads),
            spin4_pos_mode=args.spin4_pos_mode,
            attn_gate_mode="headwise",
            use_canon_conv=True,
            canon_kernel=args.canon_kernel,
            use_x0_residual=True,
            use_backout=True,
            use_mhc=True,
            mhc_dyn_dim=args.mhc_dyn_dim,
            attn_pattern=args.attn_pattern,
            convnext_expand=float(args.convnext_expand),
            delta_rank=args.delta_rank,
            spin_delta_rotors=args.spin_delta_rotors,
            use_canon_b=args.attach_canon_b,
            use_key_residual=args.attach_key_res,
            use_diff_attn=args.attach_diff_attn,
            use_cross_loop_attn=args.attach_cross_loop_attn,
            use_gaussian_lens=(args.use_gaussian_lens or args.use_oca_freeslot),
            use_oca_freeslot=args.use_oca_freeslot,
            use_canon_d=args.attach_canon_d,
            use_loop_moe_bias=args.use_loop_moe_bias,
            moe_gate_mode=args.moe_gate_mode,
            skip_canon_a_on_convnext=args.skip_canon_a_on_convnext,
            core_hourglass_stride=int(args.core_hourglass_stride),
            ncm_chunk_size=args.ncm_chunk_size,
            ncm_local_window=args.ncm_local_window,
            use_ncm_plan_steer=args.ncm_plan_steer,
            ncm_hypotheses=args.ncm_hypotheses,
            use_ncm_sharp_loss=args.ncm_sharp_loss,
            use_fp8=args.fp8,
        )
        engram_specs = (
            EngramBankSpec(
                name="hot_bigram",
                ngrams=((0, 1),),
                n_heads=4,
                n_buckets=65536,
                d_head=16,
                dropout_p=0.10,
                tier="hot",
                alpha_init=0.05,
                conv_kernel=4,
                seed_offset=11,
            ),
            EngramBankSpec(
                name="gen_trigram",
                ngrams=((0, 1, 2),),
                n_heads=4,
                n_buckets=131072,
                d_head=16,
                dropout_p=0.15,
                tier="general",
                alpha_init=0.05,
                conv_kernel=4,
                seed_offset=23,
            ),
        )
        scratch_budget = SeedV0Budget.unlimited() if args.unbounded_growth else None
        model = SeedV0Model(scratch_cfg, budget=scratch_budget, engram_specs=engram_specs).to(device)
        model.activate_all_rings_()
        if args.attach_ple:
            ple_cfg = PLEConfig(
                vocab_size=model.vocab_size,
                n_physical_layers=len(model.all_layers()),
                d_ple=args.ple_dim,
                dropout_p=args.ple_dropout,
                alpha_init=0.05,
            )
            model.attach_ple_bank_(
                PerLayerEmbeddingBank(ple_cfg, n_rings=model.cfg.n_rings, d_ring=model.cfg.d_ring)
            )
        seed_tokens = 0
        seed_step = 0
        print(
            f"Initialized FROM-SCRATCH d={model.d_model} model: attn_pattern={scratch_cfg.attn_pattern}, "
            f"delta_rank={scratch_cfg.delta_rank}, spin_delta_rotors={scratch_cfg.spin_delta_rotors}, "
            f"canon_b={scratch_cfg.use_canon_b}, k_res={scratch_cfg.use_key_residual}, "
            f"diff_attn={scratch_cfg.use_diff_attn}, cross_loop={scratch_cfg.use_cross_loop_attn}, "
            f"gaussian_lens={scratch_cfg.use_gaussian_lens}, oca_freeslot={scratch_cfg.use_oca_freeslot}, "
            f"canon_d={scratch_cfg.use_canon_d}, loop_moe_bias={scratch_cfg.use_loop_moe_bias}, "
            f"spin4_heads={scratch_cfg.n_spin4_heads}, k_hub={scratch_cfg.k_hub}, "
            f"ncm_chunk={scratch_cfg.ncm_chunk_size}, "
            f"ncm_steer={scratch_cfg.use_ncm_plan_steer}, ncm_K={scratch_cfg.ncm_hypotheses}, "
            f"ncm_sharp={scratch_cfg.use_ncm_sharp_loss}"
        )
    else:
        model, seed_meta = SeedV0Model.load_safetensors_dir(ckpt_dir, device=device, load_engrams=True)
        seed_tokens = int(seed_meta.get("tokens_seen", 0))
        seed_step = int(seed_meta.get("step", 0))

    if args.attach_ple and model.ple_bank is None:
        ple_cfg = PLEConfig(
            vocab_size=model.vocab_size,
            n_physical_layers=len(model.all_layers()),
            d_ple=args.ple_dim,
            dropout_p=args.ple_dropout,
            alpha_init=0.0,
        )
        ple_bank = PerLayerEmbeddingBank(ple_cfg, n_rings=model.cfg.n_rings, d_ring=model.cfg.d_ring)
        model.attach_ple_bank_(ple_bank)
        print(
            f"Attached zero-shock PLE: d_ple={args.ple_dim}, layers={ple_cfg.n_physical_layers}, "
            f"params={sum(p.numel() for p in ple_bank.parameters()):,}"
        )

    if args.unlock_dead_gates:
        ul = model.unlock_dead_gates_()
        print(
            f"Unlocked dead multiplicative gate saddles (0.0 Step-0 drift): "
            f"attn_layers={ul['attn_unlocked']}, shared_hubs={ul['hub_unlocked']}"
        )

    if args.attach_pin4 and not model.cfg.use_pin4_norm:
        n_pin4 = model.attach_pin4_norms_()
        print(f"Attached zero-shock fused Pin(4) chiral bridges to {n_pin4} layer RMSNorms (0.0 Step-0 drift)")

    if args.attach_spin4_heads > 0 and model.cfg.n_spin4_heads == 0:
        n_s4 = model.attach_spin4_heads_(
            args.attach_spin4_heads,
            pos_mode=args.spin4_pos_mode,
            init_alpha=0.0,
        )
        print(
            f"Attached zero-shock Spin(4) rotor heads ({args.attach_spin4_heads}/{model.cfg.n_heads}, "
            f"mode={args.spin4_pos_mode}) across {n_s4} attention head groups"
        )

    do_growth = (
        (args.grow_width > 0)
        or args.graft_experts
        or (args.grow_heads > 0)
        or (args.grow_hub > 0)
        or (args.grow_vocab_rank > 0)
        or (args.grow_depth_core > 0)
        or (args.add_experts > 0)
    )
    if args.unbounded_growth:
        model.budget = SeedV0Budget.unlimited()
    probe_x_grow: torch.Tensor | None = None
    lg_pre_grow: torch.Tensor | None = None
    if do_growth and (not args.from_scratch):
        prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
        prev_tf32_cn = torch.backends.cudnn.allow_tf32
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        probe_x_grow = torch.randint(10, min(5000, tokenizer.vocab_size), (2, 32), device=device, dtype=torch.long)
        model.eval()
        with torch.no_grad():
            lg_pre_grow, _ = model(probe_x_grow, return_logits=True, n_loops=2)

    if args.grow_width > 0:
        ok_w = model.grow_width_(args.grow_width)
        print(
            f"Zero-shock grow_width_(+{args.grow_width}) -> ok={ok_w}, "
            f"n_rings={model.cfg.n_rings}, d_model={model.d_model}"
        )
    if args.grow_vocab_rank > 0:
        ok_v = model.grow_vocab_rank_(args.grow_vocab_rank)
        print(
            f"Zero-shock grow_vocab_rank_(+{args.grow_vocab_rank}) -> ok={ok_v}, "
            f"n_vocab_rings={model.cfg.n_vocab_rings}, d_vocab={model.d_vocab}"
        )
    if args.graft_experts:
        n_gr = model.graft_experts_()
        print(f"Zero-shock graft_experts_() -> grafted {n_gr} experts to n_rings={model.cfg.n_rings}")
    if args.add_experts > 0:
        n_ae = model.add_experts_(args.add_experts)
        print(
            f"Zero-shock add_experts_(+{args.add_experts}) -> added {n_ae} experts total "
            f"(n_experts={model.cfg.n_experts})"
        )
    if args.grow_heads > 0:
        ok_h = model.grow_heads_(args.grow_heads)
        print(
            f"Zero-shock grow_heads_(+{args.grow_heads}) -> ok={ok_h}, "
            f"n_head_groups={model.cfg.n_head_groups} (total_heads={model.cfg.n_heads * model.cfg.n_head_groups})"
        )
    if args.grow_hub > 0:
        ok_k = model.grow_hub_(args.grow_hub)
        print(
            f"Zero-shock grow_hub_(+{args.grow_hub}) -> ok={ok_k}, "
            f"k_hub={model.cfg.k_hub} (d_hub_eff={model.cfg.d_hub * model.cfg.k_hub})"
        )
    if args.grow_depth_core > 0:
        ok_d = model.grow_depth_("core", args.grow_depth_core)
        print(
            f"Zero-shock grow_depth_(core, +{args.grow_depth_core}) -> ok={ok_d}, "
            f"n_core={model.cfg.n_core}, physical_layers={len(model.all_layers())}"
        )
    if probe_x_grow is not None and lg_pre_grow is not None:
        model.eval()
        with torch.no_grad():
            lg_post_grow, _ = model(probe_x_grow, return_logits=True, n_loops=2)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
            torch.backends.cudnn.allow_tf32 = prev_tf32_cn
        assert lg_post_grow is not None
        g_drift = float((lg_pre_grow - lg_post_grow).abs().max().item())
        print(f"Zero-shock FP32 growth parity verified: max_logit_drift={g_drift:.3e}", flush=True)
        assert g_drift < 1e-4, f"Zero-shock growth violated: drift={g_drift}"
        model.train()
    if args.fp8:
        model.set_fp8_(True)
        print("Enabled Blackwell Rowwise FP8 Linear + 1x64 Blockwise FP8 Grouped MoE GEMMs (exact BF16 Cut-CE LM head)")
    if args.split_experts_factor > 1:
        n_sp = model.split_experts_(
            args.split_experts_factor, router_noise_std=args.split_router_noise
        )
        print(
            f"Zero-shock split_experts_({args.split_experts_factor}, noise={args.split_router_noise}) "
            f"across {n_sp} MoE layers -> n_experts={model.cfg.n_experts}, active_k={model.cfg.active_k}, d_exp={model.cfg.d_exp}"
        )

    if args.attach_skip_engram and all(b.spec.name != "skip_bigram" for b in model.engram_banks):
        skip_spec = EngramBankSpec(
            name="skip_bigram",
            ngrams=((0, 2), (0, 3)),
            n_heads=4,
            n_buckets=65536,
            d_head=16,
            dropout_p=0.15,
            tier="hot",
            alpha_init=0.0,
            conv_kernel=4,
            seed_offset=31,
        )
        skip_bank = EngramBank(
            skip_spec,
            n_rings=model.cfg.n_rings,
            d_ring=model.cfg.d_ring,
            n_sites=len(model.cfg.engram_sites),
        ).to(device)
        model.attach_engram_bank_(skip_bank, zero_init=True)
        print(
            f"Attached zero-shock skip_bigram Engram bank ((0,2)+(0,3), "
            f"params={sum(p.numel() for p in skip_bank.parameters()):,}, 0.0 Step-0 drift)"
        )

    if args.attach_attn_gate and model.cfg.attn_gate_mode == "none":
        n_ag = model.attach_attn_gate_(mode=args.attn_gate_mode)
        print(
            f"Attached zero-shock Qwen3 Gated Attention ({args.attn_gate_mode}) across {n_ag} head groups (0.0 Step-0 drift)"
        )
    if args.attach_canon_b and not model.cfg.use_canon_b:
        n_cb = model.attach_canon_b_(kernel_size=args.canon_kernel)
        print(
            f"Attached zero-shock Canon-B Q/K/V phrase convs (K={args.canon_kernel}) across {n_cb} head groups (0.0 Step-0 drift)"
        )
    if args.attach_key_res and not model.cfg.use_key_residual:
        n_kr = model.attach_key_residual_()
        print(f"Attached zero-shock Layer-0 Key Residual (k_0) across {n_kr} head groups (0.0 Step-0 drift)")
    if args.attach_diff_attn and not model.cfg.use_diff_attn:
        n_da = model.attach_diff_attn_()
        print(f"Attached zero-shock paired DiffAttn noise canceling across {n_da} head groups (0.0 Step-0 drift)")
    if args.attach_cross_loop_attn and not model.cfg.use_cross_loop_attn:
        n_cl = model.attach_cross_loop_attn_()
        print(f"Attached zero-shock Cross-Loop Q/K refinement across {n_cl} attention modules (0.0 Step-0 drift)")
    if args.use_gaussian_lens and not model.cfg.use_gaussian_lens:
        n_gl = model.attach_gaussian_lens_()
        print(f"Attached Gaussian-Lens FlashAttention across {n_gl} head groups")
    if args.use_oca_freeslot and not model.cfg.use_oca_freeslot:
        n_oca = model.attach_oca_freeslot_()
        print(f"Attached zero-shock Free-Slot OCA-v1 across {n_oca} head groups (0.00% extra SDPA FLOPs)")
    if args.attach_canon_d and not model.cfg.use_canon_d:
        n_cd = model.attach_canon_d_(kernel_size=args.canon_kernel)
        print(f"Attached zero-shock Canon-D (K={args.canon_kernel}) inside {n_cd} SharedQuatHubs (0.0 Step-0 drift)")
    if args.use_loop_moe_bias and not model.cfg.use_loop_moe_bias:
        n_lmb = model.attach_loop_moe_bias_()
        print(f"Attached zero-shock Loop-Conditioned MoE Router Bias across {n_lmb} loop adapters (0.00% FLOPs)")
    if args.attach_canon and not model.cfg.use_canon_conv:
        n_cn = model.attach_canon_conv_(kernel_size=args.canon_kernel)
        print(
            f"Attached zero-shock Canon-A/C causal short-convs (K={args.canon_kernel}) to {n_cn} layers (0.0 Step-0 drift)"
        )
    if args.attach_x0_res and not model.cfg.use_x0_residual:
        n_x0 = model.attach_x0_residual_()
        print(f"Attached zero-shock X_0 embedding residual anchors to {n_x0} layers (0.0 Step-0 drift)")
    if args.attach_backout and not model.cfg.use_backout:
        model.attach_backout_()
        print("Attached zero-shock mid-trunk Backout residual subtraction (0.0 Step-0 drift)")
    if args.attach_mhc and not model.cfg.use_mhc:
        n_mhc = model.attach_mhc_(dyn_dim=args.mhc_dyn_dim)
        print(
            f"Attached zero-shock Sinkhorn mHC cross-ring mixers (n_rings={model.cfg.n_rings}, "
            f"dyn_dim={args.mhc_dyn_dim}) to {n_mhc} layers (0.0 Step-0 drift)"
        )
    if args.attach_loop_prelude and model.loop_prelude is None and model.attach_loop_prelude_():
        assert model.loop_prelude is not None
        lp_params = sum(p.numel() for p in model.loop_prelude.parameters())
        print(
            f"Attached zero-shock Huginn LoopPreludeInjector "
            f"(params={lp_params:,}, 0.0 Step-0 drift)"
        )
    if args.attach_ouro_exit and model.ouro_exit_gate is None and model.attach_ouro_exit_gate_():
        assert model.ouro_exit_gate is not None
        oe_params = sum(p.numel() for p in model.ouro_exit_gate.parameters())
        print(
            f"Attached zero-shock OuroExitGate "
            f"(params={oe_params:,}, min_loop={args.ouro_min_loop}, "
            f"beta={args.ouro_entropy_beta}, bal={args.ouro_balance_weight})"
        )

    backbone_params = sum(
        p.numel()
        for n, p in model.named_parameters()
        if not n.startswith("engram_banks.") and not n.startswith("ple_bank.")
    )
    engram_params = sum(p.numel() for n, p in model.named_parameters() if n.startswith("engram_banks."))
    ple_params = sum(p.numel() for n, p in model.named_parameters() if n.startswith("ple_bank."))
    print(
        f"Loaded [{args.seed_tag}]: backbone={backbone_params:,} params, engrams={engram_params:,} params "
        f"({[b.spec.name for b in model.engram_banks]}), ple={ple_params:,} params, "
        f"trained_loops={model.trained_loop_passes}, seed_tokens={seed_tokens:,}, seed_step={seed_step:,}"
    )

    if args.jepa_plan_bridge:
        args.use_jepa = True

    jepa_head: MultiSpanJepaHead | None = None
    jepa_opt: torch.optim.Optimizer | None = None
    plan_opt: torch.optim.Optimizer | None = None
    if args.use_jepa:
        if (not args.from_scratch) and (ckpt_dir / "jepa_head.safetensors").exists():
            jepa_head = MultiSpanJepaHead.load_safetensors(ckpt_dir, device=device)
            if jepa_head.cfg.d_model < model.d_model:
                old_jm = jepa_head.cfg.d_model
                jepa_head.grow_d_model_(model.d_model)
                print(
                    f"Expanded loaded JEPA head input width: d_model {old_jm} -> {model.d_model} "
                    f"(preserved d_jepa={jepa_head.cfg.d_jepa}, params={sum(p.numel() for p in jepa_head.parameters()):,})"
                )
            else:
                print(f"Loaded JEPA head: {sum(p.numel() for p in jepa_head.parameters()):,} params")
        else:
            jepa_head = MultiSpanJepaHead(
                MultiSpanJepaConfig(d_model=model.d_model, d_vocab=model.d_vocab)
            ).to(device)
            print(f"Initialized fresh JEPA head: {sum(p.numel() for p in jepa_head.parameters()):,} params")
        if args.jepa_plan_bridge and jepa_head.plan_proj is None:
            jepa_head.attach_plan_bridge_(
                model.cfg.n_rings,
                model.cfg.d_ring,
                multi_horizon=args.jepa_plan_multi_horizon,
            )
            print(
                f"Attached zero-shock closed-loop JEPA Plan Bridge "
                f"(d_jepa={jepa_head.cfg.d_jepa}, multi_horizon={jepa_head.cfg.plan_multi_horizon} -> "
                f"{model.cfg.n_rings}x{model.cfg.d_ring}, 0.0 Step-0 drift)"
            )
        jepa_opt = torch.optim.AdamW(
            [
                {
                    "params": jepa_head.non_plan_bridge_parameters(),
                    "lr": args.lr_jepa,
                    "weight_decay": args.weight_decay,
                    "base_lr": args.lr_jepa,
                }
            ],
            betas=(0.9, 0.95),
            fused=(device.type == "cuda"),
        )
        pb_named = jepa_head.plan_bridge_named_parameters()
        if pb_named:
            pb_gates = [p for n, p in pb_named if "plan_alphas" in n]
            pb_main = [p for n, p in pb_named if "plan_alphas" not in n]
            pb_groups: list[dict[str, Any]] = [
                {
                    "params": pb_main,
                    "lr": args.lr_plan,
                    "weight_decay": args.weight_decay,
                    "base_lr": args.lr_plan,
                }
            ]
            if pb_gates:
                pb_gate_lr = args.lr_plan * max(4.0, args.gate_lr_mult)
                pb_groups.append(
                    {
                        "params": pb_gates,
                        "lr": pb_gate_lr,
                        "weight_decay": 0.0,
                        "base_lr": pb_gate_lr,
                    }
                )
            plan_opt = torch.optim.AdamW(
                pb_groups,
                betas=(0.9, 0.95),
                fused=(device.type == "cuda"),
            )

    mtp_head: MultiTokenPredictionHead | None = None
    mtp_opt: torch.optim.Optimizer | None = None
    if args.mtp_depth > 0:
        loaded_mtp = False
        if (ckpt_dir / "mtp.safetensors").exists():
            cand_mtp = MultiTokenPredictionHead.load_safetensors(ckpt_dir, device=device)
            if cand_mtp.cfg.n_rings == model.cfg.n_rings and cand_mtp.cfg.d_ring == model.cfg.d_ring:
                mtp_head = cand_mtp
                loaded_mtp = True
                print(
                    f"Loaded MTP head: depth={mtp_head.cfg.depth}, params={sum(p.numel() for p in mtp_head.parameters()):,}"
                )
            else:
                print(
                    f"Loaded MTP head width ({cand_mtp.cfg.d_model}) != model d_model ({model.d_model}); "
                    f"re-initializing zero-shock MTP head at d_model={model.d_model}"
                )
        if not loaded_mtp:
            mtp_cfg = MTPConfig(
                depth=args.mtp_depth,
                n_rings=model.cfg.n_rings,
                d_ring=model.cfg.d_ring,
                weight=args.mtp_weight,
            )
            mtp_head = MultiTokenPredictionHead(mtp_cfg).to(device)
            print(
                f"Attached zero-shock MTP head: depth={mtp_cfg.depth}, weight={mtp_cfg.weight}, "
                f"params={sum(p.numel() for p in mtp_head.parameters()):,}"
            )
        mtp_opt = torch.optim.AdamW(
            [p for p in mtp_head.parameters() if p.requires_grad],
            lr=args.lr_adamw,
            betas=(0.9, 0.95),
            weight_decay=args.weight_decay,
            fused=(device.type == "cuda"),
        )

    vision_bridge: VisionJepaBridge | None = None
    if args.attach_vision_jepa:
        if (ckpt_dir / "vision_jepa.safetensors").exists():
            vision_bridge = VisionJepaBridge.load_safetensors(ckpt_dir, device=device)
            if vision_bridge.cfg.n_rings < model.cfg.n_rings:
                delta_vr = model.cfg.n_rings - vision_bridge.cfg.n_rings
                vision_bridge.grow_rings_(delta_vr)
                print(
                    f"Expanded loaded Vision-JEPA connector rings: +{delta_vr} -> n_rings={vision_bridge.cfg.n_rings} "
                    f"(params={sum(p.numel() for p in vision_bridge.parameters()):,})"
                )
            else:
                print(f"Loaded Vision-JEPA bridge: {sum(p.numel() for p in vision_bridge.parameters()):,} params")
        else:
            d_jepa = jepa_head.cfg.d_jepa if jepa_head is not None else 192
            v_cfg = VisionJepaConfig(
                d_jepa=d_jepa, n_rings=model.cfg.n_rings, d_ring=model.cfg.d_ring
            )
            vision_bridge = VisionJepaBridge(v_cfg).to(device)
            print(
                f"Initialized Vision-JEPA bridge: {sum(p.numel() for p in vision_bridge.parameters()):,} params "
                f"(d_vis={v_cfg.d_vis}, d_jepa={d_jepa}, merge={v_cfg.merge_size}x{v_cfg.merge_size})"
            )

    # 2. Discover OSAILABS HF domain pools + build deterministic held-out eval sets
    domain_spec = {
        "math": (DEFAULT_DOMAIN_REPOS["math"][0], args.math_weight),
        "code": (DEFAULT_DOMAIN_REPOS["code"][0], args.code_weight),
        "web": (DEFAULT_DOMAIN_REPOS["web"][0], args.web_weight),
        "science": (DEFAULT_DOMAIN_REPOS["science"][0], args.science_weight),
    }
    pools = discover_domain_pools(domain_spec, tier_filter=args.tier_filter)
    for pool in pools:
        print(
            f"  Domain [{pool.name:7s}] weight={pool.weight:.2f} | "
            f"train_shards={len(pool.train_shards):3d} | eval_shards={len(pool.eval_shards):2d} | {pool.repo_id}"
        )

    loop_plan_fn: Any = (
        jepa_head.compute_loop_plan_delta
        if (args.jepa_plan_bridge and jepa_head is not None and jepa_head.plan_proj is not None)
        else None
    )

    eval_data = build_eval_batches(
        pools, tokenizer, seq_len=args.seq_len, cache_dir=args.work_dir / "hf_cache"
    )
    primer_eval_data: dict[str, tuple[np.ndarray, float]] | None = None
    use_primer_taper = (
        args.dataset == "osailabs" or (args.dataset == "primer" and bool(args.replay_primer_repo))
    ) and (args.primer_ratio_start > 0.0 or args.primer_ratio_end > 0.0)
    if args.dataset in ("tinystories", "primer") or args.eval_primer or use_primer_taper:
        dev_ds = "tinystories" if args.dataset == "tinystories" else "primer"
        primer_eval_data = build_dev_eval_batch(
            dataset=dev_ds,
            tokenizer=tokenizer,
            seq_len=args.seq_len,
            primer_dir=args.primer_dir,
            primer_repo=args.primer_repo,
            cache_dir=args.work_dir / "hf_cache",
        )
        if args.replay_primer_repo and args.replay_primer_repo != args.primer_repo:
            rep_ev = build_dev_eval_batch(
                dataset="primer",
                tokenizer=tokenizer,
                seq_len=args.seq_len,
                primer_dir=None,
                primer_repo=args.replay_primer_repo,
                cache_dir=args.work_dir / "hf_cache",
            )
            for rk, rv in rep_ev.items():
                primer_eval_data[f"replay_{rk}"] = rv
    print("\n--- Baseline Held-Out Evaluation (R=2, R=3, R=4) ---")
    base_r2 = evaluate_domains(model, eval_data, device=device, n_loops=2, loop_plan_fn=loop_plan_fn)
    base_r3 = evaluate_domains(model, eval_data, device=device, n_loops=3, loop_plan_fn=loop_plan_fn)
    base_r4 = evaluate_domains(model, eval_data, device=device, n_loops=4, loop_plan_fn=loop_plan_fn)
    print("  Baseline R=2:", json.dumps(base_r2))
    print("  Baseline R=3:", json.dumps(base_r3))
    print("  Baseline R=4:", json.dumps(base_r4))
    if primer_eval_data is not None:
        base_dev = evaluate_domains(model, primer_eval_data, device=device, n_loops=3, loop_plan_fn=loop_plan_fn)
        print("  Baseline Dev-Corpus R=3:", json.dumps(base_dev))

    reasoning_suite = (
        build_reasoning_probe_suite(tokenizer, per_family=32, seed=2026)
        if args.eval_reasoning
        else None
    )
    if reasoning_suite is not None:
        for r_pr in (2, 3, 4):
            pr_res = evaluate_reasoning_probes(
                model, reasoning_suite, device=device, n_loops=r_pr, loop_plan_fn=loop_plan_fn
            )
            print(f"  Baseline Reasoning R={r_pr}:", json.dumps(pr_res))

    if args.eval_only:
        return 0

    # 3. Setup streaming loader, optimizer & training loop
    toks_per_step = args.batch_size * args.seq_len * args.grad_accum
    total_steps = max(1, math.ceil(args.target_tokens / toks_per_step))
    loop_choices = tuple(int(x) for x in args.loop_choices.split(","))
    loop_probs = tuple(float(x) for x in args.loop_probs.split(","))

    primer_loader: StreamingParquetTokenLoader | None = None
    loader: StreamingHFMixLoader | StreamingParquetTokenLoader
    if args.dataset in ("tinystories", "primer"):
        loader = StreamingParquetTokenLoader(
            dataset=args.dataset,
            tokenizer=tokenizer,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            seed=args.seed,
            tok_threads=args.tok_threads,
            pack_docs=args.pack_docs,
            mask_eod_cross_doc=args.mask_eod_cross_doc,
            primer_dir=args.primer_dir,
            primer_repo=args.primer_repo,
            curriculum_tiers=args.curriculum_tiers,
            total_batches_hint=total_steps * args.grad_accum,
            cache_dir=args.work_dir / "hf_cache",
        )
        if use_primer_taper and args.replay_primer_repo:
            primer_loader = StreamingParquetTokenLoader(
                dataset="primer",
                tokenizer=tokenizer,
                seq_len=args.seq_len,
                batch_size=args.batch_size,
                seed=args.seed + 1337,
                tok_threads=args.tok_threads,
                pack_docs=args.pack_docs,
                mask_eod_cross_doc=args.mask_eod_cross_doc,
                primer_dir=None,
                primer_repo=args.replay_primer_repo,
                curriculum_tiers=False,
                cache_dir=args.work_dir / "hf_cache",
            )
    else:
        loader = StreamingHFMixLoader(
            pools,
            tokenizer,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            seed=args.seed,
            tok_threads=args.tok_threads,
            pack_docs=args.pack_docs,
            iclm_pack=args.iclm_pack,
            iclm_mix_prob=args.iclm_mix_prob,
            mask_eod_cross_doc=args.mask_eod_cross_doc,
            min_cursors_per_domain=args.min_shard_cursors,
            sluice_top_frac=args.sluice_top_frac,
            sluice_exclude_incompressible=args.sluice_exclude_incompressible,
            cache_dir=args.work_dir / "hf_cache",
        )
        if use_primer_taper:
            primer_loader = StreamingParquetTokenLoader(
                dataset="primer",
                tokenizer=tokenizer,
                seq_len=args.seq_len,
                batch_size=args.batch_size,
                seed=args.seed + 1337,
                tok_threads=args.tok_threads,
                pack_docs=args.pack_docs,
                mask_eod_cross_doc=args.mask_eod_cross_doc,
                primer_dir=args.primer_dir,
                primer_repo=args.primer_repo,
                curriculum_tiers=False,
                cache_dir=args.work_dir / "hf_cache",
            )
    optimizer = BatchedMuonAdamW(
        model,
        lr_muon=args.lr_muon,
        lr_adamw=args.lr_adamw,
        weight_decay=args.weight_decay,
        gate_mult=args.gate_lr_mult,
        engram_lr_mult=args.engram_lr_mult,
        router_lr_mult=args.router_lr_mult,
        ortho_mode=args.ortho_mode,
        cautious_wd=args.cautious_wd,
        use_normuon=args.normuon,
        normuon_beta2=args.normuon_beta2,
        composite_muon=args.composite_muon,
        muon_routers=args.muon_routers,
        opt_mode=args.opt_mode,
        soap_precond_every=args.soap_precond_every,
        soap_beta2=args.soap_beta2,
    )

    run_out_dir = args.work_dir / "runs" / args.run_tag
    run_out_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_out_dir / "train_metrics.jsonl"

    def save_and_maybe_push(step_i: int, new_toks: int, val_r2: dict[str, Any], suffix: str = "") -> None:
        mean_loss = float(val_r2.get("mean", {}).get("loss", 0.0))
        if not math.isfinite(mean_loss):
            raise RuntimeError(f"Refusing to save/push non-finite eval loss ({mean_loss}) at step={step_i}")
        for nm, p in model.named_parameters():
            if not torch.isfinite(p).all():
                raise RuntimeError(f"Refusing to save/push checkpoint: non-finite weight {nm!r} at step={step_i}")
        tag = f"{args.run_tag}{suffix}"
        ckpt_out = run_out_dir / "ckpt_latest"
        model.save_safetensors_dir(
            ckpt_out,
            tag=tag,
            stage="continued_pretrain",
            tokens_seen=seed_tokens + new_toks,
            step=seed_step + step_i,
            notes=f"CPT from {args.seed_tag} (+{new_toks:,} tokens on OSAILABS curated corpus, use_jepa={args.use_jepa}).",
            extra={
                "parent_tag": args.seed_tag,
                "cpt_steps": step_i,
                "cpt_tokens": new_toks,
                "val_r2": val_r2,
                "domain_mix_pct": loader.domain_mix_summary(),
            },
        )
        if jepa_head is not None:
            jepa_head.save_safetensors(ckpt_out)
        if mtp_head is not None:
            mtp_head.save_safetensors(ckpt_out)
        if vision_bridge is not None:
            vision_bridge.save_safetensors(ckpt_out)
        if not args.no_hf_push:
            oid = upload_checkpoint_tag(
                ckpt_out,
                tag=tag,
                repo_id=args.hf_ckpt_repo,
                commit_message=(
                    f"Private CPT checkpoint {tag}: +{new_toks/1e6:.1f}M tok "
                    f"(val_r2_loss={val_r2.get('mean', {}).get('loss', 0.0):.4f})"
                ),
            )
            print(f"  >>> Pushed private HF checkpoint {args.hf_ckpt_repo}/checkpoints/{tag} @ {oid[:10]}")

    jepa_every = max(1, int(args.jepa_every))
    jepa_batch_frac = max(0.05, min(1.0, float(args.jepa_batch_frac)))

    print(
        f"\nStarting CPT [{args.run_tag}] from [{args.seed_tag}]: "
        f"target={args.target_tokens:,} tok ({total_steps:,} steps @ {toks_per_step:,} tok/step), "
        f"loops={loop_choices}/{loop_probs}, use_jepa={args.use_jepa} "
        f"(every={jepa_every}, batch_frac={jepa_batch_frac:.2f})"
    )

    model.train()
    if jepa_head is not None:
        jepa_head.train()
    if mtp_head is not None:
        mtp_head.train()

    use_bf16 = device.type == "cuda"
    eod_id = tokenizer.eod_id
    early_b = max(1, round(args.batch_size * max(0.05, min(1.0, float(args.loop_sup_batch_frac)))))
    mtp_b = max(1, round(args.batch_size * max(0.05, min(1.0, float(args.mtp_batch_frac)))))
    loop_sup_ce_w = float(args.loop_sup_ce_weight)
    loop_sup_kd_w = float(args.loop_sup_kd_weight)
    loop_sup_min_r = int(args.loop_sup_min_loops)
    sel_min_nll = float(args.select_min_nll)
    sel_max_nll = float(args.select_max_nll)
    sel_easy_keep = float(args.select_easy_keep)
    ncm_loss_w = float(args.ncm_loss_weight) if model.has_ncm_attn else 0.0
    loop_bptt_depth = max(0, int(args.loop_bptt_depth))
    hg_stride = int(model.cfg.core_hourglass_stride)
    hg_eod_id: int | None = eod_id if (hg_stride > 1 and args.doc_mask) else None

    def _run_trunk_and_ce(
        xb: torch.Tensor, yb: torch.Tensor, cur_r: int, bmask: Any = None, cbmask: Any = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            w_lm = model._lm_head_weight()
            ncm_aux: torch.Tensor | None = None
            if args.loop_supervise and cur_r >= loop_sup_min_r:
                h_vocab, trunk_partial, early_h_vocab = model.run_trunk(
                    xb,
                    n_loops=cur_r,
                    block_mask=bmask,
                    core_block_mask=cbmask,
                    eod_id=hg_eod_id,
                    loop_bptt_depth=loop_bptt_depth,
                    loop_plan_fn=loop_plan_fn,
                    return_early_vocab=True,
                    early_batch_size=early_b,
                    early_min_loops=loop_sup_min_r,
                )
            elif ncm_loss_w > 0.0:
                h_vocab, trunk_partial, ncm_aux = model.run_trunk(
                    xb,
                    n_loops=cur_r,
                    block_mask=bmask,
                    core_block_mask=cbmask,
                    eod_id=hg_eod_id,
                    loop_bptt_depth=loop_bptt_depth,
                    loop_plan_fn=loop_plan_fn,
                    return_attn_aux=True,
                )
                early_h_vocab = None
            else:
                h_vocab, trunk_partial = model.run_trunk(
                    xb,
                    n_loops=cur_r,
                    block_mask=bmask,
                    core_block_mask=cbmask,
                    eod_id=hg_eod_id,
                    loop_bptt_depth=loop_bptt_depth,
                    loop_plan_fn=loop_plan_fn,
                )
                early_h_vocab = None
            ce_loss = chunked_linear_ce(
                h_vocab,
                w_lm,
                yb,
                use_fp8=args.fp8_lm_head,
                select_min_nll=sel_min_nll,
                select_max_nll=sel_max_nll,
                select_easy_keep=sel_easy_keep,
            )
            total_l = ce_loss
            aux_l = torch.zeros((), device=xb.device, dtype=torch.float32)
            if ncm_aux is not None:
                total_l = total_l + ncm_loss_w * ncm_aux
                aux_l = aux_l + (ncm_loss_w * ncm_aux).detach().float()
            if early_h_vocab is not None:
                if loop_sup_ce_w > 0.0:
                    ce_early = chunked_linear_ce(
                        early_h_vocab, w_lm, yb[:early_b], use_fp8=args.fp8_lm_head
                    )
                    total_l = total_l + loop_sup_ce_w * ce_early
                    aux_l = aux_l + (loop_sup_ce_w * ce_early).detach().float()
                if loop_sup_kd_w > 0.0:
                    hf_det = h_vocab[:early_b].detach().float()
                    he_f = early_h_vocab.float()
                    kd_l = F.smooth_l1_loss(he_f, hf_det) + (
                        1.0 - F.cosine_similarity(he_f, hf_det, dim=-1).mean()
                    )
                    total_l = total_l + loop_sup_kd_w * kd_l
                    aux_l = aux_l + (loop_sup_kd_w * kd_l).detach().float()
            if mtp_head is not None:
                tp_m = trunk_partial[:mtp_b] if mtp_b < trunk_partial.size(0) else trunk_partial
                yb_m = yb[:mtp_b] if mtp_b < yb.size(0) else yb
                mtp_l = mtp_head.compute_loss(
                    model,
                    tp_m,
                    yb_m,
                    eod_id=eod_id,
                    use_fp8_lm_head=args.fp8_lm_head,
                )
                total_l = total_l + mtp_l
                aux_l = aux_l + mtp_l.detach().float()
            return total_l, ce_loss.detach().float(), aux_l, trunk_partial

    # Compile trunk + FlexAttention + Cut CE + deep-loop / MTP heads while keeping Multi-Span
    # EMA-JEPA loss and chunked Ouro weighted-exit CE eager (zero graph breaks, full Blackwell speed).
    if args.compile and device.type == "cuda":
        torch._dynamo.config.cache_size_limit = 64
    trunk_ce_fn: Any = (
        torch.compile(_run_trunk_and_ce, mode=args.compile_mode, dynamic=False)
        if (args.compile and device.type == "cuda")
        else _run_trunk_and_ce
    )

    ouro_min_r = max(1, int(args.ouro_min_loop))
    ouro_beta = float(args.ouro_entropy_beta)
    ouro_bal_w = float(args.ouro_balance_weight)
    use_ouro_train = bool(args.attach_ouro_exit and model.ouro_exit_gate is not None)

    def _run_trunk_ouro(
        xb: torch.Tensor, cur_r: int, bmask: Any = None, cbmask: Any = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            _, trunk_partial, loop_vocabs, exit_logits = model.run_trunk(
                xb,
                n_loops=cur_r,
                block_mask=bmask,
                core_block_mask=cbmask,
                eod_id=hg_eod_id,
                loop_bptt_depth=loop_bptt_depth,
                loop_plan_fn=loop_plan_fn,
                return_loop_vocabs=True,
                loop_vocab_min_r=ouro_min_r,
            )
            return trunk_partial, loop_vocabs, exit_logits

    trunk_ouro_fn: Any = (
        torch.compile(_run_trunk_ouro, mode=args.compile_mode)
        if (use_ouro_train and args.compile and device.type == "cuda")
        else _run_trunk_ouro
    )

    def _run_train_microbatch(
        xb: torch.Tensor,
        yb: torch.Tensor,
        cur_r: int,
        bmask: Any = None,
        cbmask: Any = None,
        *,
        run_jepa: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if use_ouro_train and cur_r >= ouro_min_r + 1:
            trunk_partial, loop_vocabs, exit_logits = trunk_ouro_fn(xb, cur_r, bmask, cbmask)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                w_lm = model._lm_head_weight()
                q = F.softmax(exit_logits.float(), dim=0)  # [K, B, T]
                n_cands = q.size(0)
                ouro_ce = torch.zeros((), device=xb.device, dtype=torch.float32)
                for k_i in range(n_cands):
                    l_k, _ = chunked_weighted_linear_ce(
                        loop_vocabs[k_i], w_lm, yb, q[k_i], ignore_index=-100
                    )
                    ouro_ce = ouro_ce + l_k
                valid_f = (yb != -100).float()
                v_sum = valid_f.sum().clamp_min(1.0)
                h_tok = -(q * q.clamp_min(1e-8).log()).sum(dim=0)
                h_mean = (h_tok * valid_f).sum() / v_sum
                q_bar = (q * valid_f.unsqueeze(0)).sum(dim=(1, 2)) / v_sum
                bal_kl = (q_bar * (q_bar.clamp_min(1e-8).log() + math.log(float(n_cands)))).sum()
                reg_l = -ouro_beta * h_mean + ouro_bal_w * bal_kl
                total_l = ouro_ce + reg_l
                ce_det = ouro_ce.detach().float()
                aux_l = reg_l.detach().float()
        else:
            total_l, ce_det, aux_l, trunk_partial = trunk_ce_fn(xb, yb, cur_r, bmask, cbmask)
        if jepa_head is not None and run_jepa:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                if jepa_batch_frac < 1.0 and xb.size(0) > 1:
                    b_j = max(1, round(xb.size(0) * jepa_batch_frac))
                    xb_j, yb_j, tp_j = xb[:b_j], yb[:b_j], trunk_partial[:b_j]
                else:
                    xb_j, yb_j, tp_j = xb, yb, trunk_partial
                j_loss, _ = jepa_head.compute_jepa_losses(
                    model,
                    xb_j,
                    yb_j,
                    tp_j,
                    use_fp8_lm_head=args.fp8_lm_head,
                    return_stats=False,
                )
                total_l = total_l + j_loss
                aux_l = aux_l + j_loss.detach().float()
        return total_l, ce_det, aux_l

    t_start = time.perf_counter()
    new_tokens = 0
    ce_ema = 0.0
    jepa_ema = 0.0
    last_val_r2 = base_r2
    best_val_r2_loss = float(base_r2.get("mean", {}).get("loss", float("inf")))
    nonfinite_streak = 0
    total_nonfinite = 0

    swa_start_step = max(1, math.floor(total_steps * (1.0 - max(0.01, min(1.0, args.eigen_swa_frac)))))
    eigen_swa: EigenSWATracker | None = (
        EigenSWATracker(
            start_step=swa_start_step,
            mode="swa",
            gram_start_step=swa_start_step,
            gram_every=args.eigen_swa_gram_every,
        )
        if args.use_eigen_swa
        else None
    )
    if eigen_swa is not None:
        print(
            f"  Eigen-SWA + RMS-{round(args.eigen_swa_rms_strength * 100)} enabled: "
            f"window=[{swa_start_step}, {total_steps}], gram_every={args.eigen_swa_gram_every}"
        )

    min_lr_ratio = (
        float(args.min_lr_ratio)
        if args.min_lr_ratio >= 0.0
        else (0.02 if args.lr_schedule == "wsd" else 0.1)
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    primer_credit = 0.0
    t_win = time.perf_counter()
    tok_win = 0
    try:
        for step_i in range(1, total_steps + 1):
            if args.lr_schedule == "wsd":
                lr_scale = wsd_warmup_scale(
                    step_i - 1,
                    total_steps,
                    args.warmup_steps,
                    decay_frac=args.wsd_decay_frac,
                    min_ratio=min_lr_ratio,
                )
            else:
                lr_scale = cosine_warmup_scale(
                    step_i - 1, total_steps, args.warmup_steps, min_ratio=min_lr_ratio
                )
            optimizer.set_lr_scale(lr_scale)
            run_jepa_step = (jepa_head is not None) and (
                ((step_i - 1) % jepa_every == 0) or (step_i == total_steps)
            )
            if jepa_opt is not None and run_jepa_step:
                for pg in jepa_opt.param_groups:
                    pg["lr"] = float(pg.get("base_lr", args.lr_jepa)) * lr_scale
            if plan_opt is not None:
                for pg in plan_opt.param_groups:
                    pg["lr"] = float(pg.get("base_lr", args.lr_plan)) * lr_scale
            if mtp_opt is not None:
                for pg in mtp_opt.param_groups:
                    pg["lr"] = args.lr_adamw * lr_scale

            optimizer.zero_grad(set_to_none=True)
            if jepa_opt is not None and run_jepa_step:
                jepa_opt.zero_grad(set_to_none=True)
            if plan_opt is not None:
                plan_opt.zero_grad(set_to_none=True)
            if mtp_opt is not None:
                mtp_opt.zero_grad(set_to_none=True)

            cur_r = sample_loop_count(rng, loop_choices, loop_probs)
            need_log = (step_i % args.log_every == 0) or (step_i == 1)
            step_ce_t = torch.zeros((), device=device, dtype=torch.float32)
            step_jepa_t = torch.zeros((), device=device, dtype=torch.float32)

            p_taper = (
                _primer_taper_ratio(step_i - 1, total_steps, args.primer_ratio_start, args.primer_ratio_end)
                if use_primer_taper
                else 0.0
            )
            for _ in range(args.grad_accum):
                take_primer = False
                if use_primer_taper and primer_loader is not None:
                    primer_credit += p_taper
                    if primer_credit >= 1.0:
                        primer_credit -= 1.0
                        take_primer = True
                if take_primer and primer_loader is not None:
                    xb, yb = primer_loader.next_batch(device)
                else:
                    xb, yb = loader.next_batch(device)
                bmask = build_doc_block_mask(xb, eod_id) if args.doc_mask else None
                cbmask = (
                    build_coarse_doc_block_mask(xb, eod_id, hg_stride)
                    if (args.doc_mask and hg_stride > 1)
                    else None
                )
                total_loss, ce_val, j_val = _run_train_microbatch(
                    xb, yb, cur_r, bmask, cbmask, run_jepa=run_jepa_step
                )
                step_ce_t = step_ce_t + ce_val / float(args.grad_accum)
                if run_jepa_step or mtp_head is not None or args.loop_supervise or use_ouro_train:
                    step_jepa_t = step_jepa_t + j_val / float(args.grad_accum)
                (total_loss / args.grad_accum).backward()
                new_tokens += int(yb.numel())

            gn_model = nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            gn_jepa = (
                nn.utils.clip_grad_norm_(jepa_head.non_plan_bridge_parameters(), args.grad_clip)
                if (run_jepa_step and jepa_head is not None and jepa_opt is not None)
                else None
            )
            gn_plan = (
                nn.utils.clip_grad_norm_(
                    [p for _, p in jepa_head.plan_bridge_named_parameters()], args.grad_clip
                )
                if (plan_opt is not None and jepa_head is not None)
                else None
            )
            gn_mtp = (
                nn.utils.clip_grad_norm_(mtp_head.parameters(), args.grad_clip)
                if (mtp_head is not None and mtp_opt is not None)
                else None
            )

            do_finite_check = (
                args.finite_check_every <= 1
                or step_i <= 5
                or need_log
                or (step_i % int(args.finite_check_every) == 0)
            )
            if do_finite_check:
                step_finite = torch.isfinite(step_ce_t) & torch.isfinite(step_jepa_t) & torch.isfinite(gn_model)
                if gn_jepa is not None:
                    step_finite = step_finite & torch.isfinite(gn_jepa)
                if gn_plan is not None:
                    step_finite = step_finite & torch.isfinite(gn_plan)
                if gn_mtp is not None:
                    step_finite = step_finite & torch.isfinite(gn_mtp)

                if not bool(step_finite.item()):
                    nonfinite_streak += 1
                    total_nonfinite += 1
                    print(
                        f"  [WARN non-finite step={step_i} R={cur_r} streak={nonfinite_streak}] "
                        f"ce={float(step_ce_t.item())} jepa={float(step_jepa_t.item())} "
                        f"gn_model={float(gn_model.item())} "
                        f"gn_jepa={float(gn_jepa.item()) if gn_jepa is not None else 0.0} "
                        f"gn_plan={float(gn_plan.item()) if gn_plan is not None else 0.0} "
                        f"gn_mtp={float(gn_mtp.item()) if gn_mtp is not None else 0.0} -> skipping step",
                        flush=True,
                    )
                    optimizer.zero_grad(set_to_none=True)
                    if jepa_opt is not None and run_jepa_step:
                        jepa_opt.zero_grad(set_to_none=True)
                    if plan_opt is not None:
                        plan_opt.zero_grad(set_to_none=True)
                    if mtp_opt is not None:
                        mtp_opt.zero_grad(set_to_none=True)
                    if nonfinite_streak >= 3 or total_nonfinite >= 10:
                        raise RuntimeError(
                            f"Aborting CPT [{args.run_tag}] at step={step_i}: "
                            f"nonfinite_streak={nonfinite_streak}, total_nonfinite={total_nonfinite}"
                        )
                    continue
                nonfinite_streak = 0

            if eigen_swa is not None:
                eigen_swa.update_grams(model, optimizer, step=step_i)

            optimizer.step()
            model.update_moe_load_balance_(gamma=args.moe_lb_gamma)

            if (
                args.teleport_every > 0
                and step_i % args.teleport_every == 0
                and step_i < total_steps
                and (eigen_swa is None or step_i < swa_start_step)
            ):
                tp_stats = teleport_quat_gp_(model, optimizer, alpha=args.teleport_alpha)
                if need_log:
                    print(
                        f"  [TELEPORT step={step_i}] hubs={int(tp_stats['n_hubs'])} "
                        f"experts={int(tp_stats['n_experts'])} mean_abs_log_c={tp_stats['mean_abs_log_c']:.4f}",
                        flush=True,
                    )

            if eigen_swa is not None:
                eigen_swa.update_weights(model, step=step_i)

            if plan_opt is not None:
                plan_opt.step()
            if run_jepa_step and jepa_head is not None and jepa_opt is not None:
                jepa_opt.step()
                jepa_head.ema_update_()
            if mtp_head is not None and mtp_opt is not None:
                mtp_opt.step()

            if need_log:
                step_ce = float(step_ce_t.item())
                ce_ema = step_ce if step_i == 1 else (0.95 * ce_ema + 0.05 * step_ce)
                if run_jepa_step or mtp_head is not None or args.loop_supervise or use_ouro_train:
                    step_jepa = float(step_jepa_t.item())
                    jepa_ema = step_jepa if (step_i == 1 or jepa_ema == 0.0) else (0.95 * jepa_ema + 0.05 * step_jepa)
                now_t = time.perf_counter()
                elapsed = max(1e-3, now_t - t_start)
                tps = new_tokens / elapsed
                win_dt = max(1e-3, now_t - t_win)
                win_tps = (new_tokens - tok_win) / win_dt
                t_win = now_t
                tok_win = new_tokens
                moe_s = model.moe_balance_summary()
                rec = {
                    "step": step_i,
                    "new_tokens": new_tokens,
                    "total_tokens": seed_tokens + new_tokens,
                    "elapsed_sec": round(elapsed, 2),
                    "r": cur_r,
                    "ce": round(step_ce, 4),
                    "ce_ema": round(ce_ema, 4),
                    "jepa_ema": round(jepa_ema, 4),
                    "lr_scale": round(lr_scale, 4),
                    "tok_per_s": round(tps, 1),
                    "win_tok_per_s": round(win_tps, 1),
                    "moe": moe_s,
                }
                with log_path.open("a", encoding="utf-8") as lf:
                    lf.write(json.dumps(rec) + "\n")
                print(
                    f"  step={step_i:6d}/{total_steps} | +{new_tokens/1e6:7.2f}M tok | "
                    f"R={cur_r} | ce={ce_ema:.4f} | aux={jepa_ema:.4f} | "
                    f"step={win_tps/1e3:5.1f}k (avg={tps/1e3:5.1f}k) tok/s | moe={moe_s} | {elapsed/60:.1f}m",
                    flush=True,
                )

            if args.eval_every > 0 and (step_i % args.eval_every == 0 or step_i == total_steps):
                eval_elapsed = max(1e-3, time.perf_counter() - t_start)
                val_r2 = evaluate_domains(model, eval_data, device=device, n_loops=2, loop_plan_fn=loop_plan_fn)
                val_r3 = evaluate_domains(model, eval_data, device=device, n_loops=3, loop_plan_fn=loop_plan_fn)
                val_r4 = (
                    evaluate_domains(model, eval_data, device=device, n_loops=4, loop_plan_fn=loop_plan_fn)
                    if step_i == total_steps
                    else None
                )
                last_val_r2 = val_r2
                cur_val_loss = float(val_r2.get("mean", {}).get("loss", float("inf")))
                if cur_val_loss < best_val_r2_loss:
                    best_val_r2_loss = cur_val_loss
                peak_gb = (
                    round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
                    if device.type == "cuda"
                    else 0.0
                )
                r4_str = f" | R4={val_r4.get('mean')}" if val_r4 is not None else ""
                dev_ev = (
                    evaluate_domains(model, primer_eval_data, device=device, n_loops=3, loop_plan_fn=loop_plan_fn)
                    if primer_eval_data is not None
                    else None
                )
                dev_str = f" | dev_R3={dev_ev.get('mean')}" if dev_ev is not None else ""
                print(
                    f"  [EVAL step={step_i} t={eval_elapsed:.1f}s peak={peak_gb:.2f}GB] "
                    f"R2={val_r2.get('mean')} | R3={val_r3.get('mean')}{r4_str}{dev_str} | "
                    f"domains_R2={ {k: v['loss'] for k, v in val_r2.items() if k != 'mean'} } | "
                    f"bpb_R3={ {k: v['bpb'] for k, v in val_r3.items() if k != 'mean'} }",
                    flush=True,
                )
                eval_rec: dict[str, Any] = {
                    "eval_step": step_i,
                    "new_tokens": new_tokens,
                    "elapsed_sec": round(eval_elapsed, 2),
                    "peak_vram_gb": peak_gb,
                    "val_r2": val_r2,
                    "val_r3": val_r3,
                }
                if val_r4 is not None:
                    eval_rec["val_r4"] = val_r4
                if dev_ev is not None:
                    eval_rec["dev_r3"] = dev_ev
                with log_path.open("a", encoding="utf-8") as lf:
                    lf.write(json.dumps(eval_rec) + "\n")
                if (
                    args.max_val_regression > 0.0
                    and math.isfinite(best_val_r2_loss)
                    and cur_val_loss > best_val_r2_loss + float(args.max_val_regression)
                ):
                    raise RuntimeError(
                        f"Aborting CPT [{args.run_tag}] at step={step_i}: held-out R2 eval loss "
                        f"{cur_val_loss:.4f} regressed > +{args.max_val_regression:.2f} above best "
                        f"{best_val_r2_loss:.4f} (divergence guard triggered; refusing to burn GPU credits)"
                    )

            if args.hf_push_every > 0 and step_i % args.hf_push_every == 0 and step_i < total_steps:
                cur_push_loss = float(last_val_r2.get("mean", {}).get("loss", float("inf")))
                if cur_push_loss <= best_val_r2_loss + 0.05:
                    save_and_maybe_push(step_i, new_tokens, last_val_r2)
                else:
                    print(
                        f"  [SKIP HF PUSH step={step_i}] eval loss {cur_push_loss:.4f} > best {best_val_r2_loss:.4f} + 0.05",
                        flush=True,
                    )

        if eigen_swa is not None and eigen_swa.weight_count > 0:
            swa_stats = eigen_swa.apply_(
                model,
                optimizer,
                rms_strength=args.eigen_swa_rms_strength,
            )
            val_r2_swa = evaluate_domains(model, eval_data, device=device, n_loops=2, loop_plan_fn=loop_plan_fn)
            val_r3_swa = evaluate_domains(model, eval_data, device=device, n_loops=3, loop_plan_fn=loop_plan_fn)
            val_r4_swa = evaluate_domains(model, eval_data, device=device, n_loops=4, loop_plan_fn=loop_plan_fn)
            dev_r3_swa = (
                evaluate_domains(model, primer_eval_data, device=device, n_loops=3, loop_plan_fn=loop_plan_fn)
                if primer_eval_data is not None
                else None
            )
            val_ouro_swa = (
                evaluate_ouro_adaptive(
                    model,
                    eval_data,
                    device=device,
                    max_loops=4,
                    min_loop=ouro_min_r,
                    loop_plan_fn=loop_plan_fn,
                )
                if model.ouro_exit_gate is not None
                else None
            )
            reasoning_swa: dict[str, Any] | None = None
            if reasoning_suite is not None:
                reasoning_swa = {
                    f"R{r_pr}": evaluate_reasoning_probes(
                        model, reasoning_suite, device=device, n_loops=r_pr, loop_plan_fn=loop_plan_fn
                    )
                    for r_pr in (2, 3, 4)
                }
            last_val_r2 = val_r2_swa
            final_elapsed = max(1e-3, time.perf_counter() - t_start)
            peak_gb = (
                round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
                if device.type == "cuda"
                else 0.0
            )
            ouro_str = f" | OURO={val_ouro_swa.get('mean')}" if val_ouro_swa is not None else ""
            dev_swa_str = f" | dev_R3={dev_r3_swa.get('mean')}" if dev_r3_swa is not None else ""
            reas_str = (
                " | REAS="
                + "/".join(f"{k}:{v['mean']['acc']:.1f}%" for k, v in reasoning_swa.items())
                if reasoning_swa is not None
                else ""
            )
            print(
                f"  [EIGEN-SWA APPLIED t={final_elapsed:.1f}s peak={peak_gb:.2f}GB] stats={swa_stats} | "
                f"R2={val_r2_swa.get('mean')} | R3={val_r3_swa.get('mean')} | R4={val_r4_swa.get('mean')}"
                f"{dev_swa_str}{ouro_str}{reas_str}",
                flush=True,
            )
            swa_rec: dict[str, Any] = {
                "eigen_swa": swa_stats,
                "elapsed_sec": round(final_elapsed, 2),
                "peak_vram_gb": peak_gb,
                "val_r2_swa": val_r2_swa,
                "val_r3_swa": val_r3_swa,
                "val_r4_swa": val_r4_swa,
            }
            if dev_r3_swa is not None:
                swa_rec["dev_r3_swa"] = dev_r3_swa
            if val_ouro_swa is not None:
                swa_rec["val_ouro_swa"] = val_ouro_swa
            if reasoning_swa is not None:
                swa_rec["reasoning_swa"] = reasoning_swa
            with log_path.open("a", encoding="utf-8") as lf:
                lf.write(json.dumps(swa_rec) + "\n")

        if reasoning_suite is not None and (eigen_swa is None or eigen_swa.weight_count == 0):
            fin_reas = {
                f"R{r_pr}": evaluate_reasoning_probes(
                    model, reasoning_suite, device=device, n_loops=r_pr, loop_plan_fn=loop_plan_fn
                )
                for r_pr in (2, 3, 4)
            }
            print(
                "  [FINAL REASONING 160-prompt] "
                + " | ".join(f"{k}={v['mean']['acc']:.2f}%" for k, v in fin_reas.items())
                + f" | R3_detail={fin_reas['R3']}",
                flush=True,
            )
            with log_path.open("a", encoding="utf-8") as lf:
                lf.write(json.dumps({"final_reasoning": fin_reas}) + "\n")

        if args.sample_generations:
            for temp in (0.0, 0.7):
                samps = sample_seed_generations(
                    model, tokenizer, device=device, n_loops=3, max_new_tokens=64, temperature=temp, loop_plan_fn=loop_plan_fn
                )
                for sk, sv in samps.items():
                    print(f"  [SAMPLE t={temp:.1f} {sk:7s}] {sv}", flush=True)

        save_and_maybe_push(total_steps, new_tokens, last_val_r2)
    finally:
        loader.close()
        if primer_loader is not None:
            primer_loader.close()

    print(f"DONE CPT [{args.run_tag}]: +{new_tokens:,} tokens (total={seed_tokens + new_tokens:,})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
