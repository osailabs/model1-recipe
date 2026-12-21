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

from experiments.seed_v0_cpt.geometry import EigenSWATracker, teleport_quat_gp_
from experiments.seed_v0_cpt.hf_sync import (
    DEFAULT_PRIVATE_CKPT_REPO,
    download_seed_bundle,
    upload_checkpoint_tag,
)
from experiments.seed_v0_cpt.jepa import MultiSpanJepaConfig, MultiSpanJepaHead
from experiments.seed_v0_cpt.kernels import build_doc_block_mask, chunked_linear_ce
from experiments.seed_v0_cpt.model import SeedV0Model
from experiments.seed_v0_cpt.mtp import (
    MTPConfig,
    MultiTokenPredictionHead,
    build_best_fit_packed_sequences,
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
        mask_eod_cross_doc: bool = False,
        min_cursors_per_domain: int = 4,
        cache_dir: str | Path = "/content/osai_cpt/hf_cache",
    ) -> None:
        self.pools = pools
        self.tokenizer = tokenizer
        self.seq_len = int(seq_len)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.tok_threads = int(tok_threads)
        self.pack_docs = bool(pack_docs)
        self.mask_eod_cross_doc = bool(mask_eod_cross_doc)
        self.min_cursors_per_domain = max(1, int(min_cursors_per_domain))
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._queue: queue.Queue[tuple[np.ndarray, np.ndarray]] = queue.Queue(
            maxsize=max(2, int(prefetch_batches))
        )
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

            class _SubCorpusCursor:
                def __init__(self, repo_id: str, shards: list[str], cache_dir: Path) -> None:
                    self.repo_id = repo_id
                    self.shards = list(shards)
                    rng.shuffle(self.shards)
                    self.cache_dir = cache_dir
                    self.shard_idx = 0
                    self._batch_iter: Any = None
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
                    self._batch_iter = pf.iter_batches(batch_size=1024, columns=[text_col])

                def take_docs(self, n_docs: int) -> list[str]:
                    while len(self._doc_buf) < n_docs:
                        if self._batch_iter is None:
                            self._open_next_shard()
                        try:
                            batch = next(self._batch_iter)
                        except StopIteration:
                            self._batch_iter = None
                            continue
                        col = [v for v in batch.column(0).to_pylist() if isinstance(v, str) and v]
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
                per_sub_docs = max(32, 192 // max(1, len(streams)))
                while len(ready) < min_seqs and not self._stop.is_set():
                    docs: list[str] = []
                    for _ in range(len(streams)):
                        s_i = domain_sub_idx[name] % len(streams)
                        domain_sub_idx[name] = s_i + 1
                        docs.extend(streams[s_i].take_docs(per_sub_docs))
                    rng.shuffle(docs)
                    encoded = self.tokenizer.encode_ordinary_batch(docs, num_threads=self.tok_threads)
                    if self.pack_docs:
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
                tx = torch.from_numpy(xb)
                ty = torch.from_numpy(yb)
                if device.type == "cuda":
                    tx = tx.pin_memory().to(device, non_blocking=True)
                    ty = ty.pin_memory().to(device, non_blocking=True)
                else:
                    tx = tx.to(device)
                    ty = ty.to(device)
                return tx, ty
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
def evaluate_domains(
    model: SeedV0Model,
    eval_data: dict[str, tuple[np.ndarray, float]],
    *,
    device: torch.device,
    n_loops: int = 2,
    batch_size: int = 32,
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
                _, loss = model(xb, targets=yb, return_logits=False, n_loops=n_loops)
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


def sample_loop_count(rng: random.Random, choices: tuple[int, ...], probs: tuple[float, ...]) -> int:
    return rng.choices(choices, weights=probs, k=1)[0]


def cosine_warmup_scale(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(1.0, max(0.0, prog))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))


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
    p.add_argument("--warmup-steps", type=int, default=300)
    p.add_argument("--grad-clip", type=float, default=1.0)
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
        "--attach-spin4-heads",
        type=int,
        default=0,
        help="Attach zero-shock non-abelian Spin(4) dynamic rotor heads to trailing N query heads (0 disables)",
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
    ckpt_dir = args.local_ckpt_root / "checkpoints" / args.seed_tag
    tok_dir = args.local_ckpt_root / "tokenizer"
    if not (ckpt_dir / "model.safetensors").exists() or not (tok_dir / "tokenizer_config.json").exists():
        print(f"Downloading private seed {args.hf_ckpt_repo} [{args.seed_tag}]...")
        ckpt_dir, tok_dir = download_seed_bundle(
            repo_id=args.hf_ckpt_repo, tag=args.seed_tag, local_dir=args.local_ckpt_root
        )

    tokenizer = Model1Tokenizer64K(tok_dir)
    print(f"Tokenizer loaded: vocab={tokenizer.vocab_size}, eod={tokenizer.eod_id}, backend={tokenizer.backend}")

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

    if args.grow_width > 0:
        ok_w = model.grow_width_(args.grow_width)
        print(
            f"Zero-shock grow_width_(+{args.grow_width}) -> ok={ok_w}, "
            f"n_rings={model.cfg.n_rings}, d_model={model.d_model}"
        )
    if args.graft_experts:
        n_gr = model.graft_experts_()
        print(f"Zero-shock graft_experts_() -> grafted {n_gr} experts to n_rings={model.cfg.n_rings}")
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

    if args.attach_attn_gate and model.cfg.attn_gate_mode == "none":
        n_ag = model.attach_attn_gate_(mode=args.attn_gate_mode)
        print(
            f"Attached zero-shock Qwen3 Gated Attention ({args.attn_gate_mode}) across {n_ag} head groups (0.0 Step-0 drift)"
        )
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

    jepa_head: MultiSpanJepaHead | None = None
    jepa_opt: torch.optim.Optimizer | None = None
    if args.use_jepa:
        if (ckpt_dir / "jepa_head.safetensors").exists():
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
        jepa_opt = torch.optim.AdamW(
            [p for p in jepa_head.parameters() if p.requires_grad],
            lr=args.lr_jepa,
            betas=(0.9, 0.95),
            weight_decay=args.weight_decay,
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

    eval_data = build_eval_batches(
        pools, tokenizer, seq_len=args.seq_len, cache_dir=args.work_dir / "hf_cache"
    )
    print("\n--- Baseline Held-Out Evaluation (R=2 and R=3) ---")
    base_r2 = evaluate_domains(model, eval_data, device=device, n_loops=2)
    base_r3 = evaluate_domains(model, eval_data, device=device, n_loops=3)
    print("  Baseline R=2:", json.dumps(base_r2))
    print("  Baseline R=3:", json.dumps(base_r3))

    if args.eval_only:
        return 0

    # 3. Setup streaming loader, optimizer & training loop
    toks_per_step = args.batch_size * args.seq_len * args.grad_accum
    total_steps = max(1, math.ceil(args.target_tokens / toks_per_step))
    loop_choices = tuple(int(x) for x in args.loop_choices.split(","))
    loop_probs = tuple(float(x) for x in args.loop_probs.split(","))

    loader = StreamingHFMixLoader(
        pools,
        tokenizer,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        seed=args.seed,
        tok_threads=args.tok_threads,
        pack_docs=args.pack_docs,
        mask_eod_cross_doc=args.mask_eod_cross_doc,
        min_cursors_per_domain=args.min_shard_cursors,
        cache_dir=args.work_dir / "hf_cache",
    )
    optimizer = BatchedMuonAdamW(
        model,
        lr_muon=args.lr_muon,
        lr_adamw=args.lr_adamw,
        weight_decay=args.weight_decay,
        gate_mult=args.gate_lr_mult,
        engram_lr_mult=args.engram_lr_mult,
        ortho_mode=args.ortho_mode,
        cautious_wd=args.cautious_wd,
        use_normuon=args.normuon,
        normuon_beta2=args.normuon_beta2,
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

    def _run_trunk_and_ce(
        xb: torch.Tensor, yb: torch.Tensor, cur_r: int, bmask: Any = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            h_vocab, trunk_partial = model.run_trunk(xb, n_loops=cur_r, block_mask=bmask)
            ce_loss = chunked_linear_ce(
                h_vocab, model._lm_head_weight(), yb, use_fp8=args.fp8_lm_head
            )
            return ce_loss, trunk_partial

    # Compile trunk + FlexAttention + Cut CE while keeping auxiliary heads (JEPA/MTP) eager
    # with their own fused Triton kernels (avoids Inductor sm_120 broadcast-reduction bugs and
    # runs >4x faster end-to-end on Blackwell).
    trunk_ce_fn: Any = (
        torch.compile(_run_trunk_and_ce, mode=args.compile_mode)
        if (args.compile and device.type == "cuda")
        else _run_trunk_and_ce
    )

    def _run_train_microbatch(
        xb: torch.Tensor,
        yb: torch.Tensor,
        cur_r: int,
        bmask: Any = None,
        *,
        run_jepa: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ce_loss, trunk_partial = trunk_ce_fn(xb, yb, cur_r, bmask)
        total_l = ce_loss
        aux_l = torch.zeros((), device=xb.device, dtype=torch.float32)
        if mtp_head is not None or (jepa_head is not None and run_jepa):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                if mtp_head is not None:
                    mtp_l = mtp_head.compute_loss(
                        model,
                        trunk_partial,
                        yb,
                        eod_id=eod_id,
                        use_fp8_lm_head=args.fp8_lm_head,
                    )
                    total_l = total_l + mtp_l
                    aux_l = aux_l + mtp_l.detach().float()
                if jepa_head is not None and run_jepa:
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
        return total_l, ce_loss.detach().float(), aux_l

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

    try:
        for step_i in range(1, total_steps + 1):
            lr_scale = cosine_warmup_scale(step_i - 1, total_steps, args.warmup_steps, min_ratio=0.1)
            optimizer.set_lr_scale(lr_scale)
            run_jepa_step = (jepa_head is not None) and (
                ((step_i - 1) % jepa_every == 0) or (step_i == total_steps)
            )
            if jepa_opt is not None and run_jepa_step:
                for pg in jepa_opt.param_groups:
                    pg["lr"] = args.lr_jepa * lr_scale
            if mtp_opt is not None:
                for pg in mtp_opt.param_groups:
                    pg["lr"] = args.lr_adamw * lr_scale

            optimizer.zero_grad(set_to_none=True)
            if jepa_opt is not None and run_jepa_step:
                jepa_opt.zero_grad(set_to_none=True)
            if mtp_opt is not None:
                mtp_opt.zero_grad(set_to_none=True)

            cur_r = sample_loop_count(rng, loop_choices, loop_probs)
            need_log = (step_i % args.log_every == 0) or (step_i == 1)
            step_ce_t = torch.zeros((), device=device, dtype=torch.float32)
            step_jepa_t = torch.zeros((), device=device, dtype=torch.float32)

            for _ in range(args.grad_accum):
                xb, yb = loader.next_batch(device)
                bmask = build_doc_block_mask(xb, eod_id) if args.doc_mask else None
                total_loss, ce_val, j_val = _run_train_microbatch(
                    xb, yb, cur_r, bmask, run_jepa=run_jepa_step
                )
                step_ce_t = step_ce_t + ce_val / float(args.grad_accum)
                if run_jepa_step or mtp_head is not None:
                    step_jepa_t = step_jepa_t + j_val / float(args.grad_accum)
                (total_loss / args.grad_accum).backward()
                new_tokens += int(yb.numel())

            gn_model = nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            gn_jepa = (
                nn.utils.clip_grad_norm_(jepa_head.parameters(), args.grad_clip)
                if (run_jepa_step and jepa_head is not None and jepa_opt is not None)
                else None
            )
            gn_mtp = (
                nn.utils.clip_grad_norm_(mtp_head.parameters(), args.grad_clip)
                if (mtp_head is not None and mtp_opt is not None)
                else None
            )

            step_finite = torch.isfinite(step_ce_t) & torch.isfinite(step_jepa_t) & torch.isfinite(gn_model)
            if gn_jepa is not None:
                step_finite = step_finite & torch.isfinite(gn_jepa)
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
                    f"gn_mtp={float(gn_mtp.item()) if gn_mtp is not None else 0.0} -> skipping step",
                    flush=True,
                )
                optimizer.zero_grad(set_to_none=True)
                if jepa_opt is not None and run_jepa_step:
                    jepa_opt.zero_grad(set_to_none=True)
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

            if run_jepa_step and jepa_head is not None and jepa_opt is not None:
                jepa_opt.step()
                jepa_head.ema_update_()
            if mtp_head is not None and mtp_opt is not None:
                mtp_opt.step()

            if need_log:
                step_ce = float(step_ce_t.item())
                ce_ema = step_ce if step_i == 1 else (0.95 * ce_ema + 0.05 * step_ce)
                if run_jepa_step or mtp_head is not None:
                    step_jepa = float(step_jepa_t.item())
                    jepa_ema = step_jepa if (step_i == 1 or jepa_ema == 0.0) else (0.95 * jepa_ema + 0.05 * step_jepa)
                elapsed = max(1e-3, time.perf_counter() - t_start)
                tps = new_tokens / elapsed
                moe_s = model.moe_balance_summary()
                rec = {
                    "step": step_i,
                    "new_tokens": new_tokens,
                    "total_tokens": seed_tokens + new_tokens,
                    "r": cur_r,
                    "ce": round(step_ce, 4),
                    "ce_ema": round(ce_ema, 4),
                    "jepa_ema": round(jepa_ema, 4),
                    "lr_scale": round(lr_scale, 4),
                    "tok_per_s": round(tps, 1),
                    "moe": moe_s,
                }
                with log_path.open("a", encoding="utf-8") as lf:
                    lf.write(json.dumps(rec) + "\n")
                print(
                    f"  step={step_i:6d}/{total_steps} | +{new_tokens/1e6:7.2f}M tok | "
                    f"R={cur_r} | ce={ce_ema:.4f} | jepa={jepa_ema:.4f} | "
                    f"{tps/1e3:6.1f}k tok/s | moe={moe_s} | {elapsed/60:.1f}m",
                    flush=True,
                )

            if args.eval_every > 0 and (step_i % args.eval_every == 0 or step_i == total_steps):
                val_r2 = evaluate_domains(model, eval_data, device=device, n_loops=2)
                val_r3 = evaluate_domains(model, eval_data, device=device, n_loops=3)
                last_val_r2 = val_r2
                cur_val_loss = float(val_r2.get("mean", {}).get("loss", float("inf")))
                if cur_val_loss < best_val_r2_loss:
                    best_val_r2_loss = cur_val_loss
                print(
                    f"  [EVAL step={step_i}] R2={val_r2.get('mean')} | R3={val_r3.get('mean')} | "
                    f"domains_R2={ {k: v['loss'] for k, v in val_r2.items() if k != 'mean'} }",
                    flush=True,
                )
                with log_path.open("a", encoding="utf-8") as lf:
                    lf.write(json.dumps({"eval_step": step_i, "val_r2": val_r2, "val_r3": val_r3}) + "\n")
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
            val_r2_swa = evaluate_domains(model, eval_data, device=device, n_loops=2)
            val_r3_swa = evaluate_domains(model, eval_data, device=device, n_loops=3)
            last_val_r2 = val_r2_swa
            print(
                f"  [EIGEN-SWA APPLIED] stats={swa_stats} | "
                f"R2={val_r2_swa.get('mean')} | R3={val_r3_swa.get('mean')}",
                flush=True,
            )
            with log_path.open("a", encoding="utf-8") as lf:
                lf.write(
                    json.dumps(
                        {
                            "eigen_swa": swa_stats,
                            "val_r2_swa": val_r2_swa,
                            "val_r3_swa": val_r3_swa,
                        }
                    )
                    + "\n"
                )

        save_and_maybe_push(total_steps, new_tokens, last_val_r2)
    finally:
        loader.close()

    print(f"DONE CPT [{args.run_tag}]: +{new_tokens:,} tokens (total={seed_tokens + new_tokens:,})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
