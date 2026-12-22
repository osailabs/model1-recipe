"""Training, Held-Out BPB, 160-Prompt OOD Reasoning & Real Decode Benchmark for BytePatchTrueNCM.

Directly benchmarks End-to-End Teacher-Taught Continuous Byte-Patch True-NCM (`V = 260` raw UTF-8
bytes, zero discrete RVQ bottleneck) on the exact same `OSAILABS/model1-pretrain-{math,code,web,science}`
data and held-out eval shards as our 11-arm 64K-BPE bake-off (`Arm 0 = 1.2985 BPB`, `Arm 8 = 1.1572 BPB`).
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import random
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from experiments.byte_patch_ncm.model import BytePatchNCMConfig, BytePatchTrueNCM
from experiments.ncm_hazy.byte_ncm import (
    BYTE_EOD_ID,
    BYTE_PAD_ID,
    BpeToByteAligner,
    FrozenBpeTeacher,
    decode_byte_ids,
    encode_text_to_bytes,
)
from experiments.ncm_hazy.train_ncm_hazy import _build_adamw, _count_params, _set_lr
from experiments.seed_v0_cpt.tokenizer import Model1Tokenizer64K
from experiments.seed_v0_cpt.train_cpt import (
    DEFAULT_DOMAIN_REPOS,
    StreamingHFMixLoader,
    build_eval_batches,
    cosine_warmup_scale,
    discover_domain_pools,
)

TINYSTORIES_REPO = "roneneldan/TinyStories"
DEFAULT_PRIMER_REPO = "OSAILABS/model1-primer-v1"


def primer_taper_ratio(step: int, total_steps: int, start: float, end: float) -> float:
    """Cosine taper schedule from `start` down to `end` over `total_steps`."""
    if start <= 0.0 and end <= 0.0:
        return 0.0
    t = min(1.0, max(0.0, float(step) / float(max(1, total_steps))))
    return float(end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * t)))


def _discover_primer_shards(
    *, primer_dir: Path | None = None, primer_repo: str = DEFAULT_PRIMER_REPO
) -> tuple[list[str], list[str], bool]:
    """Return `(train_shards, val_shards, is_local)` for RFC-0001 primer Parquet shards."""
    if primer_dir is not None and primer_dir.exists():
        tr = sorted(str(p) for p in (primer_dir / "data" / "train").glob("*.parquet"))
        va = sorted(str(p) for p in (primer_dir / "data" / "val").glob("*.parquet"))
        if not tr:
            tr = sorted(str(p) for p in primer_dir.glob("*.parquet"))
        if not va and tr:
            va = [tr[-1]]
        if not tr:
            raise FileNotFoundError(f"No primer parquet shards found under {primer_dir}")
        return tr, va, True

    from huggingface_hub import HfApi  # type: ignore[import-not-found]

    files = sorted(f for f in HfApi().list_repo_files(primer_repo, repo_type="dataset") if f.endswith(".parquet"))
    tr = [f for f in files if "/train/" in f or "train" in Path(f).name.lower()]
    va = [f for f in files if "/val/" in f or "val" in Path(f).name.lower()]
    if not va and len(tr) > 1:
        va = [tr.pop()]
    if not tr:
        raise FileNotFoundError(f"No primer parquet shards found in HF dataset {primer_repo!r}")
    return tr, va, False


def _resolve_primer_shard(shard: str, *, is_local: bool, primer_repo: str, cache_dir: Path | None) -> str:
    if is_local:
        return shard
    from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

    return str(
        hf_hub_download(
            repo_id=primer_repo,
            filename=shard,
            repo_type="dataset",
            cache_dir=str(cache_dir) if cache_dir else None,
        )
    )


def build_primer_eval_bytes(
    *,
    seq_bytes: int,
    eval_bytes: int = 262_144,
    primer_dir: Path | None = None,
    primer_repo: str = DEFAULT_PRIMER_REPO,
    cache_dir: Path | None = None,
    by_pillar: bool = False,
) -> dict[str, dict[str, np.ndarray]]:
    """Build deterministic held-out raw UTF-8 byte eval batches from RFC-0001 primer val shards."""
    import pyarrow.parquet as pq  # type: ignore[import-not-found]

    _, val_shards, is_local = _discover_primer_shards(primer_dir=primer_dir, primer_repo=primer_repo)
    stride = seq_bytes + 1
    all_ids: list[int] = []
    pil_ids: dict[str, list[int]] = {}
    max_collect = max(stride * 32, int(eval_bytes) * (3 if by_pillar else 1))

    for sh in val_shards:
        local = _resolve_primer_shard(sh, is_local=is_local, primer_repo=primer_repo, cache_dir=cache_dir)
        pf = pq.ParquetFile(local)
        cols = ["text", "pillar"] if (by_pillar and "pillar" in pf.schema.names) else ["text"]
        for batch in pf.iter_batches(batch_size=512, columns=cols):
            texts = batch.column(0).to_pylist()
            pillars = batch.column(1).to_pylist() if len(cols) > 1 else ["primer"] * len(texts)
            for txt, pil in zip(texts, pillars, strict=True):
                if not txt:
                    continue
                enc = [BYTE_EOD_ID, *txt.encode("utf-8", errors="ignore")]
                all_ids.extend(enc)
                if by_pillar:
                    pil_ids.setdefault(str(pil), []).extend(enc)
            if len(all_ids) >= max_collect:
                break
        if len(all_ids) >= max_collect:
            break

    def _pack(ids: list[int], target_b: int) -> dict[str, np.ndarray] | None:
        n_s = min(len(ids) // stride, max(4, target_b // stride))
        if n_s < 1:
            return None
        arr = np.asarray(ids[: n_s * stride], dtype=np.int64).reshape(n_s, stride)
        return {"byte_ids": arr, "is_tok_start": np.zeros_like(arr, dtype=np.float32)}

    out: dict[str, dict[str, np.ndarray]] = {}
    if by_pillar and pil_ids:
        per_p_b = max(stride * 8, int(eval_bytes) // max(1, len(pil_ids)))
        for pil in sorted(pil_ids):
            packed = _pack(pil_ids[pil], per_p_b)
            if packed is not None:
                out[pil] = packed
    if not out:
        packed_all = _pack(all_ids, int(eval_bytes))
        assert packed_all is not None, "Insufficient primer validation bytes"
        out["primer"] = packed_all
    return out


class StreamingPrimerByteLoader:
    """Async raw UTF-8 byte streamer over RFC-0001 primer shards with optional T0->T1->T2 pacing."""

    def __init__(
        self,
        *,
        seq_bytes: int,
        batch_size: int,
        seed: int = 42,
        primer_dir: Path | None = None,
        primer_repo: str = DEFAULT_PRIMER_REPO,
        cache_dir: Path | None = None,
        curriculum_tiers: bool = False,
        total_batches_hint: int = 1000,
    ) -> None:
        self.seq_bytes = int(seq_bytes)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.primer_dir = primer_dir
        self.primer_repo = primer_repo
        self.cache_dir = cache_dir
        self.curriculum_tiers = bool(curriculum_tiers)
        self.total_batches_hint = max(1, int(total_batches_hint))
        self.train_shards, _, self.is_local = _discover_primer_shards(
            primer_dir=primer_dir, primer_repo=primer_repo
        )
        self._q: queue.Queue[np.ndarray | BaseException] = queue.Queue(maxsize=4)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    @staticmethod
    def _tier_keep_prob(tier: str, progress: float) -> float:
        if progress < 0.25:
            return {"T0": 1.0, "T1": 0.25, "T2": 0.05}.get(tier, 1.0)
        if progress < 0.60:
            return {"T0": 0.70, "T1": 1.0, "T2": 0.50}.get(tier, 1.0)
        return {"T0": 0.50, "T1": 0.85, "T2": 1.0}.get(tier, 1.0)

    def _worker(self) -> None:
        try:
            import pyarrow.parquet as pq  # type: ignore[import-not-found]

            rng = random.Random(self.seed)
            stride = self.seq_bytes + 1
            chunk_n = self.batch_size * stride
            buf: list[int] = []
            emitted = 0
            while not self._stop.is_set():
                order = list(self.train_shards)
                rng.shuffle(order)
                for shard in order:
                    if self._stop.is_set():
                        return
                    local = _resolve_primer_shard(
                        shard, is_local=self.is_local, primer_repo=self.primer_repo, cache_dir=self.cache_dir
                    )
                    pf = pq.ParquetFile(local)
                    has_tier = self.curriculum_tiers and ("difficulty_tier" in pf.schema.names)
                    cols = ["text", "difficulty_tier"] if has_tier else ["text"]
                    for rg_i in range(pf.num_row_groups):
                        if self._stop.is_set():
                            return
                        tbl = pf.read_row_group(rg_i, columns=cols)
                        texts = tbl.column(0).to_pylist()
                        tiers = tbl.column(1).to_pylist() if has_tier else ["T0"] * len(texts)
                        idxs = list(range(len(texts)))
                        rng.shuffle(idxs)
                        for i in idxs:
                            txt = texts[i]
                            if not txt:
                                continue
                            if has_tier:
                                prog = min(1.0, float(emitted) / float(self.total_batches_hint))
                                if rng.random() > self._tier_keep_prob(str(tiers[i]), prog):
                                    continue
                            buf.append(BYTE_EOD_ID)
                            buf.extend(txt.encode("utf-8", errors="ignore"))
                            while len(buf) >= chunk_n:
                                mat = np.asarray(buf[:chunk_n], dtype=np.int64).reshape(self.batch_size, stride)
                                del buf[:chunk_n]
                                emitted += 1
                                while not self._stop.is_set():
                                    try:
                                        self._q.put(mat, timeout=0.5)
                                        break
                                    except queue.Full:
                                        continue
        except BaseException as exc:  # pragma: no cover
            self._q.put(exc)

    def next_bytes(self, device: torch.device) -> torch.Tensor:
        item = self._q.get()
        if isinstance(item, BaseException):
            raise item
        return torch.from_numpy(item).to(device, non_blocking=True)

    def close(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


def _discover_tinystories_shards(repo_id: str = TINYSTORIES_REPO) -> tuple[list[str], list[str]]:
    from huggingface_hub import HfApi  # type: ignore[import-not-found]

    files = sorted(f for f in HfApi().list_repo_files(repo_id, repo_type="dataset") if f.endswith(".parquet"))
    train_f = [f for f in files if "train" in Path(f).name.lower()]
    val_f = [f for f in files if "val" in Path(f).name.lower() or "test" in Path(f).name.lower()]
    if not val_f and len(train_f) > 1:
        val_f = [train_f.pop()]
    return train_f, val_f


def build_tinystories_eval_bytes(
    *,
    seq_bytes: int,
    eval_bytes: int = 262_144,
    cache_dir: Path | None = None,
    repo_id: str = TINYSTORIES_REPO,
) -> dict[str, dict[str, np.ndarray]]:
    """Build deterministic held-out raw UTF-8 byte eval batches from TinyStories validation parquet."""
    import pyarrow.parquet as pq  # type: ignore[import-not-found]
    from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

    _, val_shards = _discover_tinystories_shards(repo_id)
    local = hf_hub_download(
        repo_id=repo_id,
        filename=val_shards[0],
        repo_type="dataset",
        cache_dir=str(cache_dir) if cache_dir else None,
    )
    pf = pq.ParquetFile(local)
    target_n = max(seq_bytes + 1, int(eval_bytes))
    n_seqs = max(8, target_n // (seq_bytes + 1))
    need_len = n_seqs * (seq_bytes + 1)
    ids: list[int] = []
    for batch in pf.iter_batches(batch_size=512, columns=["text"]):
        for txt in batch.column(0).to_pylist():
            if not txt:
                continue
            ids.append(BYTE_EOD_ID)
            ids.extend(txt.encode("utf-8", errors="ignore"))
            if len(ids) >= need_len:
                break
        if len(ids) >= need_len:
            break
    arr = np.asarray(ids[:need_len], dtype=np.int64).reshape(n_seqs, seq_bytes + 1)
    return {
        "tinystories": {
            "byte_ids": arr,
            "is_tok_start": np.zeros_like(arr, dtype=np.float32),
        }
    }


class StreamingTinyStoriesByteLoader:
    """Zero-BPE async raw UTF-8 byte streamer over `roneneldan/TinyStories` train parquets."""

    def __init__(
        self,
        *,
        seq_bytes: int,
        batch_size: int,
        seed: int = 42,
        cache_dir: Path | None = None,
        repo_id: str = TINYSTORIES_REPO,
    ) -> None:
        self.seq_bytes = int(seq_bytes)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.cache_dir = cache_dir
        self.repo_id = repo_id
        self.train_shards, _ = _discover_tinystories_shards(repo_id)
        self._q: queue.Queue[np.ndarray | BaseException] = queue.Queue(maxsize=4)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        try:
            import pyarrow.parquet as pq  # type: ignore[import-not-found]
            from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

            rng = random.Random(self.seed)
            stride = self.seq_bytes + 1
            chunk_n = self.batch_size * stride
            buf: list[int] = []
            epoch = 0
            while not self._stop.is_set():
                order = list(self.train_shards)
                rng.shuffle(order)
                epoch += 1
                for shard in order:
                    if self._stop.is_set():
                        return
                    local = hf_hub_download(
                        repo_id=self.repo_id,
                        filename=shard,
                        repo_type="dataset",
                        cache_dir=str(self.cache_dir) if self.cache_dir else None,
                    )
                    pf = pq.ParquetFile(local)
                    for rg_i in range(pf.num_row_groups):
                        if self._stop.is_set():
                            return
                        col = pf.read_row_group(rg_i, columns=["text"]).column(0).to_pylist()
                        rng.shuffle(col)
                        for txt in col:
                            if not txt:
                                continue
                            buf.append(BYTE_EOD_ID)
                            buf.extend(txt.encode("utf-8", errors="ignore"))
                            while len(buf) >= chunk_n:
                                mat = np.asarray(buf[:chunk_n], dtype=np.int64).reshape(self.batch_size, stride)
                                del buf[:chunk_n]
                                while not self._stop.is_set():
                                    try:
                                        self._q.put(mat, timeout=0.5)
                                        break
                                    except queue.Full:
                                        continue
        except BaseException as exc:  # pragma: no cover
            self._q.put(exc)

    def next_bytes(self, device: torch.device) -> torch.Tensor:
        item = self._q.get()
        if isinstance(item, BaseException):
            raise item
        return torch.from_numpy(item).to(device, non_blocking=True)

    def close(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


@torch.no_grad()
def evaluate_byte_patch_domains(
    model: BytePatchTrueNCM,
    aligned_eval: dict[str, dict[str, np.ndarray]],
    *,
    device: torch.device,
    n_loops: int,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Evaluate exact, lossless, tokenizer-free BPB & dynamic compression across all 4 held-out domains."""
    was_train = model.training
    model.eval()
    use_bf16 = device.type == "cuda"
    ln2 = math.log(2.0)
    per_domain: dict[str, dict[str, float]] = {}

    for domain, al in aligned_eval.items():
        b_mat = al["byte_ids"]
        st_mat = al["is_tok_start"]
        ce_sum = 0.0
        n_valid = 0
        comp_l: list[float] = []
        tp, fp, fn = 0, 0, 0

        for i in range(0, b_mat.shape[0], batch_size):
            raw = torch.from_numpy(b_mat[i : i + batch_size]).to(device)
            st_gt = torch.from_numpy(st_mat[i : i + batch_size, :-1]).to(device)
            xb, yb = raw[:, :-1], raw[:, 1:]
            vm = yb != BYTE_PAD_ID
            nv = int(vm.sum().item())
            if nv == 0:
                continue
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                _, _, st = model.forward_bytes(xb, y_bytes=yb, n_loops=n_loops, return_logits=False)
            ce_sum += float(st["byte_ce"].item()) * nv
            n_valid += nv
            comp_l.append(float(st["compression"]))

            bp = (st["bnd_probs"] >= 0.5) & vm
            bt = (st_gt > 0.5) & vm
            tp += int((bp & bt).sum().item())
            fp += int((bp & ~bt).sum().item())
            fn += int((~bp & bt).sum().item())

        ce_m = ce_sum / max(1, n_valid)
        f1 = (2.0 * tp) / max(1.0, float(2 * tp + fp + fn))
        per_domain[domain] = {
            "byte_ce": round(ce_m, 4),
            "bpb": round(ce_m / ln2, 4),
            "comp_x": round(float(np.mean(comp_l)), 2),
            "bnd_f1": round(100.0 * f1, 1),
        }

    mean_res: dict[str, float] = {}
    if per_domain:
        avg_ce = sum(v["byte_ce"] for v in per_domain.values()) / len(per_domain)
        mean_res = {
            "byte_ce": round(avg_ce, 4),
            "bpb": round(avg_ce / ln2, 4),
            "comp_x": round(sum(v["comp_x"] for v in per_domain.values()) / len(per_domain), 2),
            "bnd_f1": round(sum(v["bnd_f1"] for v in per_domain.values()) / len(per_domain), 1),
        }

    if was_train:
        model.train()
    return {"domains": per_domain, "mean": mean_res}


@torch.no_grad()
def evaluate_byte_patch_ood_reasoning(
    model: BytePatchTrueNCM,
    *,
    device: torch.device,
    n_loops: int,
    per_family: int = 32,
    seed: int = 2026,
) -> dict[str, dict[str, float]]:
    """Exact teacher-forced OOD answer-span accuracy (same 160 prompts as our 11-arm BPE bake-off!)."""
    from experiments.seed_v0_cpt.train_base_rl import (
        _sample_counterfactual,
        _sample_logic_bind,
        _sample_math_algebra,
        _sample_math_arith_s1,
        _sample_math_arith_s2,
    )

    was_train = model.training
    model.eval()
    use_bf16 = device.type == "cuda"
    rng = random.Random(seed)
    samplers = {
        "arith_s1": _sample_math_arith_s1,
        "arith_s2": _sample_math_arith_s2,
        "algebra": _sample_math_algebra,
        "logic_bind": _sample_logic_bind,
        "counterfactual": _sample_counterfactual,
    }
    out: dict[str, dict[str, float]] = {}
    for fam, fn in samplers.items():
        seqs: list[list[int]] = []
        a_starts: list[int] = []
        for _ in range(int(per_family)):
            task = fn(rng, ood=True)
            p_b = [BYTE_EOD_ID, *encode_text_to_bytes(task.prompt)]
            a_b = encode_text_to_bytes(" " + task.gold.strip())
            if not a_b:
                continue
            seqs.append(p_b + a_b)
            a_starts.append(len(p_b))
        t_len = max(len(s) for s in seqs) - 1
        inp = torch.full((len(seqs), t_len), BYTE_PAD_ID, dtype=torch.long, device=device)
        tgt = torch.full((len(seqs), t_len), BYTE_PAD_ID, dtype=torch.long, device=device)
        amask = torch.zeros((len(seqs), t_len), dtype=torch.bool, device=device)
        for i, (s, a0) in enumerate(zip(seqs, a_starts, strict=True)):
            L = len(s) - 1
            inp[i, :L] = torch.tensor(s[:-1], dtype=torch.long, device=device)
            tgt[i, :L] = torch.tensor(s[1:], dtype=torch.long, device=device)
            amask[i, max(0, a0 - 1) : L] = True
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            lg, _, _ = model.forward_bytes(inp, n_loops=n_loops, return_logits=True)
            assert lg is not None
            lg_act = lg[amask].float()
            y_act = tgt[amask]
            loss = float(F.cross_entropy(lg_act, y_act).item())
            ok_grid = torch.ones_like(amask, dtype=torch.bool)
            ok_grid[amask] = lg_act.argmax(dim=-1) == y_act
            acc = float(ok_grid.all(dim=1).float().mean().item()) * 100.0
        out[fam] = {"acc": round(acc, 2), "nll_byte": round(loss, 4)}
    out["mean"] = {
        "acc": round(sum(v["acc"] for v in out.values()) / max(1, len(out)), 2),
        "nll_byte": round(sum(v["nll_byte"] for v in out.values()) / max(1, len(out)), 4),
    }
    if was_train:
        model.train()
    return out


@torch.no_grad()
def evaluate_byte_patch_mod_grok(
    model: BytePatchTrueNCM,
    *,
    device: torch.device,
    n_loops: int,
    per_tier: int = 40,
    seed: int = 202699,
) -> dict[str, dict[str, float]]:
    """Exact teacher-forced held-out `(op, p, a, b)` modular arithmetic grokking accuracy."""
    from experiments.byte_patch_ncm.primer_gen.mod_arith import build_mod_grok_eval_prompts

    was_train = model.training
    model.eval()
    use_bf16 = device.type == "cuda"
    items = build_mod_grok_eval_prompts(per_tier=per_tier, seed=seed)
    by_tier: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        by_tier.setdefault(str(it["tier"]), []).append(it)

    out: dict[str, dict[str, float]] = {}
    for tier, rows in by_tier.items():
        seqs, a_starts = [], []
        for r in rows:
            p_b = [BYTE_EOD_ID, *encode_text_to_bytes(str(r["prompt"]))]
            a_b = encode_text_to_bytes(" " + str(r["gold"]).strip())
            if not a_b:
                continue
            seqs.append(p_b + a_b)
            a_starts.append(len(p_b))
        t_len = max(len(s) for s in seqs) - 1
        inp = torch.full((len(seqs), t_len), BYTE_PAD_ID, dtype=torch.long, device=device)
        tgt = torch.full((len(seqs), t_len), BYTE_PAD_ID, dtype=torch.long, device=device)
        amask = torch.zeros((len(seqs), t_len), dtype=torch.bool, device=device)
        for i, (s, a0) in enumerate(zip(seqs, a_starts, strict=True)):
            L = len(s) - 1
            inp[i, :L] = torch.tensor(s[:-1], dtype=torch.long, device=device)
            tgt[i, :L] = torch.tensor(s[1:], dtype=torch.long, device=device)
            amask[i, max(0, a0 - 1) : L] = True
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            lg, _, _ = model.forward_bytes(inp, n_loops=n_loops, return_logits=True)
            assert lg is not None
            lg_act = lg[amask].float()
            y_act = tgt[amask]
            loss = float(F.cross_entropy(lg_act, y_act).item())
            ok_grid = torch.ones_like(amask, dtype=torch.bool)
            ok_grid[amask] = lg_act.argmax(dim=-1) == y_act
            acc = float(ok_grid.all(dim=1).float().mean().item()) * 100.0
        out[tier] = {"acc": round(acc, 2), "nll_byte": round(loss, 4)}
    out["mean"] = {
        "acc": round(sum(v["acc"] for v in out.values()) / max(1, len(out)), 2),
        "nll_byte": round(sum(v["nll_byte"] for v in out.values()) / max(1, len(out)), 4),
    }
    if was_train:
        model.train()
    return out


@torch.no_grad()
def benchmark_dynamic_skip_decode(
    model: BytePatchTrueNCM,
    *,
    device: torch.device,
    n_loops: int,
    prompt_bytes: int = 256,
    gen_bytes: int = 256,
) -> dict[str, float]:
    """Measure real Blackwell GPU bs=1 decode speed with dynamic Main-Trunk skipping."""
    was_train = model.training
    model.eval()
    use_bf16 = device.type == "cuda"
    prompt = torch.tensor([[BYTE_EOD_ID, *encode_text_to_bytes("def solve(n: int) -> int:\n    ")]], device=device, dtype=torch.long)
    if prompt.shape[1] < prompt_bytes:
        pad_txt = encode_text_to_bytes("Compute the value carefully step by step. " * 8)
        prompt = torch.tensor([[BYTE_EOD_ID, *pad_txt[: prompt_bytes - 1]]], device=device, dtype=torch.long)

    # Warmup
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        model.generate_bytes(prompt, max_new_bytes=32, n_loops=n_loops, use_kv_cache=True)
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        _, g_st = model.generate_bytes(prompt, max_new_bytes=gen_bytes, n_loops=n_loops, use_kv_cache=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = max(1e-6, time.perf_counter() - t0)
    bps = float(gen_bytes) / dt
    if was_train:
        model.train()
    return {
        "bytes_per_s": round(bps, 1),
        "tok_equiv_per_s": round(bps / 4.0, 1),
        "trunk_calls": g_st["trunk_calls"],
        "trunk_skip_pct": g_st["trunk_skip_pct"],
    }


def _measure_mflops_per_byte(model: BytePatchTrueNCM, device: torch.device, n_loops: int, seq_bytes: int = 2048) -> tuple[float, float]:
    from torch.utils.flop_counter import FlopCounterMode

    xb = torch.randint(32, 122, (1, seq_bytes), device=device, dtype=torch.long)
    use_bf16 = device.type == "cuda"
    with FlopCounterMode(display=False) as fc, torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        model.forward_bytes(xb, n_loops=n_loops, return_logits=True)
    mf_byte = float(fc.get_total_flops()) / float(seq_bytes) / 1e6
    return round(mf_byte, 2), round(mf_byte * 4.0, 2)


@torch.no_grad()
def sample_byte_patch_generations(model: BytePatchTrueNCM, device: torch.device, n_loops: int) -> dict[str, str]:
    prompts = {
        "story": "Once upon a time, a little girl named Lily found a",
        "math": "Problem: Solve for x: 3x + 7 = 22.\nSolution:",
        "code": "def fibonacci(n: int) -> list[int]:\n    \"\"\"Return first n Fibonacci numbers.\"\"\"\n",
        "science": "Photosynthesis converts light energy into chemical energy by",
    }
    was_train = model.training
    model.eval()
    use_bf16 = device.type == "cuda"
    out: dict[str, str] = {}
    for k, text in prompts.items():
        pt = torch.tensor([[BYTE_EOD_ID, *encode_text_to_bytes(text)]], device=device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            gen, g_st = model.generate_bytes(pt, max_new_bytes=180, n_loops=n_loops, temperature=0.0, use_kv_cache=True)
        decoded = decode_byte_ids(gen[0]).replace("\n", "\\n")
        out[k] = f"[skip={g_st['trunk_skip_pct']}%] {decoded}"
    if was_train:
        model.train()
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="End-to-End Developmental & Teacher-Taught Byte-Patch True-NCM")
    p.add_argument("--run-tag", type=str, required=True)
    p.add_argument("--dataset", type=str, default="osailabs", choices=["osailabs", "tinystories", "primer"])
    p.add_argument("--primer-dir", type=Path, default=None, help="Local RFC-0001 primer dir (data/train, data/val)")
    p.add_argument("--primer-repo", type=str, default=DEFAULT_PRIMER_REPO, help="Private HF repo for RFC-0001 primer")
    p.add_argument("--curriculum-tiers", action="store_true", help="Ramp primer T0 -> T1 -> T2 during Rung-0 sprint")
    p.add_argument("--primer-ratio-start", type=float, default=0.0, help="Initial primer replay fraction in osailabs runs")
    p.add_argument("--primer-ratio-end", type=float, default=0.0, help="Final primer replay fraction in osailabs runs")
    p.add_argument("--init-ckpt", type=Path, default=None, help="Optional BytePatchTrueNCM SafeTensors checkpoint")
    p.add_argument("--grow-2x", action="store_true", help="Apply 0.000e+00 zero-shock grow_width_2x() to --init-ckpt")
    p.add_argument("--eval-tinystories", action="store_true", help="Also evaluate TinyStories BPB during STEM runs")
    p.add_argument("--eval-primer", action="store_true", help="Also evaluate Primer retention BPB during STEM runs")
    p.add_argument("--eval-osailabs", action="store_true", help="Also evaluate 4-domain OSAI STEM BPB during primer runs")
    p.add_argument("--eval-mod-grok", action="store_true", help="Evaluate held-out plain-English & digit mod-arith grokking")
    p.add_argument("--eval-at-step0", action="store_true", help="Run Step-0 held-out eval before training begins")
    p.add_argument("--tokenizer-dir", type=Path, default=Path("/content/checkpoints/model1-seed-ckpt/tokenizer"))
    p.add_argument(
        "--teacher-ckpt",
        type=Path,
        default=Path("/content/checkpoints/model1-seed-ckpt/checkpoints/seed-v0-d512-tier1-cpt1b-v2"),
    )
    p.add_argument("--no-teacher", action="store_true", help="Disable Teacher distillation")
    p.add_argument("--fixed-stride", type=int, default=0, help="0 = dynamic H-Net routing; >0 = fixed stride control")
    p.add_argument("--no-true-ncm", action="store_true", help="Disable True-NCM MoC-4 planner / steering")
    p.add_argument("--w-teacher-boundary", type=float, default=0.25)
    p.add_argument("--w-teacher-sem", type=float, default=0.35)
    p.add_argument("--target-compression", type=float, default=4.0)
    p.add_argument("--work-dir", type=Path, default=Path("/content/osai_cpt"))
    p.add_argument("--cache-dir", type=Path, default=Path("/content/osai_cpt/hf_cache"))
    p.add_argument("--target-bytes", type=int, default=200_000_000, help="200M bytes ~ 50M BPE tokens (iso-data!)")
    p.add_argument("--seq-len", type=int, default=512, help="BPE loader seq_len")
    p.add_argument("--seq-bytes", type=int, default=1536, help="Raw byte sequence length per sample (~384-450 BPE tok)")
    p.add_argument("--d-local", type=int, default=256)
    p.add_argument("--d-ring-local", type=int, default=128)
    p.add_argument("--n-local-heads", type=int, default=4)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--d-ring-main", type=int, default=256)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--n-kv-heads", type=int, default=4)
    p.add_argument("--d-ff", type=int, default=1280)
    p.add_argument("--n-core", type=int, default=4)
    p.add_argument("--n-loops", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=9e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--eval-tokens-per-domain", type=int, default=65536)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=250)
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

    is_tiny = args.dataset == "tinystories"
    is_primer = args.dataset == "primer"
    is_raw_only = is_tiny or is_primer
    use_primer_taper = (not is_raw_only) and (args.primer_ratio_start > 0.0 or args.primer_ratio_end > 0.0)
    use_teacher = (not is_raw_only) and args.teacher_ckpt is not None and not args.no_teacher
    need_stem_eval = (not is_raw_only) or bool(args.eval_osailabs)
    tokenizer = Model1Tokenizer64K(args.tokenizer_dir) if need_stem_eval else None
    aligner = None if tokenizer is None else BpeToByteAligner(tokenizer)
    teacher = FrozenBpeTeacher(args.teacher_ckpt, device=device, n_loops=2) if use_teacher else None

    if args.init_ckpt is not None:
        model, init_meta = BytePatchTrueNCM.load_safetensors_dir(args.init_ckpt, device=device)
        print(
            f"[INIT CKPT] loaded {args.init_ckpt} | d_local={model.cfg.d_local} d_model={model.cfg.d_model} "
            f"d_ff={model.cfg.d_ff} | extra={init_meta.get('extra', {})}",
            flush=True,
        )
        if args.grow_2x:
            prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
            prev_tf32_cn = torch.backends.cudnn.allow_tf32
            if device.type == "cuda":
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
            probe_x = torch.randint(32, 122, (2, 128), device=device, dtype=torch.long)
            model.eval()
            with torch.no_grad():
                lg_pre, _, st_pre = model.forward_bytes(probe_x, n_loops=model.cfg.n_loops, return_logits=True)
            grown = model.grow_width_2x()
            grown.eval()
            with torch.no_grad():
                lg_post, _, st_post = grown.forward_bytes(probe_x, n_loops=grown.cfg.n_loops, return_logits=True)
            if device.type == "cuda":
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
                torch.backends.cudnn.allow_tf32 = prev_tf32_cn
            assert lg_pre is not None and lg_post is not None
            max_drift = float((lg_pre - lg_post).abs().max().item())
            bnd_drift = float((st_pre["bnd_probs"] - st_post["bnd_probs"]).abs().max().item())
            print(
                f"[ZERO-SHOCK GROW 2X (FP32 exact)] d_local {model.cfg.d_local}->{grown.cfg.d_local} | "
                f"d_model {model.cfg.d_model}->{grown.cfg.d_model} | d_ff {model.cfg.d_ff}->{grown.cfg.d_ff} | "
                f"max_logit_drift={max_drift:.3e} | bnd_drift={bnd_drift:.3e}",
                flush=True,
            )
            assert max_drift < 1e-4, f"Zero-shock growth violated: drift={max_drift}"
            model = grown.train()
        # Update training-only weights/targets for this stage
        model.cfg.n_loops = int(args.n_loops)
        model.cfg.w_teacher_boundary = float(args.w_teacher_boundary) if use_teacher else 0.0
        model.cfg.w_teacher_sem = float(args.w_teacher_sem) if use_teacher else 0.0
        model.cfg.use_teacher_surprisal_weight = bool(use_teacher)
        cfg = model.cfg
    else:
        cfg = BytePatchNCMConfig(
            d_local=args.d_local,
            d_ring_local=args.d_ring_local,
            n_local_heads=args.n_local_heads,
            d_model=args.d_model,
            d_ring_main=args.d_ring_main,
            n_heads=args.n_heads,
            n_kv_heads=args.n_kv_heads,
            d_ff=args.d_ff,
            n_core=args.n_core,
            n_loops=args.n_loops,
            fixed_stride=args.fixed_stride,
            use_true_ncm=not args.no_true_ncm,
            target_compression=args.target_compression,
            d_teacher=teacher.d_teacher if teacher is not None else 512,
            w_teacher_boundary=args.w_teacher_boundary if use_teacher else 0.0,
            w_teacher_sem=args.w_teacher_sem if use_teacher else 0.0,
            use_teacher_surprisal_weight=use_teacher,
        )
        model = BytePatchTrueNCM(cfg).to(device)

    tot_p, trn_p = _count_params(model)
    mf_b, mf_4b = _measure_mflops_per_byte(model, device, cfg.n_loops, seq_bytes=args.seq_bytes)
    print(
        f"[BYTE-PATCH TRUE-NCM] run={args.run_tag} | dataset={args.dataset} | "
        f"params={tot_p / 1e6:.2f}M (train={trn_p / 1e6:.2f}M) | "
        f"d_local={cfg.d_local}(r={cfg.d_ring_local}) d_model={cfg.d_model}(r={cfg.d_ring_main}) d_ff={cfg.d_ff} | "
        f"R={cfg.n_loops} | stride={cfg.fixed_stride or 'dynamic'} | true_ncm={cfg.use_true_ncm} | "
        f"teacher={'ON' if use_teacher else 'OFF'} | fwd_MFLOPs/B={mf_b} ({mf_4b} MFLOPs/4B-tok-eq)",
        flush=True,
    )

    bytes_per_step = args.batch_size * args.grad_accum * args.seq_bytes
    total_steps = max(1, math.ceil(args.target_bytes / bytes_per_step))
    warmup_steps = min(args.warmup_steps, max(10, total_steps // 10))
    use_bf16 = device.type == "cuda"

    tiny_eval: dict[str, dict[str, np.ndarray]] | None = None
    primer_eval: dict[str, dict[str, np.ndarray]] | None = None
    stem_cross_eval: dict[str, dict[str, np.ndarray]] | None = None
    tiny_loader: StreamingTinyStoriesByteLoader | None = None
    primer_loader: StreamingPrimerByteLoader | None = None
    hf_loader: StreamingHFMixLoader | None = None

    if is_tiny:
        aligned_eval = build_tinystories_eval_bytes(seq_bytes=args.seq_bytes, cache_dir=args.cache_dir)
        tiny_loader = StreamingTinyStoriesByteLoader(
            seq_bytes=args.seq_bytes, batch_size=args.batch_size, seed=args.seed, cache_dir=args.cache_dir
        )
    elif is_primer:
        aligned_eval = build_primer_eval_bytes(
            seq_bytes=args.seq_bytes,
            primer_dir=args.primer_dir,
            primer_repo=args.primer_repo,
            cache_dir=args.cache_dir,
            by_pillar=True,
        )
        primer_loader = StreamingPrimerByteLoader(
            seq_bytes=args.seq_bytes,
            batch_size=args.batch_size,
            seed=args.seed,
            primer_dir=args.primer_dir,
            primer_repo=args.primer_repo,
            cache_dir=args.cache_dir,
            curriculum_tiers=args.curriculum_tiers,
            total_batches_hint=total_steps * args.grad_accum,
        )
        if args.eval_osailabs:
            assert tokenizer is not None and aligner is not None
            pools = discover_domain_pools(DEFAULT_DOMAIN_REPOS)
            eval_raw = build_eval_batches(
                pools,
                tokenizer,
                seq_len=args.seq_len,
                eval_tokens_per_domain=args.eval_tokens_per_domain,
                cache_dir=args.cache_dir,
            )
            stem_cross_eval = {
                dom: aligner.align_batch(mat[:, :-1], total_bytes=args.seq_bytes + 1)
                for dom, (mat, _bpt) in eval_raw.items()
            }
    else:
        assert tokenizer is not None and aligner is not None
        pools = discover_domain_pools(DEFAULT_DOMAIN_REPOS)
        eval_raw = build_eval_batches(
            pools, tokenizer, seq_len=args.seq_len, eval_tokens_per_domain=args.eval_tokens_per_domain, cache_dir=args.cache_dir
        )
        aligned_eval = {
            dom: aligner.align_batch(mat[:, :-1], total_bytes=args.seq_bytes + 1)
            for dom, (mat, _bpt) in eval_raw.items()
        }
        if args.eval_tinystories:
            tiny_eval = build_tinystories_eval_bytes(seq_bytes=args.seq_bytes, cache_dir=args.cache_dir)
        if args.eval_primer or use_primer_taper:
            primer_eval = build_primer_eval_bytes(
                seq_bytes=args.seq_bytes,
                primer_dir=args.primer_dir,
                primer_repo=args.primer_repo,
                cache_dir=args.cache_dir,
                by_pillar=False,
            )
        if use_primer_taper:
            primer_loader = StreamingPrimerByteLoader(
                seq_bytes=args.seq_bytes,
                batch_size=args.batch_size,
                seed=args.seed + 1337,
                primer_dir=args.primer_dir,
                primer_repo=args.primer_repo,
                cache_dir=args.cache_dir,
                curriculum_tiers=False,
            )
        hf_loader = StreamingHFMixLoader(
            pools, tokenizer, seq_len=args.seq_len, batch_size=args.batch_size, seed=args.seed, tok_threads=12, cache_dir=args.cache_dir
        )

    opt = _build_adamw([model], lr=args.lr, weight_decay=args.weight_decay, device=device)

    run_dir = Path(args.work_dir) / "runs" / args.run_tag
    run_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[BYTE-PATCH TRUE-NCM] target_bytes={args.target_bytes:,} | steps={total_steps} | "
        f"bytes/step={bytes_per_step:,} | seq_bytes={args.seq_bytes} | "
        f"primer_taper={args.primer_ratio_start:.2f}->{args.primer_ratio_end:.2f} | out={run_dir}",
        flush=True,
    )

    t0 = time.perf_counter()
    bytes_seen = 0
    primer_microbatches = 0
    total_microbatches = 0
    primer_credit = 0.0
    history: list[dict[str, Any]] = []

    if args.eval_at_step0 or args.init_ckpt is not None:
        ev0 = evaluate_byte_patch_domains(model, aligned_eval, device=device, n_loops=cfg.n_loops)
        ts0 = evaluate_byte_patch_domains(model, tiny_eval, device=device, n_loops=cfg.n_loops)["mean"] if tiny_eval else None
        pr0 = evaluate_byte_patch_domains(model, primer_eval, device=device, n_loops=cfg.n_loops)["mean"] if primer_eval else None
        st0 = evaluate_byte_patch_domains(model, stem_cross_eval, device=device, n_loops=cfg.n_loops) if stem_cross_eval else None
        print(
            f"  [EVAL step=0] R{cfg.n_loops}={ev0['mean']} | domains={ev0['domains']}"
            + (f" | tinystories={ts0}" if ts0 else "")
            + (f" | primer={pr0}" if pr0 else "")
            + (f" | osailabs_stem={st0['mean']}" if st0 else ""),
            flush=True,
        )
        history.append({"step": 0, "bytes": 0, f"R{cfg.n_loops}": ev0, "tinystories": ts0, "primer": pr0, "osailabs_stem": st0})

    try:
        for step in range(1, total_steps + 1):
            lr_now = args.lr * cosine_warmup_scale(step - 1, total_steps, warmup_steps, min_ratio=0.05)
            _set_lr(opt, lr_now)
            opt.zero_grad(set_to_none=True)
            p_taper = (
                primer_taper_ratio(step - 1, total_steps, args.primer_ratio_start, args.primer_ratio_end)
                if use_primer_taper
                else (1.0 if is_primer else 0.0)
            )

            bpb_acc, comp_acc, ncm_acc, ts_acc, tc_acc, bd_acc = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            for _ in range(args.grad_accum):
                total_microbatches += 1
                if tiny_loader is not None:
                    raw_b = tiny_loader.next_bytes(device)
                    xb, yb = raw_b[:, :-1], raw_b[:, 1:]
                    st_gt: torch.Tensor | None = None
                    th_b: torch.Tensor | None = None
                    sw_b: torch.Tensor | None = None
                elif is_primer:
                    assert primer_loader is not None
                    raw_b = primer_loader.next_bytes(device)
                    xb, yb = raw_b[:, :-1], raw_b[:, 1:]
                    st_gt, th_b, sw_b = None, None, None
                    primer_microbatches += 1
                else:
                    take_primer = False
                    if use_primer_taper and primer_loader is not None:
                        primer_credit += p_taper
                        if primer_credit >= 1.0:
                            primer_credit -= 1.0
                            take_primer = True
                    if take_primer:
                        assert primer_loader is not None
                        raw_b = primer_loader.next_bytes(device)
                        xb, yb = raw_b[:, :-1], raw_b[:, 1:]
                        st_gt, th_b, sw_b = None, None, None
                        primer_microbatches += 1
                    else:
                        assert hf_loader is not None and aligner is not None
                        bpe_x, _ = hf_loader.next_batch(device)
                        al = aligner.align_batch(bpe_x, total_bytes=args.seq_bytes + 1)
                        raw_b = torch.from_numpy(al["byte_ids"]).to(device, non_blocking=True)
                        xb, yb = raw_b[:, :-1], raw_b[:, 1:]
                        st_gt = torch.from_numpy(al["is_tok_start"][:, :-1]).to(device, non_blocking=True) if use_teacher else None
                        th_b = None
                        sw_b = None
                        if teacher is not None:
                            p_idx = torch.from_numpy(al["parent_tok_idx"][:, :-1]).to(device, non_blocking=True)
                            t_len = torch.from_numpy(al["tok_byte_len"][:, :-1]).to(device, non_blocking=True)
                            th_b, sw_b = teacher.extract_byte_supervision(bpe_x, p_idx, t_len)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    _, loss, st = model.forward_bytes(
                        xb,
                        y_bytes=yb,
                        is_tok_start=st_gt,
                        teacher_h=th_b,
                        teacher_surprisal_w=sw_b,
                        n_loops=cfg.n_loops,
                    )
                    assert loss is not None
                    (loss / float(args.grad_accum)).backward()

                bpb_acc += float(st["bpb"].item()) / float(args.grad_accum)
                comp_acc += float(st["compression"]) / float(args.grad_accum)
                ncm_acc += float(st["ncm_aux"].item()) / float(args.grad_accum)
                ts_acc += float(st["teacher_sem"].item()) / float(args.grad_accum)
                tc_acc += float(st["teacher_cos"].item()) / float(args.grad_accum)
                bd_acc += float(st["bnd_loss"].item()) / float(args.grad_accum)

            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            bytes_seen += bytes_per_step

            if step == 1 or step % args.log_every == 0 or step == total_steps:
                dt_s = max(1e-6, time.perf_counter() - t0)
                taper_s = f" | p_mix={p_taper:.2f}" if use_primer_taper else ""
                print(
                    f"  step={step:5d}/{total_steps} | +{bytes_seen / 1e6:6.1f}M B | R={cfg.n_loops} | "
                    f"bpb={bpb_acc:.4f} | comp={comp_acc:.2f}x | ncm={ncm_acc:.3f} | "
                    f"t_sem={ts_acc:.3f} (cos={tc_acc:.3f}) | bnd={bd_acc:.3f}{taper_s} | "
                    f"lr={lr_now:.2e} | {bytes_seen / dt_s / 1e3:6.1f}k B/s | {dt_s / 60:.1f}m",
                    flush=True,
                )

            if step % args.eval_every == 0 or step == total_steps:
                ev2 = evaluate_byte_patch_domains(model, aligned_eval, device=device, n_loops=2)
                ev3 = evaluate_byte_patch_domains(model, aligned_eval, device=device, n_loops=cfg.n_loops)
                ev4 = evaluate_byte_patch_domains(model, aligned_eval, device=device, n_loops=cfg.n_loops + 1)
                ts_ev = (
                    evaluate_byte_patch_domains(model, tiny_eval, device=device, n_loops=cfg.n_loops)["mean"]
                    if tiny_eval is not None
                    else None
                )
                pr_ev = (
                    evaluate_byte_patch_domains(model, primer_eval, device=device, n_loops=cfg.n_loops)["mean"]
                    if primer_eval is not None
                    else None
                )
                st_ev = (
                    evaluate_byte_patch_domains(model, stem_cross_eval, device=device, n_loops=cfg.n_loops)
                    if stem_cross_eval is not None
                    else None
                )
                print(
                    f"  [EVAL step={step}] R2={ev2['mean']} | R{cfg.n_loops}={ev3['mean']} | R{cfg.n_loops + 1}={ev4['mean']}"
                    + (f" | tinystories={ts_ev}" if ts_ev else "")
                    + (f" | primer={pr_ev}" if pr_ev else "")
                    + (f" | osailabs_stem={st_ev['mean']}" if st_ev else ""),
                    flush=True,
                )
                for dn, dv in ev3["domains"].items():
                    print(f"    {dn:12s}: {dv}", flush=True)
                history.append(
                    {
                        "step": step,
                        "bytes": bytes_seen,
                        "R2": ev2,
                        f"R{cfg.n_loops}": ev3,
                        f"R{cfg.n_loops + 1}": ev4,
                        "tinystories": ts_ev,
                        "primer": pr_ev,
                        "osailabs_stem": st_ev,
                    }
                )
                model.save_safetensors_dir(run_dir / "ckpt_latest", extra={"step": step, "bytes": bytes_seen})
    finally:
        if tiny_loader is not None:
            tiny_loader.close()
        if primer_loader is not None:
            primer_loader.close()
        if hf_loader is not None:
            hf_loader.close()

    ood2 = evaluate_byte_patch_ood_reasoning(model, device=device, n_loops=2)
    ood3 = evaluate_byte_patch_ood_reasoning(model, device=device, n_loops=cfg.n_loops)
    ood4 = evaluate_byte_patch_ood_reasoning(model, device=device, n_loops=cfg.n_loops + 1)
    mod_grok = (
        {
            "R2": evaluate_byte_patch_mod_grok(model, device=device, n_loops=2),
            f"R{cfg.n_loops}": evaluate_byte_patch_mod_grok(model, device=device, n_loops=cfg.n_loops),
            f"R{cfg.n_loops + 1}": evaluate_byte_patch_mod_grok(model, device=device, n_loops=cfg.n_loops + 1),
        }
        if args.eval_mod_grok
        else None
    )
    bench = benchmark_dynamic_skip_decode(model, device=device, n_loops=cfg.n_loops)
    samples = sample_byte_patch_generations(model, device, cfg.n_loops)
    elapsed = time.perf_counter() - t0

    print(
        f"  [OOD REASONING 160-prompt] R2={ood2['mean']['acc']}% | R{cfg.n_loops}={ood3['mean']['acc']}% | "
        f"R{cfg.n_loops + 1}={ood4['mean']['acc']}% | breakdown={ood3}",
        flush=True,
    )
    if mod_grok is not None:
        print(
            f"  [MOD-ARITH GROK 80-prompt] R2={mod_grok['R2']['mean']['acc']}% | "
            f"R{cfg.n_loops}={mod_grok[f'R{cfg.n_loops}']['mean']['acc']}% | "
            f"R{cfg.n_loops + 1}={mod_grok[f'R{cfg.n_loops + 1}']['mean']['acc']}% | "
            f"detail={mod_grok[f'R{cfg.n_loops}']}",
            flush=True,
        )
    print(f"  [DECODE BENCHMARK bs=1 dynamic-skip] {bench}", flush=True)
    for k, s in samples.items():
        print(f"  [SAMPLE {k}] {s}", flush=True)

    summary = {
        "run_tag": args.run_tag,
        "dataset": args.dataset,
        "init_ckpt": str(args.init_ckpt) if args.init_ckpt else None,
        "grow_2x": bool(args.grow_2x),
        "d_local": cfg.d_local,
        "d_model": cfg.d_model,
        "d_ff": cfg.d_ff,
        "params_M": round(tot_p / 1e6, 2),
        "n_loops": cfg.n_loops,
        "fixed_stride": cfg.fixed_stride,
        "use_teacher": use_teacher,
        "use_true_ncm": cfg.use_true_ncm,
        "fwd_mflops_per_byte": mf_b,
        "fwd_mflops_per_4b_tok_eq": mf_4b,
        "bytes_seen": bytes_seen,
        "primer_ratio_start": float(args.primer_ratio_start),
        "primer_ratio_end": float(args.primer_ratio_end),
        "primer_microbatch_frac": round(float(primer_microbatches) / max(1, total_microbatches), 4),
        "curriculum_tiers": bool(args.curriculum_tiers),
        "elapsed_sec": round(elapsed, 1),
        "final_eval": history[-1] if history else {},
        "ood_reasoning": {"R2": ood2, f"R{cfg.n_loops}": ood3, f"R{cfg.n_loops + 1}": ood4},
        "mod_grok": mod_grok,
        "decode_benchmark": bench,
        "samples": samples,
        "history": history,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[BYTE-PATCH TRUE-NCM DONE] {args.run_tag} | {elapsed:.1f}s | saved={run_dir / 'ckpt_latest'}", flush=True)


if __name__ == "__main__":
    main()
