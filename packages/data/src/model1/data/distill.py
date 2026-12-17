"""Open-model logit distillation & teacher information-theoretic signal extraction.

Supports two complementary uses of open-weight teacher models (e.g., Qwen4 FP8, etc.):
  1. **Direct Logit Distillation Shards (`TopKLogitShard`):** Stores compact top-K teacher
     token IDs and log-probabilities (`top_k=16`, float16/int32) alongside teacher ceiling
     diagnostics (`bpt`, `teacher_nats`, `teacher_bpb`, `top1_pct`, `topK_pct`, `coverage_pct`).
  2. **Classifier Distillation Signals (`TeacherSignalRow`):** Extracts per-chunk `nll`,
     `ic_drop` (early-vs-late in-context NLL drop measuring learnability/structure),
     `regime`, `content_type`, `edu_score`, and composite `data_value` (`dv`) to train fast
     sluice-box corpus classifiers.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from model1.common.config import BaseConfig
from model1.data.provenance import (
    ArtifactRef,
    ModelRef,
    ProvenanceLedger,
    ProvenanceRecord,
    ProvenanceStage,
    make_provenance_record,
    sha256_file,
)


@dataclass(frozen=True)
class TeacherCeilingMetrics(BaseConfig):
    """Calibration & ceiling metrics measured from an open teacher on a validation slice."""

    split_name: str
    bytes_per_token: float
    teacher_nats: float
    teacher_bpb: float
    teacher_top1_pct: float
    teacher_topk_pct: float
    coverage_pct: float = 100.0


@dataclass(frozen=True)
class DistillConfig(BaseConfig):
    """Configuration for teacher top-K logit capture & classifier signal extraction."""

    teacher_model_id: str = "Qwen/Qwen4-32B-FP8"
    teacher_revision: str = "main"
    tokenizer_id: str = "OSAILABS/model1-tokenizer-v0"
    student_vocab_size: int = 65536
    top_k: int = 16
    chunk_tokens: int = 1024
    # Regime thresholds on (mean_nll, ic_drop)
    boilerplate_max_nll: float = 0.60
    incompressible_min_nll: float = 3.80
    goldilocks_min_ic_drop: float = 0.25
    goldilocks_min_nll: float = 0.80
    goldilocks_max_nll: float = 3.00


@dataclass(frozen=True)
class TeacherSignalRow(BaseConfig):
    """Per-chunk teacher signal record used to train the distilled corpus classifier."""

    doc_id: str
    chunk_idx: int
    text: str
    num_tokens: int
    nll: float
    ic_drop: float
    edu_score: float
    data_value: float
    regime: str  # Goldilocks | Standard | Boilerplate | Incompressible
    content_type: str  # Reasoning/CoT | Math/STEM | Code/Systems | Science/Textbook | Encyclopedic/Prose | Trivia/Boilerplate
    p_trivia: float = 0.0
    source_dataset: str = ""


@dataclass(frozen=True)
class TopKLogitShard:
    """Compact sparse top-K teacher logit shard (stored in compressed `.npz` / SafeTensors)."""

    token_ids: np.ndarray  # [N] int32 ground-truth tokens
    topk_ids: np.ndarray  # [N, K] int32 top-K teacher predictions
    topk_logprobs: np.ndarray  # [N, K] float16 top-K log-probabilities
    token_nlls: np.ndarray  # [N] float16 per-token teacher NLLs


def save_topk_logit_shard(path: Path, shard: TopKLogitShard) -> ArtifactRef:
    """Write a sparse top-K logit shard to `.npz` and return a content-addressed `ArtifactRef`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        token_ids=np.asarray(shard.token_ids, dtype=np.int32),
        topk_ids=np.asarray(shard.topk_ids, dtype=np.int32),
        topk_logprobs=np.asarray(shard.topk_logprobs, dtype=np.float16),
        token_nlls=np.asarray(shard.token_nlls, dtype=np.float16),
    )
    return ArtifactRef(
        name=path.name,
        uri=str(path),
        sha256=sha256_file(path),
        format="logit_npz",
        num_records=1,
        num_tokens=int(shard.token_ids.size),
        size_bytes=path.stat().st_size,
    )


def load_topk_logit_shard(path: Path) -> TopKLogitShard:
    """Load a sparse top-K logit shard saved by `save_topk_logit_shard`."""
    data = np.load(path, allow_pickle=False)
    return TopKLogitShard(
        token_ids=np.asarray(data["token_ids"], dtype=np.int32),
        topk_ids=np.asarray(data["topk_ids"], dtype=np.int32),
        topk_logprobs=np.asarray(data["topk_logprobs"], dtype=np.float16),
        token_nlls=np.asarray(data["token_nlls"], dtype=np.float16),
    )


def compute_nll_and_ic_drop(token_nlls: np.ndarray) -> tuple[float, float]:
    """Compute `(mean_nll, ic_drop)` from per-token NLLs of a chunk.

    `ic_drop = mean(first_quarter_nlls) - mean(last_quarter_nlls)`:
      - Strongly positive (`+0.3 .. +2.5`): coherent, structured, in-context learnable text.
      - Near zero or negative: repetitive boilerplate, random/noisy dumps, or unstructured lists.
    """
    arr = np.asarray(token_nlls, dtype=np.float64).ravel()
    if arr.size == 0:
        return 0.0, 0.0
    mean_nll = float(np.mean(arr))
    if arr.size < 4:
        return mean_nll, 0.0
    q = max(1, arr.size // 4)
    ic_drop = float(np.mean(arr[:q]) - np.mean(arr[-q:]))
    return mean_nll, ic_drop


def classify_quality_regime(nll: float, ic_drop: float, cfg: DistillConfig) -> str:
    """Classify a chunk into Goldilocks / Standard / Boilerplate / Incompressible."""
    if nll <= cfg.boilerplate_max_nll:
        return "Boilerplate"
    if nll >= cfg.incompressible_min_nll:
        return "Incompressible"
    if (
        cfg.goldilocks_min_nll <= nll <= cfg.goldilocks_max_nll
        and ic_drop >= cfg.goldilocks_min_ic_drop
    ):
        return "Goldilocks"
    return "Standard"


def compute_data_value(
    *,
    edu_score: float,
    nll: float,
    ic_drop: float,
    p_trivia: float = 0.0,
    regime: str = "Standard",
) -> float:
    """Compute composite data-value (`dv`) balancing educational signal, learnability, and noise.

    Typical range: roughly `-2.0` (boilerplate/spam) to `+2.7` (high-density reasoning/STEM/code).
    """
    # Centered educational quality (0..5 -> roughly -1.25 .. +1.25)
    edu_term = 0.55 * (edu_score - 2.5)
    # In-context learnability bonus (clamped so extreme spikes don't dominate)
    ic_term = 0.45 * max(-1.0, min(2.5, ic_drop))
    # Smooth Goldilocks NLL sweet-spot centered near 1.6 nats
    nll_dist = abs(nll - 1.6)
    nll_term = max(-1.0, 0.35 - 0.30 * max(0.0, nll_dist - 0.6))
    regime_bonus = {
        "Goldilocks": 0.25,
        "Standard": 0.0,
        "Boilerplate": -1.10,
        "Incompressible": -0.95,
    }.get(regime, 0.0)
    trivia_pen = -1.60 * max(0.0, min(1.0, p_trivia))
    return float(edu_term + ic_term + nll_term + regime_bonus + trivia_pen)


def compute_teacher_ceiling(
    shard: TopKLogitShard,
    *,
    split_name: str,
    total_utf8_bytes: int,
) -> TeacherCeilingMetrics:
    """Compute teacher NLL, BPB, top-1, and top-K accuracy ceiling from a sparse logit shard."""
    n = int(shard.token_ids.size)
    if n == 0:
        return TeacherCeilingMetrics(
            split_name=split_name,
            bytes_per_token=0.0,
            teacher_nats=0.0,
            teacher_bpb=0.0,
            teacher_top1_pct=0.0,
            teacher_topk_pct=0.0,
        )
    bpt = float(total_utf8_bytes) / float(n)
    mean_nats = float(np.mean(shard.token_nlls.astype(np.float64)))
    bpb = (mean_nats / math.log(2.0)) / max(bpt, 1e-9)
    top1_hits = shard.topk_ids[:, 0] == shard.token_ids
    topk_hits = np.any(shard.topk_ids == shard.token_ids[:, None], axis=1)
    return TeacherCeilingMetrics(
        split_name=split_name,
        bytes_per_token=round(bpt, 4),
        teacher_nats=round(mean_nats, 4),
        teacher_bpb=round(bpb, 4),
        teacher_top1_pct=round(100.0 * float(np.mean(top1_hits)), 2),
        teacher_topk_pct=round(100.0 * float(np.mean(topk_hits)), 2),
    )


@runtime_checkable
class TeacherSignalBackend(Protocol):
    """Protocol for an open-weight teacher scorer (vLLM, SGLang, JAX, HF, etc.)."""

    def score_batch(
        self,
        texts: Sequence[str],
        doc_ids: Sequence[str],
        source_dataset: str,
    ) -> list[TeacherSignalRow]:
        """Extract teacher NLL, IC-drop, edu/domain signals, and data value for a batch."""
        ...


def write_teacher_signals_parquet(path: Path, rows: Sequence[TeacherSignalRow]) -> ArtifactRef:
    """Persist teacher distillation signals as a typed Parquet table + SHA-256 `ArtifactRef`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "doc_id": [r.doc_id for r in rows],
            "chunk_idx": pa.array([r.chunk_idx for r in rows], type=pa.int32()),
            "text": [r.text for r in rows],
            "num_tokens": pa.array([r.num_tokens for r in rows], type=pa.int32()),
            "nll": pa.array([r.nll for r in rows], type=pa.float32()),
            "ic_drop": pa.array([r.ic_drop for r in rows], type=pa.float32()),
            "edu_score": pa.array([r.edu_score for r in rows], type=pa.float32()),
            "data_value": pa.array([r.data_value for r in rows], type=pa.float32()),
            "regime": [r.regime for r in rows],
            "content_type": [r.content_type for r in rows],
            "p_trivia": pa.array([r.p_trivia for r in rows], type=pa.float32()),
            "source_dataset": [r.source_dataset for r in rows],
        }
    )
    pq.write_table(table, path, compression="zstd")
    return ArtifactRef(
        name=path.name,
        uri=str(path),
        sha256=sha256_file(path),
        format="parquet",
        num_records=len(rows),
        num_tokens=sum(r.num_tokens for r in rows),
        size_bytes=path.stat().st_size,
    )


def read_teacher_signals_parquet(path: Path) -> list[TeacherSignalRow]:
    """Read teacher signal rows back from Parquet."""
    table = pq.read_table(path)
    cols: dict[str, list[Any]] = table.to_pydict()
    n = table.num_rows
    return [
        TeacherSignalRow(
            doc_id=str(cols["doc_id"][i]),
            chunk_idx=int(cols["chunk_idx"][i]),
            text=str(cols["text"][i]),
            num_tokens=int(cols["num_tokens"][i]),
            nll=float(cols["nll"][i]),
            ic_drop=float(cols["ic_drop"][i]),
            edu_score=float(cols["edu_score"][i]),
            data_value=float(cols["data_value"][i]),
            regime=str(cols["regime"][i]),
            content_type=str(cols["content_type"][i]),
            p_trivia=float(cols["p_trivia"][i]),
            source_dataset=str(cols["source_dataset"][i]),
        )
        for i in range(n)
    ]


def record_teacher_distillation(
    *,
    name: str,
    cfg: DistillConfig,
    inputs: Sequence[ArtifactRef],
    outputs: Sequence[ArtifactRef],
    parent_ids: Sequence[str] = (),
    ceilings: Sequence[TeacherCeilingMetrics] = (),
    ledger: ProvenanceLedger | None = None,
) -> tuple[ProvenanceRecord, ProvenanceLedger | None]:
    """Emit a cryptographic `teacher_distill` provenance record and optionally append to a ledger."""
    metrics: dict[str, Any] = {
        "top_k": cfg.top_k,
        "total_output_tokens": sum(a.num_tokens for a in outputs),
        "total_output_records": sum(a.num_records for a in outputs),
    }
    if ceilings:
        metrics["teacher_ceilings"] = {c.split_name: c.to_dict() for c in ceilings}

    rec = make_provenance_record(
        stage=ProvenanceStage.TEACHER_DISTILL,
        name=name,
        parent_ids=tuple(parent_ids),
        model_refs=(
            ModelRef(
                model_id=cfg.teacher_model_id,
                revision=cfg.teacher_revision,
                role="teacher",
            ),
            ModelRef(model_id=cfg.tokenizer_id, role="tokenizer"),
        ),
        config_snapshot=cfg.to_dict(),
        inputs=tuple(inputs),
        outputs=tuple(outputs),
        metrics=metrics,
    )
    new_ledger = ledger.append(rec) if ledger is not None else None
    return rec, new_ledger
