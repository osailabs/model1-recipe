"""The Corpus Sluice Box: sift, deduplicate, score, and route raw corpora into curated Parquet shards.

Every sluice run:
  1. Streams raw JSONL / Parquet / plain-text inputs.
  2. Separates deterministic eval-holdout documents BEFORE scoring (zero eval contamination).
  3. Runs exact BLAKE2b + MinHash LSH near-deduplication (`dedup.py`).
  4. Scores chunks with any `CorpusScorer` (distilled JAX classifier or external teacher).
  5. Assigns `Tier S`, `Tier A`, or `DROP` based on explicit quality/regime/trivia thresholds.
  6. Writes ZSTD-compressed curated Parquet shards + a rich `CurationReport` + a cryptographic
     `sluice_curate` `ProvenanceRecord`.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from model1.common.config import BaseConfig
from model1.data.classifier import ChunkScore, CorpusScorer, QualityTier
from model1.data.dedup import DedupConfig, SluiceDeduplicator
from model1.data.provenance import (
    ArtifactRef,
    ProvenanceLedger,
    ProvenanceRecord,
    ProvenanceStage,
    make_provenance_record,
    sha256_file,
)


@dataclass(frozen=True)
class SluiceConfig(BaseConfig):
    """Declarative thresholds & shard settings for sifting a raw corpus."""

    dataset_name: str = "raw_corpus"
    domain: str = "general"
    license: str = "unknown"
    text_column: str = "text"
    doc_id_column: str = "doc_id"
    min_chars: int = 80
    max_chars: int = 200_000
    chunk_chars: int = 4096
    # Deterministic eval holdout: doc hash mod `eval_holdout_mod == 0` is routed to eval holdout
    eval_holdout_mod: int = 0  # 0 disables holdout; e.g. 100 reserves 1% strictly out of train
    dedup: DedupConfig = field(default_factory=DedupConfig)
    # Tier thresholds
    tier_s_min_dv: float = 1.35
    tier_s_min_edu: float = 3.80
    tier_a_min_dv: float = 0.55
    tier_a_min_edu: float = 2.60
    max_p_trivia: float = 0.45
    exclude_regimes: tuple[str, ...] = ("Boilerplate", "Incompressible")
    # Output sharding & scoring batch size
    score_batch_size: int = 64
    max_rows_per_shard: int = 50_000
    audit_sample_count: int = 3


@dataclass(frozen=True)
class CurationReport(BaseConfig):
    """Structured telemetry emitted after every sluice-box curation run."""

    dataset_name: str
    domain: str
    raw_documents: int
    skipped_length: int
    held_out_eval_docs: int
    deduped_exact: int
    deduped_near: int
    chunks_scored: int
    kept_tier_s: int
    kept_tier_a: int
    dropped_quality: int
    keep_rate_pct: float
    mean_edu_all: float
    mean_edu_kept: float
    mean_dv_all: float
    mean_dv_kept: float
    mean_nll_kept: float
    mean_ic_drop_kept: float
    regime_pct: dict[str, float] = field(default_factory=dict)
    ctype_pct: dict[str, float] = field(default_factory=dict)
    n_parquet_shards: int = 0
    top_samples: tuple[str, ...] = field(default_factory=tuple)
    bottom_samples: tuple[str, ...] = field(default_factory=tuple)


def assign_quality_tier(score: ChunkScore, cfg: SluiceConfig) -> QualityTier:
    """Assign `Tier S`, `Tier A`, or `DROP` from a chunk's predicted scores."""
    if score.regime.value in cfg.exclude_regimes or score.p_trivia > cfg.max_p_trivia:
        return QualityTier.DROP
    if score.data_value >= cfg.tier_s_min_dv and score.edu_score >= cfg.tier_s_min_edu:
        return QualityTier.TIER_S
    if score.data_value >= cfg.tier_a_min_dv and score.edu_score >= cfg.tier_a_min_edu:
        return QualityTier.TIER_A
    return QualityTier.DROP


def _iter_raw_documents(
    paths: Sequence[Path],
    text_column: str,
    doc_id_column: str,
) -> Iterator[tuple[str, str]]:
    """Yield `(doc_id, text)` across JSONL, Parquet, or plain-text files."""
    seq_idx = 0
    for path in paths:
        suf = path.suffix.lower()
        if suf in (".jsonl", ".ndjson"):
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    text = str(obj.get(text_column, ""))
                    doc_id = str(obj.get(doc_id_column, f"{path.stem}:{seq_idx}"))
                    seq_idx += 1
                    yield doc_id, text
        elif suf == ".parquet":
            table = pq.read_table(path)
            names = set(table.column_names)
            if text_column not in names:
                raise ValueError(f"Column {text_column!r} not found in {path}")
            texts = table[text_column].to_pylist()
            doc_ids = (
                table[doc_id_column].to_pylist()
                if doc_id_column in names
                else [f"{path.stem}:{seq_idx + i}" for i in range(len(texts))]
            )
            for did, txt in zip(doc_ids, texts, strict=True):
                seq_idx += 1
                yield str(did), "" if txt is None else str(txt)
        else:
            text = path.read_text(encoding="utf-8")
            yield f"{path.stem}:{seq_idx}", text
            seq_idx += 1


def _chunk_text(text: str, chunk_chars: int) -> list[str]:
    if len(text) <= chunk_chars:
        return [text]
    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + chunk_chars)
        if end < n:
            split_at = text.rfind("\n", start + chunk_chars // 2, end)
            if split_at == -1:
                split_at = text.rfind(" ", start + chunk_chars // 2, end)
            if split_at != -1:
                end = split_at
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        start = end if end > start else start + chunk_chars
    return chunks


def _is_eval_holdout(doc_id: str, holdout_mod: int) -> bool:
    if holdout_mod <= 0:
        return False
    h = int.from_bytes(hashlib.blake2b(doc_id.encode("utf-8"), digest_size=8).digest(), "little")
    return (h % holdout_mod) == 0


def _write_curated_parquet_shard(path: Path, rows: list[dict[str, Any]], split: str) -> ArtifactRef:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "doc_id": [r["doc_id"] for r in rows],
            "chunk_idx": pa.array([r["chunk_idx"] for r in rows], type=pa.int32()),
            "text": [r["text"] for r in rows],
            "domain": [r["domain"] for r in rows],
            "source_dataset": [r["source_dataset"] for r in rows],
            "tier": [r["tier"] for r in rows],
            "edu_score": pa.array([r["edu_score"] for r in rows], type=pa.float32()),
            "data_value": pa.array([r["data_value"] for r in rows], type=pa.float32()),
            "nll": pa.array([r["nll"] for r in rows], type=pa.float32()),
            "ic_drop": pa.array([r["ic_drop"] for r in rows], type=pa.float32()),
            "p_trivia": pa.array([r["p_trivia"] for r in rows], type=pa.float32()),
            "content_type": [r["content_type"] for r in rows],
            "regime": [r["regime"] for r in rows],
        }
    )
    pq.write_table(table, path, compression="zstd")
    est_tokens = sum(max(1, len(r["text"]) // 4) for r in rows)
    return ArtifactRef(
        name=path.name,
        uri=str(path),
        sha256=sha256_file(path),
        format="parquet",
        num_records=len(rows),
        num_tokens=est_tokens,
        size_bytes=path.stat().st_size,
        split=split,
    )


def run_sluice(
    input_paths: Sequence[Path],
    output_dir: Path,
    cfg: SluiceConfig,
    scorer: CorpusScorer,
    *,
    parent_ids: Sequence[str] = (),
    ledger: ProvenanceLedger | None = None,
) -> tuple[CurationReport, list[ArtifactRef], ProvenanceRecord, ProvenanceLedger | None]:
    """Run the full sluice box over raw files, emitting curated Parquet shards & provenance."""
    output_dir.mkdir(parents=True, exist_ok=True)
    deduper = SluiceDeduplicator(cfg.dedup)

    input_refs = tuple(
        ArtifactRef(
            name=p.name,
            uri=str(p),
            sha256=sha256_file(p),
            format=p.suffix.lstrip(".").lower() or "txt",
            size_bytes=p.stat().st_size,
            license=cfg.license,
        )
        for p in input_paths
    )

    raw_docs = 0
    skipped_len = 0
    held_out_docs = 0
    pending_chunks: list[tuple[str, int, str]] = []
    eval_rows: list[dict[str, Any]] = []

    for doc_id, text in _iter_raw_documents(input_paths, cfg.text_column, cfg.doc_id_column):
        raw_docs += 1
        if len(text) < cfg.min_chars or len(text) > cfg.max_chars:
            skipped_len += 1
            continue
        if _is_eval_holdout(doc_id, cfg.eval_holdout_mod):
            held_out_docs += 1
            eval_rows.append(
                {
                    "doc_id": doc_id,
                    "chunk_idx": 0,
                    "text": text,
                    "domain": cfg.domain,
                    "source_dataset": cfg.dataset_name,
                    "tier": "EVAL",
                    "edu_score": 0.0,
                    "data_value": 0.0,
                    "nll": 0.0,
                    "ic_drop": 0.0,
                    "p_trivia": 0.0,
                    "content_type": "EvalHoldout",
                    "regime": "EvalHoldout",
                }
            )
            continue

        is_dup, _ = deduper.check_and_add(text)
        if is_dup:
            continue

        for c_idx, chunk in enumerate(_chunk_text(text, cfg.chunk_chars)):
            if len(chunk) >= cfg.min_chars:
                pending_chunks.append((doc_id, c_idx, chunk))

    # Score chunks in batches
    kept_rows: list[dict[str, Any]] = []
    all_audit: list[tuple[float, str]] = []
    edu_all_sum = 0.0
    dv_all_sum = 0.0
    edu_kept_sum = 0.0
    dv_kept_sum = 0.0
    nll_kept_sum = 0.0
    ic_kept_sum = 0.0
    kept_s = 0
    kept_a = 0
    dropped = 0
    regime_counts: Counter[str] = Counter()
    ctype_counts: Counter[str] = Counter()

    for start in range(0, len(pending_chunks), cfg.score_batch_size):
        batch = pending_chunks[start : start + cfg.score_batch_size]
        scores = scorer.score_texts([c[2] for c in batch])
        for (doc_id, c_idx, chunk_txt), sc in zip(batch, scores, strict=True):
            tier = assign_quality_tier(sc, cfg)
            edu_all_sum += sc.edu_score
            dv_all_sum += sc.data_value
            regime_counts[sc.regime.value] += 1
            ctype_counts[sc.content_type.value] += 1

            preview = chunk_txt.replace("\n", " ")[:120]
            all_audit.append(
                (
                    sc.data_value,
                    f"DV={sc.data_value:+.2f} Edu={sc.edu_score:.2f} NLL={sc.nll:.2f} "
                    f"IC={sc.ic_drop:+.2f} [{sc.content_type.value}/{tier.value}] | {preview}",
                )
            )
            if tier == QualityTier.DROP:
                dropped += 1
                continue
            if tier == QualityTier.TIER_S:
                kept_s += 1
            else:
                kept_a += 1
            edu_kept_sum += sc.edu_score
            dv_kept_sum += sc.data_value
            nll_kept_sum += sc.nll
            ic_kept_sum += sc.ic_drop
            kept_rows.append(
                {
                    "doc_id": doc_id,
                    "chunk_idx": c_idx,
                    "text": chunk_txt,
                    "domain": cfg.domain,
                    "source_dataset": cfg.dataset_name,
                    "tier": tier.value,
                    "edu_score": sc.edu_score,
                    "data_value": sc.data_value,
                    "nll": sc.nll,
                    "ic_drop": sc.ic_drop,
                    "p_trivia": sc.p_trivia,
                    "content_type": sc.content_type.value,
                    "regime": sc.regime.value,
                }
            )

    # Write curated train Parquet shards (and optional reserved eval holdout Parquet)
    output_refs: list[ArtifactRef] = []
    shard_idx = 0
    for start in range(0, len(kept_rows), cfg.max_rows_per_shard):
        shard_rows = kept_rows[start : start + cfg.max_rows_per_shard]
        shard_path = output_dir / f"{cfg.dataset_name}_curated_{shard_idx:04d}.parquet"
        output_refs.append(_write_curated_parquet_shard(shard_path, shard_rows, split="train"))
        shard_idx += 1

    if eval_rows:
        eval_path = output_dir / f"{cfg.dataset_name}_eval_holdout.parquet"
        output_refs.append(_write_curated_parquet_shard(eval_path, eval_rows, split="eval"))

    n_scored = len(pending_chunks)
    n_kept = kept_s + kept_a
    all_audit.sort(key=lambda item: item[0], reverse=True)
    k_aud = cfg.audit_sample_count
    top_samples = tuple(item[1] for item in all_audit[:k_aud])
    bottom_samples = tuple(item[1] for item in reversed(all_audit[-k_aud:])) if all_audit else ()

    report = CurationReport(
        dataset_name=cfg.dataset_name,
        domain=cfg.domain,
        raw_documents=raw_docs,
        skipped_length=skipped_len,
        held_out_eval_docs=held_out_docs,
        deduped_exact=deduper.exact_dups,
        deduped_near=deduper.near_dups,
        chunks_scored=n_scored,
        kept_tier_s=kept_s,
        kept_tier_a=kept_a,
        dropped_quality=dropped,
        keep_rate_pct=round(100.0 * n_kept / max(1, n_scored), 2),
        mean_edu_all=round(edu_all_sum / max(1, n_scored), 3),
        mean_edu_kept=round(edu_kept_sum / max(1, n_kept), 3),
        mean_dv_all=round(dv_all_sum / max(1, n_scored), 3),
        mean_dv_kept=round(dv_kept_sum / max(1, n_kept), 3),
        mean_nll_kept=round(nll_kept_sum / max(1, n_kept), 3),
        mean_ic_drop_kept=round(ic_kept_sum / max(1, n_kept), 3),
        regime_pct={
            k: round(100.0 * v / max(1, n_scored), 2) for k, v in sorted(regime_counts.items())
        },
        ctype_pct={
            k: round(100.0 * v / max(1, n_scored), 2) for k, v in sorted(ctype_counts.items())
        },
        n_parquet_shards=shard_idx,
        top_samples=top_samples,
        bottom_samples=bottom_samples,
    )

    report_path = output_dir / f"{cfg.dataset_name}_curation_report.json"
    report_path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")

    rec = make_provenance_record(
        stage=ProvenanceStage.SLUICE_CURATE,
        name=f"sluice:{cfg.dataset_name}",
        parent_ids=tuple(parent_ids),
        model_refs=(scorer.model_ref,),
        config_snapshot=cfg.to_dict(),
        inputs=input_refs,
        outputs=tuple(output_refs),
        metrics=report.to_dict(),
    )
    new_ledger = ledger.append(rec) if ledger is not None else None
    return report, output_refs, rec, new_ledger
