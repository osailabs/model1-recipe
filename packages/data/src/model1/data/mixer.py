"""Curriculum Corpus Mixer & Training Shard Packer (Mixed Parquet + Packed Binary Tokens).

Organizes curated Parquet shards from multiple domains into reproducible training corpora:
  - Supports Stage 1 (broad pretrain: Tier S + Tier A) and Stage 2 (annealing / midtrain:
    `tier_s_only=True`, optional `stitch_long=True` re-joining adjacent chunks of the same doc).
  - Enforces target domain ratios, max-epoch caps, and deterministic seeded interleaving.
  - Emits BOTH mixed Parquet shards (for inspection, HF release on OSAILABS, and future
    re-tokenization) AND/OR packed `uint16`/`uint32` `.bin` token shards with EOD markers.
  - Produces a `MixerReport`, a `model1.common.manifest.DataManifest`, and a cryptographic
    `mix_pack` `ProvenanceRecord` linked directly to upstream curated artifacts.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from model1.common.config import BaseConfig
from model1.common.manifest import DataManifest, ShardEntry
from model1.data.provenance import (
    ArtifactRef,
    ModelRef,
    ProvenanceLedger,
    ProvenanceRecord,
    ProvenanceStage,
    make_provenance_record,
    sha256_file,
)


@runtime_checkable
class TokenizerProtocol(Protocol):
    """Minimal tokenizer interface used by the shard packer."""

    tokenizer_id: str
    vocab_size: int
    eod_id: int

    def encode(self, text: str) -> list[int]:
        """Encode text into integer token IDs."""
        ...


class ByteFallbackTokenizer:
    """Zero-dependency deterministic UTF-8 byte tokenizer (`vocab_size=257`, `eod_id=256`).

    Useful for unit tests, byte-level experiments, and dry-runs when no BPE model is loaded.
    """

    def __init__(self, tokenizer_id: str = "model1-utf8-byte-v0", eod_id: int = 256) -> None:
        self.tokenizer_id = tokenizer_id
        self.eod_id = eod_id
        self.vocab_size = eod_id + 1

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))


@dataclass(frozen=True)
class DomainMixSpec(BaseConfig):
    """One curated domain input participating in a mixed training stage."""

    name: str
    parquet_paths: tuple[str, ...] = field(default_factory=tuple)
    weight: float = 1.0
    max_epochs: float = 4.0
    provenance_parent_id: str | None = None

    def __post_init__(self) -> None:
        if self.weight <= 0:
            raise ValueError(f"DomainMixSpec {self.name!r} weight must be > 0, got {self.weight}")
        if self.max_epochs <= 0:
            raise ValueError(f"DomainMixSpec {self.name!r} max_epochs must be > 0")


@dataclass(frozen=True)
class StageMixConfig(BaseConfig):
    """Declarative configuration for mixing & packing a training stage."""

    stage_name: str = "stage1"  # stage1 | stage2 | posttrain
    tokenizer_id: str = "OSAILABS/model1-tokenizer-v0"
    vocab_size: int = 65536
    eod_id: int = 65504
    token_dtype: str = "uint16"  # uint16 | uint32
    tier_s_only: bool = False
    stitch_long: bool = False  # Re-join sequential chunks from identical doc_id for long-context
    target_total_tokens: int = 1_000_000
    tokens_per_bin_shard: int = 500_000
    max_docs_per_parquet_shard: int = 25_000
    emit_parquet: bool = True
    emit_packed_bin: bool = True
    seed: int = 42
    domains: tuple[DomainMixSpec, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.token_dtype not in ("uint16", "uint32"):
            raise ValueError(f"Unsupported token_dtype={self.token_dtype!r}")
        if self.token_dtype == "uint16" and self.vocab_size > 65536:
            raise ValueError("uint16 token_dtype requires vocab_size <= 65536")
        if self.target_total_tokens <= 0 or self.tokens_per_bin_shard <= 0:
            raise ValueError("target_total_tokens and tokens_per_bin_shard must be > 0")


@dataclass(frozen=True)
class MixerReport(BaseConfig):
    """Summary metrics for a mixed & packed training stage."""

    stage_name: str
    tokenizer_id: str
    vocab_size: int
    token_dtype: str
    eod_id: int
    tier_s_only: bool
    stitch_long: bool
    total_documents: int
    total_tokens: int
    n_parquet_shards: int
    n_bin_shards: int
    doc_len_tokens: dict[str, int] = field(default_factory=dict)
    domain_actual_pct: dict[str, float] = field(default_factory=dict)
    domain_tokens: dict[str, int] = field(default_factory=dict)
    domain_epochs_touched: dict[str, float] = field(default_factory=dict)
    parquet_shards: tuple[str, ...] = field(default_factory=tuple)
    bin_shards: tuple[str, ...] = field(default_factory=tuple)


def _load_domain_records(
    spec: DomainMixSpec,
    *,
    tier_s_only: bool,
    stitch_long: bool,
    base_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], list[ArtifactRef]]:
    records: list[dict[str, Any]] = []
    input_refs: list[ArtifactRef] = []

    for raw_uri in spec.parquet_paths:
        p = Path(raw_uri)
        if not p.is_absolute() and base_dir is not None:
            p = base_dir / p
        table = pq.read_table(p)
        cols = table.to_pydict()
        n = table.num_rows
        input_refs.append(
            ArtifactRef(
                name=p.name,
                uri=str(p),
                sha256=sha256_file(p),
                format="parquet",
                num_records=n,
                size_bytes=p.stat().st_size,
            )
        )
        for i in range(n):
            tier = str(cols.get("tier", ["A"] * n)[i])
            if tier == "EVAL" or tier == "DROP":
                continue
            if tier_s_only and tier != "S":
                continue
            records.append(
                {
                    "doc_id": str(cols.get("doc_id", [f"{spec.name}:{i}"] * n)[i]),
                    "chunk_idx": int(cols.get("chunk_idx", [0] * n)[i]),
                    "text": str(cols["text"][i]),
                    "domain": spec.name,
                    "source_dataset": str(cols.get("source_dataset", [spec.name] * n)[i]),
                    "tier": tier,
                    "edu_score": float(cols.get("edu_score", [0.0] * n)[i]),
                    "data_value": float(cols.get("data_value", [0.0] * n)[i]),
                    "content_type": str(cols.get("content_type", ["Unknown"] * n)[i]),
                }
            )

    if stitch_long and records:
        grouped: dict[str, list[dict[str, Any]]] = {}
        order_keys: list[str] = []
        for rec in records:
            did = rec["doc_id"]
            if did not in grouped:
                grouped[did] = []
                order_keys.append(did)
            grouped[did].append(rec)

        stitched: list[dict[str, Any]] = []
        for did in order_keys:
            parts = sorted(grouped[did], key=lambda r: r["chunk_idx"])
            first = dict(parts[0])
            if len(parts) > 1:
                first["text"] = "\n".join(p["text"] for p in parts)
                first["edu_score"] = sum(p["edu_score"] for p in parts) / len(parts)
                first["data_value"] = sum(p["data_value"] for p in parts) / len(parts)
            stitched.append(first)
        records = stitched

    return records, input_refs


def _write_mixed_parquet(path: Path, docs: list[dict[str, Any]]) -> ArtifactRef:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "doc_id": [d["doc_id"] for d in docs],
            "text": [d["text"] for d in docs],
            "domain": [d["domain"] for d in docs],
            "source_dataset": [d["source_dataset"] for d in docs],
            "tier": [d["tier"] for d in docs],
            "edu_score": pa.array([d["edu_score"] for d in docs], type=pa.float32()),
            "data_value": pa.array([d["data_value"] for d in docs], type=pa.float32()),
            "content_type": [d["content_type"] for d in docs],
            "num_tokens": pa.array([d["num_tokens"] for d in docs], type=pa.int32()),
        }
    )
    pq.write_table(table, path, compression="zstd")
    return ArtifactRef(
        name=path.name,
        uri=str(path),
        sha256=sha256_file(path),
        format="parquet",
        num_records=len(docs),
        num_tokens=sum(int(d["num_tokens"]) for d in docs),
        size_bytes=path.stat().st_size,
    )


def _write_bin_shard(path: Path, tokens: list[int], token_dtype: str) -> tuple[ArtifactRef, ShardEntry]:
    path.parent.mkdir(parents=True, exist_ok=True)
    np_dt = np.uint16 if token_dtype == "uint16" else np.uint32
    arr = np.asarray(tokens, dtype=np_dt)
    arr.tofile(path)
    digest = sha256_file(path)
    size_bytes = path.stat().st_size
    fmt = "bin_u16" if token_dtype == "uint16" else "bin_u32"
    art = ArtifactRef(
        name=path.name,
        uri=str(path),
        sha256=digest,
        format=fmt,
        num_records=1,
        num_tokens=int(arr.size),
        size_bytes=size_bytes,
    )
    entry = ShardEntry(
        uri=str(path),
        sha256=digest,
        num_tokens=int(arr.size),
        size_bytes=size_bytes,
    )
    return art, entry


def run_mixer(
    cfg: StageMixConfig,
    output_dir: Path,
    tokenizer: TokenizerProtocol | None = None,
    *,
    base_dir: Path | None = None,
    parent_ids: Sequence[str] = (),
    ledger: ProvenanceLedger | None = None,
) -> tuple[MixerReport, DataManifest, ProvenanceRecord, ProvenanceLedger | None]:
    """Mix curated Parquet domains into training Parquet shards and/or packed binary token shards."""
    if not cfg.domains:
        raise ValueError("StageMixConfig.domains must not be empty")

    tok = tokenizer if tokenizer is not None else ByteFallbackTokenizer(cfg.tokenizer_id, cfg.eod_id)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)

    # Load and shuffle each domain pool
    domain_pools: dict[str, list[dict[str, Any]]] = {}
    domain_cursors: dict[str, int] = {}
    domain_epochs: dict[str, int] = {}
    domain_tokens: dict[str, int] = {}
    domain_max_epochs: dict[str, float] = {}
    input_refs: list[ArtifactRef] = []
    all_parent_ids: list[str] = list(parent_ids)

    for spec in cfg.domains:
        recs, refs = _load_domain_records(
            spec,
            tier_s_only=cfg.tier_s_only,
            stitch_long=cfg.stitch_long,
            base_dir=base_dir,
        )
        input_refs.extend(refs)
        if spec.provenance_parent_id and spec.provenance_parent_id not in all_parent_ids:
            all_parent_ids.append(spec.provenance_parent_id)
        if not recs:
            continue
        order = rng.permutation(len(recs))
        domain_pools[spec.name] = [recs[int(i)] for i in order]
        domain_cursors[spec.name] = 0
        domain_epochs[spec.name] = 0
        domain_tokens[spec.name] = 0
        domain_max_epochs[spec.name] = spec.max_epochs

    if not domain_pools:
        raise ValueError("No eligible documents found across configured domains")

    active_specs = [s for s in cfg.domains if s.name in domain_pools]
    total_w = sum(s.weight for s in active_specs)
    target_frac = {s.name: s.weight / total_w for s in active_specs}

    mixed_docs: list[dict[str, Any]] = []
    doc_lens: list[int] = []
    bin_buffer: list[int] = []
    output_artifacts: list[ArtifactRef] = []
    manifest_shards: list[ShardEntry] = []
    parquet_names: list[str] = []
    bin_names: list[str] = []
    total_tokens = 0

    def _flush_bin_shard(buf: list[int]) -> None:
        idx = len(bin_names)
        bpath = output_dir / f"{cfg.stage_name}_{idx:04d}.bin"
        art, entry = _write_bin_shard(bpath, buf, cfg.token_dtype)
        output_artifacts.append(art)
        manifest_shards.append(entry)
        bin_names.append(bpath.name)

    # Deterministic deficit-tracking mixer (matches target token proportions cleanly!)
    while total_tokens < cfg.target_total_tokens:
        eligible = [
            s.name
            for s in active_specs
            if (domain_epochs[s.name] + domain_cursors[s.name] / len(domain_pools[s.name]))
            < domain_max_epochs[s.name]
        ]
        if not eligible:
            break

        # Pick domain with largest positive deficit relative to target_frac
        denom = max(1, total_tokens)
        chosen = max(
            eligible,
            key=lambda name: target_frac[name] - (domain_tokens[name] / denom),
        )
        pool = domain_pools[chosen]
        cur = domain_cursors[chosen]
        doc = dict(pool[cur])
        cur += 1
        if cur >= len(pool):
            domain_epochs[chosen] += 1
            order = rng.permutation(len(pool))
            domain_pools[chosen] = [pool[int(i)] for i in order]
            cur = 0
        domain_cursors[chosen] = cur

        toks = tok.encode(doc["text"])
        if not toks:
            continue
        tok_with_eod = [*toks, tok.eod_id]
        n_t = len(tok_with_eod)
        doc["num_tokens"] = n_t
        mixed_docs.append(doc)
        doc_lens.append(n_t)
        domain_tokens[chosen] += n_t
        total_tokens += n_t

        if cfg.emit_packed_bin:
            bin_buffer.extend(tok_with_eod)
            while len(bin_buffer) >= cfg.tokens_per_bin_shard:
                _flush_bin_shard(bin_buffer[: cfg.tokens_per_bin_shard])
                bin_buffer = bin_buffer[cfg.tokens_per_bin_shard :]

    if cfg.emit_packed_bin and bin_buffer:
        _flush_bin_shard(bin_buffer)

    if cfg.emit_parquet and mixed_docs:
        for start in range(0, len(mixed_docs), cfg.max_docs_per_parquet_shard):
            idx = len(parquet_names)
            ppath = output_dir / f"{cfg.stage_name}_mixed_{idx:04d}.parquet"
            art = _write_mixed_parquet(ppath, mixed_docs[start : start + cfg.max_docs_per_parquet_shard])
            output_artifacts.append(art)
            parquet_names.append(ppath.name)
            if not cfg.emit_packed_bin:
                manifest_shards.append(
                    ShardEntry(
                        uri=str(ppath),
                        sha256=art.sha256,
                        num_tokens=art.num_tokens,
                        num_documents=art.num_records,
                        size_bytes=art.size_bytes,
                    )
                )

    dl_arr = np.asarray(doc_lens, dtype=np.int64) if doc_lens else np.zeros((1,), dtype=np.int64)
    doc_len_stats = {
        "p10": int(np.percentile(dl_arr, 10)),
        "p50": int(np.percentile(dl_arr, 50)),
        "p90": int(np.percentile(dl_arr, 90)),
        "p99": int(np.percentile(dl_arr, 99)),
        "max": int(np.max(dl_arr)),
    }

    report = MixerReport(
        stage_name=cfg.stage_name,
        tokenizer_id=tok.tokenizer_id,
        vocab_size=tok.vocab_size,
        token_dtype=cfg.token_dtype,
        eod_id=tok.eod_id,
        tier_s_only=cfg.tier_s_only,
        stitch_long=cfg.stitch_long,
        total_documents=len(mixed_docs),
        total_tokens=total_tokens,
        n_parquet_shards=len(parquet_names),
        n_bin_shards=len(bin_names),
        doc_len_tokens=doc_len_stats,
        domain_actual_pct={
            k: round(100.0 * v / max(1, total_tokens), 2) for k, v in domain_tokens.items()
        },
        domain_tokens=dict(domain_tokens),
        domain_epochs_touched={
            k: round(domain_epochs[k] + domain_cursors[k] / len(domain_pools[k]), 3)
            for k in domain_pools
        },
        parquet_shards=tuple(parquet_names),
        bin_shards=tuple(bin_names),
    )

    manifest = DataManifest(
        name=f"{cfg.stage_name}-mixed",
        version="v1",
        tokenizer_id=tok.tokenizer_id,
        format="npy_bin" if cfg.emit_packed_bin else "parquet",
        shards=tuple(manifest_shards),
    )

    (output_dir / f"{cfg.stage_name}_mixer_report.json").write_text(
        json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / f"{cfg.stage_name}_manifest.yaml").write_text(
        manifest.to_yaml(), encoding="utf-8"
    )

    rec = make_provenance_record(
        stage=ProvenanceStage.MIX_PACK,
        name=f"mix:{cfg.stage_name}",
        parent_ids=tuple(all_parent_ids),
        model_refs=(ModelRef(model_id=tok.tokenizer_id, role="tokenizer"),),
        config_snapshot=cfg.to_dict(),
        inputs=tuple(input_refs),
        outputs=tuple(output_artifacts),
        metrics=report.to_dict(),
    )
    new_ledger = ledger.append(rec) if ledger is not None else None
    return report, manifest, rec, new_ledger
