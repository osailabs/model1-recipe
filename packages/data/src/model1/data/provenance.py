"""Tamper-evident cryptographic provenance DAG for the model1 data pipeline.

Tracks every step from raw source corpora through teacher logit distillation, classifier
training, sluice-box deduplication/filtering, and curriculum mixing/packing into final
training shards (Parquet & packed binary tokens) and Hugging Face releases on `OSAILABS`.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from model1.common.checkpoint import DEFAULT_HF_ORG
from model1.common.config import BaseConfig

PROVENANCE_SCHEMA_VERSION = "model1.provenance.v1"


class ProvenanceStage(StrEnum):
    """Canonical pipeline stages in the corpus lineage DAG."""

    RAW_SOURCE = "raw_source"
    TEACHER_DISTILL = "teacher_distill"
    CLASSIFIER_TRAIN = "classifier_train"
    SLUICE_CURATE = "sluice_curate"
    MIX_PACK = "mix_pack"


def sha256_file(path: Path, chunk_bytes: int = 1 << 20) -> str:
    """Compute hex SHA-256 checksum of a file on disk."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            digest.update(buf)
    return digest.hexdigest()


def sha256_canonical_json(payload: Any) -> str:
    """Deterministic SHA-256 digest of a JSON-serializable object."""
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )
    return hashlib.sha256(raw).hexdigest()


def current_git_sha(cwd: Path | None = None) -> str:
    """Best-effort current git commit SHA (returns 'unknown' outside a git checkout)."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return res.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


@dataclass(frozen=True)
class ArtifactRef(BaseConfig):
    """Content-addressed reference to an input or output dataset/shard artifact."""

    name: str
    uri: str
    sha256: str
    format: str = "parquet"  # parquet | jsonl | bin_u16 | bin_u32 | logit_npz | ckpt_npz
    num_records: int = 0
    num_tokens: int = 0
    size_bytes: int = 0
    license: str = "unknown"
    split: str = "train"


@dataclass(frozen=True)
class ModelRef(BaseConfig):
    """Reference to a teacher or classifier model used to produce or score data."""

    model_id: str  # e.g. "Qwen/Qwen4-32B-FP8" or "OSAILABS/model1-sluice-classifier-v1"
    revision: str = "main"
    weights_sha256: str = ""
    role: str = "teacher"  # teacher | classifier | tokenizer


@dataclass(frozen=True)
class ProvenanceRecord(BaseConfig):
    """Immutable, content-addressed node in the data curation lineage graph."""

    record_id: str
    stage: ProvenanceStage
    name: str
    created_at_utc: str
    schema_version: str = PROVENANCE_SCHEMA_VERSION
    parent_ids: tuple[str, ...] = field(default_factory=tuple)
    code_git_sha: str = "unknown"
    model_refs: tuple[ModelRef, ...] = field(default_factory=tuple)
    config_sha256: str = ""
    config_snapshot: dict[str, Any] = field(default_factory=dict)
    inputs: tuple[ArtifactRef, ...] = field(default_factory=tuple)
    outputs: tuple[ArtifactRef, ...] = field(default_factory=tuple)
    metrics: dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def canonical_payload(self) -> dict[str, Any]:
        """Payload hashed to derive `record_id` (excludes `record_id` itself)."""
        d = self.to_dict()
        d.pop("record_id", None)
        return d

    def expected_record_id(self) -> str:
        return f"{self.stage.value}:{sha256_canonical_json(self.canonical_payload())[:16]}"

    def verify_digest(self) -> bool:
        return self.record_id == self.expected_record_id()


def make_provenance_record(
    *,
    stage: ProvenanceStage,
    name: str,
    parent_ids: tuple[str, ...] = (),
    model_refs: tuple[ModelRef, ...] = (),
    config_snapshot: dict[str, Any] | None = None,
    inputs: tuple[ArtifactRef, ...] = (),
    outputs: tuple[ArtifactRef, ...] = (),
    metrics: dict[str, Any] | None = None,
    notes: str = "",
    code_git_sha: str | None = None,
    created_at_utc: str | None = None,
) -> ProvenanceRecord:
    """Create a newly hashed, immutable `ProvenanceRecord`."""
    snap = dict(config_snapshot) if config_snapshot is not None else {}
    cfg_hash = sha256_canonical_json(snap) if snap else ""
    ts = (
        created_at_utc
        if created_at_utc is not None
        else datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    git_sha = current_git_sha() if code_git_sha is None else code_git_sha

    draft = ProvenanceRecord(
        record_id="",
        stage=stage,
        name=name,
        created_at_utc=ts,
        parent_ids=tuple(parent_ids),
        code_git_sha=git_sha,
        model_refs=tuple(model_refs),
        config_sha256=cfg_hash,
        config_snapshot=snap,
        inputs=tuple(inputs),
        outputs=tuple(outputs),
        metrics=dict(metrics) if metrics is not None else {},
        notes=notes,
    )
    rid = draft.expected_record_id()
    return ProvenanceRecord(
        record_id=rid,
        stage=draft.stage,
        name=draft.name,
        created_at_utc=draft.created_at_utc,
        schema_version=draft.schema_version,
        parent_ids=draft.parent_ids,
        code_git_sha=draft.code_git_sha,
        model_refs=draft.model_refs,
        config_sha256=draft.config_sha256,
        config_snapshot=draft.config_snapshot,
        inputs=draft.inputs,
        outputs=draft.outputs,
        metrics=draft.metrics,
        notes=draft.notes,
    )


@dataclass(frozen=True)
class ProvenanceLedger(BaseConfig):
    """Persistent, verifiable lineage ledger storing an ordered DAG of provenance records."""

    ledger_name: str = "model1-corpus-ledger"
    hf_org: str = DEFAULT_HF_ORG
    schema_version: str = PROVENANCE_SCHEMA_VERSION
    records: tuple[ProvenanceRecord, ...] = field(default_factory=tuple)

    def by_id(self) -> dict[str, ProvenanceRecord]:
        return {r.record_id: r for r in self.records}

    def append(self, record: ProvenanceRecord) -> ProvenanceLedger:
        """Return a new ledger with `record` appended after validating digest & parent existence."""
        if not record.verify_digest():
            raise ValueError(
                f"Record {record.record_id!r} failed content digest check "
                f"(expected {record.expected_record_id()!r})"
            )
        index = self.by_id()
        if record.record_id in index:
            raise ValueError(f"Duplicate provenance record_id {record.record_id!r}")
        for pid in record.parent_ids:
            if pid not in index:
                raise ValueError(
                    f"Record {record.record_id!r} references missing parent_id {pid!r}"
                )
        return ProvenanceLedger(
            ledger_name=self.ledger_name,
            hf_org=self.hf_org,
            schema_version=self.schema_version,
            records=(*self.records, record),
        )

    def verify(self, *, check_local_files: bool = False, base_dir: Path | None = None) -> list[str]:
        """Validate every record digest, DAG parent link, acyclicity, and optional file SHA-256."""
        errors: list[str] = []
        seen: set[str] = set()
        index = self.by_id()

        for rec in self.records:
            if rec.record_id in seen:
                errors.append(f"Duplicate record_id: {rec.record_id}")
            seen.add(rec.record_id)

            if not rec.verify_digest():
                errors.append(
                    f"Tampered record {rec.record_id}: digest mismatch "
                    f"(expected {rec.expected_record_id()})"
                )
            for pid in rec.parent_ids:
                if pid not in index:
                    errors.append(f"Record {rec.record_id} references unknown parent {pid}")

            if check_local_files:
                for art in rec.outputs:
                    p = _resolve_local_uri(art.uri, base_dir)
                    if p is None:
                        continue
                    if not p.exists():
                        errors.append(f"Missing output artifact for {rec.record_id}: {p}")
                    elif art.sha256:
                        actual = sha256_file(p)
                        if actual != art.sha256:
                            errors.append(
                                f"SHA-256 mismatch on {p} ({rec.record_id}): "
                                f"expected {art.sha256[:12]}, got {actual[:12]}"
                            )

        # Cycle check via DFS coloring (0=unvisited, 1=visiting, 2=done)
        color: dict[str, int] = {}

        def _dfs(rid: str) -> None:
            color[rid] = 1
            rec = index.get(rid)
            if rec is not None:
                for pid in rec.parent_ids:
                    if pid not in index:
                        continue
                    state = color.get(pid, 0)
                    if state == 1:
                        errors.append(f"Cycle detected in provenance DAG at {rid} -> {pid}")
                    elif state == 0:
                        _dfs(pid)
            color[rid] = 2

        for rec in self.records:
            if color.get(rec.record_id, 0) == 0:
                _dfs(rec.record_id)

        return errors

    def trace_lineage(self, record_id: str) -> list[ProvenanceRecord]:
        """Return topological upstream ancestry ending at `record_id` (roots first)."""
        index = self.by_id()
        if record_id not in index:
            raise KeyError(f"Unknown provenance record_id: {record_id!r}")

        visited: set[str] = set()
        order: list[ProvenanceRecord] = []

        def _visit(rid: str) -> None:
            if rid in visited:
                return
            visited.add(rid)
            rec = index[rid]
            for pid in rec.parent_ids:
                _visit(pid)
            order.append(rec)

        _visit(record_id)
        return order

    def find_by_artifact_sha(self, artifact_sha256: str) -> list[ProvenanceRecord]:
        """Locate all records that produced an output artifact matching `artifact_sha256`."""
        return [
            r
            for r in self.records
            if any(a.sha256 == artifact_sha256 for a in r.outputs)
        ]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() == ".json":
            path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        else:
            path.write_text(self.to_yaml(), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> ProvenanceLedger:
        if path.suffix.lower() == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            return cls.from_dict(data)
        return cls.from_yaml(path)

    def export_dataset_card_markdown(self, target_record_id: str) -> str:
        """Render a Hugging Face Dataset Card provenance section for publishing to OSAILABS."""
        chain = self.trace_lineage(target_record_id)
        target = chain[-1]
        licenses = sorted(
            {
                art.license
                for r in chain
                for art in r.inputs
                if art.license and art.license != "unknown"
            }
        )
        models = [
            f"`{m.role}`: `{m.model_id}` (`rev={m.revision}`)"
            for r in chain
            for m in r.model_refs
        ]
        lines = [
            f"# Provenance Report — `{target.name}`",
            "",
            f"- **Organization:** `https://huggingface.co/{self.hf_org}`",
            f"- **Target Record ID:** `{target.record_id}` (`{target.stage.value}`)",
            f"- **Ledger:** `{self.ledger_name}` (`{self.schema_version}`)",
            f"- **Upstream Licenses:** {', '.join(f'`{lic}`' for lic in licenses) or '`unspecified`'}",
            f"- **Models Used:** {'; '.join(models) or 'none'}",
            "",
            "## Lineage Chain (Roots -> Output)",
            "",
            "| Stage | Record ID | Name | Inputs | Outputs | Config Hash |",
            "| :--- | :--- | :--- | ---: | ---: | :--- |",
        ]
        for rec in chain:
            cfg_short = rec.config_sha256[:12] if rec.config_sha256 else "—"
            lines.append(
                f"| `{rec.stage.value}` | `{rec.record_id}` | {rec.name} | "
                f"{len(rec.inputs)} | {len(rec.outputs)} | `{cfg_short}` |"
            )

        if target.outputs:
            lines.extend(["", "## Output Artifacts", "", "| Artifact | Format | Records | Tokens | SHA-256 |", "| :--- | :--- | ---: | ---: | :--- |"])
            for art in target.outputs:
                lines.append(
                    f"| `{art.name}` | `{art.format}` | {art.num_records:,} | "
                    f"{art.num_tokens:,} | `{art.sha256[:16]}...` |"
                )

        return "\n".join(lines) + "\n"


def _resolve_local_uri(uri: str, base_dir: Path | None) -> Path | None:
    if "://" in uri:
        if uri.startswith("file://"):
            return Path(uri.removeprefix("file://"))
        return None
    p = Path(uri)
    if not p.is_absolute() and base_dir is not None:
        return base_dir / p
    return p
