"""Content-addressed data & artifact manifest schema (zero raw blobs in git)."""

from __future__ import annotations

from dataclasses import dataclass, field

from model1.common.config import BaseConfig


@dataclass(frozen=True)
class ShardEntry(BaseConfig):
    """A single immutable data shard stored in external object storage."""

    uri: str
    sha256: str
    num_tokens: int
    num_documents: int = 0
    size_bytes: int = 0


@dataclass(frozen=True)
class DataManifest(BaseConfig):
    """Git-tracked manifest describing an immutable tokenized or raw dataset split."""

    name: str
    version: str
    tokenizer_id: str
    format: str = "mds"  # e.g., mds, arrayrecord, parquet, npy_bin
    shards: tuple[ShardEntry, ...] = field(default_factory=tuple)

    def total_tokens(self) -> int:
        return sum(s.num_tokens for s in self.shards)
