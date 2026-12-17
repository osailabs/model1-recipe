"""Data mixture & curriculum specifications referencing external content-addressed manifests."""

from __future__ import annotations

from dataclasses import dataclass, field

from model1.common.config import BaseConfig


@dataclass(frozen=True)
class DataSourceSpec(BaseConfig):
    """Single weighted data source in a training mixture."""

    name: str
    manifest_uri: str  # e.g. "hf://datasets/OSAILABS/..." or "gs://..." or local manifest YAML
    weight: float = 1.0
    split: str = "train"
    pack_sequences: bool = True

    def __post_init__(self) -> None:
        if self.weight <= 0:
            raise ValueError(f"DataSourceSpec {self.name!r} weight must be > 0, got {self.weight}")


@dataclass(frozen=True)
class DataMixtureConfig(BaseConfig):
    """Weighted combination of data sources for pretrain, midtrain, or posttrain."""

    tokenizer_id: str = "OSAILABS/model1-tokenizer-v0"
    seq_len: int = 4096
    seed: int = 42
    sources: tuple[DataSourceSpec, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.seq_len <= 0:
            raise ValueError(f"seq_len must be > 0, got {self.seq_len}")

    def normalized_weights(self) -> dict[str, float]:
        if not self.sources:
            return {}
        total = sum(s.weight for s in self.sources)
        return {s.name: s.weight / total for s in self.sources}
