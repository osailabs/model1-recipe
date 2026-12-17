"""Typed configuration schema for midtraining (annealing & long-context extension)."""

from __future__ import annotations

from dataclasses import dataclass, field

from model1.common.config import BaseConfig
from model1.data.mixture import DataMixtureConfig
from model1.models.config import ModelConfig
from model1.runtime.trainer import TrainLoopConfig


@dataclass(frozen=True)
class MidtrainConfig(BaseConfig):
    """Midtraining recipe resuming from a base checkpoint for annealing / long-context."""

    init_checkpoint_uri: str = ""
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataMixtureConfig = field(default_factory=DataMixtureConfig)
    train: TrainLoopConfig = field(default_factory=TrainLoopConfig)
    target_context_len: int = 32768
    rope_scaling_type: str = "linear"  # none | linear | yarn | abf
    rope_scaling_factor: float = 1.0
