"""Typed configuration schema for pretraining recipes."""

from __future__ import annotations

from dataclasses import dataclass, field

from model1.common.config import BaseConfig
from model1.data.mixture import DataMixtureConfig
from model1.models.config import ModelConfig
from model1.runtime.trainer import TrainLoopConfig


@dataclass(frozen=True)
class PretrainConfig(BaseConfig):
    """Complete pretraining recipe composing model, data mixture, and shared runtime."""

    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataMixtureConfig = field(default_factory=DataMixtureConfig)
    train: TrainLoopConfig = field(default_factory=TrainLoopConfig)
    z_loss_weight: float = 1e-4
    moe_aux_loss_weight: float = 0.0
    document_causal_mask: bool = True

    def tokens_per_step(self) -> int:
        return self.train.global_batch_size * self.data.seq_len

    def total_training_tokens(self) -> int:
        return self.tokens_per_step() * self.train.max_steps
