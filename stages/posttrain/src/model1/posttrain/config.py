"""Typed configuration schema for post-training (SFT, DPO, distillation)."""

from __future__ import annotations

from dataclasses import dataclass, field

from model1.common.config import BaseConfig
from model1.data.mixture import DataMixtureConfig
from model1.models.config import ModelConfig
from model1.runtime.trainer import TrainLoopConfig


@dataclass(frozen=True)
class PosttrainConfig(BaseConfig):
    """Post-training recipe for SFT, DPO/preference tuning, or distillation."""

    init_checkpoint_uri: str = ""
    objective: str = "sft"  # sft | dpo | distill
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataMixtureConfig = field(default_factory=DataMixtureConfig)
    train: TrainLoopConfig = field(default_factory=TrainLoopConfig)
    mask_prompt_tokens: bool = True
    dpo_beta: float = 0.1
    reference_checkpoint_uri: str | None = None
