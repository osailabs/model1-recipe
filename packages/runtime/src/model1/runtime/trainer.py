"""Shared optimizer, LR schedule, and training loop configs reused across all training stages."""

from __future__ import annotations

from dataclasses import dataclass, field

from model1.common.backend import Backend, Framework
from model1.common.config import BaseConfig
from model1.distributed.mesh import MeshSpec
from model1.runtime.offload import OffloadPolicy
from model1.runtime.precision import PrecisionPolicy


@dataclass(frozen=True)
class OptimizerConfig(BaseConfig):
    """Optimizer hyperparameters (AdamW, Muon, Lion, etc.)."""

    name: str = "adamw"
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    grad_clip_norm: float = 1.0


@dataclass(frozen=True)
class ScheduleConfig(BaseConfig):
    """Learning rate schedule supporting cosine and WSD (warmup-stable-decay)."""

    name: str = "wsd"  # wsd | cosine | constant
    warmup_steps: int = 200
    decay_steps: int = 0
    min_lr_ratio: float = 0.1


@dataclass(frozen=True)
class TrainLoopConfig(BaseConfig):
    """Shared execution knobs for pretrain, midtrain, posttrain, and RL trainer updates."""

    run_name: str = "model1-dev"
    framework: Framework = Framework.JAX
    backend: Backend = Backend.CPU
    seed: int = 42
    max_steps: int = 1000
    global_batch_size: int = 32
    micro_batch_size: int = 4
    eval_every_steps: int = 250
    checkpoint_every_steps: int = 500
    log_every_steps: int = 10
    checkpoint_dir: str = "checkpoints/dev"
    hf_publish_repo: str | None = None  # e.g. "OSAILABS/model1-nano"
    mesh: MeshSpec = field(default_factory=MeshSpec)
    precision: PrecisionPolicy = field(default_factory=PrecisionPolicy)
    offload: OffloadPolicy = field(default_factory=OffloadPolicy)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)

    def __post_init__(self) -> None:
        if self.max_steps <= 0:
            raise ValueError(f"max_steps must be > 0, got {self.max_steps}")
        if self.global_batch_size <= 0 or self.micro_batch_size <= 0:
            raise ValueError("global_batch_size and micro_batch_size must be > 0")
        if self.global_batch_size % self.micro_batch_size != 0:
            raise ValueError(
                f"global_batch_size ({self.global_batch_size}) must be divisible by "
                f"micro_batch_size ({self.micro_batch_size})"
            )
