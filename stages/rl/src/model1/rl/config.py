"""Typed configuration schema for online RL / RLVR training recipes."""

from __future__ import annotations

from dataclasses import dataclass, field

from model1.common.config import BaseConfig
from model1.inference.protocol import SamplingParams
from model1.models.config import ModelConfig
from model1.runtime.trainer import TrainLoopConfig


@dataclass(frozen=True)
class RLConfig(BaseConfig):
    """RL research recipe pairing a policy trainer with rollouts and verifiers/environments."""

    init_checkpoint_uri: str = ""
    algo: str = "grpo"  # grpo | ppo | reinforce
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainLoopConfig = field(default_factory=TrainLoopConfig)
    sampling: SamplingParams = field(default_factory=lambda: SamplingParams(num_samples=8, return_logprobs=True))
    kl_coef: float = 0.01
    clip_eps_low: float = 0.2
    clip_eps_high: float = 0.28
    rollout_backend: str = "jax"  # jax | vllm | sglang | ttnn
    env_suite: str = "math-code-v0"
    async_rollout_lag_steps: int = 0
