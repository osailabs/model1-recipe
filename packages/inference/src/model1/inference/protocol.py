"""Unified inference & RL rollout protocol implemented by JAX/TPU, vLLM/SGLang, and TT-NN."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from model1.common.config import BaseConfig


@dataclass(frozen=True)
class SamplingParams(BaseConfig):
    """Decoding parameters shared by eval generation and RL trajectory rollouts."""

    max_new_tokens: int = 1024
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 0
    num_samples: int = 1
    return_logprobs: bool = False


@dataclass(frozen=True)
class GenerationRequest:
    """Single prompt request for batched serving or RL rollout."""

    prompt_token_ids: tuple[int, ...]
    sampling: SamplingParams
    request_id: str = ""


@dataclass(frozen=True)
class GenerationResponse:
    """Completed generation sample with optional token logprobs for on-policy RL."""

    request_id: str
    output_token_ids: tuple[int, ...]
    token_logprobs: tuple[float, ...] | None = None
    finish_reason: str = "stop"


@runtime_checkable
class InferenceEngine(Protocol):
    """Backend-agnostic protocol for fast eval inference and RL rollout workers."""

    def generate(self, requests: Sequence[GenerationRequest]) -> list[GenerationResponse]:
        """Generate completions for a batch of prompts."""
        ...

    def update_weights(self, canonical_weights: dict[str, Any]) -> None:
        """Hot-sync updated policy weights from a JAX or PyTorch trainer."""
        ...
