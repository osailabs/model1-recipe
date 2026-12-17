"""Core data structures & protocols for RLVR verifiers and agentic environments."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class Trajectory:
    """Single prompt + generated response trajectory (single-turn or multi-turn)."""

    prompt_token_ids: tuple[int, ...]
    response_token_ids: tuple[int, ...]
    response_logprobs: tuple[float, ...] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RewardResult:
    """Outcome of scoring a trajectory with a verifier or reward model."""

    reward: float
    passed: bool
    diagnostics: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Verifier(Protocol):
    """Deterministic or sandboxed reward verifier (math, unit tests, formal proofs, etc.)."""

    name: str

    def score(self, trajectory: Trajectory) -> RewardResult:
        """Compute scalar reward and pass/fail status for a completed trajectory."""
        ...
