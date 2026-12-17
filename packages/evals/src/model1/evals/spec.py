"""Evaluation task, suite, and OSAI Labs submodule adapter specs."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from model1.common.config import BaseConfig

EVAL_SUBMODULES: dict[str, str] = {
    "pretrain": "evals/pretrain-eval",
    "general": "evals/general-eval",
    "sft": "evals/sft-eval",
}


def resolve_eval_submodule(name: str, repo_root: Path) -> Path:
    """Resolve the local path for a pinned OSAI Labs eval submodule."""
    if name not in EVAL_SUBMODULES:
        available = ", ".join(sorted(EVAL_SUBMODULES))
        raise KeyError(f"Unknown eval submodule {name!r}. Available: {available}")
    return repo_root / EVAL_SUBMODULES[name]


@dataclass(frozen=True)
class EvalTaskSpec(BaseConfig):
    """Single evaluation benchmark or scaling-law probe."""

    name: str
    eval_type: str = "bpb"  # bpb | loglikelihood | generative | verifier
    submodule: str = "pretrain"  # pretrain | general | sft
    dataset_uri: str = ""
    num_fewshot: int = 0
    max_examples: int | None = None


@dataclass(frozen=True)
class EvalSuiteConfig(BaseConfig):
    """Collection of tasks run periodically during training or on release candidates."""

    suite_name: str = "model1-core"
    tasks: tuple[EvalTaskSpec, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class EvalResult(BaseConfig):
    """Recorded metric output for one evaluation task at a given checkpoint step."""

    task_name: str
    step: int
    metric_name: str
    value: float
    num_examples: int
