"""Architecture registry mapping string identifiers to model builders."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

GLOBAL_MODEL_REGISTRY: dict[str, Callable[..., Any]] = {}


def register_model(name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Register a model architecture builder by name."""

    def decorator(builder: Callable[..., Any]) -> Callable[..., Any]:
        if name in GLOBAL_MODEL_REGISTRY:
            raise ValueError(f"Model architecture {name!r} is already registered")
        GLOBAL_MODEL_REGISTRY[name] = builder
        return builder

    return decorator


def get_model_builder(name: str) -> Callable[..., Any]:
    try:
        return GLOBAL_MODEL_REGISTRY[name]
    except KeyError as exc:
        available = ", ".join(sorted(GLOBAL_MODEL_REGISTRY)) or "(none)"
        raise KeyError(f"Unknown model arch {name!r}. Registered: {available}") from exc


def list_models() -> list[str]:
    return sorted(GLOBAL_MODEL_REGISTRY.keys())
