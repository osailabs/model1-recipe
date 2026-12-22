"""End-to-End Teacher-Taught Continuous Byte-Patch True-NCM (H-Net/BLT x OSAI True-NCM x Deep Recurrent Core)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from experiments.byte_patch_ncm.model import BytePatchNCMConfig, BytePatchTrueNCM

__all__ = [
    "BytePatchNCMConfig",
    "BytePatchTrueNCM",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from experiments.byte_patch_ncm import model

        return getattr(model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
