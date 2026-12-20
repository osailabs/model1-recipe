"""Lazy PyTorch / Triton runtime helpers for `model1.kernels.triton` (CPU-safe)."""

from __future__ import annotations

from typing import Any

try:
    import torch

    HAS_TORCH = True
except Exception:
    torch = None
    HAS_TORCH = False

try:
    import triton
    import triton.language as tl

    HAS_TRITON = HAS_TORCH
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False

_SM_COUNT_CACHE: dict[int, int] = {}


def get_num_sms(device: Any) -> int:
    """Return cached SM count for a CUDA device (defaults to 64 if unavailable)."""
    if not HAS_TORCH:
        return 64
    idx = int(device.index) if getattr(device, "index", None) is not None else int(torch.cuda.current_device())
    cached = _SM_COUNT_CACHE.get(idx)
    if cached is not None:
        return cached
    sms = int(torch.cuda.get_device_properties(idx).multi_processor_count)
    _SM_COUNT_CACHE[idx] = sms
    return sms
