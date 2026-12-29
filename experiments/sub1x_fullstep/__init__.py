"""EXP-0130: Sub-1x Full-Step LLM Training (NVFP4 Forward + Sub-1x Attention Backward).

Phase 1 modules are 100% CPU-importable with zero CUDA/GPU contact.
"""

from __future__ import annotations

__all__ = [
    "bench_fullstep",
    "kernels_fullstep",
    "methods_fullstep",
    "reference_math",
]
