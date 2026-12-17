"""Cross-hardware precision & low-bit quantization policies (BF16, FP8, NVFP4, BFP8_B)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from model1.common.config import BaseConfig


class DtypeName(StrEnum):
    """Canonical precision identifiers spanning NVIDIA Blackwell, Google TPU, and Tenstorrent."""

    FP32 = "fp32"
    BF16 = "bf16"
    FP16 = "fp16"
    FP8_E4M3 = "fp8_e4m3"
    FP8_E5M2 = "fp8_e5m2"
    NVFP4 = "nvfp4"  # Blackwell micro-scaled FP4
    BFP8_B = "bfp8_b"  # Tenstorrent Tensix block-floating 8-bit
    BFP4_B = "bfp4_b"  # Tenstorrent Tensix block-floating 4-bit


@dataclass(frozen=True)
class PrecisionPolicy(BaseConfig):
    """Explicit precision policy for params, matmul compute, reductions, and optimizer state."""

    param_dtype: DtypeName = DtypeName.FP32
    compute_dtype: DtypeName = DtypeName.BF16
    grad_reduce_dtype: DtypeName = DtypeName.FP32
    optimizer_state_dtype: DtypeName = DtypeName.FP32
    block_scaling: bool = False
