"""Layer 1 kernel dispatch, reference implementations, and numerical parity harness."""

from model1.kernels.parity import ParityResult, assert_parity, check_parity
from model1.kernels.reference import apply_rope_ref, causal_sdpa_ref, rms_norm_ref, swiglu_ref
from model1.kernels.registry import (
    GLOBAL_KERNEL_REGISTRY,
    KernelRegistry,
    KernelSpec,
    dispatch_kernel,
    register_kernel,
)

__all__ = [
    "GLOBAL_KERNEL_REGISTRY",
    "KernelRegistry",
    "KernelSpec",
    "ParityResult",
    "apply_rope_ref",
    "assert_parity",
    "causal_sdpa_ref",
    "check_parity",
    "dispatch_kernel",
    "register_kernel",
    "rms_norm_ref",
    "swiglu_ref",
]
