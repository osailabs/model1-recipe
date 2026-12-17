"""Cross-backend numerical parity verification for custom kernels and runtime engines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ParityResult:
    """Summary of numerical agreement between an implementation and a golden reference."""

    passed: bool
    max_abs_err: float
    max_rel_err: float
    rms_err: float
    cosine_sim: float
    has_non_finite: bool
    reason: str = ""


def _to_numpy_f64(arr: Any) -> np.ndarray:
    if hasattr(arr, "detach") and hasattr(arr, "cpu"):
        # PyTorch tensor without importing torch
        arr = arr.detach().cpu().numpy()
    return np.asarray(arr, dtype=np.float64)


def check_parity(
    actual: Any,
    expected: Any,
    *,
    atol: float = 1e-5,
    rtol: float = 1e-4,
    min_cosine_sim: float = 0.9999,
) -> ParityResult:
    """Compare an accelerator/kernel output against a reference array in float64."""
    a = _to_numpy_f64(actual)
    e = _to_numpy_f64(expected)

    if a.shape != e.shape:
        return ParityResult(
            passed=False,
            max_abs_err=float("inf"),
            max_rel_err=float("inf"),
            rms_err=float("inf"),
            cosine_sim=float("nan"),
            has_non_finite=True,
            reason=f"Shape mismatch: actual={a.shape} != expected={e.shape}",
        )

    has_non_finite = bool(not np.all(np.isfinite(a)) or not np.all(np.isfinite(e)))
    if has_non_finite:
        return ParityResult(
            passed=False,
            max_abs_err=float("inf"),
            max_rel_err=float("inf"),
            rms_err=float("inf"),
            cosine_sim=float("nan"),
            has_non_finite=True,
            reason="Non-finite values (NaN or Inf) detected",
        )

    diff = np.abs(a - e)
    max_abs_err = float(np.max(diff)) if diff.size else 0.0
    denom = np.maximum(np.abs(e), 1e-12)
    max_rel_err = float(np.max(diff / denom)) if diff.size else 0.0
    rms_err = float(np.sqrt(np.mean(diff**2))) if diff.size else 0.0

    a_flat = a.ravel()
    e_flat = e.ravel()
    norm_a = float(np.linalg.norm(a_flat))
    norm_e = float(np.linalg.norm(e_flat))
    if norm_a == 0.0 and norm_e == 0.0:
        cosine_sim = 1.0
    elif norm_a == 0.0 or norm_e == 0.0:
        cosine_sim = 0.0
    else:
        cosine_sim = float(np.dot(a_flat, e_flat) / (norm_a * norm_e))

    allclose_ok = bool(np.allclose(a, e, atol=atol, rtol=rtol))
    cos_ok = cosine_sim >= min_cosine_sim
    passed = allclose_ok and cos_ok

    reasons: list[str] = []
    if not allclose_ok:
        reasons.append(
            f"allclose failed (max_abs={max_abs_err:.3e}, max_rel={max_rel_err:.3e}, "
            f"atol={atol:.3e}, rtol={rtol:.3e})"
        )
    if not cos_ok:
        reasons.append(f"cosine_sim={cosine_sim:.6f} < min_cosine_sim={min_cosine_sim:.6f}")

    return ParityResult(
        passed=passed,
        max_abs_err=max_abs_err,
        max_rel_err=max_rel_err,
        rms_err=rms_err,
        cosine_sim=cosine_sim,
        has_non_finite=False,
        reason="; ".join(reasons),
    )


def assert_parity(
    actual: Any,
    expected: Any,
    *,
    atol: float = 1e-5,
    rtol: float = 1e-4,
    min_cosine_sim: float = 0.9999,
    label: str = "kernel",
) -> ParityResult:
    """Assert numerical parity and raise AssertionError with full diagnostics on failure."""
    res = check_parity(actual, expected, atol=atol, rtol=rtol, min_cosine_sim=min_cosine_sim)
    if not res.passed:
        raise AssertionError(
            f"Parity check failed for {label}: {res.reason} "
            f"[max_abs={res.max_abs_err:.3e}, max_rel={res.max_rel_err:.3e}, "
            f"rms={res.rms_err:.3e}, cos={res.cosine_sim:.6f}]"
        )
    return res
