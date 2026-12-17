"""Tests for the cross-backend kernel registry, reference ops, and parity harness."""

from __future__ import annotations

import numpy as np
import pytest

from model1.common.backend import Backend, Framework
from model1.kernels import (
    KernelRegistry,
    apply_rope_ref,
    assert_parity,
    causal_sdpa_ref,
    check_parity,
    dispatch_kernel,
    rms_norm_ref,
    swiglu_ref,
)


def test_reference_kernels_registered_and_fallback_works() -> None:
    # Requesting a TPU JAX kernel before a Pallas impl is registered falls back to reference
    fn = dispatch_kernel("rms_norm", backend=Backend.TPU, framework=Framework.JAX)
    assert fn is rms_norm_ref

    # Requesting a Tenstorrent kernel also falls back cleanly to reference
    fn_tt = dispatch_kernel("causal_sdpa", backend=Backend.TT, framework=Framework.JAX)
    assert fn_tt is causal_sdpa_ref


def test_registry_prefers_exact_backend_and_priority() -> None:
    reg = KernelRegistry()

    @reg.register("my_op", backend=Backend.CPU, framework=Framework.NUMPY, priority=-100)
    def ref_impl(x: float) -> str:
        return f"ref:{x}"

    @reg.register("my_op", backend=Backend.CUDA, framework=Framework.JAX, priority=10)
    def cuda_v1(x: float) -> str:
        return f"cuda_v1:{x}"

    @reg.register("my_op", backend=Backend.CUDA, framework=Framework.JAX, priority=50)
    def cuda_v2(x: float) -> str:
        return f"cuda_v2:{x}"

    assert reg.resolve("my_op", backend=Backend.CUDA, framework=Framework.JAX).fn(1) == "cuda_v2:1"
    assert reg.resolve("my_op", backend=Backend.TPU, framework=Framework.JAX).fn(1) == "ref:1"
    with pytest.raises(KeyError):
        reg.resolve("my_op", backend=Backend.TPU, framework=Framework.JAX, allow_fallback=False)


def test_rms_norm_and_swiglu_and_rope_math() -> None:
    rng = np.random.default_rng(0)

    # RMSNorm unit-RMS property with weight=1
    x = rng.normal(size=(2, 8, 64)).astype(np.float32)
    w = np.ones((64,), dtype=np.float32)
    y = rms_norm_ref(x, w, eps=1e-6)
    rms = np.sqrt(np.mean(y.astype(np.float64) ** 2, axis=-1))
    assert_parity(rms, np.ones_like(rms), atol=1e-5, rtol=1e-5, label="rms_norm")

    # SwiGLU against explicit formula
    gate = rng.normal(size=(2, 4, 32)).astype(np.float32)
    up = rng.normal(size=(2, 4, 32)).astype(np.float32)
    out = swiglu_ref(gate, up)
    expected = (gate / (1.0 + np.exp(-gate))) * up
    assert_parity(out, expected, atol=1e-5, rtol=1e-5, label="swiglu")

    # RoPE preserves vector L2 norm (orthogonal rotation)
    q = rng.normal(size=(2, 6, 4, 16)).astype(np.float32)
    k = rng.normal(size=(2, 6, 2, 16)).astype(np.float32)
    angles = rng.uniform(0, 2 * np.pi, size=(6, 8)).astype(np.float32)
    q_rot, k_rot = apply_rope_ref(q, k, np.cos(angles), np.sin(angles))
    assert_parity(
        np.linalg.norm(q_rot, axis=-1),
        np.linalg.norm(q, axis=-1),
        atol=1e-5,
        rtol=1e-5,
        label="rope_q_norm",
    )
    assert_parity(
        np.linalg.norm(k_rot, axis=-1),
        np.linalg.norm(k, axis=-1),
        atol=1e-5,
        rtol=1e-5,
        label="rope_k_norm",
    )


def test_causal_sdpa_gqa_and_causality() -> None:
    rng = np.random.default_rng(7)
    b, h_q, h_kv, t, d = 2, 8, 2, 6, 16
    q = rng.normal(size=(b, h_q, t, d)).astype(np.float32)
    k = rng.normal(size=(b, h_kv, t, d)).astype(np.float32)
    v = rng.normal(size=(b, h_kv, t, d)).astype(np.float32)

    out1 = causal_sdpa_ref(q, k, v)
    assert out1.shape == (b, h_q, t, d)

    # Perturbing future tokens (t=3..5) must NOT change outputs at earlier positions (t=0..2)
    k_mod = k.copy()
    v_mod = v.copy()
    k_mod[:, :, 3:, :] += 10.0
    v_mod[:, :, 3:, :] -= 10.0
    out2 = causal_sdpa_ref(q, k_mod, v_mod)
    assert_parity(out1[:, :, :3, :], out2[:, :, :3, :], atol=1e-6, rtol=1e-6, label="causality")


def test_parity_failure_diagnostics() -> None:
    a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    b = np.array([1.0, 2.5, 3.0], dtype=np.float32)
    res = check_parity(a, b, atol=1e-4, rtol=1e-4)
    assert not res.passed
    assert res.max_abs_err == pytest.approx(0.5)

    with pytest.raises(AssertionError, match="Parity check failed"):
        assert_parity(a, b, atol=1e-4, rtol=1e-4, label="bad_kernel")
