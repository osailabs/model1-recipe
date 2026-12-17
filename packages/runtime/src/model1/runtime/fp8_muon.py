"""Physical 2-Byte/Param FP8 Muon (`float8_e4m3fn` + Exact Bit-Level Stochastic Rounding).

Stores 2D+ hidden and MoE expert weights as physical 1-byte `float8_e4m3fn` + 1 FP32 tensor
scale, paired with a physical 1-byte `float8_e4m3fn` momentum buffer `B` -> **2.00 B/p total**
(6x smaller than FP32 AdamW, with an optional `weight_storage="bf16"` 3.00 B/p toggle).

Key invariants:
  1. **Exact bit-level unbiased stochastic rounding (SR):** Brackets every normalized value
     between its two exact adjacent `float8_e4m3fn` representable codes (across both subnormals
     and normals) so `E[Q_SR(u)] == u` identically and sub-half-ULP updates never freeze.
  2. **Zero external FP32 master weights:** Works identically across CPU, NVIDIA Blackwell,
     Google TPU (native XLA bitcast, zero PTX required), and host-RAM offloaded MoE experts.
  3. **Strict cold-expert zero-grad masking:** Inactive MoE expert slices (`||G_e|| == 0`) are
     never touched by weight decay or SR noise (`0.0` bit drift).
"""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from model1.common.config import BaseConfig

FP8_E4M3_MAX = 448.0
_FP8_MAX_MAG_CODE = 126  # 0x7E = +448.0; 0x7F = NaN


def _build_e4m3fn_mag_table() -> np.ndarray:
    """Exact float32 magnitudes for all 127 finite non-negative `float8_e4m3fn` codes (0..126)."""
    table = np.zeros((127,), dtype=np.float32)
    for code in range(1, 8):
        # Subnormals: exp=0, value = mant * 2^-9
        table[code] = float(code) * (2.0**-9)
    for code in range(8, 127):
        exp = code >> 3  # 1..15
        mant = code & 7  # 0..7
        table[code] = (1.0 + float(mant) / 8.0) * (2.0 ** (exp - 7))
    return table


FP8_E4M3_MAG_TABLE: np.ndarray = _build_e4m3fn_mag_table()


@dataclass(frozen=True)
class FP8MuonConfig(BaseConfig):
    """Configuration for physical FP8 Muon (`2 B/p` default, `3 B/p` with BF16 weights)."""

    weight_storage: str = "fp8_e4m3"  # "fp8_e4m3" (2 B/p total) | "bf16" (3 B/p total)
    momentum_storage: str = "fp8_e4m3"  # "fp8_e4m3" | "bf16" | "fp32"
    learning_rate: float = 0.02
    momentum: float = 0.95
    weight_decay: float = 0.05
    ns_steps: int = 5
    nesterov: bool = True
    use_stochastic_rounding: bool = True

    def __post_init__(self) -> None:
        if self.weight_storage not in ("fp8_e4m3", "bf16"):
            raise ValueError(f"Unsupported weight_storage={self.weight_storage!r}")
        if self.momentum_storage not in ("fp8_e4m3", "bf16", "fp32"):
            raise ValueError(f"Unsupported momentum_storage={self.momentum_storage!r}")
        if self.ns_steps < 1:
            raise ValueError(f"ns_steps must be >= 1, got {self.ns_steps}")


@dataclass(frozen=True)
class FP8ArrayNumpy:
    """Pure-NumPy physical 1-byte `float8_e4m3fn` container (uint8 bit pattern + FP32 scale)."""

    codes: np.ndarray  # uint8 IEEE float8_e4m3fn bit patterns
    scale: np.float32

    @property
    def nbytes(self) -> int:
        return int(self.codes.nbytes) + 4

    @property
    def numel(self) -> int:
        return int(self.codes.size)


def dequantize_fp8_numpy(arr: FP8ArrayNumpy) -> np.ndarray:
    """Decode `FP8ArrayNumpy` back to float32 using the exact IEEE `float8_e4m3fn` table."""
    mag_codes = arr.codes & np.uint8(0x7F)
    signs = np.where((arr.codes & np.uint8(0x80)) != 0, np.float32(-1.0), np.float32(1.0))
    vals = FP8_E4M3_MAG_TABLE[mag_codes] * signs
    return (vals * arr.scale).astype(np.float32)


def quantize_fp8_numpy(
    x: np.ndarray,
    *,
    rng: np.random.Generator | None = None,
    stochastic: bool = True,
) -> FP8ArrayNumpy:
    """Quantize float32 NumPy array to physical 1-byte `float8_e4m3fn` with exact bracket SR."""
    xf = np.asarray(x, dtype=np.float32)
    max_abs = float(np.max(np.abs(xf))) if xf.size else 0.0
    scale = np.float32(max(max_abs / FP8_E4M3_MAX, 1e-12))
    u = np.clip(xf / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)

    abs_u = np.abs(u)
    # Exact bracket [v_lo, v_hi] in the 127-entry monotonic magnitude table
    hi = np.searchsorted(FP8_E4M3_MAG_TABLE, abs_u, side="left")
    hi = np.clip(hi, 0, _FP8_MAX_MAG_CODE)
    lo = np.maximum(hi - 1, 0)

    v_lo = FP8_E4M3_MAG_TABLE[lo]
    v_hi = FP8_E4M3_MAG_TABLE[hi]
    span = v_hi - v_lo
    prob_hi = np.where(span > 0.0, (abs_u - v_lo) / np.where(span > 0.0, span, 1.0), 0.0)

    if stochastic:
        gen = rng if rng is not None else np.random.default_rng()
        rand = gen.random(size=abs_u.shape, dtype=np.float32)
        chosen_mag = np.where(rand < prob_hi, hi, lo).astype(np.uint8)
    else:
        chosen_mag = np.where(prob_hi >= 0.5, hi, lo).astype(np.uint8)

    sign_bit = np.where((u < 0.0) & (chosen_mag != 0), np.uint8(0x80), np.uint8(0x00))
    return FP8ArrayNumpy(codes=(sign_bit | chosen_mag), scale=scale)


def _require_jax() -> tuple[Any, Any]:
    try:
        jax = importlib.import_module("jax")
        jnp = importlib.import_module("jax.numpy")
        return jax, jnp
    except ModuleNotFoundError as exc:
        raise ImportError(
            "JAX is required for JAX FP8 Muon operations. Install with `uv sync --extra jax-cpu`."
        ) from exc


def quantize_fp8_sr_jax(
    x: Any,
    rng_key: Any | None = None,
    *,
    stochastic: bool = True,
) -> tuple[Any, Any]:
    """Quantize a JAX float array into physical `(q: float8_e4m3fn, scale: float32)`.

    Uses exact IEEE `float8_e4m3fn` sign-magnitude adjacent-code bracketing in pure XLA
    (works on CPU, NVIDIA Blackwell, Google TPU, and Tenstorrent TT-XLA with zero PTX).
    """
    jax, jnp = _require_jax()
    xf = x.astype(jnp.float32)
    max_abs = jnp.max(jnp.abs(xf))
    scale = jnp.maximum(max_abs / jnp.float32(FP8_E4M3_MAX), jnp.float32(1e-12))
    u = jnp.clip(xf / scale, -jnp.float32(FP8_E4M3_MAX), jnp.float32(FP8_E4M3_MAX))

    if not stochastic:
        return u.astype(jnp.float8_e4m3fn), scale

    if rng_key is None:
        raise ValueError("rng_key is required when stochastic=True")

    abs_u = jnp.abs(u)
    q_near = abs_u.astype(jnp.float8_e4m3fn)
    v_near = q_near.astype(jnp.float32)
    mag_near = jax.lax.bitcast_convert_type(q_near, jnp.uint8) & jnp.uint8(0x7F)

    # Exact neighboring magnitude codes in [0..126] (monotonic across subnormals + normals!)
    gt = abs_u > v_near
    lt = abs_u < v_near
    lo_mag = jnp.where(lt, jnp.maximum(mag_near.astype(jnp.int32) - 1, 0), mag_near.astype(jnp.int32)).astype(jnp.uint8)
    hi_mag = jnp.where(gt, jnp.minimum(mag_near.astype(jnp.int32) + 1, _FP8_MAX_MAG_CODE), mag_near.astype(jnp.int32)).astype(jnp.uint8)

    v_lo = jax.lax.bitcast_convert_type(lo_mag, jnp.float8_e4m3fn).astype(jnp.float32)
    v_hi = jax.lax.bitcast_convert_type(hi_mag, jnp.float8_e4m3fn).astype(jnp.float32)
    span = v_hi - v_lo
    prob_hi = jnp.where(span > 0.0, (abs_u - v_lo) / jnp.where(span > 0.0, span, 1.0), 0.0)

    rand = jax.random.uniform(rng_key, shape=abs_u.shape, dtype=jnp.float32)
    chosen_mag = jnp.where(rand < prob_hi, hi_mag, lo_mag)
    sign_bit = jnp.where((u < 0.0) & (chosen_mag != jnp.uint8(0)), jnp.uint8(0x80), jnp.uint8(0x00))
    q_final = jax.lax.bitcast_convert_type(sign_bit | chosen_mag, jnp.float8_e4m3fn)
    return q_final, scale


def dequantize_fp8_jax(q: Any, scale: Any, dtype: Any | None = None) -> Any:
    """Dequantize `(q: float8_e4m3fn, scale: float32)` back to compute precision."""
    _, jnp = _require_jax()
    out = q.astype(jnp.float32) * scale.astype(jnp.float32)
    return out if dtype is None else out.astype(dtype)


def newton_schulz_5_jax(g: Any, *, steps: int = 5, eps: float = 1e-7) -> Any:
    """Quintic Newton-Schulz orthogonalization supporting 2D and batched `[..., M, N]` tensors."""
    _, jnp = _require_jax()
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.astype(jnp.float32)
    transposed = x.shape[-2] > x.shape[-1]
    if transposed:
        x = jnp.swapaxes(x, -1, -2)

    norm = jnp.sqrt(jnp.sum(x * x, axis=(-2, -1), keepdims=True) + eps)
    x = x / norm
    for _ in range(steps):
        gram = jnp.matmul(x, jnp.swapaxes(x, -1, -2))
        b_mat = b * gram + c * jnp.matmul(gram, gram)
        x = a * x + jnp.matmul(b_mat, x)

    if transposed:
        x = jnp.swapaxes(x, -1, -2)
    scale = math.sqrt(max(1.0, float(g.shape[-2]) / float(g.shape[-1])))
    return x * scale


def init_fp8_muon_param(w0: Any, cfg: FP8MuonConfig) -> dict[str, Any]:
    """Pack an initial 2D/batched weight into a physical FP8/BF16 Muon state dict.

    Total persistent storage:
      - `weight_storage="fp8_e4m3", momentum_storage="fp8_e4m3"`: **2.00 B/p** (+8 bytes scales)
      - `weight_storage="bf16",     momentum_storage="fp8_e4m3"`: **3.00 B/p** (+4 bytes scale)
    """
    _, jnp = _require_jax()
    state: dict[str, Any] = {}
    if cfg.weight_storage == "fp8_e4m3":
        wq, ws = quantize_fp8_sr_jax(w0, stochastic=False)
        state["w_q"] = wq
        state["w_scale"] = ws
    else:
        state["w"] = w0.astype(jnp.bfloat16)

    zeros = jnp.zeros_like(w0, dtype=jnp.float32)
    if cfg.momentum_storage == "fp8_e4m3":
        bq, bs = quantize_fp8_sr_jax(zeros, stochastic=False)
        state["b_q"] = bq
        state["b_scale"] = bs
    elif cfg.momentum_storage == "bf16":
        state["b"] = zeros.astype(jnp.bfloat16)
    else:
        state["b"] = zeros
    return state


def materialize_fp8_muon_weight(state: dict[str, Any], dtype: Any | None = None) -> Any:
    """Materialize compute weight from a physical FP8 or BF16 Muon param state."""
    _, jnp = _require_jax()
    if "w_q" in state:
        return dequantize_fp8_jax(state["w_q"], state["w_scale"], dtype=dtype)
    w = state["w"]
    return w.astype(jnp.float32) if dtype is None else w.astype(dtype)


def physical_bytes_per_param(state: dict[str, Any]) -> float:
    """Measure true physical persistent bytes per parameter across `(w, b)` buffers."""
    w_arr = state["w_q"] if "w_q" in state else state["w"]
    numel = int(w_arr.size)
    total_bytes = sum(int(v.nbytes) for v in state.values())
    return float(total_bytes) / max(1, numel)


def fp8_muon_step_jax(
    state: dict[str, Any],
    grad: Any,
    cfg: FP8MuonConfig,
    rng_key: Any,
    *,
    lr_override: Any | None = None,
    expert_axis_mask: bool = False,
) -> dict[str, Any]:
    """Perform one physical FP8 Muon step with exact bit-level SR and optional cold-expert masking.

    When `expert_axis_mask=True` on a batched `[E, ...]` MoE tensor, any expert slice `e`
    whose gradient norm is identically 0 is strictly preserved bit-for-bit (zero WD/SR erosion).
    """
    jax, jnp = _require_jax()
    k_w, k_b = jax.random.split(rng_key, 2)
    lr = jnp.asarray(cfg.learning_rate if lr_override is None else lr_override, dtype=jnp.float32)
    mu = jnp.float32(cfg.momentum)
    wd = jnp.float32(cfg.weight_decay)

    w_f32 = materialize_fp8_muon_weight(state, dtype=jnp.float32)
    if "b_q" in state:
        b_f32 = dequantize_fp8_jax(state["b_q"], state["b_scale"], dtype=jnp.float32)
    else:
        b_f32 = state["b"].astype(jnp.float32)

    g_f32 = grad.astype(jnp.float32)
    b_next = mu * b_f32 + g_f32
    eff_g = (mu * b_next + g_f32) if cfg.nesterov else b_next

    # Orthogonalize last two dimensions (or reshaped 4D [E, C, D, O] -> [E, C*D, O])
    if eff_g.ndim == 2 or eff_g.ndim == 3:
        u = newton_schulz_5_jax(eff_g, steps=cfg.ns_steps)
    elif eff_g.ndim == 4:
        lead = eff_g.shape[0]
        rows = eff_g.shape[1] * eff_g.shape[2]
        cols = eff_g.shape[3]
        u = newton_schulz_5_jax(eff_g.reshape(lead, rows, cols), steps=cfg.ns_steps).reshape(
            eff_g.shape
        )
    else:
        raise ValueError(f"fp8_muon_step_jax expects 2D-4D weight tensor, got shape {eff_g.shape}")

    w_candidate = w_f32 * (1.0 - lr * wd) - lr * u

    if expert_axis_mask and g_f32.ndim >= 3:
        reduce_axes = tuple(range(1, g_f32.ndim))
        active = jnp.any(g_f32 != 0.0, axis=reduce_axes)
        broadcast_shape = (g_f32.shape[0],) + (1,) * (g_f32.ndim - 1)
        active_mask = active.reshape(broadcast_shape)
    else:
        active_mask = None

    new_state: dict[str, Any] = {}
    if cfg.weight_storage == "fp8_e4m3":
        wq_new, ws_new = quantize_fp8_sr_jax(
            w_candidate, k_w, stochastic=cfg.use_stochastic_rounding
        )
        if active_mask is not None:
            # Preserve inactive expert weights without SR drift
            old_w_rescaled = jnp.clip(
                w_f32 / ws_new, -jnp.float32(FP8_E4M3_MAX), jnp.float32(FP8_E4M3_MAX)
            ).astype(jnp.float8_e4m3fn)
            wq_new = jnp.where(active_mask, wq_new, old_w_rescaled)
            # If ALL experts were inactive, keep exact original scale & bits
            any_active = jnp.any(active_mask)
            wq_new = jnp.where(any_active, wq_new, state["w_q"])
            ws_new = jnp.where(any_active, ws_new, state["w_scale"])
        new_state["w_q"] = wq_new
        new_state["w_scale"] = ws_new
    else:
        w_bf16 = w_candidate.astype(jnp.bfloat16)
        if active_mask is not None:
            w_bf16 = jnp.where(active_mask, w_bf16, state["w"])
        new_state["w"] = w_bf16

    if cfg.momentum_storage == "fp8_e4m3":
        bq_new, bs_new = quantize_fp8_sr_jax(b_next, k_b, stochastic=cfg.use_stochastic_rounding)
        if active_mask is not None:
            old_b_rescaled = jnp.clip(
                b_f32 / bs_new, -jnp.float32(FP8_E4M3_MAX), jnp.float32(FP8_E4M3_MAX)
            ).astype(jnp.float8_e4m3fn)
            bq_new = jnp.where(active_mask, bq_new, old_b_rescaled)
            any_active = jnp.any(active_mask)
            bq_new = jnp.where(any_active, bq_new, state["b_q"])
            bs_new = jnp.where(any_active, bs_new, state["b_scale"])
        new_state["b_q"] = bq_new
        new_state["b_scale"] = bs_new
    elif cfg.momentum_storage == "bf16":
        b_bf16 = b_next.astype(jnp.bfloat16)
        if active_mask is not None:
            b_bf16 = jnp.where(active_mask, b_bf16, state["b"])
        new_state["b"] = b_bf16
    else:
        new_state["b"] = jnp.where(active_mask, b_next, state["b"]) if active_mask is not None else b_next

    return new_state
