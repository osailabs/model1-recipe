"""Host-RAM MoE expert offloading, LRU device cache, and VRAM/PCIe roofline planner.

Enables training and serving large-expert Sparse MoE models on memory-constrained accelerators
(e.g., 32 GB GPUs or Tenstorrent Blackhole `p150a`, or 96 GB RTX PRO 6000 Blackwell) by:
  1. Keeping the dense trunk, routers, and always-active shared experts pinned on-device.
  2. Backing cold routed experts (and optional FP32 master weights + optimizer states) in host RAM.
  3. Maintaining a fixed-slot LRU cache of hot experts on-device (`device_cache_slots`) with
     double-buffered prefetch slots (`prefetch_slots`) to overlap PCIe DMA with shared-expert
     and active-expert compute.
  4. Providing a deterministic memory & PCIe arithmetic-intensity budget calculator.
"""

from __future__ import annotations

import importlib
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np

from model1.common.config import BaseConfig
from model1.runtime.precision import DtypeName

_BYTES_PER_PARAM: dict[DtypeName, float] = {
    DtypeName.FP32: 4.0,
    DtypeName.BF16: 2.0,
    DtypeName.FP16: 2.0,
    DtypeName.FP8_E4M3: 1.0,
    DtypeName.FP8_E5M2: 1.0,
    DtypeName.BFP8_B: 1.0,
    DtypeName.NVFP4: 0.5625,  # 4-bit payload + 1x16 E4M3 block scale
    DtypeName.BFP4_B: 0.5625,
}


class OffloadMode(StrEnum):
    """MoE expert placement and streaming strategy."""

    NONE = "none"  # All experts device-resident
    WEIGHTS_ONLY = "weights_only"  # Inference/rollout: cold expert weights in host RAM
    WEIGHTS_AND_OPTIM = "weights_and_optim"  # Training: weights + FP32 master & optim states in host RAM
    TIERED_LRU = "tiered_lru"  # Hot experts pinned in device LRU slots, cold experts streamed on miss


@dataclass(frozen=True)
class OffloadPolicy(BaseConfig):
    """Declarative configuration for MoE expert offloading across GPU, TPU host, and TT systems."""

    enabled: bool = False
    mode: OffloadMode = OffloadMode.NONE
    transport_dtype: DtypeName = DtypeName.FP8_E4M3
    device_cache_slots: int = 2  # Active hot experts resident on-device per layer (or global pool)
    prefetch_slots: int = 2  # Double-buffered staging slots for H2D/compute overlap
    pin_shared_expert: bool = True  # Keep shared expert on-device to overlap with PCIe fetch
    offload_optimizer_states: bool = True  # Keep routed-expert FP32 master weights + optim states on host
    host_pinned_memory: bool = True

    def __post_init__(self) -> None:
        if self.device_cache_slots < 0:
            raise ValueError(f"device_cache_slots must be >= 0, got {self.device_cache_slots}")
        if self.prefetch_slots < 1:
            raise ValueError(f"prefetch_slots must be >= 1, got {self.prefetch_slots}")
        if self.enabled and self.mode == OffloadMode.NONE:
            raise ValueError("OffloadPolicy.enabled=True requires mode != 'none'")


@dataclass(frozen=True)
class OffloadBudgetEstimate(BaseConfig):
    """Analytical VRAM, host RAM, and PCIe transfer-overlap estimate for an MoE setup."""

    device_vram_gb: float
    total_model_params: int
    active_params_per_token: int
    device_resident_gb: float
    device_without_offload_gb: float
    host_ram_required_gb: float
    fits_on_device: bool
    fits_without_offload: bool
    bytes_per_expert_transfer: int
    cold_fetch_ms_per_expert: float
    min_tokens_to_hide_pcie: int


def estimate_moe_offload_budget(
    *,
    device_vram_gb: float,
    trunk_params: int,
    num_experts: int,
    params_per_expert: int,
    active_k: int,
    policy: OffloadPolicy,
    trunk_dtype: DtypeName = DtypeName.BF16,
    training: bool = True,
    activation_and_kv_gb: float = 6.0,
    pcie_bandwidth_gb_s: float = 48.0,
    device_compute_tflops: float = 250.0,
) -> OffloadBudgetEstimate:
    """Estimate VRAM, host RAM, and PCIe compute-hiding batch threshold for an offloaded MoE.

    Note: `params_per_expert` may represent either one full-model expert column across all
    layers (e.g., ~1B params per expert across L layers) or one layer's expert slice; pass
    `device_cache_slots` and `prefetch_slots` at the matching granularity.
    """
    if device_vram_gb <= 0 or num_experts < 1 or params_per_expert <= 0:
        raise ValueError("device_vram_gb, num_experts, and params_per_expert must be > 0")

    gib = float(1024**3)
    trunk_b = _BYTES_PER_PARAM[trunk_dtype]
    exp_b = _BYTES_PER_PARAM[policy.transport_dtype]

    # Training multiplier: weights + grads + FP32 master + 2 optim states (AdamW/Muon ~ 12-16 B/param)
    # Using 12 B/param for FP32 master (4) + grad (2-4) + momentum/second-moment (4-8 -> ~12 avg w/ Muon)
    train_state_b_per_param = 12.0 if training else 0.0

    total_routed_params = num_experts * params_per_expert
    total_params = trunk_params + total_routed_params
    active_params = trunk_params + active_k * params_per_expert

    trunk_mem_gb = trunk_params * (trunk_b + (train_state_b_per_param if training else 0.0)) / gib
    all_experts_device_gb = (
        total_routed_params * (exp_b + (train_state_b_per_param if training else 0.0)) / gib
    )
    without_offload_gb = trunk_mem_gb + all_experts_device_gb + activation_and_kv_gb

    if not policy.enabled:
        resident_gb = without_offload_gb
        host_gb = 0.0
    else:
        resident_slots = min(num_experts, policy.device_cache_slots + policy.prefetch_slots)
        # On device: weights + active gradient buffer for resident/staging slots only
        slot_b = exp_b + (2.0 if training else 0.0)
        resident_experts_gb = resident_slots * params_per_expert * slot_b / gib
        resident_gb = trunk_mem_gb + resident_experts_gb + activation_and_kv_gb

        # Host RAM holds all E experts in transport/master precision + offloaded optimizer states
        host_b_per_param = (
            (4.0 + 8.0) if (training and policy.offload_optimizer_states) else exp_b
        )
        host_gb = total_routed_params * host_b_per_param / gib

    transfer_bytes = round(params_per_expert * exp_b)
    bw_bytes_per_ms = max(1e-6, pcie_bandwidth_gb_s * 1e9 / 1000.0)
    cold_fetch_ms = transfer_bytes / bw_bytes_per_ms

    # Compute FLOPs per token through one expert: ~2 * params (fwd) or ~6 * params (fwd+bwd)
    flops_per_tok = (6.0 if training else 2.0) * float(params_per_expert)
    # Tokens needed so compute time >= PCIe fetch time (compute-bound crossover)
    target_compute_flops = (cold_fetch_ms / 1000.0) * (device_compute_tflops * 1e12)
    min_tokens = max(1, int(np.ceil(target_compute_flops / max(flops_per_tok, 1.0))))

    return OffloadBudgetEstimate(
        device_vram_gb=round(device_vram_gb, 2),
        total_model_params=total_params,
        active_params_per_token=active_params,
        device_resident_gb=round(resident_gb, 2),
        device_without_offload_gb=round(without_offload_gb, 2),
        host_ram_required_gb=round(host_gb, 2),
        fits_on_device=resident_gb <= device_vram_gb,
        fits_without_offload=without_offload_gb <= device_vram_gb,
        bytes_per_expert_transfer=transfer_bytes,
        cold_fetch_ms_per_expert=round(cold_fetch_ms, 3),
        min_tokens_to_hide_pcie=min_tokens,
    )


@dataclass
class OffloadTelemetry:
    """Live H2D/D2H traffic and cache hit-rate counters for an `ExpertOffloadStore`."""

    cache_hits: int = 0
    cache_misses: int = 0
    evictions: int = 0
    bytes_h2d: int = 0
    bytes_d2h: int = 0

    @property
    def total_requests(self) -> int:
        return self.cache_hits + self.cache_misses

    @property
    def hit_rate_pct(self) -> float:
        if self.total_requests == 0:
            return 0.0
        return 100.0 * self.cache_hits / self.total_requests


class ExpertOffloadStore:
    """Host-RAM expert store with bounded device LRU cache and optional host optimizer states.

    Works identically in pure NumPy (CPU), JAX (`device_put`/`device_get` via optional
    `to_device_fn`/`to_host_fn`), or PyTorch (`pin_memory` + async CUDA stream copy).
    """

    def __init__(
        self,
        num_experts: int,
        host_experts: Sequence[dict[str, np.ndarray]],
        *,
        device_cache_slots: int = 2,
        to_device_fn: Callable[[np.ndarray], Any] | None = None,
        to_host_fn: Callable[[Any], np.ndarray] | None = None,
    ) -> None:
        if len(host_experts) != num_experts:
            raise ValueError(
                f"Expected {num_experts} expert weight dicts, got {len(host_experts)}"
            )
        self.num_experts = num_experts
        self.device_cache_slots = max(0, int(device_cache_slots))
        self._to_device = to_device_fn if to_device_fn is not None else (lambda a: a)
        self._to_host = to_host_fn if to_host_fn is not None else (lambda a: np.asarray(a))

        # Host-RAM authoritative copies (one dict of arrays per expert)
        self._host_weights: list[dict[str, np.ndarray]] = [
            {k: np.array(v, copy=True) for k, v in exp.items()} for exp in host_experts
        ]
        # Bounded device-resident LRU cache: expert_id -> dict[param_name, device_array]
        self._device_cache: OrderedDict[int, dict[str, Any]] = OrderedDict()
        # Optional host-side optimizer state per expert (e.g. momentum / variance buffers)
        self._host_optim_state: list[dict[str, Any]] = [{} for _ in range(num_experts)]
        self.telemetry = OffloadTelemetry()

    def _expert_nbytes(self, expert_id: int) -> int:
        return sum(int(arr.nbytes) for arr in self._host_weights[expert_id].values())

    def cached_expert_ids(self) -> list[int]:
        """Return currently device-resident expert IDs ordered from LRU -> MRU."""
        return list(self._device_cache.keys())

    def fetch(self, expert_id: int) -> dict[str, Any]:
        """Fetch an expert onto the target device, hitting the LRU cache when resident."""
        if not (0 <= expert_id < self.num_experts):
            raise IndexError(f"expert_id {expert_id} out of range [0, {self.num_experts})")

        if expert_id in self._device_cache:
            self.telemetry.cache_hits += 1
            self._device_cache.move_to_end(expert_id)
            return self._device_cache[expert_id]

        self.telemetry.cache_misses += 1
        self.telemetry.bytes_h2d += self._expert_nbytes(expert_id)
        dev_weights = {
            k: self._to_device(v) for k, v in self._host_weights[expert_id].items()
        }

        if self.device_cache_slots > 0:
            while len(self._device_cache) >= self.device_cache_slots:
                self._device_cache.popitem(last=False)
                self.telemetry.evictions += 1
            self._device_cache[expert_id] = dev_weights

        return dev_weights

    def prefetch(self, expert_ids: Sequence[int]) -> None:
        """Warm the device LRU cache with a sequence of upcoming expert IDs."""
        for eid in expert_ids:
            self.fetch(int(eid))

    def commit_host_update(self, expert_id: int, new_host_weights: dict[str, np.ndarray]) -> None:
        """Write updated host weights back after a host-side optimizer step and refresh/invalidate cache."""
        self._host_weights[expert_id] = {k: np.array(v, copy=True) for k, v in new_host_weights.items()}
        if expert_id in self._device_cache:
            # Refresh hot cached copy so device never serves stale weights
            self.telemetry.bytes_h2d += self._expert_nbytes(expert_id)
            self._device_cache[expert_id] = {
                k: self._to_device(v) for k, v in self._host_weights[expert_id].items()
            }

    def offload_gradients(self, expert_id: int, device_grads: dict[str, Any]) -> dict[str, np.ndarray]:
        """Copy per-expert gradients from device back to host RAM and record D2H bytes."""
        host_grads = {k: self._to_host(v) for k, v in device_grads.items()}
        self.telemetry.bytes_d2h += sum(int(arr.nbytes) for arr in host_grads.values())
        return host_grads

    def apply_host_sgd_step(
        self,
        expert_id: int,
        host_grads: dict[str, np.ndarray],
        *,
        lr: float,
        weight_decay: float = 0.0,
    ) -> None:
        """Apply a lightweight decoupled weight-decay SGD step directly in host RAM."""
        cur = self._host_weights[expert_id]
        updated: dict[str, np.ndarray] = {}
        for k, w in cur.items():
            g = np.asarray(host_grads[k], dtype=np.float32)
            wf: np.ndarray[Any, Any] = w.astype(np.float32)
            if weight_decay > 0.0:
                wf = wf * np.float32(1.0 - lr * weight_decay)
            wf = wf - np.float32(lr) * g
            updated[k] = wf.astype(w.dtype)
        self.commit_host_update(expert_id, updated)

    def get_host_weights(self, expert_id: int) -> dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self._host_weights[expert_id].items()}

    def stack_all_host_weights(self) -> dict[str, np.ndarray]:
        """Stack all `E` host experts into contiguous `[E, ...]` arrays (for checkpointing/parity)."""
        keys = list(self._host_weights[0].keys())
        return {
            k: np.stack([self._host_weights[e][k] for e in range(self.num_experts)], axis=0)
            for k in keys
        }

    @classmethod
    def from_stacked_weights(
        cls,
        stacked: dict[str, Any],
        *,
        device_cache_slots: int = 2,
        to_device_fn: Callable[[np.ndarray], Any] | None = None,
        to_host_fn: Callable[[Any], np.ndarray] | None = None,
    ) -> ExpertOffloadStore:
        """Build an `ExpertOffloadStore` from stacked `[E, ...]` expert parameter arrays."""
        first = next(iter(stacked.values()))
        num_experts = int(first.shape[0])
        host_list = [
            {k: np.asarray(v[e]) for k, v in stacked.items()} for e in range(num_experts)
        ]
        return cls(
            num_experts=num_experts,
            host_experts=host_list,
            device_cache_slots=device_cache_slots,
            to_device_fn=to_device_fn,
            to_host_fn=to_host_fn,
        )


def make_jax_offload_store(
    stacked_experts: dict[str, Any],
    *,
    device_cache_slots: int = 2,
    device: Any = None,
) -> ExpertOffloadStore:
    """Create a JAX-backed `ExpertOffloadStore` using lazy `jax.device_put`/`jax.device_get`."""
    try:
        jax = importlib.import_module("jax")
    except ModuleNotFoundError as exc:
        raise ImportError("JAX is required for `make_jax_offload_store`.") from exc

    target_dev = device if device is not None else jax.devices()[0]
    return ExpertOffloadStore.from_stacked_weights(
        stacked_experts,
        device_cache_slots=device_cache_slots,
        to_device_fn=lambda arr: jax.device_put(arr, target_dev),
        to_host_fn=lambda arr: np.asarray(jax.device_get(arr)),
    )
