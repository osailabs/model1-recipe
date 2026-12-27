#!/usr/bin/env python3
"""Native Tenstorrent Blackhole P150a (``ttnn``) inference engine for OSAI-Kernel-1.

Target model: ``Inkling-2-3.76B-Grafted`` (24 physical layers, 3-pass looped core
``6..17`` -> 48 effective cache slots, 32-expert top-8 SITU MoE + SharedSwiGLUHub,
4-tap static/dynamic ShortConv, FastRPB + dynamic attention sinks,
BlockAttentionResidual + MessageAttentionResidual + MessageGate, Engram sites
``(0, 6, 18)``, PLE on all 24 layers, X0 + Backout, and UnifiedCopyPointerHead).

CPU safety (``AGENTS.md``):
- Zero ``torch`` imports anywhere in this module.
- ``ttnn``, ``tokenizers``, and ``ml_dtypes`` are lazily imported so importing
  this module on CPU-only Windows/Linux passes linting, layering checks, and tests.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import mmap
import struct
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

TILE_SIZE = 32
EPS_NORM = 1e-6
INV_SQRT_5 = 1.0 / math.sqrt(5.0)
INV_3 = 1.0 / 3.0
QK_L2_CLIP_THR = 22.627416997969522  # 16 * sqrt(2)
REL_L2_CLIP_THR = 8.0
KV_PAGE_SIZE = 32
MASK_NEG_VAL = -1.0e4

# Cached lazy handle to ttnn module
_TTNN: Any = None


def _get_ttnn() -> Any:
    """Lazily import ``ttnn`` so CPU-only hosts can import this module safely."""
    global _TTNN
    if _TTNN is None:
        import ttnn  # type: ignore[import-not-found]

        _TTNN = ttnn
    return _TTNN


def _load_tokenizer(model_dir: Path) -> Any:
    from tokenizers import Tokenizer  # type: ignore[import-not-found]

    return Tokenizer.from_file(str(model_dir / "tokenizer.json"))


def _bf16_raw_to_f32(raw_u16: np.ndarray) -> np.ndarray:
    """Convert raw uint16 BF16 bit patterns to float32 without requiring ml_dtypes."""
    return (raw_u16.astype(np.uint32) << 16).view(np.float32)


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _round_up(a: int, mult: int) -> int:
    return ((a + mult - 1) // mult) * mult


def _pcc(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    if af.size == 0 or bf.size == 0:
        return 0.0
    if np.allclose(af, bf, atol=1e-12, rtol=1e-12):
        return 1.0
    sa = float(np.std(af))
    sb = float(np.std(bf))
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    return float(np.corrcoef(af, bf)[0, 1])


def _np_rms_norm(x: np.ndarray, w: np.ndarray | None = None, eps: float = EPS_NORM) -> np.ndarray:
    xf = x.astype(np.float32, copy=False)
    denom = np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + eps)
    y = xf / denom
    if w is not None:
        y = y * w.astype(np.float32, copy=False)
    return y


def _np_l2_clip(x: np.ndarray, scale: np.ndarray | None, thr: float) -> np.ndarray:
    xf = x.astype(np.float32, copy=False)
    if scale is not None:
        xf = xf * scale.astype(np.float32, copy=False)
    nrm = np.sqrt(np.sum(xf * xf, axis=-1, keepdims=True))
    return xf * (thr / np.maximum(nrm, thr))


def _np_sigmoid(x: np.ndarray) -> np.ndarray:
    xf = np.clip(x.astype(np.float32, copy=False), -88.0, 88.0)
    return 1.0 / (1.0 + np.exp(-xf))


def _np_silu(x: np.ndarray) -> np.ndarray:
    return x * _np_sigmoid(x)


def _np_logsumexp(x: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    out = m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))
    return out if keepdims else np.squeeze(out, axis=axis)


def _np_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def _engram_hashes(x0: np.ndarray, x1: np.ndarray, x2: np.ndarray, buckets: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic Bigram / Trigram / Skip-Bigram hashes from SPEC.md (uint64 safe)."""
    mask = np.uint64(buckets - 1)
    u0 = x0.astype(np.uint64)
    u1 = x1.astype(np.uint64)
    u2 = x2.astype(np.uint64)
    c1 = np.uint64(1000003)
    c2 = np.uint64(9176)
    c3 = np.uint64(1315423911)
    c4 = np.uint64(2654435761)
    c5 = np.uint64(2246822519)
    with np.errstate(over="ignore"):
        h_bi = ((u0 * c1) ^ (u1 * c2 + np.uint64(17))) & mask
        h_tri = ((u0 * c1) ^ (u1 * c2) ^ (u2 * c3 + np.uint64(31))) & mask
        h_skip = ((u0 * c4) ^ (u2 * c5 + np.uint64(53))) & mask
    return h_bi.astype(np.uint32), h_tri.astype(np.uint32), h_skip.astype(np.uint32)


def _tau_for_pos(pos: int | np.ndarray, alpha: float, n_floor: float) -> np.ndarray:
    p = np.asarray(pos, dtype=np.float32)
    return 1.0 + alpha * np.log(np.maximum(1.0, (p + 1.0) / n_floor))


def _effective_slot(li: int, loop_pass: int, core_start: int = 6, core_end: int = 18, num_layers: int = 24) -> int:
    """Map (physical layer, core pass) to the 48 independent cache slots."""
    if loop_pass == 0:
        return li
    n_core = core_end - core_start
    return num_layers + (loop_pass - 1) * n_core + (li - core_start)


def _is_full_layer(li: int, full_layers: tuple[int, ...]) -> bool:
    return li in full_layers


def _choose_attn_bucket(needed_len: int, max_seq: int, is_full: bool, swa_window: int) -> int:
    """Choose a coarse power-of-2 KV attention bucket to minimize trace count and region footprint."""
    cap = max_seq if is_full else min(max_seq, swa_window)
    clamped = min(max(1, needed_len), cap)
    for b in (512, 1024, 2048, 4096, 8192, 16384):
        if clamped <= b:
            return min(b, cap)
    return _round_up(clamped, TILE_SIZE)


def _sample_from_probs(probs: np.ndarray, *, top_p: float, rng: np.random.Generator) -> int:
    """Fast exact top-p sampling from normalized 1D float32/float64 probabilities via argpartition."""
    if 0.0 < top_p < 1.0:
        k = min(256, probs.shape[0])
        if k < probs.shape[0]:
            top_idx = np.argpartition(probs, -k)[-k:]
            top_p_vals = probs[top_idx]
            if float(np.sum(top_p_vals)) >= top_p:
                order = np.argsort(top_p_vals)[::-1]
                sorted_idx = top_idx[order]
                sorted_p = top_p_vals[order]
                cutoff = int(np.searchsorted(np.cumsum(sorted_p), top_p, side="left")) + 1
                keep = sorted_idx[: max(1, cutoff)]
                p_keep = probs[keep].astype(np.float64, copy=False)
                p_keep = p_keep / float(np.sum(p_keep))
                return int(rng.choice(keep, p=p_keep))
        order = np.argsort(probs)[::-1]
        sorted_p = probs[order]
        cutoff = int(np.searchsorted(np.cumsum(sorted_p), top_p, side="left")) + 1
        keep = order[: max(1, cutoff)]
        p_keep = probs[keep].astype(np.float64, copy=False)
        p_keep = p_keep / float(np.sum(p_keep))
        return int(rng.choice(keep, p=p_keep))
    p64 = probs.astype(np.float64, copy=False)
    p64 = p64 / float(np.sum(p64))
    return int(rng.choice(probs.shape[0], p=p64))


def _sample_from_logits(
    logits: np.ndarray,
    *,
    temperature: float,
    top_p: float,
    rng: np.random.Generator,
) -> int:
    """Sample a token id from 1D float32 logits (greedy when temperature <= 0)."""
    if temperature <= 0.0:
        return int(np.argmax(logits))
    inv_t = 1.0 / max(1e-6, float(temperature))
    scaled = logits.astype(np.float32, copy=False) * inv_t
    scaled = scaled - float(np.max(scaled))
    probs = np.exp(scaled)
    probs /= float(np.sum(probs))
    return _sample_from_probs(probs, top_p=top_p, rng=rng)


# ---------------------------------------------------------------------------
# Zero-copy Mmap Safetensors loader (no torch, optional ml_dtypes)
# ---------------------------------------------------------------------------

_NP_SIMPLE_DTYPES: dict[str, Any] = {
    "F32": np.float32,
    "F16": np.float16,
    "U8": np.uint8,
    "I8": np.int8,
    "U16": np.uint16,
    "I16": np.int16,
    "I32": np.int32,
    "I64": np.int64,
    "U32": np.uint32,
    "U64": np.uint64,
}


class MmapSafetensors:
    """Read-only mmap reader for HuggingFace ``.safetensors`` files without torch."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._f = open(path, "rb")  # noqa: SIM115
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        (hdr_len,) = struct.unpack("<Q", self._mm[:8])
        self._hdr: dict[str, Any] = json.loads(self._mm[8 : 8 + hdr_len])
        self._data_off = 8 + hdr_len

    def keys(self) -> list[str]:
        return [k for k in self._hdr if k != "__metadata__"]

    def has(self, key: str) -> bool:
        return key in self._hdr

    def get_f32(self, key: str) -> np.ndarray:
        meta = self._hdr[key]
        dtype_name = meta["dtype"]
        shape = tuple(meta["shape"])
        s, e = meta["data_offsets"]
        offset = self._data_off + s
        nbytes = e - s
        if dtype_name == "BF16":
            raw = np.frombuffer(self._mm, dtype=np.uint16, count=nbytes // 2, offset=offset)
            return _bf16_raw_to_f32(raw).reshape(shape)
        if dtype_name == "F32":
            return np.frombuffer(self._mm, dtype=np.float32, count=nbytes // 4, offset=offset).reshape(shape).copy()
        if dtype_name in _NP_SIMPLE_DTYPES:
            dt = _NP_SIMPLE_DTYPES[dtype_name]
            count = nbytes // np.dtype(dt).itemsize
            return np.frombuffer(self._mm, dtype=dt, count=count, offset=offset).reshape(shape).astype(np.float32)
        # Fallback via ml_dtypes if available
        import ml_dtypes  # type: ignore[import-not-found]

        dt_map = {
            "F8_E4M3": ml_dtypes.float8_e4m3fn,
            "F8_E5M2": ml_dtypes.float8_e5m2,
        }
        dt = dt_map[dtype_name]
        count = nbytes // np.dtype(dt).itemsize
        return np.frombuffer(self._mm, dtype=dt, count=count, offset=offset).reshape(shape).astype(np.float32)

    def close(self) -> None:
        with contextlib.suppress(BufferError):
            self._mm.close()
        with contextlib.suppress(Exception):
            self._f.close()


class OSAIKernel1Weights:
    """Unified accessor over ``model.safetensors`` + ``osai_graft.safetensors``."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        self.base = MmapSafetensors(model_dir / "model.safetensors")
        graft_path = model_dir / "osai_graft.safetensors"
        self.graft = MmapSafetensors(graft_path) if graft_path.exists() else None

    def has(self, key: str) -> bool:
        if self.base.has(key):
            return True
        return self.graft is not None and self.graft.has(key)

    def get_f32(self, key: str) -> np.ndarray:
        if self.base.has(key):
            return self.base.get_f32(key)
        if self.graft is not None and self.graft.has(key):
            return self.graft.get_f32(key)
        raise KeyError(f"Tensor key not found in model/graft safetensors: {key}")

    def close(self) -> None:
        self.base.close()
        if self.graft is not None:
            self.graft.close()


# ---------------------------------------------------------------------------
# Model Config (supports config.json + graft_config.json with SPEC defaults)
# ---------------------------------------------------------------------------

@dataclass
class OSAIKernel1Config:
    hidden_size: int = 2304
    num_hidden_layers: int = 24
    core_start: int = 6
    core_end: int = 18
    num_passes: int = 3
    n_layers_per_attn_res_block: int = 6
    full_layers: tuple[int, ...] = (5, 11, 17, 23)
    sliding_window_size: int = 1024
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    qk_l2_clip_threshold: float = QK_L2_CLIP_THR
    d_rel: int = 16
    rel_extent: int = 1024
    rel_l2_clip_threshold: float = REL_L2_CLIP_THR
    log_scaling_alpha: float = 0.1
    log_scaling_n_floor: float = 8192.0
    conv_kernel_size: int = 4
    rms_norm_eps: float = EPS_NORM
    n_routed_experts: int = 32
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 384
    route_scale: float = 8.0
    mlp_gate_softcap: float = 4.0
    mlp_up_softcap: float = 25.0
    vocab_size: int = 201024
    unpadded_vocab_size: int = 200058
    final_logit_softcapping: float = 30.0
    eos_token_id: int = 199999
    pad_token_id: int = 0
    # Grafts
    enable_shared_hub: bool = True
    d_hub: int = 384
    enable_engrams: bool = True
    engram_sites: tuple[int, ...] = (0, 6, 18)
    engram_buckets: int = 65536
    engram_d_head: int = 32
    enable_ple: bool = True
    ple_buckets: int = 16384
    d_ple: int = 64
    enable_loop_moe_bias: bool = True
    enable_x0_backout: bool = True
    enable_copy_pointer: bool = True
    d_ptr: int = 128
    d_ctrl: int = 64

    @property
    def n_core(self) -> int:
        return self.core_end - self.core_start

    @property
    def num_effective_layers(self) -> int:
        return self.num_hidden_layers + (self.num_passes - 1) * self.n_core

    @property
    def attn_scale(self) -> float:
        return float(self.head_dim**-0.5)

    @property
    def q_dim(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def rel_dim(self) -> int:
        return self.num_attention_heads * self.d_rel

    @property
    def gqa_group(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @classmethod
    def from_model_dir(cls, model_dir: Path) -> OSAIKernel1Config:
        raw_cfg: dict[str, Any] = {}
        cfg_path = model_dir / "config.json"
        if cfg_path.exists():
            with open(cfg_path, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data.get("text_config"), dict):
                raw_cfg.update(data["text_config"])
            elif isinstance(data.get("model_config"), dict):
                raw_cfg.update(data["model_config"])
            else:
                raw_cfg.update(data)
        graft_cfg: dict[str, Any] = {}
        g_path = model_dir / "graft_config.json"
        if g_path.exists():
            with open(g_path, encoding="utf-8") as f:
                graft_cfg = json.load(f)

        layer_types = raw_cfg.get("layer_types")
        if isinstance(layer_types, list) and layer_types:
            full_layers = tuple(i for i, t in enumerate(layer_types) if t == "hybrid")
        else:
            full_layers = (5, 11, 17, 23)

        engram_sites_raw = graft_cfg.get("engram_sites", (0, 6, 18))
        return cls(
            hidden_size=int(raw_cfg.get("hidden_size", 2304)),
            num_hidden_layers=int(raw_cfg.get("num_hidden_layers", 24)),
            core_start=int(raw_cfg.get("core_start", raw_cfg.get("middle_cycle_start", 6))),
            core_end=int(raw_cfg.get("core_end", raw_cfg.get("middle_cycle_end", 18))),
            num_passes=int(raw_cfg.get("num_passes", raw_cfg.get("middle_cycle_passes", 3))),
            n_layers_per_attn_res_block=int(raw_cfg.get("n_layers_per_attn_res_block", 6)),
            full_layers=full_layers,
            sliding_window_size=int(raw_cfg.get("sliding_window_size", 1024)),
            num_attention_heads=int(raw_cfg.get("num_attention_heads", 24)),
            num_key_value_heads=int(raw_cfg.get("num_key_value_heads", 8)),
            head_dim=int(raw_cfg.get("head_dim", 128)),
            qk_l2_clip_threshold=float(raw_cfg.get("qk_l2_clip_threshold", QK_L2_CLIP_THR)),
            d_rel=int(raw_cfg.get("d_rel", 16)),
            rel_extent=int(raw_cfg.get("rel_extent", 1024)),
            rel_l2_clip_threshold=float(raw_cfg.get("rel_l2_clip_threshold", REL_L2_CLIP_THR)),
            log_scaling_alpha=float(raw_cfg.get("log_scaling_alpha", 0.1)),
            log_scaling_n_floor=float(raw_cfg.get("log_scaling_n_floor", 8192.0)),
            conv_kernel_size=int(raw_cfg.get("conv_kernel_size", 4)),
            rms_norm_eps=float(raw_cfg.get("rms_norm_eps", EPS_NORM)),
            n_routed_experts=int(raw_cfg.get("n_routed_experts", 32)),
            num_experts_per_tok=int(raw_cfg.get("num_experts_per_tok", 8)),
            moe_intermediate_size=int(raw_cfg.get("moe_intermediate_size", 384)),
            route_scale=float(raw_cfg.get("route_scale", 8.0)),
            mlp_gate_softcap=float(raw_cfg.get("mlp_gate_softcap", 4.0)),
            mlp_up_softcap=float(raw_cfg.get("mlp_up_softcap", 25.0)),
            vocab_size=int(raw_cfg.get("vocab_size", 201024)),
            unpadded_vocab_size=int(raw_cfg.get("unpadded_vocab_size", 200058)),
            final_logit_softcapping=float(raw_cfg.get("final_logit_softcapping", 30.0)),
            eos_token_id=int(raw_cfg.get("eos_token_id") if raw_cfg.get("eos_token_id") is not None else 199999),
            pad_token_id=int(raw_cfg.get("pad_token_id") if raw_cfg.get("pad_token_id") is not None else 0),
            enable_shared_hub=bool(graft_cfg.get("enable_shared_hub", True)),
            d_hub=int(graft_cfg.get("d_hub", 384)),
            enable_engrams=bool(graft_cfg.get("enable_engrams", True)),
            engram_sites=tuple(int(x) for x in engram_sites_raw),
            engram_buckets=int(graft_cfg.get("engram_buckets", 65536)),
            engram_d_head=int(graft_cfg.get("engram_d_head", 32)),
            enable_ple=bool(graft_cfg.get("enable_ple", True)),
            ple_buckets=int(graft_cfg.get("ple_buckets", 16384)),
            d_ple=int(graft_cfg.get("d_ple", 64)),
            enable_loop_moe_bias=bool(graft_cfg.get("enable_loop_moe_bias", True)),
            enable_x0_backout=bool(graft_cfg.get("enable_x0_backout", True)),
            enable_copy_pointer=bool(graft_cfg.get("enable_copy_pointer", True)),
            d_ptr=int(graft_cfg.get("d_ptr", 128)),
        )


# ---------------------------------------------------------------------------
# ttnn Hardware & Cache Helpers (proven Blackhole P150a patterns)
# ---------------------------------------------------------------------------

def dram_shard_mem(device: Any, k: int, n: int) -> Any:
    """WIDTH_SHARDED DRAM memory config across all 8 Blackhole GDDR6 banks."""
    ttnn = _get_ttnn()
    dg = device.dram_grid_size()
    banks = int(dg.x * dg.y)
    w = _ceil_div(n // TILE_SIZE, banks) * TILE_SIZE
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(dg.x - 1, dg.y - 1))}),
            [k, w],
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )


def l1_width_mem(width: int, grid: tuple[int, int] = (8, 8), height: int = TILE_SIZE) -> Any:
    """L1 WIDTH_SHARDED memory config for DRAM-sharded decode matmul activations."""
    ttnn = _get_ttnn()
    tiles = width // TILE_SIZE
    max_cores = grid[0] * grid[1]
    count = max(c for c in range(1, max_cores + 1) if tiles % c == 0)
    cores = ttnn.num_cores_to_corerangeset(count, ttnn.CoreCoord(*grid), row_wise=True)
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(cores, [height, width // count], ttnn.ShardOrientation.ROW_MAJOR),
    )


def _disjoint_kv_update_mems(max_batch: int, head_dim: int) -> tuple[Any, Any]:
    """Disjoint L1 HEIGHT_SHARDED configs for batched ``paged_fused_update_cache`` (1 <= B <= 32)."""
    ttnn = _get_ttnn()
    full_rows, rem = divmod(max_batch, 8)
    k_ranges: set[Any] = set()
    v_ranges: set[Any] = set()
    if full_rows > 0:
        k_ranges.add(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, full_rows - 1)))
        v_ranges.add(ttnn.CoreRange(ttnn.CoreCoord(0, 4), ttnn.CoreCoord(7, 4 + full_rows - 1)))
    if rem > 0:
        k_ranges.add(ttnn.CoreRange(ttnn.CoreCoord(0, full_rows), ttnn.CoreCoord(rem - 1, full_rows)))
        v_ranges.add(ttnn.CoreRange(ttnn.CoreCoord(0, 4 + full_rows), ttnn.CoreCoord(rem - 1, 4 + full_rows)))
    k_mem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(ttnn.CoreRangeSet(k_ranges), [TILE_SIZE, head_dim], ttnn.ShardOrientation.ROW_MAJOR),
    )
    v_mem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(ttnn.CoreRangeSet(v_ranges), [TILE_SIZE, head_dim], ttnn.ShardOrientation.ROW_MAJOR),
    )
    return k_mem, v_mem


def _pack_queries_mat(queries: list[Any], inv_sqrt_d: float, device: Any) -> tuple[Any, int]:
    """Pack ``n_q`` ``[1, 1, 1, D]`` BlockAttnRes queries into one pre-scaled ``[1, 1, D, 32]`` matrix."""
    ttnn = _get_ttnn()
    n_q = len(queries)
    if n_q == 0:
        return None, 0
    vecs = [download_f32(q).reshape(-1) for q in queries]
    d = vecs[0].shape[0]
    mat = np.zeros((1, 1, d, TILE_SIZE), dtype=np.float32)
    for idx, v in enumerate(vecs):
        mat[0, 0, :, idx] = v * inv_sqrt_d
    return upload_tensor(mat, device, ttnn.bfloat16), n_q


def move_mem(t: Any, mem: Any, *, dealloc_src: bool = True) -> Any:
    ttnn = _get_ttnn()
    if t.memory_config() == mem:
        return t
    out = ttnn.to_memory_config(t, mem)
    if dealloc_src:
        ttnn.deallocate(t)
    return out


def upload_tensor(
    arr: np.ndarray,
    device: Any,
    dtype: Any,
    layout: Any | None = None,
    mem: Any | None = None,
) -> Any:
    """Upload a NumPy array to Blackhole with fast on-device tilize+cast for large 2D matrices."""
    ttnn = _get_ttnn()
    if layout is None:
        layout = ttnn.TILE_LAYOUT
    if mem is None:
        mem = ttnn.DRAM_MEMORY_CONFIG

    arr_c = np.ascontiguousarray(arr, dtype=np.float32)
    t = ttnn.Tensor(arr_c, ttnn.float32)
    if (
        layout == ttnn.TILE_LAYOUT
        and arr_c.ndim == 2
        and arr_c.shape[0] % TILE_SIZE == 0
        and arr_c.shape[1] % TILE_SIZE == 0
        and arr_c.size >= 512 * 1024
    ):
        try:
            t_rm = ttnn.to_device(t, device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            t_tile = ttnn.to_layout(t_rm, ttnn.TILE_LAYOUT, dtype=dtype, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(t_rm)
            if mem != ttnn.DRAM_MEMORY_CONFIG:
                t_out = ttnn.to_memory_config(t_tile, mem)
                ttnn.deallocate(t_tile)
                return t_out
            return t_tile
        except Exception:
            pass
    if layout == ttnn.TILE_LAYOUT:
        t = ttnn.to_layout(t, ttnn.TILE_LAYOUT)
    t_dev = ttnn.to_device(t, device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    if dtype != ttnn.float32 or mem != ttnn.DRAM_MEMORY_CONFIG:
        if dtype != ttnn.float32:
            t_out = ttnn.typecast(t_dev, dtype, memory_config=mem)
        else:
            t_out = ttnn.to_memory_config(t_dev, mem)
        ttnn.deallocate(t_dev)
        return t_out
    return t_dev


def upload_u32(arr: np.ndarray, device: Any, mem: Any | None = None) -> Any:
    ttnn = _get_ttnn()
    if mem is None:
        mem = ttnn.DRAM_MEMORY_CONFIG
    return ttnn.to_device(ttnn.Tensor(np.ascontiguousarray(arr, dtype=np.uint32), ttnn.uint32), device, memory_config=mem)


def upload_i32(arr: np.ndarray, device: Any, mem: Any | None = None) -> Any:
    ttnn = _get_ttnn()
    if mem is None:
        mem = ttnn.DRAM_MEMORY_CONFIG
    return ttnn.to_device(ttnn.Tensor(np.ascontiguousarray(arr, dtype=np.int32), ttnn.int32), device, memory_config=mem)


def download_f32(t: Any) -> np.ndarray:
    ttnn = _get_ttnn()
    if t.dtype == ttnn.float32 and t.layout == ttnn.ROW_MAJOR_LAYOUT and t.memory_config() == ttnn.DRAM_MEMORY_CONFIG:
        return np.asarray(ttnn.from_device(t).to_numpy(), dtype=np.float32)
    t_d = t if t.memory_config() == ttnn.DRAM_MEMORY_CONFIG else ttnn.to_memory_config(t, ttnn.DRAM_MEMORY_CONFIG)
    tf = t_d if t_d.dtype == ttnn.float32 else ttnn.typecast(t_d, ttnn.float32)
    t_host = ttnn.from_device(tf)
    if t_host.layout != ttnn.ROW_MAJOR_LAYOUT:
        t_host = ttnn.to_layout(t_host, ttnn.ROW_MAJOR_LAYOUT)
    out = np.asarray(t_host.to_numpy(), dtype=np.float32)
    if tf is not t_d:
        ttnn.deallocate(tf)
    if t_d is not t:
        ttnn.deallocate(t_d)
    return out


def download_u32(t: Any) -> np.ndarray:
    ttnn = _get_ttnn()
    t_host = ttnn.from_device(t)
    if t_host.layout != ttnn.ROW_MAJOR_LAYOUT:
        t_host = ttnn.to_layout(t_host, ttnn.ROW_MAJOR_LAYOUT)
    return np.asarray(t_host.to_numpy(), dtype=np.uint32)


def load_or_build(cache_file: Path | None, device: Any, build_fn: Callable[[], Any]) -> Any:
    """Load persistent NVMe ``tensorbin`` if present, otherwise build & dump once."""
    ttnn = _get_ttnn()
    if cache_file is not None and cache_file.exists():
        return ttnn.load_tensor(str(cache_file), device=device)
    t = build_fn()
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        ttnn.dump_tensor(str(cache_file), t)
    return t


def make_dram_sharded_pc(
    k: int,
    n: int,
    *,
    grid: tuple[int, int] = (8, 8),
    num_workers_per_dram_bank: int = 2,
    preferred_in0_block_w: int = 4,
    num_dram_banks: int = 8,
) -> tuple[Any, Any] | None:
    """Build matched ``(l1_in_mem, MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig)``."""
    ttnn = _get_ttnn()
    if k % TILE_SIZE != 0 or n % TILE_SIZE != 0:
        return None
    k_tiles = k // TILE_SIZE
    n_tiles = n // TILE_SIZE
    max_cores = grid[0] * grid[1]
    in_cores = max(c for c in range(1, max_cores + 1) if k_tiles % c == 0)
    if in_cores < num_dram_banks:
        return None
    shard_tiles_per_bank = _ceil_div(n_tiles, num_dram_banks)
    eff_workers = min(num_workers_per_dram_bank, in_cores // num_dram_banks)
    while eff_workers > 1 and shard_tiles_per_bank % eff_workers != 0:
        eff_workers -= 1
    if eff_workers < 1:
        return None
    tiles_per_in_core = k_tiles // in_cores
    in0_block_w = next((b for b in (preferred_in0_block_w, 4, 2, 1) if tiles_per_in_core % b == 0), 1)
    per_core_n = math.ceil(n_tiles / in_cores)
    if per_core_n <= 0:
        return None
    l1_mem = l1_width_mem(k, grid=grid, height=TILE_SIZE)
    pc = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
        in0_block_w=in0_block_w,
        per_core_M=1,
        per_core_N=per_core_n,
        num_workers_per_dram_bank=eff_workers,
    )
    return l1_mem, pc


def make_prefill_matmul_pc(
    s_pad: int,
    k: int,
    n: int,
    grid: tuple[int, int] = (11, 10),
    in0_block_w: int = 4,
    max_bm: int = 4,
    dram_sharded: bool = True,
) -> Any:
    ttnn = _get_ttnn()
    gx, gy = grid
    pm = max(1, math.ceil((s_pad // TILE_SIZE) / gy))
    pn = max(1, math.ceil((n // TILE_SIZE) / gx))
    bm = next(b for b in range(min(max_bm, pm), 0, -1) if pm % b == 0)
    bn = pn if dram_sharded else next(b for b in range(min(4, pn), 0, -1) if pn % b == 0)
    subh, subw = next(
        (h, w) for h, w in ((4, 1), (2, 2), (1, 4), (1, 3), (2, 1), (1, 2), (1, 1)) if bm % h == 0 and bn % w == 0
    )
    k_tiles = k // TILE_SIZE
    bw = next((b for b in (in0_block_w, 2, 1) if k_tiles % b == 0), 1)
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(gx, gy),
        in0_block_w=bw,
        out_subblock_h=subh,
        out_subblock_w=subw,
        out_block_h=bm,
        out_block_w=bn,
        per_core_M=pm,
        per_core_N=pn,
        transpose_mcast=False,
        fused_activation=None,
        fuse_batch=False,
    )


class _DRAMLinear:
    """Wrapper over a WIDTH_SHARDED DRAM weight supporting fast decode & 2D prefill with safe fallback."""

    _warned_keys: ClassVar[set[str]] = set()

    def __init__(
        self,
        name: str,
        weight: Any,
        k: int,
        n: int,
        compute_cfg: Any,
        *,
        out_dtype: Any,
        num_workers_per_dram_bank: int = 2,
        in0_block_w: int = 4,
    ) -> None:
        self.name = name
        self.weight = weight
        self.k = k
        self.n = n
        self.compute_cfg = compute_cfg
        self.out_dtype = out_dtype
        self._dec_cfg = make_dram_sharded_pc(
            k,
            n,
            grid=(8, 8),
            num_workers_per_dram_bank=num_workers_per_dram_bank,
            preferred_in0_block_w=in0_block_w,
        )
        self._use_dram_pc = self._dec_cfg is not None
        self._interleaved_weight: Any | None = None

    def _get_interleaved_weight(self) -> Any:
        ttnn = _get_ttnn()
        if self.weight.memory_config() == ttnn.DRAM_MEMORY_CONFIG:
            return self.weight
        if self._interleaved_weight is None:
            try:
                self._interleaved_weight = ttnn.to_memory_config(self.weight, ttnn.DRAM_MEMORY_CONFIG)
            except Exception:
                w_host = ttnn.from_device(self.weight)
                self._interleaved_weight = ttnn.to_device(
                    w_host, self.weight.device(), memory_config=ttnn.DRAM_MEMORY_CONFIG
                )
        return self._interleaved_weight

    def __call__(self, x: Any, *, bias: Any | None = None, dealloc_x: bool = False) -> Any:
        ttnn = _get_ttnn()
        m_dim = x.shape[-2]
        if m_dim == TILE_SIZE and self._use_dram_pc and self._dec_cfg is not None and bias is None:
            l1_mem, pc = self._dec_cfg
            try:
                x_in = x if x.memory_config() == l1_mem else ttnn.to_memory_config(x, l1_mem)
                out_l1 = ttnn.linear(
                    x_in,
                    self.weight,
                    program_config=pc,
                    compute_kernel_config=self.compute_cfg,
                    dtype=self.out_dtype,
                    memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                )
                if x_in is not x:
                    ttnn.deallocate(x_in)
                if dealloc_x:
                    ttnn.deallocate(x)
                out = move_mem(out_l1, ttnn.DRAM_MEMORY_CONFIG)
                return out
            except Exception as exc:
                self._use_dram_pc = False
                if self.name not in _DRAMLinear._warned_keys:
                    _DRAMLinear._warned_keys.add(self.name)
                    print(
                        f"[ttnn_engine] Falling back to generic DRAM linear for {self.name} "
                        f"(K={self.k}, N={self.n}): {exc}",
                        flush=True,
                    )

        w_inter = self._get_interleaved_weight()
        # Prefill 2D multicast or safe generic DRAM linear
        if m_dim >= 64 and self.k % TILE_SIZE == 0 and self.n % TILE_SIZE == 0:
            try:
                pc_pf = make_prefill_matmul_pc(
                    m_dim, self.k, self.n, grid=(11, 10), in0_block_w=4, max_bm=4, dram_sharded=False
                )
                out = ttnn.linear(
                    x,
                    w_inter,
                    bias=bias,
                    program_config=pc_pf,
                    compute_kernel_config=self.compute_cfg,
                    dtype=self.out_dtype,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                if dealloc_x:
                    ttnn.deallocate(x)
                return out
            except Exception:
                pass

        x_d = x if x.memory_config() == ttnn.DRAM_MEMORY_CONFIG else ttnn.to_memory_config(x, ttnn.DRAM_MEMORY_CONFIG)
        out = ttnn.linear(
            x_d,
            w_inter,
            bias=bias,
            compute_kernel_config=self.compute_cfg,
            dtype=self.out_dtype,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        if x_d is not x:
            ttnn.deallocate(x_d)
        if dealloc_x:
            ttnn.deallocate(x)
        return out


# ---------------------------------------------------------------------------
# Lightweight CPU/NumPy UnifiedCopyPointerHead (exact parity, < 0.1 ms/step)
# ---------------------------------------------------------------------------

class _CopyPointerCPUState:
    """Incremental exact ``UnifiedCopyPointerHead`` in FP32 NumPy."""

    def __init__(
        self,
        q_proj: np.ndarray,
        k_proj: np.ndarray,
        copy_offset_w: np.ndarray,
        copy_offset_b: float,
        qk_scale: float,
        log_slope_raw: float,
        unpadded_vocab: int,
        max_batch: int,
        max_seq: int,
    ) -> None:
        self.q_proj = q_proj.astype(np.float32, copy=False)  # [d_ptr, D]
        self.k_proj = k_proj.astype(np.float32, copy=False)  # [d_ptr, D]
        self.copy_offset_w = copy_offset_w.astype(np.float32, copy=False).reshape(-1)  # [D]
        self.copy_offset_b = float(copy_offset_b)
        self.qk_scale = float(qk_scale) / math.sqrt(float(self.q_proj.shape[0]))
        slope = min(float(np.log1p(np.exp(min(log_slope_raw, 40.0)))), 4.0)
        self.slope = slope
        self.d_ptr = int(self.q_proj.shape[0])
        self.half_d = self.d_ptr // 2
        self.unpadded_vocab = int(unpadded_vocab)
        self.max_batch = max_batch
        self.max_seq = max_seq

        # Precompute relative distance base prior values for d = 0..max_seq-1
        d = np.arange(max_seq, dtype=np.float32)
        self._raw_prior = -self.slope * np.log(np.abs(d - 1.0) + 1.0)

        self.k_hist = np.zeros((max_batch, max_seq, self.d_ptr), dtype=np.float32)
        self.k_raw_prev = np.zeros((max_batch, self.half_d), dtype=np.float32)
        self.token_hist = np.zeros((max_batch, max_seq), dtype=np.int32)
        self.lengths = np.zeros((max_batch,), dtype=np.int32)

    def reset_slot(self, b: int) -> None:
        self.k_raw_prev[b] = 0.0
        self.lengths[b] = 0

    def reset_all(self) -> None:
        self.k_raw_prev[:] = 0.0
        self.lengths[:] = 0

    def _log_prior_row(self, t: int) -> np.ndarray:
        # j in 0..t -> d = t - j
        raw = self._raw_prior[t::-1]
        return raw - _np_logsumexp(raw, axis=-1)

    def prefill_slot(self, b: int, h_seq: np.ndarray, token_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Process prompt hidden states ``[S, D]`` and token ids ``[S]``.

        Returns ``(p_scores_last [S], token_ids [S])`` for the final prompt token.
        """
        s_len = h_seq.shape[0]
        h_n = _np_rms_norm(h_seq, None, EPS_NORM)
        k_raw = _np_rms_norm(h_n @ self.k_proj.T, None, EPS_NORM)  # [S, d_ptr]
        k_shifted = np.empty_like(k_raw)
        k_shifted[0, : self.half_d] = 0.0
        if s_len > 1:
            k_shifted[1:, : self.half_d] = k_raw[:-1, : self.half_d]
        k_shifted[:, self.half_d :] = k_raw[:, self.half_d :]

        self.k_hist[b, :s_len] = k_shifted
        self.k_raw_prev[b] = k_raw[s_len - 1, : self.half_d]
        self.token_hist[b, :s_len] = token_ids.astype(np.int32)
        self.lengths[b] = s_len

        t = s_len - 1
        q_last = _np_rms_norm(h_n[t] @ self.q_proj.T, None, EPS_NORM)
        off = float(np.dot(h_n[t], self.copy_offset_w) + self.copy_offset_b)
        p_scores = (self.k_hist[b, :s_len] @ q_last) * self.qk_scale + off + self._log_prior_row(t)
        return p_scores.astype(np.float32), self.token_hist[b, :s_len]

    def step_slot(
        self, b: int, h_vec: np.ndarray, token_id: int, *, compute_scores: bool = True
    ) -> tuple[np.ndarray, np.ndarray]:
        """Incremental single-token update for batch slot ``b``."""
        t = int(self.lengths[b])
        h_n = _np_rms_norm(h_vec.reshape(1, -1), None, EPS_NORM)[0]
        k_raw = _np_rms_norm(h_n @ self.k_proj.T, None, EPS_NORM)
        k_cur = np.empty((self.d_ptr,), dtype=np.float32)
        k_cur[: self.half_d] = self.k_raw_prev[b]
        k_cur[self.half_d :] = k_raw[self.half_d :]
        self.k_raw_prev[b] = k_raw[: self.half_d]
        self.k_hist[b, t] = k_cur
        self.token_hist[b, t] = int(token_id)
        self.lengths[b] = t + 1
        if not compute_scores:
            return np.empty((0,), dtype=np.float32), self.token_hist[b, : t + 1]

        q_t = _np_rms_norm(h_n @ self.q_proj.T, None, EPS_NORM)
        off = float(np.dot(h_n, self.copy_offset_w) + self.copy_offset_b)
        p_scores = (self.k_hist[b, : t + 1] @ q_t) * self.qk_scale + off + self._log_prior_row(t)
        return p_scores.astype(np.float32), self.token_hist[b, : t + 1]

    def combine_and_sample(
        self,
        v_logits: np.ndarray,
        p_scores: np.ndarray,
        all_ids: np.ndarray,
        *,
        temperature: float,
        top_p: float,
        rng: np.random.Generator,
        return_logp: bool = False,
    ) -> tuple[int, np.ndarray | None]:
        """Combine vocab logits + copy-pointer scores per SPEC.md line 188 (fast single-pass)."""
        v = v_logits[: self.unpadded_vocab].astype(np.float32, copy=False)
        m_v = float(np.max(v))
        ex_v = np.exp(v - m_v)
        sum_v = float(np.sum(ex_v))
        logz_v = m_v + math.log(max(sum_v, 1e-30))
        p_scaled = p_scores.astype(np.float32, copy=False) + logz_v

        if temperature <= 0.0 or abs(temperature - 1.0) < 1e-6:
            # Reuse ex_v directly without a second 200k-element exp!
            m_p = float(np.max(p_scaled)) if p_scaled.size > 0 else m_v
            if m_p > m_v:
                scale = math.exp(m_v - m_p)
                out_w = ex_v * scale
                ex_p = np.exp(p_scaled - m_p)
            else:
                out_w = ex_v
                ex_p = np.exp(p_scaled - m_v)
        else:
            inv_t = 1.0 / float(temperature)
            v_t = v * inv_t
            p_t = p_scaled * inv_t
            m_all = max(float(np.max(v_t)), float(np.max(p_t)) if p_t.size > 0 else -1e30)
            out_w = np.exp(v_t - m_all)
            ex_p = np.exp(p_t - m_all)

        valid_mask = (all_ids >= 0) & (all_ids < self.unpadded_vocab)
        if np.any(valid_mask):
            np.add.at(out_w, all_ids[valid_mask], ex_p[valid_mask])

        if temperature <= 0.0:
            tok = int(np.argmax(out_w))
            if not return_logp:
                return tok, None
            out_p = np.maximum(out_w / float(np.sum(out_w)), 1e-30)
            return tok, np.log(out_p).astype(np.float32)

        out_p = out_w / float(np.sum(out_w))
        tok = _sample_from_probs(out_p, top_p=top_p, rng=rng)
        if not return_logp:
            return tok, None
        return tok, np.log(np.maximum(out_p, 1e-30)).astype(np.float32)


# ---------------------------------------------------------------------------
# NumPy Layer Prep (for parallel ThreadPool prefetch during cold cache build)
# ---------------------------------------------------------------------------

def _prep_layer_numpy(li: int, cfg: OSAIKernel1Config, weights: OSAIKernel1Weights) -> dict[str, np.ndarray]:
    """Read, transpose, and pack all weights for physical layer ``li`` on CPU."""
    p = f"model.llm.layers.{li}."
    a = p + "attn."
    m = p + "mlp."
    is_full = _is_full_layer(li, cfg.full_layers)
    is_core = cfg.core_start <= li < cfg.core_end
    d = cfg.hidden_size

    out: dict[str, np.ndarray] = {}
    if is_full:
        out["q_input_norm"] = weights.get_f32(p + "q_input_norm.weight")
        out["k_input_norm"] = weights.get_f32(p + "k_input_norm.weight")
        out["v_input_norm"] = weights.get_f32(p + "v_input_norm.weight")
    else:
        out["attn_norm"] = weights.get_f32(p + "attn_norm.weight")
    out["mlp_norm"] = weights.get_f32(p + "mlp_norm.weight")

    # BlockAttnRes queries
    if li > 0:
        aq = weights.get_f32(f"model.llm.attn_res.attn_queries.{li - 1}")
        out["attn_query"] = aq.reshape(-1, d)  # [1, D] or [3, D]
    out["mlp_query"] = weights.get_f32(f"model.llm.attn_res.mlp_queries.{li}").reshape(1, d)

    # Fused Q + GateAttn + R + Sink(padded to 32): [2304, 3072 + 3072 + 384 + 32] = [2304, 6560]
    wq = weights.get_f32(a + "wq_du.weight").T
    wg = weights.get_f32(a + "gate_attn.weight").T
    wr = weights.get_f32(a + "wr_du.weight").T
    ws = weights.get_f32(a + "attn_sink_proj.weight").T  # [D, 24]
    ws_pad = np.zeros((d, TILE_SIZE), dtype=np.float32)
    ws_pad[:, : cfg.num_attention_heads] = ws
    out["wq_grs"] = np.ascontiguousarray(np.concatenate([wq, wg, wr, ws_pad], axis=1))
    del wq, wg, wr, ws, ws_pad

    wk = weights.get_f32(a + "wk_dv.weight").T
    wv = weights.get_f32(a + "wv_dv.weight").T
    if is_full:
        wk_dyn = weights.get_f32(a + "k_sconv.weight_proj").T  # [D, 32]
        wv_dyn = weights.get_f32(a + "v_sconv.weight_proj").T  # [D, 32]
        out["wk_dv"] = np.ascontiguousarray(np.concatenate([wk, wk_dyn], axis=1))  # [D, 1056]
        out["wv_dv"] = np.ascontiguousarray(np.concatenate([wv, wv_dyn], axis=1))  # [D, 1056]
        out["k_sconv_static"] = weights.get_f32(a + "k_sconv.static_w")  # [4, 1024]
        out["v_sconv_static"] = weights.get_f32(a + "v_sconv.static_w")  # [4, 1024]
    else:
        out["wk_dv"] = np.ascontiguousarray(wk)
        out["wv_dv"] = np.ascontiguousarray(wv)
        out["k_sconv_w"] = weights.get_f32(a + "k_sconv.weight")[:, 0, :]  # [1024, 4]
        out["v_sconv_w"] = weights.get_f32(a + "v_sconv.weight")[:, 0, :]  # [1024, 4]
    del wk, wv

    out["attn_sconv_w"] = weights.get_f32(p + "attn_sconv.weight")[:, 0, :]  # [2304, 4]
    out["mlp_sconv_w"] = weights.get_f32(p + "mlp_sconv.weight")[:, 0, :]  # [2304, 4]
    out["wo_ud"] = np.ascontiguousarray(weights.get_f32(a + "wo_ud.weight").T)

    # rel_logits_proj padded from [16, 1024] to [32, 1024] for clean tile matmul
    rlp = weights.get_f32(a + "rel_logits_proj.proj")  # [16, 1024]
    rlp_pad = np.zeros((TILE_SIZE, cfg.rel_extent), dtype=np.float32)
    rlp_pad[: cfg.d_rel, :] = rlp
    out["rel_logits_proj"] = np.ascontiguousarray(rlp_pad)
    out["q_l2_scale"] = weights.get_f32(a + "q_l2_clip.scale")  # [24, 128]
    out["rel_l2_scale"] = weights.get_f32(a + "rel_l2_clip.scale")  # [24, 16]

    # MoE router + experts (DE-INTERLEAVE w13[:, 0::2, :] gate and w13[:, 1::2, :] up!)
    out["gate_w"] = np.ascontiguousarray(weights.get_f32(m + "gate.weight").T)  # [2304, 32]
    out["gate_bias"] = weights.get_f32(m + "gate.bias")  # [32]

    w13 = weights.get_f32(m + "experts.w13_weight")  # [32, 768, 2304]
    w_gate = w13[:, 0::2, :].transpose(0, 2, 1)  # [32, 2304, 384]
    w_up = w13[:, 1::2, :].transpose(0, 2, 1)  # [32, 2304, 384]
    # Pack contiguous [gate, up] per expert: [32, 2304, 768]
    w_gu = np.ascontiguousarray(np.concatenate([w_gate, w_up], axis=2))
    del w13, w_gate, w_up
    out["experts_gu"] = w_gu  # [32, 2304, 768]
    out["experts_down"] = np.ascontiguousarray(weights.get_f32(m + "experts.w2_weight").transpose(0, 2, 1))  # [32, 384, 2304]

    # SharedSwiGLUHub (CONTIGUOUS gate_up: [:384] gate, [384:] up)
    if cfg.enable_shared_hub:
        out["hub_gu"] = np.ascontiguousarray(weights.get_f32(f"shared_hubs.{li}.gate_up.weight").T)  # [2304, 768]
        out["hub_down"] = np.ascontiguousarray(weights.get_f32(f"shared_hubs.{li}.down.weight").T)  # [384, 2304]

    # MessageGate controllers (core layers 6..17 only)
    if is_core:
        for cname in ("attn", "k", "v", "mlp"):
            dw = weights.get_f32(p + f"controllers.{cname}.down_weight")  # [64, 4608]
            out[f"ctrl_{cname}_down_h"] = np.ascontiguousarray(dw[:, :d].T)  # [2304, 64]
            out[f"ctrl_{cname}_down_msg"] = np.ascontiguousarray(dw[:, d:].T)  # [2304, 64]
            out[f"ctrl_{cname}_forget"] = np.ascontiguousarray(weights.get_f32(p + f"controllers.{cname}.forget_weight").T)  # [64, 2304]
            out[f"ctrl_{cname}_gain"] = np.ascontiguousarray(weights.get_f32(p + f"controllers.{cname}.gain_weight").T)  # [64, 2304]

    # PLE (all 24 layers)
    if cfg.enable_ple:
        out["ple_emb"] = np.ascontiguousarray(weights.get_f32(f"ples.{li}.emb.weight"))  # [16384, 64]
        out["ple_proj"] = np.ascontiguousarray(weights.get_f32(f"ples.{li}.proj.weight").T)  # [64, 2304]

    # Engram (sites 0, 6, 18)
    if cfg.enable_engrams and li in cfg.engram_sites:
        idx = cfg.engram_sites.index(li)
        ep = f"engrams.{idx}."
        out["eng_bi"] = np.ascontiguousarray(weights.get_f32(ep + "tab_bi.weight"))
        out["eng_tri"] = np.ascontiguousarray(weights.get_f32(ep + "tab_tri.weight"))
        out["eng_skip"] = np.ascontiguousarray(weights.get_f32(ep + "tab_skip.weight"))
        out["eng_proj"] = np.ascontiguousarray(weights.get_f32(ep + "proj.weight").T)  # [96, 2304]
        out["eng_gate_w"] = np.ascontiguousarray(weights.get_f32(ep + "gate_proj.weight").T)  # [2304, 2304]
        out["eng_gate_b"] = weights.get_f32(ep + "gate_proj.bias")  # [2304]
        out["eng_res_scale"] = weights.get_f32(ep + "res_scale")  # [2304]

    return out


# ---------------------------------------------------------------------------
# Single Blackhole Layer
# ---------------------------------------------------------------------------

class _BlackholeLayer:
    """One physical layer (0..23) supporting all 48 effective cache slots."""

    def __init__(
        self,
        li: int,
        cfg: OSAIKernel1Config,
        device: Any,
        cache_dir: Path | None,
        *,
        weight_dtype: Any,
        moe_mode: str,
        max_seq: int,
        max_batch: int,
        ck_norm: Any,
        ck_attn: Any,
        ck_lofi: Any,
        ck_fp32: Any,
        prepped: dict[str, np.ndarray] | None = None,
        weights: OSAIKernel1Weights | None = None,
    ) -> None:
        ttnn = _get_ttnn()
        self.li = li
        self.cfg = cfg
        self.device = device
        self.is_full = _is_full_layer(li, cfg.full_layers)
        self.is_core = cfg.core_start <= li < cfg.core_end
        self.is_block_boundary = (li % cfg.n_layers_per_attn_res_block) == 0
        self.has_engram = cfg.enable_engrams and li in cfg.engram_sites
        self.moe_mode = moe_mode
        self.max_seq = max_seq
        self.max_batch = max_batch
        self.D = cfg.hidden_size
        self.E = cfg.n_routed_experts
        self.I = cfg.moe_intermediate_size
        self.ck_norm = ck_norm
        self.ck_attn = ck_attn
        self.ck_lofi = ck_lofi
        self.ck_fp32 = ck_fp32

        cdir = (cache_dir / f"layer_{li:02d}") if cache_dir is not None else None
        sentinel = (cdir / "experts_gu_flat.tensorbin") if (cdir is not None and moe_mode != "active") else ((cdir / "exp_down_31.tensorbin") if cdir is not None else None)
        need_build = sentinel is None or not sentinel.exists()
        if need_build and prepped is None:
            assert weights is not None
            prepped = _prep_layer_numpy(li, cfg, weights)

        def _p(name: str) -> Path | None:
            return (cdir / f"{name}.tensorbin") if cdir is not None else None

        def _up_norm(name: str) -> Any:
            return load_or_build(
                _p(name),
                device,
                lambda n=name: upload_tensor(prepped[n].reshape(1, 1, 1, self.D), device, ttnn.bfloat16),  # type: ignore[index]
            )

        if self.is_full:
            self.q_input_norm = _up_norm("q_input_norm")
            self.k_input_norm = _up_norm("k_input_norm")
            self.v_input_norm = _up_norm("v_input_norm")
        else:
            self.attn_norm = _up_norm("attn_norm")
        self.mlp_norm = _up_norm("mlp_norm")

        # BlockAttnRes queries (kept as list of [1, 1, 1, D] BF16/F32 tensors for zero-padding mix)
        self.attn_queries: list[Any] = []
        if li > 0:
            n_aq = 3 if self.is_full else 1
            for q_idx in range(n_aq):
                self.attn_queries.append(
                    load_or_build(
                        _p(f"attn_q_{q_idx}"),
                        device,
                        lambda qi=q_idx: upload_tensor(prepped["attn_query"][qi].reshape(1, 1, 1, self.D), device, ttnn.float32),  # type: ignore[index]
                    )
                )
        self.mlp_query = load_or_build(
            _p("mlp_query"),
            device,
            lambda: upload_tensor(prepped["mlp_query"].reshape(1, 1, 1, self.D), device, ttnn.float32),  # type: ignore[index]
        )
        inv_sqrt_d = float(self.D**-0.5)
        self.attn_q_packed = _pack_queries_mat(self.attn_queries, inv_sqrt_d, device) if self.attn_queries else (None, 0)
        self.mlp_q_packed = _pack_queries_mat([self.mlp_query], inv_sqrt_d, device)

        # Fused Q + GateAttn + R + Sink(32): [2304, 6560]
        n_qgrs = cfg.q_dim + cfg.q_dim + cfg.rel_dim + TILE_SIZE
        w_qgrs = load_or_build(
            _p("wq_grs"),
            device,
            lambda: upload_tensor(prepped["wq_grs"], device, weight_dtype, ttnn.TILE_LAYOUT, dram_shard_mem(device, self.D, n_qgrs)),  # type: ignore[index]
        )
        self.wq_grs = _DRAMLinear(f"L{li}.wq_grs", w_qgrs, self.D, n_qgrs, ck_lofi, out_dtype=ttnn.bfloat16)

        n_kv_proj = cfg.kv_dim + (TILE_SIZE if self.is_full else 0)
        w_k = load_or_build(
            _p("wk_dv"),
            device,
            lambda: upload_tensor(prepped["wk_dv"], device, weight_dtype, ttnn.TILE_LAYOUT, dram_shard_mem(device, self.D, n_kv_proj)),  # type: ignore[index]
        )
        w_v = load_or_build(
            _p("wv_dv"),
            device,
            lambda: upload_tensor(prepped["wv_dv"], device, weight_dtype, ttnn.TILE_LAYOUT, dram_shard_mem(device, self.D, n_kv_proj)),  # type: ignore[index]
        )
        self.wk_dv = _DRAMLinear(f"L{li}.wk_dv", w_k, self.D, n_kv_proj, ck_lofi, out_dtype=ttnn.bfloat16)
        self.wv_dv = _DRAMLinear(f"L{li}.wv_dv", w_v, self.D, n_kv_proj, ck_lofi, out_dtype=ttnn.bfloat16)

        w_o = load_or_build(
            _p("wo_ud"),
            device,
            lambda: upload_tensor(prepped["wo_ud"], device, weight_dtype, ttnn.TILE_LAYOUT, dram_shard_mem(device, cfg.q_dim, self.D)),  # type: ignore[index]
        )
        self.wo_ud = _DRAMLinear(f"L{li}.wo_ud", w_o, cfg.q_dim, self.D, ck_lofi, out_dtype=ttnn.bfloat16)

        # FastRPB scale & projection
        self.rel_logits_proj = load_or_build(
            _p("rel_logits_proj"),
            device,
            lambda: upload_tensor(prepped["rel_logits_proj"], device, ttnn.bfloat16),  # type: ignore[index]
        )
        self.q_l2_scale = load_or_build(
            _p("q_l2_scale"),
            device,
            lambda: upload_tensor(prepped["q_l2_scale"].reshape(1, cfg.num_attention_heads, 1, cfg.head_dim), device, ttnn.float32),  # type: ignore[index]
        )
        self.rel_l2_scale = load_or_build(
            _p("rel_l2_scale"),
            device,
            lambda: upload_tensor(prepped["rel_l2_scale"].reshape(1, cfg.num_attention_heads, 1, cfg.d_rel), device, ttnn.float32),  # type: ignore[index]
        )

        # ShortConv weights (static or dynamic)
        if self.is_full:
            self.k_sconv_static = [
                load_or_build(
                    _p(f"k_sc_s{lag}"),
                    device,
                    lambda li_lag=lag: upload_tensor(prepped["k_sconv_static"][li_lag].reshape(1, cfg.num_key_value_heads, 1, cfg.head_dim), device, ttnn.bfloat16),  # type: ignore[index]
                )
                for lag in range(4)
            ]
            self.v_sconv_static = [
                load_or_build(
                    _p(f"v_sc_s{lag}"),
                    device,
                    lambda li_lag=lag: upload_tensor(prepped["v_sconv_static"][li_lag].reshape(1, cfg.num_key_value_heads, 1, cfg.head_dim), device, ttnn.bfloat16),  # type: ignore[index]
                )
                for lag in range(4)
            ]
            self.k_sconv_static_np = prepped["k_sconv_static"] if prepped is not None else None
            self.v_sconv_static_np = prepped["v_sconv_static"] if prepped is not None else None
        else:
            # Static w: [C, 4] where col 3 = lag 0 (x[t]), col 0 = lag 3 (x[t-3]).
            # Pre-fold (w0 + 1.0) and * INV_SQRT_5 into runtime tensors so decode skips 2 ops/conv.
            self.k_sconv_w = []
            self.v_sconv_w = []
            for lag in range(4):
                wk_raw = load_or_build(
                    _p(f"k_sc_lag{lag}"),
                    device,
                    lambda li_lag=lag: upload_tensor(prepped["k_sconv_w"][:, 3 - li_lag].reshape(1, 1, 1, cfg.kv_dim), device, ttnn.bfloat16),  # type: ignore[index]
                )
                wv_raw = load_or_build(
                    _p(f"v_sc_lag{lag}"),
                    device,
                    lambda li_lag=lag: upload_tensor(prepped["v_sconv_w"][:, 3 - li_lag].reshape(1, 1, 1, cfg.kv_dim), device, ttnn.bfloat16),  # type: ignore[index]
                )
                if lag == 0:
                    wk_p1 = ttnn.add(wk_raw, 1.0)
                    wv_p1 = ttnn.add(wv_raw, 1.0)
                    ttnn.deallocate(wk_raw)
                    ttnn.deallocate(wv_raw)
                    wk_raw, wv_raw = wk_p1, wv_p1
                wk_s = ttnn.multiply(wk_raw, INV_SQRT_5)
                wv_s = ttnn.multiply(wv_raw, INV_SQRT_5)
                ttnn.deallocate(wk_raw)
                ttnn.deallocate(wv_raw)
                self.k_sconv_w.append(wk_s)
                self.v_sconv_w.append(wv_s)
        self.attn_sconv_w = []
        self.mlp_sconv_w = []
        for lag in range(4):
            wa_raw = load_or_build(
                _p(f"attn_sc_lag{lag}"),
                device,
                lambda li_lag=lag: upload_tensor(prepped["attn_sconv_w"][:, 3 - li_lag].reshape(1, 1, 1, self.D), device, ttnn.bfloat16),  # type: ignore[index]
            )
            wm_raw = load_or_build(
                _p(f"mlp_sc_lag{lag}"),
                device,
                lambda li_lag=lag: upload_tensor(prepped["mlp_sconv_w"][:, 3 - li_lag].reshape(1, 1, 1, self.D), device, ttnn.bfloat16),  # type: ignore[index]
            )
            if lag == 0:
                wa_p1 = ttnn.add(wa_raw, 1.0)
                wm_p1 = ttnn.add(wm_raw, 1.0)
                ttnn.deallocate(wa_raw)
                ttnn.deallocate(wm_raw)
                wa_raw, wm_raw = wa_p1, wm_p1
            wa_s = ttnn.multiply(wa_raw, INV_SQRT_5)
            wm_s = ttnn.multiply(wm_raw, INV_SQRT_5)
            ttnn.deallocate(wa_raw)
            ttnn.deallocate(wm_raw)
            self.attn_sconv_w.append(wa_s)
            self.mlp_sconv_w.append(wm_s)

        # MoE router weights (FP32 for exact routing!)
        self.gate_w = load_or_build(
            _p("gate_w"),
            device,
            lambda: upload_tensor(prepped["gate_w"], device, ttnn.float32),  # type: ignore[index]
        )
        self.gate_bias = load_or_build(
            _p("gate_bias"),
            device,
            lambda: upload_tensor(prepped["gate_bias"].reshape(1, 1, 1, self.E), device, ttnn.float32),  # type: ignore[index]
        )

        # MoE experts: batched DRAM-sharded flat [2304, 24576] + [1, 32, 384, 2304],
        # OR per-expert DRAM-sharded list for sparse B=1 active-expert mode
        self.experts_gu_flat: _DRAMLinear | None = None
        self.experts_down_batched: Any = None
        self.experts_gu_list: list[_DRAMLinear] = []
        self.experts_down_list: list[_DRAMLinear] = []
        if moe_mode == "active":
            for e in range(self.E):
                w_gu_e = load_or_build(
                    _p(f"exp_gu_{e:02d}"),
                    device,
                    lambda ee=e: upload_tensor(prepped["experts_gu"][ee], device, weight_dtype, ttnn.TILE_LAYOUT, dram_shard_mem(device, self.D, 2 * self.I)),  # type: ignore[index]
                )
                w_dn_e = load_or_build(
                    _p(f"exp_down_{e:02d}"),
                    device,
                    lambda ee=e: upload_tensor(prepped["experts_down"][ee], device, weight_dtype, ttnn.TILE_LAYOUT, dram_shard_mem(device, self.I, self.D)),  # type: ignore[index]
                )
                self.experts_gu_list.append(_DRAMLinear(f"L{li}.e{e}.gu", w_gu_e, self.D, 2 * self.I, ck_lofi, out_dtype=ttnn.bfloat16))
                self.experts_down_list.append(_DRAMLinear(f"L{li}.e{e}.dn", w_dn_e, self.I, self.D, ck_lofi, out_dtype=ttnn.bfloat16))
        else:
            n_gu_all = self.E * 2 * self.I  # 32 * 768 = 24576
            w_gu_flat = load_or_build(
                _p("experts_gu_flat"),
                device,
                lambda: upload_tensor(
                    np.ascontiguousarray(prepped["experts_gu"].transpose(1, 0, 2).reshape(self.D, n_gu_all)),  # type: ignore[index]
                    device,
                    weight_dtype,
                    ttnn.TILE_LAYOUT,
                    dram_shard_mem(device, self.D, n_gu_all),
                ),
            )
            self.experts_gu_flat = _DRAMLinear(
                f"L{li}.experts_gu_flat",
                w_gu_flat,
                self.D,
                n_gu_all,
                ck_lofi,
                out_dtype=ttnn.bfloat16,
                in0_block_w=2,
            )
            self.experts_down_batched = load_or_build(
                _p("experts_down_batched"),
                device,
                lambda: upload_tensor(
                    prepped["experts_down"].reshape(1, self.E, self.I, self.D),  # type: ignore[index]
                    device,
                    weight_dtype,
                    ttnn.TILE_LAYOUT,
                    ttnn.DRAM_MEMORY_CONFIG,
                ),
            )

        # SharedSwiGLUHub
        self.hub_gu: _DRAMLinear | None = None
        self.hub_down: _DRAMLinear | None = None
        if cfg.enable_shared_hub:
            w_hgu = load_or_build(
                _p("hub_gu"),
                device,
                lambda: upload_tensor(prepped["hub_gu"], device, weight_dtype, ttnn.TILE_LAYOUT, dram_shard_mem(device, self.D, 2 * cfg.d_hub)),  # type: ignore[index]
            )
            w_hdn = load_or_build(
                _p("hub_down"),
                device,
                lambda: upload_tensor(prepped["hub_down"], device, weight_dtype, ttnn.TILE_LAYOUT, dram_shard_mem(device, cfg.d_hub, self.D)),  # type: ignore[index]
            )
            self.hub_gu = _DRAMLinear(f"L{li}.hub_gu", w_hgu, self.D, 2 * cfg.d_hub, ck_lofi, out_dtype=ttnn.bfloat16)
            self.hub_down = _DRAMLinear(f"L{li}.hub_down", w_hdn, cfg.d_hub, self.D, ck_lofi, out_dtype=ttnn.bfloat16)

        # MessageGate controllers (core layers 6..17)
        self.controllers: dict[str, tuple[Any, Any, Any, Any]] = {}
        if self.is_core:
            for cname in ("attn", "k", "v", "mlp"):
                dh = load_or_build(_p(f"ctrl_{cname}_dh"), device, lambda c=cname: upload_tensor(prepped[f"ctrl_{c}_down_h"], device, ttnn.bfloat16))  # type: ignore[index]
                dm = load_or_build(_p(f"ctrl_{cname}_dm"), device, lambda c=cname: upload_tensor(prepped[f"ctrl_{c}_down_msg"], device, ttnn.bfloat16))  # type: ignore[index]
                fg = load_or_build(_p(f"ctrl_{cname}_fg"), device, lambda c=cname: upload_tensor(prepped[f"ctrl_{c}_forget"], device, ttnn.float32))  # type: ignore[index]
                gn = load_or_build(_p(f"ctrl_{cname}_gn"), device, lambda c=cname: upload_tensor(prepped[f"ctrl_{c}_gain"], device, ttnn.float32))  # type: ignore[index]
                self.controllers[cname] = (dh, dm, fg, gn)

        # PLE (all 24 layers)
        self.ple_emb: Any = None
        self.ple_proj: _DRAMLinear | None = None
        if cfg.enable_ple:
            self.ple_emb = load_or_build(
                _p("ple_emb"),
                device,
                lambda: upload_tensor(prepped["ple_emb"], device, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),  # type: ignore[index]
            )
            w_ple = load_or_build(
                _p("ple_proj"),
                device,
                lambda: upload_tensor(prepped["ple_proj"], device, weight_dtype, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG),  # type: ignore[index]
            )
            self.ple_proj = _DRAMLinear(f"L{li}.ple_proj", w_ple, cfg.d_ple, self.D, ck_lofi, out_dtype=ttnn.bfloat16)

        # Engram (sites 0, 6, 18)
        self.eng_bi: Any = None
        self.eng_tri: Any = None
        self.eng_skip: Any = None
        self.eng_proj: _DRAMLinear | None = None
        self.eng_gate: _DRAMLinear | None = None
        self.eng_gate_b: Any = None
        self.eng_res_scale: Any = None
        if self.has_engram:
            self.eng_bi = load_or_build(_p("eng_bi"), device, lambda: upload_tensor(prepped["eng_bi"], device, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT))  # type: ignore[index]
            self.eng_tri = load_or_build(_p("eng_tri"), device, lambda: upload_tensor(prepped["eng_tri"], device, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT))  # type: ignore[index]
            self.eng_skip = load_or_build(_p("eng_skip"), device, lambda: upload_tensor(prepped["eng_skip"], device, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT))  # type: ignore[index]
            w_ep = load_or_build(
                _p("eng_proj"),
                device,
                lambda: upload_tensor(prepped["eng_proj"], device, weight_dtype, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG),  # type: ignore[index]
            )
            w_eg = load_or_build(
                _p("eng_gate_w"),
                device,
                lambda: upload_tensor(prepped["eng_gate_w"], device, weight_dtype, ttnn.TILE_LAYOUT, dram_shard_mem(device, self.D, self.D)),  # type: ignore[index]
            )
            self.eng_proj = _DRAMLinear(f"L{li}.eng_proj", w_ep, 3 * cfg.engram_d_head, self.D, ck_lofi, out_dtype=ttnn.bfloat16)
            self.eng_gate = _DRAMLinear(f"L{li}.eng_gate", w_eg, self.D, self.D, ck_lofi, out_dtype=ttnn.bfloat16)
            self.eng_gate_b = load_or_build(_p("eng_gate_b"), device, lambda: upload_tensor(prepped["eng_gate_b"].reshape(1, 1, 1, self.D), device, ttnn.bfloat16))  # type: ignore[index]
            self.eng_res_scale = load_or_build(_p("eng_res_scale"), device, lambda: upload_tensor(prepped["eng_res_scale"].reshape(1, 1, 1, self.D), device, ttnn.float32))  # type: ignore[index]

        # Expert arange helper for exact tie-free on-device top-8 mask
        self._expert_arange = upload_u32(np.arange(self.E, dtype=np.uint32).reshape(1, 1, 1, self.E), device)
        self._zero_sconv_kv = ttnn.zeros((1, 1, TILE_SIZE, cfg.kv_dim), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self._zero_sconv_d = ttnn.zeros((1, 1, TILE_SIZE, self.D), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.k_upd_mem, self.v_upd_mem = _disjoint_kv_update_mems(self.max_batch, cfg.head_dim)

    def _rms_norm(self, x: Any, w: Any | None = None, *, dealloc_x: bool = False) -> Any:
        ttnn = _get_ttnn()
        y = ttnn.rms_norm(
            x,
            epsilon=self.cfg.rms_norm_eps,
            weight=w,
            compute_kernel_config=self.ck_norm,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        if dealloc_x:
            ttnn.deallocate(x)
        return y

    def _l2_clip(self, x: Any, scale: Any | None, thr: float) -> Any:
        """Exact ``l2_clip(x, scale, thr)`` matching SPEC.md line 104 (fast rsqrt + clamp)."""
        ttnn = _get_ttnn()
        xs = ttnn.multiply(x, scale) if scale is not None else x
        sq = ttnn.multiply(xs, xs)
        s = ttnn.sum(sq, dim=-1, keepdim=True)
        ttnn.deallocate(sq)
        s_eps = ttnn.add(s, 1e-12)
        ttnn.deallocate(s)
        inv_nrm = ttnn.rsqrt(s_eps)
        ttnn.deallocate(s_eps)
        scaled = ttnn.multiply(inv_nrm, thr)
        ttnn.deallocate(inv_nrm)
        ratio = ttnn.clamp(scaled, max=1.0)
        ttnn.deallocate(scaled)
        out = ttnn.multiply(xs, ratio)
        ttnn.deallocate(ratio)
        if xs is not x:
            ttnn.deallocate(xs)
        return out

    def _message_gate(self, h: Any, msg: Any, ctrl_name: str) -> Any:
        """Exact ``MessageGate`` matching SPEC.md line 131."""
        ttnn = _get_ttnn()
        dh, dm, fg_w, gn_w = self.controllers[ctrl_name]
        h_n = self._rms_norm(h, None)
        m_n = self._rms_norm(msg, None)
        gh_a = ttnn.linear(h_n, dh, compute_kernel_config=self.ck_lofi, dtype=ttnn.bfloat16)
        gh_b = ttnn.linear(m_n, dm, compute_kernel_config=self.ck_lofi, dtype=ttnn.bfloat16)
        ttnn.deallocate(h_n)
        ttnn.deallocate(m_n)
        gh = ttnn.add(gh_a, gh_b)
        ttnn.deallocate(gh_a)
        ttnn.deallocate(gh_b)
        gh_f = ttnn.typecast(gh, ttnn.float32)
        ttnn.deallocate(gh)
        fg = ttnn.tanh(ttnn.linear(gh_f, fg_w, compute_kernel_config=self.ck_fp32, dtype=ttnn.float32))
        mg = ttnn.tanh(ttnn.linear(gh_f, gn_w, compute_kernel_config=self.ck_fp32, dtype=ttnn.float32))
        ttnn.deallocate(gh_f)
        one_minus_fg = ttnn.rsub(fg, 1.0)
        ttnn.deallocate(fg)
        term_h = ttnn.multiply(one_minus_fg, h)
        ttnn.deallocate(one_minus_fg)
        term_m = ttnn.multiply(mg, msg)
        ttnn.deallocate(mg)
        out = ttnn.add(term_h, term_m)
        ttnn.deallocate(term_h)
        ttnn.deallocate(term_m)
        return out

    def _static_sconv_decode(self, x: Any, state: tuple[Any, Any, Any], w_lags: list[Any]) -> Any:
        """Static 4-tap ShortConv decode step on ``[1, 1, 32, C]`` using fused addcmul + in-place ring copy."""
        ttnn = _get_ttnn()
        s1, s2, s3 = state  # lag 1 (t-1), lag 2 (t-2), lag 3 (t-3)
        y = ttnn.multiply(x, w_lags[0])
        for s_t, w_t in ((s1, w_lags[1]), (s2, w_lags[2]), (s3, w_lags[3])):
            y_new = ttnn.addcmul(y, s_t, w_t)
            ttnn.deallocate(y)
            y = y_new
        # In-place ring update (safe inside Blackhole traces!)
        ttnn.copy(s2, s3)
        ttnn.copy(s1, s2)
        ttnn.copy(x, s1)
        return y

    def _dynamic_sconv_decode(self, x: Any, dyn_w: Any, state: tuple[Any, Any, Any], sw_lags: list[Any]) -> Any:
        """Dynamic 4-tap ShortConv decode step for Full layers K/V (SPEC.md line 138)."""
        ttnn = _get_ttnn()
        n_kv = self.cfg.num_key_value_heads
        hd = self.cfg.head_dim
        s1, s2, s3 = state
        # x, s1, s2, s3: [1, 1, 32, 1024] -> [1, n_kv, 32, hd] via reshape [1, 32, n_kv, hd] -> permute
        def _to_heads(t: Any) -> Any:
            return ttnn.permute(ttnn.reshape(t, (1, TILE_SIZE, n_kv, hd)), (0, 2, 1, 3))

        xh = _to_heads(x)
        s1h = _to_heads(s1)
        s2h = _to_heads(s2)
        s3h = _to_heads(s3)
        # dyn_w: [1, 1, 32, 32] -> reshape [1, 32, n_kv, 4] -> slice each lag -> [1, n_kv, 32, 1]
        dw4 = ttnn.reshape(dyn_w, (1, TILE_SIZE, n_kv, 4))
        acc = xh
        for lag, src in enumerate((xh, s1h, s2h, s3h)):
            dw_l = ttnn.slice(dw4, [0, 0, 0, lag], [1, TILE_SIZE, n_kv, lag + 1])  # [1, 32, n_kv, 1]
            dw_l = ttnn.permute(dw_l, (0, 2, 1, 3))  # [1, n_kv, 32, 1]
            eff_w = ttnn.add(sw_lags[lag], dw_l)  # [1, n_kv, 32, hd]
            acc = ttnn.add(acc, ttnn.multiply(src, eff_w))
            ttnn.deallocate(dw_l)
            ttnn.deallocate(eff_w)
        yh = ttnn.multiply(acc, INV_3)
        ttnn.deallocate(acc)
        ttnn.deallocate(xh)
        ttnn.deallocate(s1h)
        ttnn.deallocate(s2h)
        ttnn.deallocate(s3h)
        y = ttnn.reshape(ttnn.permute(yh, (0, 2, 1, 3)), (1, 1, TILE_SIZE, self.cfg.kv_dim))
        ttnn.deallocate(yh)
        ttnn.copy(s2, s3)
        ttnn.copy(s1, s2)
        ttnn.copy(x, s1)
        return y

    def _moe_batched_decode(self, mlp_in: Any, router_bias_t: Any | None) -> Any:
        """Zero-sync, 100% trace-capturable batched 32-expert MoE + SITU."""
        ttnn = _get_ttnn()
        assert self.experts_gu_flat is not None and self.experts_down_batched is not None

        # 1. Exact FP32 routing on [1, 1, 32, 32]
        mlp_in_f = ttnn.typecast(mlp_in, ttnn.float32)
        logits = ttnn.linear(mlp_in_f, self.gate_w, compute_kernel_config=self.ck_fp32, dtype=ttnn.float32)
        ttnn.deallocate(mlp_in_f)
        if router_bias_t is not None:
            logits = ttnn.add(logits, router_bias_t)
        scores = ttnn.sigmoid(logits)
        ttnn.deallocate(logits)
        scores_b = ttnn.add(scores, self.gate_bias)

        # Fast single-tile Top-8 mask via topk 8th-largest threshold + ge (avoids 4D [1,32,8,32] eq+sum!)
        top_vals, _ = ttnn.topk(scores_b, k=self.cfg.num_experts_per_tok, dim=-1, largest=True, sorted=True)
        thr = ttnn.slice(
            top_vals,
            [0, 0, 0, self.cfg.num_experts_per_tok - 1],
            [1, 1, TILE_SIZE, self.cfg.num_experts_per_tok],
        )
        ttnn.deallocate(top_vals)
        mask = ttnn.ge(scores_b, thr)
        ttnn.deallocate(scores_b)
        ttnn.deallocate(thr)

        masked_s = ttnn.multiply(scores, mask)
        ttnn.deallocate(scores)
        ttnn.deallocate(mask)
        denom = ttnn.add(ttnn.sum(masked_s, dim=-1, keepdim=True), 1e-20)
        # Fold SITU softcap multipliers (4.0 * 25.0 = 100.0) into tiny [1,1,32,32] route weights!
        eff_scale = self.cfg.route_scale * self.cfg.mlp_gate_softcap * self.cfg.mlp_up_softcap
        weights = ttnn.multiply(ttnn.divide(masked_s, denom), eff_scale)  # [1, 1, 32, 32]
        ttnn.deallocate(masked_s)
        ttnn.deallocate(denom)

        # 2. All 32 experts gate_up in ONE DRAM-sharded matmul: [1, 1, 32, 2304] @ [2304, 24576]
        gu_all = self.experts_gu_flat(mlp_in)  # [1, 1, 32, 24576]
        gu_e = ttnn.reshape(gu_all, (1, TILE_SIZE, self.E, 2 * self.I))
        ttnn.deallocate(gu_all)
        g = ttnn.slice(gu_e, [0, 0, 0, 0], [1, TILE_SIZE, self.E, self.I])
        u = ttnn.slice(gu_e, [0, 0, 0, self.I], [1, TILE_SIZE, self.E, 2 * self.I])
        ttnn.deallocate(gu_e)

        # Exact SITU with fused sigmoid & softcap scales folded into weights:
        # (tanh(g/4) * sigmoid(g)) * tanh(u/25), then * (4 * 25 * route_scale * p_e)
        g_div = ttnn.multiply(g, 1.0 / self.cfg.mlp_gate_softcap)
        g_tanh = ttnn.tanh(g_div)
        ttnn.deallocate(g_div)
        g_act = ttnn.multiply(g_tanh, g, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID])
        ttnn.deallocate(g_tanh)
        ttnn.deallocate(g)
        u_div = ttnn.multiply(u, 1.0 / self.cfg.mlp_up_softcap)
        u_tanh = ttnn.tanh(u_div)
        ttnn.deallocate(u_div)
        ttnn.deallocate(u)
        act = ttnn.multiply(g_act, u_tanh)  # [1, 32, 32, 384]
        ttnn.deallocate(g_act)
        ttnn.deallocate(u_tanh)

        # Apply routing weights BEFORE down projection: [1, 32, 32, 1]
        w_e = ttnn.reshape(weights, (1, TILE_SIZE, self.E, 1))
        ttnn.deallocate(weights)
        act_w = ttnn.multiply(act, ttnn.typecast(w_e, ttnn.bfloat16))
        ttnn.deallocate(act)
        ttnn.deallocate(w_e)

        # Permute to [1, E, 32, 384] -> batched matmul with [1, E, 384, 2304] -> [1, E, 32, 2304] -> sum dim=1
        act_ep = ttnn.permute(act_w, (0, 2, 1, 3))
        ttnn.deallocate(act_w)
        out_e = ttnn.matmul(
            act_ep,
            self.experts_down_batched,
            compute_kernel_config=self.ck_lofi,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ttnn.deallocate(act_ep)
        out = ttnn.sum(out_e, dim=1, keepdim=True)  # [1, 1, 32, 2304]
        ttnn.deallocate(out_e)
        return out

    def _moe_active_decode(
        self,
        mlp_in: Any,
        active_b: int,
        router_bias_np: np.ndarray | None,
    ) -> Any:
        """Exact active-expert sparse MoE (reads only active experts, e.g. 8/32 at B=1!)."""
        ttnn = _get_ttnn()
        mlp_in_f = ttnn.typecast(mlp_in, ttnn.float32)
        logits_t = ttnn.linear(mlp_in_f, self.gate_w, compute_kernel_config=self.ck_fp32, dtype=ttnn.float32)
        ttnn.deallocate(mlp_in_f)
        logits_np = download_f32(logits_t)[0, 0, :active_b, :]  # [B, 32]
        ttnn.deallocate(logits_t)
        if router_bias_np is not None:
            logits_np = logits_np + router_bias_np[None, :]
        scores_np = _np_sigmoid(logits_np)
        bias_np = download_f32(self.gate_bias).reshape(1, self.E)
        scores_b = scores_np + bias_np

        # Exact per-row top-8
        w_dense = np.zeros((TILE_SIZE, self.E), dtype=np.float32)
        active_experts: set[int] = set()
        for b in range(active_b):
            top_idx = np.argsort(-scores_b[b], kind="stable")[: self.cfg.num_experts_per_tok]
            ws = scores_np[b, top_idx]
            ws = (ws / (np.sum(ws) + 1e-20)) * self.cfg.route_scale
            w_dense[b, top_idx] = ws
            active_experts.update(int(e) for e in top_idx)

        acc = ttnn.zeros((1, 1, TILE_SIZE, self.D), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for e in sorted(active_experts):
            gu_e = self.experts_gu_list[e](mlp_in)  # [1, 1, 32, 768]
            g = ttnn.slice(gu_e, [0, 0, 0, 0], [1, 1, TILE_SIZE, self.I])
            u = ttnn.slice(gu_e, [0, 0, 0, self.I], [1, 1, TILE_SIZE, 2 * self.I])
            ttnn.deallocate(gu_e)
            g_cap = ttnn.multiply(ttnn.tanh(ttnn.multiply(g, 1.0 / self.cfg.mlp_gate_softcap)), self.cfg.mlp_gate_softcap)
            g_sig = ttnn.sigmoid(g)
            ttnn.deallocate(g)
            u_cap = ttnn.multiply(ttnn.tanh(ttnn.multiply(u, 1.0 / self.cfg.mlp_up_softcap)), self.cfg.mlp_up_softcap)
            ttnn.deallocate(u)
            act = ttnn.multiply(ttnn.multiply(g_cap, g_sig), u_cap)
            ttnn.deallocate(g_cap)
            ttnn.deallocate(g_sig)
            ttnn.deallocate(u_cap)
            dn_e = self.experts_down_list[e](act)
            ttnn.deallocate(act)
            we_t = upload_tensor(w_dense[:, e].reshape(1, 1, TILE_SIZE, 1), self.device, ttnn.float32)
            acc = ttnn.add(acc, ttnn.multiply(ttnn.typecast(dn_e, ttnn.float32), we_t))
            ttnn.deallocate(dn_e)
            ttnn.deallocate(we_t)
        out = ttnn.typecast(acc, ttnn.bfloat16)
        ttnn.deallocate(acc)
        return out

    def _attention_decode_exact(
        self,
        q: Any,
        k_new: Any,
        v_new: Any,
        r: Any,
        sink: Any,
        kv_cache: tuple[Any, Any],
        active_b: int,
        pos_list: list[int],
        tau_t: Any | None,
        attn_bucket: int,
        *,
        is_traced: bool,
        dist_idx_dev: Any | None = None,
        attn_mask_dev: Any | None = None,
    ) -> Any:
        """Exact FastRPB + Dynamic Attention Sink + Causal/SWA-1024 attention on Blackhole."""
        ttnn = _get_ttnn()
        cfg = self.cfg
        n_q = cfg.num_attention_heads
        n_kv = cfg.num_key_value_heads
        hd = cfg.head_dim
        gqa = cfg.gqa_group
        k_cache, v_cache = kv_cache

        # q: [1, 1, 32, 3072] -> [1, 24, 32, 128] (batch lives in dim 2!)
        q_h = ttnn.permute(ttnn.reshape(q, (1, TILE_SIZE, n_q, hd)), (0, 2, 1, 3))
        q_h = self._l2_clip(q_h, self.q_l2_scale, cfg.qk_l2_clip_threshold)
        k_h = ttnn.permute(ttnn.reshape(k_new, (1, TILE_SIZE, n_kv, hd)), (0, 2, 1, 3))
        k_h = self._l2_clip(k_h, None, cfg.qk_l2_clip_threshold)
        v_h = ttnn.permute(ttnn.reshape(v_new, (1, TILE_SIZE, n_kv, hd)), (0, 2, 1, 3))
        v_h = self._rms_norm(v_h, None)

        r_h = ttnn.permute(ttnn.reshape(r, (1, TILE_SIZE, n_q, cfg.d_rel)), (0, 2, 1, 3))
        r_h = self._l2_clip(r_h, self.rel_l2_scale, cfg.rel_l2_clip_threshold)

        if self.is_full and tau_t is not None:
            # tau_t: [1, 1, 32, 1]
            q_h = ttnn.multiply(q_h, tau_t)
            r_h = ttnn.multiply(r_h, tau_t)

        # Pad r_h last dim 16 -> 32 for clean tiled matmul with rel_logits_proj [32, 1024]
        r_pad = ttnn.pad(r_h, padding=((0, 0), (0, 0), (0, 0), (0, TILE_SIZE - cfg.d_rel)), value=0.0)
        ttnn.deallocate(r_h)
        rel_logits = ttnn.matmul(r_pad, self.rel_logits_proj, compute_kernel_config=self.ck_attn, dtype=ttnn.float32)  # [1, 24, 32, 1024]
        ttnn.deallocate(r_pad)

        # Update KV cache per active batch slot (host-driven eager or indexed slice)
        # k_cache, v_cache shape: [max_batch, n_kv, max_seq, hd]
        k_h_c = ttnn.typecast(k_h, k_cache.dtype)
        v_h_c = ttnn.typecast(v_h, v_cache.dtype)
        ttnn.deallocate(k_h)
        ttnn.deallocate(v_h)
        for b in range(active_b):
            pos_b = pos_list[b]
            k_b = ttnn.slice(k_h_c, [0, 0, b, 0], [1, n_kv, b + 1, hd])
            v_b = ttnn.slice(v_h_c, [0, 0, b, 0], [1, n_kv, b + 1, hd])
            # Pad to 32 rows for update_cache if required by backend
            k_b_t = ttnn.permute(k_b, (2, 1, 0, 3))  # [1, n_kv, 1, hd]
            v_b_t = ttnn.permute(v_b, (2, 1, 0, 3))
            ttnn.update_cache(k_cache, k_b_t, pos_b, batch_offset=b)
            ttnn.update_cache(v_cache, v_b_t, pos_b, batch_offset=b)
            ttnn.deallocate(k_b)
            ttnn.deallocate(v_b)
            ttnn.deallocate(k_b_t)
            ttnn.deallocate(v_b_t)
        ttnn.deallocate(k_h_c)
        ttnn.deallocate(v_h_c)

        # Compute exact attention per active batch item over its valid window
        out_rows: list[Any] = []
        rel_np = download_f32(rel_logits)[0]  # [24, 32, 1024]
        ttnn.deallocate(rel_logits)
        sink_np = download_f32(sink)[0, 0, :active_b, :n_q]  # [B, 24]
        q_f32 = ttnn.typecast(q_h, ttnn.float32)
        ttnn.deallocate(q_h)

        for b in range(active_b):
            pos_b = pos_list[b]
            start_k = 0 if self.is_full else max(0, pos_b - cfg.sliding_window_size + 1)
            end_k = pos_b + 1
            win_len = end_k - start_k
            win_pad = _round_up(win_len, TILE_SIZE)
            # Slice KV window safely inside [0, max_seq)
            slice_start = max(0, end_k - win_pad)
            actual_len = end_k - slice_start

            k_win = ttnn.slice(k_cache, [b, 0, slice_start, 0], [b + 1, n_kv, end_k, hd])
            v_win = ttnn.slice(v_cache, [b, 0, slice_start, 0], [b + 1, n_kv, end_k, hd])
            if actual_len < win_pad:
                k_win = ttnn.pad(k_win, padding=((0, 0), (0, 0), (0, win_pad - actual_len), (0, 0)), value=0.0)
                v_win = ttnn.pad(v_win, padding=((0, 0), (0, 0), (0, win_pad - actual_len), (0, 0)), value=0.0)

            k_rep = ttnn.repeat_interleave(ttnn.typecast(k_win, ttnn.float32), gqa, dim=1)
            v_rep = ttnn.repeat_interleave(ttnn.typecast(v_win, ttnn.float32), gqa, dim=1)
            ttnn.deallocate(k_win)
            ttnn.deallocate(v_win)

            q_b = ttnn.slice(q_f32, [0, 0, b, 0], [1, n_q, b + 1, hd])  # [1, 24, 1, 128]
            q_b_t = ttnn.pad(q_b, padding=((0, 0), (0, 0), (0, TILE_SIZE - 1), (0, 0)), value=0.0)
            ttnn.deallocate(q_b)

            scores_b = ttnn.matmul(q_b_t, k_rep, transpose_b=True, compute_kernel_config=self.ck_fp32, dtype=ttnn.float32)
            ttnn.deallocate(q_b_t)
            ttnn.deallocate(k_rep)
            scores_b = ttnn.multiply(scores_b, cfg.attn_scale)
            scores_1 = ttnn.slice(scores_b, [0, 0, 0, 0], [1, n_q, 1, win_pad])
            ttnn.deallocate(scores_b)

            # Build exact FastRPB + causal/SWA mask [1, 24, 1, win_pad]
            j_idx = np.arange(slice_start, slice_start + win_pad, dtype=np.int32)
            dist = np.clip(pos_b - j_idx, 0, cfg.rel_extent - 1)
            valid = (j_idx >= start_k) & (j_idx <= pos_b)
            bias = rel_np[:, b, dist]  # [24, win_pad]
            bias = np.where(valid[None, :], bias, MASK_NEG_VAL).astype(np.float32)
            bias_t = upload_tensor(bias.reshape(1, n_q, 1, win_pad), self.device, ttnn.float32)
            scores_m = ttnn.add(scores_1, bias_t)
            ttnn.deallocate(scores_1)
            ttnn.deallocate(bias_t)

            # Exact logsumexp & dynamic sink gate on device (tiny [1, 24, 1, win_pad])
            s_np = download_f32(scores_m)  # [1, 24, 1, win_pad]
            ttnn.deallocate(scores_m)
            m_np = np.max(s_np, axis=-1, keepdims=True)
            exp_np = np.exp(s_np - m_np)
            denom_np = np.sum(exp_np, axis=-1, keepdims=True)
            probs_np = (exp_np / denom_np).astype(np.float32)
            lse_np = (m_np + np.log(denom_np)).reshape(1, n_q, 1, 1)
            sink_gate_np = _np_sigmoid(lse_np - sink_np[b].reshape(1, n_q, 1, 1)).astype(np.float32)

            probs_pad = np.zeros((1, n_q, TILE_SIZE, win_pad), dtype=np.float32)
            probs_pad[:, :, 0, :] = probs_np[:, :, 0, :]
            probs_t = upload_tensor(probs_pad, self.device, ttnn.float32)
            ctx_b = ttnn.matmul(probs_t, v_rep, compute_kernel_config=self.ck_fp32, dtype=ttnn.float32)
            ttnn.deallocate(probs_t)
            ttnn.deallocate(v_rep)
            ctx_1 = ttnn.slice(ctx_b, [0, 0, 0, 0], [1, n_q, 1, hd])
            ttnn.deallocate(ctx_b)
            sg_t = upload_tensor(sink_gate_np, self.device, ttnn.float32)
            ctx_g = ttnn.multiply(ctx_1, sg_t)  # [1, 24, 1, 128]
            ttnn.deallocate(ctx_1)
            ttnn.deallocate(sg_t)
            out_rows.append(ttnn.reshape(ctx_g, (1, 1, 1, cfg.q_dim)))
            ttnn.deallocate(ctx_g)

        ttnn.deallocate(q_f32)
        if active_b < TILE_SIZE:
            pad_z = ttnn.zeros((1, 1, TILE_SIZE - active_b, cfg.q_dim), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            out_rows.append(pad_z)
        out = ttnn.concat(out_rows, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for t in out_rows:
            ttnn.deallocate(t)
        out_bf16 = ttnn.typecast(out, ttnn.bfloat16)
        ttnn.deallocate(out)
        return out_bf16

    def _attention_decode_traced(
        self,
        q: Any,
        k_new: Any,
        v_new: Any,
        r: Any,
        sink: Any,
        kv_cache: tuple[Any, Any],
        tau_t: Any | None,
        dist_idx_dev: Any,
        attn_mask_dev: Any,
        pos_dev: Any,
        attn_bucket: int,
    ) -> Any:
        """100% on-device trace-capturable batched attention with FastRPB + Dynamic Sinks."""
        ttnn = _get_ttnn()
        cfg = self.cfg
        n_q = cfg.num_attention_heads
        n_kv = cfg.num_key_value_heads
        hd = cfg.head_dim
        gqa = cfg.gqa_group
        k_cache, v_cache = kv_cache

        q_h = ttnn.permute(ttnn.reshape(q, (1, TILE_SIZE, n_q, hd)), (0, 2, 1, 3))
        q_h = self._l2_clip(q_h, self.q_l2_scale, cfg.qk_l2_clip_threshold)
        k_h = ttnn.permute(ttnn.reshape(k_new, (1, TILE_SIZE, n_kv, hd)), (0, 2, 1, 3))
        k_h = self._l2_clip(k_h, None, cfg.qk_l2_clip_threshold)
        v_h = ttnn.permute(ttnn.reshape(v_new, (1, TILE_SIZE, n_kv, hd)), (0, 2, 1, 3))
        v_h = self._rms_norm(v_h, None)

        r_h = ttnn.permute(ttnn.reshape(r, (1, TILE_SIZE, n_q, cfg.d_rel)), (0, 2, 1, 3))
        r_h = self._l2_clip(r_h, self.rel_l2_scale, cfg.rel_l2_clip_threshold)
        if self.is_full and tau_t is not None:
            q_h = ttnn.multiply(q_h, tau_t)
            r_h = ttnn.multiply(r_h, tau_t)

        r_pad = ttnn.pad(r_h, padding=((0, 0), (0, 0), (0, 0), (0, TILE_SIZE - cfg.d_rel)), value=0.0)
        ttnn.deallocate(r_h)
        rel_logits = ttnn.matmul(r_pad, self.rel_logits_proj, compute_kernel_config=self.ck_attn, dtype=ttnn.bfloat16)
        ttnn.deallocate(r_pad)

        # Batched on-device KV update for all max_batch sequences (L1 HEIGHT_SHARDED disjoint cores, BF16 inputs)
        if self.max_batch < TILE_SIZE:
            k_act = ttnn.slice(k_h, [0, 0, 0, 0], [1, n_kv, self.max_batch, hd])  # [1, 8, B, 128]
            v_act = ttnn.slice(v_h, [0, 0, 0, 0], [1, n_kv, self.max_batch, hd])
            if k_act is not k_h:
                ttnn.deallocate(k_h)
            if v_act is not v_h:
                ttnn.deallocate(v_h)
        else:
            k_act, v_act = k_h, v_h
        k_p = ttnn.permute(k_act, (0, 2, 1, 3))  # [1, B, 8, 128]
        v_p = ttnn.permute(v_act, (0, 2, 1, 3))
        ttnn.deallocate(k_act)
        ttnn.deallocate(v_act)
        k_pad = ttnn.pad(k_p, padding=((0, 0), (0, 0), (0, TILE_SIZE - n_kv), (0, 0)), value=0.0)
        v_pad = ttnn.pad(v_p, padding=((0, 0), (0, 0), (0, TILE_SIZE - n_kv), (0, 0)), value=0.0)
        ttnn.deallocate(k_p)
        ttnn.deallocate(v_p)
        k_bf16 = k_pad if k_pad.dtype == ttnn.bfloat16 else ttnn.typecast(k_pad, ttnn.bfloat16)
        v_bf16 = v_pad if v_pad.dtype == ttnn.bfloat16 else ttnn.typecast(v_pad, ttnn.bfloat16)
        if k_bf16 is not k_pad:
            ttnn.deallocate(k_pad)
        if v_bf16 is not v_pad:
            ttnn.deallocate(v_pad)
        k_u = ttnn.to_memory_config(k_bf16, self.k_upd_mem)
        v_u = ttnn.to_memory_config(v_bf16, self.v_upd_mem)
        ttnn.deallocate(k_bf16)
        ttnn.deallocate(v_bf16)
        ttnn.experimental.paged_fused_update_cache(
            k_cache, k_u, v_cache, v_u, update_idxs_tensor=pos_dev, page_table=None
        )
        ttnn.deallocate(k_u)
        ttnn.deallocate(v_u)

        # Slice KV bucket [max_batch, n_kv, attn_bucket, hd] — direct BFP8 matmul (zero repeat_interleave, zero KV cast!)
        if attn_bucket < self.max_seq:
            k_win = ttnn.slice(k_cache, [0, 0, 0, 0], [self.max_batch, n_kv, attn_bucket, hd])
            v_win = ttnn.slice(v_cache, [0, 0, 0, 0], [self.max_batch, n_kv, attn_bucket, hd])
        else:
            k_win, v_win = k_cache, v_cache

        # Pack GQA=3 query heads into tile height dim: [1, 24, 32, 128] -> [B, 8, 3, 128] (3x fewer tiles!)
        if self.max_batch < TILE_SIZE:
            q_sl = ttnn.slice(q_h, [0, 0, 0, 0], [1, n_q, self.max_batch, hd])
            if q_sl is not q_h:
                ttnn.deallocate(q_h)
        else:
            q_sl = q_h
        q_p = ttnn.permute(q_sl, (2, 0, 1, 3))  # [B, 1, 24, 128]
        ttnn.deallocate(q_sl)
        q_bf16 = q_p if q_p.dtype == ttnn.bfloat16 else ttnn.typecast(q_p, ttnn.bfloat16)
        if q_bf16 is not q_p:
            ttnn.deallocate(q_p)
        q_rm = ttnn.to_layout(q_bf16, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(q_bf16)
        q_gqa_rm = ttnn.reshape(q_rm, (self.max_batch, n_kv, gqa, hd))
        q_gqa = ttnn.to_layout(q_gqa_rm, ttnn.TILE_LAYOUT)
        ttnn.deallocate(q_rm)

        scores = ttnn.matmul(q_gqa, k_win, transpose_b=True, compute_kernel_config=self.ck_attn, dtype=ttnn.bfloat16)
        ttnn.deallocate(q_gqa)
        if k_win is not k_cache:
            ttnn.deallocate(k_win)
        scores = ttnn.multiply(scores, cfg.attn_scale)  # [B, 8, 3, attn_bucket] BF16

        # Vectorized on-device FastRPB gather -> [B, 8, 3, attn_bucket] BF16
        if self.max_batch < TILE_SIZE:
            rl_act = ttnn.slice(rel_logits, [0, 0, 0, 0], [1, n_q, self.max_batch, cfg.rel_extent])  # [1, 24, B, 1024]
            if rl_act is not rel_logits:
                ttnn.deallocate(rel_logits)
        else:
            rl_act = rel_logits
        rl_perm = ttnn.permute(rl_act, (0, 2, 3, 1))  # [1, B, 1024, 24]
        ttnn.deallocate(rl_act)
        rl_pad = ttnn.pad(rl_perm, padding=((0, 0), (0, 0), (0, 0), (0, TILE_SIZE - n_q)), value=0.0)
        ttnn.deallocate(rl_perm)
        rl_rm = ttnn.to_layout(rl_pad, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(rl_pad)
        rl_tbl = ttnn.reshape(rl_rm, (self.max_batch * cfg.rel_extent, TILE_SIZE))
        gb_rm = ttnn.embedding(dist_idx_dev, rl_tbl, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16)  # [1, B*bucket, 32]
        ttnn.deallocate(rl_rm)
        gb_sl = ttnn.slice(gb_rm, [0, 0, 0], [1, self.max_batch * attn_bucket, n_q])  # [1, B*bucket, 24]
        ttnn.deallocate(gb_rm)
        gb_4d = ttnn.reshape(gb_sl, (self.max_batch, attn_bucket, n_kv, gqa))
        gb_perm = ttnn.permute(gb_4d, (0, 2, 3, 1))  # [B, 8, 3, attn_bucket]
        ttnn.deallocate(gb_sl)
        r_bias = ttnn.to_layout(gb_perm, ttnn.TILE_LAYOUT)
        ttnn.deallocate(gb_perm)
        scores_b = ttnn.add(scores, r_bias)
        ttnn.deallocate(scores)
        ttnn.deallocate(r_bias)
        scores = ttnn.add(scores_b, attn_mask_dev)
        ttnn.deallocate(scores_b)

        # Exact numerically stable softmax + lse + dynamic sink gate on [B, 8, 3, attn_bucket] BF16
        m = ttnn.max(scores, dim=-1, keepdim=True)
        shifted = ttnn.subtract(scores, m)
        ttnn.deallocate(scores)
        exp_s = ttnn.exp(shifted)
        ttnn.deallocate(shifted)
        denom = ttnn.sum(exp_s, dim=-1, keepdim=True)
        probs = ttnn.divide(exp_s, denom)
        ttnn.deallocate(exp_s)
        log_d = ttnn.log(denom)
        ttnn.deallocate(denom)
        lse = ttnn.add(m, log_d)  # [B, 8, 3, 1]
        ttnn.deallocate(m)
        ttnn.deallocate(log_d)

        ctx = ttnn.matmul(probs, v_win, compute_kernel_config=self.ck_attn, dtype=ttnn.bfloat16)  # [B, 8, 3, 128]
        ttnn.deallocate(probs)
        if v_win is not v_cache:
            ttnn.deallocate(v_win)

        sink_sl = ttnn.slice(sink, [0, 0, 0, 0], [1, 1, self.max_batch, n_q]) if self.max_batch < TILE_SIZE else sink
        sink_rm = ttnn.to_layout(sink_sl, ttnn.ROW_MAJOR_LAYOUT)
        if sink_sl is not sink:
            ttnn.deallocate(sink_sl)
        sink_4d = ttnn.reshape(sink_rm, (self.max_batch, n_kv, gqa, 1))
        sink_tile = ttnn.to_layout(sink_4d, ttnn.TILE_LAYOUT)
        ttnn.deallocate(sink_rm)
        diff_s = ttnn.subtract(lse, sink_tile)
        ttnn.deallocate(lse)
        ttnn.deallocate(sink_tile)
        sg = ttnn.sigmoid(diff_s)
        ttnn.deallocate(diff_s)
        ctx_g = ttnn.multiply(ctx, sg)  # [B, 8, 3, 128] BF16
        ttnn.deallocate(ctx)
        ttnn.deallocate(sg)
        ctx_rm = ttnn.to_layout(ctx_g, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(ctx_g)
        ctx_flat = ttnn.reshape(ctx_rm, (1, 1, self.max_batch, cfg.q_dim))
        out_b = ttnn.to_layout(ctx_flat, ttnn.TILE_LAYOUT)
        ttnn.deallocate(ctx_rm)
        if self.max_batch < TILE_SIZE:
            out_pad = ttnn.pad(out_b, padding=((0, 0), (0, 0), (0, TILE_SIZE - self.max_batch), (0, 0)), value=0.0)
            ttnn.deallocate(out_b)
            out_b = out_pad
        return out_b

    def _apply_grafts_decode(
        self,
        out: Any,
        x0_emb: Any,
        h_pass0: Any | None,
        alpha_x0_t: Any | None,
        alpha_backout_t: Any | None,
        ple_idx_dev: Any | None,
        engram_hashes_dev: tuple[Any, Any, Any] | None,
    ) -> Any:
        """Apply Engram -> PLE -> X0 -> Backout in the exact SPEC.md order."""
        ttnn = _get_ttnn()
        if self.has_engram and engram_hashes_dev is not None and self.eng_proj is not None and self.eng_gate is not None:
            hb, ht, hs = engram_hashes_dev
            eb = ttnn.embedding(hb, self.eng_bi, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
            et = ttnn.embedding(ht, self.eng_tri, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
            es = ttnn.embedding(hs, self.eng_skip, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
            ecat = ttnn.concat([eb, et, es], dim=-1)
            ttnn.deallocate(eb)
            ttnn.deallocate(et)
            ttnn.deallocate(es)
            ecat_4d = ttnn.reshape(ecat, (1, 1, TILE_SIZE, 3 * self.cfg.engram_d_head))
            proj_e = self.eng_proj(ecat_4d)
            ttnn.deallocate(ecat_4d)
            gate_e = ttnn.sigmoid(ttnn.add(self.eng_gate(out), self.eng_gate_b))
            delta_e = ttnn.multiply(ttnn.multiply(gate_e, proj_e), self.eng_res_scale)
            ttnn.deallocate(gate_e)
            ttnn.deallocate(proj_e)
            out_n = ttnn.add(out, ttnn.typecast(delta_e, ttnn.bfloat16))
            ttnn.deallocate(delta_e)
            ttnn.deallocate(out)
            out = out_n

        if self.cfg.enable_ple and ple_idx_dev is not None and self.ple_proj is not None:
            pe = ttnn.embedding(ple_idx_dev, self.ple_emb, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
            pe_4d = ttnn.reshape(pe, (1, 1, TILE_SIZE, self.cfg.d_ple))
            dp = self.ple_proj(pe_4d)
            ttnn.deallocate(pe_4d)
            out_n = ttnn.add(out, dp)
            ttnn.deallocate(dp)
            ttnn.deallocate(out)
            out = out_n

        if self.cfg.enable_x0_backout and alpha_x0_t is not None:
            dx0 = ttnn.multiply(x0_emb, alpha_x0_t)
            out_n = ttnn.add(out, dx0)
            ttnn.deallocate(dx0)
            ttnn.deallocate(out)
            out = out_n

        if (
            self.cfg.enable_x0_backout
            and self.li == self.cfg.num_hidden_layers - 1
            and h_pass0 is not None
            and alpha_backout_t is not None
        ):
            dbo = ttnn.multiply(h_pass0, alpha_backout_t)
            out_n = ttnn.subtract(out, dbo)
            ttnn.deallocate(dbo)
            ttnn.deallocate(out)
            out = out_n

        return out

    def decode_step(
        self,
        h: Any,
        normed_blocks: list[Any],
        messages: list[Any] | None,
        *,
        slot_state: _SlotState,
        x0_emb: Any,
        h_pass0: Any | None,
        alpha_x0_t: Any | None,
        alpha_backout_t: Any | None,
        router_bias_t: Any | None,
        router_bias_np: np.ndarray | None,
        ple_idx_dev: Any | None,
        engram_hashes_dev: tuple[Any, Any, Any] | None,
        active_b: int,
        pos_list: list[int],
        tau_t: Any | None,
        attn_bucket: int,
        is_traced: bool,
        dist_idx_dev: Any | None = None,
        attn_mask_dev: Any | None = None,
        pos_dev: Any | None = None,
        mix_fn: Callable[[list[Any], Any, list[Any]], list[Any]],
    ) -> tuple[Any, list[Any]]:
        """Execute one effective layer visit for up to ``B=32`` packed decode sequences."""
        ttnn = _get_ttnn()
        cfg = self.cfg
        block_residual = h

        # 1. Pre-attention BlockAttnRes + MessageGate + input RMSNorm
        if self.li == 0:
            q_in = h
            k_in = h
            v_in = h
        elif self.is_full:
            q_in, k_in, v_in = mix_fn(normed_blocks, h, self.attn_q_packed)
        else:
            a_in = mix_fn(normed_blocks, h, self.attn_q_packed)[0]
            q_in = a_in
            k_in = a_in
            v_in = a_in

        if messages is not None and self.is_core:
            q_in = self._message_gate(q_in, messages[0], "attn")
            k_in = self._message_gate(k_in, messages[1], "k")
            v_in = self._message_gate(v_in, messages[2], "v")

        if self.is_full:
            q_normed = self._rms_norm(q_in, self.q_input_norm)
            k_normed = self._rms_norm(k_in, self.k_input_norm)
            v_normed = self._rms_norm(v_in, self.v_input_norm)
        else:
            q_normed = self._rms_norm(q_in, self.attn_norm)
            if k_in is q_in and v_in is q_in:
                k_normed = q_normed
                v_normed = q_normed
            else:
                k_normed = self._rms_norm(k_in, self.attn_norm)
                v_normed = self._rms_norm(v_in, self.attn_norm)

        # 2. Projections (fused Q + Gate + R + Sink(32))
        qgrs = self.wq_grs(q_normed)
        q = ttnn.slice(qgrs, [0, 0, 0, 0], [1, 1, TILE_SIZE, cfg.q_dim])
        gate_attn = ttnn.slice(qgrs, [0, 0, 0, cfg.q_dim], [1, 1, TILE_SIZE, 2 * cfg.q_dim])
        r = ttnn.slice(qgrs, [0, 0, 0, 2 * cfg.q_dim], [1, 1, TILE_SIZE, 2 * cfg.q_dim + cfg.rel_dim])
        sink = ttnn.slice(
            qgrs,
            [0, 0, 0, 2 * cfg.q_dim + cfg.rel_dim],
            [1, 1, TILE_SIZE, 2 * cfg.q_dim + cfg.rel_dim + cfg.num_attention_heads],
        )
        ttnn.deallocate(qgrs)

        kp = self.wk_dv(k_normed)
        vp = self.wv_dv(v_normed)
        if self.is_full:
            k_raw = ttnn.slice(kp, [0, 0, 0, 0], [1, 1, TILE_SIZE, cfg.kv_dim])
            k_dw = ttnn.slice(kp, [0, 0, 0, cfg.kv_dim], [1, 1, TILE_SIZE, cfg.kv_dim + TILE_SIZE])
            ttnn.deallocate(kp)
            v_raw = ttnn.slice(vp, [0, 0, 0, 0], [1, 1, TILE_SIZE, cfg.kv_dim])
            v_dw = ttnn.slice(vp, [0, 0, 0, cfg.kv_dim], [1, 1, TILE_SIZE, cfg.kv_dim + TILE_SIZE])
            ttnn.deallocate(vp)
            k_conv = self._dynamic_sconv_decode(k_raw, k_dw, slot_state.k_sconv, self.k_sconv_static)
            v_conv = self._dynamic_sconv_decode(v_raw, v_dw, slot_state.v_sconv, self.v_sconv_static)
            ttnn.deallocate(k_dw)
            ttnn.deallocate(v_dw)
            ttnn.deallocate(k_raw)
            ttnn.deallocate(v_raw)
        else:
            k_conv = self._static_sconv_decode(kp, slot_state.k_sconv, self.k_sconv_w)
            v_conv = self._static_sconv_decode(vp, slot_state.v_sconv, self.v_sconv_w)
            ttnn.deallocate(kp)
            ttnn.deallocate(vp)

        # 3. Attention with FastRPB + Dynamic Sinks
        if is_traced and dist_idx_dev is not None and attn_mask_dev is not None and pos_dev is not None:
            attn_ctx = self._attention_decode_traced(
                q, k_conv, v_conv, r, sink, slot_state.kv_cache, tau_t, dist_idx_dev, attn_mask_dev, pos_dev, attn_bucket
            )
        else:
            attn_ctx = self._attention_decode_exact(
                q, k_conv, v_conv, r, sink, slot_state.kv_cache, active_b, pos_list, tau_t, attn_bucket, is_traced=False
            )
        ttnn.deallocate(q)
        ttnn.deallocate(k_conv)
        ttnn.deallocate(v_conv)
        ttnn.deallocate(r)
        ttnn.deallocate(sink)

        gated_attn = ttnn.multiply(gate_attn, attn_ctx, input_tensor_a_activations=[ttnn.UnaryOpType.SIGMOID])
        ttnn.deallocate(gate_attn)
        ttnn.deallocate(attn_ctx)
        ao_raw = self.wo_ud(gated_attn)
        ttnn.deallocate(gated_attn)
        attn_out = self._static_sconv_decode(ao_raw, slot_state.attn_sconv, self.attn_sconv_w)
        ttnn.deallocate(ao_raw)

        # 4. Block boundary rule (SPEC.md lines 115-122)
        if self.is_block_boundary:
            residual = attn_out
            nb_for_mlp = [*normed_blocks, self._rms_norm(block_residual, None)]
        else:
            residual = ttnn.add(block_residual, attn_out)
            ttnn.deallocate(attn_out)
            nb_for_mlp = normed_blocks

        # 5. Pre-MLP BlockAttnRes + MessageGate + mlp_norm
        mlp_in = mix_fn(nb_for_mlp, residual, self.mlp_q_packed)[0]
        if messages is not None and self.is_core:
            mlp_in = self._message_gate(mlp_in, messages[3], "mlp")
        mlp_normed = self._rms_norm(mlp_in, self.mlp_norm)

        # 6. MoE + SharedSwiGLUHub + mlp_sconv
        if self.moe_mode == "active":
            moe_out = self._moe_active_decode(mlp_normed, active_b, router_bias_np)
        else:
            moe_out = self._moe_batched_decode(mlp_normed, router_bias_t)

        if self.hub_gu is not None and self.hub_down is not None:
            h_gu = self.hub_gu(mlp_normed)
            hg = ttnn.slice(h_gu, [0, 0, 0, 0], [1, 1, TILE_SIZE, cfg.d_hub])
            hu = ttnn.slice(h_gu, [0, 0, 0, cfg.d_hub], [1, 1, TILE_SIZE, 2 * cfg.d_hub])
            ttnn.deallocate(h_gu)
            h_act = ttnn.multiply(hg, hu, input_tensor_a_activations=[ttnn.UnaryOpType.SILU])
            ttnn.deallocate(hg)
            ttnn.deallocate(hu)
            h_out = self.hub_down(h_act)
            ttnn.deallocate(h_act)
            mlp_sum = ttnn.add(moe_out, h_out)
            ttnn.deallocate(moe_out)
            ttnn.deallocate(h_out)
        else:
            mlp_sum = moe_out
        ttnn.deallocate(mlp_normed)

        mlp_out = self._static_sconv_decode(mlp_sum, slot_state.mlp_sconv, self.mlp_sconv_w)
        ttnn.deallocate(mlp_sum)

        new_h = ttnn.add(residual, mlp_out)
        ttnn.deallocate(residual)
        ttnn.deallocate(mlp_out)

        # 7. Post-layer OSAI grafts: Engram -> PLE -> X0 -> Backout
        new_h = self._apply_grafts_decode(
            new_h, x0_emb, h_pass0, alpha_x0_t, alpha_backout_t, ple_idx_dev, engram_hashes_dev
        )
        return new_h, nb_for_mlp


@dataclass
class _SlotState:
    """Mutable per-effective-slot KV cache & 4 ShortConv state rings."""

    kv_cache: tuple[Any, Any]
    k_sconv: tuple[Any, Any, Any]
    v_sconv: tuple[Any, Any, Any]
    attn_sconv: tuple[Any, Any, Any]
    mlp_sconv: tuple[Any, Any, Any]


def _alloc_slot_state(cfg: OSAIKernel1Config, device: Any, max_batch: int, max_seq: int, kv_dtype: Any) -> _SlotState:
    ttnn = _get_ttnn()
    k_cache = ttnn.zeros(
        (max_batch, cfg.num_key_value_heads, max_seq, cfg.head_dim),
        dtype=kv_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    v_cache = ttnn.zeros(
        (max_batch, cfg.num_key_value_heads, max_seq, cfg.head_dim),
        dtype=kv_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    def _ring(dim: int) -> tuple[Any, Any, Any]:
        return (
            ttnn.zeros((1, 1, TILE_SIZE, dim), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG),
            ttnn.zeros((1, 1, TILE_SIZE, dim), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG),
            ttnn.zeros((1, 1, TILE_SIZE, dim), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG),
        )

    return _SlotState(
        kv_cache=(k_cache, v_cache),
        k_sconv=_ring(cfg.kv_dim),
        v_sconv=_ring(cfg.kv_dim),
        attn_sconv=_ring(cfg.hidden_size),
        mlp_sconv=_ring(cfg.hidden_size),
    )


def _zero_ring(ring: tuple[Any, Any, Any], zero_src: Any) -> None:
    ttnn = _get_ttnn()
    for t in ring:
        ttnn.copy(zero_src, t)


# ---------------------------------------------------------------------------
# Public Engine Class (exact SPEC.md Section 4 interface)
# ---------------------------------------------------------------------------

class BlackholeOSAIKernel1Engine:
    """Native Tenstorrent Blackhole P150a inference engine for OSAI-Kernel-1."""

    def __init__(
        self,
        model_dir: str | Path,
        cache_dir: str | Path | None = None,
        *,
        max_seq: int = 4096,
        max_batch: int = 8,
        weight_dtype: str = "bfp8",
        enable_copy_pointer: bool = True,
        enable_trace: bool = True,
        moe_mode: str = "auto",
        device_id: int = 0,
    ) -> None:
        if weight_dtype not in ("bfp8", "bfp4"):
            raise ValueError(f"Unsupported weight_dtype={weight_dtype!r}; expected 'bfp8' or 'bfp4'")
        if max_batch < 1 or max_batch > TILE_SIZE:
            raise ValueError(f"max_batch must be in [1, {TILE_SIZE}], got {max_batch}")

        self.model_dir = Path(model_dir)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.max_seq = int(max_seq)
        self.max_batch = int(max_batch)
        self.weight_dtype_str = weight_dtype
        self.enable_copy_pointer = bool(enable_copy_pointer)
        self.enable_trace = bool(enable_trace)
        self.moe_mode_req = moe_mode
        self.device_id = int(device_id)

        ttnn = _get_ttnn()
        # 512 MiB trace region easily holds all 4 context buckets (512/1024/2048/4096) simultaneously.
        self.device = ttnn.open_device(device_id=self.device_id, trace_region_size=512 * 1024 * 1024)
        self._closed = False
        self._traces: dict[tuple[int, int, bool], tuple[int, Any, Any]] = {}
        self._warmed_trace_bufs: dict[tuple[int, int, bool], tuple[Any, Any, Any, Any]] = {}
        self._trace_failed = False

        # Compute kernel configs (proven Blackhole P150a settings)
        arch = self.device.arch()
        self.ck_norm = ttnn.init_device_compute_kernel_config(
            arch, math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
        )
        self.ck_attn = ttnn.init_device_compute_kernel_config(
            arch, math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
        )
        self.ck_lofi = ttnn.init_device_compute_kernel_config(
            arch, math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=True
        )
        self.ck_head = ttnn.init_device_compute_kernel_config(
            arch, math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=True
        )
        self.ck_fp32 = ttnn.init_device_compute_kernel_config(
            arch, math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
        )

        self._load_model(self.model_dir, self.cache_dir)

    def _effective_moe_mode(self) -> str:
        if self.moe_mode_req == "auto":
            return "batched" if self.enable_trace else "active"
        if self.moe_mode_req == "sparse":
            # Gracefully fall back to batched if sparse_matmul doesn't match expected API
            ttnn = _get_ttnn()
            if not hasattr(ttnn, "sparse_matmul"):
                print("[ttnn_engine] ttnn.sparse_matmul unavailable; falling back to 'batched'", flush=True)
                return "batched"
            return "batched"
        return self.moe_mode_req

    def _load_model(self, model_dir: Path, cache_dir: Path | None) -> None:
        t0 = time.perf_counter()
        ttnn = _get_ttnn()
        self.model_dir = model_dir
        self.cache_dir = cache_dir
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.cfg = OSAIKernel1Config.from_model_dir(model_dir)
        self.tokenizer = _load_tokenizer(model_dir)
        self.weight_dtype = ttnn.bfloat4_b if self.weight_dtype_str == "bfp4" else ttnn.bfloat8_b
        self.moe_mode = self._effective_moe_mode()
        self.kv_dtype = ttnn.bfloat8_b

        cfg = self.cfg
        l0_moe_sentinel = "exp_down_31.tensorbin" if self.moe_mode == "active" else "experts_gu_flat.tensorbin"
        cache_ready = (
            self.cache_dir is not None
            and (self.cache_dir / "lm_head_5.tensorbin").exists()
            and (self.cache_dir / "embed_normed.tensorbin").exists()
            and (self.cache_dir / "layer_00" / l0_moe_sentinel).exists()
            and (not cfg.enable_loop_moe_bias or (self.cache_dir / "loop_router_bias.npy").exists())
            and (not cfg.enable_x0_backout or (self.cache_dir / "alpha_backout.tensorbin").exists())
        )
        weights = None if cache_ready else OSAIKernel1Weights(model_dir)
        if cache_ready:
            print(f"[ttnn_engine] Loading tensorbin cache from {self.cache_dir} (dtype={self.weight_dtype_str}, moe={self.moe_mode})...", flush=True)
        else:
            print(f"[ttnn_engine] Building tensorbin cache in {self.cache_dir} (dtype={self.weight_dtype_str}, moe={self.moe_mode})...", flush=True)

        def _p(name: str) -> Path | None:
            return (self.cache_dir / f"{name}.tensorbin") if self.cache_dir is not None else None

        # Pre-normalized embedding table: embed_norm(embed.weight) in BF16 ROW_MAJOR DRAM
        def _build_embed() -> Any:
            assert weights is not None
            emb = weights.get_f32("model.llm.embed.weight")
            emb_nw = weights.get_f32("model.llm.embed_norm.weight")
            emb_normed = _np_rms_norm(emb, emb_nw, cfg.rms_norm_eps)
            return upload_tensor(emb_normed, self.device, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)

        self.embed_w = load_or_build(_p("embed_normed"), self.device, _build_embed)

        # Final norm + output query + cross-pass message queries
        self.final_norm = load_or_build(
            _p("final_norm"),
            self.device,
            lambda: upload_tensor(weights.get_f32("model.llm.norm.weight").reshape(1, 1, 1, cfg.hidden_size), self.device, ttnn.bfloat16),  # type: ignore[union-attr]
        )
        self.output_query = load_or_build(
            _p("output_query"),
            self.device,
            lambda: upload_tensor(weights.get_f32("model.llm.attn_res.output_query").reshape(1, 1, 1, cfg.hidden_size), self.device, ttnn.float32),  # type: ignore[union-attr]
        )

        inv_sqrt_d = float(cfg.hidden_size**-0.5)
        self.output_q_packed = _pack_queries_mat([self.output_query], inv_sqrt_d, self.device)

        # Cross-pass message queries [n_core, 4] tensors: [q[2*j], kv[2*j], kv[2*j+1], q[2*j+1]]
        self.msg_queries: list[list[Any]] = []
        self.msg_q_packed: list[tuple[Any, int]] = []
        if not cache_ready:
            assert weights is not None
            cp_q = weights.get_f32("model.llm.middle_cycle_cross_pass_queries")  # [24, D]
            cp_kv = weights.get_f32("model.llm.middle_cycle_cross_pass_kv_queries")  # [24, D]
        for j in range(cfg.n_core):
            qs: list[Any] = []
            for m_i in range(4):
                def _build_mq(jj: int = j, mi: int = m_i) -> Any:
                    vec = cp_q[2 * jj] if mi == 0 else (cp_kv[2 * jj] if mi == 1 else (cp_kv[2 * jj + 1] if mi == 2 else cp_q[2 * jj + 1]))
                    return upload_tensor(vec.reshape(1, 1, 1, cfg.hidden_size), self.device, ttnn.float32)

                qs.append(load_or_build(_p(f"msg_q_{j:02d}_{m_i}"), self.device, _build_mq))
            self.msg_queries.append(qs)
            self.msg_q_packed.append(_pack_queries_mat(qs, inv_sqrt_d, self.device))

        # Loop router bias [3, 12, 32]
        self.loop_router_bias_np: np.ndarray | None = None
        self.loop_router_bias_t: list[list[Any]] = []
        if cfg.enable_loop_moe_bias:
            if not cache_ready:
                assert weights is not None
                lrb = weights.get_f32("loop_router_bias")  # [3, 12, 32]
                self.loop_router_bias_np = lrb
            elif self.cache_dir is not None and (self.cache_dir / "loop_router_bias.npy").exists():
                self.loop_router_bias_np = np.load(self.cache_dir / "loop_router_bias.npy")
            for p_idx in range(cfg.num_passes):
                row_t: list[Any] = []
                for j in range(cfg.n_core):
                    row_t.append(
                        load_or_build(
                            _p(f"lrb_{p_idx}_{j:02d}"),
                            self.device,
                            lambda pp=p_idx, jj=j: upload_tensor(self.loop_router_bias_np[pp, jj].reshape(1, 1, 1, cfg.n_routed_experts), self.device, ttnn.float32),  # type: ignore[index]
                        )
                    )
                self.loop_router_bias_t.append(row_t)

        # X0 & Backout scalars
        self.alpha_x0_t: list[Any] = []
        self.alpha_backout_t: Any = None
        if cfg.enable_x0_backout:
            ax0_np = weights.get_f32("alpha_x0") if weights is not None else None
            abo_np = weights.get_f32("alpha_backout") if weights is not None else None
            for li in range(cfg.num_hidden_layers):
                self.alpha_x0_t.append(
                    load_or_build(
                        _p(f"alpha_x0_{li:02d}"),
                        self.device,
                        lambda i=li: upload_tensor(np.array([[[[float(ax0_np[i])]]]], dtype=np.float32), self.device, ttnn.bfloat16),  # type: ignore[index]
                    )
                )
            self.alpha_backout_t = load_or_build(
                _p("alpha_backout"),
                self.device,
                lambda: upload_tensor(np.array([[[[float(abo_np.reshape(-1)[0])]]]], dtype=np.float32), self.device, ttnn.bfloat16),  # type: ignore[union-attr]
            )

        # Load all 24 physical layers with pipelined CPU prefetch during cold build
        self.layers: list[_BlackholeLayer] = []
        if cache_ready:
            for li in range(cfg.num_hidden_layers):
                self.layers.append(
                    _BlackholeLayer(
                        li, cfg, self.device, self.cache_dir,
                        weight_dtype=self.weight_dtype, moe_mode=self.moe_mode,
                        max_seq=self.max_seq, max_batch=self.max_batch,
                        ck_norm=self.ck_norm, ck_attn=self.ck_attn, ck_lofi=self.ck_lofi, ck_fp32=self.ck_fp32,
                    )
                )
                if (li + 1) % 6 == 0:
                    print(f"  loaded {li + 1:2d}/{cfg.num_hidden_layers} layers ({time.perf_counter() - t0:.2f}s)", flush=True)
        else:
            assert weights is not None
            with ThreadPoolExecutor(max_workers=4) as pool:
                futs = {i: pool.submit(_prep_layer_numpy, i, cfg, weights) for i in range(min(3, cfg.num_hidden_layers))}
                for li in range(cfg.num_hidden_layers):
                    if li + 3 < cfg.num_hidden_layers:
                        futs[li + 3] = pool.submit(_prep_layer_numpy, li + 3, cfg, weights)
                    prepped = futs.pop(li).result()
                    self.layers.append(
                        _BlackholeLayer(
                            li, cfg, self.device, self.cache_dir,
                            weight_dtype=self.weight_dtype, moe_mode=self.moe_mode,
                            max_seq=self.max_seq, max_batch=self.max_batch,
                            ck_norm=self.ck_norm, ck_attn=self.ck_attn, ck_lofi=self.ck_lofi, ck_fp32=self.ck_fp32,
                            prepped=prepped,
                        )
                    )
                    del prepped
                    if (li + 1) % 4 == 0 or li == 0 or li == cfg.num_hidden_layers - 1:
                        print(f"  built & cached layer {li + 1:2d}/{cfg.num_hidden_layers} ({time.perf_counter() - t0:.1f}s)", flush=True)

        # 6-chunk DRAM-sharded lm_head: [2304, 33504] x 6 = 201024
        n_chunks = 6
        chunk_v = cfg.vocab_size // n_chunks
        assert chunk_v * n_chunks == cfg.vocab_size and chunk_v % TILE_SIZE == 0
        lm_w = None if cache_ready else weights.get_f32("model.llm.unembed.weight").T  # type: ignore[union-attr]
        self.lm_chunks: list[_DRAMLinear] = []
        for c in range(n_chunks):
            w_c = load_or_build(
                _p(f"lm_head_{c}"),
                self.device,
                lambda cc=c, w_src=lm_w: upload_tensor(
                    np.ascontiguousarray(w_src[:, cc * chunk_v : (cc + 1) * chunk_v]),  # type: ignore[index]
                    self.device,
                    ttnn.bfloat8_b,
                    ttnn.TILE_LAYOUT,
                    dram_shard_mem(self.device, cfg.hidden_size, chunk_v),
                ),
            )
            self.lm_chunks.append(
                _DRAMLinear(
                    f"lm_head_{c}", w_c, cfg.hidden_size, chunk_v, self.ck_head,
                    out_dtype=ttnn.bfloat16, num_workers_per_dram_bank=1, in0_block_w=2,
                )
            )
        del lm_w

        # CopyPointer CPU weights (tiny, < 2 MB total -> exact parity!)
        self.copy_pointer: _CopyPointerCPUState | None = None
        if cfg.enable_copy_pointer and self.enable_copy_pointer:
            cp_weights = weights if weights is not None else OSAIKernel1Weights(model_dir)
            if cp_weights.has("copy_pointer.q_proj.weight"):
                self.copy_pointer = _CopyPointerCPUState(
                    q_proj=cp_weights.get_f32("copy_pointer.q_proj.weight"),
                    k_proj=cp_weights.get_f32("copy_pointer.k_proj.weight"),
                    copy_offset_w=cp_weights.get_f32("copy_pointer.copy_offset.weight"),
                    copy_offset_b=float(cp_weights.get_f32("copy_pointer.copy_offset.bias").reshape(-1)[0]),
                    qk_scale=float(cp_weights.get_f32("copy_pointer.qk_scale").reshape(-1)[0]),
                    log_slope_raw=float(cp_weights.get_f32("copy_pointer.log_slope_raw").reshape(-1)[0]),
                    unpadded_vocab=cfg.unpadded_vocab_size,
                    max_batch=self.max_batch,
                    max_seq=self.max_seq,
                )
            if weights is None:
                cp_weights.close()

        if self.loop_router_bias_np is not None and self.cache_dir is not None and not (self.cache_dir / "loop_router_bias.npy").exists():
            # Keep tiny scalar bias sidecar (< 5 KB) so reload doesn't re-open safetensors
            np.save(self.cache_dir / "loop_router_bias.npy", self.loop_router_bias_np)

        if weights is not None:
            weights.close()

        # Allocate 48 independent effective-slot KV caches & ShortConv rings
        self.slots: list[_SlotState] = [
            _alloc_slot_state(cfg, self.device, self.max_batch, self.max_seq, self.kv_dtype)
            for _ in range(cfg.num_effective_layers)
        ]

        # Static trace input buffers
        self.tok_dev = upload_u32(np.zeros((1, TILE_SIZE), dtype=np.uint32), self.device)
        self.ple_idx_dev = upload_u32(np.zeros((1, TILE_SIZE), dtype=np.uint32), self.device)
        self.h_bi_dev = upload_u32(np.zeros((1, TILE_SIZE), dtype=np.uint32), self.device)
        self.h_tri_dev = upload_u32(np.zeros((1, TILE_SIZE), dtype=np.uint32), self.device)
        self.h_skip_dev = upload_u32(np.zeros((1, TILE_SIZE), dtype=np.uint32), self.device)
        self.tau_dev = upload_tensor(np.ones((1, 1, TILE_SIZE, 1), dtype=np.float32), self.device, ttnn.float32)
        self.pos_dev = upload_i32(np.zeros((self.max_batch,), dtype=np.int32), self.device)
        self._zero_kv_t = ttnn.zeros((1, 1, TILE_SIZE, cfg.kv_dim), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self._zero_d_t = ttnn.zeros((1, 1, TILE_SIZE, cfg.hidden_size), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        print(f"[ttnn_engine] OSAI-Kernel-1 ready on Blackhole P150a in {time.perf_counter() - t0:.2f}s!", flush=True)

    def _mix(self, normed_blocks: list[Any], partial: Any, queries: Any) -> list[Any]:
        """Exact padding-free BlockAttentionResidual / MessageAttentionResidual (batched Q-matmul on dim=1)."""
        ttnn = _get_ttnn()
        p_norm = self._rms_norm_plain(partial)
        all_blocks = [*normed_blocks, p_norm]
        s_b = len(all_blocks)

        if isinstance(queries, tuple):
            q_mat, n_q = queries
            if s_b == 1:
                return [all_blocks[0] for _ in range(n_q)]
            b_stack = ttnn.concat(all_blocks, dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(p_norm)
            # Single batched matmul computes ALL s_b x n_q dot products in 1 kernel!
            sc = ttnn.matmul(b_stack, q_mat, compute_kernel_config=self.ck_norm, dtype=ttnn.bfloat16)  # [1, s_b, 32, 32]
            m = ttnn.max(sc, dim=1, keepdim=True)
            sh = ttnn.subtract(sc, m)
            ttnn.deallocate(sc)
            ttnn.deallocate(m)
            ex = ttnn.exp(sh)
            ttnn.deallocate(sh)
            den = ttnn.sum(ex, dim=1, keepdim=True)
            w_all = ttnn.divide(ex, den)  # [1, s_b, 32, 32]
            ttnn.deallocate(ex)
            ttnn.deallocate(den)
            results: list[Any] = []
            for qi in range(n_q):
                wi = ttnn.slice(w_all, [0, 0, 0, qi], [1, s_b, TILE_SIZE, qi + 1])
                weighted = ttnn.multiply(b_stack, wi)
                ttnn.deallocate(wi)
                acc = ttnn.sum(weighted, dim=1, keepdim=True)
                ttnn.deallocate(weighted)
                if acc.dtype != ttnn.bfloat16:
                    acc_bf = ttnn.typecast(acc, ttnn.bfloat16)
                    ttnn.deallocate(acc)
                    acc = acc_bf
                results.append(acc)
            ttnn.deallocate(w_all)
            ttnn.deallocate(b_stack)
            return results

        inv_sqrt_d = float(self.cfg.hidden_size**-0.5)
        if s_b == 1:
            return [all_blocks[0] for _ in queries]
        b_stack = ttnn.concat(all_blocks, dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(p_norm)
        results = []
        for q in queries:
            prod = ttnn.multiply(b_stack, q)
            s_raw = ttnn.sum(prod, dim=-1, keepdim=True)
            ttnn.deallocate(prod)
            sc = ttnn.multiply(s_raw, inv_sqrt_d)
            ttnn.deallocate(s_raw)
            m = ttnn.max(sc, dim=1, keepdim=True)
            sh = ttnn.subtract(sc, m)
            ttnn.deallocate(sc)
            ttnn.deallocate(m)
            ex = ttnn.exp(sh)
            ttnn.deallocate(sh)
            den = ttnn.sum(ex, dim=1, keepdim=True)
            w = ttnn.divide(ex, den)
            ttnn.deallocate(ex)
            ttnn.deallocate(den)
            weighted = ttnn.multiply(b_stack, w)
            ttnn.deallocate(w)
            acc = ttnn.sum(weighted, dim=1, keepdim=True)
            ttnn.deallocate(weighted)
            if acc.dtype != ttnn.bfloat16:
                acc_bf = ttnn.typecast(acc, ttnn.bfloat16)
                ttnn.deallocate(acc)
                acc = acc_bf
            results.append(acc)
        ttnn.deallocate(b_stack)
        return results

    def _rms_norm_plain(self, x: Any) -> Any:
        ttnn = _get_ttnn()
        return ttnn.rms_norm(
            x, epsilon=self.cfg.rms_norm_eps, compute_kernel_config=self.ck_norm, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

    def _reset_states(self) -> None:
        for slot in self.slots:
            _zero_ring(slot.k_sconv, self._zero_kv_t)
            _zero_ring(slot.v_sconv, self._zero_kv_t)
            _zero_ring(slot.attn_sconv, self._zero_d_t)
            _zero_ring(slot.mlp_sconv, self._zero_d_t)
        if self.copy_pointer is not None:
            self.copy_pointer.reset_all()

    def _head_logits(self, h_final_in: Any, *, apply_softcap: bool) -> Any:
        """Apply final RMSNorm + 6-chunk DRAM-sharded lm_head + optional softcap 30*tanh(x/30)."""
        ttnn = _get_ttnn()
        cfg = self.cfg
        hn = ttnn.rms_norm(
            h_final_in, epsilon=cfg.rms_norm_eps, weight=self.final_norm,
            compute_kernel_config=self.ck_norm, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        hn_q = ttnn.typecast(hn, ttnn.bfloat8_b)
        ttnn.deallocate(hn)
        parts = [chunk(hn_q) for chunk in self.lm_chunks]
        ttnn.deallocate(hn_q)
        logits_full = ttnn.concat(parts, dim=-1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for p in parts:
            ttnn.deallocate(p)
        logits = ttnn.slice(logits_full, [0, 0, 0, 0], [1, 1, self.max_batch, cfg.unpadded_vocab_size])
        ttnn.deallocate(logits_full)
        if apply_softcap:
            sc = cfg.final_logit_softcapping
            capped = ttnn.multiply(ttnn.tanh(ttnn.multiply(logits, 1.0 / sc)), sc)
            ttnn.deallocate(logits)
            return capped
        return logits

    def _forward_decode_graph(
        self,
        *,
        active_b: int,
        pos_list: list[int],
        full_bucket: int,
        swa_bucket: int,
        is_traced: bool,
        dist_full_dev: Any | None = None,
        mask_full_dev: Any | None = None,
        dist_swa_dev: Any | None = None,
        mask_swa_dev: Any | None = None,
        engram_hashes_dev: tuple[Any, Any, Any] | None = None,
        apply_softcap: bool = True,
    ) -> tuple[Any, Any]:
        """Run full 48-effective-layer forward pass for a packed ``[1, 1, 32, D]`` decode step."""
        ttnn = _get_ttnn()
        cfg = self.cfg

        x0_emb = ttnn.embedding(self.tok_dev, self.embed_w, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
        x0_emb = ttnn.reshape(x0_emb, (1, 1, TILE_SIZE, cfg.hidden_size))
        h = x0_emb
        normed_blocks: list[Any] = []
        eh = engram_hashes_dev if engram_hashes_dev is not None else (self.h_bi_dev, self.h_tri_dev, self.h_skip_dev)

        def _run_layer(li: int, p_idx: int, cur_h: Any, cur_nb: list[Any], msgs: list[Any] | None, h_p0: Any | None) -> tuple[Any, list[Any]]:
            layer = self.layers[li]
            slot_idx = _effective_slot(li, p_idx, cfg.core_start, cfg.core_end, cfg.num_hidden_layers)
            is_full = layer.is_full
            j = li - cfg.core_start
            rb_t = self.loop_router_bias_t[p_idx][j] if (cfg.enable_loop_moe_bias and layer.is_core and self.loop_router_bias_t) else None
            rb_np = self.loop_router_bias_np[p_idx, j] if (cfg.enable_loop_moe_bias and layer.is_core and self.loop_router_bias_np is not None) else None
            ax0 = self.alpha_x0_t[li] if self.alpha_x0_t else None
            return layer.decode_step(
                cur_h,
                cur_nb,
                msgs,
                slot_state=self.slots[slot_idx],
                x0_emb=x0_emb,
                h_pass0=h_p0,
                alpha_x0_t=ax0,
                alpha_backout_t=self.alpha_backout_t,
                router_bias_t=rb_t,
                router_bias_np=rb_np,
                ple_idx_dev=self.ple_idx_dev if cfg.enable_ple else None,
                engram_hashes_dev=eh if layer.has_engram else None,
                active_b=active_b,
                pos_list=pos_list,
                tau_t=self.tau_dev if is_full else None,
                attn_bucket=full_bucket if is_full else swa_bucket,
                is_traced=is_traced,
                dist_idx_dev=dist_full_dev if is_full else dist_swa_dev,
                attn_mask_dev=mask_full_dev if is_full else mask_swa_dev,
                pos_dev=self.pos_dev,
                mix_fn=self._mix,
            )

        # Preamble: layers 0..core_start-1
        for li in range(cfg.core_start):
            h, normed_blocks = _run_layer(li, 0, h, normed_blocks, None, None)

        pre_loop_h = h
        pre_loop_nb = list(normed_blocks)
        num_pre_blocks = len(pre_loop_nb)
        h_pass0: Any = None

        # Looped core: 3 passes over 6..17
        for p_idx in range(cfg.num_passes):
            if p_idx == 0:
                normed_prev_blocks: list[Any] = []
                prev_h: Any = None
            else:
                normed_prev_blocks = normed_blocks[num_pre_blocks + 1 :]
                prev_h = h
                h = pre_loop_h
                normed_blocks = list(pre_loop_nb)

            for li in range(cfg.core_start, cfg.core_end):
                msgs = self._mix(normed_prev_blocks, prev_h, self.msg_q_packed[li - cfg.core_start]) if p_idx > 0 else None
                h, normed_blocks = _run_layer(li, p_idx, h, normed_blocks, msgs, None)
                if msgs is not None:
                    for mt in msgs:
                        ttnn.deallocate(mt)
                if p_idx == 0 and li == cfg.core_end - 1:
                    h_pass0 = h

        # Coda: layers core_end..num_hidden_layers-1
        for li in range(cfg.core_end, cfg.num_hidden_layers):
            h, normed_blocks = _run_layer(li, 0, h, normed_blocks, None, h_pass0)

        h_out_tile = self._mix(normed_blocks, h, self.output_q_packed)[0]
        logits_tile = self._head_logits(h_out_tile, apply_softcap=apply_softcap)
        # Convert final outputs to FP32 ROW_MAJOR on device (inside trace!) -> ~2-3ms PCIe read,
        # zero host CPU untilize, and zero post-trace buffer allocation warnings.
        h_sl = ttnn.slice(h_out_tile, [0, 0, 0, 0], [1, 1, self.max_batch, cfg.hidden_size]) if self.max_batch < TILE_SIZE else h_out_tile
        if h_sl is not h_out_tile:
            ttnn.deallocate(h_out_tile)
        h_f32 = h_sl if h_sl.dtype == ttnn.float32 else ttnn.typecast(h_sl, ttnn.float32)
        if h_f32 is not h_sl:
            ttnn.deallocate(h_sl)
        h_rm = ttnn.to_layout(h_f32, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(h_f32)

        l_f32 = logits_tile if logits_tile.dtype == ttnn.float32 else ttnn.typecast(logits_tile, ttnn.float32)
        if l_f32 is not logits_tile:
            ttnn.deallocate(logits_tile)
        l_rm = ttnn.to_layout(l_f32, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(l_f32)
        ttnn.deallocate(x0_emb)
        return h_rm, l_rm

    def _update_step_inputs(self, cur_ids: list[int], prev1_ids: list[int], prev2_ids: list[int], pos_list: list[int]) -> None:
        ttnn = _get_ttnn()
        b = len(cur_ids)
        tok_arr = np.zeros((1, TILE_SIZE), dtype=np.uint32)
        p1_arr = np.zeros((1, TILE_SIZE), dtype=np.uint32)
        p2_arr = np.zeros((1, TILE_SIZE), dtype=np.uint32)
        tau_arr = np.ones((1, 1, TILE_SIZE, 1), dtype=np.float32)
        pos_arr = np.zeros((self.max_batch,), dtype=np.int32)
        tok_arr[0, :b] = cur_ids
        p1_arr[0, :b] = prev1_ids
        p2_arr[0, :b] = prev2_ids
        pos_arr[:b] = pos_list
        tau_arr[0, 0, :b, 0] = _tau_for_pos(np.array(pos_list, dtype=np.int32), self.cfg.log_scaling_alpha, self.cfg.log_scaling_n_floor)

        hb, ht, hs = _engram_hashes(tok_arr, p1_arr, p2_arr, self.cfg.engram_buckets)
        ple_arr = (tok_arr & np.uint32(self.cfg.ple_buckets - 1)).astype(np.uint32)

        ttnn.copy_host_to_device_tensor(ttnn.Tensor(tok_arr, ttnn.uint32), self.tok_dev)
        ttnn.copy_host_to_device_tensor(ttnn.Tensor(ple_arr, ttnn.uint32), self.ple_idx_dev)
        ttnn.copy_host_to_device_tensor(ttnn.Tensor(hb, ttnn.uint32), self.h_bi_dev)
        ttnn.copy_host_to_device_tensor(ttnn.Tensor(ht, ttnn.uint32), self.h_tri_dev)
        ttnn.copy_host_to_device_tensor(ttnn.Tensor(hs, ttnn.uint32), self.h_skip_dev)
        ttnn.copy_host_to_device_tensor(ttnn.Tensor(pos_arr, ttnn.int32), self.pos_dev)
        ttnn.copy_host_to_device_tensor(
            ttnn.to_layout(ttnn.Tensor(tau_arr, ttnn.float32), ttnn.TILE_LAYOUT),
            self.tau_dev,
        )

    def _build_attn_buffers(self, pos_list: list[int], bucket: int, is_full: bool) -> tuple[np.ndarray, np.ndarray]:
        dist = np.zeros((1, self.max_batch * bucket), dtype=np.uint32)
        mask = np.full((self.max_batch, 1, 1, bucket), MASK_NEG_VAL, dtype=np.float32)
        j = np.arange(bucket, dtype=np.int32)
        rel_ext = self.cfg.rel_extent
        for b in range(self.max_batch):
            base = b * rel_ext
            if b < len(pos_list) and pos_list[b] >= 0:
                pos_b = pos_list[b]
                start_k = 0 if is_full else max(0, pos_b - self.cfg.sliding_window_size + 1)
                valid = (j >= start_k) & (j <= pos_b)
                dist[0, b * bucket : (b + 1) * bucket] = (base + np.clip(pos_b - j, 0, rel_ext - 1)).astype(np.uint32)
                mask[b, 0, 0, valid] = 0.0
            else:
                dist[0, b * bucket : (b + 1) * bucket] = np.uint32(base)
        return dist, mask

    def _step_decode(
        self,
        cur_ids: list[int],
        prev1_ids: list[int],
        prev2_ids: list[int],
        pos_list: list[int],
        *,
        use_trace: bool,
        apply_softcap: bool = True,
        need_logits: bool = True,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Run one batched decode step; returns ``(h_out [B, D], logits [B, V_unpad] | None)``."""
        ttnn = _get_ttnn()
        b = len(cur_ids)
        self._update_step_inputs(cur_ids, prev1_ids, prev2_ids, pos_list)
        max_pos = max((p for p in pos_list if p >= 0), default=0)
        full_bucket = _choose_attn_bucket(max_pos + 1, self.max_seq, True, self.cfg.sliding_window_size)
        swa_bucket = _choose_attn_bucket(max_pos + 1, self.max_seq, False, self.cfg.sliding_window_size)

        if use_trace and self.enable_trace and not self._trace_failed and self.moe_mode != "active":
            key = (full_bucket, swa_bucket, bool(apply_softcap))
            capturing_tid: int | None = None
            try:
                df_np, mf_np = self._build_attn_buffers(pos_list, full_bucket, True)
                ds_np, ms_np = self._build_attn_buffers(pos_list, swa_bucket, False)
                if key not in self._traces:
                    if key not in self._warmed_trace_bufs:
                        # Step 0 for this bucket: run one eager traced-layout warmup pass
                        # to compile all binaries into program cache and produce this step's output.
                        df_dev = upload_u32(df_np, self.device)
                        mf_dev = upload_tensor(mf_np, self.device, ttnn.bfloat16)
                        ds_dev = upload_u32(ds_np, self.device)
                        ms_dev = upload_tensor(ms_np, self.device, ttnn.bfloat16)
                        h_out, logits_out = self._forward_decode_graph(
                            active_b=b,
                            pos_list=pos_list,
                            full_bucket=full_bucket,
                            swa_bucket=swa_bucket,
                            is_traced=True,
                            dist_full_dev=df_dev,
                            mask_full_dev=mf_dev,
                            dist_swa_dev=ds_dev,
                            mask_swa_dev=ms_dev,
                            apply_softcap=apply_softcap,
                        )
                        ttnn.synchronize_device(self.device)
                        h_np = download_f32(h_out)[0, 0, :b, :]
                        l_np = download_f32(logits_out)[0, 0, :b, :] if need_logits else None
                        ttnn.deallocate(h_out)
                        ttnn.deallocate(logits_out)
                        self._warmed_trace_bufs[key] = (df_dev, mf_dev, ds_dev, ms_dev)
                        return h_np, l_np

                    # Evict oldest trace if >= 4 traces are active to guarantee trace_region_size headroom
                    if len(self._traces) >= 4:
                        old_key = next(iter(self._traces))
                        old_tid, old_outs, _old_bufs = self._traces.pop(old_key)
                        with contextlib.suppress(Exception):
                            ttnn.release_trace(self.device, old_tid)
                        for ot in old_outs:
                            with contextlib.suppress(Exception):
                                ttnn.deallocate(ot)
                    df_dev, mf_dev, ds_dev, ms_dev = self._warmed_trace_bufs[key]
                    ttnn.copy_host_to_device_tensor(ttnn.Tensor(df_np, ttnn.uint32), df_dev)
                    ttnn.copy_host_to_device_tensor(ttnn.to_layout(ttnn.Tensor(mf_np, ttnn.bfloat16), ttnn.TILE_LAYOUT), mf_dev)
                    ttnn.copy_host_to_device_tensor(ttnn.Tensor(ds_np, ttnn.uint32), ds_dev)
                    ttnn.copy_host_to_device_tensor(ttnn.to_layout(ttnn.Tensor(ms_np, ttnn.bfloat16), ttnn.TILE_LAYOUT), ms_dev)
                    capturing_tid = ttnn.begin_trace_capture(self.device, cq_id=0)
                    h_out, logits_out = self._forward_decode_graph(
                        active_b=b,
                        pos_list=pos_list,
                        full_bucket=full_bucket,
                        swa_bucket=swa_bucket,
                        is_traced=True,
                        dist_full_dev=df_dev,
                        mask_full_dev=mf_dev,
                        dist_swa_dev=ds_dev,
                        mask_swa_dev=ms_dev,
                        apply_softcap=apply_softcap,
                    )
                    ttnn.end_trace_capture(self.device, capturing_tid, cq_id=0)
                    tid = capturing_tid
                    capturing_tid = None
                    self._traces[key] = (tid, (h_out, logits_out), (df_dev, mf_dev, ds_dev, ms_dev))
                else:
                    tid, (h_out, logits_out), (df_dev, mf_dev, ds_dev, ms_dev) = self._traces[key]
                    ttnn.copy_host_to_device_tensor(ttnn.Tensor(df_np, ttnn.uint32), df_dev)
                    ttnn.copy_host_to_device_tensor(ttnn.to_layout(ttnn.Tensor(mf_np, ttnn.bfloat16), ttnn.TILE_LAYOUT), mf_dev)
                    ttnn.copy_host_to_device_tensor(ttnn.Tensor(ds_np, ttnn.uint32), ds_dev)
                    ttnn.copy_host_to_device_tensor(ttnn.to_layout(ttnn.Tensor(ms_np, ttnn.bfloat16), ttnn.TILE_LAYOUT), ms_dev)
                ttnn.execute_trace(self.device, tid, cq_id=0, blocking=False)
                h_np = download_f32(h_out)[0, 0, :b, :]
                l_np = download_f32(logits_out)[0, 0, :b, :] if need_logits else None
                return h_np, l_np
            except Exception as exc:
                if capturing_tid is not None:
                    with contextlib.suppress(Exception):
                        ttnn.end_trace_capture(self.device, capturing_tid, cq_id=0)
                    with contextlib.suppress(Exception):
                        ttnn.release_trace(self.device, capturing_tid)
                self._trace_failed = True
                print(f"[ttnn_engine] Trace capture disabled, falling back to eager decode: {exc}", flush=True)

        h_out, logits_out = self._forward_decode_graph(
            active_b=b,
            pos_list=pos_list,
            full_bucket=full_bucket,
            swa_bucket=swa_bucket,
            is_traced=False,
            apply_softcap=apply_softcap,
        )
        ttnn.synchronize_device(self.device)
        h_np = download_f32(h_out)[0, 0, :b, :]
        l_np = download_f32(logits_out)[0, 0, :b, :] if need_logits else None
        ttnn.deallocate(h_out)
        ttnn.deallocate(logits_out)
        return h_np, l_np

    def generate_batch(
        self,
        prompts_or_ids: list[str] | list[list[int]],
        *,
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
        top_p: float = 0.95,
        stop: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Generate completions for a batch of prompts or token id lists.

        Returns a list of dicts with exact SPEC.md Section 4 keys:
        ``text, token_ids, prompt_tokens, completion_tokens, finish_reason,
        prefill_ms, decode_ms, tok_per_s``.
        """
        if self._closed:
            raise RuntimeError("BlackholeOSAIKernel1Engine is closed")
        if not prompts_or_ids:
            return []
        if len(prompts_or_ids) > self.max_batch:
            raise ValueError(f"Batch size {len(prompts_or_ids)} exceeds max_batch={self.max_batch}")

        b_size = len(prompts_or_ids)
        prompt_ids_list: list[list[int]] = []
        for item in prompts_or_ids:
            if isinstance(item, str):
                ids = list(self.tokenizer.encode(item, add_special_tokens=True).ids)
                if not ids:
                    ids = [self.cfg.pad_token_id]
                prompt_ids_list.append(ids)
            else:
                prompt_ids_list.append([int(x) for x in item])

        self._reset_states()
        rng = np.random.default_rng() if temperature > 0.0 else np.random.default_rng(0)
        eos_id = self.cfg.eos_token_id
        apply_softcap = self.copy_pointer is not None or temperature > 0.0
        stop_after_code = bool(stop and "__STOP_AFTER_CODE_BLOCK__" in stop)
        literal_stops = [s for s in (stop or []) if s != "__STOP_AFTER_CODE_BLOCK__"]

        # Prefill: feed each prompt token across active sequences (supports staggered lengths!)
        t_pf0 = time.perf_counter()
        max_prompt = max(len(ids) for ids in prompt_ids_list)
        if max_prompt > self.max_seq - 1:
            raise ValueError(f"Prompt length {max_prompt} exceeds max_seq-1={self.max_seq - 1}")

        last_h = np.zeros((b_size, self.cfg.hidden_size), dtype=np.float32)
        last_logits = np.zeros((b_size, self.cfg.unpadded_vocab_size), dtype=np.float32)
        for pos in range(max_prompt):
            cur_ids = [prompt_ids_list[b][pos] if pos < len(prompt_ids_list[b]) else self.cfg.pad_token_id for b in range(b_size)]
            prev1_ids = [prompt_ids_list[b][pos - 1] if (0 < pos < len(prompt_ids_list[b])) else 0 for b in range(b_size)]
            prev2_ids = [prompt_ids_list[b][pos - 2] if (1 < pos < len(prompt_ids_list[b])) else 0 for b in range(b_size)]
            pos_list = [pos if pos < len(prompt_ids_list[b]) else -1 for b in range(b_size)]
            need_logits = any(pos == len(prompt_ids_list[b]) - 1 for b in range(b_size))
            h_np, l_np = self._step_decode(
                cur_ids,
                prev1_ids,
                prev2_ids,
                pos_list,
                use_trace=self.enable_trace,
                apply_softcap=apply_softcap,
                need_logits=need_logits,
            )
            for b in range(b_size):
                if pos < len(prompt_ids_list[b]):
                    is_last_pf = pos == len(prompt_ids_list[b]) - 1
                    if self.copy_pointer is not None:
                        self.copy_pointer.step_slot(b, h_np[b], cur_ids[b], compute_scores=False)
                        if is_last_pf:
                            last_h[b] = h_np[b]
                            assert l_np is not None
                            last_logits[b] = l_np[b]
                    elif is_last_pf:
                        last_h[b] = h_np[b]
                        assert l_np is not None
                        last_logits[b] = l_np[b]
        prefill_ms = (time.perf_counter() - t_pf0) * 1000.0

        # Sample first completion token from each sequence's final prompt logits
        gen_ids: list[list[int]] = [[] for _ in range(b_size)]
        finished = [False] * b_size
        finish_reason = ["length"] * b_size
        cur_pos = [len(prompt_ids_list[b]) for b in range(b_size)]
        hist_ids: list[list[int]] = [list(p) for p in prompt_ids_list]

        def _pick_token(b: int, h_vec: np.ndarray, v_log: np.ndarray, update_cp: bool) -> int:
            if self.copy_pointer is not None:
                if update_cp:
                    p_sc, all_ids = self.copy_pointer.step_slot(b, h_vec, hist_ids[b][-1])
                else:
                    # Recompute final prompt pointer scores from already-filled history
                    t = int(self.copy_pointer.lengths[b]) - 1
                    h_n = _np_rms_norm(h_vec.reshape(1, -1), None, EPS_NORM)[0]
                    q_t = _np_rms_norm(h_n @ self.copy_pointer.q_proj.T, None, EPS_NORM)
                    off = float(np.dot(h_n, self.copy_pointer.copy_offset_w) + self.copy_pointer.copy_offset_b)
                    p_sc = (self.copy_pointer.k_hist[b, : t + 1] @ q_t) * self.copy_pointer.qk_scale + off + self.copy_pointer._log_prior_row(t)
                    all_ids = self.copy_pointer.token_hist[b, : t + 1]
                tok, _ = self.copy_pointer.combine_and_sample(
                    v_log, p_sc, all_ids, temperature=temperature, top_p=top_p, rng=rng
                )
                return tok
            return _sample_from_logits(v_log, temperature=temperature, top_p=top_p, rng=rng)

        if max_new_tokens > 0:
            for b in range(b_size):
                tok = _pick_token(b, last_h[b], last_logits[b], update_cp=False)
                gen_ids[b].append(tok)
                hist_ids[b].append(tok)
                if tok == eos_id:
                    finished[b] = True
                    finish_reason[b] = "stop"

        # Autoregressive batched decode
        t_dec0 = time.perf_counter()
        for _step in range(max(0, max_new_tokens - 1)):
            if all(finished):
                break
            if any(p >= self.max_seq - 1 for b, p in enumerate(cur_pos) if not finished[b]):
                for b in range(b_size):
                    if not finished[b] and cur_pos[b] >= self.max_seq - 1:
                        finished[b] = True
                        finish_reason[b] = "length"
                if all(finished):
                    break

            c_ids = [hist_ids[b][-1] for b in range(b_size)]
            p1_ids = [hist_ids[b][-2] if len(hist_ids[b]) >= 2 else 0 for b in range(b_size)]
            p2_ids = [hist_ids[b][-3] if len(hist_ids[b]) >= 3 else 0 for b in range(b_size)]
            h_np, l_np = self._step_decode(
                c_ids, p1_ids, p2_ids, cur_pos, use_trace=self.enable_trace, apply_softcap=apply_softcap, need_logits=True
            )
            assert l_np is not None
            for b in range(b_size):
                if finished[b]:
                    continue
                tok = _pick_token(b, h_np[b], l_np[b], update_cp=True)
                gen_ids[b].append(tok)
                hist_ids[b].append(tok)
                cur_pos[b] += 1
                if tok == eos_id:
                    finished[b] = True
                    finish_reason[b] = "stop"
                    continue
                if literal_stops or (stop_after_code and len(gen_ids[b]) % 8 == 0):
                    text_so_far = self.tokenizer.decode(gen_ids[b], skip_special_tokens=False)
                    if literal_stops and any(s in text_so_far for s in literal_stops):
                        finished[b] = True
                        finish_reason[b] = "stop"
                    elif stop_after_code and "```python" in text_so_far:
                        after_open = text_so_far.split("```python", 1)[1]
                        if "```" in after_open:
                            finished[b] = True
                            finish_reason[b] = "stop"

        decode_ms = (time.perf_counter() - t_dec0) * 1000.0
        total_gen = sum(len(g) for g in gen_ids)
        tok_per_s = (total_gen / max(1e-6, decode_ms / 1000.0)) if decode_ms > 0 else 0.0

        results: list[dict[str, Any]] = []
        for b in range(b_size):
            text = self.tokenizer.decode(gen_ids[b], skip_special_tokens=True)
            if literal_stops:
                for s in literal_stops:
                    if s in text:
                        text = text.split(s, 1)[0]
            results.append(
                {
                    "text": text,
                    "token_ids": gen_ids[b],
                    "prompt_tokens": len(prompt_ids_list[b]),
                    "completion_tokens": len(gen_ids[b]),
                    "finish_reason": finish_reason[b],
                    "prefill_ms": prefill_ms,
                    "decode_ms": decode_ms,
                    "tok_per_s": tok_per_s,
                }
            )
        return results

    def _release_traces(self) -> None:
        if self._closed:
            return
        ttnn = _get_ttnn()
        for tid, _outs, _bufs in self._traces.values():
            with contextlib.suppress(Exception):
                ttnn.release_trace(self.device, tid)
        self._traces.clear()
        self._warmed_trace_bufs.clear()
        self._trace_failed = False

    def reload(self, new_model_dir: str | Path, new_cache_dir: str | Path | None = None) -> None:
        """Hot-reload a new checkpoint/cache on the already-open Blackhole device."""
        if self._closed:
            raise RuntimeError("Cannot reload a closed BlackholeOSAIKernel1Engine")
        self._release_traces()
        self.layers = []
        self.lm_chunks = []
        self.slots = []
        self.copy_pointer = None
        cache_p = Path(new_cache_dir) if new_cache_dir is not None else self.cache_dir
        self._load_model(Path(new_model_dir), cache_p)

    def close(self) -> None:
        """Release traces and close the Tenstorrent Blackhole device cleanly."""
        if self._closed:
            return
        self._release_traces()
        ttnn = _get_ttnn()
        try:
            ttnn.close_device(self.device)
        finally:
            self._closed = True


# ---------------------------------------------------------------------------
# Verification & Benchmarking CLI
# ---------------------------------------------------------------------------

def _load_ref_numpy(model_dir: Path) -> Any | None:
    """Import sibling ``ref_numpy.OSAIKernel1NumpyRef`` if present."""
    try:
        from experiments.osai_kernel1.blackhole.ref_numpy import (  # type: ignore[import-not-found]
            OSAIKernel1Loader,
            OSAIKernel1NumpyRef,
        )

        return OSAIKernel1NumpyRef(OSAIKernel1Loader(model_dir), cache_weights=False)
    except Exception as exc:
        print(f"[verify-full] Failed loading ref_numpy: {exc}", flush=True)
        return None


def _verify_layer0_cli(model_dir: Path, weight_dtype: str) -> None:
    print(f"[verify-layer0] Checking Layer 0 PCC (dtype={weight_dtype})...", flush=True)
    cfg = OSAIKernel1Config.from_model_dir(model_dir)
    weights = OSAIKernel1Weights(model_dir)
    ids = [100, 200, 300, 400]
    try:
        # Build Layer 0 reference in NumPy FP32 matching SPEC.md
        emb = weights.get_f32("model.llm.embed.weight")[ids]
        emb_nw = weights.get_f32("model.llm.embed_norm.weight")
        x0_seq = _np_rms_norm(emb, emb_nw, cfg.rms_norm_eps)

        p = "model.llm.layers.0."
        a = p + "attn."
        m = p + "mlp."
        attn_nw = weights.get_f32(p + "attn_norm.weight")
        mlp_nw = weights.get_f32(p + "mlp_norm.weight")
        mlp_q = weights.get_f32("model.llm.attn_res.mlp_queries.0").reshape(1, cfg.hidden_size)
        wq = weights.get_f32(a + "wq_du.weight")
        wk = weights.get_f32(a + "wk_dv.weight")
        wv = weights.get_f32(a + "wv_dv.weight")
        wg = weights.get_f32(a + "gate_attn.weight")
        wo = weights.get_f32(a + "wo_ud.weight")
        wr = weights.get_f32(a + "wr_du.weight")
        ws = weights.get_f32(a + "attn_sink_proj.weight")
        q_sc = weights.get_f32(a + "q_l2_clip.scale")
        r_sc = weights.get_f32(a + "rel_l2_clip.scale")
        rlp = weights.get_f32(a + "rel_logits_proj.proj")
        k_sw = weights.get_f32(a + "k_sconv.weight")[:, 0, :]
        v_sw = weights.get_f32(a + "v_sconv.weight")[:, 0, :]
        a_sw = weights.get_f32(p + "attn_sconv.weight")[:, 0, :]
        m_sw = weights.get_f32(p + "mlp_sconv.weight")[:, 0, :]
        gate_w = weights.get_f32(m + "gate.weight")
        gate_b = weights.get_f32(m + "gate.bias")
        w13 = weights.get_f32(m + "experts.w13_weight")
        w2 = weights.get_f32(m + "experts.w2_weight")
        hub_gu = weights.get_f32("shared_hubs.0.gate_up.weight")
        hub_dn = weights.get_f32("shared_hubs.0.down.weight")
        eng_bi = weights.get_f32("engrams.0.tab_bi.weight")
        eng_tri = weights.get_f32("engrams.0.tab_tri.weight")
        eng_sk = weights.get_f32("engrams.0.tab_skip.weight")
        eng_proj = weights.get_f32("engrams.0.proj.weight")
        eng_gw = weights.get_f32("engrams.0.gate_proj.weight")
        eng_gb = weights.get_f32("engrams.0.gate_proj.bias")
        eng_rs = weights.get_f32("engrams.0.res_scale")
        ple_emb = weights.get_f32("ples.0.emb.weight")
        ple_proj = weights.get_f32("ples.0.proj.weight")
        ax0 = float(weights.get_f32("alpha_x0")[0])

        s_len = len(ids)
        def _conv_static(x: np.ndarray, w: np.ndarray) -> np.ndarray:
            y = x * (1.0 + w[None, :, 3])
            for lag, col in ((1, 2), (2, 1), (3, 0)):
                if s_len > lag:
                    y[lag:] += x[:-lag] * w[None, :, col]
            return y * INV_SQRT_5

        xn = _np_rms_norm(x0_seq, attn_nw, cfg.rms_norm_eps)
        q = _np_l2_clip((xn @ wq.T).reshape(s_len, 24, 128), q_sc[None], cfg.qk_l2_clip_threshold)
        k = _np_l2_clip(_conv_static(xn @ wk.T, k_sw).reshape(s_len, 8, 128), None, cfg.qk_l2_clip_threshold)
        v = _np_rms_norm(_conv_static(xn @ wv.T, v_sw).reshape(s_len, 8, 128), None, cfg.rms_norm_eps)
        r = _np_l2_clip((xn @ wr.T).reshape(s_len, 24, 16), r_sc[None], cfg.rel_l2_clip_threshold)
        rl = r @ rlp
        sink = xn @ ws.T
        k_rep = np.repeat(k, 3, axis=1)
        v_rep = np.repeat(v, 3, axis=1)
        ctx = np.zeros((s_len, 24, 128), dtype=np.float32)
        for t in range(s_len):
            d = np.clip(t - np.arange(t + 1), 0, cfg.rel_extent - 1)
            sc = np.einsum("hd,shd->hs", q[t], k_rep[: t + 1]) * cfg.attn_scale + rl[t][:, d]
            lse = _np_logsumexp(sc, axis=-1, keepdims=True)
            pr = _np_softmax(sc, axis=-1)
            ctx[t] = (pr[:, :, None] * v_rep[: t + 1].transpose(1, 0, 2)).sum(axis=1) * _np_sigmoid(lse - sink[t][:, None])
        gated = ctx.reshape(s_len, 3072) * _np_sigmoid(xn @ wg.T)
        ao = _conv_static(gated @ wo.T, a_sw)

        # Block boundary 0: residual = attn_out, nb_for_mlp = [rms_norm(x0)]
        nb0 = _np_rms_norm(x0_seq, None, cfg.rms_norm_eps)
        res_n = _np_rms_norm(ao, None, cfg.rms_norm_eps)
        sc0 = np.sum(nb0 * mlp_q, axis=-1, keepdims=True) * (cfg.hidden_size**-0.5)
        sc1 = np.sum(res_n * mlp_q, axis=-1, keepdims=True) * (cfg.hidden_size**-0.5)
        ws_m = _np_softmax(np.concatenate([sc0, sc1], axis=-1), axis=-1)
        mlp_in = ws_m[:, :1] * nb0 + ws_m[:, 1:] * res_n
        mn = _np_rms_norm(mlp_in, mlp_nw, cfg.rms_norm_eps)
        mo = np.zeros_like(mn)
        for t in range(s_len):
            scores = _np_sigmoid(mn[t] @ gate_w.T)
            tidx = np.argsort(-(scores + gate_b), kind="stable")[:8]
            mw = scores[tidx]
            mw = (mw / (mw.sum() + 1e-20)) * cfg.route_scale
            for ei, ew in zip(tidx, mw, strict=True):
                g_e = mn[t] @ w13[ei, 0::2, :].T
                u_e = mn[t] @ w13[ei, 1::2, :].T
                act = (4.0 * np.tanh(g_e / 4.0) * _np_sigmoid(g_e)) * (25.0 * np.tanh(u_e / 25.0))
                mo[t] += ew * (act @ w2[ei].T)
        hgu = mn @ hub_gu.T
        mo += (_np_silu(hgu[:, :384]) * hgu[:, 384:]) @ hub_dn.T
        mlp_out = _conv_static(mo, m_sw)
        ref_h = ao + mlp_out
        ids_a = np.array(ids, dtype=np.int64)
        p1_a = np.array([0, *ids[:-1]], dtype=np.int64)
        p2_a = np.array([0, 0, *ids[:-2]], dtype=np.int64)
        hb, ht, hs = _engram_hashes(ids_a, p1_a, p2_a, cfg.engram_buckets)
        ecat = np.concatenate([eng_bi[hb], eng_tri[ht], eng_sk[hs]], axis=-1)
        ref_h = ref_h + (_np_sigmoid(ref_h @ eng_gw.T + eng_gb[None]) * (ecat @ eng_proj.T)) * eng_rs[None]
        ref_h = ref_h + ple_emb[ids_a & (cfg.ple_buckets - 1)] @ ple_proj.T
        ref_h = ref_h + ax0 * x0_seq
    finally:
        weights.close()

    # Run Layer 0 on Blackhole in eager active-expert mode
    ttnn = _get_ttnn()
    engine = BlackholeOSAIKernel1Engine(
        model_dir, cache_dir=None, max_seq=64, max_batch=1,
        weight_dtype=weight_dtype, enable_copy_pointer=False, enable_trace=False, moe_mode="active",
    )
    try:
        engine._reset_states()
        bh_out = []
        for pos, tid in enumerate(ids):
            p1 = ids[pos - 1] if pos > 0 else 0
            p2 = ids[pos - 2] if pos > 1 else 0
            engine._update_step_inputs([tid], [p1], [p2], [pos])
            x0 = ttnn.reshape(ttnn.embedding(engine.tok_dev, engine.embed_w, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16), (1, 1, TILE_SIZE, cfg.hidden_size))
            h_l0, _nb = engine.layers[0].decode_step(
                x0, [], None,
                slot_state=engine.slots[0], x0_emb=x0, h_pass0=None,
                alpha_x0_t=engine.alpha_x0_t[0], alpha_backout_t=None,
                router_bias_t=None, router_bias_np=None,
                ple_idx_dev=engine.ple_idx_dev,
                engram_hashes_dev=(engine.h_bi_dev, engine.h_tri_dev, engine.h_skip_dev),
                active_b=1, pos_list=[pos], tau_t=None, attn_bucket=64, is_traced=False,
                mix_fn=engine._mix,
            )
            ttnn.synchronize_device(engine.device)
            bh_out.append(download_f32(h_l0)[0, 0, 0, :])
            ttnn.deallocate(h_l0)
            ttnn.deallocate(x0)
        bh_arr = np.stack(bh_out, axis=0)
        pcc = _pcc(ref_h, bh_arr)
        max_abs = float(np.max(np.abs(ref_h - bh_arr)))
        print(f"[verify-layer0] Layer 0 PCC = {pcc:.6f} | max_abs = {max_abs:.6f}", flush=True)
    finally:
        engine.close()


def _verify_full_cli(model_dir: Path, cache_dir: str | None, weight_dtype: str, max_seq: int) -> None:
    ref = _load_ref_numpy(model_dir)
    if ref is None:
        print("[verify-full] Could not import experiments.osai_kernel1.blackhole.ref_numpy.OSAIKernel1NumpyRef; skipping.", flush=True)
        return
    ids = [100, 200, 300, 400]
    ref_logits, ref_state, _ref_dbg = ref.forward_prefill(ids, return_debug=False)
    ref_last = np.asarray(ref_logits, dtype=np.float32).reshape(-1)
    ref_tok = int(ref.sample_next_token(ref_last, ref_state, ids, temperature=0.0))

    engine = BlackholeOSAIKernel1Engine(
        model_dir, cache_dir=cache_dir, max_seq=max_seq, max_batch=1,
        weight_dtype=weight_dtype, enable_copy_pointer=True, enable_trace=False, moe_mode="batched",
    )
    try:
        engine._reset_states()
        h_last = None
        v_last = None
        p_sc = None
        all_ids = None
        for pos, tid in enumerate(ids):
            p1 = ids[pos - 1] if pos > 0 else 0
            p2 = ids[pos - 2] if pos > 1 else 0
            h_np, l_np = engine._step_decode([tid], [p1], [p2], [pos], use_trace=False, apply_softcap=True)
            h_last = h_np[0]
            v_last = l_np[0]
            if engine.copy_pointer is not None:
                p_sc, all_ids = engine.copy_pointer.step_slot(0, h_last, tid)
        assert v_last is not None
        bh_last = v_last[: ref_last.shape[0]]
        pcc = _pcc(ref_last, bh_last)
        top1_raw_ref = int(np.argmax(ref_last))
        top1_raw_bh = int(np.argmax(bh_last))
        if engine.copy_pointer is not None and p_sc is not None and all_ids is not None:
            top1_bh, _bh_logp = engine.copy_pointer.combine_and_sample(
                v_last, p_sc, all_ids, temperature=0.0, top_p=1.0, rng=np.random.default_rng(0)
            )
        else:
            top1_bh = top1_raw_bh
        print(
            f"[verify-full] Final vocab logits PCC = {pcc:.6f} | max_abs = {float(np.max(np.abs(ref_last - bh_last))):.6f} "
            f"| raw_top1 ref={top1_raw_ref} bh={top1_raw_bh} | copy_ptr_top1 ref={ref_tok} bh={top1_bh} match={ref_tok == top1_bh}",
            flush=True,
        )
    finally:
        engine.close()


def _bench_cli(
    model_dir: Path,
    cache_dir: str | None,
    weight_dtype: str,
    max_seq: int,
    batch_sizes: list[int],
    max_tokens: int,
    enable_trace: bool,
    enable_copy_pointer: bool,
    moe_mode: str,
) -> None:
    max_b = max(batch_sizes)
    engine = BlackholeOSAIKernel1Engine(
        model_dir, cache_dir=cache_dir, max_seq=max_seq, max_batch=max_b,
        weight_dtype=weight_dtype, enable_copy_pointer=enable_copy_pointer,
        enable_trace=enable_trace, moe_mode=moe_mode,
    )
    try:
        for b in batch_sizes:
            prompts = [[100 + ((i + b_i) % 500) for i in range(16)] for b_i in range(b)]
            res = engine.generate_batch(prompts, max_new_tokens=max_tokens, temperature=0.0)
            r0 = res[0]
            print(
                f"[bench B={b:2d}] prefill={r0['prefill_ms']:.1f}ms | decode={r0['decode_ms']:.1f}ms "
                f"| total_tok={b * max_tokens} | agg={r0['tok_per_s']:.1f} tok/s",
                flush=True,
            )
    finally:
        engine.close()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Tenstorrent Blackhole P150a engine for OSAI-Kernel-1")
    ap.add_argument("--model-dir", default="/home/user/models/osai-kernel1-grpo-v2")
    ap.add_argument("--cache-dir", default="/home/user/models/osai-kernel1-p150a-cache")
    ap.add_argument("--weight-dtype", choices=("bfp8", "bfp4"), default="bfp8")
    ap.add_argument("--max-seq", type=int, default=4096)
    ap.add_argument("--max-batch", type=int, default=8)
    ap.add_argument("--moe-mode", choices=("auto", "batched", "active", "sparse"), default="auto")
    ap.add_argument("--no-trace", action="store_true")
    ap.add_argument("--no-copy-pointer", action="store_true")
    ap.add_argument("--verify-layer0", action="store_true")
    ap.add_argument("--verify-full", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--batch-size", default="1,8", help="Comma-separated batch sizes for --bench")
    ap.add_argument("--prompt", default="Write a fused Triton kernel for RMSNorm in PyTorch.")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    args = ap.parse_args(argv)

    model_dir = Path(args.model_dir)
    if args.verify_layer0:
        _verify_layer0_cli(model_dir, args.weight_dtype)
        return
    if args.verify_full:
        _verify_full_cli(model_dir, args.cache_dir, args.weight_dtype, args.max_seq)
        return
    if args.bench:
        b_list = [int(x.strip()) for x in str(args.batch_size).split(",") if x.strip()]
        _bench_cli(
            model_dir, args.cache_dir, args.weight_dtype, args.max_seq, b_list,
            args.max_tokens, not args.no_trace, not args.no_copy_pointer, args.moe_mode,
        )
        return

    engine = BlackholeOSAIKernel1Engine(
        model_dir,
        cache_dir=args.cache_dir,
        max_seq=args.max_seq,
        max_batch=args.max_batch,
        weight_dtype=args.weight_dtype,
        enable_copy_pointer=not args.no_copy_pointer,
        enable_trace=not args.no_trace,
        moe_mode=args.moe_mode,
    )
    try:
        out = engine.generate_batch(
            [args.prompt],
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )[0]
        print(out["text"], flush=True)
        print(
            f"\n[timing] prompt={out['prompt_tokens']} tok | gen={out['completion_tokens']} tok "
            f"| prefill={out['prefill_ms']:.1f}ms | decode={out['decode_ms']:.1f}ms "
            f"| {out['tok_per_s']:.1f} tok/s",
            flush=True,
        )
    finally:
        engine.close()


if __name__ == "__main__":
    sys.exit(main())  # type: ignore[arg-type]
