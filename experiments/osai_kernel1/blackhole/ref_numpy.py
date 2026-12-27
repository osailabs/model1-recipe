"""Pure-NumPy FP32 reference implementation for OSAI-Kernel-1 (Inkling-2-3.76B-Grafted).

Zero `torch` or `ttnn` imports — uses only Python stdlib and NumPy (with a pure-NumPy
uint16->float32 BF16 bit-shift converter so checkpoints load without `ml_dtypes`).

Provides:
- `MmapSafetensors`: lazy memory-mapped safetensors reader.
- `OSAIKernel1Loader`: loader for `config.json`, `graft_config.json`,
  `model.safetensors`, and `osai_graft.safetensors`.
- `NumpyCacheState`: incremental KV + 4-tap conv + copy-pointer cache state across all
  `L_eff` effective layer visits (48 slots for the 24L / 3-pass-core model).
- `OSAIKernel1NumpyRef`: exact FP32 reference supporting `forward_prefill`,
  `forward_decode_step`, `forward_single_layer`, `compute_token_probs`, and
  `sample_next_token` (including `UnifiedCopyPointerHead` probability fusion).
"""

from __future__ import annotations

import json
import math
import mmap
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Safetensors helpers (zero torch / ml_dtypes required)
# ---------------------------------------------------------------------------

_SAFETENSORS_DTYPE_MAP: dict[str, np.dtype[Any]] = {
    "BOOL": np.dtype(np.bool_),
    "U8": np.dtype(np.uint8),
    "I8": np.dtype(np.int8),
    "U16": np.dtype(np.uint16),
    "I16": np.dtype(np.int16),
    "BF16": np.dtype(np.uint16),  # raw IEEE bits; converted via << 16
    "F16": np.dtype(np.float16),
    "I32": np.dtype(np.int32),
    "U32": np.dtype(np.uint32),
    "F32": np.dtype(np.float32),
    "I64": np.dtype(np.int64),
    "U64": np.dtype(np.uint64),
    "F64": np.dtype(np.float64),
}


def bf16_to_f32(raw: np.ndarray) -> np.ndarray:
    """Convert raw BF16 bits stored as uint16 to IEEE-754 float32."""
    u16 = raw if raw.dtype == np.uint16 else raw.view(np.uint16)
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


class MmapSafetensors:
    """Lazy read-only memory-mapped reader for `.safetensors` files."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._fh = self.path.open("rb")
        header_len_bytes = self._fh.read(8)
        if len(header_len_bytes) != 8:
            self._fh.close()
            raise ValueError(f"Invalid safetensors file (too short): {self.path}")
        (header_len,) = struct.unpack("<Q", header_len_bytes)
        header_raw = self._fh.read(header_len)
        if len(header_raw) != header_len:
            self._fh.close()
            raise ValueError(f"Truncated safetensors header: {self.path}")
        header = json.loads(header_raw.decode("utf-8"))
        self._data_base = 8 + header_len
        self._meta: dict[str, dict[str, Any]] = {
            k: v for k, v in header.items() if k != "__metadata__"
        }
        self._mm: mmap.mmap | None = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)

    def has(self, key: str) -> bool:
        return key in self._meta

    def keys(self) -> list[str]:
        return list(self._meta.keys())

    def meta(self, key: str) -> dict[str, Any]:
        return self._meta[key]

    def get_raw(self, key: str) -> np.ndarray:
        """Return a NumPy view into the mmap buffer (BF16 returned as uint16)."""
        if self._mm is None:
            raise RuntimeError(f"Safetensors reader already closed: {self.path}")
        info = self._meta[key]
        dtype_name = str(info["dtype"])
        if dtype_name not in _SAFETENSORS_DTYPE_MAP:
            raise ValueError(f"Unsupported safetensors dtype {dtype_name!r} for key {key!r}")
        np_dtype = _SAFETENSORS_DTYPE_MAP[dtype_name]
        shape = tuple(int(d) for d in info["shape"])
        start_rel, end_rel = (int(x) for x in info["data_offsets"])
        count = 1
        for d in shape:
            count *= d
        expected_bytes = count * np_dtype.itemsize
        if end_rel - start_rel != expected_bytes:
            raise ValueError(
                f"Byte-size mismatch for {key!r}: header has {end_rel - start_rel}, "
                f"expected {expected_bytes} for {shape} {dtype_name}"
            )
        offset = self._data_base + start_rel
        return np.frombuffer(self._mm, dtype=np_dtype, count=count, offset=offset).reshape(shape)

    def get_f32(self, key: str) -> np.ndarray:
        """Return a standalone float32 NumPy copy for tensor `key`."""
        info = self._meta[key]
        dtype_name = str(info["dtype"])
        raw = self.get_raw(key)
        if dtype_name == "BF16":
            return bf16_to_f32(raw)
        if dtype_name == "F32":
            return np.array(raw, dtype=np.float32, copy=True)
        return raw.astype(np.float32, copy=True)

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> MmapSafetensors:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Config & Loader
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelDims:
    """All architectural & graft dimensions read from config.json + graft_config.json."""

    hidden_size: int
    num_hidden_layers: int
    core_start: int
    core_end: int
    num_passes: int
    n_layers_per_attn_res_block: int
    layer_types: tuple[str, ...]
    sliding_window_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    qk_l2_clip_threshold: float
    rel_l2_clip_threshold: float
    d_rel: int
    rel_extent: int
    log_scaling_alpha: float
    log_scaling_n_floor: float
    conv_kernel_size: int
    rms_norm_eps: float
    n_routed_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    route_scale: float
    mlp_gate_softcap: float
    mlp_up_softcap: float
    vocab_size: int
    unpadded_vocab_size: int
    final_logit_softcapping: float
    eos_token_id: int
    # Graft config
    enable_shared_hub: bool
    d_hub: int
    enable_engrams: bool
    engram_sites: tuple[int, ...]
    engram_buckets: int
    engram_d_head: int
    enable_ple: bool
    ple_buckets: int
    d_ple: int
    enable_loop_moe_bias: bool
    enable_x0_backout: bool
    enable_copy_pointer: bool
    d_ptr: int

    @property
    def n_core(self) -> int:
        return self.core_end - self.core_start

    @property
    def n_eff_layers(self) -> int:
        return self.num_hidden_layers + max(0, self.num_passes - 1) * self.n_core

    @property
    def d_kv(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def d_q(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def engram_sites_map(self) -> dict[int, int]:
        if not self.enable_engrams:
            return {}
        return {layer_i: idx for idx, layer_i in enumerate(self.engram_sites)}

    def is_full(self, li: int) -> bool:
        return self.layer_types[li] != "hybrid_sliding"

    def is_block_boundary(self, li: int) -> bool:
        return (li % self.n_layers_per_attn_res_block) == 0

    def is_core(self, li: int) -> bool:
        return self.core_start <= li < self.core_end

    def cache_slot(self, li: int, pass_idx: int) -> int:
        if pass_idx == 0 or not self.is_core(li):
            return li
        return self.num_hidden_layers + (pass_idx - 1) * self.n_core + (li - self.core_start)


def _infer_dims(
    cfg: dict[str, Any],
    gcfg: dict[str, Any],
    model_st: MmapSafetensors,
    graft_st: MmapSafetensors | None,
) -> ModelDims:
    hidden_size = int(cfg["hidden_size"])
    num_hidden_layers = int(cfg["num_hidden_layers"])
    core_start = int(cfg.get("loop_layer_index_start", cfg.get("core_start", 6)))
    core_end = int(cfg.get("loop_layer_index_end", cfg.get("core_end", 18)))
    num_passes = int(cfg.get("loop_num_passes", cfg.get("num_passes", 3)))
    n_blk = int(cfg.get("n_layers_per_attn_res_block", 6))

    raw_layer_types = cfg.get("layer_types")
    if raw_layer_types is not None:
        layer_types = tuple(str(x) for x in raw_layer_types)
    else:
        layer_types = tuple(
            "hybrid" if ((i + 1) % n_blk == 0) else "hybrid_sliding"
            for i in range(num_hidden_layers)
        )

    num_attention_heads = int(cfg["num_attention_heads"])
    num_key_value_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg.get("head_dim", hidden_size // num_attention_heads))

    # Infer d_rel and rel_extent from layer 0 if available
    rel_proj_key = "model.llm.layers.0.attn.rel_logits_proj.proj"
    if model_st.has(rel_proj_key):
        r_shape = model_st.meta(rel_proj_key)["shape"]
        d_rel_default, rel_extent_default = int(r_shape[0]), int(r_shape[1])
    else:
        d_rel_default, rel_extent_default = 16, 1024

    vocab_size = int(cfg["vocab_size"])
    unpadded_vocab_size = int(cfg.get("unpadded_vocab_size", vocab_size))

    has_graft = graft_st is not None
    enable_shared_hub = bool(gcfg.get("enable_shared_hub", False)) and has_graft
    enable_engrams = bool(gcfg.get("enable_engrams", False)) and has_graft
    enable_ple = bool(gcfg.get("enable_ple", False)) and has_graft
    enable_loop_moe_bias = bool(gcfg.get("enable_loop_moe_bias", False)) and has_graft
    enable_x0_backout = bool(gcfg.get("enable_x0_backout", False)) and has_graft
    enable_copy_pointer = bool(gcfg.get("enable_copy_pointer", False)) and has_graft

    return ModelDims(
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        core_start=core_start,
        core_end=core_end,
        num_passes=num_passes,
        n_layers_per_attn_res_block=n_blk,
        layer_types=layer_types,
        sliding_window_size=int(cfg.get("sliding_window", cfg.get("sliding_window_size", 1024))),
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        qk_l2_clip_threshold=float(cfg.get("qk_l2_clip_threshold", 16.0 * math.sqrt(2.0))),
        rel_l2_clip_threshold=float(cfg.get("rel_l2_clip_threshold", 8.0)),
        d_rel=int(cfg.get("d_rel", d_rel_default)),
        rel_extent=int(cfg.get("rel_extent", rel_extent_default)),
        log_scaling_alpha=float(cfg.get("log_scaling_alpha", 0.1)),
        log_scaling_n_floor=float(cfg.get("log_scaling_n_floor", 8192.0)),
        conv_kernel_size=int(cfg.get("conv_kernel_size", 4)),
        rms_norm_eps=float(cfg.get("rms_norm_eps", 1e-6)),
        n_routed_experts=int(cfg["n_routed_experts"]),
        num_experts_per_tok=int(cfg["num_experts_per_tok"]),
        moe_intermediate_size=int(cfg["moe_intermediate_size"]),
        route_scale=float(cfg.get("route_scale", cfg.get("routed_scaling_factor", 8.0))),
        mlp_gate_softcap=float(cfg.get("mlp_gate_softcap", 4.0)),
        mlp_up_softcap=float(cfg.get("mlp_up_softcap", 25.0)),
        vocab_size=vocab_size,
        unpadded_vocab_size=unpadded_vocab_size,
        final_logit_softcapping=float(cfg.get("final_logit_softcapping", 30.0)),
        eos_token_id=int(cfg.get("eos_token_id", 199999)),
        enable_shared_hub=enable_shared_hub,
        d_hub=int(gcfg.get("d_hub", 384)),
        enable_engrams=enable_engrams,
        engram_sites=tuple(int(x) for x in gcfg.get("engram_sites", (0, 6, 18))),
        engram_buckets=int(gcfg.get("engram_buckets", 65536)),
        engram_d_head=int(gcfg.get("engram_d_head", 32)),
        enable_ple=enable_ple,
        ple_buckets=int(gcfg.get("ple_buckets", 16384)),
        d_ple=int(gcfg.get("d_ple", 64)),
        enable_loop_moe_bias=enable_loop_moe_bias,
        enable_x0_backout=enable_x0_backout,
        enable_copy_pointer=enable_copy_pointer,
        d_ptr=int(gcfg.get("d_ptr", 128)),
    )


class OSAIKernel1Loader:
    """Lazy mmap loader for `config.json`, `graft_config.json`, and both safetensors files."""

    def __init__(self, model_dir: str | Path) -> None:
        self.model_dir = Path(model_dir)
        cfg_path = self.model_dir / "config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(f"Missing config.json in {self.model_dir}")
        self.config: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))

        graft_cfg_path = self.model_dir / "graft_config.json"
        self.graft_config: dict[str, Any] = (
            json.loads(graft_cfg_path.read_text(encoding="utf-8"))
            if graft_cfg_path.exists()
            else {}
        )

        self.model_st = MmapSafetensors(self.model_dir / "model.safetensors")
        graft_st_path = self.model_dir / "osai_graft.safetensors"
        self.graft_st: MmapSafetensors | None = (
            MmapSafetensors(graft_st_path) if graft_st_path.exists() else None
        )
        self.dims: ModelDims = _infer_dims(
            self.config, self.graft_config, self.model_st, self.graft_st
        )

    def has(self, key: str) -> bool:
        if self.model_st.has(key):
            return True
        return self.graft_st is not None and self.graft_st.has(key)

    def get_f32(self, key: str) -> np.ndarray:
        if self.model_st.has(key):
            return self.model_st.get_f32(key)
        if self.graft_st is not None and self.graft_st.has(key):
            return self.graft_st.get_f32(key)
        raise KeyError(f"Tensor key not found in model or graft safetensors: {key!r}")

    def keys(self) -> list[str]:
        all_keys = self.model_st.keys()
        if self.graft_st is not None:
            all_keys.extend(self.graft_st.keys())
        return all_keys

    def close(self) -> None:
        self.model_st.close()
        if self.graft_st is not None:
            self.graft_st.close()

    def __enter__(self) -> OSAIKernel1Loader:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Pure-NumPy mathematical primitives
# ---------------------------------------------------------------------------


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -88.0, 88.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _silu(x: np.ndarray) -> np.ndarray:
    return x * _sigmoid(x)


def _softplus(x: float) -> float:
    if x > 20.0:
        return x
    if x < -20.0:
        return math.exp(x)
    return math.log1p(math.exp(x))


def _logsumexp(x: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    out = m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))
    return out if keepdims else np.squeeze(out, axis=axis)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def rms_norm(
    x: np.ndarray,
    weight: np.ndarray | None = None,
    eps: float = 1e-6,
) -> np.ndarray:
    """RMSNorm in FP32 (unweighted when `weight is None`)."""
    xf = x.astype(np.float32, copy=False)
    inv_rms = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + eps)
    y = xf * inv_rms
    return y * weight if weight is not None else y


def l2_clip(
    x: np.ndarray,
    scale: np.ndarray | None,
    threshold: float,
) -> np.ndarray:
    """Optional elementwise scale followed by L2-norm clamping to `threshold`."""
    xf = x.astype(np.float32, copy=False)
    if scale is not None:
        xf = xf * scale
    nrm = np.sqrt(np.sum(xf * xf, axis=-1, keepdims=True))
    return xf * (threshold / np.maximum(nrm, threshold))


def block_attn_res(
    normed_blocks: np.ndarray,
    partial: np.ndarray,
    query: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """BlockAttentionResidual / MessageAttentionResidual.

    Args:
        normed_blocks: `[T, S, D]` float32 (S may be 0).
        partial: `[T, D]` float32.
        query: `[Q, D]` or `[D]` float32.
    Returns:
        `[T, Q, D]` float32.
    """
    q = query[None, :] if query.ndim == 1 else query
    d_model = partial.shape[-1]
    p_norm = rms_norm(partial, None, eps)[:, None, :]  # [T, 1, D]
    k = np.concatenate([normed_blocks, p_norm], axis=1)  # [T, S+1, D]
    scores = np.einsum("tsd,qd->tqs", k, q) / math.sqrt(float(d_model))
    w = _softmax(scores, axis=-1)
    return np.einsum("tqs,tsd->tqd", w, k).astype(np.float32)


def compute_engram_hashes(
    token_ids: np.ndarray,
    prev2_ids: list[int] | tuple[int, ...],
    n_buckets: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Bigram, Trigram, and Skip-Bigram (0,2) hashes matching `modeling_osai_inkling2_graft.py`."""
    t_len = int(token_ids.shape[0])
    pad_prefix = ([0, 0] + [int(x) for x in prev2_ids])[-2:]
    full = np.concatenate(
        [np.asarray(pad_prefix, dtype=np.int64), token_ids.astype(np.int64, copy=False)],
        axis=0,
    )
    x0 = full[2 : 2 + t_len]
    x1 = full[1 : 1 + t_len]
    x2 = full[0:t_len]
    mask = np.int64(n_buckets - 1)
    h_bi = ((x0 * np.int64(1000003)) ^ (x1 * np.int64(9176) + np.int64(17))) & mask
    h_tri = (
        (x0 * np.int64(1000003))
        ^ (x1 * np.int64(9176))
        ^ (x2 * np.int64(1315423911) + np.int64(31))
    ) & mask
    h_skip = ((x0 * np.int64(2654435761)) ^ (x2 * np.int64(2246822519) + np.int64(53))) & mask
    return h_bi, h_tri, h_skip


def static_short_conv(
    x: np.ndarray,
    weight: np.ndarray,
    hist: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal depthwise static short conv + residual / sqrt(K+1).

    Args:
        x: `[T, C]` float32.
        weight: `[C, 1, K]` float32 (index `K-1` = lag 0, index `0` = lag `K-1`).
        hist: `[K-1, C]` float32 holding `[x[t-(K-1)], ..., x[t-1]]`.
    Returns:
        `(y [T, C], new_hist [K-1, C])`.
    """
    t_len = int(x.shape[0])
    k = int(weight.shape[-1])
    xp = np.concatenate([hist, x], axis=0)  # [K-1+T, C]
    y = x.astype(np.float32, copy=True)
    for lag in range(k):
        start = (k - 1) - lag
        y = y + xp[start : start + t_len] * weight[:, 0, k - 1 - lag]
    y = y / math.sqrt(float(k + 1))
    new_hist = xp[-(k - 1) :].copy() if k > 1 else hist.copy()
    return y.astype(np.float32), new_hist.astype(np.float32)


def dyn_short_conv(
    x: np.ndarray,
    dyn_in: np.ndarray,
    static_w: np.ndarray,
    weight_proj: np.ndarray,
    num_heads: int,
    hist: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Dynamic causal depthwise short conv (Full layers K & V) + residual / sqrt(2K+1).

    Args:
        x: `[T, d_kv]` float32.
        dyn_in: `[T, D]` float32.
        static_w: `[K, d_kv]` float32 (index `0` = lag 0, index `K-1` = lag `K-1`).
        weight_proj: `[num_heads * K, D]` float32.
        num_heads: number of KV heads.
        hist: `[K-1, d_kv]` float32 holding `[x[t-(K-1)], ..., x[t-1]]`.
    Returns:
        `(y [T, d_kv], new_hist [K-1, d_kv])`.
    """
    t_len, d_kv = int(x.shape[0]), int(x.shape[1])
    k = int(static_w.shape[0])
    head_dim = d_kv // num_heads
    dw = (dyn_in @ weight_proj.T).reshape(t_len, num_heads, 1, k)
    sw = static_w.T.reshape(num_heads, head_dim, k)
    hs = x.reshape(t_len, num_heads, head_dim)
    hp = np.concatenate([hist.reshape(k - 1, num_heads, head_dim), hs], axis=0)
    y = hs.astype(np.float32, copy=True)
    for lag in range(k):
        start = (k - 1) - lag
        y = y + hp[start : start + t_len] * (sw[None, :, :, lag] + dw[:, :, :, lag])
    y = y / math.sqrt(float(2 * k + 1))
    new_hist = hp[-(k - 1) :].reshape(k - 1, d_kv).copy() if k > 1 else hist.copy()
    return y.reshape(t_len, d_kv).astype(np.float32), new_hist.astype(np.float32)


# ---------------------------------------------------------------------------
# Cache state
# ---------------------------------------------------------------------------


@dataclass
class NumpyCacheState:
    """Incremental inference state across all `L_eff` effective layer cache slots."""

    seq_len: int
    k_cache: list[np.ndarray]
    v_cache: list[np.ndarray]
    k_sconv_hist: list[np.ndarray]
    v_sconv_hist: list[np.ndarray]
    attn_sconv_hist: list[np.ndarray]
    mlp_sconv_hist: list[np.ndarray]
    ptr_k_cache: np.ndarray | None = None
    ptr_last_k_raw_half: np.ndarray | None = None
    last_h: np.ndarray | None = None
    prev2_ids: list[int] = field(default_factory=list)
    all_ids: list[int] = field(default_factory=list)

    @classmethod
    def empty(cls, dims: ModelDims) -> NumpyCacheState:
        n_eff = dims.n_eff_layers
        hist_len = max(0, dims.conv_kernel_size - 1)
        return cls(
            seq_len=0,
            k_cache=[
                np.zeros((0, dims.num_key_value_heads, dims.head_dim), dtype=np.float32)
                for _ in range(n_eff)
            ],
            v_cache=[
                np.zeros((0, dims.num_key_value_heads, dims.head_dim), dtype=np.float32)
                for _ in range(n_eff)
            ],
            k_sconv_hist=[np.zeros((hist_len, dims.d_kv), dtype=np.float32) for _ in range(n_eff)],
            v_sconv_hist=[np.zeros((hist_len, dims.d_kv), dtype=np.float32) for _ in range(n_eff)],
            attn_sconv_hist=[
                np.zeros((hist_len, dims.hidden_size), dtype=np.float32) for _ in range(n_eff)
            ],
            mlp_sconv_hist=[
                np.zeros((hist_len, dims.hidden_size), dtype=np.float32) for _ in range(n_eff)
            ],
            ptr_k_cache=(
                np.zeros((0, dims.d_ptr), dtype=np.float32) if dims.enable_copy_pointer else None
            ),
            ptr_last_k_raw_half=None,
            last_h=None,
            prev2_ids=[],
            all_ids=[],
        )


# ---------------------------------------------------------------------------
# Reference Model
# ---------------------------------------------------------------------------


class OSAIKernel1NumpyRef:
    """Exact FP32 NumPy reference for OSAI-Kernel-1 (Inkling-2-3.76B-Grafted)."""

    def __init__(self, loader: OSAIKernel1Loader, *, cache_weights: bool = True) -> None:
        self.loader = loader
        self.dims: ModelDims = loader.dims
        self._cache_weights = bool(cache_weights)
        self._w_cache: dict[str, np.ndarray] = {}
        self._engram_sites_map = self.dims.engram_sites_map

    def _get(self, key: str) -> np.ndarray:
        if self._cache_weights:
            arr = self._w_cache.get(key)
            if arr is None:
                arr = self.loader.get_f32(key)
                self._w_cache[key] = arr
            return arr
        return self.loader.get_f32(key)

    def clear_weight_cache(self) -> None:
        self._w_cache.clear()

    def _message_query_for_core(self, core_idx: int) -> np.ndarray:
        q = self._get("model.llm.middle_cycle_cross_pass_queries")
        kv = self._get("model.llm.middle_cycle_cross_pass_kv_queries")
        return np.stack(
            [q[2 * core_idx], kv[2 * core_idx], kv[2 * core_idx + 1], q[2 * core_idx + 1]],
            axis=0,
        )

    def _message_gate(
        self,
        li: int,
        ctrl: str,
        h: np.ndarray,
        msg: np.ndarray,
    ) -> np.ndarray:
        d_model = self.dims.hidden_size
        eps = self.dims.rms_norm_eps
        prefix = f"model.llm.layers.{li}.controllers.{ctrl}."
        down = self._get(prefix + "down_weight")  # [d_ctrl, 2*D]
        forget_w = self._get(prefix + "forget_weight")  # [D, d_ctrl]
        gain_w = self._get(prefix + "gain_weight")  # [D, d_ctrl]
        h_n = rms_norm(h, None, eps)
        m_n = rms_norm(msg, None, eps)
        gh = h_n @ down[:, :d_model].T + m_n @ down[:, d_model:].T
        fg = np.tanh(gh @ forget_w.T)
        mg = np.tanh(gh @ gain_w.T)
        return ((1.0 - fg) * h + mg * msg).astype(np.float32)

    def _attention(
        self,
        li: int,
        slot_idx: int,
        q_in: np.ndarray,
        k_in: np.ndarray,
        v_in: np.ndarray,
        state: NumpyCacheState,
        pos_offset: int,
    ) -> np.ndarray:
        dims = self.dims
        is_full = dims.is_full(li)
        t_len = int(q_in.shape[0])
        n_heads = dims.num_attention_heads
        n_kv = dims.num_key_value_heads
        head_dim = dims.head_dim
        eps = dims.rms_norm_eps

        p = f"model.llm.layers.{li}."
        a = p + "attn."

        wq = self._get(a + "wq_du.weight")
        wk = self._get(a + "wk_dv.weight")
        wv = self._get(a + "wv_dv.weight")
        gate_attn_w = self._get(a + "gate_attn.weight")
        wo = self._get(a + "wo_ud.weight")
        wr = self._get(a + "wr_du.weight")
        q_clip_scale = self._get(a + "q_l2_clip.scale")
        rel_clip_scale = self._get(a + "rel_l2_clip.scale")
        rel_proj = self._get(a + "rel_logits_proj.proj")  # [d_rel, rel_extent]
        sink_proj = self._get(a + "attn_sink_proj.weight")  # [n_heads, D]
        attn_sconv_w = self._get(p + "attn_sconv.weight")

        q_lin = (q_in @ wq.T).reshape(t_len, n_heads, head_dim)
        q = l2_clip(q_lin, q_clip_scale, dims.qk_l2_clip_threshold)

        k_lin = k_in @ wk.T
        v_lin = v_in @ wv.T
        if is_full:
            k_sw = self._get(a + "k_sconv.static_w")
            k_wp = self._get(a + "k_sconv.weight_proj")
            v_sw = self._get(a + "v_sconv.static_w")
            v_wp = self._get(a + "v_sconv.weight_proj")
            k_ctx, new_k_hist = dyn_short_conv(
                k_lin, k_in, k_sw, k_wp, n_kv, state.k_sconv_hist[slot_idx]
            )
            v_ctx, new_v_hist = dyn_short_conv(
                v_lin, v_in, v_sw, v_wp, n_kv, state.v_sconv_hist[slot_idx]
            )
        else:
            k_cw = self._get(a + "k_sconv.weight")
            v_cw = self._get(a + "v_sconv.weight")
            k_ctx, new_k_hist = static_short_conv(k_lin, k_cw, state.k_sconv_hist[slot_idx])
            v_ctx, new_v_hist = static_short_conv(v_lin, v_cw, state.v_sconv_hist[slot_idx])

        state.k_sconv_hist[slot_idx] = new_k_hist
        state.v_sconv_hist[slot_idx] = new_v_hist

        k = l2_clip(k_ctx.reshape(t_len, n_kv, head_dim), None, dims.qk_l2_clip_threshold)
        v = rms_norm(v_ctx.reshape(t_len, n_kv, head_dim), None, eps)

        r_lin = (q_in @ wr.T).reshape(t_len, n_heads, dims.d_rel)
        r = l2_clip(r_lin, rel_clip_scale, dims.rel_l2_clip_threshold)

        if is_full:
            positions = pos_offset + np.arange(t_len, dtype=np.float32)
            tau = 1.0 + dims.log_scaling_alpha * np.log(
                np.maximum(1.0, (positions + 1.0) / dims.log_scaling_n_floor)
            )
            tau = tau.astype(np.float32)
            q = q * tau[:, None, None]
            r = r * tau[:, None, None]

        rel_logits = r @ rel_proj  # [T, n_heads, rel_extent]
        sinks = q_in @ sink_proj.T  # [T, n_heads]

        # Append to KV cache for this slot
        prev_k = state.k_cache[slot_idx]
        prev_v = state.v_cache[slot_idx]
        if prev_k.shape[0] != pos_offset:
            raise ValueError(
                f"KV cache length mismatch at slot {slot_idx}: "
                f"cache has {prev_k.shape[0]}, expected pos_offset={pos_offset}"
            )
        k_all = np.concatenate([prev_k, k], axis=0)
        v_all = np.concatenate([prev_v, v], axis=0)
        state.k_cache[slot_idx] = k_all
        state.v_cache[slot_idx] = v_all

        t_all = int(k_all.shape[0])
        group_size = n_heads // n_kv
        k_exp = np.repeat(k_all, group_size, axis=1)  # [T_all, n_heads, head_dim]
        v_exp = np.repeat(v_all, group_size, axis=1)  # [T_all, n_heads, head_dim]

        scale = 1.0 / math.sqrt(float(head_dim))
        scores = np.einsum("qhd,khd->hqk", q, k_exp) * scale  # [n_heads, T, T_all]

        pos_q = (pos_offset + np.arange(t_len, dtype=np.int64))[:, None]
        pos_k = np.arange(t_all, dtype=np.int64)[None, :]
        dist = pos_q - pos_k  # [T, T_all]
        valid = (dist >= 0) if is_full else ((dist >= 0) & (dist < dims.sliding_window_size))
        dist_clamped = np.clip(dist, 0, dims.rel_extent - 1)

        rel_logits_h = rel_logits.transpose(1, 0, 2)  # [n_heads, T, rel_extent]
        h_idx = np.arange(n_heads)[:, None, None]
        q_idx = np.arange(t_len)[None, :, None]
        scores = scores + rel_logits_h[h_idx, q_idx, dist_clamped[None, :, :]]
        scores = np.where(valid[None, :, :], scores, -np.inf)

        max_s = np.max(scores, axis=-1, keepdims=True)
        exp_s = np.exp(scores - max_s)
        sum_e = np.sum(exp_s, axis=-1, keepdims=True)
        lse = (max_s + np.log(sum_e))[..., 0]  # [n_heads, T]
        probs = exp_s / sum_e  # [n_heads, T, T_all]

        out_h = np.einsum("hqk,khd->qhd", probs, v_exp)  # [T, n_heads, head_dim]
        sink_gate = _sigmoid(lse.T - sinks)  # [T, n_heads]
        out_h = out_h * sink_gate[:, :, None]
        out = out_h.reshape(t_len, n_heads * head_dim)

        out = out * _sigmoid(q_in @ gate_attn_w.T)
        attn_lin = out @ wo.T
        attn_out, new_attn_hist = static_short_conv(
            attn_lin, attn_sconv_w, state.attn_sconv_hist[slot_idx]
        )
        state.attn_sconv_hist[slot_idx] = new_attn_hist
        return attn_out

    def _moe_with_hub(
        self,
        li: int,
        pass_idx: int,
        slot_idx: int,
        mlp_in: np.ndarray,
        state: NumpyCacheState,
    ) -> np.ndarray:
        dims = self.dims
        t_len, d_model = int(mlp_in.shape[0]), int(mlp_in.shape[1])
        p = f"model.llm.layers.{li}."
        m = p + "mlp."

        gate_w = self._get(m + "gate.weight")  # [E, D]
        gate_b = self._get(m + "gate.bias")  # [E]
        w13 = self._get(m + "experts.w13_weight")  # [E, 2*I, D] INTERLEAVED!
        w2 = self._get(m + "experts.w2_weight")  # [E, D, I]
        mlp_sconv_w = self._get(p + "mlp_sconv.weight")

        logits = mlp_in @ gate_w.T
        if dims.is_core(li) and dims.enable_loop_moe_bias:
            loop_rb = self._get("loop_router_bias")  # [num_passes, n_core, E]
            logits = logits + loop_rb[pass_idx, li - dims.core_start]

        scores = _sigmoid(logits)
        top_k = dims.num_experts_per_tok
        routing_scores = scores + gate_b[None, :]
        top_idx = np.argsort(-routing_scores, axis=-1, kind="stable")[:, :top_k]
        weights = np.take_along_axis(scores, top_idx, axis=-1)
        weights = (weights / (np.sum(weights, axis=-1, keepdims=True) + 1e-20)) * dims.route_scale

        out = np.zeros((t_len, d_model), dtype=np.float32)
        gate_cap = dims.mlp_gate_softcap
        up_cap = dims.mlp_up_softcap

        for e_id in np.unique(top_idx):
            e_int = int(e_id)
            tok_pos, k_pos = np.where(top_idx == e_int)
            x_e = mlp_in[tok_pos]  # [N_e, D]
            g_w = w13[e_int, 0::2, :]  # [I, D] INTERLEAVED gate
            u_w = w13[e_int, 1::2, :]  # [I, D] INTERLEAVED up
            g = x_e @ g_w.T
            u = x_e @ u_w.T
            g_act = (gate_cap * np.tanh(g / gate_cap)) * _sigmoid(g) if gate_cap > 0.0 else _silu(g)
            u_act = (up_cap * np.tanh(u / up_cap)) if up_cap > 0.0 else u
            act = g_act * u_act
            e_out = act @ w2[e_int].T  # [N_e, D]
            np.add.at(out, tok_pos, e_out * weights[tok_pos, k_pos, None])

        if dims.enable_shared_hub:
            hub_gu_w = self._get(f"shared_hubs.{li}.gate_up.weight")  # [2*d_hub, D] CONTIGUOUS!
            hub_down_w = self._get(f"shared_hubs.{li}.down.weight")  # [D, d_hub]
            hub_gu = mlp_in @ hub_gu_w.T
            hg = hub_gu[:, : dims.d_hub]
            hu = hub_gu[:, dims.d_hub :]
            out = out + (_silu(hg) * hu) @ hub_down_w.T

        mlp_out, new_mlp_hist = static_short_conv(
            out, mlp_sconv_w, state.mlp_sconv_hist[slot_idx]
        )
        state.mlp_sconv_hist[slot_idx] = new_mlp_hist
        return mlp_out

    def forward_single_layer(
        self,
        li: int,
        pass_idx: int,
        slot_idx: int,
        h: np.ndarray,
        normed_blocks: np.ndarray,
        state: NumpyCacheState,
        *,
        pos_offset: int = 0,
        x0: np.ndarray | None = None,
        token_ids: list[int] | np.ndarray | None = None,
        h_bi: np.ndarray | None = None,
        h_tri: np.ndarray | None = None,
        h_skip: np.ndarray | None = None,
        normed_prev_blocks: np.ndarray | None = None,
        prev_h: np.ndarray | None = None,
        h_pass0: np.ndarray | None = None,
        return_debug: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Execute one physical layer visit (updating `state` for `slot_idx`).

        Args:
            li: physical layer index in `0..num_hidden_layers - 1`.
            pass_idx: loop pass index (`0` for non-core, `0..num_passes-1` for core).
            slot_idx: cache slot index in `0..n_eff_layers - 1`.
            h: `[T, D]` float32 input hidden states.
            normed_blocks: `[T, S, D]` float32 accumulated block boundary RMS-norms.
            state: mutable `NumpyCacheState` updated in-place for `slot_idx`.
        Returns:
            `(new_h [T, D], new_normed_blocks [T, S', D], debug_dict)`.
        """
        dims = self.dims
        is_full = dims.is_full(li)
        is_boundary = dims.is_block_boundary(li)
        eps = dims.rms_norm_eps
        p = f"model.llm.layers.{li}."

        h_cur = np.asarray(h, dtype=np.float32)
        nb_cur = np.asarray(normed_blocks, dtype=np.float32)
        block_residual = h_cur

        # 1. Pre-attention BlockAttentionResidual (li == 0 has NO attn_res query!)
        if li == 0:
            if is_full:
                q_h = k_h = v_h = h_cur
            else:
                attn_in = h_cur
        else:
            attn_q = self._get(f"model.llm.attn_res.attn_queries.{li - 1}")
            ar_out = block_attn_res(nb_cur, h_cur, attn_q, eps=eps)
            if is_full:
                q_h, k_h, v_h = ar_out[:, 0, :], ar_out[:, 1, :], ar_out[:, 2, :]
            else:
                attn_in = ar_out[:, 0, :]

        # 2. Optional MessageAttentionResidual + MessageGates (passes 1+ on core layers)
        mlp_msg: np.ndarray | None = None
        if normed_prev_blocks is not None and prev_h is not None and dims.is_core(li):
            msg_q = self._message_query_for_core(li - dims.core_start)
            messages = block_attn_res(normed_prev_blocks, prev_h, msg_q, eps=eps)
            q_msg = messages[:, 0, :]
            k_msg = messages[:, 1, :]
            v_msg = messages[:, 2, :]
            mlp_msg = messages[:, 3, :]
            if is_full:
                q_in = rms_norm(
                    self._message_gate(li, "attn", q_h, q_msg),
                    self._get(p + "q_input_norm.weight"),
                    eps,
                )
                k_in = rms_norm(
                    self._message_gate(li, "k", k_h, k_msg),
                    self._get(p + "k_input_norm.weight"),
                    eps,
                )
                v_in = rms_norm(
                    self._message_gate(li, "v", v_h, v_msg),
                    self._get(p + "v_input_norm.weight"),
                    eps,
                )
            else:
                attn_norm_w = self._get(p + "attn_norm.weight")
                q_in = rms_norm(self._message_gate(li, "attn", attn_in, q_msg), attn_norm_w, eps)
                k_in = rms_norm(self._message_gate(li, "k", attn_in, k_msg), attn_norm_w, eps)
                v_in = rms_norm(self._message_gate(li, "v", attn_in, v_msg), attn_norm_w, eps)
        else:
            if is_full:
                q_in = rms_norm(q_h, self._get(p + "q_input_norm.weight"), eps)
                k_in = rms_norm(k_h, self._get(p + "k_input_norm.weight"), eps)
                v_in = rms_norm(v_h, self._get(p + "v_input_norm.weight"), eps)
            else:
                q_in = k_in = v_in = rms_norm(attn_in, self._get(p + "attn_norm.weight"), eps)

        # 3. Self-attention + post-attention short conv
        attn_out = self._attention(li, slot_idx, q_in, k_in, v_in, state, pos_offset)

        # 4. Block boundary residual rule
        if is_boundary:
            residual = attn_out
            pushed = rms_norm(block_residual, None, eps)[:, None, :]
            nb_for_mlp = np.concatenate([nb_cur, pushed], axis=1)
        else:
            residual = block_residual + attn_out
            nb_for_mlp = nb_cur

        # 5. Pre-MLP BlockAttentionResidual + optional MLP MessageGate
        mlp_q = self._get(f"model.llm.attn_res.mlp_queries.{li}")
        mlp_h = block_attn_res(nb_for_mlp, residual, mlp_q, eps=eps)[:, 0, :]
        if mlp_msg is not None:
            mlp_h = self._message_gate(li, "mlp", mlp_h, mlp_msg)

        # 6. Sparse MoE (SITU) + SharedSwiGLUHub + post-MLP short conv
        mlp_in = rms_norm(mlp_h, self._get(p + "mlp_norm.weight"), eps)
        mlp_out = self._moe_with_hub(li, pass_idx, slot_idx, mlp_in, state)
        out = residual + mlp_out

        # 7. Post-layer OSAI grafts (exact order: Engram -> PLE -> X0 -> Backout)
        if (
            li in self._engram_sites_map
            and h_bi is not None
            and h_tri is not None
            and h_skip is not None
        ):
            eg_idx = self._engram_sites_map[li]
            ep = f"engrams.{eg_idx}."
            e = np.concatenate(
                [
                    self._get(ep + "tab_bi.weight")[h_bi],
                    self._get(ep + "tab_tri.weight")[h_tri],
                    self._get(ep + "tab_skip.weight")[h_skip],
                ],
                axis=-1,
            )
            v_eg = e @ self._get(ep + "proj.weight").T
            g_eg = _sigmoid(out @ self._get(ep + "gate_proj.weight").T + self._get(ep + "gate_proj.bias"))
            out = out + (g_eg * v_eg) * self._get(ep + "res_scale")

        if dims.enable_ple and token_ids is not None:
            tok_arr = np.asarray(token_ids, dtype=np.int64)
            ple_ids = tok_arr & np.int64(dims.ple_buckets - 1)
            ple_emb = self._get(f"ples.{li}.emb.weight")[ple_ids]
            out = out + ple_emb @ self._get(f"ples.{li}.proj.weight").T

        if dims.enable_x0_backout and x0 is not None:
            alpha_x0 = self._get("alpha_x0")
            out = out + alpha_x0[li] * x0

        if (
            dims.enable_x0_backout
            and li == dims.num_hidden_layers - 1
            and h_pass0 is not None
        ):
            alpha_backout = self._get("alpha_backout")
            out = out - alpha_backout[0] * h_pass0

        debug: dict[str, Any] = {}
        if return_debug:
            debug = {
                "li": li,
                "pass_idx": pass_idx,
                "slot_idx": slot_idx,
                "attn_out": attn_out.copy(),
                "mlp_out": mlp_out.copy(),
                "out": out.copy(),
            }
        return out.astype(np.float32), nb_for_mlp.astype(np.float32), debug

    def _update_copy_pointer_cache(self, h_final: np.ndarray, state: NumpyCacheState) -> None:
        if not self.dims.enable_copy_pointer:
            return
        eps = self.dims.rms_norm_eps
        d_ptr = self.dims.d_ptr
        half = d_ptr // 2
        h_n = rms_norm(h_final, None, eps)
        k_raw = rms_norm(h_n @ self._get("copy_pointer.k_proj.weight").T, None, eps)  # [T, d_ptr]
        if state.ptr_last_k_raw_half is None:
            k_lag = np.concatenate(
                [np.zeros((1, half), dtype=np.float32), k_raw[:-1, :half]],
                axis=0,
            )
        else:
            prev_half = state.ptr_last_k_raw_half[None, :]
            k_lag = np.concatenate([prev_half, k_raw[:-1, :half]], axis=0)
        k_shifted = np.concatenate([k_lag, k_raw[:, half:]], axis=-1)
        if state.ptr_k_cache is None or state.ptr_k_cache.shape[0] == 0:
            state.ptr_k_cache = k_shifted.astype(np.float32)
        else:
            state.ptr_k_cache = np.concatenate([state.ptr_k_cache, k_shifted], axis=0).astype(
                np.float32
            )
        state.ptr_last_k_raw_half = k_raw[-1, :half].astype(np.float32).copy()

    def _compute_vocab_logits(self, h_last: np.ndarray) -> np.ndarray:
        unembed_w = self._get("model.llm.unembed.weight")[: self.dims.unpadded_vocab_size]
        raw = h_last @ unembed_w.T
        cap = self.dims.final_logit_softcapping
        if cap > 0.0:
            return (cap * np.tanh(raw / cap)).astype(np.float32)
        return raw.astype(np.float32)

    def _run_tokens(
        self,
        token_ids: list[int],
        state: NumpyCacheState,
        *,
        max_layers: int | None = None,
        return_debug: bool = False,
    ) -> tuple[np.ndarray, NumpyCacheState, dict[str, Any]]:
        dims = self.dims
        pos_offset = state.seq_len
        tok_arr = np.asarray(token_ids, dtype=np.int64)
        t_len = int(tok_arr.shape[0])
        if t_len == 0:
            raise ValueError("token_ids must be non-empty")

        h_bi: np.ndarray | None = None
        h_tri: np.ndarray | None = None
        h_skip: np.ndarray | None = None
        if dims.enable_engrams:
            h_bi, h_tri, h_skip = compute_engram_hashes(
                tok_arr, state.prev2_ids, dims.engram_buckets
            )

        embed_w = self._get("model.llm.embed.weight")
        embed_norm_w = self._get("model.llm.embed_norm.weight")
        x0 = rms_norm(embed_w[tok_arr], embed_norm_w, dims.rms_norm_eps)

        h = x0
        normed_blocks = np.zeros((t_len, 0, dims.hidden_size), dtype=np.float32)
        h_pass0: np.ndarray | None = None
        layer_outputs: list[np.ndarray] = []
        executed = 0

        def _should_stop() -> bool:
            return max_layers is not None and executed >= max_layers

        # 1. Preamble [0 .. core_start)
        for li in range(dims.core_start):
            if _should_stop():
                break
            slot_idx = dims.cache_slot(li, 0)
            h, normed_blocks, _ = self.forward_single_layer(
                li,
                0,
                slot_idx,
                h,
                normed_blocks,
                state,
                pos_offset=pos_offset,
                x0=x0,
                token_ids=tok_arr,
                h_bi=h_bi,
                h_tri=h_tri,
                h_skip=h_skip,
            )
            if return_debug:
                layer_outputs.append(h.copy())
            executed += 1

        pre_loop_h = h
        pre_loop_nb = normed_blocks
        num_pre_blocks = int(pre_loop_nb.shape[1])

        # 2. Core Pass 0 [core_start .. core_end)
        if not _should_stop():
            for li in range(dims.core_start, dims.core_end):
                if _should_stop():
                    break
                slot_idx = dims.cache_slot(li, 0)
                h, normed_blocks, _ = self.forward_single_layer(
                    li,
                    0,
                    slot_idx,
                    h,
                    normed_blocks,
                    state,
                    pos_offset=pos_offset,
                    x0=x0,
                    token_ids=tok_arr,
                    h_bi=h_bi,
                    h_tri=h_tri,
                    h_skip=h_skip,
                )
                if li == dims.core_end - 1:
                    h_pass0 = h
                if return_debug:
                    layer_outputs.append(h.copy())
                executed += 1

        # 3. Core Passes 1 .. num_passes - 1
        for pass_idx in range(1, dims.num_passes):
            if _should_stop():
                break
            normed_prev_blocks = normed_blocks[:, num_pre_blocks + 1 :, :]
            prev_h = h
            h = pre_loop_h
            normed_blocks = pre_loop_nb
            for li in range(dims.core_start, dims.core_end):
                if _should_stop():
                    break
                slot_idx = dims.cache_slot(li, pass_idx)
                h, normed_blocks, _ = self.forward_single_layer(
                    li,
                    pass_idx,
                    slot_idx,
                    h,
                    normed_blocks,
                    state,
                    pos_offset=pos_offset,
                    x0=x0,
                    token_ids=tok_arr,
                    h_bi=h_bi,
                    h_tri=h_tri,
                    h_skip=h_skip,
                    normed_prev_blocks=normed_prev_blocks,
                    prev_h=prev_h,
                )
                if return_debug:
                    layer_outputs.append(h.copy())
                executed += 1

        # 4. Coda [core_end .. num_hidden_layers)
        if not _should_stop():
            for li in range(dims.core_end, dims.num_hidden_layers):
                if _should_stop():
                    break
                slot_idx = dims.cache_slot(li, 0)
                h, normed_blocks, _ = self.forward_single_layer(
                    li,
                    0,
                    slot_idx,
                    h,
                    normed_blocks,
                    state,
                    pos_offset=pos_offset,
                    x0=x0,
                    token_ids=tok_arr,
                    h_bi=h_bi,
                    h_tri=h_tri,
                    h_skip=h_skip,
                    h_pass0=h_pass0,
                )
                if return_debug:
                    layer_outputs.append(h.copy())
                executed += 1

        # Update token history & seq_len
        state.seq_len = pos_offset + t_len
        state.all_ids.extend(int(t) for t in token_ids)
        state.prev2_ids = ([0, 0] + state.prev2_ids + [int(t) for t in token_ids])[-2:]

        debug: dict[str, Any] = {}
        if return_debug:
            debug["layer_outputs"] = layer_outputs
            debug["layers_executed"] = executed
            debug["h_pass0"] = h_pass0.copy() if h_pass0 is not None else None
            if dims.enable_engrams and h_bi is not None and h_tri is not None and h_skip is not None:
                debug["engram_hashes"] = (h_bi.copy(), h_tri.copy(), h_skip.copy())

        stopped_early = max_layers is not None and executed < dims.n_eff_layers
        if stopped_early:
            if return_debug:
                debug["h_partial"] = h.copy()
                debug["h_final"] = h.copy()
            return np.zeros((dims.unpadded_vocab_size,), dtype=np.float32), state, debug

        # Final BlockAttentionResidual + RMSNorm
        out_q = self._get("model.llm.attn_res.output_query")
        h_mixed = block_attn_res(normed_blocks, h, out_q, eps=dims.rms_norm_eps)[:, 0, :]
        h_final = rms_norm(h_mixed, self._get("model.llm.norm.weight"), dims.rms_norm_eps)

        self._update_copy_pointer_cache(h_final, state)
        state.last_h = h_final[-1].copy()

        logits_last = self._compute_vocab_logits(h_final[-1])
        if return_debug:
            debug["h_final"] = h_final.copy()
            debug["h_last"] = h_final[-1].copy()
            debug["logits_last"] = logits_last.copy()
            debug["probs"] = self.compute_token_probs(logits_last, state, state.all_ids)
            if dims.enable_copy_pointer and state.ptr_k_cache is not None:
                debug["copy_scores"] = self._compute_copy_scores(
                    h_final[-1], state.ptr_k_cache, len(state.all_ids)
                )
        return logits_last, state, debug

    def forward_prefill(
        self,
        token_ids: list[int],
        *,
        max_layers: int | None = None,
        return_debug: bool = False,
    ) -> tuple[np.ndarray, NumpyCacheState, dict[str, Any]]:
        """Run full causal prefill on `token_ids` and return `(logits_last, state, debug_dict)`."""
        state = NumpyCacheState.empty(self.dims)
        return self._run_tokens(
            token_ids,
            state,
            max_layers=max_layers,
            return_debug=return_debug,
        )

    def forward_decode_step(
        self,
        token_id: int,
        pos: int,
        state: NumpyCacheState,
        *,
        return_debug: bool = False,
    ) -> tuple[np.ndarray, NumpyCacheState, dict[str, Any]]:
        """Run one exact incremental decode step at position `pos`."""
        if state.seq_len != pos:
            raise ValueError(
                f"Position mismatch in forward_decode_step: pos={pos}, state.seq_len={state.seq_len}"
            )
        return self._run_tokens([int(token_id)], state, return_debug=return_debug)

    def _compute_copy_scores(
        self,
        h_last: np.ndarray,
        ptr_k_cache: np.ndarray,
        t_cur: int,
    ) -> np.ndarray:
        eps = self.dims.rms_norm_eps
        d_ptr = self.dims.d_ptr
        h_n = rms_norm(h_last, None, eps)
        q_t = rms_norm(h_n @ self._get("copy_pointer.q_proj.weight").T, None, eps)
        qk_scale = float(np.asarray(self._get("copy_pointer.qk_scale")).reshape(-1)[0])
        log_slope_raw = float(np.asarray(self._get("copy_pointer.log_slope_raw")).reshape(-1)[0])
        off_w = self._get("copy_pointer.copy_offset.weight")
        off_b = float(np.asarray(self._get("copy_pointer.copy_offset.bias")).reshape(-1)[0])
        copy_off = float(np.asarray(h_n @ off_w.T).reshape(-1)[0]) + off_b

        p_scores = (q_t @ ptr_k_cache[:t_cur].T) * (qk_scale / math.sqrt(float(d_ptr)))
        p_scores = p_scores + copy_off

        dist = float(t_cur - 1) - np.arange(t_cur, dtype=np.float32)
        c_slope = min(_softplus(log_slope_raw), 4.0)
        log_prior = -c_slope * np.log(np.abs(dist - 1.0) + 1.0)
        log_prior = log_prior - _logsumexp(log_prior)
        return (p_scores + log_prior).astype(np.float32)

    def compute_token_probs(
        self,
        logits: np.ndarray,
        state: NumpyCacheState,
        all_ids: list[int],
        *,
        temperature: float = 1.0,
    ) -> np.ndarray:
        """Compute exact next-token probabilities fusing vocab logits and UnifiedCopyPointerHead."""
        v_logits = np.asarray(logits, dtype=np.float32)
        v_len = int(v_logits.shape[0])
        if (
            self.dims.enable_copy_pointer
            and state.ptr_k_cache is not None
            and state.last_h is not None
            and len(all_ids) > 0
        ):
            t_cur = len(all_ids)
            p_scores = self._compute_copy_scores(state.last_h, state.ptr_k_cache, t_cur)
            logz_v = float(_logsumexp(v_logits))
            both = np.concatenate([v_logits, p_scores + logz_v], axis=0)
            if temperature > 0.0:
                both = both / temperature
            probs_both = _softmax(both)
            probs = probs_both[:v_len].copy()
            np.add.at(probs, np.asarray(all_ids, dtype=np.int64), probs_both[v_len:])
            return probs.astype(np.float32)

        scaled = v_logits / temperature if temperature > 0.0 else v_logits
        return _softmax(scaled).astype(np.float32)

    def sample_next_token(
        self,
        logits: np.ndarray,
        state: NumpyCacheState,
        all_ids: list[int],
        *,
        temperature: float = 0.0,
        top_p: float = 0.95,
        rng: np.random.Generator | None = None,
    ) -> int:
        """Sample next token ID with exact UnifiedCopyPointerHead fusion and top-p nucleus."""
        probs = self.compute_token_probs(
            logits,
            state,
            all_ids,
            temperature=temperature if temperature > 0.0 else 1.0,
        )
        if temperature <= 0.0:
            return int(np.argmax(probs))

        k_top = min(128, int(probs.shape[0]))
        top_idx = np.argsort(-probs, kind="stable")[:k_top]
        top_vals = probs[top_idx]
        cdf = np.cumsum(top_vals)
        keep = cdf <= top_p
        keep[0] = True
        filt = np.where(keep, np.maximum(np.nan_to_num(top_vals, nan=0.0), 0.0), 0.0)
        row_sum = float(np.sum(filt))
        filt = filt / row_sum if row_sum > 0.0 else np.full_like(filt, 1.0 / k_top)
        gen = rng if rng is not None else np.random.default_rng()
        pick = int(gen.choice(k_top, p=filt))
        return int(top_idx[pick])
