"""Separable `uint32` Prime-Hashed Causal Engram Conditional Memory for `arch_v2` Encoder.

Bit-identical across CPU, CUDA, TPU, Tenstorrent TT-XLA, and host-RAM NumPy offload
without requiring `x64`. Strictly causal: position `t` hashes only `token_ids[:, <= t]`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from experiments.arch_v2.config import EngramBankConfig
from experiments.arch_v2.primitives import ring_rms_norm

Array = jax.Array

_PRIME_POOL: tuple[int, ...] = (
    2_654_435_761,
    2_246_822_519,
    3_266_489_917,
    668_265_263,
    374_761_393,
    1_597_334_677,
    2_869_860_233,
    2_147_483_647,
    1_000_000_007,
    998_244_353,
    1_610_612_741,
    805_306_457,
)


@dataclass(frozen=True)
class EngramBankLayout:
    """Deterministic `uint32` hash layout shared between JAX and host-RAM NumPy lookup."""

    name: str
    ngrams: tuple[tuple[int, ...], ...]
    n_heads: int
    n_buckets: int
    d_head: int
    primes: tuple[tuple[int, ...], ...]
    head_offsets: tuple[int, ...]

    @property
    def total_heads(self) -> int:
        return len(self.ngrams) * self.n_heads

    @property
    def d_bank(self) -> int:
        return self.total_heads * self.d_head


def build_engram_layout(cfg: EngramBankConfig) -> EngramBankLayout:
    primes: list[tuple[int, ...]] = []
    offsets: list[int] = []
    cursor = cfg.seed_offset
    for ng in cfg.ngrams:
        for h in range(cfg.n_heads):
            p_tuple = tuple(
                _PRIME_POOL[(cursor + h * 3 + k * 5) % len(_PRIME_POOL)]
                for k in range(len(ng))
            )
            primes.append(p_tuple)
            offsets.append((cursor + h) * cfg.n_buckets)
            cursor += 1
    return EngramBankLayout(
        name=cfg.name,
        ngrams=cfg.ngrams,
        n_heads=cfg.n_heads,
        n_buckets=cfg.n_buckets,
        d_head=cfg.d_head,
        primes=tuple(primes),
        head_offsets=tuple(offsets),
    )


def init_engram_bank_params(
    key: Array,
    cfg: EngramBankConfig,
    n_rings: int,
    d_ring: int,
    n_sites: int,
) -> tuple[Array, list[dict[str, Array]]]:
    """Initialize isolated lookup table `[total_heads * n_buckets, d_head]` + site gates."""
    layout = build_engram_layout(cfg)
    d_model = n_rings * d_ring
    k_tab, k_sites = jax.random.split(key, 2)
    table = (
        jax.random.normal(k_tab, (layout.total_heads * cfg.n_buckets, cfg.d_head), dtype=jnp.float32)
        * 0.02
    )
    site_keys = jax.random.split(k_sites, max(1, n_sites))
    site_gates: list[dict[str, Array]] = []
    for s_idx in range(n_sites):
        k1, k2 = jax.random.split(site_keys[s_idx], 2)
        site_gates.append(
            {
                "w_k": jax.random.normal(k1, (layout.d_bank, n_rings, d_ring), dtype=jnp.float32)
                / math.sqrt(float(layout.d_bank)),
                "w_v": jax.random.normal(k2, (layout.d_bank, n_rings, d_ring), dtype=jnp.float32)
                / math.sqrt(float(layout.d_bank)),
                "norm_h": jnp.ones((n_rings, d_ring), dtype=jnp.float32),
                "norm_k": jnp.ones((n_rings, d_ring), dtype=jnp.float32),
                "conv_w": jnp.zeros((cfg.conv_kernel, d_model), dtype=jnp.float32),
                "site_alpha": jnp.array(cfg.alpha_init, dtype=jnp.float32),
                "ring_out_alpha": jnp.ones((n_rings,), dtype=jnp.float32),
            }
        )
    return table, site_gates


def _hash_indices_jax(token_ids: Array, layout: EngramBankLayout) -> Array:
    """Compute strictly causal `[B, T, total_heads]` flat bucket indices in `uint32`."""
    tok_u32 = token_ids.astype(jnp.uint32) + jnp.uint32(1)
    b_size, t_len = tok_u32.shape
    bucket_u32 = jnp.uint32(layout.n_buckets)
    indices: list[Array] = []
    head_idx = 0
    for ng in layout.ngrams:
        for _ in range(layout.n_heads):
            p_tuple = layout.primes[head_idx]
            acc = jnp.zeros((b_size, t_len), dtype=jnp.uint32)
            for lag, prime in zip(ng, p_tuple, strict=True):
                if lag == 0:
                    shifted = tok_u32
                elif lag >= t_len:
                    shifted = jnp.zeros_like(tok_u32)
                else:
                    shifted = jnp.concatenate(
                        [jnp.zeros((b_size, lag), dtype=jnp.uint32), tok_u32[:, : t_len - lag]],
                        axis=1,
                    )
                acc = acc ^ (shifted * jnp.uint32(prime))
            bucket = jnp.remainder(acc, bucket_u32)
            flat_idx = bucket + jnp.uint32(head_idx * layout.n_buckets)
            indices.append(flat_idx.astype(jnp.int32))
            head_idx += 1
    return jnp.stack(indices, axis=-1)


def lookup_engram_bank(token_ids: Array, table: Array, layout: EngramBankLayout) -> Array:
    """Gather causal Engram features `[B, T, d_bank]` from `table`."""
    flat_idx = _hash_indices_jax(token_ids, layout)
    gathered = table[flat_idx]
    return gathered.reshape(token_ids.shape[0], token_ids.shape[1], layout.d_bank)


def lookup_engram_bank_numpy(
    token_ids: np.ndarray[Any, Any],
    table: np.ndarray[Any, Any],
    layout: EngramBankLayout,
) -> np.ndarray[Any, Any]:
    """Host-RAM NumPy reference/offload gather (exact `0.0` parity with JAX)."""
    tok_u32 = token_ids.astype(np.uint32) + np.uint32(1)
    b_size, t_len = tok_u32.shape
    bucket_u32 = np.uint32(layout.n_buckets)
    indices = np.empty((b_size, t_len, layout.total_heads), dtype=np.int32)
    head_idx = 0
    for ng in layout.ngrams:
        for _ in range(layout.n_heads):
            p_tuple = layout.primes[head_idx]
            acc = np.zeros((b_size, t_len), dtype=np.uint32)
            for lag, prime in zip(ng, p_tuple, strict=True):
                if lag == 0:
                    shifted = tok_u32
                elif lag >= t_len:
                    shifted = np.zeros_like(tok_u32)
                else:
                    shifted = np.concatenate(
                        [np.zeros((b_size, lag), dtype=np.uint32), tok_u32[:, : t_len - lag]],
                        axis=1,
                    )
                acc = np.bitwise_xor(acc, shifted * np.uint32(prime))
            bucket = np.remainder(acc, bucket_u32)
            indices[:, :, head_idx] = (bucket + np.uint32(head_idx * layout.n_buckets)).astype(np.int32)
            head_idx += 1
    gathered = table[indices]
    return gathered.reshape(b_size, t_len, layout.d_bank)


def apply_engram_site_gate(
    hidden: Array,
    engram_emb: Array,
    site_params: dict[str, Array],
    bank_gate: Array,
    *,
    eps: float = 1e-6,
) -> Array:
    """Context-gated causal Engram injection delta `[B, T, d_model]`."""
    b_size, t_len, d_model = hidden.shape
    n_rings, d_ring = site_params["norm_h"].shape

    k_r = jnp.einsum("btd,dcr->btcr", engram_emb.astype(hidden.dtype), site_params["w_k"].astype(hidden.dtype))
    v_r = jnp.einsum("btd,dcr->btcr", engram_emb.astype(hidden.dtype), site_params["w_v"].astype(hidden.dtype))
    v_r = v_r * site_params["ring_out_alpha"].astype(hidden.dtype)[None, None, :, None]

    h_norm = ring_rms_norm(hidden, site_params["norm_h"], eps=eps).reshape(b_size, t_len, n_rings, d_ring)
    k_norm = ring_rms_norm(k_r.reshape(b_size, t_len, d_model), site_params["norm_k"], eps=eps).reshape(
        b_size, t_len, n_rings, d_ring
    )

    dot = jnp.sum(h_norm.astype(jnp.float32) * k_norm.astype(jnp.float32), axis=-1, keepdims=True)
    gate = jax.nn.sigmoid(dot / math.sqrt(float(d_ring))).astype(hidden.dtype)
    gated_v = (gate * v_r).reshape(b_size, t_len, d_model)

    # Strictly causal depthwise Conv1d (zero-initialized -> smooth refinement)
    conv_w = site_params["conv_w"].astype(hidden.dtype)  # [K, d_model]
    kernel_size = conv_w.shape[0]
    padded = jnp.pad(gated_v, ((0, 0), (kernel_size - 1, 0), (0, 0)))
    conv_out = jnp.zeros_like(gated_v)
    for k in range(kernel_size):
        conv_out = conv_out + padded[:, k : k + t_len, :] * conv_w[k][None, None, :]
    out = gated_v + jax.nn.silu(conv_out.astype(jnp.float32)).astype(hidden.dtype)
    scale = (site_params["site_alpha"] * bank_gate).astype(hidden.dtype)
    return out * scale
