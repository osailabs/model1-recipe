"""Separable Modular Conditional Memory (Engram Banks) in pure JAX.

Key properties:
  1. Strict causality (0.0 future token leakage):
       - Deterministic multi-head prime hashing over causal n-gram offsets (e.g. bigram (0,1),
         trigram (0,1,2)) left-padded with 0 for t < offset.
       - Uses exact 32-bit unsigned (`uint32`) SplitMix/Murmur finalizer arithmetic so hash indices
         are bit-identical across CPU, Blackwell CUDA, Google TPU (no x64 required), Tenstorrent
         TT-XLA, and host-CPU NumPy offload!
       - Causal depthwise Conv1d (left-padded by `k - 1`, zero-init weights) inside each site gate.
  2. Ring-isolated zero-shock width growth:
       - `EngramSiteGate` uses `ring_rms_norm` and per-ring scales (`gamma_k`, `alpha_v`, `conv_alpha`),
         guaranteeing 0.0 Step-0 drift when expanding trunk width.
  3. Separable & host-RAM offloadable:
       - Bank lookup tables live in their own pytree branch (`engram_tables`) so they can be saved/loaded
         as standalone SafeTensors artifacts, hot-swapped, dropped out during training via fixed-shape
         `bank_gates [n_banks]`, or offloaded to host NumPy RAM with exact 0.0 numerical parity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from experiments.arch_v1.config import EngramBankConfig
from experiments.arch_v1.primitives import ring_rms_norm

Array = jax.Array

# Odd 32-bit mixing constants (exact in uint32 across all accelerators without x64)
_HASH_MULTS_U32: tuple[int, ...] = (
    0x9E3779B1,
    0x85EBCA6B,
    0xC2B2AE35,
    0x27D4EB2F,
    0x165667B1,
    0x9FB21C65,
)


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def _next_prime(n: int) -> int:
    c = max(2, int(n))
    if c % 2 == 0 and c > 2:
        c += 1
    while not _is_prime(c):
        c += 2
    return c


@dataclass(frozen=True)
class EngramBankLayout:
    """Static prime-bucket layout computed deterministically from `EngramBankConfig`."""

    spec: EngramBankConfig
    primes: tuple[int, ...]
    offsets: tuple[int, ...]
    pattern_ids: tuple[int, ...]
    head_seeds: tuple[int, ...]
    total_buckets: int
    max_offset: int


def build_engram_layout(spec: EngramBankConfig) -> EngramBankLayout:
    """Compute distinct prime bucket sizes and contiguous table offsets for every hash head."""
    primes: list[int] = []
    offsets: list[int] = []
    pattern_ids: list[int] = []
    head_seeds: list[int] = []

    cur_off = 0
    cursor = spec.n_buckets
    h_global = 0
    for pi, _pat in enumerate(spec.ngrams):
        for _hi in range(spec.n_heads):
            p = _next_prime(cursor)
            primes.append(p)
            offsets.append(cur_off)
            pattern_ids.append(pi)
            salt = ((spec.seed_offset + 1) * 0x517CC1B7 + (h_global + 1) * 0x9E3779B1) & 0xFFFFFFFF
            head_seeds.append(salt)
            cur_off += p
            cursor = p + 97
            h_global += 1

    max_offset = max(max(pat) for pat in spec.ngrams)
    return EngramBankLayout(
        spec=spec,
        primes=tuple(primes),
        offsets=tuple(offsets),
        pattern_ids=tuple(pattern_ids),
        head_seeds=tuple(head_seeds),
        total_buckets=cur_off,
        max_offset=max_offset,
    )


def compute_hash_indices_jax(token_ids: Array, layout: EngramBankLayout) -> Array:
    """Vectorized causal uint32 multi-head prime hashing -> int32 indices `[B, T, total_heads]`."""
    t_len = token_ids.shape[1]
    x = token_ids.astype(jnp.uint32)

    shifts: list[Array] = [x]
    for o in range(1, layout.max_offset + 1):
        if o >= t_len:
            shifts.append(jnp.zeros_like(x))
        else:
            pad_left = jnp.zeros((x.shape[0], o), dtype=jnp.uint32)
            shifts.append(jnp.concatenate([pad_left, x[:, :-o]], axis=1))

    pat_hashes: list[Array] = []
    m4 = jnp.uint32(_HASH_MULTS_U32[4])
    for pat in layout.spec.ngrams:
        acc = jnp.zeros_like(x)
        for slot_i, off in enumerate(pat):
            # Shift token id by +1 so token 0 differs cleanly from causal left-padding (0)
            tok = shifts[off] + jnp.uint32(1)
            mult = jnp.uint32(_HASH_MULTS_U32[slot_i % len(_HASH_MULTS_U32)])
            acc = jnp.bitwise_xor(acc, tok * mult)
        acc = jnp.bitwise_xor(acc, jnp.right_shift(acc, jnp.uint32(16))) * m4
        acc = jnp.bitwise_xor(acc, jnp.right_shift(acc, jnp.uint32(13)))
        pat_hashes.append(acc)

    head_indices: list[Array] = []
    for h_i, pi in enumerate(layout.pattern_ids):
        h_base = pat_hashes[pi]
        seed = jnp.uint32(layout.head_seeds[h_i])
        mult_h = jnp.uint32(_HASH_MULTS_U32[(h_i + 1) % len(_HASH_MULTS_U32)])
        z = jnp.bitwise_xor(h_base, seed) * mult_h
        z = jnp.bitwise_xor(z, jnp.right_shift(z, jnp.uint32(15)))
        bucket = jnp.remainder(z, jnp.uint32(layout.primes[h_i])) + jnp.uint32(layout.offsets[h_i])
        head_indices.append(bucket.astype(jnp.int32))

    return jnp.stack(head_indices, axis=-1)


def compute_hash_indices_numpy(token_ids: np.ndarray, layout: EngramBankLayout) -> np.ndarray:
    """Bit-exact host-CPU NumPy counterpart of `compute_hash_indices_jax` for offloaded cold tables."""
    x = np.asarray(token_ids, dtype=np.uint32)
    b_size, t_len = x.shape

    shifts: list[np.ndarray] = [x]
    for o in range(1, layout.max_offset + 1):
        if o >= t_len:
            shifts.append(np.zeros_like(x))
        else:
            pad_left = np.zeros((b_size, o), dtype=np.uint32)
            shifts.append(np.concatenate([pad_left, x[:, :-o]], axis=1))

    pat_hashes: list[np.ndarray] = []
    m4 = np.uint32(_HASH_MULTS_U32[4])
    with np.errstate(over="ignore"):
        for pat in layout.spec.ngrams:
            acc = np.zeros_like(x)
            for slot_i, off in enumerate(pat):
                tok = shifts[off] + np.uint32(1)
                mult = np.uint32(_HASH_MULTS_U32[slot_i % len(_HASH_MULTS_U32)])
                acc = np.bitwise_xor(acc, tok * mult)
            acc = np.bitwise_xor(acc, np.right_shift(acc, np.uint32(16))) * m4
            acc = np.bitwise_xor(acc, np.right_shift(acc, np.uint32(13)))
            pat_hashes.append(acc)

        head_indices: list[np.ndarray] = []
        for h_i, pi in enumerate(layout.pattern_ids):
            h_base = pat_hashes[pi]
            seed = np.uint32(layout.head_seeds[h_i])
            mult_h = np.uint32(_HASH_MULTS_U32[(h_i + 1) % len(_HASH_MULTS_U32)])
            z = np.bitwise_xor(h_base, seed) * mult_h
            z = np.bitwise_xor(z, np.right_shift(z, np.uint32(15)))
            bucket = np.remainder(z, np.uint32(layout.primes[h_i])) + np.uint32(layout.offsets[h_i])
            head_indices.append(bucket.astype(np.int32))

    return np.stack(head_indices, axis=-1)


def init_engram_bank_params(
    key: Array,
    spec: EngramBankConfig,
    n_rings: int,
    d_ring: int,
    n_sites: int,
) -> tuple[Array, list[dict[str, Array]]]:
    """Initialize `(table, site_gates)` for a single separable Engram bank."""
    layout = build_engram_layout(spec)
    k_tab, *site_keys = jax.random.split(key, n_sites + 1)

    table = jax.random.normal(k_tab, (layout.total_buckets, spec.d_head), dtype=jnp.float32) * 0.02
    site_gates: list[dict[str, Array]] = []
    d_bank = spec.d_bank

    for sk in site_keys:
        kk, kv = jax.random.split(sk, 2)
        wk = jax.random.normal(kk, (n_rings, d_bank, d_ring), dtype=jnp.float32) / math.sqrt(float(d_bank))
        wv = jax.random.normal(kv, (n_rings, d_bank, d_ring), dtype=jnp.float32) * 0.02
        site_gates.append(
            {
                "h_norm": jnp.ones((n_rings, d_ring), dtype=jnp.float32),
                "k_norm": jnp.ones((n_rings, d_ring), dtype=jnp.float32),
                "u_norm": jnp.ones((n_rings, d_ring), dtype=jnp.float32),
                "wk": wk,
                "wv": wv,
                # Zero-init causal depthwise Conv1d residual kernel: [kernel_size, n_rings, d_ring]
                "dwconv": jnp.zeros((spec.conv_kernel, n_rings, d_ring), dtype=jnp.float32),
                "gamma_k": jnp.ones((n_rings,), dtype=jnp.float32),
                "alpha_v": jnp.ones((n_rings,), dtype=jnp.float32),
                "conv_alpha": jnp.ones((n_rings,), dtype=jnp.float32),
                "site_alpha": jnp.array(spec.alpha_init, dtype=jnp.float32),
            }
        )
    return table, site_gates


def lookup_engram_bank(token_ids: Array, table: Array, layout: EngramBankLayout) -> Array:
    """Gather multi-head causal n-gram embeddings `[B, T, d_bank]` on accelerator."""
    h_idx = compute_hash_indices_jax(token_ids, layout)
    gathered = table[h_idx]  # [B, T, total_heads, d_head]
    return gathered.reshape(token_ids.shape[0], token_ids.shape[1], layout.spec.d_bank)


def lookup_engram_bank_host_offload(
    token_ids: np.ndarray,
    table_host: np.ndarray,
    layout: EngramBankLayout,
) -> Array:
    """Host-RAM offloaded lookup returning a JAX array with exact 0.0 parity vs device lookup."""
    h_idx = compute_hash_indices_numpy(token_ids, layout)
    gathered = table_host[h_idx]
    b_size, t_len = token_ids.shape
    return jnp.asarray(gathered.reshape(b_size, t_len, layout.spec.d_bank))


def apply_engram_site_gate(
    h: Array,
    e_bank: Array,
    gate_params: dict[str, Array],
    bank_gate_scale: Array,
    eps: float = 1e-6,
) -> Array:
    """Context-gated conditional memory injection with strict causal depthwise smoothing.

    Guarantees exact 0.0 output if `site_alpha == 0` or `bank_gate_scale == 0`,
    and exact 0.0 drift on existing rings when new width rings have `gamma_k=alpha_v=conv_alpha=0`.
    """
    b_size, t_len, _ = h.shape
    orig_dtype = h.dtype
    n_rings, d_ring = gate_params["h_norm"].shape
    e_in = e_bank.astype(orig_dtype)

    # Ring-isolated RMSNorm on h
    hn = ring_rms_norm(h, gate_params["h_norm"], eps=eps).reshape(b_size, t_len, n_rings, d_ring)

    # Key & Value projections per ring: [B, T, n_rings, d_ring]
    k_r = jnp.einsum("bti,cid->btcd", e_in, gate_params["wk"].astype(orig_dtype))
    kn = ring_rms_norm(k_r.reshape(b_size, t_len, n_rings * d_ring), gate_params["k_norm"], eps=eps)
    kn = kn.reshape(b_size, t_len, n_rings, d_ring)

    gk = gate_params["gamma_k"].astype(jnp.float32)[None, None, :, None]
    dot = jnp.sum(hn.astype(jnp.float32) * kn.astype(jnp.float32) * gk, axis=(-2, -1))
    dot = dot / math.sqrt(float(d_ring))
    ctx_gate = jax.nn.sigmoid(dot).astype(orig_dtype)[..., None, None]  # [B, T, 1, 1]

    v_r = jnp.einsum("bti,cid->btcd", e_in, gate_params["wv"].astype(orig_dtype))
    av = gate_params["alpha_v"].astype(orig_dtype)[None, None, :, None]
    u_r = ctx_gate * v_r * av  # [B, T, n_rings, d_ring]

    # Strict causal depthwise Conv1d (left-padded by kernel_size - 1 -> 0.0 future leakage)
    un = ring_rms_norm(u_r.reshape(b_size, t_len, n_rings * d_ring), gate_params["u_norm"], eps=eps)
    kernel_size = gate_params["dwconv"].shape[0]
    dw_w = gate_params["dwconv"].reshape(kernel_size, n_rings * d_ring).astype(orig_dtype)
    # Use lax.conv_general_dilated with NWC layout & feature_group_count = n_rings * d_ring
    # Kernel shape for WIO depthwise: [kernel_size, 1, C]
    conv_raw = jax.lax.conv_general_dilated(
        lhs=un,
        rhs=dw_w[:, None, :],
        window_strides=(1,),
        padding=((kernel_size - 1, 0),),
        dimension_numbers=("NWC", "WIO", "NWC"),
        feature_group_count=n_rings * d_ring,
    )
    ca = gate_params["conv_alpha"].astype(orig_dtype)[None, None, :, None]
    c_r = jax.nn.silu(conv_raw.astype(jnp.float32)).astype(orig_dtype).reshape(
        b_size, t_len, n_rings, d_ring
    ) * ca

    scale = (gate_params["site_alpha"].astype(orig_dtype) * bank_gate_scale.astype(orig_dtype))
    out = (u_r + c_r).reshape(b_size, t_len, n_rings * d_ring) * scale
    return out.astype(orig_dtype)


def save_engram_bank_npz(
    path: Path,
    spec: EngramBankConfig,
    table: Array,
    site_gates: list[dict[str, Array]],
) -> None:
    """Save a separable Engram bank as a standalone `.npz` artifact."""
    arrays: dict[str, Any] = {
        "spec_yaml": np.array(spec.to_yaml()),
        "n_sites": np.array(len(site_gates), dtype=np.int32),
        "table": np.asarray(table),
    }
    for s_idx, sg in enumerate(site_gates):
        for k, v in sg.items():
            arrays[f"site_{s_idx}__{k}"] = np.asarray(v)
    np.savez(path, **arrays)


def load_engram_bank_npz(path: Path) -> tuple[EngramBankConfig, Array, list[dict[str, Array]]]:
    """Load a standalone separable Engram bank saved by `save_engram_bank_npz`."""
    data = np.load(path, allow_pickle=False)
    spec = EngramBankConfig.from_yaml(str(data["spec_yaml"].item()))
    n_sites = int(data["n_sites"].item())
    table = jnp.asarray(data["table"])
    site_gates: list[dict[str, Array]] = [{} for _ in range(n_sites)]
    for key in data.files:
        if key.startswith("site_"):
            prefix, param_name = key.split("__", 1)
            s_idx = int(prefix.split("_", 1)[1])
            site_gates[s_idx][param_name] = jnp.asarray(data[key])
    return spec, table, site_gates
