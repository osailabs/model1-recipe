"""Deterministic exact + MinHash LSH fuzzy deduplication for the corpus sluice box."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

import numpy as np

from model1.common.config import BaseConfig

_WS_RE = re.compile(r"\s+")
_MERSENNE_61 = (1 << 61) - 1
_U32_MASK = 0xFFFFFFFF


def normalize_for_dedup(text: str) -> str:
    """Canonical whitespace + lowercase normalization used for exact & fuzzy dedup."""
    return _WS_RE.sub(" ", text.strip().lower())


def exact_text_hash(text: str) -> bytes:
    """16-byte BLAKE2b digest of normalized text for low-memory exact dedup."""
    return hashlib.blake2b(normalize_for_dedup(text).encode("utf-8"), digest_size=16).digest()


@dataclass(frozen=True)
class DedupConfig(BaseConfig):
    """Configuration for exact + MinHash LSH near-duplicate filtering."""

    enable_exact: bool = True
    enable_near_dedup: bool = True
    shingle_words: int = 5
    num_perm: int = 64
    num_bands: int = 16  # rows_per_band = num_perm // num_bands = 4 (~0.75-0.85 Jaccard threshold)
    seed: int = 42

    def __post_init__(self) -> None:
        if self.num_perm <= 0 or self.num_bands <= 0:
            raise ValueError("num_perm and num_bands must be > 0")
        if self.num_perm % self.num_bands != 0:
            raise ValueError(
                f"num_perm ({self.num_perm}) must be divisible by num_bands ({self.num_bands})"
            )


class ExactDeduplicator:
    """In-memory exact deduplicator storing 16-byte normalized text hashes."""

    def __init__(self) -> None:
        self._seen: set[bytes] = set()

    def is_duplicate(self, text: str) -> bool:
        h = exact_text_hash(text)
        if h in self._seen:
            return True
        self._seen.add(h)
        return False

    def __len__(self) -> int:
        return len(self._seen)


class MinHashLSHDeduplicator:
    """Pure NumPy deterministic MinHash LSH near-duplicate filter (zero external deps)."""

    def __init__(self, cfg: DedupConfig) -> None:
        self.cfg = cfg
        self.rows_per_band = cfg.num_perm // cfg.num_bands
        rng = np.random.default_rng(cfg.seed)
        # Random odd multipliers & offsets in uint64 for universal hashing mod 2^32 - 5 (prime)
        self._prime = np.uint64(4294967291)
        self._a = rng.integers(1, int(self._prime), size=(cfg.num_perm,), dtype=np.uint64)
        self._b = rng.integers(0, int(self._prime), size=(cfg.num_perm,), dtype=np.uint64)
        self._buckets: list[set[bytes]] = [set() for _ in range(cfg.num_bands)]

    def _shingle_hashes(self, text: str) -> np.ndarray:
        norm = normalize_for_dedup(text)
        words = norm.split(" ")
        k = self.cfg.shingle_words
        if len(words) < k:
            shingles = [norm]
        else:
            shingles = [" ".join(words[i : i + k]) for i in range(len(words) - k + 1)]
        hashes = np.empty((len(shingles),), dtype=np.uint64)
        for i, sh in enumerate(shingles):
            digest = hashlib.blake2b(sh.encode("utf-8"), digest_size=4).digest()
            hashes[i] = int.from_bytes(digest, "little")
        return hashes

    def signature(self, text: str) -> np.ndarray:
        """Compute deterministic MinHash signature `[num_perm]` (uint32)."""
        sh = self._shingle_hashes(text)
        # Vectorized (a * x + b) mod prime -> take minimum over shingles per permutation
        vals = (sh[:, None] * self._a[None, :] + self._b[None, :]) % self._prime
        return np.min(vals, axis=0).astype(np.uint32)

    def is_duplicate(self, text: str) -> bool:
        sig = self.signature(text)
        r = self.rows_per_band
        band_keys = [
            sig[b * r : (b + 1) * r].tobytes() for b in range(self.cfg.num_bands)
        ]
        is_dup = any(key in self._buckets[b] for b, key in enumerate(band_keys))
        if not is_dup:
            for b, key in enumerate(band_keys):
                self._buckets[b].add(key)
        return is_dup


class SluiceDeduplicator:
    """Two-stage deduplicator combining exact BLAKE2b hashing with MinHash LSH near-dedup."""

    def __init__(self, cfg: DedupConfig) -> None:
        self.cfg = cfg
        self.exact = ExactDeduplicator() if cfg.enable_exact else None
        self.near = MinHashLSHDeduplicator(cfg) if cfg.enable_near_dedup else None
        self.exact_dups = 0
        self.near_dups = 0
        self.unique_kept = 0

    def check_and_add(self, text: str) -> tuple[bool, str]:
        """Return `(is_duplicate, reason)` where reason is '' | 'exact' | 'near'."""
        if self.exact is not None and self.exact.is_duplicate(text):
            self.exact_dups += 1
            return True, "exact"
        if self.near is not None and self.near.is_duplicate(text):
            self.near_dups += 1
            return True, "near"
        self.unique_kept += 1
        return False, ""
