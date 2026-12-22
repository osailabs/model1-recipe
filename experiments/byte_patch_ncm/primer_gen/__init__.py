"""5-Pillar Verified STEM-in-Plain-English Synthetic Warming Corpus Generator (RFC 0001)."""

from __future__ import annotations

from experiments.byte_patch_ncm.primer_gen.seeds import (
    PILLAR_WEIGHTS,
    PrimerSeed,
    build_seed_batch,
    sample_seed,
)
from experiments.byte_patch_ncm.primer_gen.verify import (
    MinHashDeduper,
    VerifyResult,
    clean_generated_text,
    verify_document,
)

__all__ = [
    "PILLAR_WEIGHTS",
    "MinHashDeduper",
    "PrimerSeed",
    "VerifyResult",
    "build_seed_batch",
    "clean_generated_text",
    "sample_seed",
    "verify_document",
]
