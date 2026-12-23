"""Deep full-repository `openai/math` -> Digestible Primer Corpus pipeline (Apache-2.0).

Extracts all 381 result families, 756 manuscripts, 26K+ sections, 24K+ theorems/lemmas/proofs,
Lean-4 formalization verification flags, companion Python scripts, and abridged reasoning traces
from `https://github.com/openai/math`, then distills them into high-`ic_drop`, plain-English
primer corpora (`T0/T1/T2`) via Blackwell vLLM with deterministic verification, MinHash LSH
near-deduplication, and `OSAILABS/model1-quality-classifier-v1` auditing.
"""

from __future__ import annotations

__all__ = [
    "extract",
    "generate",
    "prompts",
]
