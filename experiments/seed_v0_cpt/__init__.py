"""OSAI Labs Model 1 Seed-v0 Continued Pretraining (CPT) & Private Checkpoint Sync.

Implements the ring-factored looped MoE + Separable Engram + Multi-Span EMA-JEPA
seed architecture with SafeTensors serialization, private Hugging Face checkpoint
synchronization, and streaming continued pretraining over curated `OSAILABS` shards.
"""

from __future__ import annotations

__all__ = ["__version__"]
__version__ = "0.1.0"
