"""Model 1 Primer v2 — Multi-Family Grokkable Stories, Rich Thought Modes & Frontier Math Distillation.

Designed for controlled Blackwell A/B experimentation on non-NCM `SeedV0Model` (Arm A2:
OSAI-Softmax + Gaussian-Lens FlashAttention + PLE + Engrams) before scaling the winning
recipe into `OSAILABS/model1-primer-v2`.
"""

from experiments.primer_v2.grok_circuits import (
    GROK_FAMILIES,
    build_grok_seed,
    build_grok_seed_batch,
)
from experiments.primer_v2.thought_modes import (
    THOUGHT_PILLARS,
    build_thought_seed,
    build_thought_seed_batch,
)

__all__ = [
    "GROK_FAMILIES",
    "THOUGHT_PILLARS",
    "build_grok_seed",
    "build_grok_seed_batch",
    "build_thought_seed",
    "build_thought_seed_batch",
]
