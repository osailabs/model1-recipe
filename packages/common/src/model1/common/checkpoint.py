"""Canonical, framework-agnostic checkpoint metadata & parameter naming contract.

All training backends (JAX/TPU, JAX/CUDA, JAX/TT-XLA, PyTorch) map weights to and from
these canonical names so runs can migrate across hardware without bespoke glue scripts.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from model1.common.config import BaseConfig

CHECKPOINT_FORMAT_VERSION = "model1.ckpt.v1"
DEFAULT_HF_ORG = "OSAILABS"

# Canonical parameter key templates for standard decoder-only transformer blocks.
CANONICAL_EMBED_KEY = "embed.weight"
CANONICAL_FINAL_NORM_KEY = "final_norm.weight"
CANONICAL_LM_HEAD_KEY = "lm_head.weight"


def canonical_layer_key(layer_idx: int, subkey: str) -> str:
    """Return a canonical transformer layer parameter key."""
    if layer_idx < 0:
        raise ValueError(f"layer_idx must be >= 0, got {layer_idx}")
    return f"layers.{layer_idx}.{subkey}"


@dataclass(frozen=True)
class TensorSpec(BaseConfig):
    """Metadata describing a single tensor in a canonical checkpoint."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    shard_file: str = "model-00000.safetensors"


@dataclass(frozen=True)
class CheckpointManifest(BaseConfig):
    """Framework-agnostic manifest written alongside every canonical checkpoint."""

    format_version: str = CHECKPOINT_FORMAT_VERSION
    model_arch: str = "decoder_transformer"
    step: int = 0
    tokens_seen: int = 0
    source_framework: str = "jax"
    hf_repo_id: str | None = None  # e.g. "OSAILABS/model1-small-base"
    tensors: tuple[TensorSpec, ...] = field(default_factory=tuple)

    def hf_url(self) -> str | None:
        if self.hf_repo_id is None:
            return None
        return f"https://huggingface.co/{self.hf_repo_id}"

    def total_parameters(self) -> int:
        total = 0
        for t in self.tensors:
            size = 1
            for dim in t.shape:
                size *= dim
            total += size
        return total
