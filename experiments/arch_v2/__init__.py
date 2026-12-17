"""Experiment 2 (`arch_v2`): Causal Encoder-Decoder + Joint-Embedding Predictive Architecture (JEPA)."""

from experiments.arch_v2.config import ArchV2Config, EngramBankConfig, default_engram_banks
from experiments.arch_v2.model import (
    ArchV2Output,
    detach_jepa_for_inference,
    forward_arch_v2,
    forward_arch_v2_seq2seq,
    init_arch_v2_params,
    unroll_encoder_loops,
)

__all__ = [
    "ArchV2Config",
    "ArchV2Output",
    "EngramBankConfig",
    "default_engram_banks",
    "detach_jepa_for_inference",
    "forward_arch_v2",
    "forward_arch_v2_seq2seq",
    "init_arch_v2_params",
    "unroll_encoder_loops",
]
