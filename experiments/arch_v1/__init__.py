"""OSAI Labs Model 1 — Architecture Experiment v1 (`arch_v1`).

JAX-first experimental architecture combining:
  - Hybrid Local/Global Attention (5:1 sliding-window + p-RoPE + QK/V-Norm + global K=V)
  - Block Attention Residuals (depth-wise softmax aggregation over block representations)
  - Sparse MoE with Quaternion-Gated Experts (`quat_gp`), shared expert, and auxiliary-free balancing
  - Separable Modular Engram Conditional Memory Banks (causal multi-head prime hashing, host-offloadable)
  - Config-gated Looped Core Depth (with fixed-point extrapolation & zero-shock unrolling)
  - Config-gated Cross-KV Multi-Token Prediction (MTP) Drafter (with optional clustered top-k vocab head)
  - Config-gated Hierarchical Multi-Block Latent Predictor + Isotropic Anti-Collapse Regularizer
  - Zero-Shock Progressive Growth Operators (width, depth, vocab rank, head groups)
  - Batched Muon + AdamW Optimizer with WSD Schedule
"""

from experiments.arch_v1.config import ArchV1Config

__all__ = ["ArchV1Config"]
