# Experiment 1: `arch_v1` — Hybrid Sparse MoE + Conditional Memory + Progressive Growth

First architectural exploration for OSAI Labs `model1`, built **JAX-first** with static-shape XLA lowering across **NVIDIA Blackwell**, **Tenstorrent Blackhole (`p150a`)**, and **Google TPUs**.

![Model 1 arch_v1 Architecture](architecture.png)

## Architectural Summary

### Core Backbone
1. **Hybrid Local / Global Attention ([`attention.py`](attention.py)):**
   - Interleaves local sliding-window layers (full standard RoPE, `θ = 10k`) with global full-attention layers (`5:1` ratio; final layer always global) using **Proportional RoPE** (`p-RoPE`, `θ = 1M`, 25% rotary + 75% NoPE tail), wider global `head_dim`, **QK-Norm + scale-free V-Norm** with unity scaling, and **global K=V sharing**.
   - Optional **Layer-0 Value Residual** (`use_value_residual=True`) blends early value features across local layers and loop passes.
2. **Block Attention Residuals ([`primitives.py`](primitives.py)):**
   - Replaces static residual accumulation with depth-wise softmax attention over completed block states using zero-initialized, ring-isolated pseudo-queries (`O(N_blocks · d)` memory).
3. **Sparse MoE with Quaternion-Gated Experts & Auxiliary-Free Balancing ([`moe.py`](moe.py)):**
   - Top-`k` routed experts + always-active shared expert using variance-preserving **Hamilton quaternion gating** (`0.5 · quat_mul(silu(gate), up)`, `mlp_mode="quat_gp"`) — zero extra parameters and zero extra GEMMs relative to `swiglu` (which remains available as a toggle).
   - Bounded cosine-normalized ring router (`sum(|beta_c|) <= router_temp_cap`) paired with **auxiliary-free load balancing** (`router_bias` updated cleanly after each step with zero LM gradient distortion).
   - Static-shape `jax.lax.ragged_dot` grouped dispatch (plus a bit-clean `dense_einsum` backend toggle for compilers that prefer dense ops).
4. **Separable Modular Engram Conditional Memory ([`engram.py`](engram.py)):**
   - Deterministic `uint32` multi-head prime-hashed causal N-gram lookup tables (`hot` bigrams + `cold` trigrams), bit-identical across CPU, CUDA, TPU, Tenstorrent TT-XLA, and host-CPU NumPy offload without requiring `x64`.
   - Injected at early/mid trunk sites via context-aware sigmoid gating + zero-init causal depthwise `Conv1d`. Tables live in an isolated `engram_tables` pytree branch for standalone export, hot-swapping, bank-dropout training, and zero-drift host-RAM offloading.

### Config-Gated Ablation Modules
- **Looped Core Depth ([`model.py`](model.py)):** Set `n_core > 0` (`Preamble -> Core × R -> Coda`) with per-pass Block AttnRes queries, step bias, fixed-point extrapolation guard for `R > trained_loop_passes`, and exact zero-drift `unroll_loops()`.
- **Cross-KV Multi-Token Prediction Drafter ([`mtp.py`](mtp.py)):** Set `use_mtp=True` for a lightweight transformer drafter that cross-attends directly to the main model's final global KV cache (zero MTP prefill), with an optional Clustered Top-K vocab head (`mtp_use_clustered_head=True`).
- **Hierarchical Multi-Block Latent Auxiliary Head ([`latent_head.py`](latent_head.py)):** Set `use_latent_head=True` for action-free multi-horizon future semantic block prediction against a stop-gradient EMA target projector + FP32 17-knot characteristic-function isotropic Gaussian anti-collapse regularizer (zero inference cost when detached).
- **Zero-Shock Progressive Growth ([`growth.py`](growth.py)):** Exact `0.0` Step-0 logit drift across width (`grow_width`), depth (`grow_depth`), vocabulary rank (`grow_vocab_rank`), attention head groups (`grow_head_groups`), and loop unrolling (`unroll_loops`).
- **Batched Muon + AdamW + WSD ([`optim.py`](optim.py)):** Partitioned Optax pipeline applying Newton-Schulz orthogonalized Muon to 2D+ trunk matrices and dedicated-LR AdamW to embeddings, Engram tables, growth gates, and norms.

## Running Verification & Smoke Training

```bash
# Install JAX CPU stack + dev tools (or jax-cuda / jax-tpu on accelerators)
uv sync --extra jax-cpu --extra dev

# Run all 10 mathematical & systems verification gates (G1-G10)
uv run pytest experiments/arch_v1/tests

# Run a quick smoke training loop on CPU
uv run python -m experiments.arch_v1.train_smoke --config experiments/arch_v1/configs/tiny_cpu.yaml --steps 15
```
