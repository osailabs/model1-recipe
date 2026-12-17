# Experiment 2: `arch_v2` — Causal Encoder-Decoder + First-Class JEPA World Model

Second architectural exploration for OSAI Labs `model1`, built **JAX-first** for **NVIDIA Blackwell**, **Tenstorrent Blackhole (`p150a`)**, and **Google TPUs**. Decouples deep semantic representation learning (**Strictly-Causal Encoder + EMA-JEPA**) from fast surface-token generation (**Lightweight Causal Decoder reading Shared Cross-KV Memory**).

![Model 1 arch_v2 Architecture](architecture.png)

## Architectural Summary

### 1. Strictly-Causal Encoder with Looped Core Depth (`Pre → Core × R_enc → Coda`)
- **Looped Core Depth ([`model.py`](model.py)):** Loops a shared core stack `R_enc` times (`n_encoder_core > 0`: `Preamble → Core × R_enc → Coda`) with per-pass Block AttnRes queries, contraction scales, and step bias — squeezing deeper multi-pass semantic reasoning out of fewer parameters and less VRAM.
  - **Test-Time Depth Extrapolation Guard (`R > trained_loop_passes`):** Geometric contraction (`loop_extrap_decay`), RMS norm capping (`loop_extrap_norm_cap`), and `O(1)` history-slot replacement let you dial up extra loop passes at inference without divergence.
  - **Zero-Shock Loop Unrolling (`unroll_encoder_loops`):** Clones each core pass and bakes its per-pass adapters into an explicit fixed-depth encoder (and EMA Target Encoder) with `< 1e-5` (float-exact) logit drift when graduating to larger compute budgets.
- **Hybrid Local / Global Causal GQA ([`attention.py`](attention.py)):** Interleaves local sliding-window RoPE (`θ = 10k`, Layer-0 value residual) with global full-causal `p-RoPE` (`θ = 1M`, 25% rotary / 75% NoPE, QK-Norm + scale-free V-Norm, `K=V` sharing). Always strictly causal (`j <= i`), supporting streaming autoregressive pretraining and incremental KV caching with zero prefix recomputation.
- **Block AttnRes + QuatGP Sparse MoE ([`primitives.py`](primitives.py), [`moe.py`](moe.py)):** Depth-wise softmax residuals over completed blocks, Hamilton quaternion-gated routed + shared experts, auxiliary-free `router_bias` load balancing (averaged across loop passes per shared core layer), static-shape `ragged_dot` / `dense_einsum` dispatch, and host-RAM LRU expert offloading (`model1.runtime.offload`).
- **Optional Separable Engram Memory ([`engram.py`](engram.py)):** Bit-identical `uint32` prime-hashed causal bigram/trigram lookup banks injected at early/mid encoder sites (hot-swappable, host-RAM offloadable, zero future leakage).

### 2. Shared Causal Cross-KV Memory Bottleneck (`memory_stride >= 1`)
- Projects the Causal Encoder's final states **once** into a shared Cross-KV cache (`K = V` sharing) read by all decoder layers (zero per-layer cross-KV cache duplication).
- **Strided Causal Compression (`memory_stride = S`):** When `S = 1`, memory slots are token-aligned (`end_pos = 0..T-1`). When `S > 1` (e.g., `S = 4`), completed chunks `[m·S, (m+1)·S)` are causally pooled via learned attentive pooling with strict visibility boundary `end_pos[m] = (m+1)·S - 1 <= t`, shrinking cross-KV cache length by `S×`.
- **Causal Null/Sink Memory Slot (`end_pos = -1`):** Always visible to every query `t >= 0`, guaranteeing zero NaNs even at early positions `t < S - 1` while acting as a clean cross-attention sink.

### 3. Lightweight Causal Decoder (`× L_dec`, Optional Looped Passes `× R_dec`)
- **Fast Local Sliding-Window Self-Attention (`O(W)` KV Cache):** Handles local syntax, exact token copying, and intra-chunk coherence. Supports optional looped decoder passes (`n_decoder_loops > 1`) with per-pass Block AttnRes adapters for deeper token deliberation.
- **Strictly-Causal / Conditional Cross-Attention:** Uses the exact same weights for both:
  1. **Unified Causal LM Mode (`forward_arch_v2`):** Cross-attention mask `mem_end <= t` — every token in a packed sequence receives both next-token LM loss and JEPA loss with exact `0.0` future leakage.
  2. **Conditional Seq2Seq Mode (`forward_arch_v2_seq2seq`):** Encodes prompt once into Shared Cross-KV Memory, then stream-decodes target tokens with full prompt cross-attention and incremental local decoder KV cache.
- **Tied Factorized Ring-Vocab Embeddings & Softcapped LM Head.**

### 4. First-Class JEPA Latent World Model ([`jepa.py`](jepa.py))
- **True Stop-Gradient EMA Target Encoder (`E_ξ`, `jepa_target_mode="ema_encoder"`):** Forward-only EMA copy of the Causal Encoder trunk updated via cosine-ramped `ξ ← τ·ξ + (1 - τ)·θ` (exact `0.0` backprop gradient, zero optimizer state; also supports fast `"ema_projector"` ablation mode).
- **Causal Transformer JEPA Predictor (`P_φ`):** AdaLN-Zero horizon-conditioned causal local self-attention + QuatGP FFN predicting multi-horizon future semantic block targets `[+1..4, +5..12, +13..20)` strictly from `s_ctx[<= t]`.
- **Optional Contiguous Span-Masked JEPA (`jepa_span_mask_ratio > 0`):** Masks contiguous spans in the online encoder with `[JEPA_MASK]` and predicts the unmasked EMA target encoder's latent representations at masked positions.
- **Anti-Collapse Regularization:** Combined Smooth-L1 + cosine alignment loss plus an FP32 17-knot characteristic-function isotropic Gaussian regularizer (`jepa_eff_rank` tracked every step).
- **Zero-Init Latent Plan Bridge (`use_latent_plan_bridge=True`):** Feeds strictly-causal short-horizon predicted latent `Ŝ_next[t]` into the decoder through a zero-initialized residual gate (`plan_gate = 0.0` at Step 0 -> exact `0.0` initial perturbation, smoothly activates during training).
- **Zero-Overhead Serving Detachment (`detach_jepa_for_inference`):** Strips the EMA Target Encoder and training-only JEPA branches cleanly for inference.

## Running Verification & Smoke Training

```bash
# Run all 12 verification gates (V1-V12: causality, null-sink safety, seq2seq cache parity,
# EMA stop-grad isolation, anti-collapse, span-masked JEPA, zero-drift plan bridge,
# looped core depth extrapolation, 0.0-drift loop unrolling, and joint smoke training)
uv run pytest experiments/arch_v2/tests -v

# Run a quick joint LM + JEPA smoke training loop on CPU
uv run python -m experiments.arch_v2.train_smoke --config experiments/arch_v2/configs/tiny_cpu.yaml --steps 12
```
