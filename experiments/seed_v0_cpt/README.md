# `seed_v0_cpt` — Model 1 Seed-v0 Multimodal Looped MoE + PLE + Vision-Text JEPA

![Model 1 Seed-v0 Multimodal Architecture](architecture.png)

`experiments/seed_v0_cpt/` provides the PyTorch + Triton continued-pretraining (CPT) harness, **Ring-Isolated Per-Layer Embeddings (PLE)**, **Native-Resolution Vision Tower connected via Shared EMA-JEPA**, 64K Rust `tiktoken` tokenizer loader, and **private** Hugging Face checkpoint synchronization for the OSAI Labs **Model 1 Seed-v0** lineage.

## Architecture Summary

- **Ring-Factored Vocabulary & Trunk:** `vocab_size = 65,536` (`n_vocab_rings = 2`, `d_vocab = 128`), trunk width `n_rings = 1, d_ring = 256` with `RingRMSNorm` for exact zero-shock progressive width growth (`grow_width_`).
- **Looped Core Topology:** `Preamble(1) → Core(4) × R(2..4) → Coda(1)` with 4 per-pass Block AttnRes loop adapters, Layer-0 value residual, and fixed-point extrapolation guard (`decay = 0.80, norm_cap = 1.05`).
- **Attention & Sparse MoE:** 2D-RoPE GQA (`4 Q / 2 KV`, `head_dim = 64`), 8-expert top-1 quaternion-gated (`QuatGP`) MoE (`d_exp = 256`) + shared hub (`d_hub = 128`) with auxiliary-free `router_bias` load balancing.
- **Separable Conditional Memory (Engrams + PLE):**
  - **Engram Banks:** `hot_bigram` (`262,812 × 16`) and `gen_trigram` (`787,066 × 16`) causal 63-bit prime-hashed tables injected at sites `[0, 1]` (`p = 0.15` dropout).
  - **Per-Layer Embeddings (PLE, `ple.py`):** Collision-free per-token unigram memory (`65,536 × 6 × d_ple`, single fused gather) with ring-isolated multiplicative gating at every physical layer, zero-shock `alpha_init = 0.0` attach, loop-pass decay guard (`gamma = 0.75`), and strict masking on visual patch tokens (`p = 0.10` dropout).
- **Vision Tower Connected via Shared EMA-JEPA (`vision_jepa.py`):**
  - **Native-Resolution 2D-RoPE ViT (`NativePatchViT`):** Arbitrary aspect-ratio patchification (`patch_size = 16`) + 2D axial RoPE + `2×2` spatial merger (`4×` token compression).
  - **Shared `d_jepa = 192` Semantic Manifold:** Unifies (1) self-supervised **Image I-JEPA** (masked spatial block prediction against EMA Vision Target Encoder), (2) **Bidirectional Vision ↔ Text JEPA** (`P_{V→T}`, `P_{T→V}`, InfoNCE anchor, and joint 17-knot FP32 isotropic Gaussian anti-collapse regularizer), and (3) **Ring-Isolated `VisualToTrunkConnector`** injecting visual tokens into reserved `<|vision_patch|>` slots (`id = 65527`) with exact `0.000e+00` pure-text invariance.

## Private Checkpoint Policy

In-progress checkpoints are stored as pickle-free **SafeTensors + JSON** in the **private** Hugging Face repository `OSAILABS/model1-seed-ckpt` (`private=True` enforced by `hf_sync.py`) for cross-system syncing across Blackwell GPUs, Tenstorrent `p150a`, and TPUs. Checkpoints are only promoted to a public base repository when a complete base milestone is finalized.

## Blackwell (`sm_120`) Kernel Suite & Benchmarks

Core fused Triton kernels live in `packages/kernels/src/model1/kernels/triton/` (with float64 NumPy references in `packages/kernels/src/model1/kernels/reference/` and strict `assert_parity` checks), delivering a **4.27×–5.12×** training compute multiplier and **~16.7 GB** peak VRAM reduction on **NVIDIA RTX PRO 6000 Blackwell** (`188` SMs, `sm_120`):

| Regime (`R=2`, PLE + 2 Engram Banks + Muon/AdamW) | Baseline | Optimized (BF16 Exact) | Optimized (`--fp8-lm-head`, `0.99999` grad cos) | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: |
| **`d=256` (1-ring), `B=128, T=512`** | `475.5 ms` (`137.9k tok/s`) | **`111.2 ms` (`589.1k tok/s`, `4.27×`)** | **`92.8 ms` (`706.4k tok/s`, `5.12×`)** | `30.4 → 13.7 GB` (`-16.7 GB`) |
| **`d=512` (2-ring), `B=64, T=512`** | `350.7 ms` (`92.2k tok/s`) | **`94.3–101.6 ms` (`323k–347k tok/s`, `3.7×`)** | **`85.6–92.5 ms` (`354k–383k tok/s`, `4.1×`)** | `27.9 → 11.8 GB` (`-16.2 GB`) |
| **Multimodal Vision-JEPA (`B=64, 256px, T=194`)** | `180.8 ms` (`354.1 img/s`) | **`105.8 ms` (`605.1 img/s`, `1.71×`)** | **`102.4 ms` (`625.3 img/s`, `1.77×`)** | `9.36 GB` |

Key kernels:
- **Zero-HBM Cut Cross-Entropy (`cut_cross_entropy.py`):** Register-hoisted Tensor Core online-LSE + zero-atomic backward with exact `-20.0` sparse-tile skip (`3.3×` BF16 / `5.0×–8.6×` Blackwell FP8 @ `0.99999` gradient cosine).
- **Direct-Source `BlockAttnRes` (`block_attn_res.py`):** Eliminates `torch.stack` copies and `k_norm` materialization (`11.85×` op speedup, `-12.8 GB` VRAM).
- **SM-Saturated 2D-Tiled `RingRMSNorm` (`ring_rmsnorm.py`)** (`5.97×`), **Coalesced `QuatSwiGLU`/`SwiGLU`/`RMSNormSiLU` (`activations.py`)**, **Single-Launch 1D/2D `RoPE` (`rope.py`)**, **Zero-Atomic MoE `scatter_scale_add` (`moe.py`)**, **Zero-Transpose Engram Gate + Causal DWConv1d (`engram.py`)**, and **Fused `baddbmm` Muon + `_fused_adamw_` (`optim.py`)**.

## Quickstart (Blackwell GPU)

```bash
# Verify all 8 Triton kernel families (FP32, BF16, FP8, NumPy FP64 parity) + benchmark
python3 experiments/seed_v0_cpt/bench_kernels.py --profile

# Baseline held-out evaluation across OSAILABS/model1-pretrain-{math,code,web,science}
python -m experiments.seed_v0_cpt.train_cpt \
  --seed-tag seed-v0-rl \
  --eval-only

# Continued pretraining with zero-shock PLE + joint EMA-JEPA + FP8 Cut Cross-Entropy + private HF sync
python -m experiments.seed_v0_cpt.train_cpt \
  --seed-tag seed-v0-rl \
  --run-tag cpt-v1-ple-1b \
  --target-tokens 1000000000 \
  --batch-size 128 \
  --attach-ple --ple-dim 64 \
  --use-jepa \
  --fp8-lm-head \
  --hf-push-every 2000
```
