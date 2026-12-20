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

## Blackwell (`sm_120`) End-to-End Compute Multiplier Stack

All 13 custom Triton kernel families live in `packages/kernels/src/model1/kernels/triton/` (registered as zero-graph-break `torch.library.custom_op`s with `@register_fake` + `@register_autograd`, paired with float64 NumPy references in `packages/kernels/src/model1/kernels/reference/` and strict `assert_parity` checks).

### 1. Controlled Real-Data Iso-Wallclock & Iso-Token A/B Proof (`NVIDIA RTX PRO 6000 Blackwell`)

Starting from identical real `seed-v0-rl` + zero-shock PLE (`d_ple=64`, Step-0 held-out 4-domain R2 loss `2.7864`, BPB `1.2626`) on `OSAILABS/model1-pretrain-{math,code,web,science}` (`B=128, T=512, R=2`, `90s` pure training wallclock per arm, exact BF16 Cut Cross-Entropy):

| Controlled Arm (`90s` wallclock, `B=128, T=512`) | Throughput (`tok/s`) | Tokens in `90s` | Peak VRAM | Loss @ `10.3M` tok *(iso-tok)* | **Final Loss / BPB @ `90s`** | Effective Multiplier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 1: Baseline** *(Eager PyTorch + NS-5 + Naive)* | `114.1k` | `10.29M` | `42.27 GB` | `2.2455` (`90.2s`) | `2.2455` / `1.0520` | `1.00×` |
| **Arm 2: Systems Only** *(Triton + CUDA Graphs + Exact BF16 CCE)* | **`663.2k`** (`5.81×`) | `59.97M` | **`12.14 GB`** (`-30.1 GB`) | `2.2507` (`15.5s`) | `2.1058` / `0.9857` | **`5.81×`** *(systems)* |
| **Arm 3: Full Compute Stack** *(+ PolarExpress + CautiousWD + BestFit + EOD-Mask + FlexDocMask)* | **`640.7k`** (`5.62×`) | `57.67M` | **`12.73 GB`** (`-29.5 GB`) | **`2.1503`** (`-0.100` nats!) | **`2.0209` / `0.9418`** | **`17.4×`** *(5.62× sys × 3.10× sample eff.)* |
| **Arm 4: Full Stack + Zero-Shock MTP-1** *(no FlexDocMask, `w=0.3`)* | `449.5k` (`3.94×`) | `40.63M` | `12.68 GB` | `2.1715` | `2.0745` / `0.9670` | `~9.1×` |

- **3.10× Algorithmic + Data Sample Efficiency:** Arm 3 reaches `loss = 2.1013` (`bpb = 0.9802`) in just **`19.33M` tokens (`30.2s`)**, beating Arm 2's entire **`59.97M`-token (`90.4s`)** run (`2.1058`), and wins across all 4 held-out domains (`math 2.660`, `code 1.249`, `web 2.086`, `science 2.089`).
- **LM-Head Precision Finding (matches DeepSeek-V3):** Exact BF16 Cut Cross-Entropy matches reference PyTorch to `+0.003` nats over 30 real CPT steps (`3.1368` vs `3.1401`) and is the default; per-tensor `--fp8-lm-head` hits `877.2k tok/s` (`6.36×`) on synthetic/flat logits but drifts on sharp trained 65K-vocab logits (`p_tgt ≈ 0.95+`), so keep exact BF16 Cut CE enabled for production CPT.

### 2. Micro-Regime Throughput Peaks (`NVIDIA RTX PRO 6000 Blackwell`, `188` SMs)

| Regime (`R=2`, PLE + 2 Engram Banks + Muon/AdamW) | Baseline | Optimized (BF16 Exact + CUDA Graphs) | Peak (`--fp8-lm-head` synthetic) | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: |
| **`d=256` (1-ring), `B=128, T=512`** | `475.5 ms` (`137.8k tok/s`) | **`93.7 ms` (`699.7k tok/s`, `5.08×`)** | `74.7 ms` (`877.2k tok/s`, `6.36×`) | `30.4 → 12.7 GB` (`-17.7 GB`) |
| **`d=512` (2-ring), `B=64, T=512`** | `350.7 ms` (`93.4k tok/s`) | **`77.2 ms` (`424.7k tok/s`, `4.55×`)** | `62.7 ms` (`523.1k tok/s`, `5.60×`) | `28.0 → 10.8 GB` (`-17.2 GB`) |
| **CPT + Multi-Span EMA-JEPA (`B=128, T=512`)** | `~590 ms` (`~111k tok/s`) | **`~135 ms`** *(0 graph breaks)* | `113.4 ms` (`577.8k tok/s`) | `~42 → 16.7 GB` (`-8.2 GB` vs eager) |
| **Multimodal Vision-JEPA (`B=64, 256px, T=194`)** | `180.8 ms` (`354.1 img/s`) | **`105.8 ms` (`605.1 img/s`, `1.71×`)** | `102.4 ms` (`625.3 img/s`, `1.77×`) | `9.36 GB` |

Key stack components:
- **Zero-HBM Cut Cross-Entropy (`cut_cross_entropy.py`):** Hoisted Tensor Core online-LSE + zero-atomic backward (`3.3×` exact BF16).
- **Split-M Persistent Grouped GEMM (`grouped_gemm.py`):** Zero host-sync MoE grouped GEMM (`2.10×` faster than native CUTLASS `torch._grouped_mm`, unlocking full `reduce-overhead` CUDA Graphs).
- **Direct-Source `BlockAttnRes` (`block_attn_res.py`)** (`11.85×`), **2D-Tiled `RingRMSNorm` (`ring_rmsnorm.py`)** (`5.97×`), **Zero-Expansion `SIGReg` (`sigreg.py`)** (`3.7×`, `-6.8 GB` VRAM), **Bit-Exact `Engram` Hash/Gate/DWConv1d (`engram.py`)**, **Coalesced `QuatSwiGLU`/`SwiGLU`/`RMSNormSiLU` (`activations.py`)**, **Single-Launch 1D/2D `RoPE` (`rope.py`)**, **Zero-Atomic MoE Scatter-Add (`moe.py`)**, and **Rowwise Blackwell FP8 Linear (`fp8_linear.py`, `1.24×` Fwd+Bwd @ `0.9993` cos)**.
- **Algorithmic & Data Multipliers:** **Symmetric-Gram Polar Express Muon (`muon.py`)** + **Vectorized Cautious Weight Decay (`optim.py`)**, **Best-Fit Decreasing Document Packing + EOD-Boundary Loss Masking + FlexAttention Document-Isolated Causal Attention (`--pack-docs --mask-eod-cross-doc --doc-mask`)**, and **Zero-Shock Multi-Token Prediction (`mtp.py`)**.

## Quickstart (Blackwell GPU)

```bash
# Verify all 13 Triton kernel families (FP32, BF16, FP8, NumPy FP64 parity + optimizer check) + benchmark
python3 experiments/seed_v0_cpt/bench_kernels.py --compile-mode reduce-overhead

# Baseline held-out evaluation across OSAILABS/model1-pretrain-{math,code,web,science}
python -m experiments.seed_v0_cpt.train_cpt \
  --seed-tag seed-v0-rl \
  --eval-only

# Full 17.4x compute-multiplier CPT (Exact BF16 CCE + Polar Express + Cautious WD + Best-Fit + FlexDocMask)
python -m experiments.seed_v0_cpt.train_cpt \
  --seed-tag seed-v0-rl \
  --run-tag cpt-v1-ple-1b \
  --target-tokens 1000000000 \
  --batch-size 128 \
  --attach-ple --ple-dim 64 \
  --use-jepa \
  --compile --compile-mode default \
  --ortho-mode polar_express --cautious-wd \
  --pack-docs --mask-eod-cross-doc --doc-mask \
  --hf-push-every 2000
```
