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

### 3. Non-NCM Attention Bake-Off (`SeedV0Model`, `d=512`, `50M` BPE tok ≈ `200M` B, Cold-Start)

Controlled 4-arm comparison from scratch (`n_rings=2, n_head_groups=2, k_hub=2`, `60.3M` backbone + `12.9M` Engrams + `25.6M` PLE, `64K` BPE, `PolarExpress NorMuon + CautiousWD + BestFit + EOD-Mask`, `torch.compile(fullgraph=True)`, zero NCM) on `OSAILABS/model1-pretrain-{math,code,web,science}`:

| Arm (`50M` BPE tok cold-start) | `R3` Loss (`R2 / R3 / R4`) | **`R3` BPB** (`Δ vs A0`) | Math / Code / Web / Sci BPB | `R2→R3` Loop Gain | **160-Prompt OOD (`R3` Acc / NLL)** | Train Peak VRAM | `25M`-tok Speed (`380→760`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A0:** Baseline `RingGQA + Spin(4) + Qwen3Gate` | `2.4095 / 2.4061 / 2.4138` | `1.1294` *(base)* | `1.330 / 0.495 / 1.449 / 1.243` | `-0.0016` | `4.37%` / `2.6226` | `21.9 GB` | `147.1s` |
| **A1:** `OSAI-Softmax` *(Canon-B + `k_0` + DiffAttn + Cross-Loop)* | `2.3848 / 2.3815 / 2.3888` | `1.1183` (`-11.1 mBPB`) | `1.319 / 0.487 / 1.443 / 1.224` | `-0.0016` | **`6.25%`** / `2.5909` | `24.3 GB` | `155.2s` |
| **A2:** **`OSAI-Softmax + Gaussian-Lens FlashAttn`** *(Winner)* | `2.3486 / 2.3445 / 2.3511` | **`1.1011`** (**`-28.3 mBPB`, `-61.6 mnat`**) | `1.310 / `**`0.473`**` / 1.410 / `**`1.211`** | **`-0.0019`** (`2.1×` A3) | `3.12%` / **`2.4814`** (`-141 mnat`) | **`25.4 GB`** | **`170.6s`** |
| **A3:** `3:1 Spin(4)-DeltaNet Hybrid + OSAI-Softmax` | `2.3460 / 2.3438 / 2.3503` | **`1.1005`** (**`-28.9 mBPB`, `-62.3 mnat`**) | **`1.307`**` / 0.476 / `**`1.405`**` / 1.215` | `-0.0009` | `1.87%` / `2.7863` | `40.5 GB` | `215.0s` |

**Winner: Arm A2 (`OSAI-Softmax + Gaussian-Lens FlashAttention`).** Matches `3:1 Spin(4)-DeltaNet` (`A3`) on 4-domain BPB (`-61.6 mnat` vs Baseline) while winning OOD reasoning NLL by **`-305 mnat`** (`2.4814` vs `2.7863`), **`2.1×` stronger `R2→R3` loop gain**, **`15.1 GB` less training VRAM**, **`26%` faster step time**, and full exact zero-shock Rung-0 → Rung-1 growth across all 4 operators (`grow_width_ + graft_experts_ + grow_heads_ + grow_hub_`).

### 4. Front-Loaded Developmental Primer + Mod-Arith + Zero-Shock Rung Ladder (Winning Arm A2)

Taking **Arm A2 (`OSAI-Softmax + Gaussian-Lens`)** through the front-loaded developmental ladder:
1. **Rung 0 (`d=256`, `45.1M` backbone):** `135M` BPE tok (`~540M B` = `2×` primer size) `TinyStories` (`dev BPB 0.5286`) → `268M` BPE tok (`~1.07B B` = `4` epochs) [`OSAILABS/model1-primer-v1`](https://huggingface.co/datasets/OSAILABS/model1-primer-v1) + plain-English UTF-8 modular arithmetic (`T0→T1→T2`, `primer val BPB 0.5093`, zero-shot OOD reasoning **`R2 7.50% → R3 8.12% → R4 10.00%`** before ever seeing `OSAILABS` pretrain!).
2. **Exact Zero-Shock Growth (`d=256 → 512`, `max_logit_drift = 1.979e-05` FP32):** `--grow-width 1 --graft-experts --grow-heads 1 --grow-hub 1` → exact `60.3M`-param Arm A2 topology → **`50M` BPE tok** `OSAILABS` STEM (`4.3 min` post-compile!).

| Model (`d=512` Rung-1, `50M` BPE tok OSAI STEM) | `R3` Loss (`R2 / R3 / R4`) | **`R3` BPB** (`Δ vs A0 / A2`) | Math / Code / Web / Sci BPB | **160-Prompt OOD (`R3` Acc / NLL)** | Primer Retention (`dev_R3` BPB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **A0:** Cold-Start Baseline `RingGQA` | `2.4095 / 2.4061 / 2.4138` | `1.1294` *(base)* | `1.330 / 0.495 / 1.449 / 1.243` | `4.37%` / `2.6226` | — |
| **A2:** Cold-Start `OSAI-Softmax + Gaussian-Lens` | `2.3486 / 2.3445 / 2.3511` | `1.1011` (`-28.3 mBPB`) | `1.310 / 0.473 / 1.410 / 1.211` | `3.12%` / `2.4814` | — |
| **S1t:** Grown A2 + Developmental Primer (`15%→2%` Taper) | `2.2768 / 2.2752 / 2.2768` | **`1.0669`** (`-62.5 / -34.2 mBPB`) | `1.284 / 0.467 / 1.330 / 1.186` | `6.87%` / **`2.3365`** (`-286 mnat`) | **`0.6314`** |
| **S1:** Grown A2 + Developmental Primer (`0%` Taper) | **`2.2427 / 2.2416 / 2.2442`** | **`1.0515`** (**`-77.9 / -49.6 mBPB`**) | **`1.265 / 0.457 / 1.316 / 1.168`** | **`8.75%`** (`2.8×` A2) / `2.4062` | `1.3256` |

- **Stacking Compute Multipliers:** `OSAI-Softmax + Gaussian-Lens` (`-61.6 mnat`) and the front-loaded developmental rung ladder (`-102.9 mnat`) stack cleanly for **`-164.5 mnat` (`-77.9 mBPB`)**, **`2.8×` higher zero-shot OOD reasoning accuracy (`3.12% → 8.75%`)**, **`-286 mnat` lower OOD NLL (`S1t`)**, and `3×–5×` tighter `R3→R4` loop stability.
- **Private Backup:** All 5 milestone checkpoints (`seedv0-a2-gaussian-lens`, `seedv0-a2-rung0-ts`, `seedv0-a2-rung0-ts2-pm4ep`, `seedv0-a2-rung1-s1-raw`, `seedv0-a2-rung1-s1t-taper`) archived privately under `OSAILABS/model1-seed-ckpt/checkpoints/seedv0_non_ncm_primer/`.

### 5. 100% Shared-Trunk Omni-JEPA & Vision-World Primer A/B (`SeedV0Model` Arm A2, Zero Separate ViT)

Eliminating the `30.6M`-param separate ViT entirely (`omni_jepa.py`, `vision_world_primer.py`, `train_omni_jepa.py`): a **`0.34M` ring-isolated `RingPatchRetina`** (`256×256 → 8×8 = 64` patches, exact FP32 zero-shock `grow_rings_()`) feeds straight into the **exact same `83.19M` `Preamble → Core(4) × R → Coda` text weights** (`99.6%` shared inference params, 2D axial RoPE + bidirectional within-image Prefix-LM attention, 4-block contiguous spatial I-JEPA, `(img_before, action) → z(img_after)` World-Model Transition JEPA, `V ↔ T` JEPA, and `1:3` `OSAILABS` text CPT).

Starting from `seedv0-a2-rung0-ts2-pm4ep` (`d=256`, `R=3`, Step-0 baseline `text_ood = 8.12%`, `text_loss = 7.145`, `real R@1/R@5 = 1.56%/7.03%`, `trans R@1 = 1.56%`):

| Arm (`800` steps @ `bs=64` = `51.2K` imgs) | Real Imgs | Real `VLM CE` / `gap` | Real `R@1 / R@5` | `vis_off_cos` | Vision-STEM Primer `CE / gap / R@1` | **World Trans `R@1 / SL1`** | **Pure-Text OOD-160 (`R3`)** | Text Loss (`BPB`) |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Step-0 Baseline** *(Text-only A2 R0)* | `0` | `6.812 / -0.013` | `1.56% / 7.03%` | `0.6230` | — | `1.56% / 0.679` | `8.12%` (`nll 3.103`) | `7.145` (`3.059`) |
| **Arm V0 @ 400** *(Real only, mid)* | `25,600` | `3.702 / +0.021` | `6.25% / 30.47%` | `0.0235` | `3.518 / +0.014 / 6.3%` | `1.56% / 0.680` | — | `4.638` (`2.012`) |
| **Arm V0 @ 800** *(Cold Real only)* | `51,200` | **`3.571 / +0.021`** | **`10.94% / 39.84%`** | **`0.0042`** | `3.441 / +0.042 / 6.3%` | `1.56% / 0.686` | **`13.75%`** (`logic 34.4%`, `nll 2.455`) | **`4.480`** (`1.945`) |
| **Arm V1 @ 400** *(Vision Primer only)* | `0` | `5.847 / -0.010` | `0.78% / 9.38%` | `0.1165` | **`0.304 / +0.089 / 32.8%`** | **`76.56% / 0.094`** | — | `4.688` (`2.034`) |
| **Arm V1 @ 800** *(Primer → Tapered Real)* | `~22,000` | `4.276 / +0.016` | **`7.03% / 31.25%`** *(beats V0 @ 25.6K!)* | **`0.0028`** | **`0.370 / +0.093 / 28.1%`** | **`68.75% / 0.164`** | `12.50%` (`arith_s1 18.8%, s2 9.4%`) | `4.530` (`1.967`) |

- **Key Findings:**
  1. **Zero-Collapse 100% Shared Cortex + Positive Text OOD Transfer:** With only `0.34M` Retina params (`97×` smaller than `NativePatchViT`), both arms achieved orthogonal visual geometry (`vis_off_cos = 0.003–0.004`) and **lifted pure-text OOD-160 reasoning from `8.12% → 13.75%` (`V0`) / `12.50%` (`V1`, `3×` higher `arith_s2`)** while slashing `OSAILABS` text loss `-2.66 nats`.
  2. **Latent World-Model Mastery & Iso-Real-Image JEPA Win:** Arm V1 achieved **`76.6%` (`68.8%` post-taper) unseen 64-way World-Model State-Transition `R@1`** (`44×` Arm V0), **`+0.093` Vision-STEM grounding gap**, and **beat Arm V0 on Real-Image JEPA Retrieval at iso-real-images** (`R@1 = 7.03%` vs `6.25%`, `R@5 = 31.25%` vs `30.47%` with `14%` fewer real images and lower LR).
  3. **Next Step (True Rung-0 → Zero-Shock Grow `d=256→512` → Fresh-LR Real Taper):** Keeping `d=256` fixed with a single decayed LR caused Stage-2 real caption CE (`4.276`) to lag due to decayed LR + `coco_colors`/`Label:` phrasing bias; promoting Arm V1 via exact zero-shock `grow_width_(1)` + `omni.grow_rings_(1)` with a fresh LR into Rung-1 (`d=512`) unlocks the full developmental ladder.
- **Private Backup:** `OSAILABS/model1-seed-ckpt/checkpoints/omni_jepa/{omni-a2-r0-v0-real-only, omni-a2-r0-v1-primer-taper}` (`private=True`).

### 6. Infinitely-Scalable Frontier Rung-0 FP8 Lineage (`frontier-a2-r0-fp8-*`)

Starting from scratch on our smallest infinitely-scalable **Arm A2** rung (`SeedV0Budget.unlimited()`, `d_ring = 256, n_rings = 1`, `d_vocab = 128, n_vocab_rings = 1`, `4Q/2KV @ d_head = 64`, `Preamble(1) → Core(4) × R(2..4) → Coda(1)`, `OSAI-Softmax + Gaussian-Lens + Spin(4) + Pin(4) + Canon-A/C + X0 + Backout + mHC + SparseQuatMoE [8×256 top-1 + 128 Hub]`, `28.24M` backbone [`11.46M` trunk + `16.78M` rank-1 vocab/LM-head] + offloadable `21.32M` Engrams [`hot_bigram`, `gen_trigram`, `skip_bigram`] + `25.36M` PLE [`d_ple = 64`]). All 6+ zero-shock growth axes (`grow_width_`, `grow_vocab_rank_`, `grow_heads_`, `grow_hub_`, `add_experts_`, `graft_experts_`, `split_experts_`, `grow_depth_` + `ple.insert_layers_`, `grow_loop_adapters_`, `unroll_loops_`) are verified `< 1e-5` FP32 drift.

- **Blackwell FP8 Precision Stack:** Rowwise dynamic FP8 E4M3 Linear (`fp8_linear_triton` with `use_fast_accum = False` FP32 backward accum) + in-register `1×64` blockwise FP8 E4M3 Grouped MoE GEMM (`grouped_gemm_triton(..., use_fp8=True)`), exact BF16 Cut-CE 64K LM head, FP32 master weights/norms/gates/routers/attention. Live 15-step compiled BF16-vs-FP8 parity diff on Blackwell: `0.0004` nats (`502.6k tok/s` at `R=2`).
- **Step 1 (`frontier-a2-r0-fp8-ts200m`, `200.0M` TinyStories BPE tok, `3,052` steps @ `B=128, T=512`, `uint16` Best-Fit memmap cache):**
  - **Throughput & Stability:** `401k–439k tok/s` steady-state across `R ∈ {2, 3, 4}` (`9.5m` post-compile, `28.63 GB` peak VRAM, **`0` non-finite steps**, `8.0/8.0` active MoE experts, `max_top1_pct = 13.7%–16.5%`).
  - **Held-Out TinyStories (`dev_R3`):** `3.8994 → 0.7028 (@500) → 0.6155 (@1000) → 0.5793 (@1500) → 0.5623 (@2000) → 0.5478 (@2500) → 0.5204 (@3052, loss 1.4840, ppl 4.41)` — beating the `45.1M`-backbone BF16 Rung-0 run (`0.5286`) with `37%` fewer backbone params.
  - **Post-Eigen-SWA (`459` weight snaps, `46` Kronecker Grams):** Zero-shot `OSAILABS` 4-domain STEM `R2/R3/R4` improved further to `9.3147 / 9.3277 / 9.3322` (`4.2434 / 4.2497 / 4.2518 BPB`).
  - **Private Backup:** `OSAILABS/model1-seed-ckpt/checkpoints/frontier-a2-r0-fp8-ts200m` @ `7c3670f539` (`private=True`).
- **Step 2 (`frontier-a2-r0-fp8-pm5ep`, `435.0M` BPE tok = exact `5.0` epochs of `OSAILABS/model1-primer-v1` [`v1 + v1.1 + mod_arith`, `87.0M` tok/ep], `6,638` steps @ `B=128, T=512`, tier-stratified `uint16` memmap cache, `--curriculum-tiers`, `--fp8`):**
  - **Throughput & Stability:** `410k–418k tok/s` steady-state across `R ∈ {2, 3, 4}` (`28.8m` total incl. memmap + compile + Eigen-SWA, `28.63 GB` peak VRAM, **`0` non-finite steps**, `8.0/8.0` active MoE experts, `max_top1_pct = 13.5%–16.0%`).
  - **Dual Held-Out Primer (`dev_R3`):** Dropped `2.7012 → 0.6921 (@1100) → 0.6203 (@2200) → 0.5891 (@3300) → 0.5714 (@4400) → 0.5657 (@5500) → 0.5650 (@6638)`.
  - **Post-Eigen-SWA (`1,329` weight snaps, `133` Kronecker Grams):**
    - **Dual Primer `dev_R3_swa`:** **`0.5614 BPB`** (`loss 1.4964, ppl 4.47`, `-9.7 mnat` free SWA gain) — `primer (v1) = 0.5180 BPB (ppl 3.96)` | `primer_v1_1 = 0.6047 BPB (ppl 5.04)`.
    - **Zero-Shot `OSAILABS` 4-Domain STEM (`R2/R3/R4`):** Dropped **`-84.4 mnat`** from Eigen-SWA to **`6.1608 / 6.1761 / 6.1820`** (**`2.7917 / 2.7992 / 2.8023 BPB`**; `math 2.512`, `code 2.616`, `web 3.492`, `science 2.577` — **`-821 mnat` better zero-shot transfer** than the `45.1M` `v1`-only Rung-0 run!).
    - **240-Prompt Grok-v2 + Thought-Mode OOD (`R2 / R3 / R4`):** **`26.25% / 25.42% / 25.83%`** with monotonic loop NLL drop (**`2.1946 → 2.1666 → 2.1659`**) — `detective_abduction 63.3% (NLL 0.73→0.71→0.69)`, `grok_dyck_stack 52.0%`, `grok_fsm_ca 44.0%`, `logic_puzzles 33.3%`, `grok_mod_arith 16.0%`, `grok_group_sym 12.0% (NLL 2.07→2.03→1.99)`, `grok_graph_bind 8.0%`, plus exact bug-free Kadane's algorithm live completions at `t=0.0` & `t=0.7`.
    - **160-Prompt `train_base_rl` OOD (`R2/R3/R4`):** `6.25% / 5.62% / 5.00%` (`arith_s1 12.5% [NLL 1.40]`, `arith_s2 9.4%`, monotonic loop NLL drops on `algebra 2.450→2.438→2.428` and `logic_bind 2.448→2.387→2.363`).
  - **Private Backup:** `OSAILABS/model1-seed-ckpt/checkpoints/frontier-a2-r0-fp8-pm5ep` @ `df08c0340d` (`private=True`, total `635.0M` tokens seen).

## Future Research Specs
- [`COMPUTE_MULTIPLIERS_ANALYSIS.md`](COMPUTE_MULTIPLIERS_ANALYSIS.md) — Live component FLOP/wall-clock/ΔCE attribution and micro-FLOP/attention compute-multiplier roadmap.
- [`ORBITAL_COVALENT_ATTENTION.md`](ORBITAL_COVALENT_ATTENTION.md) — $\mathrm{Cl}_{4,0}$-native Hamiltonian energy-resonance + $O(T)$ distributive geometric-product covalent bond attention spec (`OCA-v1 → v3`).
- [`GROKKING_RADAR_SPEC.md`](GROKKING_RADAR_SPEC.md) — Width- and symmetry-invariant analytical phase-transition radar + surgical CPT steering spec.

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
