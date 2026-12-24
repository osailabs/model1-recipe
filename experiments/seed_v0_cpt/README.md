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

### 7. Pretraining Compute Multipliers R4 & Stacked Synergy (`EXP-0011` + `EXP-0012`, `d=512`, `50M` BPE tok Cold-Start)

Controlled iso-token (`50.0M` BPE tok, `763` steps @ `B=128, T=512`, `lr_muon=3e-3, lr_adamw=1.5e-3`, exact identical `35.2 / 25.0 / 25.0 / 14.8` domain mix, `torch.compile(fullgraph=True)`) bake-off directly on top of crowned **Arm A2 (`M0_a2_ctrl`)**, testing 4 new zero-shock / zero-FLOP mechanisms:
- **Free-Slot Orbital Covalent Attention (`--use-oca-freeslot`, `OCA-v1`):** Populates all 5 already-allocated zero-padding slots of `_gaussian_lens_sdpa` (`D+8 = 72`) with 2D Hamiltonian energy-level resonance $-\frac{\beta_i}{2}\|\boldsymbol{\epsilon}_i - \boldsymbol{\epsilon}_j\|_2^2$ and 2-channel valence salience $\boldsymbol{\gamma}_i \cdot \mathbf{s}_j$ (`0.00%` extra SDPA FLOPs, `+0.285%` params, `0.000e+00` Step-0 parity).
- **Zero-FLOP Loop-Conditioned MoE Router Bias (`--use-loop-moe-bias`):** Learned bounded per-loop-pass router bias `2 * tanh(alpha_loop_router_biases[r, l])` added before top-k selection & softmax STE (`0.00%` extra FLOPs, `0.000e+00` Step-0 parity).
- **Zero-Shock `Canon-D` (`--attach-canon-d`):** Chunk-growable `K=4` causal depthwise short-conv inside `SharedQuatHub` (completing Canon-ABCD, `0.000e+00` Step-0 parity).
- **0%-GPU-FLOP Online Semantic Packing (`--iclm-pack`, `build_iclm_packed_sequences`):** Fast CPU rare-token inverted-index nearest-neighbor topical chaining over buffered docs before chunking (exact bit-for-bit token & EOD conservation, `0.00%` GPU FLOPs/VRAM).

| Arm (`50M` BPE tok cold-start, `d=512`) | `25M` Mid `R3` Loss / BPB | **Final `50M` `R2 / R3 / R4` BPB** | **`R3` Loss (`Δ vs M0`)** | Math / Code / Web / Sci `R3` BPB | **160-Prompt OOD (`R2 / R3 / R4` Acc · `R3` NLL)** | Steady `tok/s` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A0:** Baseline `RingGQA + Spin(4)` *(prior ref)* | — | `— / 1.1294 / —` | `2.4061` (`+60.4 mnat`) | `1.330 / 0.495 / 1.449 / 1.243` | `— / 4.37% / — · 2.623` | — |
| **M0:** Crowned Arm A2 Control (`exp11-m0`) | `2.6819` / `1.2562` | `1.1024 / 1.1014 / 1.1053` | `2.3457` *(base)* | `1.305 / 0.477 / 1.410 / 1.214` | `5.62% / 4.37% / 2.50% · 2.550` | `234.2k` |
| **M1:** `+ Free-Slot OCA-v1 + Loop-MoE` (`~0%F`) | `2.6473` / `1.2402` | `1.1009 / 1.0994 / 1.1023` | `2.3414` (`-4.3 mnat`) | `1.305 / 0.474 / 1.403 / 1.216` | **`6.87% / 7.50% / 6.87%`** · `2.459` | `227.7k` |
| **M2:** `100% Spin4 + Canon-D + PLE128 + SkipEngram` | `2.6751` / `1.2530` | `1.1041 / 1.1026 / 1.1052` | `2.3485` (`+2.8 mnat`) | `1.308 / 0.478 / 1.408 / 1.217` | `6.87% / 6.87% / 6.25% · 2.439` | `218.5k` |
| **M3b:** `+ 0%-FLOP Online ICLM Packing` | `2.6307` / `1.2312` | `1.0882 / 1.0868 / 1.0909` | `2.3148` (`-30.9 mnat`) | `1.295 / 0.470 / 1.388 / 1.194` | `3.12% / 3.75% / 4.37% · 2.454` | `233.0k` |
| **M4:** `+ SharedQuatHub k_hub=4 + Eigen-SWA` | `2.6595` / `1.2457` | `1.0981 / 1.0968 / 1.1001` | `2.3359` (`-9.8 mnat`) | `1.299 / 0.475 / 1.404 / 1.210` | `6.87% / 6.25% / 5.00%` · **`2.386`** | `224.1k` |
| **S2:** `ICLM + OCA-v1 + LoopMoE + Hub4 + SWA` | `2.6266` / `1.2292` | `1.0849 / 1.0826 / 1.0854` | `2.3069` (`-38.8 mnat`) | `1.294 / 0.471 / 1.372 / 1.194` | `3.12% / 4.37% / 5.62%` *(logic `15.6%`!)* | `215.3k` |
| **S1:** **`ICLM + OCA-v1 + LoopMoE + Eigen-SWA`** *(Champion)* | **`2.5840` / `1.2096`** | **`1.0763 / 1.0749 / 1.0777`** | **`2.2910`** (**`-54.7 mnat`**) | **`1.292 / 0.467 / 1.353 / 1.188`** | `3.75% / 1.87% / 1.25%` *(arith_s1 `1.62`)* | **`223.1k`** |

- **138% Super-Additive OCA-v1 × ICLM Synergy:** `S1` hit `2.2940` (`1.0768 BPB`, `ppl 9.91`) pre-SWA (`-51.7 mnat` vs `-35.2 mnat` linear sum of `M3b` + `M1` = **`+16.5 mnat` pure synergy**) and **`2.2910` (`1.0749 BPB`, `ppl 9.88`, `-54.7 mnat` / `-26.5 mBPB` vs `M0`, `-115.1 mnat` / `-54.5 mBPB` vs `A0`)** post-SWA in `5.3 min` at `~0%` extra FLOPs (`M_FLOP = 1.12×` vs `M0`, ReiShI Gen-6 cumulative `M_FLOP = 8.71×`, `M_wallclock = 48.4×`). Topically chained documents give `OCA-v1`'s 2D Hamiltonian energy bands cross-document shared concepts to bond over.
- **Cold-Start Safety Guard (`INC-0002`):** `train_cpt.py` now rejects `--select-max-nll < ln(vocab_size) + 2.0` under `--from-scratch` after `M3` (`select_max_nll=10.5` vs initial uniform CE `11.09`) exposed a vocabulary self-censoring trap on Step 1.

### 8. Controlled Validation of `OSAILABS/model1-openai-math-primer-v1` (`EXP-0008`, Stage-2b Rung-0 FP8 → Zero-Shock Rung-1 `d=256→512`)

Four-arm unconfounded Blackwell A/B starting from identical private Step-2 checkpoint `frontier-a2-r0-fp8-pm5ep` (`635.0M` tok seen, `28.24M` backbone, Step-0 unseen 15-theorem-family `openai/math` val `1.8808 BPB` / `ppl 87.24`, zero-shot STEM `2.7992 BPB`, `primer-v1 / v1.1 = 0.5180 / 0.6047 BPB`), testing [`OSAILABS/model1-openai-math-primer-v1`](https://huggingface.co/datasets/OSAILABS/model1-openai-math-primer-v1) (`34.80M` BPE tok/epoch) with `--replay-primer-repo` dual-val tracking (`058fba7`, ReiShI `EXP-0008` `confirmed`, Skeptic `approve_promotion`):

| Arm (`EXP-0008`, identical seed `42`, FP8 `0` NaNs) | Backbone / Stage | `OSAILABS` 4-Dom STEM `R3` Loss / **BPB** | Math / Code / Web / Sci `R3` BPB | Unseen `openai/math` Val BPB | `primer-v1 / v1.1` BPB | `160`-Prompt OOD (`R3`) | `240`-Prompt `Grok-v2` (`R3`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E0` Control** (`150M` tok `100% primer-v1`) | `28.2M` R0 FP8 | `6.2710` / `2.8397` *(zero-shot)* | `2.559 / 2.672 / 3.496 / 2.631` | `1.9148` *(ppl 94.5)* | `0.5204 / 0.6067` | `5.00%` (`2.931`) | **`27.50%`** (`2.234`) |
| **`E1` Candidate** (`150M` tok `70% openai/math` [`3.02` ep] + `30% pm-v1`) | `28.2M` R0 FP8 | **`4.9188` / `2.2363`** (**`-1.352 nats`**) | **`1.963 / 2.043 / 2.923 / 2.017`** | **`1.0565`** (**`7.7×`↓ ppl!**) | `0.5582 / 0.6323` | **`10.00%`** (**`2.0×`**, `2.667`) | `23.75%` (**`2.151`**, mono `R4 2.139`) |
| **`E0-R1` Control** (Zero-Shock `d=256→512` + Gen-6 → `50M` real STEM) | `43.6M` R1 FP8 | `2.2460` / `1.0550` *(ppl 9.45)* | `1.259 / 0.450 / 1.351 / 1.160` | `1.5846` | `1.3338 / 1.3359` | **`10.62%`** (`2.113`) | `6.25%` (`3.186`) |
| **`E1-R1` Champion** (Zero-Shock `d=256→512` + Gen-6 → `50M` real STEM) | `43.6M` R1 FP8 | **`2.1985` / `1.0337`** (**`-47.5 mnat`**, ppl `9.01`) | **`1.226 / 0.434 / 1.341 / 1.134`** | **`1.4661`** | **`1.3285 / 1.3204`** | `8.12%` (`2.233`) | **`7.50%`** (**`2.952`**, `-233 mnat`) |

- **Confirmed `1.43×` Pure Iso-All-In Corpus Multiplier:** Under strict identical all-in tokens (`835M`), identical Zero-Shock growth (`max_logit_drift = 2.03e-5` / `2.24e-5`), identical Gen-6 stack (`Free-Slot OCA-v1 + Loop-MoE + ICLM + Eigen-SWA`), and identical FP8 throughput (`411k` R0 / `216k tok/s` R1), `E1-R1` beat `E0-R1` across **every single real STEM domain** (`Math -33.5 mBPB`, `Science -25.6 mBPB`, `Code -16.2 mBPB`, `Web -9.7 mBPB`), beat `E0-R1` on post-R1 `primer-v1 / v1.1` retention and `Grok-v2` (`-233 mnat`), and beat Gen-6 cold-start `exp12-s1` (`1.0749 BPB`) by **`-41.2 mBPB` (`-92.5 mnat`)** with **`28%` fewer backbone parameters** (`43.6M` vs `60.5M`).
- **Diagnostic Note for Production Rung-1+:** Running `0%`-taper pure STEM in Stage 3 caused greedy `t=0.0` repetition on both `E0-R1` and `E1-R1` and slightly favored `E0-R1` on short counterfactual prompts (`37.5%` vs `28.1%`); production Rung-1+ runs from `E1` should retain a **`10% → 2%` primer replay taper**.
- **Private Checkpoints:** `OSAILABS/model1-seed-ckpt/checkpoints/exp0008-e1-r0-omath70-pm30 @ 566d8687c2` and `OSAILABS/model1-seed-ckpt/checkpoints/exp0008-e1-r1-stem50m @ 4b2ad71346`.

### 9. Looped 3:1 Multi-Scale Causal ConvNeXt-1D + Fused Blackwell Triton + OCA-v1 Hybrid (`EXP-0013`, `d=512` Cold-Start)

Six-arm controlled Blackwell bake-off (`dc8dc5b`, `0ccf4ba`, `50dce27`, ReiShI `EXP-0013` `confirmed`, Skeptic `request_follow_up` on Gen-8 waterfall threshold until `T = 2048..4096` / Phase-2 Hourglass) implementing [`LOOPED_CONVNEXT_OCA_SPEC.md`](LOOPED_CONVNEXT_OCA_SPEC.md) with all five `arXiv:2612.37755` findings folded in (`attn_pattern="convnext_3_1"`: `Core(4) = [RingConvNeXt1D × 3, RingGQA(OCA-v1)]`, pass-specific `K=7, d=1 + d=4` spatial filter banks, per-block `alpha_loop_conv` cross-pass carry, and fused Blackwell Triton kernel `model1.kernels.triton.convnext1d_gated_norm_triton`):

| Arm (`EXP-0013`, `B=128, T=512`, BF16, `fullgraph=True`, seed `42`) | Tokens / Steady Time | Steady `tok/s` / Peak VRAM | `R2 / R3 / R4` BPB *(post-SWA)* | `R5 / R6` Extrap BPB | Math / Code / Web / Sci `R3` BPB | `160`-Prompt OOD `R3` (Acc · NLL) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C0` Control:** Same-Box Gen-6 `4/4` GQA + OCA-v1 | `50.00M` / `229.9s` | `217.5k` / `49.71 GB` | `1.0801 / 1.0790 / 1.0824` (`2.2988`) | `1.0869 / 1.0915` | `1.293 / 0.466 / 1.367 / 1.190` | `3.75%` · `2.723` *(logic `2.99`)* |
| **`C1` Iso-Token:** `convnext_3_1` (`k_hub=2`, unfused) | `50.00M` / `192.6s` | `259.7k` / `41.69 GB` | `1.1152 / 1.1131 / 1.1163` (`2.3712`) | `1.1212 / 1.1264` | `1.322 / 0.485 / 1.423 / 1.223` | `5.62%` · `2.604` *(logic `1.72`)* |
| **`C4` 75/25 ICLM:** `convnext_3_1` (`k_hub=2`, `75%` ICLM) | `50.00M` / `190.1s` | `263.0k` / `41.68 GB` | `1.1149 / 1.1123 / 1.1148` (`2.3698`) | `1.1190 / 1.1235` | `1.319 / 0.488 / 1.426 / 1.217` | `1.87%` · `2.827` |
| **`C2` Iso-FLOP Hub4:** `convnext_3_1` + `k_hub=4` (unfused) | `50.00M` / `203.3s` | `245.9k` / `44.29 GB` | `1.0969 / 1.0953 / 1.0984` (`2.3345`) | `1.1028 / 1.1073` | `1.308 / 0.480 / 1.386 / 1.207` | `5.00%` · **`2.407`** *(alg `2.02`)* |
| **`C3` Iso-Wallclock:** `convnext_3_1` (`k_hub=2`, unfused) | `60.29M` / `229.4s` | **`262.8k`** / **`41.68 GB`** | `1.0809 / 1.0779 / 1.0795` (`2.2948`) | `1.0828 / 1.0869` | `1.281 / 0.463 / 1.386 / 1.181` | `4.37%` · `2.493` *(logic **`1.44`**!)* |
| **`C5` Champion:** **`convnext_3_1` + Fused Triton + `k_hub=4`** *(Iso-Wall)* | `58.85M` / **`229.1s`** | `256.9k` / `42.61 GB` | **`1.0716 / 1.0698 / 1.0724`** (**`2.2786`**) | **`1.0763 / 1.0802`** | **`1.275 / 0.464 / 1.369 / 1.171`** | **`6.87%`** · `2.520` *(R4 **`7.50%`**, cf `25%`)* |

- **Fused Blackwell Triton Kernel (`convnext1d_gated_norm_triton`, `50dce27`, `31/31` GPU Parity Tests):** Eliminated `69%–71.5%` PyTorch `transpose + pad + conv1d + cat + RMSNorm + SiLU` HBM tax (`arXiv:2612.37755` App. F.3), delivering **`2.38× / 2.45× / 2.47×`** kernel speedup and making `RingConvNeXt1D` **`4.25×` (`T=512`), `5.40×` (`T=2048`), and `6.50×` (`T=4096`, flat `1.95 ms` vs `12.65 ms`) faster** than `RingGQA+OCA-v1` (full-model `R=3`: `278.0k tok/s` `k_hub=2` = `1.252×` `C0`, `265.5k tok/s` `k_hub=4` = `1.195×` `C0`, `-1.7 GB` VRAM vs unfused `C2`).
- **New `d=512` Cold-Start Iso-Wallclock Champion (`C5`):** Beat same-box Gen-6 `C0` (`1.0790 BPB`) by **`-9.4 mBPB`** (`1.0696` pre-reload / `1.0698` post-reload) and Gen-6 `exp12-s1` (`1.0749 BPB`) by **`-5.3 mBPB`** in `229.1s` (`-0.8s` faster than `C0`, `M_wallclock = 1.064×` at `T=512`) while cutting training VRAM by **`-7.10 GB`**, compressing Core KV-cache **`4×`**, lifting OOD reasoning **`1.83×`** (`6.87%/6.87%/7.50%` vs `3.1%/3.75%/2.5%`, `-202.5 mnat` NLL), and slashing `R=3→6` extrapolation drift by **`28%`** (`C5 @ R=5` [`1.0763 BPB`] beats `C0 @ R=3` [`1.0790 BPB`]).
- **Paper Diagnostics Verified on Text:** Pass-specific spatial filters diverged strongly across passes (`L2 diff 1.45–2.34`), `alpha_loop_conv` self-organized into contractive damping (`-0.08..-0.16` before `Core L3 OCA-v1`), `100% ICLM` beat `75/25` (`C4`) on OOD (`5.62%` vs `1.87%`), and short-context `T=512` isotropic `M_FLOP` (`0.92×` on `C5`) cleanly reproduced `arXiv:2612.37755` Table 6 — motivating `T = 2048..4096` long-context and Phase-2 1D Hourglass (`P=16` coarse gist) as the exact next gate for `>= 1.15×` Gen-8 waterfall promotion.
- **Private Backup:** `OSAILABS/model1-seed-ckpt/checkpoints/exp13-c5-cn31-triton-hub4-isowall @ 6eaf986c2c`.

### 10. Single-Axis Frontier Diagnostics on `EXP-0013 C5` (`EXP-0014` – `EXP-0016`)

Archive-as-Baseline single-run experiments on Blackwell directly on top of **`EXP-0013 C5`** (`1.0696 BPB` in `229.1s`, all logs & telemetry archived in ReiShI):

- **`EXP-0014` (`exp14-c5-zerowaste-hg2`, `refuted`):** Proved via checkpoint even/odd-position ablation (`odd - even` flipped `-15.8 → +11.0 mnat`, `+26.8 mnat` swing) that `C_bos`-shifted causal stride-2 Hourglass Core pooling blinds `Core(4) × R` (`84%` of depth) to current token `x_t` (`1.1189 BPB` at `59.9M` tok despite `345.6k tok/s` and `18.28 GB` VRAM). Also validated `16 × 128 top-2` DeepSeek-V3 sigmoid MoE (`16.0/16.0` active, `7.1–9.1%` max load) and `LoopPreludeInjector` (`8.7×` tighter `R3→R6` drift).
- **`EXP-0015` (`exp15-c5-nonblind-stack`, `refuted`):** Dropping `C_bos` Hourglass while bundling 4 changes (`16×128` sigmoid MoE + `composite_muon`/`muon_routers` + `LoopPrelude` + `skip_canon_a_on_convnext` + `Huginn loop_bptt_depth=2`) hit `269.1k tok/s`, `27.59 GB` VRAM (`-15.0 GB`), and `6.88%` OOD acc, but regressed to `1.1043 BPB` (`+65.4 mBPB` at step 250). Weight forensics isolated three causes: `loop_bptt_depth=2` starved pass 0 (`loop_adapters.0` `3.4×` smaller than pass 1, forcing `LoopPrelude` pass-1 `alpha` to `+0.846/-0.637`), `skip_canon_a_on_convnext` removed a heavily used nonlinear gate (surviving GQA `canon_a |alpha| = 0.55–1.43`), and `composite_muon` UV-splitting cut ConvNeXt `w_in_rings` LR `-29.3%`.
- **`EXP-0016` (`exp16-c5-pure-soap`, `refuted`, `ccde3aa` / `672bbfc`):** Strictly single-axis pure optimizer test replacing `PolarExpress NorMuon` with **Shape-Batched 3D Cholesky-QR2 SOAP** (`8.1×` faster than unbatched QR SOAP: `118.1 ms → 14.63 ms/step`, eigenvector-aligned `V_rot` permutation + deferred step-10 `eigh` fixing step-1 diagonal roundoff). Matched `C5` wallclock identically (`257.5k tok/s`, `228.6s` vs `229.1s`, `43.30 GB` VRAM) and won Code (`0.4631` vs `0.4640`), OOD-160 NLL (`2.4638` vs `2.5203`, algebra `1.98` vs `2.21`), and `R3→R6` stability (`+8.2` vs `+10.4 mBPB`), while **`PolarExpress NorMuon`** stayed stronger overall (`1.0696` vs `1.0734 BPB`, winning Web by `-11.1 mBPB`) and remains our frontier pretraining optimizer.

### 11. Generation-1 Infinitely-Scalable Rung-0 `C5` Foundation Lineage (`EXP-0017`, `frontier-c5-r0-*`)

Upgraded `RingConvNeXt1D` with zero-shock channel-group expansion (`_ConvNeXtGroup` + `grow_heads_()` + exact SafeTensors topology round-trip in `26f7144`), verifying `< 1e-4` FP32 drift across **all 9 zero-shock growth axes** (`grow_width_`, `grow_vocab_rank_`, `grow_heads_` on both GQA & ConvNeXt, `grow_hub_`, `add_experts_`, `graft_experts_`, `grow_depth_`, `grow_loop_adapters_`, `unroll_loops_`) under `SeedV0Budget.unlimited()`.

- **Step 1 (`frontier-c5-r0-ts200m`, `200.02M` TinyStories BPE tok, `3,052` steps @ `B=128, T=512`, pure BF16 — `23%` faster than FP8 at `d=256`, ReiShI `EXP-0017` `confirmed`):**
  - **Model:** `28.82M` backbone (`d=256, d_vocab=128, k_hub=2, 8×256 top-1 MoE, convnext_3_1 + OCA-v1 + Loop-MoE`) + `21.32M` 3-tier Engrams (`hot_bigram`, `gen_trigram`, `skip_bigram`) + `25.36M` PLE (`d_ple=64`).
  - **Throughput & Memory:** **`570.6k tok/s`** steady (**`350.5s` = `5.84m`** vs prior Rung-0 `Arm A2` FP8 `9.5m` = **`1.63×` faster**), **`23.15 GB` peak VRAM (`-5.48 GB` less)**, `0` non-finite steps.
  - **Held-Out TinyStories (`dev_R3`):** Beat prior Rung-0 `Arm A2` FP8 at every milestone (`0.6651` vs `0.7028` @500 → `0.5885` vs `0.6155` @1000 → `0.5554` vs `0.5793` @1500 → `0.5368` vs `0.5623` @2000 → `0.5227` vs `0.5478` @2500), finishing post-Eigen-SWA at **`0.5143 BPB`** (`loss 1.4665, ppl 4.33` vs `A2 0.5204 / 4.41`, **`~1.22×` sample eff. / `~1.98×` wallclock multiplier**).
  - **Zero-Shot STEM & Loop Stability:** Unseen `OSAILABS` 4-domain STEM `R3` improved `-67.9 mBPB` (`4.2497 → 4.1818 BPB`), and Appendix G `R2..R6` extrapolation on `262K` val held within **`+1.1 mBPB`** out to `2×` depth (`R3 0.5523 → R6 0.5534`).
  - **Private Backup:** `OSAILABS/model1-seed-ckpt/checkpoints/frontier-c5-r0-ts200m @ 7175a91b0c` (`private=True`, ready for Rung-0 Primer continuation on warm `inductor_cache_r0_c5_bf16`).

## Future Research Specs
- [`COMPUTE_MULTIPLIERS_ANALYSIS.md`](COMPUTE_MULTIPLIERS_ANALYSIS.md) — Live component FLOP/wall-clock/ΔCE attribution and micro-FLOP/attention compute-multiplier roadmap.
- [`ORBITAL_COVALENT_ATTENTION.md`](ORBITAL_COVALENT_ATTENTION.md) — $\mathrm{Cl}_{4,0}$-native Hamiltonian energy-resonance + $O(T)$ distributive geometric-product covalent bond attention spec (`OCA-v1 → v3`).
- [`LOOPED_CONVNEXT_OCA_SPEC.md`](LOOPED_CONVNEXT_OCA_SPEC.md) — `EXP-0013` Looped 3:1 Multi-Scale Causal ConvNeXt-1D + OCA-v1 Hybrid (`arXiv:2612.37755` + two-tier Fuzzy-Skim / Sharp-Click long-context recall spec).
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
