# Model 1 `SeedV0Model` — FLOPs, Wall-Clock & Compute-Multiplier Analysis

**Checkpoint profiled:** `OSAILABS/model1-seed-ckpt` → `seed-v0-d512-tier1-cpt1b-v2`
**Topology:** `d_model = 512` (`n_rings = 2, d_ring = 256`), `Preamble(1) → Core(4) × R(2..4) → Coda(1)` (`L_eff = 12.6` at `R_avg = 2.65`), GQA `8 Q / 4 KV` (`n_head_groups = 2`, `head_dim = 64`), `Spin(4)` (`2/4` heads), Qwen3 headwise attn gate, `8` QuatGP experts (`active_k = 1, d_exp = 256`) + Shared QuatGP Hub (`k_hub = 2, d_hub = 128 → 256`), `PLE` (`25.56M`, `d_ple = 64`), `Engrams` (`17.07M`, `hot_bigram` + `gen_trigram`), `JEPA` (`2.86M`, `every = 4`), `V = 65,536` (`d_vocab = 256`), BF16 mixed precision (`torch.amp.autocast(bfloat16)` + FP32 master weights & norms/gates).

---

## 1. Where FLOPs & Wall-Clock Time Actually Go

At `T = 512, R_avg = 2.65 (L_eff = 12.6)`:
- **Forward FLOPs/token:** `85.19 MFLOPs/tok`
- **Training FLOPs/token (`3×` Fwd+Bwd):** `255.56 MFLOPs/tok`
- **Achieved Blackwell MFU on RTX PRO 6000 (`230k tok/s`, compiled `B=128`):** `~58.8 TFLOP/s` (`~12%` of Blackwell BF16 Tensor-Core peak — strongly HBM/kernel-launch bound at `d_ring = 256`).
- **Total Parameters (`105.75M`):** `PLE 25.56M (24.2%)`, `Routed MoE 18.90M (17.9%)`, `Engrams 17.07M (16.1%)`, `LM Head 16.91M (16.0%)`, `Embed 16.91M (16.0%)`, `Attention 5.04M (4.8%)`, `JEPA 2.86M (2.7%)`, `Shared Hub 2.36M (2.2%)`, `Tier-1 gates/norms/convs 0.13M (0.1%)`.
- **Full Step Wall-Clock Split (Blackwell `sm_120`, BF16, `R=3`, JEPA `/4`):**
  - Trunk Forward: `18.1%` | Cut-CE 64K Forward: `3.9%` | JEPA Forward (`/4`): `2.0%`
  - Full Backward (Trunk + Cut-CE): `65.7%`
  - Optimizer (`NorMuon + AdamW`): `10.3%`

### Exact Forward FLOPs vs. Core Layer Wall-Clock (Blackwell `sm_120`, eager BF16 `3.40 ms/layer`)

| Component | Forward FLOPs / tok | FLOP Share | Core Layer Wall-Clock |
| :--- | :---: | :---: | :---: |
| **LM Head (`64K` Cut-CE)** | `33.82 M` | **`39.7%`** | *(~`12–15%` of total step time; near TC peak)* |
| **Attention (`QKV+O+Gate+Spin4`)** | `21.16 M` | **`24.8%`** | **`36.3%`** *(combined w/ SDPA)* |
| **Attention SDPA (`T = 512`)** | `6.61 M` | **`7.8%`** | *(included above)* |
| **MoE Shared QuatGP Hub** | `9.91 M` | **`11.6%`** | **`12.7%`** |
| **MoE Routed Expert (`k = 1` of 8)** | `9.91 M` | **`11.6%`** | **`17.7%`** *(includes sort/scatter)* |
| **PLE Gate Projections (`×12.6L`)** | `1.65 M` | `1.9%` | `8.2%` |
| **mHC Sinkhorn Cross-Ring** | `~0.17 M` | `0.2%` | `8.7%` |
| **Pin(4) RingRMSNorm (`×2`)** | `~0.17 M` | `0.2%` | `7.8%` |
| **BlockAttnRes (`×2`)** | `~0.10 M` | `0.1%` | `5.8%` |
| **Canon-A/C Conv (`×2`)** | `~0.08 M` | `0.1%` | `2.8%` |
| **JEPA Head (amortized `/4`)** | `0.71 M` | `0.8%` | *(outside layer)* |
| **Engram Gate Projections (2 sites)** | `0.54 M` | `0.6%` | *(~`1.5%` eq., 2 sites total)* |
| **Router + Embed Up** | `0.37 M` | `0.4%` | *(negligible)* |

> **Key Hardware Diagnosis:**
> 1. **Bandwidth tax:** `PLE + mHC + Pin(4) + BlockAttnRes + Canon` consume **`33.3%` of Core layer eager wall-clock** for just **`2.5%` of FLOPs**.
> 2. **FFN-starved trunk ratio:** Excluding the 64K LM head, **Attention takes `54%` of trunk FLOPs while MoE FFN only gets `38.5%`** (standard frontier LLMs are the reverse: `65–75%` FFN / `25–35%` Attention). Active FFN width is only `512 = 1.0× d_model` (`256` shared + `256` routed) vs `2.7× d_model` in standard SwiGLU transformers, leaving `7/8` of routed experts idle while Tensor Cores sit at ~12% MFU.
> 3. **Scale shift:** As `d_model` climbs the rung ladder (`512 → 1024 → 2048`), the 64K LM head drops from `39.7%` → `~15%` → `~5%` of FLOPs, MFU rises sharply, and **FP8 / NVFP4** unlocks a `1.7×–2.5×` compute speedup once GEMMs saturate Tensor Cores.

---

## 2. Live Component Ablation — Intelligence Impact (`ΔCE`) per FLOP

Measured directly on `seed-v0-d512-tier1-cpt1b-v2` by zeroing each component one at a time on a 4-domain (math, code, science, prose) probe (`Base CE: R1 = 3.3896, R2 = 2.3921, R3 = 2.4261, R4 = 2.4071`):

| Component | Live Ablation Impact (`ΔCE` if removed) | FLOP Spend | Layer Wall-Clock | Verdict / Value per FLOP |
| :--- | :---: | :---: | :---: | :--- |
| **Data + Optimizer Stack** *(PolarExpress, CautiousWD, Packing, DocMask — per `README.md`)* | **`3.10×` sample eff.** (`-100 mnat` iso-tok) | **`0%`** | **`~10%`** (opt) | **#1 highest ROI in the entire repo** |
| **Engrams** (`17.1M` bigram+trigram) | **`+90.7 mnat`** | **`0.6%`** | **`1.5%`** | **Insane ROI** (`~150 mnat` per 1% FLOPs) — almost free |
| **Spin(4) + Canon + X0 + Backout** *(combined)* | **`+148 mnat`** (`52 + 40 + 31 + 25`) | **`0.6%`** | **`5.5%`** | **Huge ROI** — tiny cost, big convergence lift |
| **MoE Shared QuatGP Hub** | **`+4.76 nats`** | **`11.6%`** | **`12.7%`** | **#1 dense trunk engine** — **`2.1×` higher impact/FLOP** than Routed Experts |
| **Attention** (`GQA + Qwen3 Gate + SDPA`) | **`+9.21 nats`** | **`32.6%`** | **`36.3%`** | **Core backbone workhorse** (heavy, essential, #1 redesign lever) |
| **PLE** (`25.6M` per-layer unigram) | **`+72.1 mnat`** | **`1.9%`** | **`8.2%`** | **Keep & fuse!** Strong FLOP ROI; 85% additive with Engrams (`+139 mnat` combined) |
| **MoE Routed Experts** (`k = 1` of 8) | **`+2.31 nats`** | **`11.6%`** | **`17.7%`** | Strong conditional capacity, `2×` less reliance/FLOP than Shared Hub + sort/scatter tax |
| **Loop Pass #2 (`R1 → R2`)** | **`+0.998 nats`** | **`18.3%`** | **`~25%`** | **Huge win** — 2nd loop buys a full nat |
| **mHC + Pin(4)** | **`+76.6 mnat`** (`46 + 31`) | **`0.4%`** | **`16.5%`** | Great FLOP ROI, **expensive wall-clock tax** (fusing mHC Triton kernel pays off) |
| **64K LM Head (Cut-CE)** | *(mandatory)* | **`39.7%`** | **`~12–15%`** | Structural tax of `d = 512`; naturally amortized at `d ≥ 1024` and deeper loops |
| **Loop Passes #3 & #4 (`R2 → R3 → R4`)** | **`+0.9 mnat`** on 4-dom BPB *(but `+3.1%` OOD reasoning!)* | **`18.3%` each** | **`~25%` each** | **Biggest FLOP leak on text BPB** unless Huginn / Ouro / Loop-MoE unlocks `R3/R4` |

### Key Strategic Takeaways
1. **Do NOT drop PLE:** `+72.1 mnat` for `1.9%` FLOPs is a massive win, and PLE + Engrams are **85% additive** (`90.7 + 72.1 → 139.0 mnat` combined) because PLE stores collision-free *per-layer unigrams* while Engrams store *multi-token phrases*. Fuse the PLE gate (and test widening `d_ple: 64 → 128`, which barely changes launch-bound wall-clock).
2. **Shared Hub vs. Routed MoE Nuance:** Zeroing an already-trained Shared Hub hits `+4.76 nats` vs `+2.31 nats` for Routed Experts because universal features live in the always-on Hub while domain-specific capacity lives across the 8 routed experts. Because `seed-v0` is FFN-starved (`1.0× d_model` active FFN) and bandwidth-bound, **growing `k_hub` (`2 → 3/4`) and/or `active_k` (`1 → 2`)** directly feeds the highest-return engine while utilizing idle Blackwell Tensor Cores (`<4%` wall-clock for `+11.6%` dense FLOPs).
3. **Biggest Current Leak (`R=3, 4` on easy tokens):** Extra Core passes cost `18.3%` FLOPs each (`< 0.5×` an LM head!) while baseline 4-domain BPB barely moves (`1.7178 → 1.7169 → 1.7177`), even though OOD counterfactual reasoning jumps `25.0% → 31.2% → 43.8%`. Fixing this via **Huginn Prelude Injection + Ouro Per-Token Adaptive Exit + Loop-Conditioned MoE Routing** (stopping easy tokens at `R=2`, reserving `R=3/4/6` for hard reasoning tokens) is a direct compute multiplier.
4. **Validated Early Round-2 / Round-3 Signals:**
   - **Closed-Loop JEPA Plan Bridge v2:** `1.06×` sample efficiency (Round 2), `-3.9 mnat` (Round 1).
   - **Zero-FLOP Skip-Bigram Engram `(0,2),(0,3)`:** `1.05×` sample efficiency (Round 2).
   - **JEPA v2 + Skip-Bigram Engram Stacked (Round 3 Arm 1):** Nearly **2× OOD zero-shot reasoning accuracy** (`R2/R3/R4 = 11.2% / 9.4% / 11.9%` vs Control `6.2% / 8.1% / 6.9%`) while winning `math` & `science` loss.

---

## 3. "More Is Better" — High-Headroom Micro-FLOP Knobs to Turn Up

| Knob | Current Setting | Proposed Turn-Up Test | Cost | Expected Payoff |
| :--- | :--- | :--- | :---: | :--- |
| **Engrams** | Bigram + Trigram at sites `[0, 1]`, `d_head = 16` | Add **4-gram + skip-bigram `(0,2),(0,3)`**, scale buckets **`2×–4×`**, widen **`d_head = 32`**, inject at more loop sites, and test **Semantic Product-Key Memory (`PKM`)** at site 1 | `<1%` FLOPs | Highest $O(1)$ capacity-per-FLOP scaling (DeepSeek-Engram optimal ~20–25% lookup params) |
| **Spin(4) Rotor Heads** | `2 / 4` heads (`50%`) | Turn up to **`4 / 4` heads (`100%`)** | `+0.4%` FLOPs | Tests full non-abelian data-dependent rotors vs 50/50 hybrid |
| **Canon Layers** | `Canon-A` (pre-Attn) + `Canon-C` (pre-MoE), `K = 4` | Add **`Canon-B` directly on Q/K/V** (phrase-level attention matching!) + **`Canon-D` inside FFN/MoE** + test `K = 8` / multi-scale dilated | `<0.3%` FLOPs | Strongest gain in Allen-Zhu's *Canon Layers* paper (multi-token keys + deeper reasoning) |
| **PLE** | `d_ple = 64` | Widen **`d_ple = 64 → 128`** + fuse gate kernel | `~1.9%` FLOPs | Doubles per-layer unigram capacity at near-identical launch-bound time |
| **X0 & Backout** | Single scalar `X0` + single-tap `h_mid (r=0)` Backout | Generalize rather than stack: **Huginn Contextualized Prelude Injection** (`e_pre` into `r ≥ 1`) + **Multi-Tap Backout** across `r = 0, 1, 2` | `<0.5%` FLOPs | Prevents deep-loop drift without redundant scalars |
| **Loop-Conditioned MoE** | Identical router across all loops `r = 0..3` | Zero-init per-pass **`loop_router_bias[r, E]` + low-rank modulation** | **`0.0%` FLOPs** | Turns `E=8 × R=4` into a virtual depth-specialized MoE (prevents redundant same-expert routing) |

---

## 4. Attention Redesign Roadmap — Biggest Architectural Lever to Skyrocket Compute Multipliers

Attention is **`32.6%` of total FLOPs (`54%` of trunk FLOPs)**, **`36.3%` of Core layer wall-clock**, and goes quadratic ($O(T^2)$) as context scales. Because it runs `12.6×` per token across loops, **making Attention smarter per FLOP compounds everywhere**.

### Track A — Zero-Shock CPT-Ready Attention Multipliers (Testable Immediately on `cpt1b-v2`)
1. **Phrase-Aware Attention (`Canon-B` on `Q`, `K`, `V`):**
   - Apply a zero-init `K = 4` causal depthwise short-conv directly to projected `Q`, `K`, `V` before RoPE/`Spin(4)`.
   - Standard attention only matches single-token keys; `Canon-B` lets every head match **multi-token phrases** at `<0.2%` FLOPs and `0.0` Step-0 drift.
2. **Key Residual (`k_0`):**
   - Mirror `SeedV0Model`'s existing Layer-0 Value Residual (`v_0`) on Keys (`k_r = (1 - g_k) k_r + g_k k_0`, zero-init `g_k = 0`).
   - `0%` extra SDPA FLOPs; stabilizes attention alignment across deep loop passes `R = 3, 4, 6`.
3. **Cross-Group Differential Attention (`DiffAttn`):**
   - Exploit `SeedV0Model`'s existing `n_head_groups = 2`: subtract a zero-init $\lambda$-weighted paired attention output (`out_1 - λ * out_2` or paired head subtraction) to cancel common-mode attention-sink noise.
   - `0%` extra SDPA FLOPs, `0.0` Step-0 drift; strong literature wins (`~1.3×–1.5×` sample efficiency + big multi-hop retrieval / needle-in-haystack gains).
4. **Cross-Loop Attention Refinement ("RealFormer Across Loops"):**
   - Unique to looped transformers: instead of recomputing `Q K^T` completely blind on loop passes `r = 1, 2, 3`, carry a zero-init gated residual attention-logit bias (or blended KV state) from pass `r - 1` so deeper loops *sharpen* focus iteratively.

### Track B — Next-Rung / `arch_v3` Attention Architecture (Clean Redesign)
5. **Hybrid `Gated DeltaNet` + Full `GQA + Spin(4)` inside `Core(4)` (`3:1` Ratio):**
   - Replace 3 of 4 Core attention layers with **Gated DeltaNet** (error-correcting fast-weight associative state $S_t = \alpha_t S_{t-1} + \beta_t (v_t - S_{t-1} k_t) k_t^T$) and keep 1 full softmax `GQA + Spin(4)` layer: `[DeltaNet, DeltaNet, DeltaNet, Full-GQA+Spin(4)]`.
   - Frontier 2025–2026 hybrids (Qwen3-Next, Kimi-Linear, Nemotron-H) beat `100%` softmax GQA on **both perplexity and long-context reasoning** while cutting long-context attention to $O(T)$ linear time—and inside a looped Core, DeltaNet provides explicit associative state tracking across every loop!
6. **Multi-Head Latent Attention (`MLA`, DeepSeek-V3 style) for `d ≥ 1024`:**
   - Low-rank compressed KV latent $c_t^{KV}$ cuts KV cache `8×–16×` while empirically improving loss-per-FLOP over GQA via information-bottleneck regularization.

---

## 5. Additional Zero-FLOP / Low-FLOP Multipliers Queued for Round 4+
- **Truncated Depth-BPTT (`Huginn`):** Run first `R - 2` loops under `torch.no_grad()` and backprop only through the final 2 loops → train `R = 4, 6, 8` at near-`R = 2` wall-clock & VRAM.
- **WSD Continuation + Goldilocks-Elite Cooldown Annealing:** `1.8e-4` plateau → final `25%` `1 - sqrt` cooldown on top-25% Sluice data + `Eigen-SWA`.
- **In-Context Semantic Document Packing (ICLM):** Pack topically related documents (by `source_slug` + CPU MinHash/TF-IDF neighbors) into shared context windows (`0%` extra GPU FLOPs).
- **True Reference-Model Rho-1 / Loop-Gain Token Weighting:** Upweight tokens with positive depth-gain (`nll_2 - nll_4 > 0`) or excess loss over a tiny Goldilocks-only reference model.
- **Detached-Warmup Shared-Coda MTP:** Detach trunk gradients into MTP head for first `150–200` steps (eliminating CPT init shock) while reusing `Coda` for zero-shock lookahead planning + speculative decoding.
