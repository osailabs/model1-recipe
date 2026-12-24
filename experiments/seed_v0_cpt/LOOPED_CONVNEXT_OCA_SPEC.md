# Looped 3:1 Multi-Scale Causal ConvNeXt-1D + OCA-v1 Hybrid — Research Specification (`EXP-0013`)

> **Status:** **Phase 1 CONFIRMED** in ReiShI (`EXP-0013`, `0d4c7596-bcc7-44c8-8969-1ad3953701d2`) — `C5` (`convnext_3_1` + Fused Blackwell Triton + `k_hub=4`) hit **`1.0696 BPB`** at exact iso-wallclock (`229.1s` vs `C0` `229.9s / 1.0790 BPB`), **`-7.1 GB` VRAM**, **`4×` Core KV compression**, **`1.83×` OOD reasoning**, and **`6.50×` block speedup at `T=4096`** (`README.md` §9); Phase 2 (Long-Context `T=2048..4096` + 1D Hourglass) ready next.  
> **Primary Inspiration:** Yang, Moon & Bhattad (JHU, Dec 2026), *"ConvNets Beat Transformers in Parameter-Matched Looped Vision Models"* ([arXiv:2612.37755](https://arxiv.org/abs/2612.37755)) + Human *"Fuzzy Skim + Sharp Click"* Reading Cognition  
> **Baseline Champion to Beat:** `exp12-s1-zeroflop-stack` (`1.0749 BPB`, `2.2910` R3 loss, `ppl 9.88`, ReiShI Gen-6 cumulative `M_FLOP = 8.71×`, `M_wallclock = 48.40×`)  
> **Integration Target:** `experiments/seed_v0_cpt/{model.py,train_cpt.py,tests/test_seed_v0_cpt.py}` (`SeedV0Model`, `attn_pattern="convnext_3_1"`)

---

## 1. Core Hypothesis & Motivation

### 1.1 Why Looping Flips the Script for ConvNets (`arXiv:2612.37755`) — Plus Five Paper Findings Folded Into This Spec
Historically, ConvNets lost to Transformers on long-range tasks for one main reason: a fixed local convolution kernel has a small receptive field unless you stack dozens of distinct parameter-heavy layers. **Looping breaks that trade-off.** When a local ConvNeXt block is applied recurrently over $R$ passes, its effective receptive field grows naturally with $R$ at **zero extra parameters** and **$O(T)$ linear FLOPs**.

In [arXiv:2612.37755](https://arxiv.org/abs/2612.37755) (Yang, Moon & Bhattad, JHU, Dec 22, 2026), parameter-matched **Looped ConvNeXt** (ConvNeXt V2 + GRN) beat strong Looped ViTs across every recurrence depth $R \in \{1..6\}$:
- **ImageNet-1K:** `81.53%` vs `79.50%` top-1 at matched 12M params / ~10 GFLOPs (`LC-U4` in 4 passes vs `ViT-5 middle` in 6).
- **DINO Self-Supervised Learning:** `67.72%` vs `66.66%` k-NN accuracy (`+3.78%` linear probe) using **`38%` fewer inference FLOPs**.
- **256×256 Diffusion Generation:** `FID 3.80` vs `4.67` (with CFG `w=1.75`) and `18.93` vs `24.97` (without CFG) vs parameter-matched Hourglass Looped SiT.

**Five Critical Paper Findings (Tables 2, 4, 6, 17, Sec. 4.3, Sec. 6, Appendices F.3 & G) Directly Folded Into `EXP-0013`:**
1. **Table 6 Reality Check — Isotropic vs. Hourglass (Key Caveat for Flat 1D Text):** On a flat isotropic `16×16` grid (closest analog to a flat 1D token stream), Looped SiT actually *slightly edged out* Looped ConvNeXt (`18.49` vs `18.65` unguided FID at `6×4`). ConvNeXt's decisive win (`18.93` vs `24.85`, `3.7×` fewer FLOPs) came from **hierarchical / coarse-grid looping (Hourglass)** plus **per-block cross-pass state passing** (Sec. 4.3: *"each block also passes its own state to the same block on the next pass"*). Therefore `EXP-0013` must **not** rely on a naive flat `K=7` isotropic conv alone: we combine **dual-scale dilation (`d=1 + d=4`)**, **per-block cross-pass state carry (`alpha_loop_conv`)**, and the **1-in-4 global `OCA-v1` sharp-click layer** in Phase 1, then advance to a true **1D Hourglass (`P=16` coarse gist loop)** in Phase 2.
2. **Section 6 Gold Nugget — Pass-Specific Depthwise Spatial Filters (`0.00%` Extra FLOPs, `<0.08%` Extra Params):** Because `>98%` of ConvNeXt parameters live in pointwise channel-mixing (`8C²`) while depthwise spatial filters are `<2%`, the authors point out that sharing the heavy channel projections across passes while giving each pass $r$ its own spatial filter adds negligible parameters at **zero extra FLOPs**—critical once later passes' neighbors already carry `73 → 145 → 217`-token context! We include **per-pass depthwise filter banks** (`w_dw_fine[r], w_dw_med[r]` indexed by `min(r, max_loop_adapters - 1)`, initialized identically from pass `0` for `0.000e+00` Step-0 parity & stationarity beyond `r >= max_loop_adapters`).
3. **Appendix G / Fig. 4b — Superior Test-Time Loop Extrapolation:** Looped ConvNeXt's per-pass update is naturally contractive (`δ_k = 0.67×` random init vs `1.54×` for ViT). Running a 6-pass DINO ConvNeXt at 7–8 passes *improved* k-NN (`67.72% → 67.95%`) while ViT collapsed **`-18.3` points**; adding `+2` extra passes dropped supervised ConvNeXt only `0.29%` vs `-4.24%` for a single extra ViT pass. This directly strengthens `SeedV0Model`'s `R=2 → 3 → 4 → 6` test-time scaling and `EXP-0010` Zero-CoT extrapolation.
4. **Table 2 & Section 5.3 — Validates `Preamble(1) → Core(4)×R → Coda(1)` + Early-Exit Supervision:** Looping *all* 6 ViT blocks collapsed `-5.67%` by `r=6`, whereas keeping the first and last blocks distinct (`middle` loop) stayed monotonic. Adding an auxiliary loss on randomly sampled earlier passes (Table 17, matching our `--loop-supervise`) lifted 2-pass effective receptive field coverage from `37% → 84%` of the 4-pass field.
5. **Appendix F.3 — HBM Bandwidth Trap & Mandatory Triton Fusion Gate:** Depthwise convs are low-FLOP / high-HBM-traffic; re-reading and rewriting changing feature maps on every loop pass can erase `-22%` FLOP savings unless fused. The authors specifically recommend **fusing depthwise conv + normalization**. Thus `C1/C2` first validate BPB/OOD signal in compiled PyTorch, and on signal confirmation we fuse `causal dual-scale dwconv1d + Pin(4)/norm + SiLU gate` into a single Blackwell Triton kernel (`packages/kernels/src/model1/kernels/triton/convnext1d.py`) to realize the full `M_wallclock`.

### 1.2 The Cognitive Reading Analogy ("Fuzzy Skim + Sharp Click")
Unlike 2D images—where 4–6 looped $7 \times 7$ convolutions already cover a $16 \times 16$ patch grid—language and code require exact arbitrary-distance associative recall (e.g., binding `x = 42` defined 4,000 tokens earlier). Pure local convolutions fail exact needle-in-a-haystack retrieval.

Yet human reading does **not** run $O(T^2)$ full-history attention on every single word either:
1. **Fuzzy Local Skim (~75% of processing):** Most tokens (`"the"`, `"of"`, syntactic glue, boilerplate code structure) only require local phrasal/clause integration—skimming forward smoothly without re-reading the whole chapter.
2. **Sharp Associative "Click" (~25% of processing):** When meaning pivots, a variable must be recalled, or internal surprisal (NLL) spikes, the reader scans back fuzzily over gist chunks until a high-salience landmark token *clicks* into place, dropping internal uncertainty immediately.

### 1.3 Direct Alignment with Model 1 FLOP Attribution (`COMPUTE_MULTIPLIERS_ANALYSIS.md`)
Our live ablation on `SeedV0Model` showed:
- **Attention** (`RingGQA + Qwen3Gate + SDPA`) consumes **`32.6%` of trunk FLOPs** and **`36.3%` of layer wall-clock** (`O(T^2)` scaling + KV-cache bandwidth).
- **`SharedQuatHub`** delivers **`2.1×` higher `ΔCE / FLOP`** than routed experts.
- **`Canon-A/B/C`** causal depthwise short-convs deliver **`+39.8 mnat`** for **`0.1%` of FLOPs**.
- **`Free-Slot OCA-v1 + ICLM`** (`EXP-0011` + `EXP-0012`) just achieved **`138%` super-additive synergy (`-54.7 mnat` / `1.0749 BPB`)** by letting 2D Hamiltonian energy-resonance bands ($\|\boldsymbol{\epsilon}_i - \boldsymbol{\epsilon}_j\|_2^2$) and valence salience ($\boldsymbol{\gamma}_i \cdot \mathbf{s}_j$) form sharp cross-document bonds inside FlashAttention at `0.00%` extra SDPA FLOPs.

**Central Hypothesis (`EXP-0013`):** *Replacing **3 of the 4** looped `Core` GQA layers with $O(T)$ ring-isolated **Multi-Scale Causal ConvNeXt-1D** blocks ("Fuzzy Skim") while preserving **1 full-context `OSAI-Softmax + Gaussian-Lens + Free-Slot OCA-v1`** layer per loop pass ("Sharp Click") will:*
1. Eliminate **~24% of trunk FLOPs**, **~25–30% of layer wall-clock**, and **75% of Core KV-cache VRAM** (compared to `4/4` GQA, and without `Spin-DeltaNet`'s `40.5 GB` VRAM / slow recurrent scan tax).
2. Expand effective local receptive field naturally across loop passes $R = 2 \to 4$ (`~73 → ~145 → ~217 → ~289` tokens) while the 1-in-4 `OCA-v1` layer executes exact arbitrary-distance recall & multi-hop reasoning on every loop pass.
3. Deliver **`M_FLOP ≈ 1.20×–1.30×`** and **`M_wallclock ≈ 1.25×–1.35×`** over our Gen-6 champion `exp12-s1-zeroflop-stack` (`1.0749 BPB`)—either by keeping the speedup directly (iso-wallclock) or reinvesting freed FLOPs into `SharedQuatHub` width / longer training.

---

## 2. Phase 1 Architecture: `RingConvNeXt1D` & `attn_pattern="convnext_3_1"`

### 2.1 Looped Trunk Topology (`Preamble(1) → Core(4) × R → Coda(1)`)

```mermaid
flowchart LR
    X["Tokens + Engram(0) + PLE"] --> Pre["Preamble(1): OSAI-Softmax + Gaussian-Lens + OCA-v1"]
    Pre --> L0["Core L0: RingConvNeXt1D (K=7 + d=4, O(T) Skim)"]
    L0 --> L1["Core L1: RingConvNeXt1D (K=7 + d=4, O(T) Skim)"]
    L1 --> L2["Core L2: RingConvNeXt1D (K=7 + d=4, O(T) Skim)"]
    L2 --> L3["Core L3: OSAI-Softmax + Gaussian-Lens + OCA-v1 (Sharp Click)"]
    L3 -->|"Loop R = 2..4 (+ Loop-MoE Bias)"| L0
    L3 --> Coda["Coda(1): OSAI-Softmax + Gaussian-Lens + OCA-v1"]
    Coda --> Head["Backout + Final Norm + 64K Cut-CE"]
```

- **Why keep `Preamble(1)` and `Coda(1)` as full `OCA-v1` attention?**
  - `Preamble(1)` establishes global Layer-0 Key/Value residuals (`k_0`, `v_0`) and initial long-range context before looping begins.
  - `Coda(1)` performs final global readout across all refined loop states before LM-head projection.
  - Inside the heavily repeated `Core(4) × R` loop (which executes `2×–4×` per forward pass!), **75% of attention layers become $O(T)$ parallel causal convolutions**, cutting Core KV-cache by `4×` and Core attention FLOPs by `75%`.

### 2.2 Exact `RingConvNeXt1D` Module Design (Zero-Shock Growable & `fullgraph=True` Safe)

Drop-in replacement for `self.attn` inside `SeedV0Layer` (`model.py`), obeying every Model 1 invariant:

1. **Ring-Factored Input Projection (`grow_width_` exact `0.000e+00` drift):**
   - For each ring $c \in \{0..C-1\}$, scale `x_sc = x * alpha_in[c]` (new rings init `alpha_in[c] = 0.0` → zero Step-0 drift!).
   - Project `u_gate, u_val = linear_op(x_sc, W_in, use_fp8=self.use_fp8).chunk(2, dim=-1)` (width $2 \times D_{\text{mix}}$, where $D_{\text{mix}} = d_{\text{model}}$ or $1.5 \times d_{\text{model}}$).
2. **Dual-Scale Strictly Causal Pass-Specific Depthwise Convolution (`O(T)` parallel, zero right leakage, `0%` extra FLOPs):**
   - Split channels cleanly into two parallel scales:
     - **Fine Local Branch ($K = 7$, dilation $d = 1$, left-pad $= 6$):** Captures exact word/subword grammar, brackets, operator precedence, and local code indentation.
     - **Medium Horizon Branch ($K = 7$, dilation $d = 4$, left-pad $= 24$):** Spans `25` tokens per layer (`73` tokens per Core pass, `~217` tokens at `R = 3`, `~289` tokens at `R = 4`) without blowing up kernel parameter count!
   - **Pass-Specific Spatial Filter Bank (folded from `arXiv:2612.37755` Sec. 6):** Because depthwise spatial weights are `<0.08%` of model parameters (`4 × 7 × 512 = 14K` params/layer), each loop pass `r_idx = min(pass_idx, max_loop_adapters - 1)` selects its own depthwise kernel bank (`dw_fine[r_idx]`, `dw_med[r_idx]`) while **100% sharing** the heavy FP8 channel-mixing projections (`W_in`, `W_o`). Early passes specialize in local syntax; deeper passes filter clause/paragraph representations at **`0.00%` extra FLOPs**, while clamping `r_idx` preserves test-time stationarity for `R > max_loop_adapters` (`EXP-0010` / Appendix G).
   - Strictly causal left-only padding: `F.pad(x_t, ((K - 1) * dilation, 0))` → guaranteed exact autoregressive causality (`lg(x[:, :t]) == lg(x_fut[:, :t])` to `< 1e-6`).
   - **Optional EOD Boundary Guard:** When `--mask-eod-cross-doc` / `--doc-mask` is active (or inside a fused Triton kernel), zero out convolution taps crossing `eod_id` so unrelated documents never smear across boundaries.
3. **Input-Dependent Gating + Global Response Normalization (ConvNeXt V2 GRN, Causal Adaptation):**
   - **Critical Causality Note on GRN:** Standard vision ConvNeXt V2 computes spatial L2 norm across the *entire* image (`norm(x, dim=seq)`), which **violates autoregressive causality** in language models!
   - **Causal Sequence GRN (Exact Drop-In):** Compute either:
     - **Option A (Strictly Causal EMA/Prefix RMS-GRN):** Normalize each channel using its causal cumulative mean-square energy $g_t = \sqrt{\frac{1}{t+1}\sum_{s \le t} h_{s}^2 + \epsilon}$, then rescale competitively across channels: $n_t = g_t / (\text{mean}_c(g_t) + \epsilon)$, $y_t = h_t + \gamma \cdot (h_t \odot n_t) + \beta$ (zero-init $\gamma, \beta$!).
     - **Option B (Instantaneous Channel-Competitive GRN + `Pin(4)` Norm):** Use our existing fused Blackwell `pin4_ring_rmsnorm` across channels + SwiGLU/SiLU gating `y = F.silu(u_gate) * h_conv` — `100%` parallel, `0` prefix scan, `0` causality risk! *(Test Option B first as `C1`, ablate Causal Prefix-GRN in follow-up.)*
4. **Ring-Factored Output Projection (`W_o`):**
   - `out = linear_op(y, W_o, use_fp8=self.use_fp8)` (initialized with `res_std = 0.02 / sqrt(2 * n_layers)`), using standard Blackwell Rowwise FP8 + PolarExpress NorMuon + CautiousWD. Note parameter parity: at `D_mix = d_model`, `W_in (d → 2d) + W_o (d → d) = 3d²` matches `RingGQA` (`wqkv = 2d² + wo = d² = 3d²`) almost identically while dropping 75% of Core SDPA/RoPE/Spin(4)/DiffAttn FLOPs and KV-cache.
5. **Per-Block Cross-Pass State Carry (Promoted from Optional to Core Design via `arXiv:2612.37755` Sec. 4.3):**
   - In the paper's winning Hourglass ConvNeXt, *"each block also passes its own state to the same block on the next pass."* `RingConvNeXt1D` maintains a bounded zero-init `alpha_loop_conv` residual carrying the previous loop pass's convolved state (`h_conv^{(r)} = h_conv^{(r)} + tanh(alpha_loop_conv) * h_conv^{(r-1)}`), letting deeper passes refine multi-scale context progressively at `0%` extra FLOPs while remaining strictly `0.000e+00` Step-0 drift. Meanwhile `SeedV0Model.run_trunk` routes `Preamble(1)`'s Layer-0 `k_0, v_0` residuals cleanly past `Core L0..L2` into `Core L3` (`OCA-v1`) and `Coda(1)`, preserving Cross-Loop Q/K state on `Core L3`.

### 2.3 Receptive Field & Compute Budget Math (`d=512`, `T=512`, `R ∈ {2,3,4}`)

| Metric (Core 4 Layers, `d=512`) | `exp12-s1` (`4/4` GQA+OCA-v1) | **`convnext_3_1`** (`3` ConvNeXt1D + `1` OCA-v1) | Delta |
| :--- | :---: | :---: | :---: |
| Core Attention (`QKV + SDPA + W_o`) Layers | `4` | **`1`** | **`-75%` SDPA FLOPs** |
| Core KV-Cache Bytes / Token | `100%` | **`25%`** | **`4×` KV Compression** |
| Total Active Trunk FLOPs / Token (`T=512`) | `1.00×` | **`~0.76×`–`0.82×`** | **`-18%` to `-24%` FLOPs** |
| Conv Local Receptive Field (`R=1 / 2 / 3 / 4`) | `4` (Canon-A/B/C) | **`73 / 145 / 217 / 289` tok** | **Grows linearly with `R`** |
| Global Arbitrary-Distance Recall per Loop | Yes (`4` layers) | **Yes (`1` OCA-v1 layer/loop + Preamble + Coda)** | Preserved |
| Zero-Shock `grow_width_` / `grow_depth_` | Yes (`<1e-5`) | **Yes (`<1e-5`, ring-factored)** | Full compatibility |

---

## 3. Phase 2 Extension: True "Fuzzy Skim + Sharp Click" Sparse Recall (Long Context `T = 4K..128K`)

Once `convnext_3_1` proves out at `T = 512`, the 1-in-4 full-context **OCA-v1** layer naturally unlocks the second half of the human-reading model for long-context scaling (`T = 4K..128K`):

1. **Learned Surprisal / Valence Landmark Index (Reusing `OCA-v1` Slots 6–7!):**
   - Every token already computes a 2D key valence salience vector $\mathbf{s}_j = (s_{j,1}, s_{j,2}) \in (-1, 1)^2$ and 2D orbital energy coordinates $\boldsymbol{\epsilon}_j \in (-1, 1)^2$ inside `OCA-v1`.
   - Define each key token's scalar **landmark importance score**:
     $$\rho_j = \sigma\left(w_\rho^\top [\mathbf{s}_j, \|\mathbf{k}_j\|_2, \Delta h_j]\right) \in (0, 1)$$
     (optionally supervised lightly with local NLL / surprisal so high-NLL content words—definitions, variable names, theorem premises, pivot conjunctions—get $\rho_j \to 1$, while predictable boilerplate tokens like `"the"`, `"of"`, whitespace get $\rho_j \to 0$).
2. **Two-Tier Context Memory for the 1-in-4 Sharp-Click Layer:**
   - **Tier 1 — Fuzzy Skim Gist Stream (`O(T / P)` tokens, e.g. `P = 16`):** Salience-weighted pooled summary keys/values per 16-token block:
     $$\bar{k}_b = \frac{\sum_{j \in b} \rho_j k_j}{\sum_{j \in b} \rho_j + \epsilon}, \qquad \bar{v}_b = \frac{\sum_{j \in b} \rho_j v_j}{\sum_{j \in b} \rho_j + \epsilon}$$
     This lets every query fuzzily skim the entire 32K document in only `2,048` coarse gist slots!
   - **Tier 2 — Sharp Click Landmarks (Top-`K` salient tokens + Local Window `W = 256`):** Retain exact full-resolution $(k_j, v_j, \boldsymbol{\epsilon}_j, \mathbf{s}_j)$ strictly for the top `15%–25%` highest-salience tokens (or tokens inside the top-`m` gist blocks that "clicked" with high attention weight during the fuzzy skim pass!).
   - **Loop Synergy:** On Loop Pass `r = 0`, the 1-in-4 OCA-v1 layer skims the coarse gist stream + local window; if a query's uncertainty stays high, Loop Passes `r = 1..3` expand the top-`m` "clicked" blocks at full token resolution—**literally implementing re-reading only the paragraph that drops your internal NLL!**

---

## 4. Controlled Experiment Protocol (`EXP-0013` in ReiShI)

All runs execute on `NVIDIA RTX PRO 6000 Blackwell` using the exact `EXP-0012` harness (`d=512`, `n_rings=2`, `B=128`, `T=512`, `OSAILABS/model1-pretrain-{math,code,web,science}` `35.2/25.0/25.0/14.8`, `PolarExpress NorMuon + CautiousWD + Eigen-SWA + ICLM + Free-Slot OCA-v1 + Loop-MoE`, `torch.compile(fullgraph=True)`, `--seed 42`):

| Arm | Architecture & Packing | Budget Control | What It Tests |
| :--- | :--- | :---: | :--- |
| **`C0` (Control)** | `exp12-s1-zeroflop-stack` (`4/4` GQA + OCA-v1, `1.0749 BPB`) | `50M` tok (`1.00×` FLOPs) | Gen-6 Pareto champion baseline |
| **`C1` (Iso-Token)** | `attn_pattern="convnext_3_1"` (`k_hub=2`) | `50M` tok (`~0.78×` FLOPs) | Direct BPB/OOD retention while saving ~22% FLOPs & 75% Core KV |
| **`C2` (Iso-FLOP, Reinvest)** | `convnext_3_1` + reinvested FLOPs (`k_hub=3` or `4`, or wider Conv `1.5×`) | `50M` tok (`~1.00×` FLOPs) | Does pouring freed attention FLOPs into `SharedQuatHub` beat `1.0749 BPB`? |
| **`C3` (Iso-Wallclock)** | `convnext_3_1` (`k_hub=2`) trained for exact same GPU-seconds as `C0` | `~65M` tok (`1.00×` wall-clock) | True end-to-end wall-clock compute multiplier (`M_wallclock`) |
| **`C4` (ICLM Mix Ablation)** | Winning `C1/C2` + `75% ICLM / 25% Best-Fit` packing | `50M` tok | Tests whether mixing 25% non-topical breaks recovers `28%` counterfactual OOD while keeping `1.07x BPB` |

### 4.1 Mandatory Unit Tests & Verification Gates (Before Launching GPU Run)
1. **Strict Autoregressive Causality (`test_convnext_3_1_causality`):** Mutating `x[:, 10:]` produces `< 1e-5` max logit diff on `logits[:, :10]` across `R = 3` loops and non-divisible sequence lengths (`T = 19`, `T = 37`).
2. **Exact Zero-Shock Growth Parity (`< 1e-4` FP32 drift):** Verify `grow_width_(1)`, `grow_depth_("core", 1)`, `grow_hub_(1)`, `add_experts_(2)`, and `SafeTensors` save/load roundtrip on `attn_pattern="convnext_3_1"`.
3. **Zero Graph Breaks (`torch.compile(fullgraph=True)`):** Verified on Blackwell BF16 + FP8 (`--fp8`) with `compile_graph_breaks == 0`.
4. **Needle-in-a-Haystack / Associative Recall Smoke Check:** Verify `convnext_3_1` maintains `>= C0` `logic_bind` and `arith_s1/s2` NLL (confirming 1-in-4 OCA-v1 attention preserves exact variable binding).

### 4.2 Promotion Criteria (ReiShI Gen-7 `MultiplierWaterfall`)
- **Promote to Gen 7** if `C1`/`C2`/`C3` achieves **`M_FLOP >= 1.15×`** AND **`M_wallclock >= 1.15×`** over `C0` (`1.0749 BPB`) with zero regression in `R2 → R3` loop gain or `160`-prompt OOD reasoning NLL.
- **If `C1` succeeds at `T=512`:** Fuse dual-scale causal `dwconv1d + SiLU gate` into a single Blackwell Triton kernel (`packages/kernels/src/model1/kernels/triton/convnext1d.py`) to eliminate Python `F.pad`/`Conv1d` HBM round-trips, then advance directly to **Phase 2 (Two-Tier Fuzzy-Skim + Sharp-Click OCA-v1 Sparse Recall)** at `T = 4096..16384`.
