# RFC 0002: `Sauers/daughter-eim1` Architectural Forensics & Planned Single-Axis Compute-Multiplier Experiments

- **Status:** Draft (Forensics Complete — Experiments Registered in ReiShI)
- **Authors:** @osailabs
- **Date:** 2026-12-24
- **Affected Layers:** Layer 2 (`packages/models` — `SeedV0` / `C5` output head, attention keys, embedding factorization) | Layer 3 (`experiments/` — controlled `d=512` STEM & Zero-CoT ablations)

---

## 1. Motivation & Context

`Sauers/daughter-eim1` (`sha: 1b49d8f5743cfd0d6be303f63105ca12a6844371`, extracted verbatim from OpenAI's public Dec 2026 EIM-1 poetry sampler) is a **638,976-float** (`491,520` trainable + `147,456` fixed prior) 2-layer, `d=128`, 384-character Chinese poetry LM trained in just **400 steps** by an autonomous swarm of OpenAI's internal EIM-1 agents across 100+ iterative runs.

Because it was pushed to extreme sample efficiency (`400` steps on a tiny corpus) with a non-standard 75-line Transformer formulation, we performed full tensor, SVD, and live mechanistic ablations on all 32 tensors in `model.safetensors` to separate **genuinely transferable architectural compute multipliers** for OSAI Model 1 (`SeedV0` / `EXP-0013 C5` / `Zero-CoT`) from 639K-scale poetry hacks.

---

## 2. Complete Architectural Forensics of `Sauers/daughter-eim1`

### 2.1 Exact Parameter Inventory (`638,976` total = `491,520` trainable + `147,456` fixed priors)

| Group | Tensors | Shape | Count | Trainable? | Verified Forensic Structure |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Token Word Residual** | `input.word`, `output.word` | `[128, 384]` × 2 | `98,304` | Yes | Per-token residual (`‖in‖=7.31`, `‖out‖=6.73`); untied (`cos(E_in, E_out) = 0.1004`) |
| **Descriptor Adapters** | `input.meaning`, `output.meaning` | `[128, 128]` × 2 | `32,768` | Yes | Linear adapters mapping shared `descriptors` into input/output spaces (`‖in_m@D‖=13.86`, `‖out_m@D‖=11.55` — **`1.7–1.9×` larger** than word residuals!) |
| **Semantic Descriptors** | `descriptors` | `[128, 384]` | `49,152` | **No (fixed)** | Effective rank `94.4/128`; strong semantic/co-occurrence clusters (`月↔年/歲/星/日/夜`, `我↔你/妳/他/們/她`, `春↔夏/冬/秋`, `雨↔雪/風/水/雲`, `歌↔曲/音/詩/樂`, `？↔~/\n/。/，`) |
| **Unigram Log-Prior** | `bias` | `[128, 384]` | `49,152` | **No (fixed)** | **Zero** positional variation (`max_row_diff = 0.0000` across `t=0..127`); pure static unigram log-frequency prior (`corr(bias[0], -log(rank+1)) = 0.9621`) |
| **Log-Distance Biases** | `position.0`, `position.1`, `position.2` | `[128, 128]` × 3 | `49,152` | **No (fixed)** | **100% pure Toeplitz** (`max_non_toeplitz = 0.00e+00`) centered on **`d = 1` (previous token!)**, NOT `d = 0`:<br>• `pos.0`: $-2.50 \ln(|d - 1| + 1)$ (sharp local; `d=0` damped `-1.733` like `d=2`)<br>• `pos.1`: $-0.70 \ln(|d - 1| + 1)$ (broad context; `d=0` damped `-0.485`)<br>• `pos.2` *(pointer)*: $+0.70 - 0.45 \ln(|d - 1| + 1)$ (peaked `+0.70` at `d=1`, `+0.388` at `d=0` & `d=2`) |
| **Trunk Attention (2L × 2H)** | `layers.{0,1}.heads.{0,1}.{q,k,v,o}` | `[128, 128]` × 16 | `262,144` | Yes | Full-width per-head (`d_head = d_model = 128`) + **Half-Shifted Keys** (`k[:64]` from `t-1`, `k[64:]` from `t`); RMSNorm pre-norm without affine gamma |
| **Trunk MLP (2L)** | `layers.{0,1}.{first,second}` | `[128, 128]` × 4 | `65,536` | Yes | Tiny `1×` ReLU MLP (`eff_rank`: `first=82–86`, `second=62`) |
| **Unified Copy-Pointer Head** | `pointer.q`, `pointer.k` | `[128, 128]` × 2 | `32,768` | Yes | Single `[V + T]` unified softmax over `logits` + `pointer_scores`, folded via `scatter_add_` onto `ids`; **`K[:64](t-1)` norm (`4.047`) is `1.23×` stronger than `K[64:](t)` (`3.288`)** |

### 2.2 Live Mechanistic Ablation Results (`16` generated poems × `95` tokens = `1,520` positions; `67.5%` in-context repeat rate)

| Ablation | NLL | PPL | Total `ΔNLL` | Repeat Tokens `ΔNLL` | Novel Tokens `ΔNLL` | Mechanistic Diagnosis |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Full `daughter-eim1`** | `2.2178` | `9.19` | `—` | `—` | `—` | Mean copy mass `30.8%` (`37.7%` on repeats, `16.4%` on novel, p95 `72.7%`, max `94.6%`) |
| **Remove `descriptors` branch** | `3.2743` | `26.43` | **`+1.0565`** | `+0.8556` | **`+1.4739`** | **#1 largest driver** — cross-token gradient sharing dominates in low-step / tail-token regimes |
| **Remove static unigram `bias`** | `2.8538` | `17.35` | **`+0.6361`** | `+0.5385` | `+0.8388` | Eliminates early-step token frequency burn-in |
| **Remove Half-Shifted Keys (all heads)** | `2.6706` | `14.45` | **`+0.4528`** | **`+0.6229`** | `+0.0996` | Destroys 1-layer native induction across trunk + pointer |
| **Remove `word` residual (keep `desc`)** | `2.6499` | `14.15` | `+0.4321` | `+0.3208` | `+0.6633` | Both prior and per-token residual are strongly additive |
| **Remove Copy-Pointer Head** | `2.5958` | `13.41` | **`+0.3780`** | **`+0.6580`** | **`-0.2035`** | Huge `+658 mnat` win on repeats, **but fixed `+0.70` bias leaks `16.4%` mass on novel tokens (`-204 mnat` tax!)** |
| **Remove Half-Shift on `pointer` ONLY** | `2.5923` | `13.36` | **`+0.3745`** | **`+0.5598`** | `-0.0104` | **99.1% (`0.3745 / 0.3780`) of the Copy-Pointer Head's entire gain comes from coupling it with Half-Shifted Keys!** |
| **Remove `position.0/1/2` log-bias** | `2.4791` | `11.93` | `+0.2613` | `+0.1816` | `+0.4269` | `d=1`-centered log decay guides local vs broad specialization |

### 2.3 Key Engineering Insights Extracted
1. **Pointer Copy × Half-Shifted Keys Is a Coupled Circuit (`99.1%` synergy):** Without shifting the first half of `pointer.k` by 1 token (`k_j = [k_{j-1}^{:H/2}, k_j^{H/2:}]`), a copy head can only match $x_t$ to $x_j$ (stuttering), losing `99.1%` of its value. With half-shifted keys, matching $q_t$ to $k_{j-1}$ immediately retrieves `ids[j]` — turning the **output head itself into a zero-bottleneck 1-layer induction circuit**.
2. **Fixing `daughter`'s Novel-Token Copy Leak (`-0.2035 nats`):** Because `daughter` hard-coded `+0.70` onto `position.2` without a context-dependent off-switch, it wasted `16.4%` probability mass on copy slots even when the next token was novel. Adding a **learned per-token copy offset $b_{\text{copy}}(x_t)$** (zero-shock initialized at `-4.0` so initial copy mass `< 2%`) directly fixes this flaw.
3. **Prior-Plus-Residual Embeddings Give Free Cross-Token Gradient Sharing at `0` Inference FLOPs:** Folding `W_word + W_meaning @ D_prior` into standard `embed.weight` / `lm_head.weight` at export costs **zero inference parameters and zero inference FLOPs**, while letting every rare/tail token in a `64K` BPE vocabulary borrow semantic & byte-morphological structure from step 1.
4. **`d = 1`-Centered Log-Distance Prior (`-c · ln(|d - 1| + 1)`):** Peaking attention prior on the *previous* token (`d = 1`) and damping self-attention (`d = 0`) avoids wasting attention entropy on `x_t` (already in the residual stream) while remaining strictly Toeplitz and length-extrapolatable.

---

## 3. Planned Strictly Single-Axis Experiments (Anchored on `EXP-0013 C5`)

Per the `EXP-0015` lesson (*never bundle multiple unverified changes*), each mechanism is isolated as its own single-axis run directly on our proven `EXP-0013 C5` frontier baseline (`60.5M–62.6M` `d=512`, `convnext_3_1` + `OCA-v1` + `Loop-MoE` + `ICLM` + `PolarExpress NorMuon`, `50M` OSAILABS 4-domain STEM cold-start @ `1.0696 BPB`, `256.9k tok/s`).

### Experiment `D1` (Priority 1 — Highest Expected Value/FLOP): Unified Vocab + Copy-Pointer Softmax Head with Half-Shifted Keys & Learned Copy Offset (Cut-CE Exact)

- **Mechanism:**
  - From final RMSNorm hidden state $h_t \in \mathbb{R}^d$, project $q_t = W_q^{\text{ptr}} h_t \in \mathbb{R}^{d_{\text{ptr}}}$, $k_t^{\text{raw}} = W_k^{\text{ptr}} h_t \in \mathbb{R}^{d_{\text{ptr}}}$ (`d_ptr = 128`, `<0.3%` FLOPs, `+0.13M` params at `d=512`).
  - Apply **DocMask-safe Half-Shifted Keys**:
    $$k_j = \big[\mathbf{1}[\text{doc}_j = \text{doc}_{j-1}] \cdot k_{j-1}^{\text{raw}}[:H/2], \; k_j^{\text{raw}}[H/2:]\big]$$
  - Compute per-token learned copy offset $b_{\text{copy}}(h_t) = w_g^\top h_t + b_0$ (initialized `w_g = 0, b_0 = -4.0` for zero-shock CPT / rung growth) and learned log-recency slope $c_{\text{ptr}} > 0$:
    $$s_{t,j} = \frac{q_t^\top k_j}{\sqrt{d_{\text{ptr}}}} + b_{\text{copy}}(h_t) - c_{\text{ptr}} \ln(|t - j - 1| + 1), \quad j \le t,\; \text{doc}_j = \text{doc}_t$$
  - **Exact Cut-CE / Linear-Memory Loss Fusion (never materializes `[B, T, V]`!):**
    Given standard Cut-CE vocab partition $\log Z_{\text{vocab}}(t) = \operatorname{logsumexp}_v z_{t,v}$ and target vocab logit $z_{t, y_t}$:
    $$\log Z_{\text{copy}}(t) = \operatorname{logsumexp}_{j \le t,\, \text{doc}_j=\text{doc}_t} s_{t,j}, \qquad s_{\text{match}}(t) = \operatorname{logsumexp}_{\substack{j \le t,\, \text{doc}_j=\text{doc}_t \\ \text{ids}_j = y_t}} s_{t,j}$$
    $$\mathcal{L}_t = \operatorname{logaddexp}\big(\log Z_{\text{vocab}}(t),\, \log Z_{\text{copy}}(t)\big) - \operatorname{logaddexp}\big(z_{t, y_t},\, s_{\text{match}}(t)\big)$$
    *(When $y_t$ has not appeared in the current document, $s_{\text{match}}(t) = -\infty$ and $\operatorname{logaddexp}(z_{t,y_t}, -\infty) = z_{t,y_t}$.)*
- **Zero-Shock Rung Growth Compatibility:** `W_q^ptr`, `W_k^ptr`, `w_g` grow cleanly via zero-padded column expansion; `b_0 = -4.0` starts copy mass `<2%`.
- **Evaluation & Acceptance Gate:**
  - Exact unit test verifying Cut-CE fused loss matches naive `[B, T, V + T]` softmax + `scatter_add_` to `< 1e-5` (FP32) with packed `doc_ids`.
  - Beat `C5` (`1.0696 BPB`) by **`≥ -8 mBPB`** on 50M `d=512` STEM cold-start, with strongest lift on **Code** & **Math**, **≤ +2 mnat** (ideally negative) delta on novel tokens, **`≥ +5%`** absolute jump on Zero-CoT / Needle / Verbatim-Copy OOD probes, and **`< 3%`** wall-clock overhead.

### Experiment `D2` (Priority 2 — Zero-FLOP Trunk Ablation): DocMask-Safe Half-Shifted Keys in `C5` GQA Layers (vs `Canon-B` K/V Conv & `d=1`-Centered Log-Bias)

- **Mechanism (3 strictly isolated arms on exact `C5`):**
  - **`D2a` (`half_shift_k`):** Apply DocMask-safe `k = cat([shift1(k[..., :half]), k[..., half:]])` before RoPE/Spin(4) inside `C5`'s GQA layers (`0` extra params, `0%` extra FLOPs).
  - **`D2b` (`canon_b_kv`):** Learned `K=4` depthwise causal conv (`Canon-B`) on `K` and `V` (generalized version used by Inkling-2 `k_sconv`/`v_sconv`, `+0.15%` FLOPs).
  - **`D2c` (`d1_log_bias`):** Test `d=1`-centered log-distance bias `-c_h · ln(|d - 1| + 1)` (damping `d=0` self-attention) inside GQA alongside `OCA-v1` Free-Slot.
- **Evaluation & Acceptance Gate:** Beat `C5` (`1.0696 BPB`) strictly iso-FLOP and iso-wallclock (`≥ -4 mBPB` or faster step-100..500 induction convergence on OOD copy/binding probes).

### Experiment `D3` (Priority 3 — Zero-Inference-Cost Embedding Prior): Factorized Distributional + Byte-Morphological Prior-Plus-Residual Embeddings + Unigram Log-Prior

- **Mechanism:**
  - Precompute frozen unit-normalized `D_prior [256, 64K]` once on CPU (`~30s`):
    - `128` dims: truncated SVD of PPMI bigram/skip-gram co-occurrence over 100M tokens of `OSAILABS/model1-pretrain-{math,code,science,web}`.
    - `128` dims: UTF-8 byte 2/3/4-gram + casing/script morphological descriptor per BPE token string.
  - Parameterize `E_in = W_in_word + W_in_meaning @ D_prior` and `E_out = W_out_word + W_out_meaning @ D_prior` (`+0.26M` training-only adapter params at `d=512`), plus optional corpus unigram log-prior init on `lm_head.bias`.
  - **Zero-Cost Fold at Export:** Before checkpoint save / inference / rung growth, fold `W_word.add_(W_meaning @ D_prior)` so exported checkpoints have **exact standard `embed.weight` and `lm_head.weight` (`0` extra inference params, `0` extra inference FLOPs)**.
- **Evaluation & Acceptance Gate:** Evaluate separately on **overall 4-domain BPB** and **tail-50K rare-token BPB** at `10M / 25M / 50M` tokens on `C5` (honestly testing whether early sample-efficiency gains persist past `50M` tokens alongside our existing PLE + 3-tier Engrams).

---

## 4. Hardware & Framework Impact

- **NVIDIA Blackwell / CUDA:**
  - `D1` adds one `[B, T, T]` causal `d_ptr=128` matmul (`<0.15 ms` at `T=1024`) plus fused Triton `logaddexp` with existing Cut-CE (zero `[B, T, V]` materialization).
  - `D2a` is a single view/roll op on `K` before SDPA/FlashAttention (`~0 ms`).
  - `D3` folds away completely at export; during training, `W_meaning @ D_prior` is a single `[d, 256] × [256, 64K]` GEMM per step (or computed only on unique active token IDs in the batch!).
- **Google TPU (XLA / Pallas):** All three express purely in `jax.numpy` (`jnp.roll` + doc mask, `jax.scipy.special.logsumexp`, static matrix multiply); `D1`'s `scatter_add_` only runs at inference (training uses exact `logsumexp` over matching positions).
- **Tenstorrent (TT-XLA / TT-Metalium):** `D2a` and folded `D3` have zero TT runtime overhead; `D1` uses standard `T × T` tiled matmul + masked reduce.
- **PyTorch Interop / HF Export:** Folded `D3` requires zero format change; `D1` adds only 3 tiny tensors (`pointer.q`, `pointer.k`, `pointer.gate`) with clean SafeTensors serialization and backward-compatible config flag `use_copy_pointer_head: bool = False`.

---

## 5. Alternatives Considered & Rejected

- **Classic Gated Pointer-Generator (`p_gen * p_vocab + (1 - p_gen) * p_copy`):** Rejected in favor of `daughter-eim1`'s **unified `[V + T]` softmax** (no competing softmax normalization scales, cleaner gradient flow via exact `logaddexp`, and naturally handles `0` context matches).
- **Full-width per-head (`d_head = d_model`) + `1×` ReLU MLP:** Rejected — specific to 639K poetry memorization; our live ablations prove Shared QuatGP Hub + MoE + GQA dominate `nats/FLOP` at `d ≥ 256`.
- **Fixed per-position vocab bias:** Verified `bias` in `daughter-eim1` was actually position-invariant (`corr = 0.9621` with unigram frequency), NOT positional; any true positional vocab bias breaks translation invariance and is rejected.

---

## 6. Verification & Rollout Plan

1. **Order of Execution:** `D1` (highest expected ROI + direct Zero-CoT / Code / Math synergy) → `D2` (`D2a` vs `D2b` zero/micro-FLOP induction shootout) → `D3` (early/tail-token embedding prior test).
2. **Parity Tests:** Bit-exact FP32 Cut-CE vs materialized `[B, T, V+T]` loss test for `D1` (including packed multi-doc boundary non-leakage); zero-shock `grow_width_()` invariance test (`max_diff < 1e-4`) for all three.
3. **ReiShI Governance:** Every arm runs strictly isolated on exact `EXP-0013 C5` seed 42, archives all logs/metrics/reports to `s3://reishi-artifacts/runs/<run_id>/`, and records verdict + `M_FLOP` / `M_wallclock` before any stacking.
