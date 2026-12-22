# Analytical Grokking Radar & Surgical CPT Steering — Research Specification

> **Status:** Future Compute-Multiplier Experiment Spec  
> **Stage-1 Compute Target:** Local `NVIDIA RTX 5060 (8 GB)` (`10,000+` tiny trajectories)  
> **Stage-2 Integration Target:** `experiments/seed_v0_cpt/{optim.py,train_cpt.py,model.py}` (`SeedV0Model`)

---

## 1. Core Hypothesis & Motivation

**Central Hypothesis:** *Generalization phase transitions ("grokking") leave universal, width- and permutation-invariant geometric fingerprints in a module's weight spectrum and gradient dynamics **before** held-out loss drops. An analytical radar trained on thousands of diverse mini-grokking trajectories can localize "hot pre-grokking" layers, attention heads, and MoE experts inside a larger LLM—allowing surgical, zero-risk continued-pretraining interventions that act as a pure compute multiplier.*

Why **Analytical Radar + Surgical Training** beats **Direct Generative Weight Editing**:
- **Zero weight-corruption risk:** The radar is strictly read-only; it never hallucinates or overwrites parameters.
- **Scale & architecture agnostic:** Raw weight coordinates suffer from permutation ($S_d$) and orthogonal gauge ($O(d)$) symmetries and cannot transfer across widths (`d=64 → d=512 → d=4096`). Spectral and gradient-trajectory invariants have fixed dimensionality (~20 floats/module) regardless of width!
- **Tiny storage & compute:** Logging 20 invariant scalars per module every 50 steps across `50,000` trajectories takes only **~1–2 GB** on disk (vs terabytes of raw checkpoints).

---

## 2. Width- & Symmetry-Invariant Module Telemetry (~20 Features)

Every $K$ steps (e.g. `K = 50`), compute a fixed-size feature vector $f_m(t) \in \mathbb{R}^{20}$ for each tracked matrix/module $m$ (`QKV`, `W_o`, `SharedHub`, `MoE Experts`, `LoopAdapters`) using **3-step power iteration** + cached EMA buffers (`< 0.5%` wall-clock overhead):

### 2.1 Spectral Weight Geometry ($W = U \Sigma V^\top$)
1. **Frobenius Norm & Relative Velocity:** $\|W\|_F$, $\frac{\Delta \|W\|_F}{\|W\|_F}$, and second derivative $\Delta^2 \|W\|_F$ *(detects the classic pre-grokking weight-norm peak & pruning knee)*.
2. **Spectral Norm ($\sigma_1$) & Normalized Ratio:** $\sigma_1(W)$ and $\sigma_1 / \|W\|_F$ *(fraction of energy concentrated in the leading mode)*.
3. **Stable / Effective Rank:** $\text{srank}(W) = \|W\|_F^2 / \sigma_1^2$ and $\Delta \text{srank}(W)$ *(drops sharply as noisy memorization tail collapses into low-rank generalizing circuits)*.
4. **Top-$k$ Spectral Gap & Tail Ratio:** $\sigma_1 / \sigma_2$, $\sigma_4 / \sigma_{16}$, and spectral Shannon entropy $H(\sigma_i^2 / \sum_j \sigma_j^2)$ *(estimated via randomized `r=16` sketch on big matrices)*.
5. **Sparsity / Kurtosis:** $\operatorname{kurtosis}(W)$ and near-zero weight fraction *(pruning & circuit crystallization)*.

### 2.2 Temporal Gradient Dynamics (Grokfast & Slingshot Observables)
Maintain two lightweight exponential moving averages per module (or reuse optimizer moments!): fast gradient $g_{\text{fast}}$ ($\alpha_f = 0.9$) and slow gradient $g_{\text{slow}}$ ($\alpha_s = 0.99$):
6. **Slow-vs-Fast Energy Ratio:** $\|g_{\text{slow}}\|_F / (\|g_{\text{fast}}\|_F + \epsilon)$ *(spikes when coherent low-frequency generalizing gradients overtake high-frequency memorization noise)*.
7. **Slow-vs-Fast Alignment:** $\cos(g_{\text{fast}}, g_{\text{slow}})$ and temporal persistence $\cos(g_t, g_{t-K})$.
8. **Weight–Gradient Alignment:** $\cos(W, g_{\text{slow}})$ and $\cos(W, g_{\text{fast}})$ *(distinguishes radial norm growth / memorization from tangential rotation / circuit restructuring and CautiousWD pruning)*.
9. **Update-to-Weight Ratio:** $\|\Delta W\|_F / (\|W\|_F + \epsilon)$ and gradient SNR.

### 2.3 Cross-Module & Routing Associations
10. **Adjacent Subspace Alignment:** Principal-angle overlap $\|U_{\ell+1, 1:4}^\top V_{\ell, 1:4}\|_F / 2$ between output singular subspace of module $\ell$ and input subspace of module $\ell+1$ *(detects multi-hop circuit lock-in before accuracy jumps)*.
11. **Specialization Entropy (when applicable):** Attention entropy (for `RingGQA` head groups) or top-1 routing entropy / load Gini (for `SparseQuatMoE` experts).

---

## 3. End-to-End Pipeline

```mermaid
flowchart TD
    D["Stage 1 (RTX 5060): 10k-50k Diverse Mini-Grokking Runs"] --> T["Extract 20-Float Invariant Telemetry Trajectories"]
    T --> L["Label Phases (Underfit / Memorizing / Critical Pre-Grok / Generalized) + Steps-to-Grok"]
    L --> R["Stage 2: Train Analytical Radar (GBDT + Temporal Transformer)"]
    R --> O["Strict OOD Validation: Unseen Task Families + Unseen Widths/Depths"]
    O --> M["Stage 3: Read-Only Diagnostic Hook on SeedV0Model CPT"]
    M --> S["Stage 4: Surgical Interventions (Targeted WD/Grokfast, Data Steering, Grow Trigger)"]
```

---

## 4. Staged Research Plan

### Stage 1 — Local RTX 5060 Trajectory Factory (`10,000–50,000` Runs)
Run batched vectorized tiny Transformers (`1–4` layers, `d ∈ {32, 64, 128, 256}`, compiling 16–64 models simultaneously via `torch.vmap` / batched linear layers so an RTX 5060 8GB can churn through **thousands of runs per hour!**):
- **Diverse Task Families (avoid overfitting to mod-arith!):**
  1. Modular arithmetic (`(a + b) mod p`, `(a * b) mod p`, `(a^2 + b^2) mod p`, `a / b mod p`, varied primes `p ∈ [53, 197]`)
  2. Non-abelian group composition ($S_4, S_5$, dihedral $D_n$, quaternion $Q_8$)
  3. Formal languages (Dyck-$k$ bracket matching, parity with distractors, majority / threshold)
  4. Multi-hop relational composition (2-hop & 3-hop graph reachability / variable binding)
  5. 1D Cellular Automata & symbolic finite-state machines
- **Diverse Training Regimes & Negative Controls (Critical!):**
  - Sweep weight decay (`0.0` to `2.0`), LR, train fraction (`0.2` to `0.8`), init scale, AdamW vs Muon/PolarExpress, CautiousWD on/off.
  - **Must include negative controls:** runs that memorize forever (`WD = 0`, never grok), runs that underfit, and runs that generalize immediately without a delayed plateau—otherwise the radar only learns a step counter!
- **Ground-Truth Targets per Snapshot $(m, t)$:**
  - `phase`: `0=underfit`, `1=memorizing_stalled`, `2=critical_pre_grok` *(val loss still flat, but within `[5%, 25%]` of transition onset)*, `3=transitioning`, `4=generalized`.
  - `will_grok`: binary hazard indicator (whether the module/model groks within the next $H$ steps).
  - `lead_time`: normalized remaining steps until generalization onset.

### Stage 2 — Analytical Radar Model & Strict OOD Scale-Transfer Gate
- **Models to compare:**
  1. **LightGBM / CatBoost baseline** on summary stats of the last $W=16$ snapshots (fast, interpretable feature importance!).
  2. **Tiny Temporal Radar Transformer** (`~200K` params) ingesting `[W, 20]` feature sequences per module + optional cross-module attention across layers `[L, W, 20]`.
- **Mandatory OOD Validation Gate (before touching Model 1):**
  - **Task-OOD:** Train on 4 task families, evaluate strictly on the held-out 5th family (e.g., train on mod-arith/groups/Dyck/parity, test on multi-hop graphs).
  - **Scale-OOD:** Train strictly on `d ∈ {32, 64}` (`1–2` layers), evaluate strictly on `d ∈ {128, 256}` (`4–6` layers).
  - **Success Criterion:** AUROC `>= 0.85` for distinguishing `critical_pre_grok` from `memorizing_stalled` **before** validation loss drops by 10%, on **both** Task-OOD and Scale-OOD splits.

### Stage 3 — Read-Only Diagnostic Telemetry on `SeedV0Model`
- Attach a read-only `GrokkingRadarHook` inside `experiments/seed_v0_cpt/train_cpt.py` logging per-layer / per-head-group / per-expert / per-loop-adapter readiness scores alongside held-out 4-domain BPB and 160-prompt OOD reasoning (`arith_s1`, `arith_s2`, `algebra`, `logic_bind`, `counterfactual`).
- **Diagnostic Question:** Do radar `critical_pre_grok` peaks precede real drops in `logic_bind` / `algebra` / `math` / `code` NLL on `SeedV0Model`? Which submodules stall longest (`R3/R4` adapters? Specific MoE experts? `RingGQA` groups?)?

### Stage 4 — Surgical Interventions (Controlled Iso-Compute A/B Tests)
Only after Stage 3 validates real predictive correlation on `SeedV0Model`, A/B test four zero-risk surgical interventions individually (`50M–100M` BPE tok iso-compute):

| Intervention | Trigger Condition (`Radar Score > τ`) | Action | Expected Win |
| :--- | :--- | :--- | :--- |
| **1. Surgical WD + Grokfast Boost** | Module $m$ flagged `critical_pre_grok` | Multiply module $m$'s CautiousWD by `1.5×–2.0×` and add `0.5 * g_slow` boost *only* on $m$; keep `generalized` modules cool (`0.7×` LR) | Faster phase transition without catastrophic forgetting |
| **2. Closed-Loop Data Steering** | Core layer / head flagged `critical_pre_grok` | Compute cosine alignment between each domain's batch gradient (`math, code, web, science, primer`) and $m$'s top singular modes; temporarily upweight highest-resonance domain | Feeds exact high-leverage examples right when circuits are forming |
| **3. Surgical MoE / Head Nudge** | Individual MoE expert or head group stuck in `memorizing_stalled` | Gently raise temperature / decay noise tail on stalled experts only | Prevents dead/memorizing experts; lifts capacity ROI |
| **4. Principled `grow_width_()` Trigger** | Rung-0 core transitions `critical → generalized` across majority of layers | Automatically trigger exact zero-shock `grow_width_()` + `grow_heads_()` + `grow_hub_()` | Replaces guesswork rung-promotion schedules with measurable readiness |

---

## 5. Falsification Criteria (Honest Science)
Stop or pivot if any of the following fail:
1. **Step-counter artifact:** If the radar's AUROC collapses when negative controls (`WD = 0` non-grokking runs + immediate-generalization runs) are included, it only learned training time—not phase geometry.
2. **Scale-transfer failure:** If `d=32, 64` telemetry features fail to transfer (`AUROC < 0.70`) to `d=256` (`4–6` layers), recalibrate feature normalization (e.g. normalize $\text{srank}(W) / \min(m, n)$ and scale norms by $1/\sqrt{d}$).
3. **No LLM correlation:** If read-only readiness scores on `SeedV0Model` show zero correlation with held-out domain or OOD reasoning NLL drops, do not waste compute on Stage-4 steering—keep the spectral telemetry solely as a debugging dashboard.
