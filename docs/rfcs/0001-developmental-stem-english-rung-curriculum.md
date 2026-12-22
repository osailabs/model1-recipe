# RFC 0001: Developmental STEM-in-Plain-English Synthetic Corpora & Zero-Shock Rung-Ladder Curriculum

- **Status:** Draft (Proof-of-Concept Validated on Blackwell; Ready for Synthetic Primer Build)
- **Authors:** @OSAILABS
- **Date:** 2026-12-22
- **Affected Layers:** Layer 2 (`packages/data`, `packages/models` upon graduation) | Experiments (`experiments/byte_patch_ncm/`)

---

## 1. Motivation & Context

Raw UTF-8 byte-native models (`V = 260`) eliminate the 64K-BPE vocabulary bottleneck (`33.8M` params / `39.7%` of small-model FLOPs), remove all BPE tokenization pathologies on digits, LaTeX, and indentation, and pair naturally with **End-to-End Continuous Byte-Patch True-NCM** (`experiments/byte_patch_ncm/`, compressing raw bytes `~4×` into continuous semantic concepts with `0.000e+00` future-byte leakage and `~80%` Main-Trunk skipping during decode).

However, **cold-starting a raw-byte model directly on dense STEM/Web/Code corpora wastes its early compute budget** learning basic English orthography, word boundaries, and morphology on high-entropy text.

### Empirical Proof-of-Concept (Blackwell RTX PRO 6000, `200M` STEM Bytes ≈ `50M` BPE Tokens)

| Arm (`R = 3`, Held-Out `OSAILABS` 4-Domain Eval) | Params | Prep / Teacher | Mean BPB | Math | Code | Web | Science | OOD 160-Prompt | Total Wall Time |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm B0 — Cold Raw Byte-Patch** | `26.73M` | None | `1.7138` | `1.7910` | `1.0516` | `2.1948` | `1.8182` | `2.50%` | `8.0m` |
| **Arm B1 — Cold + `103M` BPE Teacher** | `26.73M` | Frozen `103M` Teacher (`96.5%` F1) | `1.6785` | `1.7520` | `1.0505` | `2.1380` | `1.7732` | `0.62%` | `10.3m` |
| **Arm B2 — Rung-0 `TinyStories` (`6.2M`, `2.6m`) → Zero-Shock `grow_width_2x()` → Raw STEM** | **`24.37M`** | **`2.6m` Rung-0 (`1.27M B/s`), NO Teacher** | **`1.5670`** | **`1.6613`** | **`0.9291`** | **`2.0165`** | **`1.6611`** | **`7.50%`** (`R2 5.62% → R3 7.50%`) | **`9.5m`** (`2.6m + 6.9m`) |

A `2.6`-minute Rung-0 `TinyStories` sprint (`6.20M` params → `1.0508 BPB`) followed by exact FP32 zero-shock ring growth (`max_logit_drift = 8.583e-06`) beat **both** cold start (`-0.1468 BPB`) and `103M` BPE Teacher distillation (`-0.1115 BPB`), achieved sub-`1.0` raw-byte Code BPB (`0.9291`), tripled OOD reasoning (`7.50%`), doubled `R2 → R3` recurrent-depth lift (`-0.0110 BPB`), and ran faster end-to-end than Arm B1 — with **9% fewer parameters and zero teacher model**.

### Why `TinyStories` Is Still Only a Floor (and How We Solve It)

Arm B2 also exposed three exact limitations of using generic toddler stories as Rung 0:
1. **Step-0 Domain Cliff (`1.0507 → 7.3635 BPB`):** Children's stories contain almost no equations, Python syntax, indentation patterns, scientific terms, or multi-step logical deduction, so only generic character/word spelling transferred.
2. **Catastrophic Forgetting Under Hard Switch (`1.0507 → 2.1779 BPB`):** Switching abruptly from `100%` TinyStories to `100%` dense STEM caused the Rung-0 story distribution to drift.
3. **Code/Math Boundary Mismatch (`19.9%` BPE-boundary F1, space-skipping on greedy code prompts):** Because Rung 0 never saw code indentation or mathematical operators, its unsupervised dynamic boundary router had to re-learn symbol boundaries from scratch at Rung 1.

**Core Thesis:** *Teach the byte-native NCM English **by teaching it STEM in plain English** at Rung 0 — then smoothly taper the plain-English STEM primer into our standard `OSAILABS` pretraining corpora as we climb zero-shock width rungs (`Rung 0 → Rung 1 → Rung 2 → Rung 3+`).*

---

## 2. Proposed Design

### 2.1 The 5-Pillar "STEM-in-Plain-English" Synthetic Primer (`OSAILABS/model1-primer-*`)

Instead of `TinyStories`, we construct a curated, high-diversity, **strictly verifiable** synthetic primer (~`500M – 1B` raw UTF-8 bytes, stored as embedded-text Parquet shards on Hugging Face under private `OSAILABS/model1-primer-*` repos until finalized). Every document is written in clean, grammatical, transferable English while systematically introducing STEM concepts and syntax across three internal difficulty tiers (`T0` Pure Plain English → `T1` English-Symbol Bridge → `T2` Structured Formal Handoff).

| Pillar | Mix | What It Teaches at Rung 0 (English + Transferable Skill) | Difficulty Progression (`T0 → T1 → T2`) | Automated Verification |
| :--- | :---: | :--- | :--- | :--- |
| **1. Transferable Plain-English Prose** | `20%` | Everyday vocabulary, grammar, punctuation, cause-and-effect, structured paragraphs, comparisons, clear definitions, and dialogue without toddler repetition | `T0` clear short exposition → `T1` multi-paragraph explanations & summaries → `T2` technical-style clear prose | Deduplication, readability/diversity filters, length & UTF-8 hygiene |
| **2. Math as English Word Problems** | `25%` | Spelling/grammar of quantitative reasoning, step-by-step derivations, numbers, units, and bridging words into algebraic notation | `T0` pure word arithmetic/ratios/fractions → `T1` English explanations introducing `+ - * / =` and variable `x` → `T2` multi-step algebra, geometry, probability, light LaTeX | **100% deterministic verification** via Python / `sympy` programmatic solver |
| **3. Code as English Code Problems** | `25%` | Problem decomposition in plain English paired with idiomatic minimal code, teaching byte-level indentation, delimiters, identifiers, and control flow natively at Rung 0 | `T0` English task + 5–15 line Python function + plain-English line-by-line trace → `T1` conditionals/loops/lists/dicts/bug-finding → `T2` multi-function algorithms, docstrings, edge cases | **100% deterministic verification** via `ast.parse` + isolated unit-test execution |
| **4. Science in Pure Plain English** | `15%` | First-principles mental models in physics, chemistry, biology, earth science, and computing, defining formal scientific vocabulary through everyday English | `T0` everyday phenomena ("why ice floats", "how lenses focus light") → `T1` mechanisms & units → `T2` quantitative relationships & textbook-bridge explanations | Factual consistency checks, topic coverage matrix, near-dedup |
| **5. Plain-English Logic & Deduction** | `15%` | Entity/variable binding, multi-hop deduction, rule application, and counterfactual reasoning in natural language | `T0` 2-step entity/attribute tracking → `T1` 3–5 step deductive chains & syllogisms → `T2` counterfactual edits & constraint satisfaction | **100% deterministic verification** via programmatic logic/solver generators |

### 2.2 Synthetic Generation Pipeline (Zero-Slop & Anti-Collapse Controls)

To prevent synthetic template collapse (a common failure mode where LLM-generated corpora repeat identical sentence openings and narrow vocabulary):

1. **Hybrid Programmatic + LLM Synthesis Engine (`experiments/byte_patch_ncm/primer_gen/`):**
   - **Deterministic Programmatic Core (Fast, Free, Infinite Variety):** Generate parameterized problem graphs & exact ground-truth solutions for Math (arithmetic, fractions, ratios, linear/quadratic algebra, combinatorics, unit conversion), Code (clean Python tasks with auto-generated unit tests & execution traces), and Logic (variable binding, graph reachability, counterfactual state updates).
   - **LLM Naturalization & Expository Synthesis:** Use high-throughput open-weight generation (e.g., local Blackwell vLLM or batch API) conditioned on a **combinatorial seed matrix** (`topic × sub-skill × explanation_style × target_length × difficulty_tier`) to render natural, diverse plain-English explanations, Science chapters, and Transferable Prose — then re-verify math/code/logic answers deterministically and reject any mismatch.
2. **Strict Anti-Leakage & Hygiene Gates:**
   - Zero overlap with held-out eval shards (final shard of each `OSAILABS/model1-pretrain-{math,code,web,science}` repo) and disjoint RNG seeds/templates from the 160-prompt OOD reasoning suite (`arith_s1`, `arith_s2`, `algebra`, `logic_bind`, `counterfactual`).
   - Exact + MinHash near-deduplication across all shards.
   - Balanced length distribution (`256 B` to `4 KB`), explicit `<|eod|>` (`BYTE_EOD_ID`) document boundaries, and balanced indentation/operator density so the Rung-0 byte router learns clean word + syntax boundaries.
3. **Held-Out Primer Validation Shard:**
   - Reserve dedicated validation shards (`primer-val`) across all 5 pillars so every Rung tracks **both** Primer retention BPB and standard `OSAILABS` 4-domain STEM BPB continuously.

### 2.3 Developmental Zero-Shock Rung Ladder & Smooth Curriculum Taper

Using `BytePatchTrueNCM`'s fused Triton `_RingRMSNorm` and exact FP32 zero-shock `grow_width_2x()` (already implemented and verified in `experiments/byte_patch_ncm/model.py`):

| Rung | Architecture (`d_local / d_model / d_ff`, `R`) | Params | Active Rings | Primer Share (`T0–T2`) | Standard `OSAILABS` Mix | Auxiliaries / Modalities | Target Bytes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **Rung 0** *(Primer Sprint)* | `128 / 256 / 640`, `R = 3` | `6.20M` | Ring 0 (`1×`) | **`100%`** (`T0 → T1 → T2`) | `0%` | Pure raw UTF-8 bytes + True-NCM MoC-4 (`~1.27M B/s`) | `300M – 500M B` (`~4–6 min`) |
| **Rung 1** *(Taper & Branch)* | `256 / 512 / 1280`, `R = 3` | `24.37M` | Rings 0–1 (`2×`) | **`35% → 5%`** *(cosine taper)* | **`65% → 95%`** | Optional Ring-0 gentle LR (`0.25×` warmup) + optional Teacher boundary ablation | `200M B` (A/B) → `1B B` |
| **Rung 2** *(Frontier Seed + Vision)* | `512 / 1024 / 2560`, `R = 3–4` | `~95M` | Rings 0–3 (`4×`) | **`5% → 2%`** *(replay)* | **`95% → 98%`** | Attach `NativePatchViT` + Shared `VisionNCMJepaBridge` + Verifiable Math/Code RL | `2B – 5B B` |
| **Rung 3+** *(Layer-2 JAX Graduation)* | `1024 / 2048 / 5120`, `R = 4+` | `~380M+` | Rings 0–7 (`8×`) | `1–2%` *(replay)* | `98–99%` | Graduate into `packages/models` + `packages/data` (JAX/Pallas/TT-Metal) | `20B+ B` |

#### Key Training Mechanics Across Rung Transitions
- **Exact Zero-Shock Gate:** Every `grow_width_2x()` transition runs an FP32 pre/post assertion (`max_logit_drift < 1e-4`, `bnd_drift < 1e-5`) before enabling TF32/BF16 training.
- **Smooth Curriculum Taper (Eliminates Forgetting & Cliffs):** Implement `--primer-ratio-start` / `--primer-ratio-end` linear/cosine annealing inside `train_byte_patch_ncm.py` so Primer share tapers smoothly (`1.0 → 0.35 → 0.05 → 0.02`) instead of a hard `100% → 0%` cliff.
- **Ring-Aware Optimizer Warmup (Optional Ablation):** During the first `100–200` steps after `grow_width_2x()`, scale Ring-0 LR by `0.25×` while newly initialized outer rings run at `1.0×` LR so Ring 0 retains Primer syntax/English cleanly while outer rings absorb formal Math/Code/Web/Science.

---

## 3. Hardware & Framework Impact

- **NVIDIA Blackwell / CUDA (Current Prototyping Target):**
  - `_RingRMSNorm` dispatches to our fused 2D-tiled Blackwell Triton kernel (`model1.kernels.triton.ring_rmsnorm`), `QuatGP` uses coalesced Triton `quat_swiglu_packed`, and Rung 0 trains at `~1.27M B/s` (`~320k BPE-tok-eq/s`) on a single RTX PRO 6000 Blackwell (`97.9 GiB`).
- **Google TPU (XLA / Pallas):**
  - Raw UTF-8 byte batches (`uint16` / `int32`, `V = 260`) remove large-vocab all-gather/reduce-scatter bottlenecks; fixed-shape padded concept packing (`m_max = ceil(T_b / 2)`) keeps XLA static shapes clean with zero recompilation.
- **Tenstorrent Blackhole (`p150a`, TT-XLA / TT-Metalium):**
  - `V = 260` eliminates `33.8M`-param FP32 embedding/LM-head tables from DRAM (`0.13M` bytes total), fitting Rung 0–2 comfortably in SRAM/local DRAM tiles with `~80%` dynamic trunk skipping during generation.
- **PyTorch / JAX Interop (`packages/torch_bridge`):**
  - All checkpoints serialize as pure, pickle-free SafeTensors (`byte_patch_ncm.safetensors` + `byte_patch_ncm_config.json`) with clean canonical names ready for 1:1 JAX weight mapping upon graduation.

---

## 4. Alternatives Considered

1. **Cold-Starting Raw Bytes Directly on Dense STEM (Arm B0):** Rejected as primary path — `1.7138 BPB` (`+0.1468 BPB` worse than Rung-0 growth) because early capacity is burned learning character/word structure on noisy, high-entropy STEM/Web text.
2. **Frozen `103M` BPE Teacher Distillation Alone (Arm B1):** Helpful (`1.6785 BPB`, `96.5%` boundary F1), but slower (`10.3m` vs `9.5m`), requires maintaining a separate legacy BPE teacher, and trailed pure Rung-0 TinyStories growth (`1.5670 BPB`) by `+0.1115 BPB`. Kept as an optional additive ablation (`Arm B3`) on top of the Primer ladder.
3. **Frozen Discrete Byte-RVQ / PIT-FSQ (`experiments/ncm_hazy/`):** Eliminated as end-to-end LM backbone due to the `+6.8 BPB` discrete non-causal codebook entropy wall (`7.24 BPB` ELBO vs `1.57 BPB` continuous `BytePatchTrueNCM`).
4. **Generic `TinyStories` Alone (Arm B2):** Validated the zero-shock rung-ladder multiplier, but lacked math/code/science vocabulary and syntax — directly motivating our 5-pillar STEM-in-Plain-English Synthetic Primer.

---

## 5. Verification, Acceptance Criteria & Tomorrow's Pickup Plan

### 5.1 Controlled A/B Acceptance Criteria (200M-Byte Iso-STEM Benchmark)

| Experiment | Description | Acceptance Target (vs Arm B2 = `1.5670 BPB`, OOD `7.50%`) |
| :--- | :--- | :--- |
| **Phase 0: Primer Generator v1** | Build `experiments/byte_patch_ncm/primer_gen/` + generate `300M–500M` verified raw UTF-8 bytes across all 5 pillars; push privately to `OSAILABS/model1-primer-v1` | `100%` pass rate on Math (`sympy`), Code (`ast`+tests), Logic verifiers; `0` eval leakage; clean diversity stats |
| **Phase 1: Rung-0 Primer Sprint (`6.20M`)** | Train Rung 0 (`128/256/640`, `R=3`) on `200M–300M B` of `model1-primer-v1` (~3–4 min on Blackwell) | Primer BPB `< 1.15`; **Step-0 STEM zero-shot BPB `< 4.0`** (down from `7.36` on TinyStories!); clean Python & math-prose samples |
| **Phase 2: Arm B4 — Rung-0 Primer → Grow 2× → Tapered STEM (`24.37M`)** | Exact FP32 `grow_width_2x()` (`drift < 1e-4`), smooth `35% → 5%` Primer taper over `200M B` `OSAILABS` STEM | **Beat Arm B2 (`< 1.48 BPB` mean, Code `< 0.88 BPB`)**, **OOD `> 12%`**, Primer retention drift `< 0.15 BPB`, clean non-looping Code/Math/Science generations |
| **Phase 3: Arm B5 — Teacher-Boundary & Vision-JEPA Stacking** | Compare pure Primer-Grown (Arm B4) vs Primer-Grown + Teacher boundaries, then scale winning recipe to **Rung 2 (`~95M`)** + attach `VisionNCMJepaBridge` | Confirm whether Primer-Grown eliminates the need for a BPE teacher entirely; validate `Rung 1 → Rung 2` zero-shock growth + Vision-Concept grounding |

### 5.2 Quick Pickup Checklist (Desktop or Laptop)

Everything from today's session is safely backed up remotely — **zero local-only state is required** to resume from any machine:

1. **GitHub (`origin/main`):**
   - Architecture, fused Triton `_RingRMSNorm`, zero-shock `grow_width_2x()`, TinyStories loader, 6 unit/Jacobian tests, and benchmark tables are committed & pushed under [`experiments/byte_patch_ncm/`](../../experiments/byte_patch_ncm/).
2. **Private Hugging Face Checkpoints (`OSAILABS/model1-seed-ckpt`, verified `private=True` @ `332554bdab`):**
   - `checkpoints/byte_patch_ncm/bpncm-raw-dyn-200m` (Arm B0 — `1.7138 BPB`)
   - `checkpoints/byte_patch_ncm/bpncm-teacher-dyn-200m` (Arm B1 — `1.6785 BPB`)
   - `checkpoints/byte_patch_ncm/bpncm-rung0-tinystories-200m` (Phase 1 Rung-0 — `6.20M`, `1.0508 BPB`)
   - `checkpoints/byte_patch_ncm/bpncm-rung1-grown-raw-200m` (Arm B2 — `24.37M`, `1.5670 BPB`, Code `0.9291 BPB`, OOD `7.50%`)
3. **First Step Tomorrow:**
   - Pull `origin/main` on desktop or laptop: `git pull origin main`
   - Implement `experiments/byte_patch_ncm/primer_gen/` (the 5-pillar verified STEM-in-Plain-English synthetic generator) + add `--primer-ratio-start / --primer-ratio-end` tapered mixing to `train_byte_patch_ncm.py`.
   - Generate & upload `OSAILABS/model1-primer-v1` (`private=True`), then run Phase 1 → Phase 2 (**Arm B4**) on Blackwell and compare head-to-head against Arm B0/B1/B2!
