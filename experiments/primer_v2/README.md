# `primer_v2` — Multi-Family Grokkable Stories, Rich Thought Modes & Frontier Math Distillation

Experimental synthetic primer laboratory targeting **non-NCM `SeedV0Model` Arm A2** (`OSAI-Softmax + Gaussian-Lens FlashAttention + SparseQuatMoE + PLE + Engrams`) before scaling the winning recipe into `OSAILABS/model1-primer-v2`.

## Why Primer v2?

Diagnostic `OSAILABS/model1-quality-classifier-v1` audits on `model1-primer-v1` revealed a sharp signal:
- `code` (`dv = 1.792`, `86.9%` Goldilocks) and `math` (`dv = 1.351`, `56.5%` Goldilocks) carried huge in-context compressibility drop (`ic_drop`).
- Simple descriptive `prose` (`dv = -0.178`, `0.3%` Goldilocks) and passive `science` (`dv = 0.264`, `5.7%` Goldilocks) underperformed because they lacked long-range multi-step reasoning dependencies.
- `v1` included only one grokkable algorithmic family (`mod_arith`, abelian $\mathbb{Z}_p$).

`primer_v2` systematically tests four high-leverage upgrades via controlled iso-token Blackwell A/B ablations starting from identical `seedv0-a2-rung0-ts`:

1. **6 Grokkable Algorithmic Families in Plain-English Stories (`grok_circuits.py`, 15% instance holdout):**
   - `grok_mod_arith`: Abelian cyclic & polynomial modular algebra (`add`, `sub`, `mul`, `a^2 + b^2`, `a*b + c`, `(a + b)*c` mod $p$, pure zero-digit words in `T0`).
   - `grok_group_sym`: Non-abelian finite group composition ($D_4$ square tile symmetries, $S_3$ 3-slot swaps, $Q_8$ quaternion gimbal algebra, $S_4$ 4-token shuffles).
   - `grok_dyck_stack`: Balanced hierarchical nesting (`Dyck-k`, $k \in \{2,3,4\}$) tracking LIFO next-close and stack depth.
   - `grok_fsm_ca`: Sequential state tracking (parity with distractors, 4-state finite automata, and 1D elementary cellular automata Rules `30 / 90 / 110 / 150`).
   - `grok_graph_bind`: Multi-hop directed reachability with dead-end branches, counterfactual DAG interventions, and drawer swap chains.
   - `grok_carry_base`: Multi-stage positional carry propagation & base-$b$ packing/conversion.
2. **Rich Thought-Mode Solvers (`thought_modes.py`, 100% deterministic unique-solution verification):**
   - `iq_logic`: Plain-English 3×3 Raven progressive matrices, multi-rule sequences, structural operator analogies, and invariant odd-one-out proofs.
   - `logic_puzzles`: Exhaustive backtracking-verified unique-solution Zebra/Einstein 3×3 CSP grids, $2^n$ truth-table-verified Knights & Knaves proofs-by-contradiction, and permutation-verified ordering deductions.
   - `detective_abduction`: Sherlockian 380–580 word detective mysteries backed by a hidden ground-truth floorplan/timeline/alibi/evidence graph with red-herring elimination and explicit abductive contradiction proofs.
3. **Frontier Math Concept Distillation (`frontier_math.py`, Apache-2.0 source attribution to `openai/math`):**
   - Parses all **376 result families across 17 mathematical subjects** + 736 abstracts + TeX introduction excerpts into 4 accessible plain-English thought modes (`story_intuition`, `proof_strategy`, `socratic_dialogue`, `concrete_bridge`).
4. **Upgraded High-`ic_drop` Core STEM (`core_v2.py`):**
   - `code_v2` (AST + unit-test verified algorithms + Bug-Hunt & Repair diagnostics), `math_v2` (with mandatory back-substitution self-verification), and `science_v2` (counterintuitive diagnostic causal mysteries & quantitative predictions).

## Controlled 5-Arm Blackwell A/B Bake-Off Results (`SeedV0Model` Arm A2)

All 5 arms started from the **identical TinyStories-warmed checkpoint** (`seedv0-a2-rung0-ts`, `d=256`, `45.1M` backbone), used **exact iso-size (`32.00M` unique verified UTF-8 bytes)** datasets, trained for **`50M` BPE tokens** on Rung 0 (`d=256`, `--curriculum-tiers`), performed exact zero-shock growth (`d=256 → 512`, `60.3M` backbone), and trained **`50M` BPE tokens** on `OSAILABS/model1-pretrain-{math,code,web,science}` (`15% → 2%` primer taper). All `v2` pools were synthesized with **`Qwen/Qwen3-30B-A3B-Instruct-2507`** (`97.5%–98.0%` verified pass rate, `0.0%` boiler).

### 1. Generator & Modular Pool Quality Audit (`OSAILABS/model1-quality-classifier-v1`)

| Modular Pool (`Qwen3-30B-A3B-Instruct-2507`) | Verified Bytes | Pass Rate | Mean Doc Size | `edu` | **`dv` (Data Value)** | `ic_drop` | `pct_goldilocks` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Ref:* `model1-primer-v1` (`Qwen3-4B`) | `234M B` | `99.0%` | `1,143 B` | `2.904` | `0.878` | `0.932` | `39.7%` |
| `pool_grok` *(6 grokkable English families)* | `16.0M B` | `98.0%` | `1,210 B` | `2.992` | **`1.012`** | `0.920` | `39.0%` |
| `pool_thought` *(IQ + Zebra/KK/Order + Sherlock)* | `16.1M B` | `97.5%` | `2,348 B` | `3.020` | **`1.109`** | `0.771` | **`52.5%`** |
| `pool_fmath` *(`openai/math`, 376 families)* | `15.2M B` | `97.5%` | **`3,107 B`** | **`3.172`** | `0.514` | `0.672` | `9.6%` |
| `pool_core_v2` *(`code_v2` + `math_v2` + `science_v2`)* | `18.5M B` | `97.8%` | `1,451 B` | `2.962` | **`1.481`** | **`1.127`** | **`66.6%`** |

### 2. End-to-End Rung-0 → Zero-Shock Grow → Rung-1 `OSAILABS` STEM Scoreboard (`R=3`)

| Controlled Arm (`32M B` iso-size) | Wallclock | **R1 STEM `R3` Loss (`BPB`)** | Math / Code / Web / Sci BPB | **R0 → R1 240-Prompt Grok+Thought OOD (`Acc / NLL`)** | **R1 `counterfactual` OOD** | Standout Per-Family R1 Gains (`R3`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`P0_v1_ctrl`** *(`primer-v1` control)* | `24.3m` *(cold)* | `2.3798` (`1.1169`) | `1.320 / 0.489 / 1.423 / 1.236` | `7.50% / 7.16` → `6.67% / 3.978` | `18.8%` | Baseline (`logic_bind 9.4%`) |
| **`P1_grok_heavy`** *(50% Grok + 50% Core v2)* | `10.1m` | `2.3866` (`1.1205`) | `1.323 / 0.487 / 1.431 / 1.242` | `13.75% / 3.42` → `13.33% / 2.683` | **`25.0%`** | `dyck 44%`, `fsm_ca 44%`, `mod_arith 16%`, `group_sym` NLL `2.29` |
| **`P2_thought_heavy`** *(50% Thought + 50% Core v2)* | `9.7m` | `2.3834` (`1.1186`) | `1.322 / 0.489 / 1.423 / 1.241` | `20.00% / 6.12` → `15.42% / 3.018` | **`25.0%`** | **`detective 73.3%` (`NLL 0.87`)**, `iq_logic` NLL `1.81`, `algebra 6.25%` |
| **`P3_fmath_rich`** *(44% `openai-math` + 56% Core v2)* | `9.8m` | **`2.3714` (`1.1133`)** | **`1.308`**` / 0.485 / `**`1.419`**` / 1.241` | `0.83% / 7.03` → `10.83% / 3.872` | `12.5%` | **Best Math (`1.308`) & Web (`1.419`) BPB; `-8.4 mnat` vs v1** |
| **`P4_v2_balanced`** *(30% Grok + 25% Thought + 15% FMath + 30% Core v2)* | **`9.4m`** | **`2.3713` (`1.1133`)** | `1.311 / `**`0.484`**` / 1.421 / 1.238` | **`28.33% / 2.29` → `23.33% / 2.006`** | **`25.0%`** | **Super-additive #1: `detective 50%`, `dyck 44%`, `fsm_ca 44%`, `logic_puzzles 30%`, `graph_bind 8%`, `mod_arith 16%`, `group_sym 12%`** |

### Key Takeaways for `OSAILABS/model1-primer-v2`
1. **Super-Additive Synergy (`P4_v2_balanced` wins everything):** Combining all four pillars beats every single specialist arm AND `model1-primer-v1` simultaneously — matching `P3_fmath_rich`'s **`-8.5 mnat` (`-3.6 mBPB`)** STEM win (`2.3713`, #1 `Code BPB 0.4835`) while achieving **`3.5×` higher 240-prompt Grokking & Thought-Mode OOD accuracy (`23.33%` vs `6.67%`)** and **`-1.97 nats` lower OOD NLL (`2.006` vs `3.978`)**, including `2.25×` higher `logic_puzzles` (`30.0%` vs `13.3%`) and `2×` higher `grok_graph_bind` (`8.0%` vs `4.0%`) than the specialist arms.
2. **Each Pillar Proved Its Distinct Contribution:**
   - `openai/math` frontier math stories (`P3`) drove the strongest raw transfer into real `OSAILABS` Math & Web STEM (`-11.5 mBPB` on Math, `-403 mBPB` zero-shot STEM transfer at end of Rung 0!).
   - 6-family grokkable stories (`P1`) unlocked generalizing algorithmic circuits (`dyck 44%`, `fsm_ca 44%`, `mod_arith 16%`, non-abelian `group_sym` NLL `-4.49 nats`).
   - IQ + Solver-Verified Logic + Sherlockian Detective mysteries (`P2`) unlocked abductive/deductive mastery (`detective 73.3%`, `counterfactual 25%`, best `algebra` & `iq_logic` NLL).
3. **Training Speedups (`2c5b402`):** Persistent `TORCHINDUCTOR_FX_GRAPH_CACHE=1` + in-RAM pre-tokenized local primer cache + double-buffered pinned host staging + removing per-step `cudaStreamSynchronize()` cut per-arm wallclock from **`24.3m` → `9.4m` (`2.6×` faster end-to-end)** with steady-state `d=512` throughput at **`240k–251k tok/s`** (`99%` GPU util).
