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

## Experimental Protocol & Results

*(Controlled Blackwell A/B results comparing `model1-primer-v1` against modular `v2` recipes on `SeedV0Model` Arm A2 Rung-0 → Zero-Shock Grow `d=256→512` → `50M` BPE tok `OSAILABS` STEM + 160-prompt OOD + 240-prompt Multi-Family Grokking/Thought-Mode OOD Suite will be recorded here as runs complete.)*
