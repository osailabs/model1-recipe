# EXP-0139 — Publication-Grade 3-Seed Longer-Horizon `D=1024` (`90.230M`) Controlled Sub-1x Selective Backprop Study on Tenstorrent Blackhole `p150a`

![EXP-0139 4-Panel 3-Seed D=1024 Pareto & Gradient-Fidelity Dashboard](./quartz_d1024_3seed_pareto.png)

## 1. Executive Summary & Decisive Third-Party Audit Answer

**EXP-0139 (`7c5ad0c7-5a83-404b-a0cc-3b4b56ebda5f`)** executes the decisive publication-grade **3-seed (`42, 137, 2026`), `3.0x` longer-horizon (`1,200-1894` steps = `19.66M-31.03M` single-pass tokens per run, `15` full training runs + `15` full `1,048,575`-token held-out validation proof suites)** controlled study at **`D=1024` (`90.230M` total / `84.463M` active parameters)** natively in Raw-Zig + C++ TT-Metalium (`ZERO_LIBPYTHON_VERIFIED`) on **Tenstorrent Blackhole `p150a`** (`110` Tensix cores, `31.9 GiB` GDDR6, `304.1 TF` `BFP8_B/HiFi2`).

### Headline 3-Seed Findings (`1,048,575` Held-Out Validation Tokens per Checkpoint)

1. **Selective Backprop Alone Beats Full-BPTT at Matched Wallclock AND `-12.07%` Less FLOPs (`3/3` Seeds):** `fixed_anc16_isoWC` (`1664` steps, `630.10s` vs. `630.40s`, `15.4500` vs. `17.5717 PFLOP`) achieves **`0.64139 ± 0.00104`** vs. `full_1200` **`0.65293 ± 0.00161`** (`pop_th=0.50` BPB), a paired delta of **`-11.54 ± 2.63 mBPB`** (`t = -7.60`, `p = 0.01689`, 95% CI `[-18.08, -5.00] mBPB`).
2. **U-Shaped Bathtub Selective Backprop Beats Full-BPTT Further at Matched Wallclock AND `-12.07%` Less FLOPs (`3/3` Seeds):** `bathtub_isoWC` (`1664` steps, `84:6,1412:28,6`, exact `104` anchors = `6.2500%`) reaches **`0.64034 ± 0.00153`**, beating `full_1200` by **`-12.59 ± 2.75 mBPB`** (`t = -7.92`, `p = 0.01557`, 95% CI `[-19.44, -5.75] mBPB`).
3. **Pure U-Shaped Bathtub vs. Fixed-Frequency Anchor Control (`0` Anchor / `0` FLOP Difference):** At identical `1664` steps, identical `104` Full-BPTT anchors (`6.2500%`), and identical `15.4500 PFLOP`, reallocating anchors into Dense-Init + Dense-WSD-Cooldown (`bathtub_isoWC` vs. `fixed_anc16_isoWC`) shifts `pop_th=0.50` BPB by **`-1.05 ± 1.01 mBPB`** (`t = -1.80`, `p = 0.21292`, per-seed `-0.67, -2.20, -0.29 mBPB`).
4. **Exact `1.000x` Iso-FLOP Dominance (`17.5840` vs. `17.5717 PFLOP`, `1.00070x`):** At matched training FLOPs (`1894` steps, `96:6,1612:28,6`), `bathtub_isoFLOP` reaches **`0.63097 ± 0.00176`**, outperforming `full_1200` by **`-21.96 ± 3.13 mBPB`** (`t = -12.14`, `p = 0.00671`, 95% CI `[-29.74, -14.18] mBPB`).
5. **Iso-Token Efficiency (`1,200` Steps, `60:6,1020:28,6`, `-36.60%` FLOPs, `-27.86%` Wallclock):** At identical `19.66M` tokens (`454.80s`, `11.1404 PFLOP`), `bathtub_isoTok` lands within **`+15.43 ± 2.94 mBPB`** of `full_1200` while saving `36.60%` compute.
6. **Mechanistic & Hardware Accounting Proofs at `90.230M` Scale:** Phase B `--grad-fidelity` confirms the **Inverted-U $\cos(g_s, g_f)$ trajectory law** at `D=1024` (`global_dense` cycle cosine rises from `0.6565` at Step 1 to `0.8703` at Step 200 before dipping in `routers` / `ep_readers` during WSD cooldown), while trained `--profile-sel` confirms **`< 1.00x` sub-forward backward cost** across both `BFP8_B/HiFi2` and `BF16/HiFi4`, with **`0` Table F streaming FSM fallbacks across all `15/15` checkpoints**.

---

## 2. Controlled Experimental Protocol & Seed-Offset Bit-Identity Verification

- **Frozen Architecture & Optimization Across All 15 Runs:** `V=4096, D=1024, d_k=1024, d_v=1024, d_exp=1280, d_shared=512, E=16, top_k=2, H_ep=16, W=128, C=8, m_ep=12, engram=4x8192x32, ple=16, K=8, k_bind=1, k_bind2=3, B=32, T=512` (`16,384` tok/step), `BFP8_B/HiFi2`, `ep_mode=null_softmax`, `--seed-skip-gamma 0.25 --readout-ema 0.0 --target-ticks 0.0 --beta-tick 0.010 --lr 1.0e-3 --lr-schedule wsd --warmup 64 --trace 1 --eval-every 200 --eval-batches 16`.
- **Single-Pass Disjoint Seed Windows (Zero Token Repetition):** Even the longest arm (`1894` steps = `31,031,296` tokens = `0.5919` epochs of the `52,428,800`-token `tinystories_50m_v1` corpus) visits strictly fresh tokens (`< 0.60` epochs, zero repeated tokens). Within each seed, all 5 arms start from identical weights and see the exact same token order:

| Seed | `--data-offset-tokens` | Step-1 `loss` | Step-1 `ce` | Step-1 `bpb` | Max Cross-Arm `|Δloss|` | Max Cross-Arm `|Δce|` | Verification |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `42` | `0` | 8.472422 | 8.468863 | 3.10202 | 0.000000 | 0.000000 | `PASS_BIT_IDENTICAL` |
| `137` | `17476224` | 8.447161 | 8.443459 | 3.09271 | 0.000000 | 0.000000 | `PASS_BIT_IDENTICAL` |
| `2026` | `34952448` | 8.431044 | 8.427604 | 3.08690 | 0.000000 | 0.000000 | `PASS_BIT_IDENTICAL` |

---

## 3. Primary 3-Seed Results (`D=1024`, `90.230M` Total / `84.463M` Active, `1,048,575` Val Tokens)

### 3.1 Three-Seed Summary Table (`Mean ± Sample SD` & `[Min, Max]`, `n = 3` Seeds per Arm)

<!-- AUTO_TABLE:ARM_SUMMARY_3SEED -->
| Arm ID | Steps (`Tok M`) | Anchors (`%`) | `ms/step` (`Mean ± SD`) | Wallclock `s` (`Mean ± SD`) | Executed `PFLOP` (`vs Full`) | **`pop_th=0.50` BPB (`Mean ± SD`)** | `pop_th=0.50` `[Min, Max]` | `Expected-Pop` BPB (`Mean ± SD`) | Uniform `k=8` BPB (`Mean ± SD`) | `ORACLE` BPB (`Mean ± SD`) | `Mean Ticks` (`Mean ± SD`) | `Q4 - Q1` (`Mean ± SD`) | `Table F` `fb` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_1200` | 1200 (19.66M) | 1200 (100.00%) | 525.33 ± 0.32 | 630.40 ± 0.36 | 17.5717 (+0.00%) | **0.65293 ± 0.00161** | [0.65176, 0.65477] | 0.65170 ± 0.00160 | 0.65285 ± 0.00160 | 0.56211 ± 0.00185 | 7.739 ± 0.011 | +0.508 ± 0.046 | 0 |
| `fixed_anc16_isoWC` | 1664 (27.26M) | 104 (6.25%) | 378.68 ± 0.41 | 630.10 ± 0.70 | 15.4500 (-12.07%) | **0.64139 ± 0.00104** | [0.64030, 0.64238] | 0.64094 ± 0.00162 | 0.63969 ± 0.00045 | 0.55958 ± 0.00162 | 6.203 ± 1.136 | +1.004 ± 0.508 | 0 |
| `bathtub_isoWC` | 1664 (27.26M) | 104 (6.25%) | 378.84 ± 0.20 | 630.40 ± 0.36 | 15.4500 (-12.07%) | **0.64034 ± 0.00153** | [0.63929, 0.64209] | 0.64025 ± 0.00164 | 0.63915 ± 0.00146 | 0.56602 ± 0.00141 | 4.949 ± 0.016 | +0.332 ± 0.074 | 0 |
| `bathtub_isoTok` | 1200 (19.66M) | 75 (6.25%) | 378.99 ± 0.26 | 454.80 ± 0.26 | 11.1404 (-36.60%) | **0.66836 ± 0.00234** | [0.66592, 0.67058] | 0.66819 ± 0.00268 | 0.66695 ± 0.00191 | 0.59171 ± 0.00319 | 5.951 ± 1.160 | +0.689 ± 0.410 | 0 |
| `bathtub_isoFLOP` | 1894 (31.03M) | 118 (6.23%) | 378.78 ± 0.18 | 717.40 ± 0.36 | 17.5840 (+0.07%) | **0.63097 ± 0.00176** | [0.62974, 0.63299] | 0.63102 ± 0.00175 | 0.62989 ± 0.00188 | 0.55513 ± 0.00162 | 4.931 ± 0.024 | +0.395 ± 0.083 | 0 |
<!-- /AUTO_TABLE:ARM_SUMMARY_3SEED -->

### 3.2 Paired 3-Seed Hypothesis Contrasts (`df = 2`, Two-Sided Student-$t$, Exact 95% CI & `[Min, Max]`)

<!-- AUTO_TABLE:PAIRED_CONTRASTS_3SEED -->
| Contrast (`Candidate vs. Reference`) | Seed `42` `ΔmBPB` | Seed `137` `ΔmBPB` | Seed `2026` `ΔmBPB` | **Mean `Δpop05` (`mBPB ± SD`)** | `[Min, Max]` `ΔmBPB` | Paired `t` (`df=2`) | Two-Sided `p` | 95% CI (`mBPB`) | Mean `ΔExpPop` (`mBPB`) | Mean `Δk=8` (`mBPB`) | Mean `ΔWC` (`s`) | Mean `ΔPFLOP` |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `fixed_anc16_isoWC` vs `full_1200` | -14.47 | -10.77 | -9.38 | **-11.54 ± 2.63** | [-14.47, -9.38] | -7.60 | 0.01689 | [-18.08, -5.00] | -10.77 | -13.16 | -0.30 | -2.1217 |
| `bathtub_isoWC` vs `full_1200` | -15.14 | -12.97 | -9.67 | **-12.59 ± 2.75** | [-15.14, -9.67] | -7.92 | 0.01557 | [-19.44, -5.75] | -11.45 | -13.70 | +0.00 | -2.1217 |
| `bathtub_isoWC` vs `fixed_anc16_isoWC` | -0.67 | -2.20 | -0.29 | **-1.05 ± 1.01** | [-2.20, -0.29] | -1.80 | 0.21292 | [-3.56, +1.46] | -0.68 | -0.54 | +0.30 | +0.0000 |
| `bathtub_isoFLOP` vs `full_1200` | -25.03 | -22.07 | -18.77 | **-21.96 ± 3.13** | [-25.03, -18.77] | -12.14 | 0.00671 | [-29.74, -14.18] | -20.68 | -22.96 | +87.00 | +0.0123 |
| `bathtub_isoTok` vs `full_1200` | +13.80 | +13.66 | +18.82 | **+15.43 ± 2.94** | [+13.66, +18.82] | +9.09 | 0.01189 | [+8.12, +22.73] | +16.48 | +14.10 | -175.60 | -6.4313 |
<!-- /AUTO_TABLE:PAIRED_CONTRASTS_3SEED -->

- **Bonus Halting Crystallization Effect of U-Shaped Bathtub Cooldown:** Beyond beating `fixed_anc16_isoWC` in held-out BPB on `3/3` seeds (`-1.05 ± 1.01 mBPB`, `p = 0.213`, not statistically significant at `n=3`) at zero anchor or FLOP overhead (`104` total / `103` post-warmup anchors, `15.4500 PFLOP`), dense WSD-cooldown anchoring in `bathtub_isoWC` and `bathtub_isoFLOP` crystallizes `W_pop` so adaptive inference halts at **`4.949 ± 0.016`** `pop_th=0.50` ticks (`4.928 ± 0.020` Expected-Pop, `169.17 MF/tok`) and **`4.931 ± 0.024`** `pop_th=0.50` ticks (`4.918 ± 0.017` Expected-Pop, `168.89 MF/tok`) instead of `7.739 ± 0.011` (`7.752 ± 0.019` Expected-Pop, `248.97 MF/tok`) on `full_1200` (`-32.1%` lower inference FLOPs!).

### 3.3 Three-Seed Table A Per-Tick Uniform Refinement Trajectory (`k=3..8` Mean BPB ± SD)

<!-- AUTO_TABLE:TABLE_A_3SEED -->
| Arm ID | `k=3` (`114.67 MF`) | `k=4` (`142.93 MF`) | `k=5` (`171.19 MF`) | `k=6` (`199.45 MF`) | `k=7` (`227.71 MF`) | `k=8` (`255.97 MF`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `full_1200` | 1.27623 ± 0.00496 | 0.80980 ± 0.00227 | 0.71333 ± 0.00086 | 0.69765 ± 0.00503 | 0.66834 ± 0.00074 | 0.65285 ± 0.00160 |
| `fixed_anc16_isoWC` | 1.05642 ± 0.01312 | 0.66683 ± 0.00374 | 0.64563 ± 0.00360 | 0.64513 ± 0.00446 | 0.64939 ± 0.00547 | 0.63969 ± 0.00045 |
| `bathtub_isoWC` | 1.05755 ± 0.00652 | 0.65592 ± 0.00167 | 0.64051 ± 0.00157 | 0.64012 ± 0.00170 | 0.64127 ± 0.00261 | 0.63915 ± 0.00146 |
| `bathtub_isoTok` | 1.07763 ± 0.00550 | 0.69190 ± 0.00367 | 0.67033 ± 0.00084 | 0.66930 ± 0.00069 | 0.67060 ± 0.00053 | 0.66695 ± 0.00191 |
| `bathtub_isoFLOP` | 1.04004 ± 0.01637 | 0.64518 ± 0.00097 | 0.63114 ± 0.00182 | 0.63100 ± 0.00193 | 0.63299 ± 0.00236 | 0.62989 ± 0.00188 |
<!-- /AUTO_TABLE:TABLE_A_3SEED -->

### 3.4 Complete 15-Run Individual Checkpoint Matrix (`15/15` Full `1,048,575`-Token Held-Out Evals)

<!-- AUTO_TABLE:ALL_15_RUNS -->
| Run ID | Seed | Steps | Anchors | `ms/step` | Wallclock (`s`) | Executed `PFLOP` | **`pop_th=0.50` BPB** | `Expected-Pop` BPB | Table A `k=3` | Table A `k=4` | Table A `k=6` | Table A `k=8` | `ORACLE` BPB | `Q1` `tk` | `Q4` `tk` | `Q4 - Q1` | `Table F` `fb` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `s42_arm1_full_1200` | 42 | 1200 | 1200 | 525.22 | 630.3 | 17.5717 | **0.65477** | 0.65352 | 1.27211 | 0.80758 | 0.69202 | 0.65468 | 0.56422 | 7.447 | 7.921 | +0.474 | 0 |
| `s42_arm2_fixed_anc16_isoWC` | 42 | 1664 | 104 | 378.26 | 629.4 | 15.4500 | **0.64030** | 0.63915 | 1.04992 | 0.67092 | 0.65006 | 0.63999 | 0.55801 | 7.123 | 7.624 | +0.500 | 0 |
| `s42_arm3_bathtub_isoWC` | 42 | 1664 | 104 | 378.69 | 630.1 | 15.4500 | **0.63963** | 0.63944 | 1.06383 | 0.65533 | 0.63927 | 0.63858 | 0.56764 | 4.790 | 5.053 | +0.263 | 0 |
| `s42_arm4_bathtub_isoTok` | 42 | 1200 | 75 | 378.80 | 454.6 | 11.1404 | **0.66857** | 0.66871 | 1.07941 | 0.68869 | 0.66894 | 0.66665 | 0.59308 | 4.930 | 6.039 | +1.109 | 0 |
| `s42_arm5_bathtub_isoFLOP` | 42 | 1894 | 118 | 378.71 | 717.3 | 17.5840 | **0.62974** | 0.62973 | 1.05532 | 0.64434 | 0.62963 | 0.62876 | 0.55570 | 4.749 | 5.121 | +0.372 | 0 |
| `s137_arm1_full_1200` | 137 | 1200 | 1200 | 525.08 | 630.1 | 17.5717 | **0.65226** | 0.65108 | 1.27483 | 0.80971 | 0.69920 | 0.65215 | 0.56135 | 7.468 | 7.958 | +0.490 | 0 |
| `s137_arm2_fixed_anc16_isoWC` | 137 | 1664 | 104 | 379.08 | 630.8 | 15.4500 | **0.64149** | 0.64136 | 1.07152 | 0.66360 | 0.64138 | 0.63917 | 0.56124 | 4.900 | 5.895 | +0.995 | 0 |
| `s137_arm3_bathtub_isoWC` | 137 | 1664 | 104 | 379.07 | 630.8 | 15.4500 | **0.63929** | 0.63918 | 1.05801 | 0.65463 | 0.63902 | 0.63806 | 0.56519 | 4.776 | 5.099 | +0.323 | 0 |
| `s137_arm4_bathtub_isoTok` | 137 | 1200 | 75 | 379.29 | 455.1 | 11.1404 | **0.66592** | 0.66528 | 1.08203 | 0.69590 | 0.66887 | 0.66521 | 0.58806 | 7.015 | 7.304 | +0.289 | 0 |
| `s137_arm5_bathtub_isoFLOP` | 137 | 1894 | 118 | 378.64 | 717.1 | 17.5840 | **0.63019** | 0.63032 | 1.04203 | 0.64495 | 0.63016 | 0.62885 | 0.55331 | 4.702 | 5.189 | +0.487 | 0 |
| `s2026_arm1_full_1200` | 2026 | 1200 | 1200 | 525.69 | 630.8 | 17.5717 | **0.65176** | 0.65051 | 1.28174 | 0.81211 | 0.70172 | 0.65171 | 0.56075 | 7.402 | 7.963 | +0.561 | 0 |
| `s2026_arm2_fixed_anc16_isoWC` | 2026 | 1664 | 104 | 378.70 | 630.1 | 15.4500 | **0.64238** | 0.64230 | 1.04782 | 0.66597 | 0.64395 | 0.63991 | 0.55949 | 5.000 | 6.516 | +1.516 | 0 |
| `s2026_arm3_bathtub_isoWC` | 2026 | 1664 | 104 | 378.76 | 630.3 | 15.4500 | **0.64209** | 0.64214 | 1.05081 | 0.65781 | 0.64208 | 0.64080 | 0.56522 | 4.743 | 5.154 | +0.411 | 0 |
| `s2026_arm4_bathtub_isoTok` | 2026 | 1200 | 75 | 378.89 | 454.7 | 11.1404 | **0.67058** | 0.67057 | 1.07146 | 0.69110 | 0.67009 | 0.66899 | 0.59398 | 4.850 | 5.519 | +0.669 | 0 |
| `s2026_arm5_bathtub_isoFLOP` | 2026 | 1894 | 118 | 378.98 | 717.8 | 17.5840 | **0.63299** | 0.63302 | 1.02276 | 0.64624 | 0.63320 | 0.63206 | 0.55639 | 4.723 | 5.048 | +0.325 | 0 |
<!-- /AUTO_TABLE:ALL_15_RUNS -->

---

## 4. Phase B — `D=1024` (`90.230M`) Mechanistic Gradient-Fidelity & Fixed-Accounting Proofs

### 4.1 10-Family `--grad-fidelity` Trajectory Across Steps `1, 200, 600, 1000, 1200` (`BFP8_B/HiFi2`, `8` Batches = `131,072` Tok/Probe)

Probing `CarbonJFB 0x85 (hm=0, causal_mass=1)` against exact `K=8` Full-BPTT gradients $g_f$ on Seed-42 `full_1200` snapshots confirms that the **Inverted-U $\cos(g_s, g_f)$ trajectory law** discovered at `D=256` (`8.11M`) holds cleanly at `D=1024` (`90.230M`):

<!-- AUTO_TABLE:PHASE_B_GRAD_FIDELITY -->
| Parameter Family | Params | Step `1` (`S` / `C`) | Step `200` (`S` / `C`) | Step `600` (`S` / `C`) | Step `1000` (`S` / `C`) | Step `1200` (`S` / `C`) | Trajectory Mean `C` | Mean `||g_s|| / ||g_f||` |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| `embed` | 4194304 | 0.5282 / 0.6522 | 0.9621 / 0.9769 | 0.9707 / 0.9875 | 0.9615 / 0.9745 | 0.9652 / 0.9772 | 0.9137 | 0.881 |
| `mem_writers` | 10494980 | 0.5357 / 0.6605 | 0.8587 / 0.8906 | 0.7994 / 0.8447 | 0.7421 / 0.7979 | 0.7304 / 0.7552 | 0.7898 | 0.464 |
| `ep_readers` | 6291552 | 0.7575 / 0.8713 | 0.8095 / 0.8145 | 0.7525 / 0.7794 | 0.6894 / 0.7094 | 0.6935 / 0.7086 | 0.7766 | 0.445 |
| `sparse_tables` | 1851416 | 0.3327 / 0.4019 | 0.8339 / 0.8509 | 0.7913 / 0.7966 | 0.7378 / 0.7410 | 0.7436 / 0.7428 | 0.7066 | 0.278 |
| `routers` | 16784 | 0.4245 / 0.5838 | 0.8165 / 0.8464 | 0.7552 / 0.7707 | 0.6962 / 0.7514 | 0.6949 / 0.6913 | 0.7287 | 0.426 |
| `moe_experts` | 65218560 | 0.4998 / 0.6135 | 0.8232 / 0.8588 | 0.7852 / 0.8462 | 0.7282 / 0.7734 | 0.7273 / 0.7494 | 0.7682 | 0.397 |
| `film_attnres` | 24584 | 0.5063 / 0.6081 | 0.8179 / 0.8329 | 0.8033 / 0.8826 | 0.7129 / 0.7808 | 0.7086 / 0.6866 | 0.7582 | 0.737 |
| `ode_memassim` | 2131968 | 0.4470 / 0.5473 | 0.8117 / 0.8431 | 0.7678 / 0.8188 | 0.7095 / 0.7495 | 0.7076 / 0.7258 | 0.7369 | 0.358 |
| `readout` | 5120 | 1.0000 / 1.0000 | 0.9998 / 0.9996 | 0.9999 / 0.9998 | 0.9999 / 0.9999 | 0.9999 / 0.9999 | 0.9998 | 1.001 |
| `halting` | 1042 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 | 1.005 |
| `global_dense` | 84463142 | 0.5339 / 0.6565 | 0.8378 / 0.8703 | 0.7783 / 0.8269 | 0.7188 / 0.7680 | 0.7147 / 0.7347 | 0.7713 | 0.447 |
| `global_all` | 90230310 | 0.5301 / 0.6530 | 0.8559 / 0.8688 | 0.8569 / 0.9059 | 0.8157 / 0.8485 | 0.8156 / 0.8540 | 0.8260 | 0.698 |
<!-- /AUTO_TABLE:PHASE_B_GRAD_FIDELITY -->

- **Halting-Mode Ablation at `D=1024` (`hm=0` vs. `hm=1`):** Under `hm=1`, `halting` (`W_pop, b_pop`) cycle cosine shifts from `0.6271` (Step 1) to `0.1914` (Step 1200), whereas `hm=0` maintains exact **`1.0000`** cycle cosine across all 5 trajectory checkpoints.

### 4.2 Fixed-Accounting Trained `--profile-sel` at `D=1024` (`90.230M`)

<!-- AUTO_TABLE:PHASE_B_PROFILES -->
| Profile Tag | Batch | Prec / Fid | `zg_ms` (excl.) | `fwd_ms` | `bwd_ms` | `opt_ms` | `tot_ms` | **`bwd_ms / fwd_ms`** | **`bwd/fwd` FLOPs (Prof)** | **`bwd/fwd` FLOPs (Train)** | `train / adapt_infer` (Train) | `train / k8_infer` (Train) | `tok/s` |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `d1024_b32_bfp8_full_1200_trained` | 32 | `bfp8/hifi2` | 2.409 | 180.23 | 332.58 | 11.32 | 524.13 | **1.8453x** | **2.1689x** | **2.0000x** | 3.596x | 3.492x | 31260 |
| `d1024_b32_bfp8_fixed_anc16_isoWC_trained` | 32 | `bfp8/hifi2` | 2.348 | 180.22 | 179.23 | 12.98 | 372.42 | **0.9945x** | **0.9661x** | **0.9028x** | 2.339x | 2.215x | 43993 |
| `d1024_b32_bfp8_bathtub_isoWC_trained` | 32 | `bfp8/hifi2` | 2.435 | 180.28 | 178.13 | 12.20 | 370.60 | **0.9881x** | **0.9661x** | **0.9028x** | 3.314x | 2.215x | 44209 |
| `d1024_b16_bf16_full_1200_trained` | 16 | `bf16/hifi4` | 2.397 | 362.47 | 616.66 | 7.55 | 986.67 | **1.7013x** | **2.1689x** | **2.1689x** | 3.790x | 3.688x | 8303 |
| `d1024_b16_bf16_bathtub_isoWC_trained` | 16 | `bf16/hifi4` | 2.554 | 362.52 | 292.64 | 8.16 | 663.32 | **0.8073x** | **0.9661x** | **0.9661x** | 3.425x | 2.288x | 12350 |
<!-- /AUTO_TABLE:PHASE_B_PROFILES -->

---

## 5. Verification Gates, Zero-Discrepancy Table Audit & Reproduction Commands

- **Bit-Identical `CR=0` SHA-256 Sync (`Windows <-> devbox`):**
  - [osai_quartz_v8_tt.h](../../zeller/kernels/tt/quartz/osai_quartz_v8_tt.h): `4e31a599527bf604cb371a6ece46cd8e69dc8e462f9ec87a0c9996369b7c19be` (`CR=0`, untouched)
  - [osai_quartz_v8_tt.cpp](../../zeller/kernels/tt/quartz/osai_quartz_v8_tt.cpp): `553e355b12014a7849672d8c88b5f9c754cebf823232a0e2c14bcfa351a04059` (`CR=0`, untouched)
  - [tt_engine_v8.zig](../../zeller/src/quartz/tt_engine_v8.zig): `35b98833e92849b1bbff6f3eb387147a76765588fe15c200ba73af51e91c2eab` (`CR=0`, strictly `@import("std")` & `@import("builtin")` only)
  - [build_quartz_v8_tt.sh](../../zeller/scripts/build_quartz_v8_tt.sh): `5e301d6a108b3ddb399ca18019a9267b9aeb3c35609321c08d3f432f22c546fb` (`CR=0`, untouched)
- **Runtime & Numerical Gates (`devbox:/home/devbox/exp0139_d1024_3seed_logs/verify_*.log`):** `ZERO_LIBPYTHON_VERIFIED (all 3 binaries)`, `zig test` (`11/11` tests passed), `--sel-verify` `100% PASS (0 failures)` in both `BFP8_B/HiFi2` and `BF16/HiFi4`.
- **Automated `0.00000`-Tolerance README Integrity Guard:** Every numeric table in this `README.md` is programmatically generated and verified against [results.json](./results.json) by [plot_d1024_3seed.py](./plot_d1024_3seed.py) (`--verify-readme`).

```bash
# Re-verify 0.00000 numeric mismatch between README.md and results.json & regenerate 4-panel PNG:
uv run --with matplotlib --with numpy python experiments/quartz_d1024_3seed_sub1x/plot_d1024_3seed.py --verify-readme
```
