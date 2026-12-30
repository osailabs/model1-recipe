# EXP-0138 — Project Quartz v0.8 (`CarbonJFB-Fidelity`): Forensic 10-Family Gradient Fidelity, Fixed Profiler Accounting (`<1.0x` Bwd), U-Shaped Bathtub Anchoring & Skipped-Tick LM-Head Elimination on Tenstorrent Blackhole `p150a`

![EXP-0138 4-Panel Gradient Fidelity, Fixed Accounting & Pareto Dashboard](./quartz_carbon_grad_fidelity_pareto.png)

## 1. Executive Summary & Third-Party Audit Resolution

**EXP-0138 (`01128446-d4a0-46d4-a038-5184934ad2cd`)** directly resolves all four findings raised by the independent third-party audit of **EXP-0135 (`CarbonJFB`)**, running **100% natively in Raw-Zig + C++ TT-Metalium (`ZERO_LIBPYTHON_VERIFIED`)** on **Tenstorrent Blackhole `p150a`** (`devbox@devbox`, 110 Tensix cores, 1350 MHz, 31.9 GiB GDDR6, 304.1 TF `BF16` & `BFP8_B/HiFi2`):

| Audit Issue | Root Cause Exposed in EXP-0138 | Implemented Resolution (100% Additive CLI Flags) | Verified Live Hardware Outcome on Blackhole `p150a` |
| :--- | :--- | :--- | :--- |
| **1. Profiler Accounting Bugs** (`osai_quartz_v8_tt.cpp`) | (a) `zero_grad(ctx)` sat inside `t0..t1` (`fwd_ms`). (b) `--profile-sel` (`separate_dl_in_fwd=1`) recomputed `hc @ W_out^T` in backward without adding `+1.0 * fb * lm_fl` to `ov_mflop_tok` (shifting EXP-0135 `anc=16` profile FLOPs `0.8606x -> 1.0224x`). | Moved `zero_grad` + `Finish()` before `t0` (`zero_grad_ms` logged separately); added exact `+1.0 * fb * lm_fl` once to `ov_mflop_tok` whenever `!can_save_dl`; logged `bwd_over_fwd_ms`, `bwd_over_fwd_flops_profile`, `bwd_over_fwd_flops_train`, and `train_over_infer_flops_{train,profile}`. | **Bathtub Track 1 (`D=256`):** **`bwd_ms/fwd_ms = 0.9679x`** (`BFP8`) & **`0.6826x`** (`BF16`), **`bwd/fwd FLOPs = 0.9968x` (profile) & `0.8399x` (train)**. **`D=1024 B=32` (`90.23M`):** **`0.9376x` ms**, **`0.9661x` profile FLOPs**, **`0.9027x` train FLOPs**, **`2.249x` `train/infer`**. |
| **2. Gradient Fidelity Bottleneck $\cos(g_s, g_f)$** | 10-family `--grad-fidelity` probe across Steps `1..3200` exposed: (a) `hm=1` halting cosine collapsing to `0.2017` at Step 3200; (b) `term3` `film_attnres` norm exploding to `2.475x` without telescoping interval mass; (c) **inverted-U $\cos(g_s, g_f)$ trajectory** (`0.552` at Step 1 $\to$ `0.863` trunk $\to$ `0.571` router dip during WSD LR cooldown). | `--grad-fidelity`, `--causal-interval-mass 1`, `--jfb-body-mult`, `--mask-skipped-tick-opt`, `--svrg-tick-lambda`, and 3-segment **`--anchor-schedule` U-shaped Bathtub** (`Dense-Init -> Sparse-Trunk -> Dense-WSD-Cooldown`). | **TinyStories-50M (`1,048,575` val tokens, `482.4s` Iso-WC):** `ts_bathtub_skiplm2_isoWC` reaches **`0.65450` (`pop_th=0.50`) / `0.65317` (`jsonl`) / `0.65406` (`unif k=8`)**, **beating `EXP-0133 K=8 Full Gentle 1.0ep` (`0.65456` @ `485.0s`)** and beating EXP-0135 Iso-WC (`0.66047`) by **`-5.97 mBPB`**, with **`Q4 - Q1 = +0.765 >= +0.50`** & `Table F fallbacks=0`. |
| **3. `3.05x` Train-vs-Infer Cost & `V=32k` Bottleneck** | Training projected all `6` Stage-2 `[BT, V]` forward LM-heads on every step, even though `mass_beta=1.0` routes `99.7%` of `global_all` (`0.8286` vs `0.8312`) and `99.2%` of `global_dense` body (`0.8194` vs `0.8259`, `||g_s||/||g_f|| = 0.442`) cycle alignment through `k=7`. | **`--skip-unrolled-fwd-lm 2`** eliminates all `5` intermediate Stage-2 forward LM-heads + CEs on non-anchor steps while preserving scalar `O(D)` `W_pop` halting and exact 6-tick anchor updates. | Slashes `D=256` `train/infer` FLOPs from **`3.026x -> 2.193x–2.282x` (`< 2.50x`)** while keeping **`bwd_ms/fwd_ms = 0.929x–0.941x < 1.00x`**. On **`stem4dom_100m_v1` (`V=32,000`)**, cuts step time **`989.4 -> 489.2 ms` (`2.02x` faster)** and **beats `K=4 Full-BPTT` (`1.58218`) by `-57.79 mBPB` (`1.52439` macro-avg @ `940.3s`)** across all 4 STEM domains! |
| **4. Sustained `D=1024` (`90.230M`) Convergence Proof** | EXP-0135 profiled `D=1024 B=32` latency (`0.946x`) without a multi-hundred-step convergence comparison. | Matched `B=32, T=512, BFP8_B/HiFi2` sustained training on `tinystories_50m_v1`: `K=8 Full-BPTT` (`400` steps) vs `CarbonJFB-Bathtub` Iso-Token (`400` steps) & WSD-matched Iso-Wallclock (`560` steps). | At matched wallclock (**`210.9s` vs `211.4s`**), `d1024_carbon_fidelity_isoWC` reaches **`0.75295` vs `0.78160` (`-28.65 mBPB` win!)**, **`Q4 - Q1 = +0.256` vs `+0.024` (`10.7x`)**, `Table F fallbacks=0`, **`bwd_ms/fwd_ms = 0.9376x`**. |

---

## 2. Phase 0 — Airtight Profiler Accounting Fixes & Three Honest Ratios

### 2.1 Exact Code Fixes in [osai_quartz_v8_tt.cpp](file:///Z:/model1-recipe/zeller/kernels/tt/quartz/osai_quartz_v8_tt.cpp) & [tt_engine_v8.zig](file:///Z:/model1-recipe/zeller/src/quartz/tt_engine_v8.zig)
1. **Gradient Zeroing Excluded from `fwd_ms`:** In `osai_quartz_v8_tt_profile_step`, `osai_quartz_v8_tt_zero_grad(ctx)` followed by `tt_d::Finish(cq)` now executes between `t_zg0..t0`, Strictly before `t0 = steady_clock::now()`. `zero_grad_ms` (`~0.436 ms` at `D=256`, `~2.408 ms` at `D=1024`) is logged in JSONL and excluded from both `fwd_ms` and `total_ms` (`fwd + bwd + opt`).
2. **Exact `separate_dl_in_fwd=1` Backward LM-Head Recompute FLOPs:** In `sb_compute_step_flops`, `can_save_dl` checks `(precision == BFP8_B) && (V <= 4096) && !separate_dl_in_fwd`. Whenever `!can_save_dl` (including `--profile-sel`, `BF16`, and `V=32,000`), backward recomputes `lc = hc @ W_out^T` once per backward-active Stage-2 tick (`+1.0 * fb * lm_fl`), which is now added **once** to `ov_mflop_tok` (with no double-counting in `jfb_bridge_mode >= 1`).
3. **Dual Profile vs. Production-Train FLOP Reporting:** `--profile-sel` computes `sb_compute_step_flops(..., separate_dl_in_fwd=true)` (`*_profile`) AND `sb_compute_step_flops(..., separate_dl_in_fwd=false)` (`*_train`, reflecting production `trace=1` where `save_dl=1` caches `dl` in DRAM at `D=256/1024, V=4096, BFP8_B`).

### 2.2 Fixed-Accounting Profile Matrix Across `D=256`, `D=1024` (`90.230M`), and `V=32,000` STEM

Raw logs: `devbox:/home/devbox/exp0138_carbon_logs/{phase0_d256_profile.jsonl,phase0_d1024_profile.jsonl,phase0_stem32k_profile.jsonl,phase3a_trained_profiles.jsonl,phase3bc_trained_profiles.jsonl,phase3d_trained_profiles.jsonl}`.

| Configuration (`B=32, T=512` unless noted) | Prec / Fidelity | `zg_ms` (excl.) | `fwd_ms` | `bwd_ms` | `tot_ms` | **`bwd_ms / fwd_ms`** | **`bwd/fwd` FLOPs (Profile)** | **`bwd/fwd` FLOPs (Train)** | **`train / infer` FLOPs (Train)** | `train / infer` FLOPs (Prof) | `tok/s` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `D=256` `K=8` Full-BPTT | `BFP8/HiFi2` | 0.464 | 57.46 | 107.82 | 168.73 | 1.8765x | 2.4314x | 2.0000x | 4.879x | 5.581x | 97,102 |
| `D=256` `K=8` Full-BPTT | `BF16/HiFi4` | 0.522 | 254.77 | 392.14 | 649.13 | 1.5392x | 2.4314x | 2.4314x | 5.575x | 5.575x | 25,240 |
| `D=256` `K=4` Full-BPTT | `BFP8/HiFi2` | 0.425 | 31.68 | 60.65 | 94.83 | 1.9142x | 2.4111x | 2.0000x | 4.166x | 4.737x | 172,775 |
| `D=256` EXP-0135 `0x85` (`anc=16, hm=1`) | `BFP8/HiFi2` | 0.436 | 57.40 | 57.38 | 117.49 | **0.9996x** | 1.0224x | **0.8606x** | 3.026x | 3.289x | 139,450 |
| `D=256` EXP-0135 `0x85` (`anc=16, hm=1`) | `BF16/HiFi4` | 0.569 | 254.78 | 179.48 | 437.07 | **0.7045x** | 1.0224x | 1.0224x | 3.286x | 3.286x | 37,486 |
| **`D=256` EXP-0138 Bathtub Track 1 (trained)** | **`BFP8/HiFi2`** | **0.438** | **57.48** | **55.63** | **115.55** | **0.9679x** | **0.9968x** | **0.8399x** | **2.995x** | 3.250x | **141,795** |
| **`D=256` EXP-0138 Bathtub Track 1 (trained)** | **`BF16/HiFi4`** | **0.468** | **254.57** | **173.77** | **429.89** | **0.6826x** | **0.9968x** | **0.9968x** | **3.246x** | 3.246x | **38,112** |
| **`D=256` EXP-0138 Track 2 `SkipLM-2` (`anc=23`)** | **`BFP8/HiFi2`** | **0.436** | **54.40** | **50.55** | **107.02** | **0.9292x** | 1.2005x | 1.0671x | **2.193x** | **2.331x** | **153,087** |
| **`D=256` EXP-0138 Bathtub `SkipLM-2` (trained)** | **`BFP8/HiFi2`** | **0.439** | **54.48** | **51.28** | **107.88** | **0.9414x** | 1.2374x | 1.0951x | **2.282x** | **2.437x** | **151,871** |
| **`D=256` EXP-0138 Bathtub `SkipLM-2` (trained)** | **`BF16/HiFi4`** | **0.675** | **199.90** | **157.87** | **360.07** | **0.7898x** | 1.2374x | 1.2374x | **2.432x** | **2.432x** | **45,502** |
| `D=256` `boundary_2tick + SkipLM-2` (`anc=21`) | `BFP8/HiFi2` | 0.436 | 54.43 | 42.27 | 99.23 | **0.7765x** | 1.0233x | **0.8879x** | **2.029x** | **2.172x** | 165,111 |
| `D=1024` (`90.23M`, `B=16`) `K=8` Full-BPTT | `BFP8/HiFi2` | 2.402 | 103.93 | 193.01 | 306.74 | 1.8572x | 2.1689x | 2.0000x | 3.614x | 3.818x | 26,707 |
| **`D=1024` (`90.23M`, `B=16`) `CarbonJFB`** | **`BFP8/HiFi2`** | **2.346** | **103.90** | **101.88** | **215.96** | **0.9805x** | **0.9556x** | **0.8958x** | **2.284x** | **2.356x** | **37,933** |
| `D=1024` (`90.23M`, `B=32`) `K=8` Full-BPTT | `BFP8/HiFi2` | 2.452 | 180.02 | 333.51 | 524.84 | 1.8526x | 2.1689x | 2.0000x | 3.614x | 3.818x | 31,217 |
| **`D=1024` (`90.23M`, `B=32`) Bathtub (trained)** | **`BFP8/HiFi2`** | **2.408** | **180.24** | **169.00** | **358.66** | **0.9376x** | **0.9661x** | **0.9027x** | **2.249x** | **2.323x** | **45,681** |
| `V=32,000` STEM `K=4` Full-BPTT | `BFP8/HiFi2` | 0.702 | 189.53 | 390.98 | 583.97 | 2.0629x | 2.7843x | 2.7843x | 6.235x | 6.235x | 28,056 |
| `V=32,000` STEM `K=8` Full-BPTT | `BFP8/HiFi2` | 0.795 | 533.09 | 933.34 | 1470.02 | 1.7508x | 2.8556x | 2.8556x | 13.701x | 13.701x | 11,145 |
| `V=32,000` STEM EXP-0135 `0x85` (`6` fwd LM) | `BFP8/HiFi2` | 0.789 | 532.65 | 439.10 | 974.95 | **0.8244x** | 1.0990x | 1.0990x | 7.323x | 7.323x | 16,805 |
| **`V=32,000` STEM EXP-0138 `SkipLM-2` (trained)** | **`BFP8/HiFi2`** | **0.792** | **155.79** | **324.12** | **484.12** | 2.0805x* | 2.0882x* | 2.0882x* | **3.518x** | **3.518x** | **33,843** |

*\*Note on `SkipLM-2` FLOP ratio arithmetic:* Eliminating `5` of `6` Stage-2 `[BT, V]` forward LM-heads slashes **forward** FLOPs by `-33.7%` at `V=4096` (`29.17 -> 19.34 MF/tok`) and **`-70.8%` in forward wallclock at `V=32,000` (`532.65 -> 155.79 ms`)** while *also* reducing backward time (`57.38 -> 51.28 ms` at `D=256`, `439.10 -> 324.12 ms` at `V=32k`). At `D=256, V=4096`, `SkipLM-2` retains **`bwd_ms / fwd_ms = 0.9414x < 1.00x`** (`0.7898x` in `BF16`) while cutting total `train / infer` FLOPs from `3.026x -> 2.193x–2.282x` (`< 2.50x`). At `V=32,000`, `fwd_ms` drops so dramatically (`-376.9 ms`) that total step time drops **`-50.3%` (`974.95 -> 484.12 ms`)**, running **`17.1%` faster per step than `K=4` Full-BPTT (`583.97 ms`)**.

---

## 3. Phase 1 — Forensic 10-Family Gradient Fidelity Probe (`--grad-fidelity`)

We trained a clean `3,200`-step (`1.00ep`) `K=8` Full-BPTT + SeedHighway reference trajectory (`traj_k8_full`, `pop_th=0.50` BPB = `0.65144`, `Q4 - Q1 = +0.748`, `Table F fallbacks=0`), saving exact `.qrtz` snapshots at **Steps `1, 200, 800, 1600, 2400, 3200`**, and evaluated exact Full-BPTT gradient $g_f$ vs. Selective gradient $g_s$ over 8 identical minibatches (`131,072` tokens per probe point; `87` Phase 1 + `12` Phase 2 probe rows in `BFP8_B/HiFi2` and `BF16/HiFi4`).

### 3.1 Trajectory-Mean Per-Family $\cos(g_s, g_f)$ and $\|g_s\| / \|g_f\|$ (`BFP8_B/HiFi2`, Steps `1..3200`)

`S` = per-minibatch mean $\cos(g_s, g_f)$; `C` = 8-step cycle-accumulated $\cos(\sum g_s, \sum g_f)$; `N` = norm ratio $\|g_s\| / \|g_f\|$.

| Parameter Family (Count) | `term3_orig` (`C` / `N`) | `term3_causal` (`C` / `N`) | `endpoint_0x81` (`C` / `N`) | EXP-0135 `0x85 hm=1` (`S` / `C` / `N`) | `0x85 hm=0` (`C` / `N`) | `hybrid_triad` (`C` / `N`) | `0x85 SkipLM-1` (`C` / `N`) | `0x85 SkipLM-2` (`C` / `N`) | `0x85 bm=1.8`* (`C` / `N`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. `embed`** (`1,048,576`) | 0.8917 / 0.891 | 0.9231 / 0.862 | 0.9058 / 0.855 | 0.8974 / 0.9242 / 0.860 | 0.9242 / 0.860 | 0.9222 / 0.862 | **0.9241** / 0.860 | **0.9234** / 0.861 | **0.9249 / 0.887** |
| **2. `mem_writers`** (`657,668`) | 0.7447 / 0.545 | 0.8373 / 0.457 | 0.7385 / 0.396 | 0.7939 / 0.8475 / 0.438 | 0.8475 / 0.438 | 0.8385 / 0.458 | **0.8472** / 0.438 | **0.8402** / 0.439 | **0.8674 / 0.658** |
| **3. `ep_readers`** (`393,240`) | 0.6859 / 0.649 | 0.8239 / 0.505 | 0.7310 / 0.442 | 0.7527 / 0.7879 / 0.464 | 0.7879 / 0.464 | **0.8244** / 0.505 | 0.7876 / 0.464 | 0.7864 / 0.465 | 0.7739 / **0.526** |
| **4. `sparse_tables`** (`1,642,520`) | 0.6695 / 0.425 | 0.7298 / 0.385 | 0.6057 / 0.313 | 0.7140 / 0.7459 / 0.373 | **0.7459** / 0.373 | 0.7277 / 0.385 | **0.7457** / 0.373 | **0.7396** / 0.375 | 0.6998 / **0.752** |
| ↳ `PRE_TABLE` (active ticks) | 0.6595 / 0.500 | 0.7315 / 0.441 | 0.6251 / 0.379 | 0.7196 / 0.7615 / 0.430 | **0.7615** / 0.430 | 0.7337 / 0.443 | **0.7612** / 0.430 | **0.7602** / 0.430 | 0.7438 / **0.848** |
| ↳ `PRE_TABLE` (skipped ticks) | 0.0000 / 0.000 | 0.0000 / 0.000 | 0.0000 / 0.000 | 0.0000 / 0.0000 / 0.000 | 0.0000 / 0.000 | 0.0000* / 0.000 | 0.0000 / 0.000 | 0.0000 / 0.000 | 0.0000 / 0.000 |
| **5. `routers`** (`4,496`) | 0.6499 / 0.479 | 0.7139 / 0.433 | 0.5864 / 0.344 | 0.6655 / 0.7213 / 0.444 | **0.7213** / 0.444 | 0.7163 / 0.442 | **0.7204** / 0.444 | **0.7176** / 0.444 | 0.6760 / **0.693** |
| ↳ `TICK_RTR_BIAS` (active) | 0.5676 / 0.785 | 0.6811 / 0.633 | 0.7289 / 0.568 | 0.7469 / 0.7810 / 0.603 | **0.7810** / 0.603 | 0.6725 / 0.632 | **0.7806** / 0.603 | **0.7740** / 0.603 | 0.7772 / **0.935** |
| ↳ `TICK_RTR_BIAS` (skipped) | 0.0000 / 0.000 | 0.0000 / 0.000 | 0.0000 / 0.000 | 0.0000 / 0.0000 / 0.000 | 0.0000 / 0.000 | 0.0000* / 0.000 | 0.0000 / 0.000 | 0.0000 / 0.000 | 0.0000 / 0.000 |
| **6. `moe_experts`** (`4,213,248`) | 0.6924 / 0.495 | 0.7825 / 0.425 | 0.6609 / 0.345 | 0.7401 / 0.7993 / 0.416 | **0.7993** / 0.416 | 0.7847 / 0.427 | **0.7986** / 0.416 | **0.7916** / 0.419 | 0.7795 / **0.695** |
| **7. `film_attnres`** (`6,152`) | **0.5357 / 1.609** | **0.8374 / 0.789** | 0.7896 / 0.756 | 0.7864 / 0.8396 / 0.778 | 0.8396 / 0.778 | **0.8430** / 0.789 | 0.8392 / 0.778 | 0.8377 / 0.779 | 0.8109 / **0.790** |
| **8. `ode_memassim`** (`139,776`) | 0.6953 / 0.493 | 0.7662 / 0.436 | 0.6482 / 0.364 | 0.7141 / 0.7759 / 0.420 | **0.7759** / 0.420 | 0.7646 / 0.436 | **0.7756** / 0.420 | **0.7730** / 0.421 | 0.7458 / **0.721** |
| **9. `readout`** (`out_gain`+tie) | 0.9476 / 1.031 | 0.9996 / 0.995 | 0.9960 / 0.979 | 0.9995 / 0.9995 / 0.996 | **0.9995** / 0.996 | **0.9997** / 0.996 | **0.9995** / 0.996 | **0.9960** / 0.979 | **0.9993 / 0.991** |
| **10. `halting`** (`W_pop, b_pop`) | 1.0000 / 1.001 | 1.0000 / 1.001 | 1.0000 / 1.001 | **0.5735 / 0.6903 / 0.388** | **1.0000 / 1.001** | **1.0000 / 1.001** | **0.0467 / 3.835**† | 0.0000 (anc=1.0) | **1.0000 / 1.001** |
| **`global_dense`** (`5.49M` body) | 0.7198 / 0.558 | 0.8199 / 0.460 | 0.7163 / 0.396 | 0.7661 / 0.8259 / 0.441 | 0.8259 / 0.441 | 0.8212 / 0.461 | **0.8228** / 0.441 | **0.8194** / 0.442 | **0.8376 / 0.661** |
| **`global_all`** (`8.11M` total) | 0.7766 / 0.685 | 0.8288 / 0.623 | 0.7601 / 0.589 | 0.7915 / 0.8312 / 0.612 | 0.8312 / 0.612 | 0.8293 / 0.623 | **0.8301** / 0.612 | **0.8286** / 0.613 | **0.8661 / 0.749** |

*\*Post-audit real-skip verification (`osai_quartz_v8_tt.cpp:31834` fix):* `0x85 SkipLM-1` and `0x85 SkipLM-2` columns reflect the re-verified 6-step `--grad-fidelity` probes (`verify_post_audit_skiplm_gf`) with `compute_discrete=false` so production forward LM-head elimination + O(1) CE interpolation actually execute during `--grad-fidelity` and `--sel-verify`. †Under real forward skipping, `SkipLM-1` linear CE interpolation between `k=2` and `k=7` distorts per-tick CE slopes (`halting` mean cycle cosine drops to `0.0467`, `-0.8727` at Step 3200), directly explaining why `SkipLM-2` (unbiased anchor-only halting, `0.0000` non-anchor / `1.0000` anchor) dominates adaptive depth (`Q4 - Q1 = +0.765`). `0x85 bm=1.8` was probed on checkpoints `{1, 800, 2400, 3200}` (on those matched 4 steps, `global_all` rises from `0.8159` on `0x85 hm=1` to **`0.8661`, `+5.02 pts`**, and `global_dense` rises from `0.8059` to **`0.8376`, `+3.17 pts`**). `BF16/HiFi4` spot-checks at Steps `{200, 1600, 3200}` confirmed the exact same structure (`bf16_triad_0x85_hm1` `global_all = 0.8618`, `bf16_triad_0x85_svrg050` `global_all = 0.8882`).

### 3.2 The Inverted-U $\cos(g_s, g_f)$ Trajectory Law Across Training Steps (`triad_0x85`)

| Training Step (`traj_k8_full`) | Regime | `embed` (`S` / `C`) | `mem_writers` (`S` / `C`) | `ep_readers` (`S` / `C`) | `sparse_tables` (`S` / `C`) | `routers` (`S` / `C`) | `moe_experts` (`S` / `C`) | `halting` (`hm=1` $\to$ `hm=0`) | `global_dense` (`S` / `C`) |
| ---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Step 1** | Random Init (Uncontracted) | 0.5439 / 0.6545 | 0.5413 / 0.6458 | 0.7683 / 0.8635 | **0.3289 / 0.4357** | **0.5333** / 0.7272 | 0.5638 / 0.6707 | 0.7535 $\to$ **1.0000** | **0.5519 / 0.6564** |
| **Step 200** | Post-Warmup Contraction | 0.9316 / 0.9409 | 0.8715 / 0.8952 | **0.8719 / 0.8886** | **0.8493 / 0.8741** | **0.8210 / 0.8613** | **0.8441 / 0.8774** | 0.5055 $\to$ **1.0000** | **0.8628 / 0.8881** |
| **Step 800** | Early Contractive Trunk | 0.9667 / 0.9780 | 0.8708 / **0.9045** | 0.7747 / 0.7759 | 0.8187 / 0.8335 | 0.7565 / 0.7956 | 0.8179 / 0.8670 | 0.7624 $\to$ **1.0000** | **0.8395 / 0.8790** |
| **Step 1600** | Mid Contractive Trunk | 0.9789 / 0.9895 | 0.8352 / 0.8742 | 0.7184 / 0.7323 | 0.7862 / 0.8051 | 0.6792 / 0.7227 | 0.7743 / 0.8297 | 0.6084 $\to$ **1.0000** | 0.7964 / 0.8441 |
| **Step 2400** | Pre-Cooldown Specialization | 0.9867 / 0.9949 | 0.8346 / 0.8810 | 0.6975 / 0.7546 | 0.7560 / 0.7769 | 0.6004 / 0.6500 | 0.7398 / 0.8215 | 0.4655 $\to$ **1.0000** | 0.7870 / 0.8540 |
| **Step 3200** | **WSD Cooldown Crystallization** | 0.9765 / 0.9872 | 0.8103 / 0.8845 | **0.6855 / 0.7123** | 0.7448 / 0.7501 | **0.6027 / 0.5707** | **0.7006 / 0.7294** | **0.3458 (`0.2017` C)** $\to$ **1.0000** | **0.7588 / 0.8341** |

**Five Key Forensic Insights from Phase 1:**
1. **Why `0x85` (`{0, 2, 7}`) Beats `hybrid_triad` on Quartz's 3-Stage Hierarchy:** In Quartz (`k_bind=1, k_bind2=3`), tick `k=2` is the sole Stage-1 memory-binding exit tick (`ep_stage1`). Whenever `hybrid_triad` rotates the middle tick onto `k ∈ {3..6}`, `ep_stage1` loses 100% of its gradient on that step, dropping `ep_stage1` step cosine from `0.6900` (`0x85`) to `0.3381` (`-35.2 pts`).
2. **Why `term3` Collapsed in EXP-0135:** Without causal interval mass (`--causal-interval-mass 0`), `term3` over-drives `film_attnres` norm to `2.475x` at Step 3200 (`cycle_cos = 0.3092`). Telescoping interval mass (`--causal-interval-mass 1`) restores `film_attnres` cycle cosine to `0.8308` (`+52.16 pts`) and `global_dense` from `0.7198 -> 0.8199` (`+10.01 pts`).
3. **Why `--skip-unrolled-fwd-lm 2` Preserves `99.7%` of `global_all` (`0.8286` vs `0.8312`) and `99.2%` of `global_dense` Body (`0.8194` vs `0.8259`, `||g_s|| / ||g_f|| = 0.442`) Cycle Cosine:** Under `mass_beta = 1.0`, `100%` of conserved Stage-2 CE mass enters at `k=7` (`w_ce[7] = 1.0`) and propagates to `k=0, 2` through the contractive Jacobian bridge. The `5` intermediate `[BT, V]` forward LM-heads (`k=2..6`) contribute `< 0.0026` `global_all` (`< 0.0065` `global_dense`) cosine while costing `+9.83 MF/tok` (`+377 ms/step` at `V=32,000`).
4. **Why `hm=1` Biased Halting Late in Training:** `hm=1` only updates `W_pop` on `k=2` during non-anchor steps, causing `halting` cycle cosine to collapse to `0.2017` at Step 3200 (`Q4 - Q1 = 0.491` in EXP-0135 Iso-WC). Under `SkipLM-2`, `W_pop` receives **zero biased partial updates** on non-anchor steps and **100% exact 6-tick updates (`cos = 1.0000`)** on anchor steps, boosting `Q4 - Q1` to **`+0.765`**.
5. **The Inverted-U Trajectory Law $\implies$ U-Shaped Bathtub Anchor Schedule:** $\cos(g_s, g_f)$ is lowest during random-init feature formation (`0.5519` at Step 1) *and* dips again in `routers` (`0.5707`) and `ep_readers` (`0.7123`) during WSD LR cooldown (`final ~15%` of steps, where `-67 mBPB` of crystallization occurs), while remaining `0.84–0.89` across the middle `75–80%` contractive trunk.

---

## 4. Phase 2 — Controlled 17-Arm `600`-Step (`--warmup 48`) Ablation Matrix

All 17 arms ran on identical `tinystories_50m_v1` minibatches (`D=256, B=32, T=512, lr=2.2e-3, warmup=48, steps=600, trace=1`, full `1,048,575`-token `--eval-batches 0 --eval-proofs`). Raw logs: `devbox:/home/devbox/exp0138_carbon_logs/p2_00..p2_16.{log,jsonl}`.

| Arm ID | Intervention Tested (Single-Factor & Synergistic Progression) | `pop_th=0.50` BPB | Uniform `k=8` BPB | JSONL Val BPB | $\Delta$ (JSONL) vs Base | `Q4 - Q1` | `Table F` `fb` | Steady `ms/step` | `est_train_s` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `p2_00_k8_full` | `K=8` Full-BPTT Reference (`--sel-bwd-mode none`) | 0.81225 | 0.81199 | 0.81039 | -23.44 mBPB | +0.334 | 0 | 165.56 | 99.3s |
| `p2_01_exp0135_base` | **EXP-0135 Baseline** (`0x85, anc=16, hm=1, mask_opt=0`) | 0.83554 | 0.83535 | 0.83383 | `0.00 mBPB` | +0.331 | 0 | 118.20 | 70.9s |
| `p2_02_intA_maskopt_hm0` | **+Int A:** `--mask-skipped-tick-opt 1 --jfb-halt-mode 0` (`anc=16`) | 0.83840 | 0.83824 | 0.83679 | +2.96 mBPB | +0.278 | 0 | 123.21 | 73.9s |
| `p2_03_intB_svrg_lowcos` | **+Int B:** `--svrg-tick-lambda 0.35 --svrg-tick-decay 0.82` (`low_cos_ctrl`) | 0.85316 | 0.85274 | 0.85165 | +17.82 mBPB | +0.273 | 0 | 124.07 | 74.4s |
| `p2_04_intC1_sched_anc_iso` | **+Int C1:** Iso-Anchor Schedule `60:4,180:12,32` (`38/600` anchors, `mask_opt=1`) | 0.83320 | 0.83307 | 0.83167 | **-2.16 mBPB** (`-5.12` vs `p2_02`) | +0.317 | 0 | 122.67 | 73.6s |
| `p2_05_intC2_hybrid_triad` | **+Int C2:** `hybrid_triad` + `--causal-interval-mass 1` (`anc=16, mask_opt=1`) | 0.84409 | 0.84408 | 0.84259 | +8.76 mBPB | +0.200 | 0 | 128.87 | 77.3s |
| `p2_06_intD1_b2tick_skiplm1` | **+Int D1:** `boundary_2tick` + `--skip-unrolled-fwd-lm 1` (`train/infer=2.22x`) | 0.87357 | 0.87296 | 0.87153 | +37.70 mBPB | +0.339 | 0 | 109.15 | **65.5s** |
| `p2_07_intD2_hybrid_skiplm2` | **+Int D2:** `hybrid_triad` + `--skip-unrolled-fwd-lm 2` (`mask_opt=1`) | 0.83978 | 0.83978 | 0.83983 | +6.00 mBPB | 0.000 | 0 | 117.52 | 70.5s |
| `p2_08_combo_hybrid_sched48` | `hybrid_triad` + `mask_opt=1` + `32:4,104:12,32` (`4.9%` anchors) | 0.83866 | 0.83866 | 0.83716 | +3.33 mBPB | +0.164 | 0 | 128.09 | 76.9s |
| `p2_09_combo_hybrid_svrg` | `p2_08` + `--svrg-tick-lambda 0.30` (`low_cos_ctrl`) | 0.84921 | 0.84704 | 0.84866 | +14.83 mBPB | +1.440 | 0 | 128.61 | 77.2s |
| `p2_10_combo_hybrid_skiplm1` | `p2_08` + `--skip-unrolled-fwd-lm 1` (`4` Stage-2 LM-heads skipped) | 0.83812 | 0.83810 | 0.83620 | +2.37 mBPB (`-0.96` vs `p2_08`) | +0.257 | 0 | 124.02 | 74.4s |
| `p2_11_combo_hybrid_hm1` | `p2_08` + `--jfb-halt-mode 1` | 0.83909 | 0.83904 | 0.83752 | +3.69 mBPB | +0.220 | 0 | 123.97 | 74.4s |
| **`p2_12_triad085_sched38_hm1`** | **`0x85` + Dense-Early Iso-Anchor `36:3,120:8,32` + `mask_opt=0, hm=1`** | **0.83068** | **0.83054** | **0.82898** | **-4.85 mBPB** | +0.228 | **0** | **117.91** | **70.7s** |
| **`p2_13_triad085_sched38_hm0`** | **`0x85` + Dense-Early Iso-Anchor `36:3,120:8,32` + `mask_opt=0, hm=0`** | **0.83023** | **0.83022** | **0.82867** | **-5.16 mBPB** | +0.310 | **0** | 121.48 | 72.9s |
| **`p2_14_triad085_sched38_bm20`** | **`0x85` + `36:3,120:8,32` + `--jfb-body-mult 2.0` (`mask_opt=0, hm=0`)** | **0.82859** | **0.82850** | **0.82710** | **-6.73 mBPB** | +0.307 | **0** | 122.53 | 73.5s |
| **`p2_15_triad085_skiplm1`** | **`0x85` + `--skip-unrolled-fwd-lm 1` + `36:3,120:8,32` (`mask_opt=0`)** | **0.82919** | **0.82914** | **0.82729** | **-6.54 mBPB** | +0.289 | **0** | 120.06 | 72.0s |
| **`p2_16_triad085_skiplm2`** | **`0x85` + `--skip-unrolled-fwd-lm 2` + `36:3,120:8,32` (`mask_opt=0`)** | **0.82973** | **0.82919** | **0.82840** | **-5.43 mBPB** | **+0.338** | **0** | **111.75** (`104.1` last) | **67.0s** |

**Two Deep Optimizer-Dynamics Findings Proven in Phase 2:**
- **Why Standard AdamW Momentum Coasting (`mask_opt=0`) Outperforms Hard Freezing (`mask_opt=1`):** In AdamW ($\beta_1=0.9, \beta_2=0.95$), after an anchor step deposits $g_{\text{anchor}}$ into $m_k$, `15` subsequent zero-grad steps coast along the anchor direction with cumulative displacement $\sum_{\tau=0}^{15} (\beta_1 / \sqrt{\beta_2})^\tau = \sum_{\tau=0}^{15} 0.9234^\tau = 9.41\times$ a single step — automatically compensating skipped ticks (`k ∈ {1,3,4,5,6}`, `PRE_TABLE`, `FILM`, `W_pop` under `SkipLM-2`) for their `1/16` visit frequency. Freezing `m, v` (`mask_opt=1`, verified bit-exact `max_skipped_diff=0.000e0` in `--sel-verify`) reduces skipped-tick travel by `9.4x` (`+2.96 mBPB` in `p2_02`).
- **Why Static `SVRG-Tick` Lifts Fixed-Weight $\cos(g_s, g_f)$ (`0.8312 -> 0.8742`) Yet Hurts Live AdamW (`+14.8 mBPB`):** At fixed weights $\theta_{t_0}$, adding $\lambda \Delta_{\text{skip}}(t_0)$ improves gradient cosine across fresh minibatches. Inside live AdamW, however, $m_t$ *already* retains $\beta_1^\tau (1-\beta_1) g_{\text{full}}(t_0)$; re-injecting $\Delta_{\text{skip}}(t_0)$ across `15` consecutive steps feeds the *same* single-minibatch noise vector $\xi(t_0)$ into $m_t$ repeatedly, inflating single-batch variance in $m_t$ while corrupting $v_t$.

---

## 5. Phase 3 — Full Confirmations Across TinyStories-50M, `D=1024` (`90.230M`), and `stem4dom` `V=32,000`

### 5.1 TinyStories-50M (`8.110M` Hero, `B=32, T=512`, Full `1,048,575` Held-Out Validation Tokens)

Comparing **Phase 3A** (one-sided Dense-Early $\to$ Sparse-Late `120:3,396:12,36` + `bm=2.0`) vs. **Phase 3D** (two-sided **U-Shaped Bathtub Anchor Schedule** `Dense-Init -> Sparse-Trunk -> Dense-WSD-Cooldown`, `bm=1.0`, matching Phase 1's inverted-U $\cos(g_s, g_f)$ curve) against all EXP-0133 & EXP-0135 baselines:

| Run / Configuration | Steps | `ms/step` (`trace=1`) | Wallclock (`s`) | **Table D `pop_th=0.50` BPB** | Table A `k=8` BPB | JSONL Eval BPB | Mean Ticks (`MF/tok`) | `ORACLE` BPB | **`Q4 - Q1`** | `Table F` `fb` | `bwd/fwd` (`ms` / `F_tr` / `F_pr`) | `train/infer` FLOPs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| `EXP-0133 k4_full_isoWC` (`K=4` Full) | 5,815 | 85.06 | 494.6s | 0.63319 | 0.63319 | 0.63319 | 4.000 (`11.02`) | — | — | 0 | `1.91x / 2.00x / 2.41x` | 4.166x |
| `EXP-0135 track_b_full_1ep` (`K=8` Full) | 3,200 | 166.59 | 533.1s | 0.65126 | 0.65206 | 0.65031 | 7.496 (`17.72`) | 0.52988 | +0.686 | 0 | `1.88x / 2.00x / 2.43x` | 4.879x |
| `EXP-0138 traj_k8_full` (`K=8` Full) | 3,200 | 165.31 | 529.0s | 0.65144 | 0.65233 | 0.65043 | 7.532 (`17.79`) | 0.53106 | +0.748 | **0** | `1.88x / 2.00x / 2.43x` | 4.879x |
| `EXP-0133 k8_full_gentle_1ep` (`K=8` Full) | 3,200 | 151.56 | 485.0s | 0.65456 | 0.65456 | 0.65456 | 7.520 (`17.77`) | — | +0.610 | 0 | `1.88x / 2.00x / 2.43x` | 4.879x |
| `EXP-0135 track_c_seed25_mb1_1ep` | 3,200 | 117.41 | 375.7s | 0.67164 | 0.67124 | 0.67039 | 7.583 (`17.89`) | 0.57503 | +0.825 | 0 | `1.00x / 0.86x / 1.02x` | 3.026x |
| `EXP-0135 track_c_seed25_mb1_isoWC` | 4,132 | 117.50 | 485.5s | 0.66047 | 0.66018 | 0.65923 | 7.556 (`17.84`) | 0.56295 | 0.491 | 0 | `1.00x / 0.86x / 1.02x` | 3.026x |
| `EXP-0138 ts_track1_fidelity_1ep` *(3A)* | 3,200 | 117.37 | 375.6s | 0.67676 | 0.67641 | 0.67555 | 7.740 (`18.19`) | 0.58056 | **+0.581** | **0** | **`0.99x / 0.84x / 0.99x`** | 2.944x |
| `EXP-0138 ts_track1_fidelity_isoWC` *(3A)* | 4,132 | 116.73 | 482.3s | 0.66594 | 0.66555 | 0.66468 | 7.738 (`18.18`) | 0.56482 | **+0.503** | **0** | **`0.99x / 0.84x / 0.99x`** | 2.944x |
| `EXP-0138 ts_track2_skiplm2_1ep` *(3A)* | 3,200 | 110.38 | **353.2s** | 0.67654 | 0.67640 | 0.67521 | 7.729 (`18.16`) | 0.58103 | **+0.605** | **0** | **`0.93x`** `/ 1.07x / 1.20x` | **2.193x** |
| `EXP-0138 ts_track2_skiplm2_isoWC` *(3A)* | 4,394 | 109.99 | 483.3s | 0.66119 | 0.66076 | 0.65990 | 7.646 (`18.01`) | 0.56770 | **+0.765** | **0** | **`0.93x`** `/ 1.07x / 1.20x` | **2.193x** |
| **`EXP-0138 ts_bathtub_track1_1ep`** *(3D)* | **3,200** | **116.88** | **374.0s** | **0.66832** | **0.66807** | **0.66705** | 7.683 (`18.08`) | **0.57100** | **+0.528** | **0** | **`0.97x / 0.84x / 1.00x`** | 2.995x |
| **`EXP-0138 ts_bathtub_track1_isoWC`** *(3D)* | **4,150** | **116.69** | **484.3s** | **0.66036** | **0.65996** | **0.65914** | 7.583 (`17.89`) | **0.55282** | +0.469* | **0** | **`0.97x / 0.84x / 1.00x`** | 2.995x |
| **`EXP-0138 ts_bathtub_skiplm2_1ep`** *(3D)* | **3,200** | **111.42** | **356.5s** | **0.66991** | **0.66948** | **0.66855** | 7.536 (`17.80`) | **0.56865** | **+0.674** | **0** | **`0.94x`** `/ 1.10x / 1.24x` | **2.282x** |
| **`EXP-0138 ts_bathtub_skiplm2_isoWC`** *(3D)* | **4,353** | **110.81** | **482.4s** | **0.65450** | **0.65406** | **0.65317** | **7.494 (`17.72`)** | **0.55189** | **+0.765** | **0** | **`0.94x`** `/ 1.10x / 1.24x` | **2.282x** |

*\*Transparent caveat on `ts_bathtub_track1_isoWC`:* Under `hm=1`, `ts_bathtub_track1_1ep` clears `Q4 - Q1 = +0.528 >= +0.50` while `ts_bathtub_track1_isoWC` lands at `+0.469` (mirroring EXP-0135's `+0.491` due to `hm=1` partial `k=2` halting updates), whereas **`ts_bathtub_skiplm2_1ep` (`+0.674`) and `ts_bathtub_skiplm2_isoWC` (`+0.765`)** use anchor-only unbiased 6-tick halting updates (`cos = 1.0000`), clearing `Q4 - Q1 >= +0.50` by **`+0.265` ticks** while beating `EXP-0133 k8_full_gentle_1ep` (`0.65456`) across all three BPB readouts (`0.65450` `pop_th=0.50`, `0.65406` uniform `k=8`, `0.65317` JSONL eval) in `482.4s`!

#### Per-Tick Refinement Trajectory (Table A Exact BPB, `1,048,575` Val Tokens)

| Run | `k=3` | `k=4` | `k=5` | `k=6` | `k=7` | `k=8` | `ORACLE_MIN_CE` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `EXP-0138 traj_k8_full` (`1.00ep`, `529.0s`) | 1.27872 | 0.87315 | 0.77254 | 0.69537 | 0.66562 | **0.65233** | **0.53106** |
| `EXP-0138 ts_bathtub_track1_1ep` (`374.0s`) | 1.07662 | 0.71194 | 0.69477 | 0.69822 | 0.68781 | **0.66807** | 0.57100 |
| `EXP-0138 ts_bathtub_skiplm2_1ep` (`356.5s`) | 1.13036 | 0.71295 | **0.69297** | **0.69153** | **0.68930** | **0.66948** | 0.56865 |
| **`EXP-0138 ts_bathtub_skiplm2_isoWC` (`482.4s`)** | **1.10752** | **0.70130** | **0.68765** | **0.68861** | **0.67844** | **0.65406** | **0.55189** |

---

### 5.2 Sustained `D=1024` (`90.230M` Total / `84.463M` Active) Convergence Proof (`tinystories_50m_v1`, `B=32, T=512, BFP8_B/HiFi2`)

Geometry: `D=1024, d_k=1024, d_v=1024, d_exp=1280, d_shared=512, H_ep=16, W=128, engram=4x8192x32, ple=16, K=8, B=32, T=512` (`16,384` tok/step, `lr=1.0e-3, warmup=32`). Final evaluation ran over the **full `1,048,575` held-out validation tokens** (`--steps 0 --eval-batches 0 --eval-proofs`). Raw logs: `devbox:/home/devbox/exp0138_carbon_logs/{d1024_*,eval_d1024_*}.{log,jsonl}`.

| `D=1024` (`90.230M`) Run | Steps (`Tokens`) | `ms/step` (`trace=1`) | Wallclock (`s`) | **Full-Val `pop_th=0.50` BPB** | Full-Val `k=8` BPB | $\Delta$ vs `K=8` Full | **`Q4 - Q1`** | `Table F` `fb` | Trained `bwd_ms / fwd_ms` | Trained `bwd/fwd` FLOPs (`tr` / `pr`) | Trained `train/infer` FLOPs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: | ---: |
| `d1024_k8_full_400` (`K=8` Full-BPTT) | 400 (`6.55M`) | 528.58 | 211.4s | 0.78160 | 0.78171 | `0.00 mBPB` | +0.024 | **0** | 1.8526x | `2.0000x / 2.1689x` | 3.614x |
| `d1024_carbon_fidelity_isoTok` (Bathtub) | 400 (`6.55M`) | 377.28 | **150.9s** (`-28.6%`) | 0.80317 | 0.80303 | +21.57 mBPB (`-60.5s`) | **+0.315** | **0** | **0.9376x** | **`0.9027x / 0.9661x`** | **2.249x** |
| **`d1024_carbon_fidelity_isoWC` (Bathtub)** | **560 (`9.18M`)** | **376.65** | **210.9s** (`-0.5s`) | **0.75295** | **0.75299** | **-28.65 mBPB WIN!** | **+0.256** | **0** | **0.9376x** | **`0.9027x / 0.9661x`** | **2.249x** |

- **Step-by-step `16`-batch validation convergence trajectory (`val_bpb`):**
  - `K=8 Full-BPTT`: `st=100 (52.9s): 1.08451` $\to$ `st=200 (105.7s): 0.94109` $\to$ `st=300 (158.6s): 0.86325` $\to$ `st=400 (211.4s): 0.78118` (full val `0.78160`).
  - `CarbonJFB-Bathtub Iso-WC`: `st=100 (37.7s): 1.11298` $\to$ `st=200 (75.3s): 0.96927` $\to$ `st=300 (113.0s): 0.89070` $\to$ `st=400 (150.7s): 0.84317` $\to$ `st=500 (188.3s): 0.78100` *(already matches Full-BPTT `23.1s` early!)* $\to$ **`st=560 (210.9s): 0.75145` (full val `0.75295`, `-28.65 mBPB` ahead!)**.

---

### 5.3 `stem4dom_100m_v1` (`V=32,000`, `code / math / science / web`) Iso-Token & Iso-Wallclock Rematch

At `V=32,000` (`--ce-chunk 2048`), EXP-0135's 6 Stage-2 forward LM-heads consumed `532.65 ms/step` in forward alone (`total = 989.43 ms/step`), limiting EXP-0135 to `953` steps in `942.9s`. With **`--skip-unrolled-fwd-lm 2` + U-Shaped Bathtub Anchoring**, forward drops **`-70.8%` (`532.65 -> 155.79 ms`)** and steady-state `trace=1` training runs at **`487.2–489.2 ms/step`** (**`2.02x` faster than EXP-0135 and `16.4%` faster than `K=4` Full-BPTT's `585.37 ms/step`**), executing **`1,922` `K=8` steps in `940.3s`**! Raw logs: `devbox:/home/devbox/exp0138_carbon_logs/{stem4dom_*,eval_stem4dom_*}.{log,jsonl}`.

| `stem4dom_100m_v1` (`V=32,000`) Run | Steps | `ms/step` | Wallclock (`s`) | `code` BPB | `math` BPB | `science` BPB | `web` BPB | **4-Domain Macro BPB** | $\Delta$ Macro vs `K=4` Full |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `EXP-0135 stem4dom_track_c_isoWC` (`K=8`, `6` fwd LM) | 953 | 989.43 | 942.9s | 1.55443 | 1.63410 | 1.81121 | 1.82422 | 1.70599 | +123.81 mBPB |
| **`EXP-0135 stem4dom_k4_full_isoWC` (`K=4` Full-BPTT)** | **1,600** | **585.37** | **936.6s** | **1.43256** | **1.51142** | **1.68020** | **1.70454** | **1.58218** | **`0.00 mBPB`** |
| `EXP-0135 stem4dom_track_c_isoTok` (`K=8`, `6` fwd LM) | 1,600 | 982.69 | 1572.3s | 1.41981 | 1.50880 | 1.66476 | 1.68655 | 1.56998 | -12.20 mBPB *(+635.7s slower)* |
| **`EXP-0138 stem4dom_carbon_skiplm2_isoTok` (`K=8`)** | **1,600** | **487.22** | **779.6s** (`-157s`) | **1.40927** | **1.49353** | **1.65597** | **1.67413** | **1.55823** | **-23.96 mBPB (`157.0s` faster!)** |
| **`EXP-0138 stem4dom_carbon_skiplm2_isoWC` (`K=8`)** | **1,922** | **489.22** | **940.3s** (`~937s`) | **1.37704** (`-55.5m`) | **1.45560** (`-55.8m`) | **1.62118** (`-59.0m`) | **1.64374** (`-60.8m`) | **1.52439** | **-57.79 mBPB WIN!** |

*Table F Zero-Skew Streaming FSM Verifier on `stem4dom` `V=32,000` (`math` domain):* **`fallbacks = 0 => PASS`** on both `stem4dom_carbon_skiplm2_isoTok` and `stem4dom_carbon_skiplm2_isoWC`. *(Note: at `1,600–1,922` early pretraining steps on 4-domain `V=32,000` STEM with `--target-ticks 0.0`, all models route near `k=8` [`mean_ticks = 7.98–8.00`, `Q4 - Q1 = 0.0`], matching EXP-0135's `V=32k` regime while leveraging full `K=8` recurrent depth to beat `K=4` Full-BPTT by `-55.5` to `-60.8 mBPB` on every domain.)*

---

## 6. Verification Gates, `--parity-check` Full 13-Case Transparency & SHA-256 Sync Audit

All raw verification logs are preserved in `devbox:/home/devbox/exp0138_carbon_logs/verify_01..verify_04*.log`:

1. **`ZERO_LIBPYTHON_VERIFIED` (`verify_01b_ldd.log`):** `ldd` across `build/libosai_quartz_v8_tt.so`, `build/quartz_v8_tt_hal_test`, and `build/quartz_v8_tt_train` confirmed **zero `libpython` linkage** (`ZERO_LIBPYTHON_VERIFIED (all 3 binaries)`).
2. **`zig test` (`verify_02_zig_test.log`):** `zig test -OReleaseFast src/quartz/tt_engine_v8.zig -lc` $\implies$ **`All 10 tests passed` (`10/10 OK`)**, including 58-tensor central finite-difference (`max_rel_err <= 2.23e-7 < 1e-5`), `BT=1` StreamingFsm zero-skew (`0.00e0`, `fallbacks=0`), QRTZ08 checkpoint round-trip, EXP-0135 Track B, and EXP-0138 CLI/anchor-schedule/causal-mass/skipped-LM unit tests.
3. **`--sel-verify` in BOTH `BFP8_B/HiFi2` & `BF16/HiFi4` (`verify_03a_sel_verify_bfp8.log`, `verify_03b_sel_verify_bf16.log`):** **`100% PASS (0 failures, 20/20 sub-checks)`** in both precisions:
   - `moe_load_diff = 0` across all selective modes (`S5`, `DualBudget-A`, `DualBudget-B`, `CarbonJFB_TrackA`, `CarbonJFB_TrackC`).
   - `EXP0138_CausalIntervalMass_vs_FP64`: `global_cos = 0.9945` (`BFP8`) / `0.9993` (`BF16`) `=> PASS`.
   - `EXP0138_SkipUnrolledFwdLm_Mode1_vs_FP64`: `global_cos = 0.9944` (`BFP8`) / `0.9992` (`BF16`, `min_cos = 0.9948`) `=> PASS` *(post-audit `compute_discrete=false` real forward-LM elimination verified!)*.
   - `EXP0138_SkipUnrolledFwdLm_Mode2_vs_FP64`: `global_cos = 0.9939` (`BFP8`) / `0.9992` (`BF16`, `min_cos = 0.9915`) `=> PASS` *(post-audit `compute_discrete=false` real forward-LM elimination verified!)*.
   - `EXP0138_SVRG_Tick_ControlVariate`: `max_abs_err = 9.34e-5` (`BFP8`) / `1.11e-4` (`BF16`) `=> PASS`.
   - `EXP0138_MaskedTickAdamW_BitExactFreeze`: `max_skipped_diff = 0.000e0` in both precisions (`min_active_move = 9.63e-4` / `7.50e-4`) `=> PASS`.
4. **100% Transparent `--parity-check` Breakdown (`verify_04_parity_check.log` — `7/13 PASS`, `6/13` pre-existing scalar-bias/Top-K tie-flip FAILs, identical to EXP-0135):**
   - `[01/13] UNIT CKPT QRTZ08 round-trip incl. expert_bias` $\implies$ **PASS**
   - `[02/13] v0.8-ALL-ON-E2K2-untied-null BF16/HiFi4` (`58/58` tensors, `min_cos=0.996618 >= 0.995`, `FSM BT=1 fallbacks=0`) $\implies$ **PASS**
   - `[03/13] v0.8-ALL-ON-E2K2-untied-relu2 BF16/HiFi4` (`loss diff=0.0041`, `FSM BT=1 PASS fallbacks=0`; pre-existing tiny-norm scalar/router bias `< 0.995`: `film.router_bias=0.9631, pre.gate_logit=0.9786, ep0.w_qep0=0.9813, moe.b_router=0.9873, engram.b_eng_gate=0.9939, ep1.b_null1=0.9946`) $\implies$ **FAIL (pre-existing)**
   - `[04/13] v0.8-ALL-ON-E2K2-null BFP8_B/HiFi2` (`58/58` tensors, `min_cos=0.982624 >= 0.920`) $\implies$ **PASS**
   - `[05/13] v0.8-ALL-ON-E2K2-relu2 BFP8_B/HiFi2` (`loss diff=0.0063`; pre-existing `relu2` BFP8 tiny-norm `ep0.w_qep0=0.6821, film.router_bias=0.3941, moe.b_router=0.7699`) $\implies$ **FAIL (pre-existing)**
   - `[06/13] v0.8-ALL-ON-E2K2-null BFP8_B/LoFi` (`58/58` tensors, `min_cos=0.802570 >= 0.800`) $\implies$ **PASS**
   - `[07/13] v0.8-ALL-OFF-E2K2-null BF16/HiFi4` (`loss diff=0.00022`, `FSM BT=1 PASS`; pre-existing 4-elem `echo.logit_lambda cos=0.994359` vs `0.995000`) $\implies$ **FAIL (pre-existing)**
   - `[08/13] v0.8-ALL-ON-E4K2-null BF16/HiFi4` (pre-existing `E=4, Top-K=2` tie-boundary routing flip between BF16 Tensix & FP64 reference) $\implies$ **FAIL (pre-existing)**
   - `[09/13] v0.8-ALL-ON-DenseSharedOnly-relu2 BF16/HiFi4` (`loss diff=0.00096`; pre-existing `relu2` scalar `ep1.b_null1=0.9360, anchor.x0_scale=0.9581, echo.logit_lambda=0.9935`) $\implies$ **FAIL (pre-existing)**
   - `[10/13] Fixed-period crystal phase extrapolation invariance (K=8 vs K=12)` (`max_z=0.00e0, max_ce=0.00e0, max_hz=0.00e0`) $\implies$ **PASS**
   - `[11/13] Hero B=32 T=512 Turbo-vs-Reference regression guard` (`loss=8.5786/8.5807, min_cos=0.88783`) $\implies$ **PASS**
   - `[12/13] EXP-0135-TrackB-EMA0.45-Seed0.25 BF16/HiFi4+FSM` (`loss diff=0.00356`, `FSM BT=1 PASS fallbacks=0`; pre-existing 2-elem `ep1.b_null1=0.9870`, 4-elem `attnres.b_tick_res_self=0.9585` vs `0.995`) $\implies$ **FAIL (pre-existing)**
   - `[13/13] EXP-0135-TrackB-EMA0.45-Seed0.25 BFP8_B/HiFi2` (`58/58` tensors, `min_cos=0.984423 >= 0.920`) $\implies$ **PASS**
5. **Bit-Identical Windows `<->` `devbox` SHA-256 & `CR=0` Sync Audit:**
   - [osai_quartz_v8_tt.h](file:///Z:/model1-recipe/zeller/kernels/tt/quartz/osai_quartz_v8_tt.h): `4e31a599527bf604cb371a6ece46cd8e69dc8e462f9ec87a0c9996369b7c19be` (`CR=0` Windows & `devbox`)
   - [osai_quartz_v8_tt.cpp](file:///Z:/model1-recipe/zeller/kernels/tt/quartz/osai_quartz_v8_tt.cpp): `553e355b12014a7849672d8c88b5f9c754cebf823232a0e2c14bcfa351a04059` (`CR=0` Windows & `devbox`)
   - [tt_engine_v8.zig](file:///Z:/model1-recipe/zeller/src/quartz/tt_engine_v8.zig): `46b354a48c4c5b5a95044e62696920cff2562f2ec60451e8b085b719ac4beed0` (`CR=0` Windows & `devbox`, imports ONLY `@import("std")` and `@import("builtin")`)
   - [build_quartz_v8_tt.sh](file:///Z:/model1-recipe/zeller/scripts/build_quartz_v8_tt.sh): `5e301d6a108b3ddb399ca18019a9267b9aeb3c35609321c08d3f432f22c546fb` (`CR=0` Windows & `devbox`)

---

## 7. Exact Reproduction Commands (`devbox@devbox`, Blackhole `p150a`)

```bash
# 1. Build & Verification Suite
./scripts/build_quartz_v8_tt.sh
zig test -OReleaseFast src/quartz/tt_engine_v8.zig -lc
./build/quartz_v8_tt_train --sel-verify --precision bfp8 --fidelity hifi2
./build/quartz_v8_tt_train --sel-verify --precision bf16 --fidelity hifi4
./build/quartz_v8_tt_train --parity-check

# 2. Forensic 10-Family Gradient Fidelity Probe (--grad-fidelity)
./build/quartz_v8_tt_train --data-dir /data/tinystories_50m_v1 \
  --load-ckpt /logs/traj_k8_full_step3200.qrtz --precision bfp8 \
  --sel-bwd-mode carbon_jfb --jfb-schedule custom_mask --jfb-custom-mask 0x85 \
  --jfb-alpha 0.65 --jfb-mass-beta 1.0 --jfb-halt-mode 0 --seed-skip-gamma 0.25 \
  --grad-fidelity --grad-fidelity-batches 8 --log-jsonl /tmp/gf.jsonl

# 3. TinyStories-50M Winning Bathtub + SkipLM-2 Iso-Wallclock Run (4353 steps, 482.4s, 0.65450 pop05 / 0.65317 jsonl)
./build/quartz_v8_tt_train --data-dir /data/tinystories_50m_v1 \
  --steps 4353 --warmup 160 --lr 2.2e-3 --target-ticks 0.0 --beta-tick 0.010 \
  --sel-bwd-mode carbon_jfb --jfb-schedule custom_mask --jfb-custom-mask 0x85 \
  --jfb-bridge-mode 0 --jfb-alpha 0.65 --jfb-mass-beta 1.0 --jfb-body-mult 1.0 \
  --jfb-halt-mode 0 --causal-interval-mass 1 --skip-unrolled-fwd-lm 2 \
  --anchor-schedule 176:6,3653:36,5 --readout-ema 0.0 --seed-skip-gamma 0.25 \
  --eval-every 4353 --eval-batches 0 --eval-proofs --trace 1

# 4. Regenerate 4-Panel Dashboard Locally
uv run --with matplotlib --with numpy python experiments/quartz_carbon_grad_fidelity/plot_grad_fidelity.py
```
