# EXP-0134 — Blackhole `p150a` `DualBudget-B` Bug Fix & `D=1024` (`90.23M`) MFU Optimization

![EXP-0134 4-Panel Dashboard](quartz_p150a_d1024_mfu_pareto.png)

> **Hardware:** Exclusive `devbox` Tenstorrent Blackhole `p150a` (`11x10` = `110` Tensix cores, `31.88 GiB` GDDR6, `1350 MHz`, `304.1 TF` peak `BFP8_B/HiFi2` & `BF16/HiFi4`, `608.3 TF` peak `LoFi`, FW `19.18.0`, KMD `2.13.0`). Local RTX 5070, H200 `45.10.16.22`, and Google Colab were untouched.
> **Hygiene & Parity:** `ZERO_LIBPYTHON_VERIFIED` on all 3 binaries (`libosai_quartz_v8_tt.so`, `quartz_v8_tt_train`, `quartz_v8_tt_hal_test`), `zig test` **`8/8 PASS`**, `--sel-verify` **`100% PASS (0 failures)`** in both `BFP8_B/HiFi2` and `BF16/HiFi4` (`moe_load_diff=0`), pure LF (`CR=0`) and bit-identical SHA-256 sync Windows ↔ `devbox` across all 4 owned TT files.
> **Model Sizes:**
> - **Hero (`D=256`):** `8,110,302` (`8.110M`) total / `5,488,862` (`5.489M`) `active_body` / `7,061,726` (`7.062M`) `non_embed` (`train_active_fwd = 29,163,776 FLOP/tok`, `3x = 87,491,328`, `DRAM = 168.4 MiB`).
> - **Mid (`D=512`):** `25,063,414` (`25.063M`) total / `21,393,398` (`21.393M`) `active_body` / `22,966,262` (`22.966M`) `non_embed`.
> - **Large (`D=1024`, engram ON):** `90,230,310` (`90.230M`) total / `84,463,142` (`84.463M`) `active_body` / `86,036,006` (`86.036M`) `non_embed` (`train_active_fwd = 297,914,624 FLOP/tok`, `3x = 893,743,872`, `DRAM = 1,682.6 MiB`).

---

## Executive Summary & Honest Verdicts

| Track / Hypothesis | Verdict | Exact Quantitative Evidence |
| :--- | :--- | :--- |
| **Part 1a: Fix `bwd_sub` MoE load/overflow double-count** | **PASS** | Added `reset_acc==2u` path in `kMoeScan1Src` + `update_step_stats=false` in `run_metal_moe_route_pack` + permanent `--sel-verify` guard. Both `BFP8_B/HiFi2` and `BF16/HiFi4` report **`moe_load_diff=0`** (`ovf=209->209` / `215->215` / `220->220`). Audited all other `run_forward_sel`/`run_backward_sel` helpers — no other unintended state mutation. |
| **Part 1b: Bonus Wave 2b `kWinAttnNullBwdP1` CB fix** | **PASS** | Caught and fixed a real Wave 2b bug in `kWinAttnNullBwdP1ComputeSrc` (`step 4a/4b`): reading un-pushed `cb_dsbf` and missing per-CB `reconfig_data_format_srca(cb_dsbf/cb_dist)` had blown up `ep2.log_decay2` (`94.61 -> 25.33 -> 0.00488`) and caused `DBB` step-2 `g=inf`. Post-fix `--sel-verify`: **`100% PASS (0 failures)`** in both precisions (`global_cos=0.9908` BFP8, `0.9967` BF16). |
| **Part 1c: Sustained `DualBudget-B` (`ΔCE=0.50/0.35`) convergence** | **HONEST NEGATIVE (Algorithmic)** | Even with **both** bugs fixed, `dCE=0.50` (`trace=0/1`, `mode=0/1`, `ce_renorm=0/1`, default or gentle controller, `lr=2.2e-3` or `1.0e-3`) and `dCE=0.35` (`lr=2.2e-3`) still diverge after step `160–200`! Even stable `dCE=0.80` (`lr=2.2e-3`, `val_bpb=1.0761`, `g=0.31`) inflates `set` **`8.1x`** (`0.109 -> 0.886`) and `dyn_PFLOP` **`+25.7%`** (`0.4300 -> 0.5407`). Dropping small-`ΔCE` (settled) tokens from `k=3..7` backward biases gradients toward large state jumps until the recurrent chain explodes. |
| **Part 2a: Crush `D=1024` (`90.23M`) `p150a` MFU bottlenecks** | **PASS (Bandwidth Ceiling Quantified)** | `B=16, HiFi2, trace=1` cut from **`546.3 ms` (`15.12 TF`, `4.97%`)** in EXP-0127 and **`420.6 ms` (`17.29 TF`, `5.69%`)** in EXP-0134 base down to **`304.6 ms` (`24.03 TF`, `7.90%` MFU = `1.79x` faster vs EXP-0127, `1.38x` vs base)**. `B=32, HiFi2` reaches **`524.0 ms` (`31,270 tok/s`, `27.95 TF`, `9.19%` MFU = `1.85x` MFU vs EXP-0127)**. Target `20–35%` MFU is **blocked by Blackhole's `760 FLOP/B` ridge point** (`LoFi` at `2x` FPU peak only cut `15.0 ms` at `B=16` and `25.3 ms` at `B=32`!). |
| **Part 2b: `D=1024` same-precision Dual-Budget showdown** | **PASS** | At `D=1024`, **`S1 k=3 Head`** achieves **`0.895x` (`B=16`, `38.3k tok/s`)** and **`0.837x` (`B=32`, `48.4k tok/s`)** same-precision `bwd/fwd` (`0.770x` FLOPs) — beating `EXP-0133` `D=256`'s `0.875x`. `DualBudget-A` adds only `+0.3%` overhead at init (`521.7 ms` vs `520.0 ms`). `K_max=4` Full-BPTT stays fastest (`284.1 ms`, `57.7k tok/s`). |

---

## Part 1 — `DualBudget-B` (`ΔCE`) Root-Cause Audit & `52.43M`-Token Confirmation

### 1.1 Verification Suite (Final Synced Binary)

- **Unit tests (`zig test src/quartz/tt_engine_v8.zig`):** **`8/8 PASS`** (including `58t` central FD gradient check `max_rel_err=7.20e-8` and `BT=1` Streaming FSM exact parity `max_z=max_hz=max_ce=0.00e0, fallbacks=0`).
- **`--sel-verify` (`BFP8_B/HiFi2`, `0` failures):**
  - `none_repeat`: `global_cos=1.0000000`, `||g||=3.46236/3.46236` (`PASS`)
  - `S1_k=Kmax_vs_dense`: `global_cos=1.0000000`, `||g||=3.46236/3.46236` (`PASS`)
  - `DualBudget_pop0_FWD`: `loss d=2.81e-3`, `ticks d=6.22e-3` (`PASS`)
  - `DualBudget_pop0_BWD`: `global_cos=0.9908399` (`min=0.974452`, `attnres.b_tick_res_self`, `PASS`)
  - `S5_pop0_BWD`: `global_cos=0.9950409` (`min=0.990454`, `film.router_bias`, `PASS`)
  - `S5_pop0.01_smoke`: `||g||=3.54804`, **`moe_load_diff=0`, `ovf=209->209`** (`PASS`)
  - `DualBudget-A_pop0.01_smoke`: `||g||=3.46603`, **`moe_load_diff=0`, `ovf=209->209`** (`PASS`)
  - `DualBudget-B_dCE0.5_smoke`: `||g||=1.76970`, **`moe_load_diff=0`, `ovf=209->209`** (`PASS`)
- **`--sel-verify` (`BF16/HiFi4`, `0` failures):** `DualBudget_pop0_BWD global_cos=0.9966967` (`min=0.966181`), `S5_pop0_BWD global_cos=0.9980871` (`min=0.992805`), **`moe_load_diff=0`** (`ovf=215->215` S5, `220->220` DBA/DBB).

### 1.2 Controlled `300`-Step `DualBudget-B` Stability Sweep (Hero `8.110M`, `B=32, T=512`, `BFP8_B/HiFi2`)

Both fixes (`reset_acc==2u` and `kWinAttnNullBwdP1` `4a/4b`) were active in every row below:

| Run | `dCE` | `lr` | `trace` | Controller | Step-300 `val_bpb` (`ppl`) | `set` (`end`) | `ovf` (`end`) | `g` (`end`) | `avg ms/step` | `dyn_PFLOP` | Status |
| :--- | ---: | ---: | ---: | :--- | :--- | ---: | ---: | :--- | ---: | ---: | :--- |
| **`k8_full_gentle`** | `1.00` | `2.2e-3` | `1` | gentle | **`0.9904`** (`14.94`) | `0.109` | **`0.0474`** | `0.35` | `163.94` | `0.4300` | **Stable** |
| **`dbb_dce80_gentle`** | `0.80` | `2.2e-3` | `0` | gentle | `1.0761` (`18.87`) | **`0.886`** | `0.1565` | `0.31` | `376.29` | `0.5407` | **Stable (`set 8.1x`)** |
| `dbb_dce50_gentle` | `0.50` | `1.0e-3` | `0` | gentle | `1.3134` (`36.08`) | `0.696` | `0.1906` | `0.34` | `286.03` | `0.4301` | Stable @ 300 (diverged @ 400 below) |
| `dbb_dce50_gentle` | `0.50` | `5.0e-4` | `0` | gentle | `1.4885` (`58.19`) | `0.697` | `0.2007` | `0.86` | `287.09` | `0.4301` | Stable @ 300 |
| `dbb_dce50_def` | `0.50` | `2.2e-3` | `0` | default | `2.5745` (`1128.6`) | `0.000` | `0.7230` | `7.0e8` | `250.06` | `0.3679` | **Diverged** |
| `dbb_dce50_renorm` | `0.50` | `2.2e-3` | `0` | gentle, `ce_renorm=1` | `2.7361` (`1754.3`) | `0.000` | `0.6612` | `2.1e7` | `277.26` | `0.3986` | **Diverged** (peak `1.42e11`) |
| `dbb_dce35_gentle` | `0.35` | `2.2e-3` | `0` | gentle | `2.3392` (`593.7`) | `0.401` | `0.8126` | `856.0` | `256.89` | `0.3861` | **Diverged** |
| `dbb_dce50_gentle_t1` | `0.50` | `2.2e-3` | `1` | gentle | `NaN` | `NaN` | `0.8438` | `inf` | `591.69` | `0.3770` | **Diverged** (`bkt_switches=10`) |

Also tested `--delta-ce-mode 1` (`trace=0`, `220` steps, `lr=2.2e-3`): descended to `loss=4.1572` (step `120`), then spiked (`set=0.689`, `g=24.44`, `val_bpb=2.2107` at step `220`).

### 1.3 Full `52.43M`-Token (`3200`-Step) Confirmation: `dbb_dce50_anc4_gentle_lr1e3_1ep`

- **Config:** Hero `8.110M`, `B=32, T=512`, `BFP8_B/HiFi2`, `trace=0`, `--sel-bwd-mode dual_budget --pop-prune-fwd 1 --pop-use-buckets 1 --anchor-full-every 4 --delta-ce-frac 0.50 --delta-ce-mode 0 --target-ticks 0.0 --beta-tick 0.010 --lr 1.0e-3`.
- **Trajectory:** `step 1` `loss=8.4469, g=2.26, set=0.386, ovf=0.0847` → `step 200` **`loss=3.8758, g=0.48, set=0.626, ovf=0.2088`** → `step 400` **`loss=6.0938, g=1067.94, set=1.255, ovf=0.6014`** → `step 1600` `val_bpb=3.6793, g=inf` → `step 3200` **`val_bpb=3.2306 (ppl=6767.87), ticks=5.796, g=4.36e10, ovf=0.4208`**.
- **Efficiency:** `285.79 ms/step`, `57,330 tok/s`, `5.02 TF` (`1.65% MFU`), **`914.5s`** (`1.89x` slower than EXP-0133's `k8_full_gentle_1ep` at `483.5s`, `0.65456 BPB`), `dense_PFLOP=4.5871`, **`dyn_PFLOP=4.5220`**, `b/f_F=2.011x`, `anchors=799`, `bkt_switches=0`.
- **Dynamic compaction (`k3..k7`):** `avg_alive_fwd% = 100.0/99.9/98.4/93.1/83.1`, `avg_bkt_fwd% = 100.0/100.0/99.3/97.0/90.7`, `avg_alive_bwd% = 50.0/50.0/49.5/48.8/44.7`, `avg_bkt_bwd% = 62.5/62.5/62.4/62.0/60.0`, `avg_ovf% = 0.04/0.04/0.45/0.49/1.18`.
- **Why omitted:** `dbb_dce35_anc4_gentle_1ep`, `dbb_dce50_anc4_1ep`, and `isoWC` runs were not executed for `3200` steps because (a) their `300`-step probes already diverged at steps `180–250` (`g=856..7.0e8`), and (b) `dbb_dce50_anc4_gentle_lr1e3_1ep` is already `1.89x` slower than `k8_full_gentle_1ep` (`483.5s`) and does not qualify for `isoWC`.
- **Mechanistic finding:** Even with zero double-counting, filtering backward ticks `k=3..7` to keep only top-`ΔCE` (largest state-change) tokens while omitting settled tokens and skipping `d_zk`/`dz_pop` in `bwd_sub` trains the recurrent ODE/MoE chain to maximize step displacement (`set: 0.109 -> 0.626 -> 0.886 -> 1.255`), triggering activation/gradient explosion.

---

## Part 2 — `D=1024` (`90.230M` / `84.463M` Active) Blackhole `p150a` MFU Optimization

### 2.1 Wave-by-Wave Optimization Summary (`B=16, T=512, HiFi2, trace=1`)

| Wave | Key Changes Kept | `step_ms` | `tok/s` | `TFLOPS` | `MFU%` (`304.1 TF`) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| EXP-0127 baseline | Initial `D=1024` port | `546.3` | `15,001` | `15.12` | `4.97%` |
| EXP-0134 baseline (step 10) | Before kernel waves | `420.6` | `19,476` | `17.29` | `5.69%` |
| W1b | Chunked `kCtrFwdSChunk`/`kCtrBwdSChunk` (`100u/101u`, `d_blk=16`) | `~398` (prof) | — | — | — |
| W2a | `kAccum4F32Bf16`, `auto` MoE matmul cfg, batched `kRope4d`, MoE DB `384 KiB`, `release_trace` on bucket switch, fixed `kOdeHaltFwdS`/`BwdS` (`102u/103u`) FIFO wraparound | `315.7` | `25,946` | `23.19` | `7.62%` |
| W2b | `kWinAttnNull` `n_rel<=5`, `dwe` `wt<=32`, `kEpLandBwdNull` `noc_async_writes_flushed`, double-buf `kEpNullMergeFwd` | `310.2` | `26,408` | `23.60` | `7.76%` |
| W2d | `AdamW` direct FP32 grad read, `dxh_bfp8`, `2x` CB double-buf on `ode/ctr/mem` (reverted direct-tile `gx`: `+4.3 ms` slower) | `307.3` | `26,661` | `23.83` | `7.83%` |
| **W2e Final (+ P1 fix)** | **`kAccum8` (`105u`, 2-tile DST accum, `writes_flushed`), `c2_bfp8`, `HiFi2/math_approx_mode=true` on 12 bare-metal kernels, `kWinAttnNullBwdP1` `4a/4b` fix (reverted `dxe_bfp8`: `+0.6 ms` net)** | **`304.6`** | **`26,891`** | **`24.03`** | **`7.90%`** |

### 2.2 Exact `[PROF]` Before vs After (`B=16, T=512, HiFi2, trace=0`)

| Bucket | Base (`prof_d1024_baseline.log`) | Final W2e (`final_prof_d1024_b16.log`) | Speedup |
| :--- | ---: | ---: | ---: |
| `c1` FWD (MoE gate+up) | `37.0 ms` | **`7.7 ms`** | **`4.81x`** |
| `sw` FWD (SwiGLU+bias) | `4.1 ms` | **`2.9 ms`** | `1.41x` |
| `c2` FWD (MoE down, `BFP8_B`) | `8.7 ms` | **`6.2 ms`** | `1.40x` |
| `ctr` FWD / BWD (`100u/101u`) | `17.9` / `40.6 ms` | **`6.5`** / **`16.4 ms`** | **`2.75x` / `2.48x`** |
| `ode_h` FWD / `halt_ode_sh` BWD (`102u/103u`) | `18.5` / `35.6 ms` | **`12.0`** / **`24.1 ms`** | **`1.54x` / `1.48x`** |
| `dwc1` (`mm` / `ac` / `db`) | `15.4` / `8.2` / `1.9 ms` | **`11.3`** / **`2.5`** / `1.8 ms` | **`3.28x` on `ac`** |
| `dwc2` (`mm` / `ac` / `db`) | `9.8` / `4.1` / `1.3 ms` | **`8.0`** / **`1.3`** / `1.3 ms` | **`3.15x` on `ac`** |
| `dxh` / `dxe` BWD | `8.7` / `15.8 ms` | **`5.3`** / **`10.7 ms`** | `1.64x` / `1.48x` |
| `ep` FWD / BWD | `20.7` / `32.6 ms` | `21.2` / `33.0 ms` | `0.98x` |
| `mem` FWD / BWD | `14.2` / `13.8 ms` | `14.3` / `13.5 ms` | `1.01x` |
| `adamw` (`gnorm` + `update`) | `0.9` / `10.5 ms` | `0.9` / **`9.2 ms`** | `1.14x` on `update` |
| **Total wall (`trace=0`)** | **`439.3 ms`** | **`329.6 ms`** | **`1.33x`** |

### 2.3 Full `D=1024` Scaling Matrix (`30` Steps, `trace=1`) & `100`-Step Descent

| Config | `step 30 (ms)` | `avg 28 (ms)` | `tok/s` (`step 30`) | `TFLOPS` | `MFU%` | `val_bpb` (`step 30`) | `g` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B=8, HiFi2` | `199.1` | `221.83` | `20,569` | `18.38` | `6.04%` (of `304.1`) | `1.7692` | `1.86` |
| `B=16, HiFi2` | `304.6` | `329.84` | `26,891` | `24.03` | `7.90%` (of `304.1`) | `1.7201` | `1.90` |
| **`B=32, HiFi2`** | **`524.0`** | `548.37` | **`31,270`** | **`27.95`** | **`9.19%`** (of `304.1`) | **`1.6593`** | `1.23` |
| `B=8, LoFi` | `200.8` | `219.20` | `20,402` | `18.23` | `3.00%` (of `608.3`) | `1.7707` | `1.64` |
| `B=16, LoFi` | `289.6` | `314.52` | `28,286` | `25.28` | `4.16%` (of `608.3`) | `1.7128` | `1.91` |
| `B=32, LoFi` | `498.7` | `524.83` | `32,851` | `29.36` | `4.83%` (of `608.3`) | `1.6729` | `0.95` |
| `B=48, HiFi2` | — | — | — | — | — | — | `TT_THROW` (`1,575,424 B > 1,572,864 B` L1 in `ttnn::matmul`) |

- **`D=1024` `100`-step TinyStories descent (`B=16, HiFi2, trace=1`):** `loss 8.4438 -> 3.6827`, `val_bpb 1.4605 (step 50) -> 1.2482 (step 100, ppl=30.20)`, `g 5.53 -> 1.04`, `304.4 ms`, `26,911 tok/s`, `24.05 TF`, `7.91% MFU`.
- **Regressions (`B=32, T=512, HiFi2, trace=1, 30 steps`):**
  - `D=512` (`25.063M`): `274.1 ms` (`291.42` avg), `59,772 tok/s`, `15.99 TF`, `5.26% MFU`, `val_bpb=1.9393`.
  - `D=256` Hero (`8.110M`): `167.3 ms` (`173.70` avg), `97,945 tok/s`, `8.57 TF`, `2.82% MFU`, `val_bpb=2.3742` (note: slightly slower than EXP-0133's `152.5 ms` at `step 3200` due to `kWinAttnNullBwdP1` `4a/4b` fix + `kAccum8` extra overhead at tiny `D=256` shapes).

### 2.4 Honest Physics & Roofline Diagnosis (Why `D=1024` Peaks Around `9–10%` MFU Here)

1. **Doubling FPU throughput (`HiFi2 → LoFi`) barely moved step time:** `-15.0 ms` at `B=16` (`-4.9%`) and `-25.3 ms` at `B=32` (`-4.8%`), while `HiFi4 → HiFi2 + approx=true` across 12 bare-metal kernels moved `ode_h`, `halt_ode_sh`, `mem`, and `ctr` by **`0.0 ms`** (`-0.2 ms` on `ctr` bwd).
2. **Fixed overhead intercept:** Fitting `HiFi2` `B=8, 16, 32` gives **`89.4 ms + 13.56 ms/batch`** (weight-bound `DW` + `AdamW` + per-tick dispatch across 8 ticks).
3. **GDDR6 ridge point:** Blackhole `p150a` has `304.1 TF` HiFi2 peak vs `~400 GB/s` practical GDDR6 (`333 GB/s` measured on the `mem` `B=16 → B=32` slope) → **`760 FLOP/B` ridge point**. Full-checkpointed `D=1024` Quartz moves ~`55 GB/step` at `B=16` (`7.32 TF / 55 GB = 133 FLOP/B`), capping the hardware roofline around **`~17.5%` MFU** without activation recomputation / fused SRAM residency.

### 2.5 `D=1024` Same-Precision Dual-Budget Compaction Showdown (`BFP8_B/HiFi2`, `--profile-sel`)

| Batch | Config | `fwd_ms` | `bwd_ms` | `opt_ms` | `tot_ms` | `bwd/fwd` (ms) | `b/f_F` (FLOPs) | `tok/s` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B=16` | `K8 Full` | `104.50` | `193.79` | `9.61` | `307.90` | `1.854x` | `2.000x` | `26,606` |
| `B=16` | `K4 Full` | `57.11` | `102.03` | `9.37` | `168.50` | `1.787x` | `2.000x` | `48,616` |
| `B=16` | **`S1 k=3 Head`** | `104.54` | **`93.59`** | `15.66` | **`213.80`** | **`0.895x`** | **`0.770x`** | **`38,317`** |
| `B=16` | `DualBudget-A anc4` | `104.83` | `190.70` | `9.29` | `304.83` | `1.819x` | `2.000x` | `26,874` |
| `B=16` | `DualBudget-A anc8` | `104.73` | `194.76` | `10.69` | `310.17` | `1.860x` | `2.000x` | `26,411` |
| `B=16` | `DualBudget-B dCE50` | `104.67` | `379.85` | `11.29` | `495.81` | `3.629x` | `2.000x` | `16,523` |
| `B=32` | `K8 Full` | `178.98` | `331.60` | `9.46` | `520.04` | `1.853x` | `2.000x` | `31,505` |
| `B=32` | `K4 Full` | `99.13` | `175.64` | `9.33` | `284.10` | `1.772x` | `2.000x` | `57,669` |
| `B=32` | **`S1 k=3 Head`** | `178.98` | **`149.83`** | `9.46` | **`338.27`** | **`0.837x`** | **`0.770x`** | **`48,435`** |
| `B=32` | `DualBudget-A anc4` | `179.26` | `330.58` | `11.89` | `521.73` | `1.844x` | `2.000x` | `31,403` |
| `B=32` | `DualBudget-A anc8` | `179.57` | `330.68` | `12.23` | `522.47` | `1.841x` | `2.000x` | `31,358` |
| `B=32` | `DualBudget-B dCE50` | `179.34` | `624.20` | `12.57` | `816.11` | `3.481x` | `2.000x` | `20,076` |

---

## Synced File Manifest (Bit-Identical SHA-256, `CR=0`, Windows ↔ `devbox`)

| File | Bytes | SHA-256 |
| :--- | ---: | :--- |
| [osai_quartz_v8_tt.h](file:///Z:/model1-recipe/zeller/kernels/tt/quartz/osai_quartz_v8_tt.h) | `21,094` | `43b61166eefa139af4dad47654435ab5b6940bbc780beb09cc6950d9cff3353f` |
| [osai_quartz_v8_tt.cpp](file:///Z:/model1-recipe/zeller/kernels/tt/quartz/osai_quartz_v8_tt.cpp) | `1,818,117` | `3445485082efc352e284388aac83c32b809ecec23ed4d490fd71b08c61b01dab` |
| [tt_engine_v8.zig](file:///Z:/model1-recipe/zeller/src/quartz/tt_engine_v8.zig) | `342,232` | `f570ef1c27bf2fd85253af72cc867555884002a1d61a83f7b8dec42a5352679f` |
| [build_quartz_v8_tt.sh](file:///Z:/model1-recipe/zeller/scripts/build_quartz_v8_tt.sh) | `84,183` | `4a549f00c95a6e745144434c60ed1f0992a5ba1395eae50778137dc408d18c39` |

Report artifacts: [results.json](file:///Z:/model1-recipe/experiments/quartz_p150a_d1024_mfu/results.json), [plot_d1024_mfu.py](file:///Z:/model1-recipe/experiments/quartz_p150a_d1024_mfu/plot_d1024_mfu.py), [quartz_p150a_d1024_mfu_pareto.png](file:///Z:/model1-recipe/experiments/quartz_p150a_d1024_mfu/quartz_p150a_d1024_mfu_pareto.png).
