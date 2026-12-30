# EXP-0133 — Project Quartz v0.8 Dual-Budget Selective Compute on Tenstorrent Blackhole `p150a`

![EXP-0133 4-Panel Dashboard](quartz_p150a_dual_budget_pareto.png)

> **Status: Complete (ReiShI ID: `664e5b0b-e5be-4fcb-aee3-b16addbc5061`)** on exclusive `devbox` Tenstorrent Blackhole `p150a` (`11x10` = `110` Tensix cores, `31.9 GiB` GDDR6, `1350 MHz`, `304.1 TF` peak `BFP8_B/HiFi2` & `BF16/HiFi4`, FW `19.18.0`, KMD `2.13.0`).
> **Strict Same-Precision Protocol:** Every `bwd_ms / fwd_ms` and `bwd_flops / fwd_flops` ratio uses **identical precision on forward AND backward** (`BFP8_B/HiFi2` and `BF16/HiFi4`). `ZERO_LIBPYTHON_VERIFIED` across `libosai_quartz_v8_tt.so`, `quartz_v8_tt_train`, and `quartz_v8_tt_hal_test`. Pure LF (`CR=0`) on all 4 owned TT files, bit-identically SHA-256 synced Windows ↔ `devbox`.
> **Model Size Disclosure:** Default `tt_engine_v8.zig` Hero Quartz v0.8 has **`8,110,302` (`8.110M`) total / `5,488,862` (`5.489M`) `active_body` / `7,061,726` (`7.062M`) `non_embed`** parameters (`train_active_fwd = 29,163,776` FLOP/tok, `3x = 87,491,328`, `DRAM = 168.4 MiB BFP8_B / 174.39 MiB BF16`, `B=32, T=512, K=8, k_bind=1, k_bind2=3, halt_k0=2, E=16, top_k=2, d_exp=320, d_sh=128, H_ep=4, W=64, C=8, m_ep=12, V=4096, D=256`). This differs from the CUDA v0.7 EXP-0131 Hero (`6.613M`) and the Standard 6L Transformer reference (`6.622M`, `0.6694 BPB @ 14.29 MFLOP/tok`); raw comparisons are annotated accordingly.
> **Corpus:** `/home/devbox/quartz_data/tinystories_50m_v1/` (`52,428,800` train tokens, `1,048,576` val file tokens, `1,048,575` active held-out tokens, `val_bytes_per_token = 3.938723564147949`).

---

## Executive Summary & Honest Verdicts

EXP-0133 ported EXP-0131 same-precision selective backprop (`trunc_bridge`, `pop_mask`, Memory-First Tape/Echo/Engram/PRE bridge) onto Tenstorrent Blackhole `p150a` Quartz v0.8 and implemented **tile-aligned Dual-Budget Forward + Backward Compaction** (`--sel-bwd-mode dual_budget`, `--pop-prune-fwd 1`, `--anchor-full-every N`, `--delta-ce-frac f`) targeting the three EXP-0131 peer-review findings.

| Hypothesis / Gate | Verdict | Exact Quantitative Evidence |
| :--- | :--- | :--- |
| **1. Sub-1.00× same-precision `bwd/fwd` (`S1 k=3 Head`)** | **PASS** | **`0.875×`** ms (`0.632×` FLOPs, `105.14 ms / 155.8k tok/s`) on `BFP8_B/HiFi2` init (`0.869×` trained) and **`0.551×`** ms (`0.632×` FLOPs, `396.73 ms`) on `BF16/HiFi4` init. Iso-WC (`473.3s`, `1.38ep`): **`0.66062 BPB`** @ `3.000` ticks (`9.22 MFLOP/tok`), beating both `k8_full_1ep` (`0.66212`) and Std 6L Transformer (`0.6694`). |
| **2. `DualBudget-A` beats `K_max=8` Full-BPTT** | **PASS** | `dba_anc8_1ep` (`147.67 ms / 110,950 tok/s`, **`472.5s`**) beats `k8_full_1ep` (`152.51 ms / 107,428 tok/s`, `488.0s`) by **`-15.5s`**, cuts dynamic FLOPs **`-26.9%`** (`3.3508` vs `4.5871 PFLOP`; `alive_fwd% k4..7 = 37.2%..35.3%`, `bkt_fwd% = 50.9%..50.6%`), and matches BPB (`0.66290` vs `0.66212`, `+0.78 mBPB`). |
| **3. `DualBudget-A` (`K_max=8`) beats Steelman `K_max=4` Full-BPTT at Iso-WC (`~488s`)** | **NO (Honest Negative)** | **`k4_full_isoWC`** (`494.6s`, `1.82ep`, `85.06 ms / 192,622 tok/s`) reaches **`0.63319 BPB`**, decisively beating `dba_anc8_1ep` (`0.66290`), `s1_k5_head_isoWC` (`0.65314`), `s1_k3_head_isoWC` (`0.66062`), and `k5_full_isoWC` (`0.63960`). On `p150a` at `B=32, T=512, D=256` (`~3%` MFU), compacted post-tape ticks (`k=4..7`) remain host-dispatch / full-`T` KV-read bound (`ep_compact_fwd` reads full context for surviving queries), so eliminating `k=4..7` entirely (`k4_none`: `30.12 ms` fwd, `83.93 ms` total) still wins wallclock by `1.74×`. |
| **4. Adaptive Thinking Depth `Q4 - Q1 >= +0.55` ticks** | **NEAR-MISS (`+0.507`), Finding 2 Replicated** | Default `trace=1` halting controller (`--target-ticks 5.05 --beta-tick 0.015`) overshot `ctrl_beta_tick` `10×` (`0.015 -> 0.1536`), pinning `k8_full_1ep` to `4.03` ticks (`Q4-Q1 = -0.230`). Switching to a gentle linear ramp (`--target-ticks 0.0 --beta-tick 0.010`) restored **`Q4-Q1 = +0.507` ticks** (`Q1=7.240 -> Q4=7.746`, **`0.65456 BPB`**, `ORACLE=0.53371`) — `0.043` ticks short of `+0.55` because `mean_ticks=7.569` compressed against the `K=8` ceiling. Under the exact same linear ramp, **`s5_k5_pop1e2_gentle_1ep` STILL collapsed** to **`Q4-Q1 = +0.069`** (`3.928 -> 3.997`, `0.66305 BPB`, **`+8.49 mBPB`** worse), cleanly replicating EXP-0131 Finding 2 on Blackhole `p150a`. |
| **5. `DualBudget-B` (`delta_ce_frac=0.50`) sustained `3200`-step stability** | **FAIL (Honest Negative)** | Passes `--sel-verify` (`BFP8` & `BF16`, `0` failures) and gained **`-68.38 ms`** `bwd_ms` from `patch_dbb_skip_recompute` (`179.16 -> 110.78 ms` trained). However, **all 4 long-run `dCE=0.50` attempts diverged** (`NaN` or `g=1.63e16` / `4.91e10`, `ovf=0.65..1.11`). Root cause disclosed below (`bwd_sub` `step_load_u32/step_ovf_u32` double-count at lines `15206` & `26790` + aggressive 50% gradient filtering across `k=3..7`). |
| **6. Table F Zero-Skew Streaming FSM (`BT=1` vs batched)** | **15/15 PASS (`0` fallbacks)** | Every single clean confirmed checkpoint passed `BF16-vs-FSM exact` (`abs_diff = 3.86e-3 .. 1.50e-2`, `fallbacks = 0`). |

---

## Same-Precision Timing Matrix (`B=32, T=512`, `trace=0` Burst Profiler)

### Init State (`timing_matrix_final.jsonl` + post-patch `DBB` from `timing_postpatch_dbb.jsonl`)

Every row compares **identical forward and backward precision**. Note: `DBB` init rows show post-patch numbers from `timing_postpatch_dbb.jsonl` (pre-patch `dbb_dce50_anc4` / `dbb_dce35_anc4` were `207.50 / 171.29 ms` bwd on BFP8 and `396.79 / 359.72 ms` bwd on BF16).

| Config | Prec (f/b) | `fwd_ms` | `bwd_ms` | `opt_ms` | `total_ms` | `bwd/fwd` (ms) | `fwd_MF` | `bwd_MF` | `b/f_F` (FLOPs) | `tok/s` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `k8_none` (Full BPTT) | `BFP8_B/HiFi2` | `54.90` | `97.18` | `4.12` | `156.20` | `1.770×` | `29.16` | `58.33` | `2.000×` | `104,894` |
| `k5_none` (Full BPTT) | `BFP8_B/HiFi2` | `36.25` | `62.21` | `5.23` | `103.69` | `1.716×` | `17.20` | `34.39` | `2.000×` | `158,008` |
| `k4_none` (Full BPTT) | `BFP8_B/HiFi2` | `30.12` | `51.08` | `2.73` | `83.93` | `1.696×` | `13.21` | `26.41` | `2.000×` | `195,210` |
| **`s1_k3_head`** (`{0,1,2}`) | `BFP8_B/HiFi2` | `54.92` | `48.05` | `2.17` | `105.14` | **`0.875×`** | `29.16` | `18.43` | **`0.632×`** | **`155,837`** |
| `s1_k4_head` (`{0..3}`) | `BFP8_B/HiFi2` | `54.93` | `59.46` | `4.03` | `118.42` | `1.083×` | `29.16` | `26.41` | **`0.906×`** | `138,354` |
| `s1_k5_head` (`{0..4}`) | `BFP8_B/HiFi2` | `54.92` | `67.50` | `3.58` | `126.00` | `1.229×` | `29.16` | `34.39` | `1.179×` | `130,032` |
| `s5_k5_pop1e2` | `BFP8_B/HiFi2` | `54.93` | `67.08` | `2.07` | `124.07` | `1.221×` | `29.16` | `34.39` | `1.179×` | `132,054` |
| `dba_anc4` (100% alive init) | `BFP8_B/HiFi2` | `55.22` | `97.75` | `5.48` | `158.45` | `1.770×` | `29.16` | `58.33` | `2.000×` | `103,399` |
| `dba_anc8` (100% alive init) | `BFP8_B/HiFi2` | `55.27` | `97.53` | `8.15` | `160.95` | `1.765×` | `29.16` | `58.33` | `2.000×` | `101,795` |
| `dbb_dce50_anc4` (post-patch) | `BFP8_B/HiFi2` | `55.26` | `207.36` | `3.59` | `266.21` | `3.752×` | `29.16` | `51.35` | `2.001×` | `61,544` |
| `dbb_dce35_anc4` (post-patch) | `BFP8_B/HiFi2` | `55.24` | `171.60` | `3.28` | `230.12` | `3.106×` | `29.16` | `46.11` | `1.761×` | `71,197` |
| `k8_none` (Full BPTT) | `BF16/HiFi4` | `251.00` | `379.14` | `7.42` | `637.56` | `1.511×` | `29.16` | `58.33` | `2.000×` | `25,698` |
| `k5_none` (Full BPTT) | `BF16/HiFi4` | `147.02` | `228.41` | `9.65` | `385.08` | `1.554×` | `17.20` | `34.39` | `2.000×` | `42,547` |
| `k4_none` (Full BPTT) | `BF16/HiFi4` | `113.28` | `172.87` | `2.02` | `288.16` | `1.526×` | `13.21` | `26.41` | `2.000×` | `56,857` |
| **`s1_k3_head`** (`{0,1,2}`) | `BF16/HiFi4` | `251.12` | `138.32` | `7.29` | `396.73` | **`0.551×`** | `29.16` | `18.43` | **`0.632×`** | **`41,297`** |
| **`s1_k4_head`** (`{0..3}`) | `BF16/HiFi4` | `251.03` | `187.72` | `7.53` | `446.27` | **`0.748×`** | `29.16` | `26.41` | **`0.906×`** | `36,713` |
| **`s1_k5_head`** (`{0..4}`) | `BF16/HiFi4` | `251.07` | `233.45` | `5.24` | `489.76` | **`0.930×`** | `29.16` | `34.39` | `1.179×` | `33,453` |
| **`s5_k5_pop1e2`** | `BF16/HiFi4` | `251.24` | `229.48` | `1.77` | `482.49` | **`0.913×`** | `29.16` | `34.39` | `1.179×` | `33,957` |
| `dba_anc4` (100% alive init) | `BF16/HiFi4` | `251.44` | `379.89` | `3.05` | `634.37` | `1.511×` | `29.16` | `58.33` | `2.000×` | `25,827` |
| `dba_anc8` (100% alive init) | `BF16/HiFi4` | `251.44` | `382.36` | `7.53` | `641.33` | `1.521×` | `29.16` | `58.33` | `2.000×` | `25,547` |
| `dbb_dce50_anc4` (post-patch) | `BF16/HiFi4` | `251.37` | `395.09` | `5.24` | `651.69` | `1.572×` | `29.16` | `51.68` | `2.001×` | `25,141` |
| `dbb_dce35_anc4` (post-patch) | `BF16/HiFi4` | `251.30` | `355.24` | `2.90` | `609.44` | `1.414×` | `29.16` | `46.69` | `1.773×` | `26,884` |

### Trained Checkpoint (`k8_full_1ep.qrtz`, `BFP8_B/HiFi2`) — Pre- vs Post-`patch_dbb_skip_recompute`

| Config | State | `fwd_ms` | `bwd_ms` | `opt_ms` | `total_ms` | `bwd/fwd` (ms) | `b/f_F` (FLOPs) | `tok/s` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `k8_none` | post-patch | `54.88` | `93.98` | `2.33` | `151.19` | `1.713×` | `2.000×` | `108,369` |
| `s1_k3_head` | pre-patch | `55.00` | `47.78` | `2.49` | `105.28` | **`0.869×`** | **`0.632×`** | `155,630` |
| `s1_k5_head` | pre-patch | `54.88` | `66.66` | `3.96` | `125.51` | `1.215×` | `1.179×` | `130,542` |
| `s5_k5_pop1e2` | pre-patch | `55.09` | `71.32` | `3.05` | `129.46` | `1.295×` | `0.974×` | `126,554` |
| `dba_anc4` | post-patch | `54.98` | `90.94` | `3.66` | `149.58` | `1.654×` | `2.001×` | `109,535` |
| **`dba_anc8`** | post-patch | `55.00` | `88.07` | `2.09` | **`145.16`** | `1.601×` | `2.001×` | **`112,868`** |
| `dbb_dce50_anc4` | pre-patch | `55.34` | `179.16` | `4.66` | `239.16` | `3.238×` | `2.161×` | `68,506` |
| **`dbb_dce50_anc4`** | **post-patch** | `54.95` | **`110.78`** (`-68.38 ms`) | `2.09` | **`167.82`** | `2.016×` | `2.001×` | `97,630` |
| `dbb_dce35_anc4` | pre-patch | `54.95` | `150.98` | `2.15` | `208.08` | `2.747×` | `2.081×` | `78,740` |
| **`dbb_dce35_anc4`** | **post-patch** | `54.95` | **`108.40`** (`-42.58 ms`) | `7.00` | **`170.34`** | `1.973×` | `1.921×` | `96,182` |

*Note on `patch_dbb_skip_recompute`:* In `run_backward_sel`, reusing `st.*` directly when `fwd_was_comp && (!use_delta_ce || st.M_fwd <= dce_bkt_cap_chk)` eliminated redundant `bwd_sub` forward recomputation on already-compacted ticks (`re=178.17 ms` in init `sb_phase_prof_dbb_v2.log`), cutting trained `bwd_ms` by **`-68.38 ms`** (`dbb_dce50_anc4`) and **`-42.58 ms`** (`dbb_dce35_anc4`).

---

## Full `52.43M`-Token & Iso-Wallclock (`~488s`) Matrix (`BFP8_B/HiFi2`, `trace=1`, `1,048,575` Held-Out Val Tokens)

All `dyn_PFLOP` and `dense_PFLOP` values below were independently cross-checked (`reported == tot_mflop_tok * 1e6 * (steps * 32 * 512) / 1e15`, zero unit bugs).

### Default Controller (`--target-ticks 5.05 --beta-tick 0.015`, `lr=2.2e-3`, WSD) — 12 Clean Runs

| Run | Steps (`ep`) | `ms/step` | `tok/s` | `WC (s)` | `dyn_PFLOP` (`dense`) | `val_bpb` (`ppl`) | `ORACLE` | `tk` (`MF/tok`) | `Q1 → Q4` (`Q4-Q1`) | `Table F` (`abs_diff`, `mis`, `fb`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| Std 6L Transformer (`6.622M`) | `52.43M (1.00)` | — | — | — | — | `0.6694` | — | `14.29` | — | — |
| `k8_full_1ep` | `3200 (1.00)` | `152.51` | `107,428` | `488.0` | `4.5871` (`4.5871`) | `0.66212` (`6.0964`) | `0.56078` | `4.030` (`11.17`) | `4.223 → 3.993` (`-0.230`) | PASS (`8.98e-3`, `4`, `0`) |
| `k4_full_1ep` | `3200 (1.00)` | `85.92` | `190,686` | `274.9` | `2.0771` (`2.0771`) | `0.66401` (`6.1276`) | `0.61300` | `3.973` (`11.06`) | `3.926 → 3.999` (`+0.074`) | PASS (`3.86e-3`, `2`, `0`) |
| **`k4_full_isoWC`** | `5815 (1.82)` | **`85.06`** | **`192,622`** | `494.6` | `3.7744` (`3.7744`) | **`0.63319`** (`5.6333`) | `0.58245` | `3.988` (`11.09`) | `3.972 → 3.999` (`+0.027`) | PASS (`1.01e-2`, `1`, `0`) |
| `k5_full_1ep` | `3200 (1.00)` | `102.55` | `159,772` | `328.1` | `2.7046` (`2.7046`) | `0.65790` (`6.0267`) | `0.58145` | `4.916` (`12.84`) | `4.859 → 4.977` (`+0.118`) | PASS (`5.94e-3`, `7`, `0`) |
| **`k5_full_isoWC`** | `4705 (1.47)` | `102.58` | `159,726` | `482.6` | `3.9766` (`3.9766`) | **`0.63960`** (`5.7328`) | `0.55911` | `4.870` (`12.76`) | `4.714 → 4.962` (`+0.248`) | PASS (`6.87e-3`, `8`, `0`) |
| `s1_k3_head_1ep` | `3200 (1.00)` | `106.95` | `153,199` | `342.2` | `2.4954` (`4.5871`) | `0.67623` (`6.3357`) | `0.61654` | `3.000` (`9.22`) | `3.000 → 3.000` (`0.000`) | PASS (`4.99e-3`, `0`, `0`) |
| `s1_k3_head_isoWC` | `4427 (1.38)` | `106.91` | `153,246` | `473.3` | `3.4522` (`6.3459`) | `0.66062` (`6.0715`) | `0.59557` | `3.000` (`9.22`) | `3.000 → 3.000` (`0.000`) | PASS (`1.50e-2`, `0`, `0`) |
| `s1_k5_head_1ep` | `3200 (1.00)` | `125.80` | `130,238` | `402.6` | `3.3321` (`4.5871`) | `0.66302` (`6.1111`) | `0.54838` | `4.041` (`11.19`) | `4.185 → 3.998` (`-0.187`) | PASS (`1.10e-2`, `1`, `0`) |
| `s1_k5_head_isoWC` | `3745 (1.17)` | `124.83` | `131,254` | `467.5` | `3.8996` (`5.3683`) | `0.65314` (`5.9489`) | `0.53726` | `4.047` (`11.20`) | `4.214 → 3.997` (`-0.217`) | PASS (`1.17e-2`, `3`, `0`) |
| `s5_k5_pop1e2_1ep` | `3200 (1.00)` | `156.94` | `104,395` | `502.2` | `3.1092` (`4.5871`) | `0.66245` (`6.1019`) | `0.54901` | `4.013` (`11.13`) | `4.080 → 3.998` (`-0.082`) | PASS (`6.11e-3`, `0`, `0`) |
| `dba_anc4_1ep` | `3200 (1.00)` | `147.68` | `110,945` | `472.6` | `3.5279` (`4.5871`) | `0.66331` (`6.1159`) | `0.56674` | `4.013` (`11.13`) | `4.170 → 3.991` (`-0.179`) | PASS (`6.83e-3`, `4`, `0`) |
| `dba_anc8_1ep` | `3200 (1.00)` | **`147.67`** | **`110,950`** | **`472.5`** | **`3.3508`** (`4.5871`) | `0.66290` (`6.1092`) | `0.57093` | `4.015` (`11.14`) | `4.152 → 3.991` (`-0.161`) | PASS (`4.39e-3`, `2`, `0`) |

### Gentle Linear Ramp Controller (`--target-ticks 0.0 --beta-tick 0.010`, `lr=2.2e-3`, WSD) — 3 Clean Runs

| Run | Steps (`ep`) | `ms/step` | `tok/s` | `WC (s)` | `dyn_PFLOP` | `val_bpb` (`ppl`) | `ORACLE` | `tk` (`MF/tok`) | `Q1 → Q4` (`Q4-Q1`) | `Table F` (`abs_diff`, `mis`, `fb`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **`k8_full_gentle_1ep`** | `3200 (1.00)` | `151.10` | `108,430` | `483.5` | `4.5871` | **`0.65456`** (`5.9715`) | **`0.53371`** | `7.569` (`17.86`) | **`7.240 → 7.746` (`+0.507`)** | PASS (`1.43e-2`, `25`, `0`) |
| `s5_k5_pop1e2_gentle_1ep` | `3200 (1.00)` | `138.47` | `118,322` | `443.1` | `3.1301` | `0.66305` (`6.1117`) | `0.55004` | `3.973` (`11.06`) | `3.928 → 3.997` (`+0.069`) | PASS (`4.65e-3`, `0`, `0`) |
| **`dba_anc4_gentle_1ep`** | `3200 (1.00)` | `153.18` | `106,961` | `490.2` | `4.5871` | **`0.65456`** (`5.9715`) | **`0.53371`** | `7.569` (`17.86`) | **`7.240 → 7.746` (`+0.507`)** | PASS (`1.43e-2`, `25`, `0`) |

*Why `dba_anc4_gentle_1ep` matched `k8_full_gentle_1ep` bit-for-bit:* average alive tokens stayed `>= 95.3%` through `k=7` (`k3=99.5%`, `k4=98.4%`, `k5=97.0%`, `k6=96.0%`, `k7=95.3%`), keeping all post-tape ticks in the `100%` tile bucket (`bucket_switches = 0`).

### Dynamic Compaction Telemetry (`k=3..7`) & Marginal `ΔCE` (`Q1` vs `Q4`)

| Run | `anc` | `sw` | `avg_alive_fwd%` (`k3..k7`) | `avg_bkt_fwd%` (`k3..k7`) | `avg_bkt_bwd%` (`k3..k7`) | `avg_ovf%` (`k3..k7`) | `b/f_F` |
| :--- | ---: | ---: | :--- | :--- | :--- | :--- | ---: |
| `s1_k3_head_1ep` | `0` | `0` | `100 / 100 / 100 / 100 / 100` | `100 / 100 / 100 / 100 / 100` | `0 / 0 / 0 / 0 / 0` | `0` | `0.632×` |
| `s1_k5_head_1ep` | `0` | `0` | `100 / 100 / 100 / 100 / 100` | `100 / 100 / 100 / 100 / 100` | `100 / 100 / 0 / 0 / 0` | `0` | `1.179×` |
| `s5_k5_pop1e2_1ep` | `0` | `21` | `100 / 100 / 100 / 100 / 100` | `100 / 100 / 100 / 100 / 100` | `100 / 27.3 / 0 / 0 / 0` | `0/0.04/0/0/0` | `1.033×` |
| `s5_k5_pop1e2_gentle_1ep` | `0` | `32` | `100 / 100 / 100 / 100 / 100` | `100 / 100 / 100 / 100 / 100` | `100 / 29.9 / 0 / 0 / 0` | `0/0.06/0/0/0` | `1.047×` |
| `dba_anc4_1ep` | `799` | `3` | `96.8 / 36.9 / 35.2 / 35.1 / 35.1` | `100 / 58.0 / 57.7 / 57.7 / 57.7` | `100 / 58.0 / 57.7 / 57.7 / 57.7` | `0` | `2.000×` |
| `dba_anc8_1ep` | `399` | `3` | `96.8 / 37.2 / 35.4 / 35.3 / 35.3` | `100 / 50.9 / 50.7 / 50.6 / 50.6` | `100 / 50.9 / 50.7 / 50.6 / 50.6` | `0` | `2.001×` |
| `dba_anc4_gentle_1ep` | `799` | `0` | `99.5 / 98.4 / 97.0 / 96.0 / 95.3` | `100 / 100 / 100 / 100 / 100` | `100 / 100 / 100 / 100 / 100` | `0` | `2.000×` |
| `dbb_dce50_anc4_1ep` *(NaN)* | `799` | `31` | `99.1 / 93.8 / 90.5 / 88.7 / 87.1` | `99.5 / 96.5 / 94.2 / 92.9 / 91.7` | `62.4 / 61.6 / 60.7 / 60.3 / 59.5` | `0.44/0.94/0.54/0.60/0.58` | `2.006×` |
| `dbb_dce50_anc0_1ep` *(NaN)* | `0` | `37` | `95.6 / 93.0 / 75.2 / 69.5 / 68.4` | `98.6 / 96.9 / 79.8 / 74.6 / 73.4` | `50.0 / 50.0 / 44.9 / 41.4 / 41.2` | `0.10/0.15/0.41/0.44/0.44` | `2.057×` |

**Per-Tick Marginal `ΔCE = CE_{k-1} - CE_k` (`Q1` Frequent vs `Q4` Rare):**
- **`k8_full_gentle_1ep` (`0.65456 BPB`, `Q4-Q1 = +0.507`):** `k3(Q1=+1.218, Q4=+1.320)`, **`k4(Q1=-0.017, Q4=+0.549)`**, **`k5(Q1=+0.024, Q4=+0.511)`**, **`k6(Q1=+0.115, Q4=+0.171)`**, `k7(Q1=+0.164, Q4=-0.066)`. Rare tokens (`Q4`) extract **`+1.06 nats`** of additional improvement across ticks `4` and `5` plus `+0.17 nats` at tick `6` — explaining why `s5_k5_pop1e2_gentle_1ep` (`k5..7` truncated: `k4 Q4=-0.045, k5 Q4=-0.240, k6 Q4=-0.286`) forfeits `+8.49 mBPB` and collapses to `Q4-Q1 = +0.069`!
- **`k8_full_1ep` (`0.66212 BPB`, `Q4-Q1 = -0.230`):** `k3(Q1=+0.782, Q4=+1.620)`, `k4(Q1=-0.035, Q4=-0.006)`, `k5(Q1=-0.096, Q4=-0.199)`, `k6(Q1=-0.029, Q4=-0.342)`, `k7(Q1=+0.177, Q4=+0.548)`.
- **`s5_k5_pop1e2_1ep` vs `s1_k5_head_1ep` isolation control:** Adding `pop_mask` (`ε=1e-2`) at `k=5` improved `1.00ep` BPB slightly (`0.66302 -> 0.66245`, `-0.57 mBPB`) and cut `dyn_PFLOP` (`3.3321 -> 3.1092`, `k4 bkt_bwd=27.3%`), **but** bucket switching (`sw=21`) cost `31.1 ms/step` overhead (`156.94` vs `125.80 ms/step`) under `trace=1` (`135.3 ms` on final step vs `120.7 ms` for `s1_k5_head_1ep`).

---

## Honest Negative Findings: `DualBudget-B` (`delta_ce_frac=0.50`) Divergence & Accounting Quirk

All 3 long-run `DBB` `dCE=0.50` attempts failed to converge stably over `3200` steps (plus `dbb_dce50_anc4_isoWC` aborted at step `1` after `anc4_1ep` hit `NaN`):

| Failed / Aborted Run | Config | Observed Outcome |
| :--- | :--- | :--- |
| `dbb_dce50_anc4_1ep` | `anc=4, lr=2.2e-3, mode=0` | `loss=nan, g=inf, ovf=1.1074` by step `800`; `259.99 ms/step`, `dyn_PFLOP=4.4379` (`sw=31`). |
| `dbb_dce50_anc0_1ep` | `anc=0, lr=2.2e-3, mode=0` | `loss=7.4779, g=inf, ovf=0.7225` at step `800`; `loss=nan, ovf=1.1074` by step `1600`. |
| `dbb_dce50_anc4_lr1e3_1ep` | `anc=4, lr=1.0e-3, mode=0` | `loss=9.3381, g=inf, ovf=0.6468` at step `800`; `loss=8.1213, g=1.63e16, ovf=0.8206` at step `2400` (stopped). |
| `dbb_dce50_anc4_isoWC` | `anc=4, lr=2.2e-3, mode=0` | Stopped at step `1/2515` (`loss=8.4453`). |

**Source-verified bug disclosed:** Inside `osai_quartz_v8_tt.cpp`, `run_metal_moe_route_pack` (called at line `26790` inside `run_backward_sel` when `bwd_sub == true`) unconditionally passes `ctx->step_load_u32` and `ctx->step_ovf_u32` into `kMoeScan1Src` (line `15206`), even though the caller passes `ctx->tmp_load_u32` / `ctx->tmp_ovf_u32` and `reset_step_acc = false`. This **double-counts MoE load/overflow** on `bwd_sub` ticks (`k=3..7`), inflating `ovf` to `0.65..1.11` and skewing `expert_bias` updates. Combined with filtering out 50% of ticks by `ΔCE` across sustained deep chains (`tk ≈ 7.9`), gradients exploded even with `--delta-ce-mode 1` or `--trace 0` (`g=3.47e6` at step 300, `4.91e10` at step 500 in diagnostic probes). Fixing `kMoeScan1Src` to take a skip-stats flag and testing gentler `dCE` fractions (`0.85–0.90`) is clean follow-up work.

---

## Comparison with EXP-0131 (CUDA v0.7 `6.613M` RTX 5070)

| Metric | EXP-0131 CUDA v0.7 (`6.613M`, `FP8/FP8`) | EXP-0133 Blackhole `p150a` v0.8 (`8.110M`, `BFP8_B/HiFi2`) |
| :--- | :--- | :--- |
| `K=8` Full-BPTT `1.00ep` | `0.6679` BPB (`Q1=4.80 → Q4=5.35`, `+0.55`) | `0.66212` BPB (default ctrl, `-0.230`) / **`0.65456` BPB** (gentle, **`+0.507`**) |
| `S1 k=3 Head` same-prec `bwd/fwd` | `0.857×` FP8 / `0.548×` BF16 | **`0.875×` BFP8_B / `0.551×` BF16** |
| `S5 k=5 Head+Pop` `1.00ep` | `0.6678` BPB (`Q1=4.93 → Q4=4.89`, **`-0.04`**) | `0.66245` BPB (`-0.082`) / `0.66305` BPB gentle (`+0.069`) |
| `K_max=4` Full-BPTT Iso-WC | **`0.6339` BPB** (`2.01ep`) | **`0.63319` BPB** (`1.82ep`, `494.6s`) |
| `S1 k=3 Head` Iso-WC | `0.6468` BPB (`1.77ep`) | `0.66062` BPB (`1.38ep`, `473.3s`) |

The core scaling law matches across both accelerators: **same-precision `<1.00×` selective backprop reproduces identically (`0.875×/0.551×` on `p150a` vs `0.857×/0.548×` on RTX 5070)**, **Finding 2 (`S5 k=5` depth collapse) replicates cleanly**, and **Steelman `K_max=4` Full-BPTT remains unbeaten at Iso-WC on small `~6-8M` TinyStories** when post-tape compaction still pays full-`T` KV reads and host-dispatch latency.

---

## Verification, Bugs Fixed & Hygiene

- **`--sel-verify` (post-patch, 100% PASS, `0` failures in both precisions):**
  - `BFP8_B/HiFi2`: `none_repeat cos=1.0000000`, `S1_k=Kmax cos=1.0000000`, `DualBudget_pop0_FWD d=6.08e-4`, `DualBudget_pop0_BWD cos=0.9955948 (min=0.981595)`, `S5_pop0_BWD cos=0.9953955 (min=0.925892)`, `S5_pop0.01_smoke ||g||=3.52836`, `DualBudget-A_pop0.01_smoke ||g||=3.48890`, `DualBudget-B_dCE0.5_smoke ||g||=1.70840`.
  - `BF16/HiFi4`: `none_repeat cos=1.0000000`, `S1_k=Kmax cos=1.0000000`, `DualBudget_pop0_FWD d=3.77e-4`, `DualBudget_pop0_BWD cos=0.9953381 (min=0.981073)`, `S5_pop0_BWD cos=0.9977595 (min=0.988189)`, `S5_pop0.01_smoke ||g||=3.54741`, `DualBudget-A_pop0.01_smoke ||g||=3.56853`, `DualBudget-B_dCE0.5_smoke ||g||=1.64578`.
- **Unit tests & linker checks:** `zig test src/quartz/tt_engine_v8.zig -target x86_64-linux-gnu -lc` **8/8 PASS**; `tt_engine_v8.zig` imports strictly `@import("std")` and `@import("builtin")`; `ldd` confirms **zero `libpython`** in `libosai_quartz_v8_tt.so`, `quartz_v8_tt_train`, and `quartz_v8_tt_hal_test`.
- **Pre-existing non-Hero `--parity-check` note:** Hero `B=32, T=512` TURBO-vs-REF, `BF16/HiFi4 strict`, `FSM BT=1`, and `BFP8_B/HiFi2` pass; 5 pre-existing non-Hero / tiny-norm sub-cases fail strict thresholds in untouched dense code (`relu2`, `echo.logit_lambda`, `ep0.w_qep0`, `ep1.b_null1`, `pre.gate_logit`, `film.router_bias`, `moe.b_router`, `log_decay`, `anchor.x0_scale`).
- **Bugs fixed during EXP-0133:** `flush_hw cnt=1` host-sync edge case, `reconfig_data_format(X, X)` stale packer format, `b_start_out` null guard in `run_metal_sb_compact`, `MetalKernelKey` `94u/95u` collision, `noinline` + `KernelBuildOptLevel::Os`, honest `bwd_sub` FLOP accounting (`patch_honest_flops_clean.py`), and `DBB` skip-recompute fast path (`patch_dbb_skip_recompute.py`, **`-68.38 ms`** trained `bwd_ms`).
- **Bit-identical sync (`CR_bytes=0` on all 4 owned TT files, Windows ↔ `devbox`):**
  - `osai_quartz_v8_tt.h`: `92f16f42689a25ba8e9afdedd6debb6a6a88a5b67cdfd25ba2830bc8841ff2d3` (`20,921` B)
  - `osai_quartz_v8_tt.cpp`: `48a8131375711215e04fe23f1a4b530ff71e4e7ece7a442a8faf0ad57d3e412f` (`1,673,289` B)
  - `tt_engine_v8.zig`: `07238f55dd6551ef5b08af434389f7a2ef49cba7324dbe01149d60337b4ad9dd` (`341,031` B)
  - `build_quartz_v8_tt.sh`: `4a549f00c95a6e745144434c60ed1f0992a5ba1395eae50778137dc408d18c39` (`84,183` B)
- **Artifacts:** [results.json](file:///Z:/model1-recipe/experiments/quartz_p150a_dual_budget/results.json), [plot_dual_budget.py](file:///Z:/model1-recipe/experiments/quartz_p150a_dual_budget/plot_dual_budget.py), [quartz_p150a_dual_budget_pareto.png](file:///Z:/model1-recipe/experiments/quartz_p150a_dual_budget/quartz_p150a_dual_budget_pareto.png).
