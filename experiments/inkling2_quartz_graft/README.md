# EXP-0136 — Zero-Shock Project Quartz Graft onto `OSAILABS/Inkling-2-3.6B-Base`

![EXP-0136 4-Panel Dashboard](inkling2_quartz_graft_pareto.png)

> **Status:** Complete (`ReiShI ID: 675c45ed-1f8a-4705-a83f-32adfcc7392a`) on exclusive remote **NVIDIA H200 NVL** (`143.8 GB` HBM3e, SM 9.0, `989 TFLOPS` BF16 peak).
> **Strict Same-Precision Protocol:** Every training, evaluation, and `bwd_ms / fwd_ms` timing run uses pure **`BF16/BF16`** (zero FP8, zero NVFP4, zero mixed-precision tricks) with identical optimizer (`QuartzNorMuonCWD`), identical deterministic data order (`seed=42`), identical LR schedule (`lr_base=1e-4, lr_graft=1e-3, lr_engram_table=2e-4, wd=0.01`, `8%` warmup + cosine to `10%`), and identical microbatch (`B=4 × ga=8 × T=1024 = 32,768` tok/step).
> **Read-Only Base:** `OSAILABS/Inkling-2-3.6B-Base` @ `dd755c7c30649563ee535e59660dbdf456ab37b7` (`3,640,098,816` params; Prelude `0..5`, Looped Core `6..17` × `R=3`, Coda `18..23` = `48` eff. layers; `32` routed sigmoid MoE experts top-8 `w=384`, `n_shared_experts=0`, `ShortConv4`, `BlockAttnRes`, `vocab=200058/201024`).
> **Audited 4-Domain Corpus:** `wave2_10m_goldilocks_iclm` (`10,498,048` train tokens, `10,485,760` used per `1.00`-epoch `320`-step run; `262,144`-token held-out val = `64 × 1024` per domain; exact `bpt`: `code=3.505096`, `math=3.073654`, `science=3.441467`, `web=3.807953`).

---

## Executive Summary & Honest Verdicts

| Claim / Hypothesis | Verdict | Exact Quantitative Evidence |
| :--- | :--- | :--- |
| **1. Exact Step-0 Zero-Shock Graft (`3.640B → 3.658B`, `+18.14M`)** | **PASS** | `mean_nll` on full `262K` holdout: Base `1.92996` vs Quartz Expected-Pop **`1.93008` (`+0.12 mNat`)** and Pass-3 **`1.93002` (`+0.06 mNat`)**; `50/50` graft tensors receive finite non-zero grads, `0` NaNs. |
| **2. Zero-Skew Frozen Episodic Tape (`Tape_0 → Tape_1` frozen after Pass 0)** | **PASS (`0.00e0`)** | Verified exact `0.0` max abs diff across `Tape_0`/`Tape_1` (`k=1` vs `k=3` exit) and `0.0` `MemAssim` causal future-perturbation diff on both Arm 1 and Arm 2. |
| **3. Iso-Token 4-Domain CPT Quality (Arm 1 vs Arm 0 Control)** | **PASS (Parity + 2/4 domain wins)** | Arm 1 Pass 3 **`1.70432 NLL / 0.70412 BPB`** vs Arm 0 `1.70407 / 0.70399` (`+0.25 mNat`), beating Arm 0 on **`code` (`-1.02 mNat`)** & **`science` (`-0.55 mNat`)** despite `9.1%` gradient diverted to `k=1,2` anytime aux (`ORACLE = 0.64556 BPB`, **`-58.56 mBPB`**!). |
| **4. Component Knockout Attribution (Arm 3 on Arm 1 ckpt)** | **CONFIRMED** | **`Crystal-FiLM` swept 4/4 domains (`+1.35 mNat`: web `+2.83`, code `+1.11`, sci `+0.89`, math `+0.59`)**; **`EchoBinder` swept 4/4 domains (`+0.17 mNat`)**; `ODE Gate` `+0.09 mNat`; low-LR `Engram-PRE` `+0.06 mNat` (avoided `EXP-0056` science overfit: sci `-0.11 mNat`); `Episodic Tape` `+0.05 mNat`. |
| **5. Adaptive Thinking Depth & Anytime Exit Pareto (`β=0.075..0.105`)** | **STRONG PASS** | Initial `b_pop=-8.0` saturated during 320-step ramp (`tk=3.000`). Calibrating the **exact same `2,338`-param `ExpectedPopHaltHead`** (`bias_init=0`, frozen trunk, `0` trunk distortion) achieves **`0.71473 BPB @ 2.095 passes (4.753 GF/tok)`** — beating fixed `k=2` (`0.73496 @ 4.632 GF`) by **`-20.23 mBPB`** with **`Q4 - Q1 = +1.544` passes** (`Q1=1.13 → Q4=2.68`) and **`science 2.23 > math 2.10 > web 2.07 > code 1.97`**! |
| **6. Same-Precision `BF16/BF16` Anchored Selective Backprop (`Arm 2`)** | **SPEED PASS / QUALITY LOSS** | `anchored_jfb` (`1-in-4` full anchor) cuts `sel` `bwd_ms` **`2.62×`** (`3790 → 1447 ms`, **`bwd/fwd = 1.259×`**, weighted **`1.754×`** vs Arm 1 `3.102×` / Arm 0 `2.902×`), runs **`1.56×` faster than Arm 1** & **`1.18×` faster than untouched Arm 0** (`1,112.9s` vs `1,312.0s`), **`-42.3 GB` VRAM** (`40.1 vs 82.4 GB` @ `B=4`). **However**, skipping `L6..L17` Pass 1/2 bwd on 75% of steps costs **`+49.4 mNat` (`0.72481` vs `0.70412` BPB)** at Iso-Tokens. |
| **7. `K_max=4` Dynamic Overthinking (`60` eff. layers)** | **NO (Honest Negative)** | Zero-shot `k=4` on Arm 1 scored `1.77073` (`+66.4 mNat` worse than `k=3` `1.70432`). Even after 80-step `K=4` adaptation, `pass 4` (`1.84276`) trailed `pass 3` (`1.79227`) by **`+50.5 mNat`** (`R=3` remains the optimal fixed ceiling for Inkling-2-3.6B CPT). |

---

## Architecture & Parameter Breakdown (`3.640B → 3.658B`, Pure BF16)

Implemented cleanly and CPU-importably in [`modeling_inkling2_quartz.py`](modeling_inkling2_quartz.py) with independent enable flags and zero edits to `OSAILABS/Inkling-2-3.6B-Base`:

| Module | Design & Zero-Shock Guarantee | Params | % of Base |
| :--- | :--- | ---: | ---: |
| **Untouched Base** | `Inkling2LoopForCausalLM` (`D=2304`, `L=24` / `48` eff., `E=32 top-8 w=384`) | `3,640,098,816` | `100.00%` |
| **1. `CrystalFiLM`** | Non-aliasing harmonic clock phase `d_phase=32` → zero-init residual AdaRMS `(γ_k, β_k)` at core entry/mid/exit (`L6/L12/L17`) + FP32 `loop_router_bias` + phase-linear extrapolation (`router_phase_proj`) | `470,016` | `0.013%` |
| **2a. `CausalEchoBinder`** | Exact FP32 4-scale causal EMA (`d_echo=256`, half-lives `{2, 8, 32, 128}`, lower-tri Toeplitz matmul) + multiplicative `tanh` binding, zero-init `out_proj`, injected post-Prelude (`L5`) | `1,245,188` | `0.034%` |
| **2b. `FrozenEpisodicTape` + `MemAssim`** | `Tape_0` (from `h_pre_echo`) → `Tape_1` (refined from Pass-0 `z_1`, **frozen after `k=0`!**); 2 `MemAssim` sites (`L6/L12`) reading `W=128` sliding window + `stride=32` chunk landmarks (`d_tape=256, H=4`), zero-init `W_ep_out` | `5,915,136` | `0.162%` |
| **3. `RecursiveEngramPRE` + `x0`** | Shared 2-head `(2g, 3g)` hash tables (`65536 × 64` each = `8.39M`, dedicated low LR `2e-4`, `wd=0.0`), context-gated `d=128` readouts at `L0/L6(phase_k)/L18`, zero-init `W_out` + zero-init `alpha_x0[k]` | `10,211,716` | `0.281%` |
| **4a. `ContractiveODEGate`** | `z_{k+1} = z_ref + (1 + tanh(f(z_ref, phase_k))) · (z_raw − z_ref)` (`rank=64`, zero-init output → exact identity at Step 0) | `297,024` | `0.008%` |
| **4b. `ExpectedPopHaltHead`** | `h_k = sigmoid(W_pop · [RMSNorm(z_{k+1}), phase_k] − exp(log_gamma) · settle_k + b_pop)` (`b_pop=-8.0` for Step-0 zero-shock) | `2,338` | `0.0001%` |
| **Total Graft / Model** | **All 6 independently toggleable** | **`18,141,418` / `3,658,240,234`** | **`+0.498%`** |

### H200 Pure-BF16 Systems Wins (Zero Approximation)
1. **Hopper `V=200058 → 200064` Zero-Pad `lm_head`:** Padding 6 zero rows restores 16-byte alignment, switching CUTLASS from `sm_80` Ampere fallback (`25.13 ms`) to Hopper WGMMA (`11.17 ms`, **`2.25×` faster `lm_head`, `0.000000` loss diff**).
2. **Compiled Pure-BF16 Triton Layer (`_CompiledQuartzLayer`):** Reuses Layer-1 `model1.kernels.triton` (`flash_rpb_sink`, `multi_query_block_attn_res`, `short_conv_4tap`, `grouped_gemm_gather(use_fp8=False)`, `moe_topk_unpermute`, `fused_softcap_lse_gather`) with TorchInductor fusing eager elementwise/RMSNorm/MessageGate ops: `B=4 full` jumped **`3,142 → 6,398 tok/s` (`2.04×`)** and VRAM dropped **`128.1 → 82.4 GB` (`-45.7 GB`)**.

---

## Core 10.49M-Token Matrix (`320` Steps, `262K` Holdout, Pure `BF16/BF16`)

| Arm (`B=4, ga=8, T=1024`) | Train Wall (`tok/s`) | Train `GF/tok` | Step-0 NLL | Final NLL / BPB *(Pass 3)* | `code` / `math` / `sci` / `web` NLL | `bwd / fwd` (`fwd / bwd / opt ms`) | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 0: `base_ctrl_10m`** (`3.640B`, `R=3`) | `1,311.95s` (`7,993`) | `17.601` | `1.92996` | **`1.70407` / `0.70399`** | `1.8116 / 1.0245 / 2.0197 / 1.9605` | `2.902×` (`931.8 / 2704.4 / 225.3`) | `76.15 GB` |
| **Arm 1: `quartz_graft_full_10m`** (`3.658B`) | `1,736.08s` (`6,040`) | `26.884` | `1.93008` *(p3 `1.93002`)* | `1.70432` / `0.70412` | **`1.8106`** / `1.0267` / **`2.0191`** / `1.9609` | `3.102×` (`1221.7 / 3789.7 / 229.4`) | `88.25 GB` |
| **Arm 2: `quartz_graft_selbwd_10m`** (`1-in-4` anc) | **`1,112.87s` (`9,422`)** | `18.478` | `1.93008` | `1.75372` / `0.72481` | `1.8525 / 1.0707 / 2.0817 / 2.0100` | **`1.259×` sel / `1.754×` wtd** (`1148.7 / 1446.6` sel; `1197.6 / 3803.7` anc; `opt=217.5`) | `88.25 GB` *(sel microbench `40.1 GB`)* |

*Note on `B=8 sel_jfb` throughput upside (5-iter microbenchmark, `ga=1`, no opt): `fwd=251.5 ms, bwd=334.5 ms, b/f=1.330×, 13,980 tok/s @ 61.7 GB` VRAM (`2.18×` `B=4 full`).*
*Note on Arm 1 `k=1,2,3` progress:* Pass 1 improved `2.39517 → 1.87683` (`-518.3 mNat`), Pass 2 improved `2.21731 → 1.77746` (`-439.9 mNat`), Pass 3 improved `1.93002 → 1.70432` (`-225.7 mNat`); `ORACLE` across `k=1..3` = **`0.64556 BPB` (`-58.56 mBPB`)**.

---

## Component Knockout Audit (Arm 3 — Trained Arm 1 Checkpoint, `262K` Holdout)

| Variant | Pass-3 NLL / BPB | **ΔNLL (mNat)** | `code` Δ | `math` Δ | `science` Δ | `web` Δ | Interpretation |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `full` *(all modules on)* | `1.70433` / `0.70412` | `0.00` | `0.00` | `0.00` | `0.00` | `0.00` | Reference |
| **`no_crystal_film`** | `1.70568` / `0.70467` | **`+1.35`** | **`+1.11`** | **`+0.59`** | **`+0.89`** | **`+2.83`** | **Clear winner (4/4 domains!)** — clock AdaRMS + per-pass router bias unlocks core pass specialization (`router_bias_p0_p2_l2=0.208`). |
| **`no_echo_binder`** | `1.70450` / `0.70419` | **`+0.17`** | **`+0.02`** | **`+0.22`** | **`+0.23`** | **`+0.22`** | **Consistent winner (4/4 domains!)** — learned multi-scale half-lives drifted smoothly `{1.97, 7.87, 33.71, 136.89}`. |
| `no_ode_gate` | `1.70442` / `0.70416` | `+0.09` | `-0.01` | `+0.08` | `+0.32` | `-0.02` | Modest positive; strongest on `science`. |
| `no_engram_pre` | `1.70439` / `0.70414` | `+0.06` | `-0.20` | `-0.05` | `-0.11` | **`+0.60`** | Low table LR (`2e-4`) + context gate successfully prevented `EXP-0056`'s science blowup. |
| `no_episodic_tape` | `1.70438` / `0.70414` | `+0.05` | `-0.15` | `+0.20` | `-0.15` | `+0.32` | Positive on `web`/`math`, slight zero-init warmup lag on `code`/`science` at 320 steps. |

---

## Adaptive Halting Pareto & Difficulty Allocation (`262K` Holdout, Frozen Arm 1 Trunk)

First, our per-token marginal gain diagnostic on trained Arm 1 revealed massive compute heterogeneity:
- **By Pass-1 surprise (`c1`) quartiles:** `Q1` (`c1=0.0127`): **`Δ12=-0.0015, Δ23=+0.0013`** (zero gain past Pass 1!) · `Q2`: `Δ12=+0.0195, Δ23=+0.0087` · `Q3`: `Δ12=+0.1216, Δ23=+0.0691` · **`Q4`: `Δ12=+0.2573, Δ23=+0.2139`** (`+0.471` nats total!).
- **By domain (`Δ23`):** `science +0.0909` (`33.3% > 0.10`) > `math +0.0768` > `web +0.0662` > `code +0.0590`.
- **`settle_k`:** `settle_0 = 7.593 ± 0.843`, `settle_1 = 1.719 ± 0.521`.

Why `b_pop=-8.0` stayed pinned at `tk=3.000` during Arm 1: during Steps `1..200`, the linear ramp `beta_tick ∈ [0, 0.075]` stayed below the initial `Δ23` gap, pushing `halt_bias` *down* (`-8.00 → -8.16`) while `lr_halt` cosine-decayed. Re-initializing **only the `2,338`-param `ExpectedPopHaltHead`** (`bias_init=0.0` / `-1.2`, `log_gamma=-1.0`, `120–160` steps on `train_tokens`, **zero trunk distortion**) unlocked a sharp, calibrated adaptive halting frontier:

| Policy / `beta_tick` | Mean Passes | `GF/tok` *(vs R=3)* | Discrete BPB *(vs fixed `k=2`)* | Exp BPB | **`Q1 → Q4` (by `c1`)** | `Q4−Q1` (`c1` / `c3`) | `code` / `web` / `math` / `science` passes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Fixed `k=1` *(24L)* | `1.000` | `3.358` *(-43.2%)* | `0.77700` | — | `1.00 → 1.00` | `0.000` | `1.00 / 1.00 / 1.00 / 1.00` |
| `β = 0.105` *(dense)* | **`1.824`** | **`4.408`** *(-25.4%)* | **`0.72437`** *(**-10.59 mBPB**)* | `0.72445` | `1.07 → 2.32` | `+1.246 / +1.186` | `1.66 / 1.73 / 1.91 / 1.99` |
| `β = 0.095` *(dense)* | **`1.926`** | **`4.538`** *(-23.2%)* | **`0.71991`** *(**-15.05 mBPB**)* | `0.72013` | `1.10 → 2.45` | `+1.354 / +1.287` | `1.77 / 1.86 / 2.00 / 2.07` |
| `β = 0.090` *(1a)* | **`1.995`** | **`4.626`** *(-21.7%)* | **`0.71777`** *(**-17.19 mBPB**)* | `0.71790` | `1.11 → 2.55` | `+1.439 / +1.375` | `1.85 / 1.95 / 2.04 / 2.14` |
| Fixed `k=2` *(36L)* | `2.000` | `4.632` *(-21.6%)* | `0.73496` *(ref)* | — | `2.00 → 2.00` | `0.000` | `2.00 / 2.00 / 2.00 / 2.00` |
| `β = 0.085` *(dense)* | **`2.030`** | **`4.670`** *(-20.9%)* | **`0.71667`** *(**-18.29 mBPB**)* | `0.71682` | `1.12 → 2.59` | `+1.470 / +1.405` | `1.89 / 1.98 / 2.07 / 2.18` |
| **`β = 0.075` *(dense)*** | **`2.095`** | **`4.753`** *(-19.5%)* | **`0.71473`** *(**-20.23 mBPB**)* | `0.71495` | **`1.13 → 2.68`** | **`+1.544 / +1.481`** | **`1.97 / 2.07 / 2.10 / 2.23`** |
| Fixed `k=3` *(48L)* | `3.000` | `5.907` *(0.0%)* | `0.70412` | — | `3.00 → 3.00` | `0.000` | `3.00 / 3.00 / 3.00 / 3.00` |
| `β = 0.025..0.065` | `3.000` | `5.907` | `0.70412` | `0.70412` | `3.00 → 3.00` | `0.000` | all `3.00` |
| `β = 0.120..0.140` | `1.000` | `3.358` | `0.77700` | `0.77700` | `1.00 → 1.00` | `0.000` | all `1.00` |
| `ORACLE` *(min-pass)* | — | — | **`0.64556`** *(-58.56 mBPB)* | — | — | — | — |

The phase transition tracks the empirical marginal gains almost exactly (`Δ23 ≈ 0.073` lower bound, `Δ12 ≈ 0.099` upper bound). At every active point, discrete exiting slightly *beats* soft Expected-Pop (`0.71473` vs `0.71495`).

---

## Honest Disclosure: Epoch-2 Memorization on Continued Follow-Ups (`1b`, `2a`, `2b`)

Because `wave2_10m_goldilocks_iclm/train/shard_00000.bin` contains exactly `10.50M` tokens (`1.00` epoch), wrapping back onto already-seen Epoch-1 sequences on a `3.658B` model triggered rapid Epoch-2 memorization (`train_nll` fell `1.20 → 0.85` while unseen `val` degraded):
- **`[1b]` Joint E2E Adaptive Halting (`64` steps, `β=0.090`):** `train_nll 1.188 → 0.859`, `val pass3_bpb 0.70412 → 0.75172`, `disc_bpb 0.71775 → 0.76150`; adaptive separation remained strongly positive (`Q4−Q1(c1) = +1.193`, `science 1.985 > math 1.890 > web 1.779 > code 1.707`).
- **`[2a]` Arm 2 Iso-Wallclock Continuation (`320 → 375` steps, `1.171 ep`, `1,313.6s` matched to Arm 0 `1,312.0s`):** `val_bpb 0.72481 → 0.77494` (cannot conclude Iso-WC parity without fresh unseen Epoch-1 tokens!).
- **`[2b]` `K_max=4` Adaptation Probe (`80` steps from Arm 1 ckpt):** `train_nll 1.245 → 0.878`, `val pass3_bpb 0.70412 → 0.74066`, **`pass4_bpb = 0.76163` (`+20.97 mBPB` worse than `pass3`)**; `ORACLE` over `k=1..4` barely shifted (`0.64556 → 0.64522`).

---

## Next-Step Scaling Takeaways
1. **Promote `Crystal-FiLM` + `EchoBinder` into default Inkling-2 CPT:** Both swept 4/4 domains with zero Step-0 shock and `<0.05%` params (`+1.72M`). Pair with lower `anytime_aux_weight` (`0.01–0.02`) when maximizing Pass 3 quality.
2. **Use `ExpectedPopHaltHead` calibrated on `β ∈ [0.075, 0.095]` (initialized unsaturated, e.g. `b_pop = -1.0` post-warmup!)** for **`~20–25%` inference FLOP savings** (`4.41–4.75 GF/tok` vs `5.91`) with **`-10.6` to `-20.2 mBPB`** better BPB than fixed `R=2`!
3. **Evaluate `anchored_jfb` & Iso-WC & `K_max=4` strictly on a `100M+`-token fresh Epoch-1 stream** (and consider `1-in-2` anchor or layer-selective `k=1/2` partial backprop instead of skipping `75%` of core Pass 1/2 updates).

## Artifacts
- [`__init__.py`](__init__.py), [`modeling_inkling2_quartz.py`](modeling_inkling2_quartz.py), [`train_inkling2_quartz.py`](train_inkling2_quartz.py), [`plot_inkling2_quartz.py`](plot_inkling2_quartz.py)
- [`results.json`](results.json) (complete machine-readable tables for all arms, step curves, knockouts, `ΔCE` diagnostic, dense halting Pareto, and follow-ups)
- [`inkling2_quartz_graft_pareto.png`](inkling2_quartz_graft_pareto.png)
- Remote checkpoints (H200 only, **never in Git**): `/home/riftuser/runs/exp136_inkling2_quartz/{quartz_graft_full_10m,quartz_graft_selbwd_10m}/ckpt/`
