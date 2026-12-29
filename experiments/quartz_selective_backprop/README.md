# EXP-0131 — Project Quartz True Same-Precision Selective Backprop

![EXP-0131 4-Panel Dashboard](quartz_selbwd_pareto.png)

> **Status: Complete (ReiShI ID: `76f87622-6dc9-4b4d-9054-7e7ace9bb912`)** on local NVIDIA RTX 5070 (`sm_120a`, 12 GB, WSL2 Ubuntu, CUDA `13.3`, Zig `0.14.1`).
> **Strict Same-Precision Protocol:** Every `bwd_ms / fwd_ms` and `bwd_flops / fwd_flops` ratio uses **identical precision on forward AND backward** (`FP8/FP8` via `--precision fp8`, `BF16/BF16` via `--precision bf16`, `--bwd-prec default`). Zero mixed-precision tricks, zero uncounted FLOPs, zero register spills (`0 B` stack/spills on `sm_120a`), zero `libpython`.
> **Corpus:** `/home/cameron/quartz_data/tinystories_50m_v1/` (`52,428,800` train tokens, `val_bytes_per_token = 3.938723564147949`). Note: `val_tinystories.bin` holds `1,048,576` tokens and `fillValBatchNonOverlap` evaluates `1,048,575` active held-out tokens (vs `1,048,064` in PyTorch EXP-0128/0130).

## Executive Summary

1. **True Same-Precision `bwd_ms / fwd_ms < 1.00×` Achieved in Both `FP8/FP8` and `BF16/BF16`:** Across Project Quartz v0.7 (`K_max = 8`, `B=32, T=512`, CUDA Graph ON), selective tick/token backprop breaks the `1.00×` backward wall honestly on both **time and FLOPs**:
   - **Hero `6.613M`:** Full-BPTT `2.35×` (`2.41×` FLOPs; `s4_profile_fixed`: `2.26×`) FP8/FP8, `1.66×` BF16/BF16 → **`S1 k=3 Head` `{0,1,2}`: `0.86×` (`0.70×` FLOPs) FP8/FP8, `0.55×` BF16/BF16**; **`S1 k=2 LiveAnc` `{0,2}`: `0.67×` (`0.56×` FLOPs) FP8/FP8, `0.37×` BF16/BF16**; **`S2 RR` (unbiased!): `0.67×` (`0.69×` FLOPs) FP8/FP8, `0.46×` BF16/BF16**; **`S5 k=3+p25`: `0.55×` (`0.35×` FLOPs) FP8/FP8, `0.15×` BF16/BF16**.
   - **Fine-Grained `19.957M` (`E=64, K=4`):** Full-BPTT `2.07×` (`2.39×` FLOPs) FP8/FP8, `1.55×` BF16/BF16 → **`S1 k=3 Head`: `0.78×` (`0.70×` FLOPs) FP8/FP8, `0.56×` BF16/BF16**; **`S1 k=2 LiveAnc`: `0.59×` (`0.56×` FLOPs) FP8/FP8, `0.37×` BF16/BF16**; **`S5 k=3+p25`: `0.48×` (`0.35×` FLOPs) FP8/FP8**.
2. **Direct Tape & Echo Bridge Proof (`+404 mBPB` Gap Closed):** On `k=2` `tail` (`{6,7}`) at `800` steps (`13.11M` tok), naive Phantom BPTT (no bridge) collapses to **`1.4267` BPB**; Echo bridge alone stays **`1.4384`**, Tape bridge alone recovers to **`1.0979`** (`-328.8 mBPB`), and **Tape + Echo Bridge** reaches **`1.0226`** (`-404.1 mBPB`, **`1.0050`** at `bridge_alpha=0.5`, **`1.0077`** with Neumann damping).
3. **Full `52.43M` / Iso-FLOP / Iso-Wallclock Win over `K_max=8` Full-BPTT & Standard 6L Transformer:**
   - **Hero `6.613M`, strict `1.00ep` (`52.43M` tok):** `S5 k=5 Head+Pop(ε=1e-2)` achieves **`0.66780` BPB** (`-0.13 mBPB` vs `K_max=8` Full-BPTT `0.66793`, **`-1.60 mBPB` vs matched `6.622M` 6L Transformer `0.6694`**) at **`33.10 ms / 495k tok/s`** (`110.3s` vs `136.4s`, `1.25×` faster).
   - **Hero `6.613M`, Iso-FLOP (`334.7 PFLOP`) & Iso-Wallclock (`~132s` train):** `S1 k=3 Head` (`FP8 b/f=0.86×`, `BF16 b/f=0.55×`, `9.78 MFLOP/tok`) hits **`0.6468` BPB** @ Iso-WC (`680k tok/s`, `1.77ep`, **`-21.1 mBPB`** vs `K=8` Full-BPTT) and **`0.6403` BPB** @ Iso-FLOP (`695k tok/s`, `2.01ep`, **`-27.6 mBPB`** vs `K=8`, **`-29.1 mBPB`** vs 6L Transformer).
   - **FG `19.957M` (`E=64, K=4`):** `S5 k=5 Head+Pop` matches Full-BPTT at `1.00ep` (`0.6546` vs `0.6547` @ **`449k` vs `348k tok/s`**) and hits **`0.6363` BPB** @ Iso-WC (`1.29ep`); `S1 k=4 Head` hits **`0.6313` BPB** @ Iso-WC (`524k tok/s`, `1.48ep`, **`-23.4 mBPB`**); `S1 k=3 Head` hits **`0.6333` BPB** @ Iso-WC (`577k tok/s`, `1.68ep`, `FP8 b/f=0.78×`, `BF16 b/f=0.56×`).
   - **Table F Zero-Skew Streaming FSM:** **`PASS` (`0` fallbacks)** on **every single confirmed checkpoint** (`20/20`, `abs_diff = 1.4e-6 .. 1.7e-3`).
4. **Honest Skeptic Audit Discovery (`K_max={4,5}` Full-BPTT Controls):**
   - At strict **`1.00ep`**, `K_max=8` selective backprop **beats** matched-depth truncated Full-BPTT (`S5 k=5 Head+Pop` `0.6678` vs `K_max=5` Full `0.6719`, **`-4.1 mBPB`**; FG `0.6546` vs `0.6560`, **`-1.4 mBPB`**; Hero `S1 k=4 Head` `0.6735` vs `K_max=4` Full `0.6743`, **`-0.8 mBPB`**).
   - **However, at Iso-Wallclock (`~132s`) on `6.6M` TinyStories**, shrinking `K_max` to **`4`** (`20.55 ms / 797k tok/s`, `b/f=2.19×`, `Q1=3.82 → Q4=3.96`) eliminates the *unbackpropped* forward ticks too and reaches **`0.6339` BPB** (`2.01ep`), beating `S1 k=4 Head` Iso-WC (`0.6480`) by `-14.1 mBPB` and `S1 k=3 Head` Iso-WC (`0.6468`) by `-12.9 mBPB`! (See [Key Caveat & Next Step](#honest-skeptic-caveat--next-step-exp-0132).)

---

## Same-Precision Timing Matrix (`B=32, T=512`, CUDA Graph ON)

All profiles use identical fwd & bwd precision (`lr=0.0` in final `s4_profile_fixed`, `warmup=6, iters=30` FP8; `warmup=1, iters=3–6` BF16). Note: for stochastic multi-variant modes (`S2 RR`, `S2 GEOM`), `total_ms` / `bwd_ms` report the true empirical mix across variants; `graph_whole_ms` captures variant `0` only.

| Model | Config | Prec (f/b) | `fwd_ms` | `bwd_ms` | `opt_ms` | `total_ms` | `bwd/fwd` | `fwd_MF` | `bwd_MF` (`ov`) | `b/f_F` | `tok/s` | VRAM (MiB) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hero `6.61M` | Full-BPTT (`none`) | `FP8/FP8` | `12.048` | `28.257` | `0.543` | `40.848` | `2.345×` | `30.669` | `73.922` (`0.000`) | `2.410×` | `401,101` | `2595.6` |
| Hero `6.61M` | Full-BPTT (`none`, `lr=0`) | `FP8/FP8` | `12.091` | `27.331` | `0.550` | `39.973` | `2.260×` | `30.669` | `73.922` (`0.000`) | `2.410×` | `409,877` | `2595.6` |
| Hero `6.61M` | `S1 k=3 Head` `{0,1,2}` | `FP8/FP8` | `12.390` | `10.613` | `0.610` | `23.613` | **`0.857×`** | `30.669` | `21.495` (`0.000`) | **`0.701×`** | **`693,856`** | `2844.7` |
| Hero `6.61M` | `S1 k=2 LiveAnc` `{0,2}` | `FP8/FP8` | `12.454` | `8.336` | `0.557` | `21.347` | **`0.669×`** | `30.669` | `17.301` (`0.000`) | **`0.564×`** | **`767,506`** | `2844.7` |
| Hero `6.61M` | `S1 k=2 Tail+Br` `{6,7}` | `FP8/FP8` | `12.006` | `9.097` | `0.528` | `21.631` | **`0.758×`** | `30.669` | `23.597` (`0.005`) | **`0.769×`** | **`757,436`** | `2844.7` |
| Hero `6.61M` | `S1 k=1 Tail+Br` `{7}` | `FP8/FP8` | `12.041` | `5.732` | `0.527` | `18.300` | **`0.476×`** | `30.669` | `13.112` (`0.005`) | **`0.428×`** | **`895,277`** | `2844.7` |
| Hero `6.61M` | `S2 RR` (`k=1, p=0.15`, unbiased) | `FP8/FP8` | `12.694` | `8.505` | `0.581` | `21.780` | **`0.670×`** | `30.669` | `21.058` (`0.000`) | **`0.687×`** | **`752,239`** | `2844.7` |
| Hero `6.61M` | `S2 2-Bucket` (`k=2`, unbiased) | `FP8/FP8` | `12.092` | `8.579` | `0.532` | `21.203` | **`0.710×`** | `30.669` | `20.309` (`0.002`) | **`0.662×`** | **`772,736`** | `2844.7` |
| Hero `6.61M` | `S3 p=0.50 strat_HT` (TC ep bwd) | `FP8/FP8` | `12.207` | `22.398` | `0.587` | `35.191` | `1.835×` | `30.669` | `48.123` (`0.019`) | `1.569×` | `465,568` | `2844.7` |
| Hero `6.61M` | `S5 k=2 Tail+p50` | `FP8/FP8` | `12.389` | `7.394` | `0.544` | `20.327` | **`0.597×`** | `30.669` | `13.278` (`0.012`) | **`0.433×`** | **`806,020`** | `2844.7` |
| Hero `6.61M` | `S5 k=3 Tail+p25` | `FP8/FP8` | `12.419` | `6.845` | `0.547` | `19.811` | **`0.551×`** | `30.669` | `10.852` (`0.010`) | **`0.354×`** | **`827,023`** | `2844.7` |
| Hero `6.61M` | `S5 k=5 Head+Pop` (init 100% alive) | `FP8/FP8` | `12.375` | `19.470` | `0.557` | `32.402` | `1.573×` | `30.669` | `42.481` (`0.015`) | `1.385×` | `505,645` | `2844.7` |
| Hero `6.61M` | Full-BPTT (`none`) | `BF16/BF16` | `881.177` | `1461.135` | `0.537` | `2342.849` | `1.658×` | `30.669` | `73.922` (`0.000`) | `2.410×` | `6,993` | `2595.6` |
| Hero `6.61M` | `S1 k=3 Head` `{0,1,2}` | `BF16/BF16` | `875.359` | `479.386` | `0.587` | `1355.332` | **`0.548×`** | `30.669` | `21.495` (`0.000`) | **`0.701×`** | `12,089` | `2844.7` |
| Hero `6.61M` | `S1 k=2 LiveAnc` `{0,2}` | `BF16/BF16` | `886.325` | `325.632` | `0.545` | `1212.501` | **`0.367×`** | `30.669` | `17.301` (`0.000`) | **`0.564×`** | `13,513` | `2844.7` |
| Hero `6.61M` | `S1 k=2 Tail+Br` | `BF16/BF16` | `925.051` | `407.404` | `0.597` | `1333.053` | **`0.440×`** | `30.669` | `23.597` (`0.005`) | **`0.769×`** | `12,291` | `2844.7` |
| Hero `6.61M` | `S2 RR` (`k=1, p=0.15`) | `BF16/BF16` | `875.501` | `405.195` | `0.565` | `1281.261` | **`0.463×`** | `30.669` | `21.058` (`0.000`) | **`0.687×`** | `12,787` | `2844.7` |
| Hero `6.61M` | `S5 k=3 Tail+p25` | `BF16/BF16` | `872.032` | `127.828` | `0.525` | `1000.385` | **`0.147×`** | `30.669` | `10.852` (`0.010`) | **`0.354×`** | `16,378` | `2844.7` |
| FG `19.96M` | Full-BPTT (`none`) | `FP8/FP8` | `14.779` | `30.418` | `1.388` | `46.585` | `2.058×` | `32.009` | `76.601` (`0.000`) | `2.393×` | `351,701` | `3074.6` |
| FG `19.96M` | `S1 k=3 Head` `{0,1,2}` | `FP8/FP8` | `15.073` | `11.718` | `1.291` | `28.082` | **`0.777×`** | `32.009` | `22.499` (`0.000`) | **`0.703×`** | **`583,440`** | `3345.3` |
| FG `19.96M` | `S1 k=2 LiveAnc` `{0,2}` | `FP8/FP8` | `15.004` | `8.861` | `1.249` | `25.114` | **`0.591×`** | `32.009` | `17.971` (`0.000`) | **`0.561×`** | **`652,388`** | `3345.3` |
| FG `19.96M` | `S5 k=3 Tail+p25` | `FP8/FP8` | `14.357` | `6.874` | `0.991` | `22.222` | **`0.479×`** | `32.009` | `11.104` (`0.011`) | **`0.347×`** | **`737,288`** | `3345.3` |
| FG `19.96M` | `S1 k=3 Head` `{0,1,2}` | `BF16/BF16` | `858.095` | `478.406` | `1.212` | `1337.712` | **`0.558×`** | `32.009` | `22.499` (`0.000`) | **`0.703×`** | `12,248` | `3345.3` |
| FG `19.96M` | `S1 k=2 LiveAnc` `{0,2}` | `BF16/BF16` | `856.337` | `319.978` | `1.177` | `1177.491` | **`0.374×`** | `32.009` | `17.971` (`0.000`) | **`0.561×`** | `13,914` | `3345.3` |

*(BF16 absolute times are `~870 ms` because the existing `k_qv7_moe_grouped_bf16_*` kernel is non-TC scalar; ratios compare identical BF16/BF16 fwd and bwd. `--graph 0` cross-checks also confirm `b/f < 1.00×`: Hero FP8 `g=0` `baseline` `2.281×` vs `S1 k=2 Br` `0.774×`, `S5 k=3 p50` `0.840×`, `S5 k=3 p25` `0.639×`. Replacing atomic `k_sb_ep_bwd_sel_d64` with zero-contention TC scatter→`subquad_episodic_bwd`→gather sped up `S3 p50` from `29.05 ms` to `22.40 ms` while honestly counting full `M_full` episodic bwd FLOPs.)*

---

## Full `52.43M`-Token Confirmations, Iso-FLOP, Iso-WC & Skeptic Controls (`1,048,575` Held-Out Val Tokens)

Exact epoch-wrap ratios (`tokens / 52.43M`) are disclosed alongside every budget. All checkpoints passed **Table F** streaming-FSM (`BT=1`) vs batched discrete-pop audit (`0` fallbacks).

### Hero `6.613M` (`FP8/FP8`, `graph=1`, `lr=2.2e-3`, WSD)

| Run | `K_max` | Budget (`tok / ep`) | `val_bpb_disc` | `Δ` vs `K=8` | `ms/step` | `tok/s` | `tk` (`MF/tok`) | `Q1 → Q4 pop_tk` | `Table F` (`abs_diff`, `fb`) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| Std 6L Transformer (`6.622M`) | — | `52.43M (1.00ep)` | `0.6694` | `+1.5 mBPB` | — | — | `14.29` | — | — |
| `hero_base_none_52m` | `8` | `52.43M (1.00ep)` | `0.6679` | `0.0` | `41.26` | `397,090` | `5.04` (`14.12`) | `4.80 → 5.35` | PASS (`6.5e-4`, `0`) |
| **`hero_s5_k5_head_pop1e2_52m`** | `8` | `52.43M (1.00ep)` | **`0.6678`** | **`-0.1 mBPB`** | **`33.10`** | **`495,004`** | `4.92` (`13.86`) | `4.93 → 4.89` (eff `0.21→0.31`) | PASS (`5.1e-4`, `0`) |
| `hero_s4_eps1e3_52m` | `8` | `52.43M (1.00ep)` | `0.6692` | `+1.3 mBPB` | `43.61` | `375,696` | `5.03` (`14.09`) | **`4.81 → 5.32`** (`alive=79%`) | PASS (`2.2e-4`, `0`) |
| `hero_s1_k4_head_raw_52m` | `8` | `52.43M (1.00ep)` | `0.6735` | `+5.6 mBPB` | `27.38` | `598,351` | `3.69` (`11.25`) | **`3.51 → 3.76`** | PASS (`5.9e-4`, `0`) |
| `hero_s1_k3_head_ren_52m` | `8` | `52.43M (1.00ep)` | `0.6793` | `+11.4 mBPB` | `23.34` | `702,111` | `3.00` (`9.78`) | `3.00 → 3.00` | PASS (`9.0e-4`, `0`) |
| `hero_s5_k4_head_p50_tk_52m` | `8` | `52.43M (1.00ep)` | `0.6795` | `+11.6 mBPB` | `26.42` | `620,130` | `3.04` (`9.87`) | `3.00 → 3.11` | PASS (`4.9e-4`, `0`) |
| `hero_s1_k2_lanc_ren_52m` | `8` | `52.43M (1.00ep)` | `0.7029` | `+34.9 mBPB` | `21.15` | `774,484` | `3.00` (`9.78`) | `3.00 → 3.00` | PASS (`1.4e-4`, `0`) |
| `hero_kmax8_s1_k3_anchor_52m` | `8` | `52.43M (1.00ep)` | `0.7352` | `+67.3 mBPB` | `25.44` | `644,024` | `4.93` (`13.89`) | **`3.89 → 5.69`** (bimodal!) | PASS (`1.3e-3`, `0`) |
| **`hero_s5_k5_pop1e2_isoWC`** | `8` | `65.36M (1.25ep)` | **`0.6534`** | **`-14.5 mBPB`** | `32.48` | `504,374` | `4.92` (`13.86`) | `4.93 → 4.90` (eff `0.20→0.31`) | PASS (`5.9e-4`, `0`) |
| **`hero_s1_k4_head_isoWC`** | `8` | `79.00M (1.51ep)` | **`0.6480`** | **`-19.9 mBPB`** | `26.91` | `608,822` | `3.92` (`11.73`) | `3.96 → 3.86` | PASS (`3.5e-4`, `0`) |
| **`hero_s1_k4_head_isoF`** | `8` | `87.52M (1.67ep)` | **`0.6426`** | **`-25.3 mBPB`** | `26.66` | `614,496` | `3.94` (`11.77`) | `3.97 → 3.86` | PASS (`4.0e-4`, `0`) |
| **`hero_s1_k3_head_isoWC`** | `8` | `92.68M (1.77ep)` | **`0.6468`** | **`-21.1 mBPB`** | `24.10` | `679,928` | `3.00` (`9.78`) | `3.00 → 3.00` | PASS (`1.7e-3`, `0`) |
| **`hero_s1_k3_head_isoF`** | `8` | `105.12M (2.01ep)` | **`0.6403`** | **`-27.6 mBPB`** | `23.57` | `695,015` | `3.00` (`9.78`) | `3.00 → 3.00` | PASS (`8.6e-4`, `0`) |
| `hero_s1_k2_lanc_isoWC` | `8` | `102.28M (1.95ep)` | `0.6717` | `+3.8 mBPB` | `21.75` | `753,154` | `3.00` (`9.78`) | `3.00 → 3.00` | PASS (`2.3e-4`, `0`) |
| *Skeptic* `hero_kmax5_full_52m` | `5` | `52.43M (1.00ep)` | `0.6719` | `+4.0 mBPB` | `26.02` | `629,677` | `4.90` (`13.82`) | `4.83 → 4.96` | PASS (`2.8e-4`, `0`) |
| *Skeptic* `hero_kmax5_s1_k3_lanc_52m` | `5` | `52.43M (1.00ep)` | `0.6913` | `+23.4 mBPB` | `20.54` | `797,634` | `4.89` (`13.79`) | `4.84 → 4.87` | PASS (`1.2e-4`, `0`) |
| *Skeptic* `hero_kmax5_full_isoWC` | `5` | `83.13M (1.59ep)` | `0.6434` | `-24.5 mBPB` | `25.71` | `637,269` | `4.89` (`13.79`) | `4.79 → 4.96` | PASS (`2.5e-4`, `0`) |
| *Skeptic* `hero_kmax4_full_52m` | `4` | `52.43M (1.00ep)` | `0.6743` | `+6.4 mBPB` | `20.56` | `796,888` | `3.90` (`11.69`) | `3.83 → 3.97` | PASS (`2.5e-4`, `0`) |
| ***Skeptic* `hero_kmax4_full_isoWC`** | `4` | `105.22M (2.01ep)` | **`0.6339`** | **`-34.0 mBPB`** | **`20.55`** | **`797,189`** | `3.89` (`11.68`) | `3.82 → 3.96` | PASS (`7.4e-4`, `0`) |

### Fine-Grained `19.957M` (`E=64, K=4, d_exp=160, G=192`, `FP8/FP8`, `graph=1`)

| Run | `K_max` | Budget (`tok / ep`) | `val_bpb_disc` | `Δ` vs `K=8` | `ms/step` | `tok/s` | `tk` (`MF/tok`) | `Table F` (`abs_diff`, `fb`) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `fg_base_none_52m` | `8` | `52.43M (1.00ep)` | `0.6547` | `0.0` | `47.12` | `347,727` | `5.04` (`14.97`) | PASS (`7.2e-4`, `0`) |
| **`fg_s5_k5_pop1e2_52m`** | `8` | `52.43M (1.00ep)` | **`0.6546`** | **`-0.1 mBPB`** | **`36.46`** | **`449,411`** | `4.91` (`14.66`) | PASS (`1.0e-4`, `0`) |
| `fg_s1_k4_head_52m` | `8` | `52.43M (1.00ep)` | `0.6579` | `+3.2 mBPB` | `31.77` | `515,695` | `3.95` (`12.47`) | PASS (`3.8e-4`, `0`) |
| `fg_s1_k3_head_52m` | `8` | `52.43M (1.00ep)` | `0.6660` | `+11.3 mBPB` | `28.02` | `584,747` | `3.00` (`10.28`) | PASS (`1.4e-6`, `0`) |
| `fg_s5_k5_pop1e2_isoWC` | `8` | `67.76M (1.29ep)` | **`0.6363`** | **`-18.4 mBPB`** | `36.41` | `449,983` | `4.91` (`14.67`) | PASS (`3.1e-4`, `0`) |
| **`fg_s1_k4_head_isoWC`** | `8` | `77.76M (1.48ep)` | **`0.6313`** | **`-23.4 mBPB`** | `31.27` | `524,020` | `3.96` (`12.48`) | PASS (`3.4e-4`, `0`) |
| `fg_s1_k3_head_isoWC` | `8` | `88.16M (1.68ep)` | **`0.6333`** | **`-21.4 mBPB`** | `28.41` | `576,622` | `3.00` (`10.28`) | PASS (`1.0e-3`, `0`) |
| *Skeptic* `fg_kmax5_full_52m` | `5` | `52.43M (1.00ep)` | `0.6560` | `+1.3 mBPB` | `29.58` | `553,843` | `4.90` (`14.63`) | PASS (`3.9e-4`, `0`) |

---

## Honest Skeptic Caveat & Next Step (`EXP-0132`)

- **Why `S1 k=3 Head` beats `K=8` Full-BPTT yet loses to `K=4` Full-BPTT at Iso-WC:** In `S1 k=3 Head`, ticks `k=3..7` still execute in **forward** (`fwd_ms = 12.39 ms`) while skipping backward (`bwd_ms = 10.61 ms`, `b/f = 0.86×`). That extra forward depth yields `-0.8` to `-4.1 mBPB` better `1.00ep` generalization than truncated `K_max={4,5}` Full-BPTT (`S5 k=5+pop`: `0.6678` vs `0.6719`), *but* `K_max=4` Full-BPTT skips those ticks in **forward too** (`20.55 ms / 797k tok/s`, `b/f = 2.19×`), winning Iso-Wallclock (`0.6339` vs `0.6468`).
- **Actionable takeaways:**
  1. Immediately, Quartz v0.7 `K_max=4` Full-BPTT (`20.55 ms / 797k tok/s`) delivers a **`2.0×` training speedup** over `K_max=8` (`41.26 ms / 397k tok/s`) and **`0.6339` BPB** @ `132s` (`-35.5 mBPB` vs 6L Transformer).
  2. For true **forward + backward** selective compute that beats shorter `K_max` on *both* wallclock and adaptive depth, the next experiment should pair `K_max=8` with **dynamic forward skipping** on popped tokens (`pop_prune_fwd=1` with `Q1→Q4` supervision kept alive via `anchor` / `S5`), or evaluate at larger model/corpus scales where `K=8` adds substantial capacity over `K=4`.
  3. **Bugs caught & fixed during EXP-0131:** (a) `k_sb_gather_ltm_meta` wrote `dst_slot=-1` for dead compacted rows while `k_ltm_sparse_bwd_coalesced_dp32` reads `v_h[size_t(sl)*DV]` before checking `wa != 0` (fixed to `dst_slot=0, dst_w=0`); (b) stack-local `cudaMemcpyAsync(&one / &bt_sel_static, ...)` inside CUDA graph capture replaced with graph-safe `k_sb_set_f32` / `k_sb_set_i32`; (c) pure `S4` (`POP_MASK`) previously inherited `tok_bwd_frac=0.50` cap (fixed to `pop_cap_bt=BT`); (d) `profile_timing` passed `lr=2.2e-3` with fixed `inv_bc1=10, inv_bc2=20` (fixed to `lr=0, wd=0, expert_bias_lr=0`).

## Verification & Hygiene

- **CUDA build:** `ZERO_SPILLS_VERIFIED` (`0 B` stack/spills on `sm_120a`), `ZERO_LIBPYTHON_VERIFIED`, pure LF (`CR=0`) on all 5 owned Zeller files, `cuda_engine_v7.zig` keeps strictly `const std = @import("std");`, `zig test src/quartz/cuda_engine_v7.zig -target x86_64-linux-gnu -lc` **6/6 PASS**.
- **Mathematical verification (`--sel-bwd-verify --sel-mc-samples 120`, 18/18 PASS):**
  - `S1(8)` vs exact BPTT: `cos=1.0000000` (`rel_err=1.80e-8..3.35e-8`) across `FP8/FP8 null_softmax`, `BF16/BF16 null_softmax`, `BF16/BF16 relu2`.
  - `S3(1.0)` vs exact BPTT: `cos=1.0000000` (`rel_err=1.89e-8..3.66e-8`).
  - `S2-RR` MC mean vs exact: `cos=1.000000`; `S2-GEOM`: `cos=0.999996–0.999997`; `S3-STRAT-HT(0.50)`: `cos=0.9960–0.9982`; `S4-POP-MASK(ε=1e-3)`: `cos=0.9978–0.99997`.
- **Sanitizers:** `compute-sanitizer --tool memcheck`: **`0 errors`** (28/28 runs across all active modes, `--graph 0` & `--graph 1`); `compute-sanitizer --tool racecheck --racecheck-report hazard --kernel-name kns=k_sb_`: **`0 hazards`** (10/10 runs).
- **Files:** [results.json](file:///Z:/model1-recipe/experiments/quartz_selective_backprop/results.json), [plot_selbwd.py](file:///Z:/model1-recipe/experiments/quartz_selective_backprop/plot_selbwd.py), [quartz_selbwd_pareto.png](file:///Z:/model1-recipe/experiments/quartz_selective_backprop/quartz_selbwd_pareto.png), plus Zeller files [quartz_v7_selbwd.cuh](file:///Z:/model1-recipe/zeller/kernels/cuda/quartz/quartz_v7_selbwd.cuh), [osai_quartz_v7.h](file:///Z:/model1-recipe/zeller/kernels/cuda/quartz/osai_quartz_v7.h), [osai_quartz_v7.cu](file:///Z:/model1-recipe/zeller/kernels/cuda/quartz/osai_quartz_v7.cu), [cuda_engine_v7.zig](file:///Z:/model1-recipe/zeller/src/quartz/cuda_engine_v7.zig).
