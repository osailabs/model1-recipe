# EXP-0135 — Project Quartz v0.8 Same-Precision Sub-1.0x Selective Backprop (`CarbonJFB`) & Zero-Parameter Trajectory Readout on Blackhole `p150a`

![EXP-0135 4-Panel Dashboard](quartz_carbon_selbwd_pareto.png)

> **Status: Complete (ReiShI ID: `dbb3b734-4627-4a09-951c-2695151b9641`)** on exclusive `devbox@devbox` Tenstorrent Blackhole `p150a` (`11x10 = 110` Tensix cores, `31.88 GiB` GDDR6, `1350 MHz`, `304.1 TF` peak `BFP8_B/HiFi2` & `BF16/HiFi4`, `608.3 TF` peak `LoFi`, FW `19.18.0`, KMD `2.13.0`). Local RTX 5070, H200 `45.10.16.22`, and Google Colab were 100% untouched; `p150a` left idle (`0` `tt-metal` containers).
> **Strict Same-Precision & Zero-Confound Protocol:** Every `bwd_ms / fwd_ms` and `(bwd_flops + ov_flops) / fwd_flops` ratio uses **identical forward and backward precision** (`BFP8_B/HiFi2` and `BF16/HiFi4`) and counts **all periodic full-BPTT anchor steps and bridge overheads**. Track A (Selective Backprop) and Track B (Zero-Parameter Readout Upgrade) are ablated in complete isolation before combining in Track C.
> **Exact Parameter Parity (`0` Extra Parameters):** Hero Quartz v0.8 (`D=256`) retains the exact **`8,110,302` (`8.110M`) total / `5,488,862` (`5.489M`) `active_body` / `7,061,726` (`7.062M`) `non_embed`** parameter count across Track A, Track B, and Track C (`0` added weights). Large `D=1024` scaling retains exact **`90,230,310` (`90.230M`) total / `84,463,142` (`84.463M`) `active_body`** parameters.
> **Corpus & Full Held-Out Evaluation:** `/home/devbox/quartz_data/tinystories_50m_v1/` (`52,428,800` train tokens, **`1,048,575` active held-out validation tokens**, `val_bytes_per_token = 3.938723564147949`). Every `1.00ep` and `isoWC` checkpoint is evaluated across all `1,048,575` held-out tokens with `--eval-batches 0 --eval-proofs` (`Tables A-F`).

---

## 1. Executive Summary & Verdicts

| Track / Gate | Verdict | Exact Quantitative Evidence |
| :--- | :--- | :--- |
| **Gate A1: Strict Same-Precision `< 1.00x` `bwd/fwd` (`BFP8` & `BF16`, incl. anchors)** | **PASS** | **Production `CarbonJFB triad_0x85` (`{0, 2, 7}`, `anc=16`, `6.25%` Full `K=8` anchors):** **`0.9923x`** init / **`0.9932x`** trained (`track_a`) / **`0.9584x`** trained (`track_c`) in `BFP8_B/HiFi2`; **`0.7005x`** init / **`0.6997x`** trained (`track_a`) / **`0.7037x`** trained (`track_c`) in `BF16/HiFi4`; **`0.8606x`** FLOPs; **`0.9799x`** (`B=16`) & **`0.9461x`** (`B=32`) at `D=1024` (`90.23M`). Deeper sub-1x modes also verified (`endpoint_0x81 anc=6`: **`0.9332x`** BFP8 / **`0.6398x`** BF16 / **`0.7607x`** FLOPs; `det1 anc=3`: **`0.8030x`** BFP8 / **`0.6510x`** BF16). |
| **Gate A2: Contraction-Safe & Zero Depth Collapse (`Q4 - Q1 >= +0.50`, `Table F` `fb=0`)** | **PASS** | Isolated Track A preserves monotonic `k=3..8` refinement (`set` healthy, `g` clean, `0` explosions): `1.00ep` **`Q4-Q1 = +0.982`**, `Iso-WC` **`Q4-Q1 = +0.967`** (vs `0.000` for `S1 k=3` and `+0.069` for `S5 k=5` in EXP-0133); `Table F` `PASS` (`fallbacks=0`). |
| **Gate A3: Isolated Track A `1.00ep` (`52.43M` tok) vs `k8_full_gentle_1ep` (`0.65456`)** | **HONEST NEGATIVE AT 1.00ep (+31.33 mBPB @ Q4-Q1>=0.50; +22.42 mBPB w/ mb=1.0 in -23.3% WC & -38.0% FLOPs)** | Isolated Track A (`track_a_triad085_1ep`) reaches **`0.68589 BPB`** (exp-pop `0.68509`) in **`371.4s`** (`116.07 ms/step`, `141,153 tok/s`, `2.8444` vs `4.5871 PFLOP` = **`-38.0%` dynamic FLOPs**). |
| **Gate A4: Isolated Track A Iso-Wallclock (`~485s`) Throughput + Quality Win** | **HONEST NEGATIVE ISOLATED (+18.80 mBPB vs K=8 Gentle)** | `track_a_isoWC` (`4179` steps in `484.4s`) reaches **`0.67336 BPB`** (exp-pop `0.67241`, `Q4-Q1 = +0.967`, `ORACLE = 0.56097`). `+12.74 mBPB` vs `S1 k=3 Iso-WC` (`0.66062`), `+18.80 mBPB` vs `K=8` Gentle (`0.65456`) and `+40.17 mBPB` vs `K=4` Steelman (`0.63319`). With `mb=1.0, a=0.65` (`track_a_mb1_isoWC`, `4183` steps, `485.5s`), isolated Track A reaches **`0.66420 BPB`** (exp-pop `0.66311`, `Q4-Q1 = +0.446`, beating Std 6L Transformer `0.66940` by `-5.20 mBPB`). |
| **Track B Isolated (`Full-BPTT K=8 Gentle` + `--readout-ema 0.35 --seed-skip-gamma 0.25`)** | **PASS (`0` Extra Params)** | `track_b_full_1ep` (`3200` steps, `8,110,302` params) reaches **`0.65126 BPB`** (exp-pop `0.65024`), beating `k8_full_gentle_1ep` (`0.65456`) by **`-3.30 mBPB`** at `1.00ep` (**new `1.00ep` Quartz record**, `Q4-Q1 = +0.686`, `ORACLE = 0.55786`, `Table F` `fallbacks=0`). |
| **Track C Combined Synthesis (`CarbonJFB <1.0x Bwd` + Zero-Param `Seed/EMA` Readout)** | **MEASURED (+28.19 mBPB vs K=8 Gentle)** | **`1.00ep` (`track_c_seed25_mb1_1ep`, `375.7s`):** **`0.67164 BPB`** (`+17.08 mBPB` vs `K=8` Gentle in `-22%` WC, exp-pop `0.67039`, **`Q4-Q1 = +0.825`**). **Strict-Gate `Iso-WC` (`track_c_isoWC`, `4065` steps, `483.4s`):** **`0.68275 BPB`** (`Q4-Q1 = +0.916`, `0.9584x` trained BFP8). Interaction-resolved **`track_c_seed25_mb1_isoWC`** (`4132` steps, `485.5s`, `0.8606x` FLOPs, `0.6935x` BF16 / `1.0050x` eager BFP8 @ `anc=16`) reaches **`0.66048 BPB`** (exp-pop **`0.65923`**, `Q4-Q1 = +0.491`, `ORACLE = 0.54846`, `Table F` `fallbacks=0`), beating `EXP-0133` `S1 k=3 Iso-WC` (`0.66062`, `Q4-Q1=0.000`) and Std 6L Transformer (`0.66940`, `-8.93 mBPB`). |
| **`D=1024` (`90.230M` / `84.463M` Active) Same-Precision Scaling Proof (`B=16` & `B=32`)** | **PASS** | Same-precision `< 1.00x` `bwd_ms / fwd_ms` improves even further at `D=1024` (`90.230M`): **`0.9799x`** (`B=16`) and **`0.9461x`** (`B=32`) for `triad_0x85 (anc=16)` (full matrix in Section 3.3). |

---

## 2. First-Principles Theory & Mechanism Design

### 2.1 Track A — Why Token Dropping & Tail Truncation Fail, and How `CarbonJFB` Solves Sub-1.0x Selective Backprop

Prior experiments on Project Quartz v0.8 exposed two complementary failure modes for selective backpropagation through weight-shared contractive recurrent ticks (`k = 0..K_max-1`):
1. **Token-level `Delta-CE` filtering (`DualBudget-B`, EXP-0134) removes contractive stabilization:** Dropping settled (small-`Delta-CE`) tokens on `k = 3..7` biases shared MoE/ODE parameter updates exclusively toward high-displacement tokens, inflating `settle` `8.1x` (`0.109 -> 0.886 -> 1.255`) until gradients explode (`g -> 4.36e10`).
2. **Prefix-only tail truncation (`S1 k=3` / `S5 k=5`, EXP-0133) collapses adaptive depth:** Never backpropagating through terminal ticks `k = 5..7` leaves late-tick Crystal-FiLM, Stage-2 Episodic Readout, and expected-pop halting uncalibrated (`Table A` diverges upward from `0.663 BPB` at `k=4` to `0.965 BPB` at `k=8`, collapsing `Q4 - Q1` to `0.000..+0.069`).

**`CarbonJFB` (`--sel-bwd-mode carbon_jfb`)** resolves both failure modes simultaneously via **100%-token, terminal-anchored sparse Jacobian-Free / contractive-bridge backpropagation**:
- **Every token stays active (`100%` token coverage, `0` bucket switches):** Settled tokens are never dropped, preserving contractive ODE pressure (`settle ~ 0.12-0.15`, matching Full-BPTT) and `100%` TT-Metal trace residency.
- **3-Tick Structural / Cyclic Sub-Sampling (`3` of `8` ticks on non-anchor steps):**
  - `terminal_3tick` (`{0, 1 + (v mod 6), 7}`): Always executes full backward on **`k = 0`** (`Tape_1` residual KV writer + Stage-0 EchoBinder/ShortConv4/Embed grounding) and **`k = 7`** (terminal Stage-2 readout carrying `~92%` of `(1 - alpha_final) * p_pop + alpha_final` CE mass under gentle halting, plus `Tape_2` KV adjoint injection), while deterministically cycling one intermediate tick `k_mid in {1..6}` across steps.
  - `triad_0x85` (`custom_mask = 0x85`, `{0, 2, 7} = {k_bind - 1, k_bind2 - 1, K_max - 1}`): Places its 3 active backward ticks at the exact structural boundaries of Quartz's 3 episodic stages — Stage-0 `Tape_1` writer (`k=0`), Stage-1 `Tape_2` writer + first haltable tick (`k=2`), and Stage-2 terminal readout (`k=7`).
- **Skipped-Tick Contractive State Bridge, Zero-Waste Forward `save_dl` Gating & Causal `100%` CE Loss-Mass Conservation (`--jfb-mass-beta`):** On skipped ticks `k notin M_t`, forward skips materializing `[BT, V]` `dl_chunks` (`_jfb_skip_k`), while backward propagates the accumulated state adjoint via `d_z_hist[k] += alpha_jfb * d_z_hist[k+1]` (plus exact Cross-Tick AttnRes projection drain when `ds_live[k]` is active) without unrolling the `MoE` + `EpisodicRead` + `LM-Head` backward GEMMs. Crucially, under WSD `alpha_final` decay (`0.35 -> 0.05` after step `800`), naive sparse tick sampling (`--jfb-mass-beta 0.0`) drops `~42%` of per-token CE probability mass (`p_pop` on skipped Stage-2 ticks `3..6`). Our V7 causal Stage-2 survival mass conservation (`sb_compute_tick_w_ce`, `osai_quartz_v8_tt.cpp:25861`; `RefQuartzV8`, `tt_engine_v8.zig:2368`) blends each active Stage-2 tick (`k >= k_s2`, where `k_s2 = k_bind2` if an earlier LM tick is active and `k_s2 = halt_k0` otherwise) with `(w_s2 / n_s2_act) = ((1 - alpha_final) * S[k_s2] + alpha_final) / n_s2_act`. Since `p_pop[2] + S[3] = S[2] = 1.0`, the total CE loss mass across active ticks telescopes identically to `1.0000` at `beta_m = 1.0` while reading strictly causal `k_s2 <= k` tensors in single-pass fused forward `save_dl`.
- **Honest Periodic Full-BPTT Anchors (`--anchor-full-every 16` or `24`):** Every `P`-th step runs exact `K=8` Full-BPTT (`6.25%` at `P=16`, `4.17%` at `P=24`), calibrating all tick-specific multipliers while keeping the period-averaged `bwd_ms / fwd_ms` strictly `< 1.00x` in both `BFP8_B/HiFi2` and `BF16/HiFi4`.

### 2.2 Track B — Zero-Parameter Seed-Grounded Trajectory EMA Readout (`--readout-ema 0.35 --seed-skip-gamma 0.25`)

In EXP-0133 `k8_full_gentle_1ep`, per-token `ORACLE_MIN_CE` reached `0.53371 BPB` vs `0.65456 BPB` actual (`120.85 mBPB` gap). Diagnosing per-tick readouts showed two coupled bottlenecks: (a) reading logits solely from the instantaneous final state `RMSNorm(z_{k+1}) * out_gain` exposes predictions to late-tick oscillatory overshoot across weight-shared MoE steps, and (b) applying causal EMA smoothing alone (`--readout-ema 0.35`, `-1.31 mBPB` in `600`-step probe) drags early ticks (`k=3, 4`) and attenuates 1-hop lexical gradient flow back to `z_0`.

Combining **Track B2 (`--seed-skip-gamma 0.25`)** + **Track B1 (`--readout-ema 0.35`)** adds **zero parameters (`0` extra weights)** and **zero cross-token state (`0` streaming skew)**:
```math
\tilde{r}_k = \bigl(\operatorname{RMSNorm}(z_{k+1}) + \gamma_s \, u_0\bigr) \odot g_{\text{out}} \quad (k \ge k_{\text{halt},0}), \qquad
h_{\text{out}, k} = \begin{cases} \tilde{r}_k, & k = k_{\text{halt},0} \\ (1 - \beta_{\text{ro}})\,\tilde{r}_k + \beta_{\text{ro}}\,h_{\text{out}, k-1}, & k > k_{\text{halt},0} \end{cases}
```
where $u_0 = \operatorname{RMSNorm}(z_0)$ is already cached in `ticks[0].u_cur` for Cross-Tick AttnRes. Because $r_{\text{seed}} = \gamma_s u_0 \odot g_{\text{out}}$ is constant across $k \ge k_{\text{halt},0}$, the EMA recurrence satisfies $h_{\text{out}, k} = r_{\text{seed}} + \operatorname{EMA}_{\beta_{\text{ro}}}(\operatorname{RMSNorm}(z_{j+1}) \odot g_{\text{out}})$: lexical/EchoBinder identity is preserved undamped from `k=3` onward (`-85.2 mBPB` at `k=3` in controlled probes), late-tick semantic refinements are variance-reduced across the trajectory, and `z_0` receives a direct 1-hop readout highway gradient, cutting MoE capacity overflows by **`-34.8%`**!

---

## 3. Strict Same-Precision Timing & FLOPs Matrix (`trace=0` Burst Profiler)

Every `--profile-sel` measurement below executes inside `osai_quartz_v8_tt_profile_step` (`osai_quartz_v8_tt.cpp:31883`) with:
- **Identical forward & backward precision** (`BFP8_B/HiFi2` on both passes, and `BF16/HiFi4` on both passes);
- **`separate_dl_in_fwd = 1`:** Forward disables fused `save_dl` so 100% of backward LM-head + softmax-CE gradient work (`dl`) is charged honestly to `bwd_ms` (never hidden in `fwd_ms`);
- **Exact integer anchor-period averaging:** When `anchor_full_every = P > 0`, `bench_iters` is rounded to an exact multiple of `P` so `1/P` full `K=8` anchor steps and `(P-1)/P` `CarbonJFB` steps are timed together;
- **Zero-LR AdamW step timing (`opt_ms`):** Full device AdamW kernel runs with `lr = 0.0` so optimizer overhead is timed without mutating weights across benchmark iterations.

### 3.1 Hero `D=256` (`8.110M` Total / `5.489M` Active, `B=32, T=512`) — Init State (`BFP8_B/HiFi2` & `BF16/HiFi4`)

| Config | Prec (`fwd=bwd`) | `fwd_ms` | `bwd_ms` | `opt_ms` | `total_ms` | `bwd/fwd` (ms) | `fwd_MF` | `bwd+ov_MF` | `b/f_F` (FLOPs) | `tok/s` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `k8_none` (Full-BPTT `K=8`) | `BFP8/HIFI2` | `56.99` | `110.80` | `7.84` | `175.62` | `1.9443x` | `29.16` | `58.33` | `2.0000x` | `93,290` |
| `k4_none` (Full-BPTT `K=4`) | `BFP8/HIFI2` | `31.19` | `57.50` | `5.63` | `94.32` | `1.8437x` | `13.21` | `26.41` | `2.0000x` | `173,712` |
| `s1_k3_head` (`{0,1,2}`, `Q4-Q1=0`) | `BFP8/HIFI2` | `56.97` | `51.55` | `2.05` | `110.57` | **`0.9049x`** | `29.16` | `18.43` | **`0.6320x`** | `148,177` |
| **`jfb_det1_anc0`** (`{7}` detached, `anc=0`) | `BFP8/HIFI2` | `56.96` | `13.52` | `0.90` | `71.39` | **`0.2373x`** | `29.16` | `7.96` | **`0.2730x`** | `229,512` |
| **`jfb_det1_anc4`** (`{7}` + `25%` Full `K=8`) | `BFP8/HIFI2` | `56.97` | `38.56` | `2.13` | `97.66` | **`0.6768x`** | `29.16` | `20.55` | **`0.7048x`** | `167,772` |
| **`jfb_det1_anc3`** (`{7}` + `33.3%` Full `K=8`) | `BFP8/HIFI2` | `56.96` | `45.74` | `2.23` | `104.94` | **`0.8030x`** | `29.16` | `24.75` | **`0.8487x`** | `156,129` |
| **`jfb_stage2_1_anc3`** (`{4..7}` + `33.3%` Full `K=8`) | `BFP8/HIFI2` | `56.97` | `46.64` | `2.19` | `105.80` | **`0.8185x`** | `29.16` | `24.75` | **`0.8487x`** | `154,861` |
| `jfb_term3_anc0` (`{0,k_m,7}`, `anc=0`) | `BFP8/HIFI2` | `56.97` | `52.05` | `2.11` | `111.13` | **`0.9137x`** | `29.16` | `22.18` | **`0.7607x`** | `147,435` |
| `jfb_term3_anc24` (`{0,k_m,7}`, `anc=24`) | `BFP8/HIFI2` | `56.96` | `54.47` | `2.19` | `113.62` | **`0.9562x`** | `29.16` | `23.66` | **`0.8113x`** | `144,201` |
| `jfb_term3_anc16` (`{0,k_m,7}`, `anc=16`) | `BFP8/HIFI2` | `56.97` | `55.94` | `2.25` | `115.15` | **`0.9819x`** | `29.16` | `24.31` | **`0.8336x`** | `142,281` |
| `jfb_triad085_anc0` (`{0,2,7}`, `anc=0`) | `BFP8/HIFI2` | `56.97` | `53.27` | `2.61` | `112.85` | **`0.9351x`** | `29.16` | `22.88` | **`0.7846x`** | `145,183` |
| `jfb_triad085_anc16` (`{0,2,7}`, `anc=16`) | `BFP8/HIFI2` | `56.98` | `56.54` | `2.36` | `115.88` | **`0.9923x`** | `29.16` | `25.10` | **`0.8606x`** | `141,383` |
| **`jfb_endpoint081_anc6`** (`{0,7}`, `anc=6`) | `BFP8/HIFI2` | `56.96` | `53.15` | `2.45` | `112.57` | **`0.9332x`** | `29.16` | `22.18` | **`0.7607x`** | `145,549` |
| `jfb_term2_bm1_anc0` *(neg: `br_mode=1`)* | `BFP8/HIFI2` | `56.98` | `59.69` | `2.11` | `118.78` | `1.0476x` | `29.16` | `27.01` | **`0.9262x`** | `137,941` |
| `k8_none` (Full-BPTT `K=8`) | `BF16/HIFI4` | `254.90` | `391.92` | `2.21` | `649.03` | `1.5376x` | `29.16` | `58.33` | `2.0000x` | `25,244` |
| `k4_none` (Full-BPTT `K=4`) | `BF16/HIFI4` | `114.89` | `183.03` | `2.86` | `300.78` | `1.5931x` | `13.21` | `26.41` | `2.0000x` | `54,473` |
| `s1_k3_head` (`{0,1,2}`, `Q4-Q1=0`) | `BF16/HIFI4` | `252.88` | `137.03` | `2.47` | `392.38` | **`0.5419x`** | `29.16` | `18.43` | **`0.6320x`** | `41,756` |
| **`jfb_det1_anc0`** (`{7}` detached, `anc=0`) | `BF16/HIFI4` | `254.23` | `51.78` | `0.76` | `306.76` | **`0.2037x`** | `29.16` | `7.96` | **`0.2730x`** | `53,409` |
| **`jfb_det1_anc4`** (`{7}` + `25%` Full `K=8`) | `BF16/HIFI4` | `254.90` | `139.70` | `1.97` | `396.57` | **`0.5480x`** | `29.16` | `20.55` | **`0.7048x`** | `41,315` |
| **`jfb_det1_anc3`** (`{7}` + `33.3%` Full `K=8`) | `BF16/HIFI4` | `254.36` | `165.58` | `1.42` | `421.36` | **`0.6510x`** | `29.16` | `24.75` | **`0.8487x`** | `38,883` |
| **`jfb_stage2_1_anc3`** (`{4..7}` + `33.3%` Full `K=8`) | `BF16/HIFI4` | `254.49` | `168.22` | `1.63` | `424.34` | **`0.6610x`** | `29.16` | `24.75` | **`0.8487x`** | `38,611` |
| `jfb_term3_anc0` (`{0,k_m,7}`, `anc=0`) | `BF16/HIFI4` | `254.83` | `161.67` | `2.52` | `419.02` | **`0.6344x`** | `29.16` | `22.18` | **`0.7607x`** | `39,101` |
| `jfb_term3_anc24` (`{0,k_m,7}`, `anc=24`) | `BF16/HIFI4` | `255.08` | `171.67` | `3.19` | `429.95` | **`0.6730x`** | `29.16` | `23.66` | **`0.8113x`** | `38,107` |
| `jfb_term3_anc16` (`{0,k_m,7}`, `anc=16`) | `BF16/HIFI4` | `254.82` | `175.28` | `2.16` | `432.26` | **`0.6878x`** | `29.16` | `24.31` | **`0.8336x`** | `37,903` |
| `jfb_triad085_anc0` (`{0,2,7}`, `anc=0`) | `BF16/HIFI4` | `254.31` | `161.94` | `1.50` | `417.76` | **`0.6368x`** | `29.16` | `22.88` | **`0.7846x`** | `39,219` |
| `jfb_triad085_anc16` (`{0,2,7}`, `anc=16`) | `BF16/HIFI4` | `254.91` | `178.56` | `3.02` | `436.49` | **`0.7005x`** | `29.16` | `25.10` | **`0.8606x`** | `37,536` |
| **`jfb_endpoint081_anc6`** (`{0,7}`, `anc=6`) | `BF16/HIFI4` | `255.20` | `163.28` | `3.30` | `421.78` | **`0.6398x`** | `29.16` | `22.18` | **`0.7607x`** | `38,845` |
| `jfb_term2_bm1_anc0` (`br_mode=1`) | `BF16/HIFI4` | `254.79` | `244.24` | `3.50` | `502.53` | **`0.9586x`** | `29.16` | `27.01` | **`0.9262x`** | `32,603` |

### 3.2 Hero `D=256` (`8.110M`) — Trained Checkpoints (`step3_trained_d256_profile.jsonl`)

| Trained Checkpoint & Mode | Prec (`fwd=bwd`) | `fwd_ms` | `bwd_ms` | `opt_ms` | `total_ms` | `bwd/fwd` (ms) | `fwd_MF` | `bwd+ov_MF` | `b/f_F` (FLOPs) | `tok/s` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `track_a_isoWC_trained` (`anc=16`) | `BFP8/HIFI2` | `56.92` | `56.53` | `2.77` | `116.21` | **`0.9932x`** | `29.16` | `25.10` | **`0.8606x`** | `140,981` |
| `track_c_isoWC_trained` (`anc=16`) | `BFP8/HIFI2` | `58.41` | `55.98` | `1.71` | `116.10` | **`0.9584x`** | `29.17` | `25.11` | **`0.8608x`** | `141,119` |
| `track_a_isoWC_trained` (`anc=16`) | `BF16/HIFI4` | `254.50` | `178.08` | `3.47` | `436.05` | **`0.6997x`** | `29.16` | `25.10` | **`0.8606x`** | `37,573` |
| `track_c_isoWC_trained` (`anc=16`) | `BF16/HIFI4` | `255.86` | `180.05` | `3.01` | `438.93` | **`0.7037x`** | `29.17` | `25.11` | **`0.8608x`** | `37,328` |
| `track_c_seed25_mb1_isoWC_trained` (`anc=16`) | `BFP8/HIFI2` | `57.76` | `58.05` | `3.39` | `119.20` | `1.0050x` | `29.17` | `25.10` | **`0.8606x`** | `137,446` |
| `track_c_seed25_mb1_isoWC_trained` (`anc=16`) | `BF16/HIFI4` | `254.81` | `176.70` | `1.40` | `432.91` | **`0.6935x`** | `29.17` | `25.10` | **`0.8606x`** | `37,846` |

### 3.3 Large `D=1024` (`90.230M` Total / `84.463M` Active, `W=128, d_exp=1280, H_ep=16`) Scaling Proof (`step4_d1024_scaling_profile.jsonl`)

| Batch & Config | Prec (`fwd=bwd`) | `fwd_ms` | `bwd_ms` | `opt_ms` | `total_ms` | `bwd/fwd` (ms) | `fwd_MF` | `bwd+ov_MF` | `b/f_F` (FLOPs) | `tok/s` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B=16` `b16_k8_full` (`anc=0`) | `BFP8/HIFI2` | `104.57` | `194.66` | `10.75` | `309.99` | `1.8615x` | `297.91` | `595.83` | `2.0000x` | `26,427` |
| `B=16` `b16_k4_full` (`anc=0`) | `BFP8/HIFI2` | `57.20` | `101.88` | `10.28` | `169.35` | `1.7812x` | `151.32` | `302.63` | `2.0000x` | `48,372` |
| `B=16` `b16_s1_k3` (`anc=0`) | `BFP8/HIFI2` | `104.55` | `88.31` | `11.82` | `204.68` | **`0.8447x`** | `297.91` | `229.33` | **`0.7698x`** | `40,023` |
| `B=16` `b16_jfb_term3_anc16` (`anc=16`) | `BFP8/HIFI2` | `104.54` | `94.74` | `9.28` | `208.56` | **`0.9063x`** | `297.91` | `265.78` | **`0.8921x`** | `39,278` |
| `B=16` `b16_jfb_det1_anc0` (`anc=0`) | `BFP8/HIFI2` | `104.55` | `24.03` | `7.41` | `135.98` | **`0.2298x`** | `297.91` | `73.23` | **`0.2458x`** | `60,243` |
| `B=16` `b16_jfb_det1_anc3` (`anc=3`) | `BFP8/HIFI2` | `104.58` | `80.81` | `8.78` | `194.17` | **`0.7728x`** | `297.91` | `247.43` | **`0.8306x`** | `42,189` |
| `B=16` `b16_track_c_winner` (`anc=16`) | `BFP8/HIFI2` | `107.61` | `105.45` | `13.56` | `226.62` | **`0.9799x`** | `297.94` | `268.97` | **`0.9028x`** | `36,149` |
| `B=32` `b32_k8_full` (`anc=0`) | `BFP8/HIFI2` | `179.09` | `332.32` | `11.36` | `522.77` | `1.8556x` | `297.91` | `595.83` | `2.0000x` | `31,341` |
| `B=32` `b32_k4_full` (`anc=0`) | `BFP8/HIFI2` | `99.21` | `175.43` | `9.81` | `284.45` | `1.7683x` | `151.32` | `302.63` | `2.0000x` | `57,599` |
| `B=32` `b32_s1_k3` (`anc=0`) | `BFP8/HIFI2` | `179.07` | `150.62` | `11.91` | `341.61` | **`0.8411x`** | `297.91` | `229.33` | **`0.7698x`** | `47,962` |
| `B=32` `b32_jfb_term3_anc16` (`anc=16`) | `BFP8/HIFI2` | `179.08` | `163.77` | `9.29` | `352.13` | **`0.9145x`** | `297.91` | `265.78` | **`0.8921x`** | `46,528` |
| `B=32` `b32_jfb_det1_anc0` (`anc=0`) | `BFP8/HIFI2` | `179.71` | `43.58` | `9.69` | `232.98` | **`0.2425x`** | `297.91` | `73.23` | **`0.2458x`** | `70,325` |
| `B=32` `b32_jfb_det1_anc3` (`anc=3`) | `BFP8/HIFI2` | `179.11` | `136.81` | `9.00` | `324.92` | **`0.7638x`** | `297.91` | `247.43` | **`0.8306x`** | `50,425` |
| `B=32` `b32_track_c_winner` (`anc=16`) | `BFP8/HIFI2` | `184.95` | `174.98` | `10.85` | `370.77` | **`0.9461x`** | `297.94` | `268.97` | **`0.9028x`** | `44,189` |

---

## 4. Controlled `600`-Step Probe Ablations & Honest Negative Findings (`524,288` Val Tokens)

| Probe Run | Key Config (`B=32, T=512`, `BFP8_B/HiFi2`) | Warmup | `val_bpb` (`disc`) | `tk` | `Q4-Q1` | `set` | `ovf` | `b/f_F` | Scientific Finding |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `probe_base_k8_600` | Full-BPTT `K=8` gentle (`lr=2.2e-3`) | `48` | `0.81899` (`0.82082`) | `7.856` | `+0.299` | `0.1483` | `0.0696` | `2.000x` | 1.0x Full-BPTT reference (`160.7 ms/step`) |
| `probe_trackB1_ema35_600` | Full-BPTT + `--readout-ema 0.35` | `48` | `0.81768` (`0.81949`) | `7.861` | `+0.294` | `0.1192` | `0.0573` | `2.000x` | Track B1 alone: `-1.31 mBPB`, `-19.6%` `set`, `-28.8 mBPB` oracle gap |
| `probe_v5_trackB_ema35_seed25_w48_600` | **Full-BPTT + `--readout-ema 0.35 --seed-skip-gamma 0.25`** | `48` | `0.80789` (`0.80968`) | `7.846` | `+0.322` | `0.1295` | `0.0454` | `2.000x` | **Track B1+B2 winner: `-11.10 mBPB` (`0.80789`), `-34.8%` MoE `ovf`, `Q4-Q1=+0.322`** |
| `probe_trackB2_any20_600` | Full-BPTT + `--anytime-lambda 0.20 --tape2-ground-mult 2.5` | `48` | `0.82247` (`0.82238`) | `4.646` | `+0.550` | `0.2436` | `0.0295` | `2.000x` | Honest negative: early-tick anytime CE pulls `tk -> 4.65` (`+3.48 mBPB` worse) |
| `probe_trackB12_combo_600` | Full-BPTT + `ema=0.35 + anytime=0.20` | `48` | `0.82053` (`0.82064`) | `4.936` | `+0.404` | `0.2048` | `0.0271` | `2.000x` | Honest negative: `anytime=0.20` overrides gentle depth (`tk=4.94`, `Q4-Q1=+0.089`) |
| `probe_trackA_anc8_600` | `stratified_2tick` (`mass_beta=0.85, anc=8`) | `48` | `0.91600` (`0.91612`) | `4.930` | `+0.094` | `0.2577` | `0.0317` | `0.739x` | Honest negative: skipping `k=0,7` + `mass_beta=0.85` collapses `tk=4.93, Q4-Q1=+0.094` |
| `probe_trackA_anc12_600` | `stratified_2tick` (`mass_beta=0.85, anc=12`) | `48` | `0.90822` (`0.90834`) | `4.942` | `+0.090` | `0.2732` | `0.0219` | `0.679x` | Honest negative: `0.679x` FLOPs (`160k tok/s`), but `tk=4.94, Q4-Q1=+0.090` |
| `probe_v4_trackA_s3tk_hm1_anc0_600` | `stratified_3tick` (`mass_beta=0.90, hm=1, anc=0`) | `160` | `0.85862` (`0.85897`) | `4.428` | `+0.230` | `0.3645` | `0.0215` | `0.698x` | Honest negative: `0.894x` BFP8 ms (`155.2k tok/s`), but `mass_beta=0.90` flattens `k=5..8` (`tk=4.43`) |
| `probe_v5_trackA_term3_hm1_anc24_w48_600` | **`terminal_3tick` (`{0,k_m,7}`, `a=1.0, hm=1, anc=24`)** | `48` | `0.85189` (`0.85363`) | `7.851` | `+0.342` | `0.1473` | `0.1042` | `0.811x` | **Sub-1x (`0.956x` BFP8 / `0.673x` BF16), `tk=7.85`, `Q4-Q1=+0.342` (> Full-BPTT!), `149.7k tok/s`** |
| `probe_v6b_term3_a055_bm10_anc16_lr22e4_w48_600` | `terminal_3tick` (`a=0.55, bm=1.0, anc=16`) | `48` | `0.85132` (`0.85293`) | `7.875` | `+0.184` | `0.1298` | `0.0553` | `0.837x` | Lower `jfb_alpha=0.55` cuts `ovf` (`0.055`), but lowers `Q4-Q1` (`+0.184`) |
| `probe_v6a_term3_a055_bm22_anc16_lr22e4_w48_600` | `terminal_3tick` (`a=0.55, bm=2.2, anc=16`) | `48` | `0.85395` (`0.85560`) | `7.854` | `+0.328` | `0.1355` | `0.0880` | `0.837x` | Restores `Q4-Q1=+0.328` & `g=0.355`, same `0.854 BPB` |
| `probe_v6c_term3_a065_bm20_anc16_lr30e4_w48_600` | `terminal_3tick` (`a=0.65, bm=2.0, lr=3.0e-3, anc=16`) | `48` | `0.84359` (`0.84538`) | `7.869` | `+0.287` | `0.1892` | `0.1125` | `0.837x` | Higher LR cuts `-8.3 mBPB` (`0.84359`), kept `lr=2.2e-3` in `1.00ep` for zero LR confound |
| `probe_v7a_triad085_a065_anc16_lr22e4_w48_600` | `triad_0x85` (`{0,2,7}`, `a=0.65, hm=1, anc=16`) | `48` | `0.84028` (`0.84198`) | `7.917` | `+0.132` | `0.1095` | `0.0432` | `0.860x` | 100% `Tape_2` writer coverage cuts `-11.6 mBPB` (`0.84028`) & `ovf=0.043`, `Q4-Q1=+0.132` @ 600 |
| `probe_v7b_triad085_a10_anc16_lr22e4_w48_600` | `triad_0x85` (`{0,2,7}`, `a=1.0, hm=1, anc=16`) | `48` | `0.84160` (`0.84328`) | `7.897` | `+0.205` | `0.1226` | `0.0796` | `0.860x` | Sub-1x (`0.992x` BFP8 / `0.700x` BF16), `0.84160 BPB`, `149.9k tok/s` |
| `probe_v8a_term1_anc3_w48_600` | `terminal_1tick` (`{7}` detached + `33.3%` Full `K=8`, `mb=0, anc=3`) | `48` | `0.90203` (`0.90386`) | `7.862` | `+0.301` | `0.1495` | `0.0597` | `0.848x` | Honest negative: skipping sparse lookup tables (`EMBED_IN/ENGRAM/PRE`) on `2/3` of batches + `mb=0` loses `83 mBPB` |
| `probe_v8b_stage2_1_anc3_w48_600` | `stage2_1tick` (`{4..7}` detached + `33.3%` Full `K=8`, `mb=0, anc=3`) | `48` | `0.90800` (`0.90810`) | `5.157` | `+0.082` | `0.2893` | `0.0347` | `0.848x` | Honest negative: `mb=0` drops `90%+` CE mass on ticks `4..6` |
| `probe_v9a_mask081_mb1_anc6_w48_600` | **`endpoint_0x81` (`{0,7}`, `a=0.65, mb=1.0, hm=1, anc=6`)** | `48` | `0.86726` (`0.86903`) | `7.864` | `+0.343` | `0.2091` | `0.1015` | `0.759x` | **100%-batch `EchoBinder/Table` updates + `100%` CE mass conservation (`mb=1.0`) + `16.7%` Full `K=8` anchors** |
| `probe_v9b_triad085_mb1_anc16_w48_600` | **`triad_0x85` (`{0,2,7}`, `a=0.65, mb=1.0, hm=1, anc=16`)** | `48` | `0.83895` (`0.84058`) | `7.913` | `+0.131` | `0.1207` | `0.0527` | `0.860x` | **3-stage boundary `{0,2,7}` + exact `100%` CE mass conservation (`mb=1.0`)** |
| `probe_v9c_term1_mb1_anc3_w48_600` | `terminal_1tick` (`{7}` detached, `mb=1.0, hm=1, anc=3`) | `48` | `0.90754` (`0.90945`) | `7.851` | `+0.335` | `0.1331` | `0.0410` | `0.848x` | Isolates `mb=1.0` mass conservation on detached 1-tick (`anc=3`) |

*Confound Audit Note:* Waves 2-4 probes (`probe_v2_*`, `probe_v3_*`, `probe_v4_*`, all preserved in `results.json`) initially inherited default `--warmup 160` (`26.7%` of `600` steps) vs Wave 1's `--warmup 48` (`8.0%`), shifting `600`-step losses by `~+12 mBPB`. Catching this and re-running Wave 5-7 with matched `--warmup 48` cleanly isolated the `-11.10 mBPB` Track B gain (`0.80789` vs `0.81899`). All `3200`-step (`1.00ep`) and `isoWC` runs use the exact EXP-0133 `--warmup 160 --lr 2.2e-3` hyperparameters.

---

## 5. Full `52.43M`-Token (`1.00ep`) & Iso-Wallclock (`~485s`) Production Results (`1,048,575` Held-Out Val Tokens)

Note: Following EXP-0133, the primary `val_bpb` column reports **discrete-pop (`pop_th=0.50`) BPB** (`expected-pop BPB` shown in parentheses), evaluated over all `1,048,575` active validation tokens (`--eval-batches 0 --eval-proofs`). *Engine Timing Provenance (`EXP-0134 README.md:116`):* EXP-0134's `kWinAttnNullBwdP1` `4a/4b` correctness fix + `kAccum8` raised `D=256` Hero `K=8` Full-BPTT `1.00ep` step time from `151.10 ms` (`483.5s` in EXP-0133) to `164.2-166.6 ms` (`525-533s` in EXP-0134/EXP-0135) while accelerating `D=1024` `1.79x`. Targeting `~485.0s` for `track_a_isoWC` and `track_c_isoWC` matches EXP-0133's historical `483.5-494.6s` Iso-Wallclock window directly (an additional `~48s` wallclock handicap relative to post-EXP-0134 `1.00ep` Full-BPTT).

| Run | Steps (`ep`) | `ms/step` | `tok/s` | `WC (s)` | `dyn_PFLOP` (`b/f_F`) | `val_bpb_disc` (`exp`) | `ORACLE` | `tk` | `Q1 -> Q4` (`Q4-Q1`) | `Table F` (`abs_diff`, `fb`) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | :--- | :--- |
| Std 6L Transformer (`6.622M`, ref) | `52.43M (1.00)` | — | — | — | — | `0.66940` | — | — | — | — |
| EXP-0133 `k8_full_1ep` (default ctrl) | `3200 (1.00)` | `152.51` | `107,428` | `488.0` | `4.5871` (`2.000x`) | `0.66212` (`0.66186`) | `0.56078` | `4.030` | `4.223 -> 3.993` (`-0.230`) | `PASS` (`8.98e-3`, fb=`0`) |
| EXP-0133 `s5_k5_pop1e2_gentle_1ep` | `3200 (1.00)` | `138.47` | `118,322` | `443.1` | `3.1301` (`1.047x`) | `0.66305` (`0.66277`) | `0.55004` | `3.973` | `3.928 -> 3.997` (`+0.069`) | `PASS` (`4.65e-3`, fb=`0`) |
| EXP-0133 `s1_k3_head_isoWC` (`<1x`) | `4427 (1.38)` | `106.91` | `153,246` | `473.3` | `3.4522` (`0.632x`) | `0.66062` (`0.66062`) | `0.59557` | `3.000` | `3.000 -> 3.000` (`0.000`) | `PASS` (`1.50e-2`, fb=`0`) |
| **EXP-0133 `k8_full_gentle_1ep` (Record 1ep)** | `3200 (1.00)` | `151.10` | `108,430` | `483.5` | `4.5871` (`2.000x`) | **`0.65456`** (`0.65376`) | `0.53371` | `7.569` | **`7.240 -> 7.746` (`+0.507`)** | `PASS` (`1.43e-2`, fb=`0`) |
| **EXP-0133 `k4_full_isoWC` (Steelman)** | `5815 (1.82)` | `85.06` | `192,622` | `494.6` | `3.7744` (`2.000x`) | **`0.63319`** (`0.63289`) | `0.58245` | `3.988` | `3.972 -> 3.999` (`+0.027`) | `PASS` (`1.01e-2`, fb=`0`) |
| EXP-0135 `track_a_term3_1ep` (Track A `term3`, `a=1.0, mb=0, anc=16`) | `3200 (1.00)` | `120.06` | `136,468` | `384.2` | `2.8100` (`0.838x`) | `0.69198` (`0.69081`) | `0.56584` | `7.715` | `7.575 -> 7.957` (`+0.381`) | `PASS` (`1.15e-02`, fb=`0`) |
| **EXP-0135 `track_a_triad085_1ep` (Track A `0x85`, `a=1.0, mb=0, anc=16`)** | `3200 (1.00)` | `116.07` | `141,153` | `371.4` | `2.8444` (`0.860x`) | **`0.68589`** (`0.68509`) | `0.57809` | `7.566` | **`6.978 -> 7.960` (`+0.982`)** | `PASS` (`7.50e-03`, fb=`0`) |
| EXP-0135 `track_a_triad085_mb1_1ep` (Track A `0x85`, `a=0.65, mb=1.0, anc=16`) | `3200 (1.00)` | `115.94` | `141,316` | `371.0` | `2.8444` (`0.860x`) | `0.67698` (`0.67595`) | `0.56554` | `7.678` | `7.466 -> 7.913` (`+0.447`) | `PASS` (`1.03e-02`, fb=`0`) |
| EXP-0135 `track_a_triad085_mb70_1ep` (Track A `0x85`, `a=1.0, mb=0.70, anc=16`) | `3200 (1.00)` | `115.69` | `141,615` | `370.2` | `2.8444` (`0.860x`) | `0.68810` (`0.68707`) | `0.58057` | `7.648` | **`7.167 -> 7.974` (`+0.807`)** | `PASS` (`1.90e-03`, fb=`0`) |
| **EXP-0135 `track_a_isoWC` (Track A `0x85`, `a=1.0, mb=0`, Iso-WC)** | `4179 (1.31)` | `115.90` | `141,359` | `484.4` | `3.7152` (`0.861x`) | **`0.67336`** (`0.67241`) | `0.56097` | `7.536` | **`6.982 -> 7.949` (`+0.967`)** | `PASS` (`1.29e-02`, fb=`0`) |
| EXP-0135 `track_a_mb1_isoWC` (Track A `0x85`, `a=0.65, mb=1.0`, Iso-WC) | `4183 (1.31)` | `116.07` | `141,153` | `485.5` | `3.7186` (`0.860x`) | `0.66420` (`0.66311`) | `0.55060` | `7.584` | `7.337 -> 7.782` (`+0.446`) | `PASS` (`7.84e-03`, fb=`0`) |
| **EXP-0135 `track_b_full_1ep` (Track B Full-BPTT `EMA+Seed`)** | `3200 (1.00)` | `166.58` | `98,355` | `533.1` | `4.5871` (`2.000x`) | **`0.65126`** (`0.65024`) | `0.55786` | `7.484` | **`7.043 -> 7.729` (`+0.686`)** | `PASS` (`4.30e-03`, fb=`0`) |
| EXP-0135 `track_c_1ep` (Track C `0x85 a=1.0, mb=0 + EMA+Seed`, 1ep) | `3200 (1.00)` | `119.32` | `137,308` | `381.8` | `2.8453` (`0.860x`) | `0.69495` (`0.69391`) | `0.61493` | `7.543` | **`7.051 -> 7.875` (`+0.824`)** | `PASS` (`1.10e-02`, fb=`0`) |
| **EXP-0135 `track_c_isoWC` (Track C `0x85 a=1.0, mb=0 + EMA+Seed`, Iso-WC)** | `4065 (1.27)` | `118.91` | `137,781` | `483.4` | `3.6151` (`0.861x`) | **`0.68275`** (`0.68171`) | `0.60021` | `7.506` | **`6.965 -> 7.881` (`+0.916`)** | `PASS` (`1.95e-02`, fb=`0`) |
| **EXP-0135 `track_c_seed25_mb1_1ep` (Track C `0x85 a=0.65, mb=1.0 + Seed`, 1ep)** | `3200 (1.00)` | `117.39` | `139,566` | `375.7` | `2.8446` (`0.860x`) | **`0.67164`** (`0.67039`) | `0.56454` | `7.569` | **`7.058 -> 7.883` (`+0.825`)** | `PASS` (`3.95e-03`, fb=`0`) |
| EXP-0135 `track_c_seed25_mb1_isoWC` (Track C `0x85 a=0.65, mb=1.0 + Seed`, Iso-WC) | `4132 (1.29)` | `117.50` | `139,434` | `485.5` | `3.6737` (`0.861x`) | `0.66048` (`0.65923`) | `0.54846` | `7.541` | `7.268 -> 7.759` (`+0.491`) | `PASS` (`5.69e-03`, fb=`0`) |

### 5.1 Per-Tick Uniform Scaling (`Table A` BPB) & Marginal `Delta-CE` (`Q1` vs `Q4`, `Table B`)

| Run | `k=3` | `k=4` | `k=5` | `k=6` | `k=7` | `k=8` | `Q4-Q1` | Marginal `Delta-CE` (`Q1` vs `Q4` across `k=3..7`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| EXP-0133 `s5_k5_pop1e2_gentle_1ep` | `0.9300` | `0.6633` | `0.6751` | `0.8106` | `0.9072` | `0.9651` | `+0.069` | Diverges on `k>=5`: `k5(Q4=-0.240) k6(Q4=-0.286)` |
| EXP-0133 `k8_full_gentle_1ep` | `1.3894` | `0.9067` | `0.7839` | `0.7098` | `0.6758` | `0.6553` | `+0.507` | `k4(Q1=-0.017,Q4=+0.549) k5(Q1=+0.024,Q4=+0.511)` |
| `track_a_term3_1ep` | `1.0845` | `0.8138` | `0.7876` | `0.7770` | `0.7537` | `0.6923` | `+0.381` | `k3(Q1=0.3416,Q4=1.2771) k4(Q1=0.0470,Q4=0.0717) k5(Q1=-0.0652,Q4=0.0517) k6(Q1=-0.0705,Q4=0.1994) k7(Q1=0.3463,Q4=0.0996)` |
| `track_a_triad085_1ep` | `0.9944` | `0.7498` | `0.7211` | `0.7294` | `0.7297` | `0.6867` | `+0.982` | `k3(Q1=0.5088,Q4=0.9961) k4(Q1=0.0636,Q4=0.1523) k5(Q1=0.0383,Q4=-0.0354) k6(Q1=0.0103,Q4=0.0718) k7(Q1=0.1009,Q4=0.1188)` |
| `track_a_triad085_mb1_1ep` | `1.1726` | `0.7304` | `0.7143` | `0.7207` | `0.7289` | `0.6770` | `+0.447` | `k3(Q1=0.5605,Q4=1.6797) k4(Q1=0.0070,Q4=0.1468) k5(Q1=0.0141,Q4=-0.0185) k6(Q1=-0.0400,Q4=0.0242) k7(Q1=0.2721,Q4=0.0506)` |
| `track_a_triad085_mb70_1ep` | `1.0285` | `0.7506` | `0.7221` | `0.7199` | `0.7336` | `0.6881` | `+0.807` | `k3(Q1=0.4792,Q4=1.2197) k4(Q1=0.1085,Q4=0.1101) k5(Q1=-0.0001,Q4=0.0433) k6(Q1=0.0520,Q4=-0.0322) k7(Q1=0.1067,Q4=0.1472)` |
| `track_a_isoWC` | `0.9858` | `0.7391` | `0.7143` | `0.7055` | `0.7332` | `0.6738` | `+0.967` | `k3(Q1=0.5460,Q4=0.9611) k4(Q1=0.0671,Q4=0.1239) k5(Q1=0.0560,Q4=0.0667) k6(Q1=0.0527,Q4=-0.1277) k7(Q1=0.0655,Q4=0.2328)` |
| `track_a_mb1_isoWC` | `1.1270` | `0.7113` | `0.7009` | `0.7179` | `0.7089` | `0.6639` | `+0.446` | `k3(Q1=0.5542,Q4=1.6693) k4(Q1=-0.0057,Q4=0.1228) k5(Q1=0.0489,Q4=-0.1480) k6(Q1=0.0049,Q4=0.0981) k7(Q1=0.1757,Q4=0.0600)` |
| `track_b_full_1ep` | `1.2302` | `0.8743` | `0.7377` | `0.6791` | `0.6575` | `0.6521` | `+0.686` | `k3(Q1=0.6094,Q4=1.1753) k4(Q1=0.0517,Q4=0.6821) k5(Q1=0.0272,Q4=0.3576) k6(Q1=0.0426,Q4=0.1513) k7(Q1=0.0212,Q4=0.0329)` |
| `track_c_1ep` | `0.8687` | `0.7519` | `0.7203` | `0.7128` | `0.7040` | `0.6953` | `+0.824` | `k3(Q1=0.2820,Q4=0.4492) k4(Q1=0.1354,Q4=0.0864) k5(Q1=0.0362,Q4=0.0265) k6(Q1=0.0260,Q4=0.0684) k7(Q1=0.0290,Q4=0.0754)` |
| `track_c_isoWC` | `0.8767` | `0.7457` | `0.7066` | `0.7039` | `0.6976` | `0.6840` | `+0.916` | `k3(Q1=0.3818,Q4=0.4366) k4(Q1=0.1771,Q4=0.0998) k5(Q1=0.0485,Q4=-0.0371) k6(Q1=0.0293,Q4=0.0344) k7(Q1=0.0246,Q4=0.1459)` |
| `track_c_seed25_mb1_1ep` | `1.1103` | `0.7136` | `0.7014` | `0.6965` | `0.7160` | `0.6712` | `+0.825` | `k3(Q1=0.4851,Q4=1.7023) k4(Q1=-0.0096,Q4=0.0941) k5(Q1=0.0097,Q4=0.0485) k6(Q1=-0.0792,Q4=-0.0286) k7(Q1=0.2028,Q4=0.1127)` |
| `track_c_seed25_mb1_isoWC` | `1.0606` | `0.6949` | `0.6904` | `0.6899` | `0.7129` | `0.6602` | `+0.491` | `k3(Q1=0.4224,Q4=1.6762) k4(Q1=-0.0032,Q4=0.0254) k5(Q1=0.0014,Q4=0.0285) k6(Q1=-0.0445,Q4=-0.0579) k7(Q1=0.1684,Q4=0.1653)` |

### 5.2 Mechanistic Diagnosis from Full `1.00ep` Ablations (`triad_0x85` `2x2` & `Table A` Sub-Circuit Exposure)

1. **Contractive Eigenvalue Matching (`jfb_alpha = 0.65`) + Causal Mass Conservation (`jfb_mass_beta = 1.0`):** Across full `3200`-step (`1.00ep`) `triad_0x85` runs, `(alpha=1.00, mb=0.00)` reached `0.68589 BPB` (`Q4-Q1 = +0.982`, `ovf ~ 0.11`) and `(alpha=1.00, mb=0.70)` reached `0.68810 BPB` (`Q4-Q1 = +0.807`, `ovf ~ 0.13`), whereas **`(alpha=0.65, mb=1.00)` (`track_a_triad085_mb1_1ep`) jumped `-8.91 mBPB` to `0.67698 BPB`** while cutting MoE capacity overflow by **`-61%` (`ovf = 0.047`)**. Because Quartz's contractive ODE step $z_{k+1} = (1 - g_k)z_{\text{mem}, k} + g_k \tilde{c}_k$ operates at mean gate $\bar{g}_k \approx 0.30\text{--}0.35$, setting $\alpha_{\text{jfb}} = 0.65 \approx 1 - \bar{g}_k$ matches the true per-tick state Jacobian eigenvalue across skipped ticks without over-driving early-tick router logits. Because our pre-registered Track A selector (`Q4 - Q1 >= +0.50`) strictly enforced the `+0.50` unigram-quartile threshold without relaxation, `track_a_triad085_1ep` (`Q4 - Q1 = +0.982`) was selected automatically for `track_a_isoWC` and `track_c_*` (while `track_a_triad085_mb1_1ep` had `Q4 - Q1 = +0.447` on unigram quartiles and `+0.94` ticks on `Table C` surprise quartiles).
2. **Why Fixed-Mask `< 1.00x` Selective Backprop Has an Honest `1.00ep` Gap vs. `8/8`-Tick Full-BPTT at `D=256`:** Inspecting `Table A` (`track_a_triad085_mb1_1ep` vs `track_b_full_1ep`) isolates the exact structural cause: `triad_0x85` refines **faster** than Full-BPTT across unrolled early ticks (`0.7304` at `k=4` and `0.7143` at `k=5`, **`-69.6 mBPB` ahead** of `k8_full_gentle_1ep`'s `0.7839`), then **plateaus across skipped ticks `k=5..7` (`0.7143 -> 0.7207 -> 0.7289`)** before plunging `-52.0 mBPB` (`0.7289 -> 0.6770`) at unrolled terminal tick `k=8`. Because Quartz v0.8 uses tick-indexed Crystal-FiLM router biases (`TICK_ROUTER_BIAS[k, E]`), per-token-per-tick `PRE_TABLE[:, k, :]` (`524,288` parameters), and `W_TICK_RES[k, :]`, ticks `k in {3, 4, 5, 6}` route to tick-specialized expert subsets that receive direct backward gradients on only `1/16 = 6.25%` of batches under `anc=16`.
3. **Cross-Track Interaction Discovery (`EMA` vs. `SeedHighway` Under Sparse-Tick JFB):** On Full-BPTT (`track_b_full_1ep`), `EMA (0.35) + SeedHighway (0.25)` sets a new `1.00ep` record (`0.65126 BPB`) because all intermediate ticks `k=3..6` are unrolled and calibrated (`0.6575 BPB` at `k=7`). Under sparse-tick `CarbonJFB` (`0x85`, `{0, 2, 7}`), however, `readout_ema_beta = 0.35` mixes `35%` weight from **un-unrolled** intermediate states (`k=3..6`) into terminal `h_out[7]` while attenuating `k=7`'s direct MoE gradient by `1 - 0.35 = 0.65x` and running `4` extra skipped-tick `rmsnorm_bwd` ops (`+3.4 ms/step`, `+9.1 mBPB` penalty in `track_c_1ep` vs `track_a_triad085_1ep`). Setting `--readout-ema 0.0 --seed-skip-gamma 0.25` with `--jfb-alpha 0.65 --jfb-mass-beta 1.0` (`track_c_seed25_mb1_*`) connects strictly unrolled endpoints (`z_8` and `u_0`), eliminating skipped-tick pollution and overhead.

---

## 6. Bonus Multi-Domain Reasoning Proof on `stem4dom_100m_v1` (`V=32000`, `code/math/science/web`)

| Run (`stem4dom_100m_v1`, `V=32000`) | Steps (`WC`) | `code` BPB | `math` BPB | `science` BPB | `web` BPB | Macro-Avg BPB | `tk` (`code/math/web`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `stem4dom_k4_full_isoWC` | `1600` (`936.6s`) | `1.43256` | `1.51142` | `1.68020` | `1.70454` | **`1.58218`** | `tk=4.00/4.00/4.00 | dQ=+0.00/+0.00/+0.00` |
| `stem4dom_track_c_isoWC` | `953` (`942.9s`) | `1.55443` | `1.63410` | `1.81121` | `1.82422` | **`1.70599`** | `tk=7.98/7.98/7.98 | dQ=-0.00/+0.00/+0.00` |
| `stem4dom_track_c_isoTok` | `1600` (`1572.3s`) | `1.41982` | `1.50880` | `1.66476` | `1.68655` | **`1.56998`** | `tk=7.98/7.98/7.98 | dQ=-0.00/+0.00/+0.00` |

- **Iso-Token (`1,600` steps = `26.21M` unique tokens, `0` epoch repetition):** `K=8` `CarbonJFB 0x85 + SeedHighway` (`stem4dom_track_c_isoTok`, `< 1.00x` `bwd/fwd`) **beats `K=4` Full-BPTT across all 4 domains** (**`1.56998` vs `1.58218` macro-avg = `-12.20 mBPB`**, with **`-12.74 mBPB` on `code`**, `-2.62 mBPB` on `math`, **`-15.44 mBPB` on `science`**, and **`-17.99 mBPB` on `web`**).
- **Iso-Wallclock (`~937-943s`, `953` vs `1,600` steps):** At `D=256, V=32,000` (`16 x 2048` CE chunks), `[BT, V]` `LM-Head` GEMMs dominate step latency. `CarbonJFB 0x85` cuts Stage-2 `LM-Head` *backward* from `6` ticks to `2`, but expected-pop halting still executes all `6` Stage-2 `LM-Head` *forward* projections (vs `2` in `K=4`), giving `K=4` `1.68x` more fresh single-pass tokens (`26.21M` vs `15.61M`) at `D=256` — directly pointing to `D >= 1024` (where recurrent body FLOPs dominate `LM-Head`) or scalar pre-LM halting for `V >= 32k` wallclock crossover.

---

## 7. Mandatory 10-Point Verification & Reproducibility Audit Checklist

1. **`zig test src/quartz/tt_engine_v8.zig -target x86_64-linux-gnu -lc` (`verify_03_zig_test.log`):** **`9/9 PASS`** — includes `58-tensor` FP64 analytical vs central finite-difference gradient check for Track B (`readout_ema_beta=0.45, seed_skip_gamma=0.25, anytime_lambda=0.15`, **`max_rel_err = 5.766e-8 < 1e-5`**), `BT=1 StreamingFsm` exact parity (**`max_ce_diff = 0.00e0, fallbacks = 0`**), and `QRTZ08 + CRBN0135` checkpoint trailer round-trip.
2. **`--parity-check` (`verify_04_parity_check.log`):** `UNIT CKPT QRTZ08 round-trip PASS`, `BF16/HiFi4 strict PASS (min_cos=0.996618)`, `BFP8_B/HiFi2 PASS (min_cos=0.982624)`, `BFP8_B/LoFi PASS`, `FIXED-PERIOD PHASE K=8 vs K=12 PASS (0.00e0)`, `B=32 T=512 HERO TURBO-vs-REF PASS`, and `EXP-0135-TrackB-EMA0.45-Seed0.25 BFP8_B/HiFi2 PASS (min_cos=0.984423)` + `FSM BT=1 PASS (tk_mis=0, fallbacks=0)`. Pre-existing untouched dense `T=24` tiny-norm (`||ref||=0.0006..0.004`) non-Hero sub-cases match EXP-0133 (`README.md:165`); zero thresholds were relaxed.
3. **`--sel-verify` in BOTH `BFP8_B/HiFi2` & `BF16/HiFi4` (`verify_05_sel_verify_bfp8.log`, `verify_06_sel_verify_bf16.log`):** **`100% PASS (0 failures, moe_load_diff=0)`** in both precisions (`CarbonJFB_fullmask_vs_dense cos=1.0000000`, `CarbonJFB_TrackA` & `CarbonJFB_TrackC` vs FP64 reference `PASS`).
4. **`ZERO_LIBPYTHON_VERIFIED` (`verify_02_ldd.log`):** `ldd` across `build/libosai_quartz_v8_tt.so`, `build/quartz_v8_tt_hal_test`, and `build/quartz_v8_tt_train` has **`0` `libpython` links**.
5. **Strict Zig Import Isolation:** `grep -n "@import" zeller/src/quartz/tt_engine_v8.zig` contains strictly `@import("std")` (line 1) and `@import("builtin")` (line 2).
6. **Bit-Identical SHA-256 Sync (`CR=0`) Windows <-> `devbox`:**
   - `osai_quartz_v8_tt.h`: `e000cb38785659c9d434e21647475a82905ca7441af90aec8f7eb06cda98ea48` (`23,437` B, `CR=0`, Windows == `devbox`: `True`)
   - `osai_quartz_v8_tt.cpp`: `6adf5ec0a8e7f3343f3d7472e9eea3c95f4662778953fee074e4f669075c0c0b` (`1,865,015` B, `CR=0`, Windows == `devbox`: `True`)
   - `tt_engine_v8.zig`: `9d648a9498c4422474945726c1646a49f364393ced55442992a6f7d87438925c` (`384,546` B, `CR=0`, Windows == `devbox`: `True`)
   - `build_quartz_v8_tt.sh`: `e7b071d12a11607d823400c090e1515f62f0d88a8edc3c561f965ed9774aceae` (`84,291` B, `CR=0`, Windows == `devbox`: `True`)
7. **`Table F` Zero-Skew Streaming FSM (`BT=1` vs Batched Discrete-Pop) & Standalone Checkpoint Reload (`verify_07_ckpt_reload_eval.log`):** **`100% PASS` (`fallbacks = 0`)** on every reported `1.00ep` and `isoWC` checkpoint; standalone `--steps 0 --load-ckpt /logs/track_c_isoWC.qrtz --eval-batches 0 --eval-proofs` (with **zero** Track B CLI flags) reloads the `CRBN0135` trailer and reproduces `val_bpb`, `Q4-Q1`, `ORACLE`, and `Table F` bit-for-bit.
8. **Repo Lint & Layering Guards:** `uv run ruff check experiments/quartz_carbon_selbwd/` and `uv run python tools/check_layering.py` pass with **`0` errors/violations**.
9. **4-Panel Dashboard (`quartz_carbon_selbwd_pareto.png`):** Generated by [plot_carbon_selbwd.py](plot_carbon_selbwd.py) directly from [results.json](results.json) and visually inspected (`0` overlapping labels; zero `.qrtz`/`.bin` blobs in Git).
10. **Cluster Hygiene & Raw Audit Preservation:** `devbox` `p150a` left idle (`0` `tt-metal` containers), `git commit`/`git push` untouched, and all raw `.log`, `.jsonl`, and `.qrtz` checkpoints preserved in `devbox:/home/devbox/exp0135_carbon_logs/`.

### Additional Bare-Metal Accuracy Fixes Included in `osai_quartz_v8_tt.cpp`
- **`kEpRelu2BwdComputeSrc` (`lines 14799, 14817`):** Fixed swapped `reconfig_data_format(cb_sc, cb_prod)` / `(cb_sc, cb_ds)` arguments to `(cb_prod, cb_sc)` / `(cb_ds, cb_sc)` matching `reduce_tile`'s `(srcA, srcB)` operand order.
- **`make_ctx_metal_ccfg` (`line 16081`):** Replaced hardcoded `HiFi2 + math_approx_mode=true` in custom bare-metal compute kernels with context-aware fidelity (`HiFi4 + math_approx_mode=false` under `BF16/HiFi4`, `HiFi2` under `BFP8_B/HiFi2`) and disabled `BF16` L1 packer accumulation loss when `HiFi4` FP32 accumulation is active.
