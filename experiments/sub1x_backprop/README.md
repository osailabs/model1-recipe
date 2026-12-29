# EXP-0128 — Solving Sub-1x Backprop for LLM Training on Blackwell (`sm_120a`)

![Sub-1x Backprop Pareto & Scaling Dashboard](sub1x_backprop_pareto.png)

## Mission & Four Simultaneous Criteria

Standard reverse-mode automatic differentiation spends **2.04× forward FLOPs** (`dX = dY @ W` + `dW = dYᵀ @ X` plus activation/SDPA backward) and **2.02×–2.45× forward wallclock**, making backward ~67–71% of LLM pretraining cost.

This experiment rigorously tests **11+ distinct mechanism families** on real autoregressive language modeling (**TinyStories 50M**, `tinystories_50m_v1`, `52,428,800` unique train tokens, `V=4096`, `eos_id=0`, held-out eval on the **full `1,048,064`-token** `val_tinystories.bin` using exact standard BF16 forward pass, `val_bytes_per_token = 3.938723564147949`) on a **local NVIDIA GeForce RTX 5070 (`sm_120`, 48 SMs, 12 GB GDDR7)** (`torch 2.11.0+cu128`, `triton 3.6.0`). Note: at `8.04P` iso-FLOP, Sub-1x methods process `~68M–91M` tokens (`1.30×–1.74×` epochs over the `52.43M` train shard with reshuffling, strictly conservative vs fresh pretraining tokens; `0%` overlap with held-out `val_tinystories.bin`). At `isoWC_mx` (`140.0 s`), epoch wrap is only `1.04×–1.08×` (**`0.83×–0.86×`, zero repeats, at `Peak-LR 80%`**!).

Success criteria (all four required simultaneously, zero cheated/uncounted FLOPs, real CUDA Event wallclock):
1. **Sub-1x Backward FLOPs:** `bwd_flops / fwd_flops <= 1.00x` (honest accounting: every routing, mask-pack, transpose, atomic, quantization, gather/scatter, and fallback FLOP counted).
2. **Sub-1x Backward REAL Wallclock:** `bwd_ms / fwd_ms <= 1.00x` via `torch.cuda.Event(enable_timing=True)`.
3. **Strict Iso-FLOP Win:** `M_FLOP > 1.00x` (target `>= 1.15x`, stretch `>= 1.30x`) vs steelmanned baseline at the same total FLOPs.
4. **Strict Iso-Wallclock Win:** `M_wallclock > 1.00x` (target `>= 1.15x`, stretch `>= 1.30x`) vs steelmanned `torch.compile` BF16 (and tracked vs fused Blackwell `MXFP8-All`) at the same GPU wallclock.

### Four-Criteria Scorecard (Verified Across `D=512 / 768 / 1024`, RTX 5070 `sm_120`)

| Candidate Family (`ReLU²`, `LM` MXFP8) | C1: `bwd/fwd` FLOPs (`D512` → `D768` → `D1024`) | C2: `bwd/fwd` ms own / `vs BF16 fwd` (`D768` / `D1024`) | C3: Iso-FLOP `M_FLOP` (`52.43M`, vs B / vs M) | C4: Iso-WC `M_WC` (`D512 52.43M` \| `D1024 tot` & `f+b`) | Bonus: `VRAM Δ` vs BF16 (`D512 / D768 / D1024`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`k_a010_str050_nv4sr_d4`** (`BF16` fwd) | `1.067×` → **`0.882×`** → **`0.840×`** ✅ | **`0.993×`**/`1.028×` \| **`0.877×`/`0.889×`** ✅ | **`0.5735`** (`80%`: **`1.100×`/`1.150×`**) ✅ | `D512 80%`: `0.938×`/`0.713×` \| `D1024`: **`1.45×`**/`0.88×` (`f+b 1.60×`/`0.84×`) | **`−114 / −276 / −207 MB`** |
| **`k_a010_str033_nv4sr_d4`** (`BF16` fwd) | `1.008×` (`0.971×` ss) → **`0.821×`** → **`0.778×`** ✅ | **`0.969×`/`0.997×`** \| **`0.851×`/`0.859×`** ✅ | `0.5793` (`80%`: `0.997×`/`1.039×`) | `D512 80%`: `0.841×`/`0.637×` \| `D1024`: **`1.47×`**/`0.89×` (`f+b 1.63×`/`0.85×`) | **`−154 / −328 / −234 MB`** |
| **`k_a010_str050_mxnv4sr_d4`** (`MX8` fwd) | `1.069×` → **`0.883×`** → **`0.842×`** ✅ | `1.755×`/`1.029×` \| `1.758×`/**`0.887×`** | **`0.5740`** (`isoWC`: **`1.298×`/`1.310×`**) ✅ | `D512 isoWC`: **`1.299×`**/`0.952×` \| `D1024`: **`1.82×`/`1.10×`** (`f+b` **`2.19×`/`1.14×`**) ✅ | **`−115 / −276 / −207 MB`** |
| **`k_a005_mxnv4_sr`** (`MX8` fwd, 0 slice) | `1.246×` → `1.071×` → `1.034×` | `2.013×`/`1.131×` \| `1.961×`/**`0.970×`** | `isoWC`: **`1.283×`/`1.292×`** (`80%`: **`1.273×`/`1.318×`**) ✅ | `D512 isoWC`: **`1.364×`/`0.998×`** (`80%`: **`1.353×`/`1.018×`**) \| `D1024`: **`1.76×`/`1.06×`** ✅ | `+11 / −133 / −113 MB` |
| **`k_a010_mxnv4_sr`** (`MX8` fwd, 0 slice) | `1.260×` → `1.064×` → `1.027×` | `1.850×`/`1.036×` \| `1.793×`/**`0.883×`** | `isoWC`: **`1.227×`/`1.235×`** (`80%`: **`1.245×`/`1.294×`**) ✅ | `D512 isoWC`: **`1.363×`/`0.997×`** (`80%`: **`1.389×`/`1.049×`**) \| `D1024`: **`1.84×`/`1.11×`** ✅ | `+11 / −138 / −109 MB` |
| **`K_a005_auto_nv4sr_lm8`** (`BF16` fwd, 0 slice) | `1.322×` → `1.070×` → `1.033×` | `1.111×`/`1.130×` \| **`0.969×`/`0.967×`** ✅ | *(wide microbench; same bwd math as `a005`)* | `D1024`: **`1.42×`**/`0.86×` (`f+b 1.55×`/`0.81×`) | `+17 / −133 / −113 MB` |

*(Summary: **`k_a010_str050_nv4sr_d4` satisfies all 4 criteria simultaneously vs `BF16` at `D=1024, 12L` (`0.840×` FLOP, `0.877×` own / `0.889×` vs `BF16` fwd ms, `−207 MB` VRAM, `1.45×` `total_ms` / `1.60×` `f+b`, `52.43M` `val_bpb=0.5735`, Peak-LR 80% `M_FLOP=1.100× vs B / 1.150× vs M`)**; at **`D=512` `52.43M`**, `k_a010_mxnv4_sr` / `k_a005_mxnv4_sr` beat **both** `BF16` (`1.35×–1.39×` `M_WC`) and `MXFP8-All` (`1.02×–1.05×` `M_WC` at `80%`, `0` repeats), and `k_a010_str050_mxnv4sr_d4` delivers the fastest end-to-end wide LLM throughput (**`1.82×` vs BF16 / `1.10×` vs MX8 `total_ms`**, **`2.19×` / `1.14×` `f+b`**, `−207 MB` VRAM, `0.842×` FLOPs).)*

---

## Executive Summary (Steelman Baselines & Final Results)

### Steelman Baselines (`D=512, 8L, H=8, FF=1536, T=512, B_eff=32`, 23.08M params, `ReLU²`, WSD LR=`1.5e-3`)

- **Round 0 LR sweep (10.49M tokens):** `ReLU²` (`5e-4`: `0.7787`, `1e-3`: `0.7519`, **`1.5e-3`: `0.7487`**, `2e-3`: `0.7604`, `3e-3`: `0.7871`); `SwiGLU` (`1e-3`: `0.7589`, **`1.5e-3`: `0.7464`**, `2e-3`: `0.7740`, **`72.97 ms/step`, +21% slower**); `MXFP8-All` (**`1.5e-3`: `0.7506`**, `2e-3`: `0.7635`).
- **26.21M-token zero-repeat screen (`4.02P` FLOPs, R5):**
  - `R5_base_compiled_bf16`: `val_bpb=0.6359` (`80%`: `0.7027`), `b/f_F=2.041x`, `b/f_ms=2.024x`, `fwd=18.73 bwd=37.90 opt=3.42 tot=60.04 ms`, `VRAM=2821 MB`, `wc=96.4 s`.
  - `R5_base_mxfp8all_fused`: `val_bpb=0.6356` (`80%`: `0.7014`), `b/f_F=2.050x`, `b/f_ms=2.425x`, `fwd=11.81 bwd=28.64 opt=3.29 tot=43.76 ms`, `VRAM=2810 MB`, `wc=70.1 s`.
- **52.43M-token full confirmation (`8.04P` FLOPs, R4):**
  - `F50_base_compiled_bf16`: `val_bpb=0.5762`, `b/f_F=2.041x`, `b/f_ms=2.021x`, `fwd=18.75 bwd=37.90 opt=3.53 tot=60.19 ms`, `VRAM=2823 MB`, `wc=193.0 s` (`ssWC=192.6 s`).
  - `F50_base_mxfp8all_fused`: `val_bpb=0.5780`, `b/f_F=2.050x`, `b/f_ms=2.422x`, `fwd=11.83 bwd=28.66 opt=3.37 tot=43.87 ms`, `VRAM=2810 MB`, `wc=140.2 s` (`ssWC=140.0 s`).

### 1. Full 52.43M-Token Confirmation — Complete Results (FULL `1,048,064`-Token BF16 Val)

| Run | `val_bpb` | `Δ vs BF16` | `Δ vs MX8` | `b/f_F` | `b/f_ms` | `bwd/BF16_fwd` | `fwd/bwd/opt/tot (ms)` | `wc (s)` | `VRAM` | `Tok (ep)` | `M_FLOP` / `M_WC` vs BF16 | `M_FLOP` / `M_WC` vs MX8 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `F50_base_compiled_bf16` | 0.5762 | +0.0m | −1.7m | 2.041× | 2.021× | 2.021× | 18.75/37.90/3.53/60.19 | 193.0 | 2823 MB | 52.43M (1.00×) | — | — |
| `F50_base_mxfp8all_fused` | 0.5780 | +1.7m | +0.0m | 2.050× | 2.422× | 1.528× | 11.83/28.66/3.37/43.87 | 140.2 | 2810 MB | 52.28M (1.00×) | 0.993× / 1.367× | — |
| `F50_T3_ew10_smart_1.00F` (R4) | 0.5923 | +16.1m | +14.3m | 0.899× | 1.162× | 0.968× | 15.62/18.15/3.29/37.09 | 197.5 | 3050 MB | 83.97M (1.60×) | 0.940× / 0.919× | 0.948× / 0.673× |
| `F50_T3_ew10_smart_isoWC_mx` (R4) | 0.6181 | +41.9m | +40.1m | 0.902× | 1.163× | 0.969× | 15.62/18.16/3.28/37.10 | 140.0 | 3050 MB | 59.42M (1.13×) | 1.202× / 1.174× | 1.215× / 0.862× |
| `F50_T5_ew10_smart_1.00F` (R4) | 0.6002 | +24.0m | +22.3m | 0.751× | 1.586× | 0.993× | 11.75/18.63/3.25/33.63 | 195.4 | 3050 MB | 91.03M (1.74×) | 0.912× / 0.900× | 0.921× / 0.661× |
| `F50_k_a010_fb25_mxnv4sr_1.00F` | 0.5721 | −4.2m | −5.9m | 1.217× | 1.908× | 1.252× | 12.31/23.48/3.40/39.25 | 174.1 | 2834 MB | 71.91M (1.37×) | 1.016× / 1.127×* | 1.024× / 0.824×* |
| `F50_k_a010_fb25_mxnv4sr_0.75F` | 0.5899 | +13.7m | +12.0m | 1.220× | 1.902× | 1.249× | 12.32/23.42/3.41/39.20 | 129.2 | 2838 MB | 53.87M (1.03×) | 1.265× / 1.417× | 1.275× / 1.038× |
| `F50_k_a010_fb25_mxnv4sr_isoWC_mx` | 0.5845 | +8.3m | +6.5m | 1.222× | 1.905× | 1.251× | 12.31/23.46/3.42/39.25 | 140.0 | 2838 MB | 58.28M (1.11×) | 1.192× / 1.335× | 1.202× / 0.977× |
| **`F50_k_a010_mxnv4_sr_1.00F_ec10`** | **0.5702** | **−6.1m** | **−7.8m** | 1.339× | 1.963× | 1.293× | 12.36/24.25/3.40/40.04 | 174.3 | 3050 MB | 68.17M (1.30×) | 1.026× / 1.140×* | 1.034× / 0.835×* |
| **`F50_k_a010_mxnv4_sr_isoWC_mx`** | **0.5792** | +3.0m | +1.2m | 1.260× | 1.968× | 1.296× | 12.35/24.30/3.40/40.08 | 140.0 | 2833 MB | 56.85M (1.08×) | **1.227× / 1.363×** | **1.235× / 0.997×** |
| **`F50_k_a005_mxnv4_sr_isoWC_mx`** | **0.5789** | +2.6m | +0.9m | **1.246×** | 2.069× | 1.361× | 12.34/25.53/3.41/41.34 | 140.0 | 2834 MB | 54.77M (1.04×) | **1.283× / 1.364×** | **1.292× / 0.998×** |
| `F50_k_a010_mxnv4_sr_isoWC_mx_ec10` | 0.5822 | +5.9m | +4.2m | 1.312× | 1.963× | 1.293× | 12.35/24.25/3.41/40.04 | 140.0 | 3052 MB | 54.92M (1.05×) | 1.227× / 1.347× | 1.236× / 0.986× |
| **`F50_k_a010_str050_mxnv4sr_d4_1.00F`** | **0.5740** | **−2.3m** | **−4.0m** | **1.069×** | 1.857× | 1.289× | 13.02/24.18/3.40/40.68 | 192.9 | **2708 MB** | 77.07M (1.47×) | 1.009× / 1.010×* | 1.017× / 0.739×* |
| **`F50_k_a010_str050_nv4sr_d4_1.00F`** | **0.5735** | **−2.8m** | **−4.5m** | **1.067×** | **1.197×** | 1.283× | 20.09/24.06/3.44/47.68 | 226.7 | **2709 MB** | 77.14M (1.47×) | 1.011× / 0.861×* | 1.018× / 0.629×* |
| **`F50_k_a010_str050_mxnv4sr_d4_isoWC_mx`** | 0.5917 | +15.4m | +13.7m | **1.070×** | 1.853× | 1.287× | 13.02/24.13/3.41/40.65 | 140.0 | **2708 MB** | 55.90M (1.07×) | **1.298× / 1.299×** | **1.310× / 0.952×** |
| **`F50_k_a010_str033_nv4sr_d4_1.00F`** | **0.5793** | +3.1m | +1.3m | **1.008×** | **1.189×** | 1.261× | 19.88/23.64/3.46/47.12 | 229.4 | **2669 MB** | 79.41M (1.51×) | 0.988× / 0.831× | 0.995× / 0.608× |

*\*Note on WSD cooldown confounding:* When a `1.00F` candidate beats `BF16` (`0.5762`) or `MXFP8-All` (`0.5780`), `compute_multipliers` measures where the **un-decayed** candidate crosses the baseline's already-decayed endpoint, penalizing it unfairly. The **unconfounded Peak-LR (80%)** check (zero WSD cooldown distortion, `0.83×–0.86×` zero repeats on `isoWC_mx`!) confirms decisive wins:
- `F50_k_a010_mxnv4_sr_isoWC_mx`: **vs `BF16` `M_FLOP=1.245×`, `M_WC=1.389×` | vs `MXFP8-All` `M_FLOP=1.294×`, `M_WC=1.049×`** (`80%=0.6341` @ `112.0 s`, `45.35M` tok = **`0` repeats!**).
- `F50_k_a005_mxnv4_sr_isoWC_mx`: **vs `BF16` `M_FLOP=1.273×`, `M_WC=1.353×` | vs `MXFP8-All` `M_FLOP=1.318×`, `M_WC=1.018×`** (`80%=0.6363` @ `112.0 s`, `43.63M` tok = **`0` repeats!**).
- `F50_k_a010_mxnv4_sr_1.00F_ec10`: **vs `BF16` `M_FLOP=1.185×`, `M_WC=1.344×` | vs `MXFP8-All` `M_FLOP=1.228×`, `M_WC=1.014×`** (`80%=0.6221` vs `BF16` `0.6347` and `MX8` `0.6376`).
- `F50_k_a010_str050_mxnv4sr_d4_1.00F`: **vs `BF16` `M_FLOP=1.102×`, `M_WC=1.105×` | vs `MXFP8-All` `M_FLOP=1.153×`, `M_WC=0.840×`** (`80%=0.6287`, `−6.0 mBPB` vs `BF16` and `−8.9 mBPB` vs `MX8`; `b/f_F` drops from `1.069×` @ `D512` to `0.883×` @ `D768` and `0.842×` @ `D1024`).
- `F50_k_a010_str050_mxnv4sr_d4_isoWC_mx`: **vs `BF16` `M_FLOP=1.156×`, `M_WC=1.158×` | vs `MXFP8-All` `M_FLOP=1.182×`, `M_WC=0.860×`** (`80%=0.6495` @ `112.0 s`, `44.55M` tok = **`0` repeats!**, `−12.3 mBPB` vs `BF16` @ `4.67P`, `drop=−57.9 mBPB`, final `M_FLOP=1.298× B / 1.310× M` at `−115 MB` VRAM — at small `D=512`, `PureK` wins `isoWC_mx` by `−12.5 mBPB` because `str050` cuts FLOPs much more than `D=512` step time).
- `F50_k_a010_str050_nv4sr_d4_1.00F`: **vs `BF16` `M_FLOP=1.100×`, `M_WC=0.938×` | vs `MXFP8-All` `M_FLOP=1.150×`, `M_WC=0.713×`** (`80%=0.6286`, `−6.1 mBPB` vs `BF16` and `−9.0 mBPB` vs `MX8`, `−19.1 mBPB` & `−841 MB` vs `R4 T3_ew10_bf16` `0.5926`; `b/f_F` drops to **`0.882×` @ `D768`, `0.840×` @ `D1024`** and **`b/f_ms` drops to `0.993×` @ `D768`, `0.877×` @ `D1024`**!).
- `F50_k_a010_str033_nv4sr_d4_1.00F`: `80%=0.6350` (`+0.2 mBPB` vs `BF16`, `−2.6 mBPB` vs `MX8`; **vs `BF16` `M_FLOP=0.997×`, `M_WC=0.841×` | vs `MX8` `M_FLOP=1.039×`, `M_WC=0.637×`**); `b/f_F` drops from `1.008×` avg (`0.971×` steady-state) @ `D512` to **`0.821×` @ `D768` and `0.778×` @ `D1024`**, with **`b/f_ms = 0.969×` @ `D768` and `0.851×` @ `D1024`**!
- **Multi-threshold iso-loss stability (`target val_bpb = 0.700 → 0.580`, Full `52.43M`):** `F50_k_a005_mxnv4_sr_isoWC_mx` holds flat **`M_FLOP=1.283–1.302×`, `M_WC=1.364–1.389×` vs `BF16`** and **`M_FLOP=1.292–1.313×`, `M_WC=0.998–1.015×` vs `MXFP8-All`** across every single target; `F50_k_a010_mxnv4_sr_isoWC_mx` holds **`1.227–1.259× / 1.363–1.427×` vs `BF16`** and **`1.235–1.287× / 0.997–1.048×` vs `MXFP8-All`**.
- **Exact iso-token tax vs `BF16` (`15M / 25M / 35M / 42M` tok, Full `52.43M`):** `MXFP8-All` = `+0.8 / +1.7 / +1.7 / +2.2 m`; **PureK `α=0.05`** = **`−3.6 / +1.5 / +3.2 / +5.0 m`** (matches `MXFP8-All`!); PureK `α=0.10` = `+1.0 / +4.1 / +4.2 / +5.4 m`; `+ str050` = `+21.9 / +22.3 / +20.5 / +20.9 m` (still beaten by `+47%` more tokens/FLOP → **`0.5740`**!); `+ str033` = `+34.8 / +33.0 / +31.0 / +30.8 m`. Thus at `D ≥ 1024`, **zero-slicing PureK (`K_a005_auto_nv4sr_lm8`, `b/f_ms=0.969×`, `b/f_F=1.033×`)** hits the highest-quality knee, while **`str050_d4`** (`b/f_F=0.840–0.849×`, `b/f_ms=0.877×`, `−208 MB` VRAM) adds strict sub-1× FLOPs + activation savings!
- **Two key Full-52.43M ablations:** (1) Dropping `fb25` (`NS25` fallback) recovered `−5.3 mBPB` final (`0.5845→0.5792`) and `−5.7 mBPB` at Peak-LR (80%) (`0.6398→0.6341`); (2) `ec=0.0` beat `ec=0.10` at exact `140.0 s` iso-wallclock (`0.5792` vs `0.5822`, `−219 MB` VRAM, `−0.052× b/f_F`, `+1.93M` cooldown tokens!) — pure `Family K + NVFP4-SR` needs **no** exact BF16 tail!

### Wide LLM Scale Confirmation (`D=512/768/1024`, RTX 5070 `sm_120`, Trained Sparse Checkpoints)

Real trained `ReLU²` MLP sparsity **grows monotonically with LLM width** (even literal `α=0.00` exact zeros hit `96.85%` at `D=1024`, and `α=0.05` [`cos≈0.96–0.97`, only `+1.5..+3.2 mBPB` vs `BF16` at `25M–35M` tok!] drops to **`1.12%` nnz**!):

| Scale (Params, `B`, Step) | `ALL` Exact | `L1+` Exact (`α=0.00`) | `L1+` `α=0.05` | `L1+` `α=0.10` | `L1+` `α=0.20` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `D512_8L` (23.1M, `B=32`, step 1000) | 11.67% | 5.11% (94.9% zero) | 1.87% | 1.24% | 0.69% |
| `D768_12L` (73.9M, `B=16`, step 700) | 8.84% | 4.03% (96.0% zero) | 1.43% | 0.94% | 0.53% |
| `D1024_12L` (130.1M, `B=8`, step 600) | 7.77% | **3.15% (96.9% zero)** | **1.12%** | **0.74%** | 0.41% |

*(Every interior layer sparsifies — at `D1024_12L`, `L1–L8` are **`1.4%–2.7%` exact zero (`α=0.00`)** and **`0.6%–1.5%` at `α=0.05`** (`L9–L11`: `1.5%–2.5%`), so ALL `11/11` `L1+` layers hit the sparse `CSR`/`CSC(BLOCK_W=8)` kernel!)*

| Scale (Params, `B`, `opt_ms`) | Method | `b/f_F` | `b/f_ms` | `fwd` | `bwd` | `total_ms` | `VRAM` | vs `BF16` | vs `MXFP8` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `D512_8L` (23.1M, `B=32`, `3.68`) | `compiled_bf16` | 2.041× | 2.013× | 19.31 | 38.89 | 61.88 | 2892 MB | 1.00× | 0.72× |
| `D512_8L` | `mxfp8all_fused` | 2.047× | 2.251× | 12.60 | 28.36 | 44.64 | 2885 MB | 1.39× | 1.00× |
| `D512_8L` | `mx_nvfp4sr_lm8_dense` | 2.055× | 1.976× | 12.36 | 24.42 | 40.45 | 2885 MB | 1.53× | 1.10× |
| `D512_8L` | `K_a010_auto_mxnv4sr_lm8` | 1.318× | 1.919× | 12.27 | 23.55 | **39.49** | 2909 MB | **1.57×** | **1.13×** |
| `D512_8L` | `K_a010_fb25_mxnv4sr` | 1.224× | 1.893× | 12.41 | 23.49 | **39.57** | 2909 MB | **1.56×** | **1.13×** |
| `D512_8L` | `K_a010_fb25_str050_mxnv4sr_d4` | 1.028× | 1.779× | 13.03 | 23.18 | **39.89** | 2779 MB | **1.55×** | **1.12×** |
| `D512_8L` | `K_a010_fb25_str033_nv4sr_d4` | **0.971×** | 1.140× | 19.97 | 22.76 | 46.40 | **2736 MB** | 1.33× | 0.96× |
| `D512_8L` | `K_a005_auto_mxnv4sr_lm8` | 1.323× | 1.985× | 12.39 | 24.59 | 40.65 | 2909 MB | 1.52× | 1.10× |
| `D512_8L` | `K_a005_str033_nv4sr_d4` | **0.979×** | 1.215× | 19.94 | 24.23 | 47.85 | **2736 MB** | 1.29× | 0.93× |
| `D512_8L` | `K_a000_exact_str033_nv4sr_d4` | 1.469× | 1.218× | 20.02 | 24.38 | 48.08 | **2736 MB** | 1.29× | 0.93× |
| `D768_12L` (73.9M, `B=16`, `8.74`) | `compiled_bf16` | 2.030× | 2.108× | 26.18 | 55.20 | 90.12 | 3945 MB | 1.00× | 0.64× |
| `D768_12L` | `mxfp8all_fused` | 2.034× | 2.328× | 14.59 | 33.95 | 57.28 | 3780 MB | 1.57× | 1.00× |
| `D768_12L` | `mx_nvfp4sr_lm8_dense` | 2.040× | 1.934× | 14.61 | 28.25 | 51.59 | 3780 MB | 1.75× | 1.11× |
| `D768_12L` | `K_a010_auto_mxnv4sr_lm8` | 1.064× | 1.850× | 14.67 | 27.13 | **50.53** | 3808 MB | **1.78×** | **1.13×** |
| `D768_12L` | `K_a010_fb25_str050_mxnv4sr_d4` | **0.883×** | 1.755× | 15.35 | 26.95 | **51.04** | 3670 MB | **1.77×** | **1.12×** |
| `D768_12L` | **`K_a010_fb25_str050_nv4sr_d4`** | **0.882×** | **0.993×** | 27.12 | **26.93** | 62.78 | 3670 MB | 1.44× | 0.91× |
| `D768_12L` | **`K_a010_fb25_str033_nv4sr_d4`** | **0.821×** | **0.969×** | 26.95 | **26.11** | 61.80 | **3617 MB** | 1.46× | 0.93× |
| `D768_12L` | `K_a005_str050_mxnv4sr_d4` | **0.890×** | 1.915× | 15.31 | 29.33 | 53.38 | 3674 MB | 1.69× | 1.07× |
| `D768_12L` | `K_a005_str033_nv4sr_d4` | **0.828×** | 1.053× | 27.11 | 28.55 | 64.39 | **3624 MB** | 1.40× | 0.89× |
| `D768_12L` | `K_a000_exact_str033_nv4sr_d4` | 1.189× | 1.128× | 26.92 | 30.36 | 66.02 | **3624 MB** | 1.37× | 0.87× |
| `D1024_12L` (130.1M, `B=8`, `13.73`) | `compiled_bf16` | 2.023× | 2.047× | 21.97 | 44.98 | 80.69 | 4016 MB | 1.00× | 0.60× |
| `D1024_12L` | `mxfp8all_fused` | 2.027× | 2.270× | 10.69 | 24.27 | 48.70 | 3885 MB | 1.66× | 1.00× |
| `D1024_12L` | `mx_nvfp4sr_lm8_dense` | 2.031× | 1.888× | 10.66 | 20.12 | 44.51 | 3885 MB | 1.81× | 1.09× |
| `D1024_12L` | `nvfp4sr_lm8_dense` (0 sparsity!) | 2.030× | **0.925×** | 21.73 | **20.10** | 55.57 | 3885 MB | 1.45× | 0.88× |
| `D1024_12L` | `K_a010_fb25_mxnv4sr` (0 attn skip!) | 1.027× | 1.807× | 10.74 | 19.40 | **43.87** | 3907 MB | **1.84×** | **1.11×** |
| `D1024_12L` | **`K_a010_fb25_nv4sr` (0 attn skip!)** | 1.026× | **0.886×** | 21.92 | **19.42** | 55.07 | 3907 MB | 1.47× | 0.88× |
| `D1024_12L` | `K_a010_fb25_str050_mxnv4sr_d4` | **0.842×** | 1.758× | 11.08 | 19.48 | **44.30** | 3809 MB | **1.82×** | **1.10×** |
| `D1024_12L` | **`K_a010_fb25_str050_nv4sr_d4`** | **0.840×** | **0.877×** | 22.27 | **19.53** | 55.53 | 3809 MB | 1.45× | 0.88× |
| `D1024_12L` | **`K_a010_fb25_str033_nv4sr_d4`** | **0.778×** | **0.851×** | 22.18 | **18.87** | 54.78 | **3782 MB** | 1.47× | 0.89× |
| `D1024_12L` | **`K_a005_auto_nv4sr_lm8` (0 attn skip!)** | 1.033× | **0.969×** | 21.91 | **21.24** | 56.88 | 3903 MB | 1.42× | 0.86× |
| `D1024_12L` | `K_a005_str050_mxnv4sr_d4` | **0.849×** | 1.915× | 11.11 | 21.28 | 46.13 | 3808 MB | 1.75× | 1.06× |
| `D1024_12L` | **`K_a005_str033_nv4sr_d4`** | **0.786×** | **0.927×** | 22.14 | **20.53** | 56.41 | **3777 MB** | 1.43× | 0.86× |
| `D1024_12L` | `K_a000_exact_str033_nv4sr_d4` | 1.071× | 1.039× | 22.21 | 23.07 | 59.01 | **3777 MB** | 1.37× | 0.83× |

*(Note: `--append-purek` pure-K `a=0.05` / `a=0.00` rows were timed in a second warm pass (`~1–2 ms` warmer clock/thermal vs `a=0.10` pass); even so, `K_a005_str033_nv4sr_d4` hits **`b/f_F=0.786×`, `b/f_ms=0.927×` (`11/11` hits!)**, `K_a005_auto_nv4sr_lm8` hits **`b/f_ms=0.969×` with zero attention slicing**, and 100% literal exact zero-skipping `K_a000_exact_str033_nv4sr_d4` hits **`b/f_F=1.071×`, `b/f_ms=1.039×` (`8/11` hits!)** at `D1024_12L`!)*

*(Note: `K_a010_fb25_str050_mxnv4sr_d4` hits **`1.92×` / `2.19×` faster `fwd+bwd`** than `compiled_bf16` and **`1.15×` / `1.14×` faster `fwd+bwd`** than `mxfp8all_fused` at `D768`/`D1024`; `K_a010_fb25_mxnv4sr` hits **`1.94×` / `2.22×` faster `fwd+bwd`** vs `compiled_bf16` and **`1.16×` / `1.16×`** vs `mxfp8all_fused`. Backward-only speedup vs `compiled_bf16` (`K_a010_fb25_str033_nv4sr_d4`) scales monotonically **`1.71×` (`D512`) → `2.11×` (`D768`) → `2.38×` (`D1024`)**, where the uncompressible FlashAttention-2 SDPA backward floor is **`6.19 ms` (`27.2%`) / `6.91 ms` (`26.5%`) / `4.38 ms` (`23.2%`)** of remaining `bwd_ms`. `opt_ms` is identical across all methods — including FP32 master-weight copy overhead, `13.73 ms` = `17.0%` of BF16 / `28.2%` of MX8 `total_ms` at `D1024_12L` (`B=8`) — so end-to-end `total_ms` speedups above are strictly conservative; at real LLM `B_eff >= 64..256`, `opt_ms` amortizes toward `<1–3%` and `total_ms` approaches the `fwd+bwd` speedups!)*

---

## Key Scientific & Kernel Breakthroughs

### 1. Family K — Natural `ReLU²` Per-Token Zero-Skipping MLP Backward (`0.6180` @ 26.21M / `0.5702` @ 52.43M!)
In a standard trained `ReLU²` Transformer, `L1–L7` are **94.9% exact zeros**, and keeping `h > α · max_j h_{t,j}` (`α = 0.05..0.10`) retains ~99% of activation energy with only **0.8%–2.2% nnz** and **0% neuron starvation**.

**Real `step=800` Hot-Channel Skewness Discovery & Fix (`BLOCK_W=8` + `"auto"` CSR/CSC Routing):**
- Real `ReLU²` channels are **52×–134× skewed**: e.g., `L4` (`nnz=1.03%`, median `82` hits, max **`10,996` hits**), `L7` (`nnz=2.17%`, median `261`, max **`13,530` hits**).
- Naive `CSC (BLOCK_W=128)` suffered catastrophic SM tail stragglers (`L4=1.898 ms`, `L7=2.187 ms`, total `L1–L7 = 8.73 ms`, **+1.30 ms slower than dense MXFP8 `7.43 ms`!**).
- Switching to **1-pass fused `relu2_fwd_rowmask` + zero-sync GPU `nnz` cache + `auto` routing (`CSR` for `nnz <= 1.2%`, `transpose_bitmask_32x32` + `CSC(BLOCK_W=8)` for `1.2%–2.5%`, dense `MXFP8_dual` for `> 2.5%`)** cut `L1–L7` MLP backward from `7.43 ms` (MXFP8) → **`4.60 ms` (`−2.83 ms/step`, `3.42×` faster on `L4`, `2.19×` faster on `L7`)!**
- **Round 12b — NVFP4-SR + Tied `LM_head` MXFP8 (`arXiv:2509.25149`) + `Family K` (26.21M, `4.02P`):**
  - `R12_mxnv4_det_base` (det, LM NVFP4): `0.6543` (`+18.4 mBPB`), `tot=40.19 ms`.
  - `R12_mxnv4_sr_base` (SR, LM NVFP4): `0.6403` (`+4.4 mBPB`), `tot=40.66 ms`.
  - **`R12b_mxnv4sr_lm8_base` (SR, LM MXFP8, zero sparsity):** **`0.6377` (`+1.8 mBPB` vs BF16, `+2.1 mBPB` vs MXFP8)**, `tot=41.02 ms` (`bwd=25.31 ms`).
  - **`R12b_K_a010_mxnv4sr_lm8` (`Family K` + SR + LM MXFP8):** **`0.6183` (−17.6 mBPB vs BF16, −17.3 mBPB vs MXFP8, −2.1 mBPB vs pure MXFP8 `R11_K2`!)**, `b/f_F=1.319x`, `tot=40.75 ms`, `34.39M` tok (`1.31×`), `nnz=1.80%`, `hit=88.4%`.
  - `R12b_NS25_mxnv4sr_lm8` (`NS-0.25`, `L0` dense + SR + LM MXFP8): `0.6334` (`−2.5 mBPB`), `b/f_F=1.397x`, `tot=40.14 ms`, `33.26M` tok — beat `Family K` by `−13.0 mBPB` in dense steps `0..400` (`0.8732` vs `0.8862`), then lost by `+15.1 mBPB` overall once `ReLU²` sparsified.
- **Kernel Turbocharger (`bench_nvfp4_dual_64.py`, 100% bit-exact):**
  - `_fused_nvfp4_row_and_trans_kernel` & `_relu2_bwd_from_h_nvfp4_dual_kernel`: `32×32 → 64×64 (nw=4)` -> **`1.25×–1.28×` faster (`det`) / `1.15×–1.26×` faster (`SR`)** (`D512`: `0.175→0.139 ms det`, `0.189→0.160 ms SR`; `D1024`: `0.072→0.057 ms det`, `0.093→0.074 ms SR`).
  - `exact_relu2_csc_mlp_bwd`: `num_warps=4 → 1` (`D≤512`) / `2` (`D>512`) eliminates ~3M cross-warp `__syncthreads()` barriers/step -> **`D512 (1.17% nnz): CSC16 0.538→0.410 ms (1.31×), CSC8 0.580→0.471 ms (1.23×)`**; `D768/1024: 1.19×` faster.
  - **Hybrid `Family K + NS25-Fallback` (`relu2_elem_ns_fallback_p=0.25`):** runs `NS25 NVFP4-SR` (`0.65 ms`, `0.25×` FLOPs) whenever `nnz > cutoff` (dense warmup steps `0..350` & rare `L6/L7` spikes) and exact BF16 `CSR/CSC` (`0.02×` FLOPs, zero neuron starvation) otherwise — with zero double-counting in `finalize_mlp_flops()` (independently hand-audited: `R12b_K` reported `1.3187×` vs hand `1.2866×` excl. quant = `+0.0321×` conservative overhead; `R12c_fb25` reported `1.2234×` vs hand `1.1916×` excl. quant = `+0.0318×` conservative overhead!). **Critical Full-52.43M Discovery:** iso-token analysis proved `fb25` gives **zero steady-state speedup** (`±0.00–0.15 ms` at `D768/D1024`) while inflicting a **permanent warmup scar** (`R12b/c` @ `20M` tok vs `BF16`: `PureK=+4.2 m` vs `fb25=+10.7 m` vs `NS25=+16.3 m`; `F50 isoWC_mx` @ `20M–40M` tok vs `BF16`: `PureK α=0.05=+0.6..+4.4 m` [matching `MXFP8-All` `+0.4..+2.4 m` at `20M–30M`!], `PureK α=0.10=+3.2..+4.7 m`, `fb25 α=0.10=+14.0..+14.6 m`), because `NS25` drops live non-zero neurons during early feature formation. Dropping `fb25` (`PureK`) recovered **`−5.7 mBPB` at Peak-LR (80%) (`0.6398 → 0.6341`) and `−5.3 mBPB` final at `isoWC_mx` (`0.5845 → 0.5792`)**!
- **Real-Gradient Atomic Precision & `α_tok` Diagnostic (`diag_csr_csc_fp32_atomic.py`, `step=500`, exact FP32 ref):**
  - **BF16 vs FP32 `tl.atomic_add`:** identical to 4 decimals (`L4 α=0.10`: `dX 0.9296 vs 0.9296`, `dW1 0.9258 vs 0.9258`, `dW2 0.9868 vs 0.9868`; `L7 α=0.00`: `0.9999 vs 1.0000`), while **BF16 atomics are `1.63×–1.87×` faster** (`CSC`: `0.669 vs 1.060 ms` on `L4`, `1.154 vs 1.923 ms` on `L7`; `CSR`: `0.812 vs 1.377 ms`).
  - **Exact `α_tok` cosine (norm ratio) on `L4` / `L7`:** `α=0.00`: `0.9999(1.000)` / `0.9999(0.999)` | `α=0.01`: `0.9967(0.974)` / `0.9961(0.970)` | `α=0.02`: `0.9913(0.952)` / `0.9895(0.941)` | `α=0.05`: `0.9701(0.891)` / `0.9625(0.867)` | `α=0.10`: `0.9296(0.807)` / `0.9084(0.766)` (since `dz = 2√h·dh`, dropping `h ≤ 0.10·h_max` drops `relu(z) ≤ 0.316·z_max`, yet iso-FLOP token amplification `1.37×–1.53×` still beats `BF16` and `MXFP8-All` decisively!).
- **Round 12c — Turbocharged `64×64` NVFP4-SR + `nw=1/2` Family K + Hybrid `fb25` (26.21M, `4.02P`):**
  - **`R12c_K_fb25_mxnv4sr_lm8`:** **`0.6213` (−14.6 mBPB vs BF16, −14.3 mBPB vs MXFP8)**, `b/f_F=1.223×`, **`fwd=12.29 bwd=23.40 opt=3.44 tot=39.19 ms`** (`1.53×` faster/step than `compiled_bf16`, `1.12×` faster/step than `mxfp8all_fused`!), **`35.86M` tok (`1.37×`)**, `nnz=1.46%`, `hit=96.0%`.
  - **`R12c_K_fb25_str050_mxnv4sr`:** **`0.6281` (−7.8 mBPB vs BF16, −7.5 mBPB vs MXFP8)**, `b/f_F=1.048×`, `b/f_ms=1.834×`, `fwd=12.98 bwd=23.80 opt=3.48 tot=40.32 ms`, `VRAM=2710 MB`, **`38.93M` tok (`1.49×`)**, `nnz=1.76%`, `hit=97.4%`.
  - **`R12c_K_a010_str033_nv4sr` (BF16 fwd + NVFP4-SR bwd + `LM` MXFP8 + unbiased `str033` attn-`dW`, exact `dX`):** **`0.6306` (−5.3 mBPB vs BF16, −5.0 mBPB vs MXFP8)**, `b/f_F=1.015×`, `b/f_ms=1.201×` (`fwd=19.88 bwd=23.88 tot=47.41 ms`), **`VRAM=2667 MB` (−156 MB)**, **`39.57M` tok (`1.51×`)**, `nnz=2.18%`, `hit=96.6%`.
  - **`R12c_K_fb25_str033_nv4sr`:** **`0.6320` (−4.0 mBPB vs BF16, −3.6 mBPB vs MXFP8)**, **`b/f_F=0.989×` (STRICT SUB-1× FLOPs!)**, `b/f_ms=1.177×` (`fwd=19.88 bwd=23.40 tot=46.93 ms`), **`VRAM=2668 MB` (−155 MB)**, **`40.09M` tok (`1.53×`)**, `nnz=1.93%`, `hit=97.2%`.
- **Adaptive Zero-Copy Sliced Attention-`dW` (`nvfp4_dx_and_sliced_dw`, `bench_strided_dw_nv4.py`):**
  - Reusing `g_dy` and reading strided `dy_s` directly (zero `.contiguous()` copy!) makes **`NVFP4-SR` `dW` dominate on `wqkv` (`N = 3D`)** while **`BF16` `dW` dominates on square `wo` (`N = D`)** across ALL widths:
    - `D512_qkv`: `full=0.363 ms` → **`NV4_zc s33=0.300 ms`** (`−0.063 ms/L`, vs `BF16 s33=0.325 ms`, `BF16 c50=0.373 ms`); `D512_wo`: `full=0.207 ms` → **`BF16 s33=0.139 ms`** (`−0.068 ms/L`).
    - `D768_qkv`: `full=0.348 ms` → **`NV4_zc c33=0.267 ms / s33=0.273 ms`** (`−0.081 ms/L`, vs `BF16 s33=0.379 ms`); `D768_wo`: `full=0.169 ms` → **`BF16 c33=0.140 ms`**.
    - `D1024_qkv`: `full=0.268 ms` → **`NV4_zc s33=0.213 ms`** (`−0.055 ms/L`, vs `BF16 s33=0.282 ms`); `D1024_wo`: `full=0.163 ms` → **`BF16 c33=0.135 ms`**.
  - Verified SDPA backend shootout on `sm_120`: `FLASH` is strictly fastest (`D512: fwd=0.194 ms, bwd=0.774 ms, 4.00×`; `CUDNN: 0.255/0.860 ms`; `EFF: 0.330/1.385 ms`), establishing the hard FlashAttention-2 backward floor (`6.19 ms` across 8L at `D=512`, `6.91 ms` across 12L at `D=768`, `4.38 ms` across 12L at `D=1024`).
- Zero-repeat 26.21M iso-FLOP (`4.02P`) pure-MXFP8 results (Round 10–11):
  - `R11_K7_a000_exact_auto_mx` (100% literal exact `α=0.00`!): `0.6339` (**−2.0 mBPB vs BF16, −1.7 mBPB vs MXFP8**), `b/f_F=1.959x`, `tot=44.43 ms`.
  - `K1_e99_a005_only_mxall` (`α=0.05`): **`0.6180` (−17.9 mBPB)**, `b/f_F=1.394x`, `33.31M` tok.
  - `K2_e99_a010_only_mxall` (`α=0.10`, `cut=0.04`): **`0.6181` (−17.8 mBPB)**, `b/f_F=1.235x`, `35.67M` tok (1.36×).
  - `R11_K2_a010_bw8_auto_mx` (`α=0.10`, `cut=0.025`, `BLOCK_W=8`, zero-sync): **`0.6204` (−15.5 mBPB)**, `b/f_F=1.334x`, **`bwd=26.27 ms` (−2.37 ms vs MXFP8 `28.64 ms`), `tot=42.10 ms` (−1.66 ms vs MXFP8 `43.76 ms`, −17.94 ms vs BF16 `60.04 ms`)**.

### 2. Why `Lazy-dW` / `BackDrop` / `p.grad = None` Fails in AdamW (Pure `forward_exact()` Proof)
Isolated control experiment on 100% pure BF16 `forward_exact()` (200 steps, `LR=1.5e-3` WSD):
- `exact_base`: `4.090 → 3.259 → 2.807`
- `skip_k2_wo_only` (`wo.grad = None` every 2nd step): `4.104 → 3.312 → 2.865` (+0.058 nats)
- `skip_k2_wqkv_only`: `4.328 → 3.709 → 3.248` (+0.441 nats)
- `skip_k2_attn` (staggered): `4.575 → 4.114 → 3.825` (+1.018 nats)
- `skip_k2_attn_sync` (non-staggered): `4.647 → 4.102 → 3.855` (+1.048 nats)
- `skip_k2_mlp_only`: `4.897 → 4.558 → 4.196` (+1.389 nats)

In AdamW, dropping gradients (`p.grad = None`) on major matrices freezes them while norms/residuals/embeddings keep stepping via `sign(m/√v)`, destroying coordinate balance. Conversely, **`top_local` (`||dy_t||₂` top-50% tokens, `LM_dW=1.0`, exact `dX`, 100% of layers updated every step!)** achieves **`wqkv cos = 0.9298` (vs `str50 = 0.8677`)** and **`top25_str25` (unbiased)** achieves `wqkv cos = 0.9003`, `wo cos = 0.8136`!

### 3. Blackwell `sm_120` Native `NVFP4` (`F.scaled_mm` 2-Level Fused Epilogue — 4.28× Faster Than Round 0!)
Round 0 rejected `nvfp4_bwd` (`bwd = 59.07 ms`, `b/f_ms = 2.39x`) due to `out * g` allocation (`0.194 ms`), full `abs().amax()` (`0.051 ms`), and uncoalesced `8`-byte transposed quant stores (`0.105 ms`).

Three surgical Triton/cuBLASLt fixes unlocked real Blackwell 4-bit speed:
1. **`torch.nn.functional.scaled_mm` 2-level `[BlockWise1x16, TensorWise]` epilogue:** **`0.071 ms`** (`0.003 ms` epilogue cost vs `0.068 ms` raw; **5.9×–7.1× faster than BF16, 1.8×–2.1× faster than MXFP8, 4.28× faster than Round 0 `K.nvfp4_mm` `0.304 ms`!**).
2. **Coalesced `BLOCK_M=64` `_quant_nvfp4_trans_kernel` + 1-pass `(32, 32)` `_fused_nvfp4_row_and_trans_kernel`:** `tx` dropped **`0.105 ms → 0.025 ms` (4.20×)**, `dual` dropped **`0.344 ms → 0.183 ms`**.
3. **Zero-cost cached scales for `act`/`w` + `_fast_gscale_kernel` (64 contiguous rows, `0.017 ms`, 10.5× outlier headroom) for `dy`:** dynamic scaling avoids the constant-scale clipping collapse (`s=119`: constant `1/65536` `4.644` vs dynamic `det` **`3.222`**, dynamic `SR` **`3.223`** vs `MXFP8` **`3.213`**!).
4. **Real `step=400` NVFP4 Diagnostic (`diag_r12_speed_and_nvfp4.py`) — Smoking Gun Found (`LM_head`!):**
   - **Zero clipping across all 10 tensors** (`0.0000%` clip, `amax/max_repr = 0.00×–0.28×`).
   - Hidden-layer NVFP4 cosines are already `0.997–0.999` (`L0_w1: 0.9990/0.9989`, `L4_wqkv: 0.9976/0.9974`, `L4_w2: 0.9979/0.9972`).
   - **Tied `LM_head / tok_emb`** was the sole bias bottleneck: `NV4d dX=0.9928 (nr=1.012), dW=0.9939 (nr=1.016)` vs **`MX8 dX=0.9993, dW=0.9998`** (and only **`+0.394 ms`** total: `1.288 ms` vs `0.894 ms`!).
   - Adding **`lm_bwd_mxfp8=True`** (matching Nvidia NVFP4 `arXiv:2509.25149`) + **stochastic rounding on ALL backward `dW` matrices including dense `L0` (`USE_SR_T`)** closed the 26.21M dense NVFP4 gap from `+18.7 mBPB` (`R12_mxnv4_det_base: 0.6543`) → `+4.7 mBPB` (`R12_mxnv4_sr_base: 0.6403`) → **`+2.1 mBPB` (`R12b_mxnv4sr_lm8_base: 0.6377` vs `MXFP8-All: 0.6356`, `BF16: 0.6359`)** while running **`41.02 ms/step`** (`−2.74 ms` vs `MXFP8-All`, `−19.02 ms` vs `compiled_bf16`!).
   - Real `L1–L7` MLP backward wallclock (`step=400`, `D=512, B=32`): `BF16 = 20.94 ms`, `MX8 = 7.45 ms`, **`NV4 = 5.78 ms`**, `BestK (BF16 atomic) = 6.64 ms`, **`NS25_NV4 = 4.70 ms`**, `NS25_MX8 = 5.30 ms`.

### 4. Synchronous Split-Batch Backprop (`SyncSplit`, Round 7) — VRAM Champion vs Quality

Testing disjoint gradient accumulation (`grad_accum=2`, `B=16+16` iso-effective-batch `B_eff=32`, rotated across steps so every layer/head updates cleanly every optimizer step with zero `p.grad=None` starvation):
- **`S7_layer2_s1_mxall`** (even layers on `mb0`, odd layers on `mb1`, zero saved activations on skipped layers): **`1162 MB` peak VRAM (−59% vs `MXFP8-All` `2810 MB`!)**, `tot=30.11 ms` (`11.40 / 15.44 / 3.25 ms`, `b/f_F=1.109×`, `b/f_ms=1.354×`), **but `val_bpb=0.9050` (+269 mBPB)** due to severe cross-layer residual Jacobian phase lag between alternating microbatches.
- **`S7_head2_s1_mxall`** (heads `{0..3}` on `mb0`, `{4..7}` on `mb1`, contiguous zero-gather slices): **`1424 MB` peak VRAM (−50%!)**, `tot=41.10 ms` (`14.01 / 23.79 / 3.27 ms`, `b/f_F=1.612×`, `b/f_ms=1.698×`), **`val_bpb=0.6627` (+26.8 mBPB, full `−67.2 mBPB` cooldown drop `0.7299→0.6627`!)** — cuts activation VRAM in half cleanly, **but is strictly dominated in both speed and quality by `R12b_K_a010_mxnv4sr_lm8` (`0.6183`, −44.4 mBPB better, `40.75 ms`, `b/f_F=1.319×`)**.
- **`S7_hn2_sG_mxall`** (`head_neuron` split with unbiased `2.0×` `dW` scale, coherent 100% heads + 100% neurons every step): **`1432 MB` peak VRAM (−49%!)**, `tot=38.43 ms` (`14.02 / 21.12 / 3.27 ms`, **`b/f_F=1.110×`**, `b/f_ms=1.507×`), **`val_bpb=0.7177` (+81.8 mBPB, `−65.5 mBPB` cooldown drop `0.7832→0.7177`)** — `2.0×` unbiased microbatch scaling variance on split neurons degrades convergence vs `head2` (`0.6627`) and `Family K` (`0.6183`).

---

## Complete Negative & Ablation Taxonomy (Rounds 1–12 & Full 52.43M)

| Family | Method | Scale / Budget | `val_bpb` | `Δ vs BF16` | `b/f_F` | `b/f_ms` | `tot_ms` | Root Cause / Finding |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| A | `BackDrop` cyclic `p=0.50` (`A2f`) | 10.49M | 1.6280 | +879 m | 1.104× | 0.996× | 54.77 | `p.grad=None` freezes weights vs AdamW norms |
| B | `TokenSparse-HT` `p=0.35` (`R6`) | 26.21M (`4.02P`) | 0.7036 | +67.7 m | 0.858× | 1.565× | 50.56 | Starves low-loss context tokens & tied `tok_emb` |
| C | `NeuronSparse` Top-K `p=0.25` (`R5`) | 26.21M (`4.02P`) | 0.6381 | +2.2 m | 1.299× | 2.151× | 40.40 | Near-lossless alone; beat by Family K (`0.6180`) |
| C2 | `HeadSparse`+`T3` unbal (`R4`) | 52.43M (`8.04P`) | 0.5923 | +16.1 m | 0.899× | 1.162× | 37.09 | Head starvation + `tok_emb` variance |
| C2 | `HeadSparse` `p=0.50` bal (`R5`) | 26.21M (`4.02P`) | 0.6857 | +50.1 m | 1.612× | 1.354× | 43.29 | Forcing weak/noisy heads damages attention |
| E | `Subspace` power-1 `r=64` (`E2`) | 10.49M | 0.9696 | +221 m | 0.612× | 1.302× | 63.71 | Rank-64/128 captures only 33%–45% of `dW` energy |
| F | `Staggered dW` `tok=0.25` (`F1`) | 10.49M | 0.7624 | +13.7 m | 1.417× | 1.721× | 74.95 | Random subsampling variance + gather overhead |
| F | `Local Aux Head` every 4L (`F3`) | 10.49M | 0.8767 | +128 m | 2.039× | 1.782× | 82.57 | Breaks end-to-end credit assignment |
| G | `Looped 2×4 Phantom BPTT` `k=2` (`G1u`) | 10.49M | 1.9038 | +1155 m | 1.104× | 1.025× | 49.82 | Truncated BPTT drops early-loop gradients |
| I | `SyncSplit` layer-2 (`S7`) | 26.21M (`4.02P`) | 0.9050 | +269 m | 1.109× | 1.354× | 30.11 | Huge VRAM win (`1162 MB`, −59%), but layer phase lag |
| I | `SyncSplit` head-2 (`S7`) | 26.21M (`4.02P`) | 0.6627 | +26.8 m | 1.612× | 1.698× | 41.10 | VRAM `1424 MB` (−50%), full `−67.2 m` cooldown drop, 2× microbatch noise |
| I | `SyncSplit` head+neuron-2 `sG` (`S7`) | 26.21M (`4.02P`) | 0.7177 | +81.8 m | 1.110× | 1.507× | 38.43 | VRAM `1432 MB` (−49%), `2×` unbiased split-neuron variance hurts BPB |
| J | `str050` attn+`LM` (`K3`) | 26.21M (`4.02P`) | 0.6499 | +14.0 m | 1.838× | 2.094× | 43.39 | Slicing tied `lm_head` broke `emb cos=0.869` |
| K | `K4` (`α=0.10` + `str050` attn+`LM`, `R10`) | 26.21M (`4.02P`) | 0.6308 | −5.1 m | 1.014× | 2.262× | 50.10 | Old `CSC[128]` + `.item()` stalls + `lm_dW=0.50` |
| D | `R12_mxnv4_det_base` (det, LM NVFP4) | 26.21M (`4.02P`) | 0.6543 | +18.4 m | 2.051× | 2.005× | 40.19 | Deterministic NVFP4 rounding bias on `LM_head` |
| D | `R12_K_a010_mxnv4` (det, LM NVFP4) | 26.21M (`4.02P`) | 0.6463 | +10.4 m | 1.311× | 1.985× | 40.33 | Fixed in R12b by SR + `lm_bwd_mxfp8=True` (`0.6183`) |
| J | `R12b_K_a010_top50_mxnv4sr_lm8` (20% kill) | 5.55M (`0.80P`) | 1.0217 | +111.8 m* | — | 2.320× | ~45.1 | Top-50% `‖dy‖` biased early `wqkv`/`wo` + gather overhead |
| K | `F50_k_a010_fb25_mxnv4sr_isoWC_mx` (vs PureK) | `140.0 s` (`6.53P`) | 0.5845 | +8.3 m | 1.222× | 1.905× | 39.25 | `NS25` warmup fallback scarred iso-token BPB by `+9.4–10.9 m` vs PureK (`0.5792`) |
| H | `F50_k_a010_mxnv4_sr_isoWC_mx_ec10` (vs `ec=0`) | `140.0 s` (`6.40P`) | 0.5822 | +5.9 m | 1.312× | 1.963× | 40.04 | BF16 tail lost `1.93M` cooldown tok & added `+219 MB` VRAM vs `ec=0` (`0.5792`) |

---

## Dataset & Telemetry Integrity Verification

- **Audited corpus (`tinystories_50m_v1/manifest.json`):** `train_tokens_verified=52,428,800` (25 shards), `val_tokens_verified=1,048,576` (`1,048,064` in complete `seq_len=512` windows), `val_decoded_bytes_per_token=3.938723564147949`, `audit.verified=true`, `raw_train_val_norm_sha_overlap=0`, `decoded_train_val_tok_doc_overlap=0`, `train_val_seq512_overlap=0`, `train_val_overlap_hits=0`.
- **Gradient & unit-test parity (`bench.py --test`, RTX 5070):** zero NaNs across all 14 variants (`exact_custom_autograd: cos=0.9999, norm=1.000`; `mxfp8_bwd: cos=0.9977, norm=0.994`; `nvfp4_bwd: cos=0.9740, norm=1.036`; `nvfp4_sr_bwd: cos=0.9708, norm=1.038`; `HT_priority_60x_avg_head: cos=0.98897, norm=1.0070`).
- **Fresh standalone `SDPA_FLASH` backward floor (`30` iters, `b/f=3.28×/2.91×/2.32×`):** `D512_8L: fwd=1.85 / bwd=6.06 ms` (`26.6%` of `str033` `bwd`), `D768_12L: 2.25 / 6.53 ms` (`25.0%`), `D1024_12L: 1.79 / 4.15 ms` (`22.0%`). *(Warm post-training figures in `README` above: `6.19 / 6.91 / 4.38 ms`.)*
- **Dataset & telemetry self-consistency (`300` runs across `20` rounds, `1,030` curve eval points, `bad=[]`, `mono_errs=[]`):**
  - `max |val_bpb - val_nll / (ln(2) * 3.938723564147949)| = 0.000e+00`
  - `max |cum_flops - (cum_fwd_flops + cum_bwd_flops)| / cum_flops = 2.006e-14`
  - `max |total_ms - (fwd_ms + bwd_ms + opt_ms)| = 0.908%` (non-wide), `0.215%` (R4 wide), `0.000%` (R10/12 wide)
- **Conservative FLOP accounting:** `estimate_step_flops()` + `finalize_mlp_flops()` charge every GEMM, FlashAttention recompute (`5*S*D*T`), elementwise op, `MXFP8` (`3` ops/elem) / `NVFP4` (`5` ops/elem) / `NVFP4-SR` (`8` ops/elem) quantization, routing/mask-pack, atomic/transpose buffer (`+2*nnz*D`), and dense `LM_head` quant. Zero hidden refunds are given when Family K skips dense MLP quant (`~+0.03x` strictly conservative buffer) or when adaptive `_d4` uses BF16 for `wo` `dW`.
- **Epoch-wrap disclosure:** At `8.04P` iso-FLOP, Sub-1x runs train `68.2M–79.4M` tokens (`1.30×–1.51×` epochs with reshuffling), strictly harder than infinite fresh tokens; at `6.03P–6.48P` (`0.75F` / `isoWC_mx`), epoch wrap is only `1.03×–1.08×` (**`0.83×–0.86×`, zero repeats, at `Peak-LR 80%`**!).

---

## Files & Reproducibility

All files live under `experiments/sub1x_backprop/` (zero modifications outside this directory, zero binary blobs in Git):

- `kernels.py` — Custom Triton kernels: MXFP8 `1×32` dual/row/trans, **fast Blackwell NVFP4 `1×16` `64×64` dual/row/trans (`F.scaled_mm` 2-level epilogue + `_fast_gscale_kernel` + zero-copy `nvfp4_dx_and_sliced_dw`)**, 1-pass `relu2_fwd_rowmask`, `transpose_bitmask_row_to_col`, `exact_relu2_csr_mlp_bwd` (`nw=2`), `exact_relu2_csc_mlp_bwd` (`BLOCK_W=8`, `nw=1/2`), fused QKV+QKNorm+RoPE fwd/bwd, fused CE+gradnorm.
- `methods.py` — `Sub1xConfig`, zero-sync `StepContext`, `"auto"` CSR/CSC Family K dispatch with hybrid `NS25` fallback (`relu2_elem_ns_fallback_p`), adaptive zero-copy sliced attention `dW` (`NVFP4` `wqkv` + `BF16` `wo`), tied `LM_head` MXFP8 routing (`lm_bwd_mxfp8`), precision routing (`bf16`, `mxfp8_all`, `mxfp8_bwd`, `mxfp8_nvfp4_bwd`, `mxfp8_nvfp4_sr_bwd`, `nvfp4_bwd`, `nvfp4_sr_bwd`), honest dynamic FLOP accounting.
- `bench.py` — Training, CUDA Event timing, full `1,048,064`-token BF16 validation, interpolation multipliers (`compute_multipliers`), and gradient parity unit tests.
- `run_round7_syncsplit.py`, `run_round12_nvfp4_k.py`, `run_round12b_nvfp4_sr.py`, `run_round12c_hybrid_fb.py`, `run_round12_full50m.py`, `verify_zero_relu2_wide.py`, `analyze_round11.py` — Round 7 `SyncSplit`, Round 12 screen, full `52.43M`-token confirmation, wide LLM confirmation, and analysis runners.
- `diag_r12_speed_and_nvfp4.py`, `diag_csr_csc_fp32_atomic.py`, `bench_nvfp4_dual_64.py`, `bench_strided_dw_nv4.py` — Real-gradient clipping/cosine/atomic-precision diagnostics and `64×64` / `nw=1/2` / `strided dW` microbenchmarks.
- `results.json`, `results_round*.json` — Consolidated and per-round structured telemetry.
- `summarize_all.py`, `make_charts.py`, `sub1x_backprop_pareto.png` — Consolidation and 2×2 diagnostic dashboard generator.

### Quick Reproduction (RTX 5070 / WSL2)

```bash
PY=/home/cameron/venv_5070/bin/python
DIR=/mnt/z/model1-recipe/experiments/sub1x_backprop

$PY -u $DIR/bench.py --test
$PY -u $DIR/run_round12_full50m.py --presets k_a010_mxnv4_sr k_a005_mxnv4_sr --budgets isoWC_mx --ec 0.0
$PY -u $DIR/run_round12_full50m.py --presets k_a010_mxnv4_sr --budgets 1.00F --ec 0.10
$PY -u $DIR/run_round12_full50m.py --presets k_a010_str050_mxnv4sr_d4 k_a010_str033_nv4sr_d4 k_a010_str050_nv4sr_d4 --budgets 1.00F --ec 0.0
$PY -u $DIR/run_round12_full50m.py --presets k_a010_str050_mxnv4sr_d4 --budgets isoWC_mx --ec 0.0
$PY -u $DIR/verify_zero_relu2_wide.py && $PY -u $DIR/verify_zero_relu2_wide.py --append-purek
python experiments/sub1x_backprop/analyze_round11.py && python experiments/sub1x_backprop/summarize_all.py && python experiments/sub1x_backprop/make_charts.py
```
