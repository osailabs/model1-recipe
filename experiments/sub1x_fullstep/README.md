# EXP-0130 — Breaking the Remaining Two LLM Training Walls on Blackwell (`sm_120`)

Stacks **Native Blackwell `NVFP4` Forward + `M4` `ReLU²` `W2` CSR Zero-Skipping (`Wall 1`)** and **Sub-1x `SWA+Sink` Attention Backward (`Wall 2`)** cleanly on top of **EXP-0128** (`experiments/sub1x_backprop/` — `Family K ReLU² CSR/CSC + Blackwell NVFP4-SR + tied LM_head MXFP8`, untouched read-only).

![EXP-0130 4-Panel Pareto & Breakdown](sub1x_fullstep_pareto.png)

> **Status: Phase 1 & Phase 2 Complete** on RTX 5070 (`sm_120`, 12 GB, WSL2 Ubuntu, `torch 2.11.0+cu128`, `triton 3.6.0`).
> Protocol matches EXP-0128 verbatim: `tinystories_50m_v1` (`52,428,800` train tokens), **full `1,048,064`-token exact BF16 held-out validation** (`val_bytes_per_token = 3.938723564147949`), WSD `lr=1.5e-3` (`warmup=0.05`, `cooldown=0.20`). Unconfounded **Peak-LR `80%`** multipliers are reported alongside final `100%` multipliers and exact epoch-wrap ratios.

## Headline Results (`Full 52.43M`-Token Confirmations)

| Run (`D512_8L`, `B=32`, `T=512`, full `1.048M` BF16 val) | Budget | Final BPB | `bpb@80%` (Peak LR) | `tok` (`ep`) | `F (P)` | `wc (s)` | `tot_ms` (`f / b / o`) | `b/f_F` | `M_WC` vs BF16 (Pk80) | `M_WC` vs MX8 (Pk80) | `M_FLOP` vs BF16 (Pk80) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `EXP-0128 BF16` | `1.00T` | `0.5762` | `0.6347` | `52.43M (1.00)` | `8.035` | `193.0` | `60.19` (`18.75/37.90/3.53`) | `2.041×` | `1.000×` | — | `1.000×` |
| `EXP-0128 MXFP8-All` | `isoWC_mx` | `0.5780` | `0.6376` | `52.28M (1.00)` | `8.037` | `140.2` | `43.87` (`11.83/28.66/3.37`) | `2.050×` | `1.377×` | `1.000×` | — |
| `EXP-0128 k_a010_mxnv4_sr` | `isoWC_mx` | `0.5792` | `0.6341` | `56.85M (1.08)` | `6.476` | `140.0` | `40.08` (`12.35/24.30/—`) | `1.260×` | `1.363×` | `0.997×` | `1.227×` |
| `EXP-0128 k_a010_str050_mxnv4sr_d4` | `1.00F` | `0.5740` | `0.6287` | `77.07M (1.47)` | `8.035` | `192.9` | `40.68` (`13.02/24.18/—`) | `1.069×` | `1.009×` | `0.739×` | `1.009×` |
| `EXP-0128 k_a010_str050_mxnv4sr_d4` | `isoWC_mx` | `0.5917` | — | `55.90M (1.07)` | `5.832` | `140.0` | `40.65` (`13.02/24.13/—`) | `1.070×` | `1.299×` | `0.952×` | `1.298×` |
| `F130_fs_v2_nv4c` (Wall 1 NVFP4) | `isoWC_mx` | `0.5795` | `0.6314` | `60.72M (1.16)` | `6.903` | `140.0` | `37.39` (`10.78/23.37/3.21`) | `1.250×` | `1.361×` (`1.431×`) | `0.996×` (`1.075×`) | `1.150×` (`1.204×`) |
| `F130_fs_v2_mx8_swa32_w2` (Wall 2) | `isoWC_mx` | `0.5768` | `0.6313` | `65.06M (1.24)` | `7.187` | `140.0` | `35.14` (`11.88/19.99/3.22`) | `1.192×` | `1.376×` (`1.449×`) | `1.006×` (`1.097×`) | `1.116×` (`1.161×`) |
| `F130_fs_v2_nv4c_swa64_w2` | `isoWC_mx` | **`0.5760`** | **`0.6284`** | `65.16M (1.24)` | `7.580` | `140.0` | `35.11` (`10.79/21.03/3.23`) | `1.302×` | `1.380×` (`1.498×`) | `1.010×` (`1.131×`) | `1.061×` (`1.143×`) |
| **`F130_fs_v2_nv4c_swa32_w2`** | `isoWC_mx` | **`0.5759`** | **`0.6283`** | `67.55M (1.29)` | `7.699` | `140.0` | **`33.84`** (`10.78/19.78/3.21`) | `1.255×` | **`1.381×` (`1.513×`)** | **`1.010×` (`1.147×`)** | `1.045×` (`1.138×`) |
| `F130_fs_v2_full_nv4c_w2a10_swa32` | `isoWC_mx` | `0.5771` | `0.6311` | `67.81M (1.29)` | `7.130` | `140.0` | **`33.70`** (`10.73/19.70/3.22`) | `1.320×` | `1.374×` (`1.459×`) | `1.005×` (`1.110×`) | **`1.123×` (`1.176×`)** |
| `F130_fs_v2_nv4c_swa64_w2` | `1.00F` | `0.5730` | `0.6257` | `69.86M (1.33)` | `8.037` | `149.9` | `35.08` (`10.77/21.04/3.22`) | `1.277×` | `1.305×` (`1.482×`) | `0.955×` (`1.118×`) | `1.013×` (`1.140×`) |
| `F130_fs_v2_nv4c_swa32_w2` | `1.00F` | `0.5737` | `0.6263` | `73.20M (1.40)` | `8.036` | `153.1` | `34.06` (`10.77/20.05/3.20`) | `1.172×` | `1.275×` (`1.453×`) | `0.933×` (`1.100×`) | `1.011×` (`1.137×`) |
| **`F130_fs_v2_full_nv4c_w2a10_swa32`** | **`1.00F`** | **`0.5710`** | **`0.6242`** | `77.82M (1.48)` | `8.036` | `160.1` | **`33.56`** (`10.72/19.62/3.19`) | `1.304×` | `1.233×` (`1.447×`) | `0.903×` (`1.092×`) | `1.022×` (**`1.178×`**) |
| `F130_fs_v2_full_str050_nv4c_w2a10_swa32` | `1.00F` | `0.5805` | `0.6334` | `88.13M (1.68)` | `8.036` | `179.6` | `33.16` (`10.77/19.14/3.20`) | `1.121×` | `1.057×` (`1.125×`) | `0.773×` (`0.890×`) | `0.983×` (`1.039×`) |

- **Exact epoch-wrap disclosure:** `TinyStories` contains `52.43M` unique tokens (`1.00ep`); `isoWC_mx` runs cover `1.16–1.29ep` and `1.00F` runs cover `1.33–1.68ep` (matching EXP-0128 `F50_k_a010_str050_mxnv4sr_d4_1.00F` at `1.47ep`). **Peak-LR `80%`** metrics (`0.6242–0.6314` vs BF16 `0.6347` / MX8 `0.6376`) avoid WSD cooldown confounding.
- **`F130_fs_v2_full_nv4c_w2a10_swa32` (`w2hit = 48%–52%` at `D=512`, `96%` at `D=1024`)** sets a new best `1.00F` score (**`0.5710` BPB**, `-5.2 mBPB` vs BF16, `-7.0 mBPB` vs MXFP8-All, `-3.0 mBPB` vs EXP-0128 `str050`), with reproducible `M_FLOP` Peak80 (`1.176×` vs `1.178×`).

## Wide LLM Throughput Shootout (`RTX 5070 sm_120`, real trained sparse checkpoints)

| Scale | Preset | `fwd_ms` | `bwd_ms` | `opt_ms` | `f+b (ms)` | `tot (ms)` | `attn f/b (b/f)` | `b/f_F` | `f+b` vs BF16 | `f+b` vs MX8 | `tot` vs BF16 | `tot` vs MX8 | `w2hit` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `D512_8L` | `compiled_bf16` | `18.85` | `36.94` | `3.58` | `55.79` | `59.37` | `1.55/5.95 (3.84×)` | `2.041×` | `1.00×` | — | `1.00×` | — | `0%` |
| `D512_8L` | `mxfp8all_fused` | `11.89` | `28.43` | `3.50` | `40.32` | `43.81` | `1.55/5.95 (3.84×)` | `2.047×` | `1.38×` | `1.00×` | `1.36×` | `1.00×` | `0%` |
| `D512_8L` | `k_a010_str050_mxnv4sr_d4` (E128) | `11.85` | `22.39` | `3.29` | `34.24` | `37.53` | `1.55/5.95 (3.83×)` | `1.029×` | `1.63×` | `1.18×` | `1.58×` | `1.17×` | `0%` |
| `D512_8L` | **`fs_v2_full_str050_nv4c_w2a10_swa32`** | `10.86` | `19.38` | `3.21` | **`30.24`** | **`33.46`** | **`1.55/3.13 (2.01×)`** | `1.089×` | **`1.84×`** | **`1.33×`** | **`1.77×`** | **`1.31×`** | `69%` |
| `D768_12L` | `compiled_bf16` | `25.50` | `52.12` | `8.34` | `77.62` | `85.97` | `1.82/6.48 (3.56×)` | `2.030×` | `1.00×` | — | `1.00×` | — | `0%` |
| `D768_12L` | `mxfp8all_fused` | `14.04` | `33.99` | `7.90` | `48.02` | `55.92` | `1.82/6.48 (3.56×)` | `2.034×` | `1.62×` | `1.00×` | `1.54×` | `1.00×` | `0%` |
| `D768_12L` | `k_a010_str050_mxnv4sr_d4` (E128) | `14.17` | `26.11` | `7.87` | `40.28` | `48.15` | `1.81/6.48 (3.57×)` | `0.883×` | `1.93×` | `1.19×` | `1.79×` | `1.16×` | `0%` |
| `D768_12L` | **`fs_v2_nv4c_swa32_w2`** | `12.32` | `22.96` | `7.98` | **`35.27`** | **`43.25`** | **`1.82/3.58 (1.97×)`** | **`0.986×`** | **`2.20×`** | **`1.36×`** | **`1.99×`** | **`1.29×`** | `0%` |
| `D1024_12L` | `compiled_bf16` | `20.88` | `43.22` | `13.15` | `64.10` | `77.25` | `1.24/4.16 (3.35×)` | `2.023×` | `1.00×` | — | `1.00×` | — | `0%` |
| `D1024_12L` | `mxfp8all_fused` | `10.27` | `24.14` | `12.82` | `34.41` | `47.23` | `1.24/4.16 (3.35×)` | `2.027×` | `1.86×` | `1.00×` | `1.64×` | `1.00×` | `0%` |
| `D1024_12L` | `k_a010_str050_mxnv4sr_d4` (E128) | `10.28` | `19.49` | `12.82` | `29.77` | `42.59` | `1.24/4.17 (3.35×)` | `0.843×` | `2.15×` | `1.16×` | `1.81×` | `1.11×` | `0%` |
| `D1024_12L` | **`fs_v2_full_nv4c_w2a10_swa32`** | **`9.56`** | **`17.27`** | `12.82` | **`26.82`** | **`39.64`** | **`1.24/2.39 (1.93×)`** | `1.292×` | **`2.39×`** | **`1.28×`** | **`1.95×`** | **`1.19×`** | **`96%`** |
| `D1024_12L` | `fs_v2_rht16c` (RHT16 fwd only) | **`9.36`** | `19.60` | `12.82` | `28.96` | `41.78` | `1.25/4.15 (3.34×)` | `1.023×` | `2.21×` | `1.19×` | `1.85×` | `1.13×` | `0%` |

- Note on `opt_ms`: on consumer 12 GB RTX 5070, FP32 master AdamW is `12.8 ms` (`32%` of `tot_ms` at `D1024_12L`), capping `tot` speedup at `1.95×` even while compute step `f+b` hits **`2.39×` vs BF16 / `1.28×` vs MXFP8-All**.
- Note on `b/f_F` with `w2a10`: skipping `96%` of `W2` forward FLOPs shrinks **forward** FLOPs, which raises the `bwd/fwd` ratio (`1.025× → 1.369×`) even while reducing **total** step latency (`42.11 → 41.50 ms`).

## Breaking the Attention Backward Wall (`T = 512 / 1024 / 2048`, fixed symmetric `qb_stop`)

| Context (`Dh=64`) | `SDPA_FLASH` (`fwd / bwd`, `b/f`) | `SWA 64×64 w=2` | `SWA 64×64 w=1` | `SWA 64×32 w=2` | `SWA 64×32 w=1` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `T=512` (`B=8, H=16`) | `0.103 / 0.361 ms` (`3.52×`) | `0.281 ms` (`2.74×`, `1.29×` spd) | `0.245 ms` (`2.39×`, `1.48×` spd) | `0.211 ms` (`2.06×`, `1.71×` spd) | `0.197 ms` (`1.92×`, `1.84×` spd) |
| `T=1024` (`B=2, H=16`) | `0.105 / 0.281 ms` (`2.67×`) | `0.187 ms` (`1.77×`, `1.51×` spd) | `0.166 ms` (`1.57×`, `1.70×` spd) | `0.130 ms` (`1.24×`, `2.16×` spd) | **`0.119 ms` (`1.13×`, `2.36×` spd)** |
| `T=2048` (`B=2, H=16`) | `0.324 / 0.887 ms` (`2.74×`) | `0.354 ms` (`1.09×`, `2.51×` spd) | **`0.318 ms` (`0.98×`, `2.79×` spd)** | **`0.245 ms` (`0.76×`, `3.62×` spd)** | **`0.223 ms` (`0.69×`, `3.97×` spd)** |

## `0.25T` (13.1M-tok) Convergence Screen & Honest Negative Findings

Full results in [results_exp130_screen25.json](file:///Z:/model1-recipe/experiments/sub1x_fullstep/results_exp130_screen25.json) (all `nan=False`, exact `1.048M` BF16 val):
- **Wall 1 winners vs `k_a010_mxnv4_sr` (`0.7226 @ 38.67 ms`)**: `fs_v2_nv4c` **`0.7280 @ 37.06 ms`** (`+5.4 mBPB`, `-1.61 ms`), `fs_v2_nv4c_w2a10` **`0.7287 @ 37.40 ms`** (`+6.1 mBPB`, shares exact `k_a010` mask with zero extra launch!), `fs_v2_rht16c` `0.7309 @ 37.81 ms` (and beat `nv4c` under `str050`: `0.7535` vs `0.7556`; at `D=1024`, `quant_nvfp4_rht16_row` is **`30%` faster** than `quant_nvfp4_row_64`: `0.021` vs `0.030 ms`!).
- **Wall 2 winners**: `fs_v2_mx8_swa32_w2` **`0.7295 @ 35.67 ms`** (`+6.9 mBPB`, `-3.00 ms`), `fs_v2_nv4c_swa64_w2` **`0.7316 @ 35.35 ms`**, `fs_v2_nv4c_swa32_w2` **`0.7349 @ 34.24 ms`** (`-4.43 ms` faster than `k_a010_mxnv4_sr`), `fs_v2_nv4c_swa64_w1` `0.7350 @ 34.62 ms` (dominated by `swa32_w2`).
- **Negative / Roofline Findings (explicitly kept for scientific record):**
  1. **COO atomic `ResRound-SAR` (`_sar_sparse_residual_mm_kernel`)**: `1.12–2.75 ms`/linear (`10×` slower than dense GEMM) due to random-row BF16 `tl.atomic_add`.
  2. **`ChanSAR16` prototype**: `mse = 0.023–0.029` (`10×` worse than `NV4_c`) because outlier columns were not zeroed before NVFP4 quant (double-counted), and `0.161–0.482 ms` (slower than `NV4_c`).
  3. **Live `ResRound-AWR` (`fs_v2_nv4c_awr8`)**: real trained TinyStories activation kurtosis is only `3.5–17.6` (not `100`), so AWR yields **`+0.0 mBPB`** (`0.7280` vs `0.7280`) while costing `+2.0 ms` (`D512`) to `+8.2 ms` (`D1024`).
  4. **Stale cached `W_q` (`fs_v2_nv4c_awr8_w`, refreshed every 8 steps)**: diverges to **`1.6801`** BPB (delayed weight updates corrupt forward/backward gradient alignment).
  5. **FP8 Triton FlashAttention-2 Backward (`fs_a2_fp8_attn`) on `sm_120`**: `11.83 ms` (`10.62×` b/f) at `D1024` / `15.55 ms` (`11.23×`) at `D512` (even loop-hoisted `A2_FP8h`/`A2_FP8qk` ran `0.405–0.515 ms` vs BF16 `0.343 ms` per layer) due to inline `cvt`, `sds` reductions, register pressure, and no Hopper WGMMA on consumer Blackwell.
  6. **Exact zero-skipping `ReLU²` causal attention (`fs_a3_relu2_attn`)**: fails to converge (`2.8271` BPB) when dropped into a standard RoPE+QK-Norm Transformer at `lr=1.5e-3`.
  7. **`NV4CSR` & `CSC8` forward `W2`**: slower than `BF16` `CSR nw=1` (`0.299–0.656 ms` vs `0.136 ms` at `D1024 L6 a=0.03`).
  8. **Stacking `str050` (`attn_dw_slice_p=0.50`) on top of `NVFP4-All + SWA32`**: hurts `1.00F` by **`+9.5 mBPB`** (`0.5710 → 0.5805`) and `0.25T` by **`+20.7 mBPB`** (`0.7349 → 0.7556`) for `~0 ms` wallclock gain.

## Key Phase 1 CPU FP64 Findings

1. **Sink-Safe FP8 FlashAttention-2 Backward (`A2`/`A3`)**: On spiky causal LLM attention (`98.6%` `< 1e-3`, `T=512`), all-FP8 `QK+dP` collapses `cos dQ=0.00865` and `BF16 QK^T + FP8 dP` gives `cos dQ=0.88218`; keeping `QK^T` and `dP` in BF16/FP32 lifts `dQ=0.99384, dK=0.99951, dV=0.99953`.
2. **Wall 1 Synthetic Heavy-Tail (`kurt=12.3 → 1261.4`)**: `M1_SAR_1%` cuts MSE `1.19×–2.22×`, `M2_SAR1%+AWR` cuts `1.22×–2.30×` (`5.87×` OOS on rank-4 shifted anisotropic), `M3_RHT16` crushes kurtosis `1261.4 → 81.84`.
3. **Exact Zero-Skipping Parity**: `W2` exact `a=0.00` `cos=1.0000000000` (`max_err=3.33e-16`); `ReLU²` attn central finite-diff `rel_err <= 5.34e-10`.

## Files & Reproduction

- [kernels_fullstep.py](file:///Z:/model1-recipe/experiments/sub1x_fullstep/kernels_fullstep.py), [methods_fullstep.py](file:///Z:/model1-recipe/experiments/sub1x_fullstep/methods_fullstep.py), [bench_fullstep.py](file:///Z:/model1-recipe/experiments/sub1x_fullstep/bench_fullstep.py), [reference_math.py](file:///Z:/model1-recipe/experiments/sub1x_fullstep/reference_math.py), [test_cpu_ref.py](file:///Z:/model1-recipe/experiments/sub1x_fullstep/test_cpu_ref.py), [plot_fullstep.py](file:///Z:/model1-recipe/experiments/sub1x_fullstep/plot_fullstep.py)
- Telemetry: [results_fullstep.json](file:///Z:/model1-recipe/experiments/sub1x_fullstep/results_fullstep.json), [results_exp130_full50m.json](file:///Z:/model1-recipe/experiments/sub1x_fullstep/results_exp130_full50m.json), [results_exp130_wide.json](file:///Z:/model1-recipe/experiments/sub1x_fullstep/results_exp130_wide.json), [results_exp130_screen25.json](file:///Z:/model1-recipe/experiments/sub1x_fullstep/results_exp130_screen25.json), [results_diag_real.json](file:///Z:/model1-recipe/experiments/sub1x_fullstep/results_diag_real.json)
- Chart: [sub1x_fullstep_pareto.png](file:///Z:/model1-recipe/experiments/sub1x_fullstep/sub1x_fullstep_pareto.png)

```bash
# CPU verification
CUDA_VISIBLE_DEVICES="" uv run python experiments/sub1x_fullstep/test_cpu_ref.py
uv run ruff check experiments/sub1x_fullstep/
uv run python tools/check_layering.py

# Regenerate chart (CPU-only)
uv run --with matplotlib --with numpy python experiments/sub1x_fullstep/plot_fullstep.py
```
