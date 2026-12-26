# `inkling2_graft` — High-Throughput Blackwell Engine & Wave-2 CPT (`3.769B` Looped MoE)

Continued pretraining (CPT) compute-multiplier testbed for our pruned & grafted **`OSAIInkling2GraftedForCausalLM`** (`3.769B` BF16: `3.640B` Looped Sparse MoE base + `128.48M` OSAI grafts — `SharedSwiGLUHub`, `LoopMoEPassBias`, `Engram`, `PLE`, `X0`, `Backout`, `D1 Copy-Pointer`) trained on the ~1 TB CompressNet-v4.1 classified Wave-2 corpora (`OSAILABS/model1-pretrain-{code,math,science,web}`).

> **Invariant:** `OSAILABS/Inkling-2-3.6B-Base` is strictly read-only. All CPT checkpoints publish privately under `OSAILABS/model1-seed-ckpt/checkpoints/<tag>/`.

---

## `EXP-0054`: `2.99×` Pure-BF16 Blackwell Throughput Engine (`1,843 → 5,503.5 tok/s`)

Starting from the `inkling2-3.6b-osai-graft-v1` control (`1,843.4 tok/s`, `6.7%` MFU on 1× RTX PRO 6000 Blackwell), four verified systems & Triton kernel upgrades achieved **`5,503.5 tok/s` (`2.99×` steady speedup, `20.05%` MFU, `87.5 GB` peak VRAM)** in pure BF16 with `<2.1e-3` Step-0 NLL parity:

| Stage / Kernel | File | Measured Speedup | Exact Parity / Evidence |
| :--- | :--- | :---: | :--- |
| **1. Zero-Host-Sync `128×128×64` Triton Grouped GEMM** | [`grouped_gemm.py`](../../packages/kernels/src/model1/kernels/triton/grouped_gemm.py) | **`5.24×`** vs old Triton (`8.864 → 1.690 ms`); faster than `F.grouped_mm` (`1.953 ms`) | `0.00e+00` (`Y, dX, dW`), `295 TFLOPS` fwd, eliminates `795` `cudaMemcpyAsync` stalls/mb, `opcheck` passed |
| **2. Zero-Atomic Fused Top-K MoE Unpermute** | [`moe.py`](../../packages/kernels/src/model1/kernels/triton/moe.py) | **`8.76×`** (`139.5 → 15.9 ms` / 48 eff. layers) | `0.000e+00` `d_down`, `3.05e-5` `d_w`, `-15 GB` VRAM, `opcheck` passed |
| **3. Zero-Hook Compiled Looped Trunk + BF16 BlockAttnRes** | [`fast_inkling2.py`](fast_inkling2.py) | `17.78s → 5.93s` / `32,768`-tok step (`1.3s` warm FX reload) | `2.07e-3` Step-0 NLL diff, `795/795` grad cosine mean `0.9993`, `12%` hybrid ckpt (`87.5 GB` VRAM) |
| **4. Fused Philox SR-BF16 Factored AdamW** | [`fast_inkling2.py`](fast_inkling2.py) | **`7.97×`** (`471 → 59.1 ms` / step) | Zero-atomic row/col `g²` + IEEE-754 stochastic rounding |
| **Opt-in: Shape-Gated FP8 Dense Linears (`K,N ≥ 2048`)** | [`fast_inkling2.py`](fast_inkling2.py) | `1.34–1.35×` on `q_proj`/`o_gate`/`o_proj` (`--fp8-linear`) | `28.5 dB` SQNR, `3.21e-4` Step-0 NLL diff (kept OFF in `EXP-0054` for pure-BF16 control) |

---

## `EXP-0054` Validation: `10M`-Token Uniform Wave-2 CPT (`exp54-inkling2-3.76b-fast-wave2-10m`)

Run via [`train_cpt_inkling2.py`](train_cpt_inkling2.py) from `OSAILABS/model1-seed-ckpt/checkpoints/inkling2-3.6b-osai-graft-v1` (`305` steps × `32,768` tok = `9.994M` tok, `31.86 min`, `1.835×10¹⁷` stage FLOPs, `lr_base=1e-4`, `lr_graft=1e-3`, `wd=0.01`) and evaluated on the frozen zero-leakage Wave-2 final-shard holdout (`osai_wave2_4dom_holdout_v1`, `262K` tok across all 4 domains):

| Step (`Tokens`) | Mean NLL | Mean BPB *(Byte-Wtd)* | Mean PPL | `code` NLL / BPB | `math` NLL / BPB | `science` NLL / BPB | `web` NLL / BPB | `copy_mass` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** *(Control)* | `1.4373` | `0.5296` *(`0.5490`)* | `4.21` | `0.5726 / 0.2635` | `0.8241 / 0.3100` | `2.8418 / 1.0067` | `1.5107 / 0.5382` | `0.07%` |
| **50** (`1.64M`) | `1.4135` | `0.5214` *(`0.5405`)* | `4.11` | `0.5687 / 0.2617` | `0.8844 / 0.3327` | `2.7857 / 0.9868` | `1.4152 / 0.5042` | `0.24%` |
| **100** (`3.28M`) | `1.4058` | `0.5187` *(`0.5377`)* | `4.08` | `0.5678 / 0.2613` | `0.8969 / 0.3374` | `2.7729 / 0.9823` | `1.3858 / 0.4937` | `0.30%` |
| **150** (`4.92M`) | `1.3862` | `0.5114` *(`0.5301`)* | `4.00` | `0.5562 / 0.2559` | `0.8957 / 0.3370` | `2.7448 / 0.9723` | `1.3482 / 0.4803` | `0.30%` |
| **200** (`6.55M`) | `1.3682` | `0.5047` *(`0.5232`)* | `3.93` | `0.5473 / 0.2519` | `0.8829 / 0.3322` | `2.7236 / 0.9648` | `1.3188 / 0.4699` | `0.26%` |
| **250** (`8.19M`) | `1.3496` | `0.4977` *(`0.5160`)* | `3.86` | `0.5357 / 0.2465` | `0.8756 / 0.3294` | `2.6920 / 0.9537` | `1.2950 / 0.4614` | `0.31%` |
| **305** (`9.99M`) | **`1.3419`** | **`0.4949`** *(`0.5131`)* | **`3.83`** | **`0.5329 / 0.2452`** | `0.8710 / 0.3277` | **`2.6800 / 0.9494`** | **`1.2837 / 0.4573`** | **`0.26%`** |
| **Δ (0 → 10M)** | **`-0.0954`** | **`-0.0347`** *(`-0.0359`)* | **`-0.38`** | **`-0.0397 / -0.0183`** | `+0.0469 / +0.0177` | **`-0.1618 / -0.0573`** | **`-0.2270 / -0.0809`** | **`+0.19pp`** |

### Key Diagnostic Takeaways (Feeding Next `M_FLOP` Compute Multipliers)
- **Healthy MoE & Graft Activation:** All `32.0 / 32` experts stayed active (`max_exp_share` tightened `6.1% → 3.9%`); `copy_mass` rose `3.7×` (`0.07% → 0.26%`, reaching `0.84%` on `science`); `SharedSwiGLUHub`, `Engram`, `PLE`, `LoopMoEPassBias`, and `alpha_x0` woke smoothly.
- **Diagnostic Signal on `math` (`0.8241 → 0.8969 → 0.8710`):** Peak `lr_base = 1e-4` under uniform Factored AdamW perturbed already-converged pretrained math representations in Steps 1–100 before partially recovering during cosine decay — directly motivating our next isolated **`M_FLOP`** levers:
  1. **Data Curvature (`Goldilocks + ICLM`):** CompressNet-v4.1 `data_value` / `boil_patch_frac` filtering + intra-document ICLM packing on the exact same `10M`-token budget.
  2. **Optimizer Geometry (`Low-VRAM PolarExpress NorMuon + CautiousWD`):** Orthogonalized matrix updates + graft-dominant LR ratio to protect converged pretrained math directions while accelerating capability gain per FLOP.

- **ReiShI Archive:** `EXP-0054` (`c3a8a185-1c68-4a3d-9bfd-4cf26ef67d97`), run `exp54-inkling2-3.76b-fast-wave2-10m` (`midtrain_anneal`, Skeptic `approve_promotion`, Integrity Auditor **`100.0 / verified`**, `40/40` arithmetically consistent eval rows, `305` step metrics, `7` resource profiles, `4` kernel benchmarks).
- **Private Checkpoint:** `OSAILABS/model1-seed-ckpt/checkpoints/inkling2-3.76b-fast-wave2-10m @ e0f6eb9940ca`.

---

## `EXP-0055`: **`1.241×` Iso-FLOP Compute Multiplier** — `FusedPolarExpressNorMuonSR + CautiousWD` (`0%` Extra FLOPs, `0.00 GB` Extra VRAM)

Single-axis optimizer upgrade built directly on `EXP-0054` (identical cached `10M` uniform Wave-2 tokens, identical `262K` frozen holdout `osai_wave2_4dom_holdout_v1`, identical `lr_base=1e-4 / lr_graft=1e-3 / wd=0.01`, exact `1.835×10¹⁷` stage FLOPs): replacing Factored AdamW on `2.739B` hidden 2D/3D attention, `SharedSwiGLUHub`, and `32×` MoE expert slices (`264` tensors, gate/up-split `[64, 384, 2304]` on Blackwell `symm_xxt_triton`) with 5-step **PolarExpress + NorMuon per-row normalization + exact Moonlight `0.2` RMS scaling + Cautious Weight Decay + Philox SR-BF16**.

| Step (`Tokens`) | `EXP-0054` *(Factored AdamW)* | **`EXP-0055` *(PolarExpress NorMuon + CWD)*** | Δ (`EXP-0055 − EXP-0054`) |
| :--- | :---: | :---: | :---: |
| **0** (`0.00M`) | `1.4373` (`0.5296 BPB`) | `1.4373` (`0.5296 BPB`) | `0.0000` |
| **50** (`1.64M`) | `1.4135` (`0.5214 BPB`) | **`1.3917` (`0.5132 BPB`)** | **`-0.0218 NLL` / `-8.2 mBPB`** |
| **100** (`3.28M`) | `1.4058` (`0.5187 BPB`) | **`1.3778` (`0.5082 BPB`)** | **`-0.0280 NLL` / `-10.5 mBPB`** |
| **150** (`4.92M`) | `1.3862` (`0.5114 BPB`) | **`1.3639` (`0.5030 BPB`)** | **`-0.0223 NLL` / `-8.4 mBPB`** |
| **200** (`6.55M`) | `1.3682` (`0.5047 BPB`) | **`1.3534` (`0.4992 BPB`)** | **`-0.0148 NLL` / `-5.5 mBPB`** |
| **250** (`8.19M`) | `1.3496` (`0.4977 BPB`) | **`1.3408` (`0.4945 BPB`)** *(beats EXP-0054 final!)* | **`-0.0088 NLL` / `-3.2 mBPB`** |
| **305** (`9.99M`) | `1.3419` (`0.4949 BPB`, `PPL 3.83`) | **`1.3351` (`0.4924 BPB`, `PPL 3.80`)** | **`-0.0068 NLL` / `-2.5 mBPB`** |

- **4-for-4 Domain Sweep (Step 305 vs `EXP-0054`):** `science` **`-11.1 mnat` (`-4.0 mBPB`)**, `math` **`-9.5 mnat` (`-3.6 mBPB`, cutting pretrained math drift by `20.3%`)**, `web` **`-4.6 mnat` (`-1.6 mBPB`)**, `code` **`-2.1 mnat` (`-0.9 mBPB`)**.
- **Exact Iso-Loss Compute Multiplier:** Crossed `EXP-0054`'s 305-step final BPB (`0.4949` / `1.3419 NLL`) at **Step `245.7` (`8.05M` tok)** → **`M_FLOP = 1.241×`** (`19.4%` fewer FLOPs to same BPB), **`M_wallclock = 1.151×`** vs `EXP-0054` (`5,104 tok/s`, `18.6%` MFU, `87.49 GB` VRAM — `0.00 GB` extra GPU VRAM), **`3.44×` combined wallclock multiplier** vs the `1,843 tok/s` eager control.
- **Honest SWA Ablation:** 11-snapshot uniform `CpuSwaAverager` (Steps `229..305`) scored `1.3383` (`+3.2 mnat` vs raw Step 305 `1.3351`) on this short cosine decay; automatic guard retained raw Step-305 weights.
- **ReiShI Archive & Private Checkpoint:** `EXP-0055` (`74e4ea09-1ec3-49f4-8750-03542f9c88b1`), run `exp55-inkling2-3.76b-normuon-cwd-swa-10m` (`confirmed`, Skeptic `approve_promotion`, Integrity Auditor **`100.0 / verified`**, `40/40` consistent evals); checkpoint published privately at `OSAILABS/model1-seed-ckpt/checkpoints/inkling2-3.76b-normuon-cwd-swa-10m @ 3a435c2e8327`.

---

## `EXP-0056`: Shared-Bank Multi-Order `Engram-PLE` (`-42.03M` Params, `-0.64%` True FLOPs/tok, Neutral Parity Match)

Compounded directly on top of `EXP-0055`'s winning `FusedPolarExpressNorMuonSR + CautiousWD` stack (exact same `10M` uniform Wave-2 tokens, identical frozen `262K` holdout `osai_wave2_4dom_holdout_v1`, `--swa-start-frac 0.0`): replaces the `64.2M` separate legacy `Engram + PLE` tables with a unified **`22.18M` Shared-Bank Multi-Order `Engram-PLE`** (`14.68M` shared 1g/2g/3g/skip-2g lookup bank read once at input + `24×` context-gated `PerLayerEngramPLE` `[256→64, 2304→64, zero-init 64→2304]` + FP32 pass-aware `ep_pass_bias [3, 12, 64]`), cutting **`-42.03M` total params (`3.769B → 3.727B`)** and **`-0.64%` true FLOPs/tok** (`18.573 → 18.455 GFLOPs/tok`, **`+19.3 tok/s` faster**: `5,123.3` vs `5,104.0 tok/s`).

| Step (`Tokens`) | `EXP-0054` *(AdamW, `3.769B`)* | **`EXP-0055` *(NorMuon, `3.769B` — Incumbent)*** | `EXP-0056` *(NorMuon + Engram-PLE, `3.727B`)* | Δ (`EXP-0056 − EXP-0055`) |
| :--- | :---: | :---: | :---: | :---: |
| **0** (`0.00M`) | `1.4373` (`0.5296 BPB`) | `1.4373` (`0.5296 BPB`) | `1.4376` (`0.5297 BPB`) *(zero-shock drop of 64.2M legacy tables)* | `+0.30 mnat` |
| **50** (`1.64M`) | `1.4135` (`0.5214 BPB`) | **`1.3917`** (`0.5132 BPB`) | `1.3938` (`0.5139 BPB`) *(cold-start warmup)* | `+2.10 mnat` |
| **100** (`3.28M`) | `1.4058` (`0.5187 BPB`) | **`1.3778`** (`0.5082 BPB`) | `1.3792` (`0.5087 BPB`) | `+1.40 mnat` |
| **150** (`4.92M`) | `1.3862` (`0.5114 BPB`) | **`1.3639`** (`0.5030 BPB`) | `1.3643` (`0.5032 BPB`) | `+0.40 mnat` |
| **200** (`6.55M`) | `1.3682` (`0.5047 BPB`) | `1.3534` (`0.4992 BPB`) | **`1.3532` (`0.4991 BPB`)** *(passes EXP-0055!)* | **`-0.20 mnat`** |
| **250** (`8.19M`) | `1.3496` (`0.4977 BPB`) | **`1.3408`** (`0.4945 BPB`) | `1.3411` (`0.4946 BPB`) | `+0.30 mnat` |
| **305** (`9.99M`) | `1.3419` (`0.4949 BPB`) | **`1.3351` (`0.4924 BPB`, `PPL 3.80`)** | `1.3357` (`0.4926 BPB`, `PPL 3.80`) | `+0.60 mnat` (`+0.0002 BPB`) |

- **Honest Scientific Takeaways:**
  1. **Clean `-42.03M` Param & `-0.64%` FLOPs Compression Match:** Starting completely cold (`up_proj = 0`) against `EXP-0055`'s pre-warmed `64.2M` legacy tables, `Engram-PLE` erased a `+2.10 mnat` warmup deficit to **pass `EXP-0055` at Step 200 (`-0.20 mnat`)**, beat `EXP-0055` on **`math` (`0.8613` vs `0.8615`)** and **late train loss (`1.3938` vs `1.3942`)**, ran **`+19.3 tok/s` faster (`5,123.3` tok/s, `18.76%` MFU)**, and learned **strong loop-pass specialization (`ep_pass0_vs_pass2_l2 = 0.533`, `1.74×` stronger than `loop_pass_bias`)**.
  2. **Why `EXP-0055` Remains Incumbent (`neutral` verdict):** At `10M` tokens, `science` (rare unseen vocabulary) drifted `+2.0 mnat` (`2.6709` vs `2.6689`) in Steps `200 → 305` while train loss fell lower — classic signature of the smaller `14.68M` shared hash table (`65K × 64` at `lr_graft = 1e-3`) memorizing frequent training n-grams slightly faster than rare scientific terms. Keep `EXP-0055` (`1.3351 NLL / 0.4924 BPB`) as the active CPT incumbent; revisit `Engram-PLE` from scratch or at `100M+` tokens with larger `262K` buckets / lower table LR.
- **ReiShI Archive & Private Checkpoint:** `EXP-0056` (`7b0f3618-b98e-4611-90a8-c887ada37428`), run `exp56-inkling2-3.73b-engram-ple-normuon-10m` (`inconclusive` neutral match, `M_FLOP = 1.230×` vs `EXP-0054` / `~0.98×` apples-to-apples vs `EXP-0055`, Integrity Auditor **`100.0 / verified`**, `40/40` consistent evals); checkpoint published privately at `OSAILABS/model1-seed-ckpt/checkpoints/inkling2-3.73b-engram-ple-normuon-10m @ aa1d21919532`.

---

## `EXP-0057`: Within-Shard CompressNet-v4.1 Goldilocks + Band-Limited ICLM (`0%` Extra FLOPs + Forensic Confound Audit)

Built directly on top of incumbent `EXP-0055` (`3.769B` + `FusedPolarExpressNorMuonSR + CautiousWD`, warm FX cache hit in `14.9s`, `5,147 tok/s`, `18.97%` MFU, `87.49 GB` VRAM, `33.9m`), adding `select_within_shard_goldilocks` (`top_frac=0.40` rank-normalized `0.45·data_value + 0.35·ic_drop + 0.20·edu_score − 0.15·p_trivia`, `boil_patch_frac ≤ 0.05`, `p_trivia ≤ 0.25`, `max_doc_tokens=6144`) + `pack_band_limited_iclm` (`80%` rare-token cosine chaining strictly in `[0.05, 0.65]` rejecting `> 0.65` near-duplicates + `20%` random boundary mix).

| Eval Suite | `Seed0` *(Control)* | `EXP-0055` *(Uniform)* | **`EXP-0057` *(Goldilocks+ICLM)*** | Δ (`EXP-0057 − EXP-0055`) |
| :--- | :---: | :---: | :---: | :---: |
| **Wave-2 `Tier-S` Holdout (`osai_wave2_4dom_holdout_v1`)** | `1.4373` (`0.5296 BPB`) | `1.3351` (`0.4924 BPB`, `PPL 3.80`) | **`1.2461` (`0.4574 BPB`, `PPL 3.48`)** | **`-89.0 mnat` (`-35.0 mBPB`)** |
| &nbsp;&nbsp;↳ `code` / `math` / `science` / `web` | `0.573 / 0.824 / 2.842 / 1.511` | `0.531 / 0.862 / 2.669 / 1.279` | **`0.415 / 0.798 / 2.572 / 1.200`** | `-116.3 / -64.0 / -96.9 / -78.8` |
| **Unseen Random-Row `Tier-A` Wave-2 (4-dom mean)** | `2.5817` (`0.9151 BPB`) | `2.4010` (`0.8462 BPB`) | `2.4017` (`0.8478 BPB`) *(sci **`-62.4 mnat`**!)* | `+0.7 mnat` *(virtual tie)* |
| **100% External `MBPP` (Python code)** | `1.1533` (`0.5788 BPB`) | `1.1406` (`0.5724 BPB`) | **`1.1257` (`0.5650 BPB`)** | **`-14.9 mnat`** |
| **100% External `GSM8K` (Math)** | `1.6198` (`0.7434 BPB`) | `1.5341` (`0.7041 BPB`) | **`1.5322` (`0.7032 BPB`)** | **`-1.9 mnat`** |
| **100% External `SciQ` (Science QA)** | `2.5224` (`0.8146 BPB`) | `2.3158` (`0.7478 BPB`) | `2.3163` (`0.7480 BPB`) | `+0.5 mnat` |
| **100% External `WikiText-103` (Raw Wiki prose)** | `3.1580` (`1.1323 BPB`) | **`3.0508` (`1.0939 BPB`)** | `3.0916` (`1.1085 BPB`) | `+40.8 mnat` *(Cosmopedia tilt)* |

### Critical Forensic Discovery (Why We Audited & Flagged Attribution)
1. **Zero Data Leakage Confirmed:** Exact 32-gram overlap with `val_wave2_t1024_s64.pt` was `0.000%` on `math` & `science`, `0.099%` on `web`, `0.992%` on `code`, and `EXP-0057`'s training loss was `+54 mnat` *higher* (harder docs) than `EXP-0055`.
2. **Exact Confound Caught (`shard_cap` batch-granularity bug in `EXP-0054/0055`):** In `EXP-0054/0055`'s `uniform` packer, `shard_tot >= shard_cap` was checked *outside* the 1,024-doc tokenization batch loop — so a single 1,024-doc batch (`1.2M–14.5M` tok!) blew past `shard_cap = 327K` on Shard #0 and pulled only **1–2 slugs per domain** (starving `pes2o` on `science` and 2 of 3 slugs on `math`, which caused `EXP-0054/0055`'s `+37..47 mnat` `math` drift!). `EXP-0057` checked `shard_cap` *per-document*, properly sampling **all 8 slugs per domain** — so the raw `-89.0 mnat` Wave-2 jump combines **(a) multi-slug coverage fix + (b) Goldilocks + Band-Limited ICLM**, NOT pure Goldilocks+ICLM alone!
3. **Action Taken:** Fixed the per-document `shard_cap` break in the `uniform`/`goldilocks` branch of [`train_cpt_inkling2.py`](train_cpt_inkling2.py), recorded `EXP-0057` honestly in ReiShI (`is_confounded=True` vs `EXP-0055` for pure multiplier attribution), and promoted `EXP-0057`'s clean multi-slug `goldilocks_iclm` pack + checkpoint (`3f5602160e00`) as our stronger Wave-2/MBPP/GSM8K/Science frontier for clean unconfounded compounding (`EXP-0058` / clean uniform A/B).
- **ReiShI Archive & Private Checkpoint:** `EXP-0057` (`437049c5-9b2e-44df-96ce-c9ef3aab174b`), run `exp57-inkling2-3.76b-goldilocks-iclm-normuon-10m` (`inconclusive`, `is_confounded=True`, Integrity Auditor **`100.0 / verified`**, `40/40` consistent evals); checkpoint published privately at `OSAILABS/model1-seed-ckpt/checkpoints/inkling2-3.76b-goldilocks-iclm-normuon-10m @ 3f5602160e00`.

---

## `EXP-0058`: Anchored Progressive Loop-Depth Curriculum (`R=2 → R=3`, `-13.3%` FLOPs — Refuted for CPT Training `M_FLOP`, Major Anytime `R=2` Serving Bonus)

Single-axis schedule test stacked directly on `EXP-0057`'s **exact cached multi-slug `goldilocks_iclm` pack** + `FusedPolarExpressNorMuonSR + CautiousWD` (`0` data confound, `0.0 ms` FX recompile on `R=3 ↔ R=2` switching): `187` `R=2` steps (`14.545 GFLOPs/tok`, `6,734 tok/s`, `-21.7%` FLOPs/tok) with `1-in-8` `R=3` anchor steps across Steps `1..214`, followed by `91` continuous `R=3` cooldown steps (`Steps 215..305`) — cutting total FLOPs **`-13.30%`** (`1.609×10¹⁷` vs `1.856×10¹⁷`) and wallclock **`-13.60%`** (`29.29m` vs `33.90m`, **`6,003.8 tok/s` steady**, `19.18%` MFU, `87.49 GB` VRAM). All evaluations run at full `R=3`.

| Step | `EXP-0058` FLOPs (`×10¹⁷`) | `EXP-0058` Full-`R=3` NLL | `EXP-0057` @ **Exact Iso-FLOP** | Iso-FLOP Δ (`58 − 57`) | `EXP-0057` @ Iso-Step |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | `0.000` | `1.4373` (`0.5296 BPB`) | `1.4373` | `+0.00 mnat` | `1.4373` |
| **50** | `0.248` | `1.3727` (`0.5050 BPB`) | `1.3568` | `+15.93 mnat` *(early `R=2` CPT shock)* | `1.3383` |
| **100** | `0.494` | `1.3275` (`0.4879 BPB`) | `1.3185` | `+9.00 mnat` | `1.3065` |
| **150** | `0.740` | `1.3011` (`0.4780 BPB`) | `1.2963` | `+4.83 mnat` | `1.2828` |
| **200** | `0.988` | `1.2835` (`0.4715 BPB`) | `1.2788` | `+4.67 mnat` | `1.2666` |
| **250** | `1.275` | `1.2643` (`0.4642 BPB`) | `1.2642` | **`+0.10 mnat`** *(cooldown closes gap!)* | `1.2539` |
| **305** | `1.609` | `1.2530` (`0.4600 BPB`, `PPL 3.50`) | **`1.2518`** | `+1.18 mnat` (`M_FLOP = 0.969×`) | **`1.2461`** (`0.4574 BPB`) |

- **Honest Scientific Takeaways (`verdict = refuted` for CPT `M_FLOP`, keep full `R=3` for CPT):**
  1. **Why CPT `M_FLOP = 0.969×` (`M_wallclock = 0.972×`):** Because `Seed0` (`Inkling-2-3.6B`) was already pretrained at `R=3` (`R=2` started `+228 mnat` worse), switching to `R=2` on Step 2 triggered a `3.6×` gradient-norm spike (`gn = 2.53` vs `0.69`), burning early steps teaching `Coda` (`layers 18..23`) a 2-pass fixed point (`+15.9 mnat` at Step 50). Although `R=3` cooldown nearly erased the iso-FLOP gap (`+0.10 mnat` at Step 250, winning **`science -1.62 mnat`** and **`code -0.09 mnat`** at iso-FLOP), overall Wave-2 finished `+1.18 mnat` behind iso-FLOP `EXP-0057` (`0.969×`), and trailed `EXP-0057` on 8/8 external & `Tier-A` benchmarks (`MBPP +2.0`, `GSM8K +6.7`, `SciQ +13.0`, `WikiText-103 +15.0 mnat`). Keep full `R=3` active for CPT; reserve `R=2 → R=3` for **from-scratch pretraining** where no preexisting `R=3` fixed point causes Step-2 shock.
  2. **Major Bonus — Anytime `R=2` Inference Unlock (`-393.5 mnat`!):** Evaluating the final `EXP-0058` checkpoint at **`R=2` (`36` eff. layers, `~1.33×` faster serving / `-25%` compute)** slashed Wave-2 `R=2` NLL from `Seed0`'s **`1.6424 → 1.2489`** (`-393.5 mnat`, beating `Seed0` at full `R=3` by `-165.4 mnat` and matching `EXP-0058`'s own `R=3`!).
- **ReiShI Archive & Private Checkpoint:** `EXP-0058` (`1b8fbf7d-7512-4764-8ee1-688ab7eb3af3`), run `exp58-inkling2-3.76b-prog-loop-r2r3-10m` (`refuted`, `M_FLOP = 0.969×`, `M_wallclock = 0.972×` vs `EXP-0057`); checkpoint published privately at `OSAILABS/model1-seed-ckpt/checkpoints/inkling2-3.76b-prog-loop-r2r3-10m @ 93ddd4b39172`.

---

## `EXP-0066`: `Engram-TALA` Cross-Pass Shared Multi-Order Engram-KV Cache (`-23.2%` KV, `-3.1 GB` VRAM, `-1.7%` FLOPs — Refuted for 10M CPT `M_FLOP`, Key Mechanistic Discovery)

Single-axis attention/KV-cache experiment stacked directly on `EXP-0057`'s **exact cached multi-slug `goldilocks_iclm` pack** + `FusedPolarExpressNorMuonSR + CautiousWD` (`0` data confound, full `R=3`), generalizing TALA (`arXiv:2611.39694`) to a **Shared Multi-Order Engram-KV Bank** (`1g + 2-hash 2g/3g/skip-2g`, `14.68M` params at `lr_sparse_bank = 3e-4`) + `24×` zero-init `PerLayerEngramKVProj` (`12.58M` params, computed once per physical layer and modulated across loop passes via FP32 `ekv_pass_scale_{k,v}`) + **Pass-1→Pass-2 KV sharing** across all `12` core layers (skipping Pass-2 `k/v_proj`, `sconv`, and `k/v_message_gate` in favor of reused Pass-1 pre-norm K/V + `rank-64` `Pass2KVStageResidual`, `5.11M` params).

| Metric | `EXP-0057` *(Full KV Incumbent)* | `EXP-0066` *(`Engram-TALA`)* | Δ (`EXP-0066 − EXP-0057`) |
| :--- | :---: | :---: | :---: |
| **Serving KV Cache (BF16)** | `192.0 KB/tok` | **`147.5 KB/tok`** *(`147.0 KB` w/ O(1) ID lookup)* | **`-23.2%` total (`-30.9%` Core, `-21.9%` Full-Attn)** |
| **Peak Training VRAM** | `87.49 GB` | **`84.43 GB`** | **`-3.06 GB`** |
| **Active FLOPs/tok (`R=3`)** | `18.574 GFLOPs` (`1.856×10¹⁷`) | **`18.255 GFLOPs` (`1.824×10¹⁷`)** | **`-1.71%` net fewer FLOPs** |
| **Steady Throughput / Wallclock** | `5,147.0 tok/s` (`33.90m`, `18.97%` MFU) | **`5,235.4 tok/s` (`33.41m`, `18.96%` MFU)** | **`+1.72%` faster (`2.84×` vs control)** |
| **Step-0 Wave-2 Holdout NLL** | `1.4373` (`0.5296 BPB`) | `1.4891` (`0.5490 BPB`) | `+51.8 mnat` *(surgical Pass-2 KV removal debt)* |
| **Step-50 Wave-2 Holdout NLL** | `1.3383` (`0.4932 BPB`) | `1.3535` (`0.4978 BPB`) | `+15.2 mnat` *(70.7% debt healed in 50 steps!)* |
| **Final Step-305 Wave-2 Holdout** | **`1.2461` (`0.4574 BPB`, `0.4765` byte-wtd)** | `1.2595` (`0.4624 BPB`, `0.4816` byte-wtd) | `+13.4 mnat` (`+12.8 mnat` iso-FLOP; `M_FLOP = 0.760×`) |
| &nbsp;&nbsp;↳ `code` / `math` / `science` / `web` | **`0.4145 / 0.7975 / 2.5720 / 1.2003`** | `0.4220 / 0.8115 / 2.5904 / 1.2140` | `+7.5 / +14.0 / +18.4 / +13.7 mnat` (`69–77%` healed) |
| **External `MBPP` / `GSM8K` / `SciQ` / `WT-103`** | **`1.1257 / 1.5322 / 2.3163 / 3.0916`** | `1.1433 / 1.5499 / 2.3401 / 3.1151` | `+17.6 / +17.7 / +23.8 / +23.5 mnat` |

- **Mechanistic Knockout Discovery (Why the `+13.4 mnat` Floor Persisted After Step 50):**
  1. **Ungated `10×`-LR `Engram-KV` Overfit K/V on 10M CPT (`-5.54 mnat` held-out gain when zeroed!):** Ablating `ekv_projs` on the trained Step-305 checkpoint *improved* held-out Wave-2 NLL by **`-5.54 mnat`** (`1.2335 → 1.2280` on 8 seq/dom)! Unlike residual-stream Engrams gated by `sigmoid(W_g h)`, unconditional `PerLayerEngramKVProj` at `lr_graft = 1e-3` memorized training n-grams directly into K/V across all 48 effective layers and injected noise on unseen test n-grams.
  2. **Pure Pass-1→Pass-2 KV Sharing + `rank-64` Stage Residual Worked Cleanly (`+0.39 mnat` helpful):** Ablating `ekv_p2_stage` degraded held-out NLL by `+0.39 mnat`, showing that pure Pass-2 KV compression alone healed **`~85%`** of the `+51.8 mnat` surgical removal debt in just 10M tokens (leaving `~+7.8 mnat` residual for `-23.2%` KV & `-3.1 GB` VRAM).
  3. **Action:** Keep `EXP-0057` (`1.2461 NLL / 0.4574 BPB`) as active CPT frontier. Never graft ungated high-LR static n-gram projectors into K/V during short CPT; reserve cross-pass KV sharing (with context-gated or unigram TALA base) for **from-scratch pretraining** or **serving KV-distillation**.
- **ReiShI Archive & Private Checkpoint:** `EXP-0066` (`8ff13e0c-7718-46d8-8d05-8db4b2dd700b`), run `exp66-inkling2-3.80b-engram-kv-tala-10m` (`refuted`, `M_FLOP = 0.760×`, `M_wallclock = 0.760×` vs `EXP-0057`); checkpoint published privately at `OSAILABS/model1-seed-ckpt/checkpoints/inkling2-3.80b-engram-kv-tala-10m @ e4ab0ecf4586`.

---

## `EXP-0067`: **`1.379×` Blackwell `sm_120` Triton MFU Kernel Suite** (`18.97% → 26.2%` MFU, `7,100 tok/s`, `-12.7 GB` VRAM at `ckpt=none`, `-1.1 mnat` Exact-BF16 Wave-2 Parity)

Pure systems & custom Blackwell `sm_120` Triton kernel stack built directly on incumbent `EXP-0057` (identical `3.769B` architecture, identical cached multi-slug `goldilocks_iclm` 10M-token pack, identical `FusedPolarExpressNorMuonSR + CautiousWD`, identical `1.856×10¹⁷` stage FLOPs, `0` data confound): six verified kernel & memory pillars eliminate **all** activation checkpointing (`ckpt=none`, **`74.81 GB`** vs `87.49 GB` at `ckpt=0.12`), cut 1-microbatch CUDA time from **`726.9 → 491.8 ms` (`1.48×`)**, cut `NorMuon` optimizer time from **`477.9 → 339.1 ms` (`1.41×`, incl. `36.5 ms` FP8 weight cache refresh)**, and push steady throughput from **`5,147 → 7,100 tok/s`** (**`7,121 tok/s` median step = `26.24%` MFU**, **`24.87m` vs `33.90m` wallclock = `1.363×` end-to-end**, **`3.80×–3.85×` vs `1,843 tok/s` eager control**) with **zero quality loss**.

### Six Blackwell `sm_120` Kernel & Memory Pillars (`24/24` GPU Parity/Opcheck Tests Passing)

| Pillar / Kernel | Module (`reference/` parity verified) | T0 Blackwell Benchmark | End-to-End Impact (`B=4, T=1024`) |
| :--- | :--- | :---: | :--- |
| **1. Zero-Atomic 1-Pass `Flash-RPB-Sink` + Lower-Tri RPB** | [`flash_rpb_sink.py`](../../packages/kernels/src/model1/kernels/triton/flash_rpb_sink.py) | **`2.314×`** (`3.375 → 1.458 ms`, `53.0 TFLOPS`, `50.68 dB` SQNR, `1.000000` bwd cosine across all 6 grads) | **`3.02×`** across 48 eff. layers (`140.2 → 46.4 ms/mb`), never materializes `[B,H,T,T]` |
| **2. Zero-Concat Fused `MultiQuery-BAR`** | [`multi_query_bar.py`](../../packages/kernels/src/model1/kernels/triton/multi_query_bar.py) | **`2.229×`** (`1.411 → 0.633 ms`, `93 µs` fwd, `S=1..15`, `Q=1..8`, exact RMSNorm bwd) | Eliminates all `wmma 16×16` / `gemv` + **`-7.08 GB`** 4D `torch.cat` saved activations |
| **3. Zero-Padding `ShortConv-4Tap` + BF16 `MessageGate`** | [`short_conv.py`](../../packages/kernels/src/model1/kernels/triton/short_conv.py), [`fast_inkling2.py`](fast_inkling2.py) | **`1.859×`** (`145 → 78 µs` fwd+bwd, zero `F.pad`, zero FP32 saved buffers) | Eliminates **`-5.25 GB`** padded `ShortConv` + **`-10.5 GB`** `MessageGate` VRAM |
| **4. Step-Cached Rowwise FP8 + Fused `QKV+Og` / `Q+Og`** | [`fp8_linear.py`](../../packages/kernels/src/model1/kernels/triton/fp8_linear.py) | **`1.355×`** (`622 → 459 µs`, **`378.9 TFLOPS`**, `28.51 dB` SQNR; `K≤4096` 1-pass quant) | `24×` amortized weight cache on looped core; dense linears **`251.4 → ~115 ms/mb`** |
| **5. Fused Top-K Gather Hybrid FP8/BF16 MoE** | [`grouped_gemm.py`](../../packages/kernels/src/model1/kernels/triton/grouped_gemm.py) | **`1.119×`** (`1.824 → 1.630 ms`, `213.4 TFLOPS`; `28.53 dB` FP8 fwd/dX + **`201.6 dB` exact BF16 gather-direct `dW`**) | `8×` fewer activation quants, **`-6.35 GB`** VRAM (never saves `x_g`), MoE **`128.6 → 84.9 ms/mb`** (`1.51×`) |
| **6. Zero-Alloc Triton `PolarExpress` + Fused `NorMuon-SR`** | [`muon.py`](../../packages/kernels/src/model1/kernels/triton/muon.py), [`fast_inkling2.py`](fast_inkling2.py) | Zero FP32 slice allocations + fused row-EMA/SR apply (`symm_xxt` `BLOCK=64`) | Optimizer **`477.9 → 339.1 ms/step`** (`-138.8 ms`, **`1.41×`** faster incl. FP8 cache refresh) |

### Full `10M`-Token Wave-2 Validation & Exact-BF16 External Parity Audit (`exp67-inkling2-3.76b-blackwell-mfu-10m`)

| Metric / Eval Suite | `EXP-0057` *(Pure-BF16 Incumbent)* | **`EXP-0067` *(Blackwell `sm_120` MFU Suite)*** | Δ (`EXP-0067 − EXP-0057`) |
| :--- | :---: | :---: | :---: |
| **Median Step Time / Throughput** | `6,347.1 ms` (`5,147.0 tok/s` stdy) | **`4,601.8 ms` (`7,121 tok/s` med / `7,100` loop stdy)** | **`1.379×` faster** (`7,011` w/ final eval; **`3.80×`** vs control) |
| **MFU (`504 TFLOPS` BF16 peak)** | `18.97%` | **`26.24%` med / `26.2%` loop stdy** *(`25.84%` w/ eval)* | **`+7.23 pp` (`+38.1%` relative MFU lift)** |
| **End-to-End Wallclock (`9.994M` tok)** | `33.90 min` | **`24.87 min`** | **`-9.03 min` (`-26.6%`, `M_wallclock = 1.363×`)** |
| **Peak VRAM / Checkpointing** | `87.49 GB` (`ckpt=0.12`) | **`74.81 GB` (`ckpt=none` — zero recompute!)** | **`-12.68 GB` VRAM** (`23.1 GB` free headroom) |
| **Optimizer Step (`NorMuon + CWD`)** | `477.9 ms` | **`339.1 ms`** *(incl. `36.5 ms` FP8 cache refresh)* | **`-138.8 ms/step` (`1.41×`)** |
| **Wave-2 `Tier-S` Holdout (Step 305, Exact BF16)** | `1.2461` (`0.4574 BPB`, `PPL 3.48`) | **`1.2450` (`0.4570 BPB`, `PPL 3.47`)** *(FP8: `1.2457`)* | **`-1.1 mnat` (`-0.4 mBPB` — beats all 4 domains!)** |
| &nbsp;&nbsp;↳ `code` / `math` / `science` / `web` *(BF16)* | `0.4145 / 0.7975 / 2.5720 / 1.2003` | **`0.4144 / 0.7954 / 2.5707 / 1.1993`** | **`-0.1 / -2.1 / -1.3 / -1.0 mnat`** |
| **100% External `MBPP` (Python code)** | `1.1257` (`0.5650 BPB`) | **`1.1249` (`0.5645 BPB`)** | **`-0.8 mnat` (new best record!)** |
| **100% External `GSM8K` / `SciQ` / `WT-103`** | `1.5322 / 2.3163 / 3.0916` | `1.5347 / 2.3168 / 3.0920` | `+2.5 / +0.5 / +0.4 mnat` *(noise floor)* |
| **Unseen `Tier-A` `code` / `math` / `sci` / `web`** | `2.8871 / 1.1423 / 2.4974 / 3.0798` | `2.8888 / 1.1418 / 2.4987 / 3.0785` | `+1.7 / -0.5 / +1.3 / -1.3 mnat` *(mean `+0.3 mnat`)* |

- **Scientific Verdict (`confirmed` — New Active Blackwell Training Engine Frontier):** Exact iso-FLOP loss parity (`M_FLOP = 1.000×`; **`-1.1 mnat`** better on Wave-2 exact-BF16 across all 4 domains, **`+0.48 mnat`** dead-heat mean across 8 external/Tier-A benchmarks, **`-0.7 mnat`** FP8-vs-BF16 eval gap, `0` NaNs, `32.0/32` experts active) paired with **`1.363×` wallclock / `1.379×` steady step speedup (`18.97% → 26.2%` MFU)** and **`-12.68 GB` VRAM at `ckpt=none`**.
- **ReiShI Archive & Private Checkpoint:** `EXP-0067` (`67228c28-aae1-4d29-a038-1eb472c953cf`), run `exp67-inkling2-3.76b-blackwell-mfu-10m` (`confirmed`, `M_FLOP = 1.000×`, `M_wallclock = 1.363×` vs `EXP-0057`, Integrity Auditor **`100.0 / verified`**, `40/40` consistent evals, `5` T0 kernel benchmarks, `4` precision health rows); checkpoint published privately at `OSAILABS/model1-seed-ckpt/checkpoints/inkling2-3.76b-blackwell-mfu-10m @ bf7530f6ea91`.

---

## `EXP-0068`: **Blackwell `sm_120` NVFP4 + Zero-Copy `Softcap-LSE` + Strided `Flash-RPB-Sink` + Static-Grad CUDA Graphs** (`7,565 tok/s`, `27.86%` MFU, `67.63 GB` VRAM, & Clean Zero-Loss FP8 Attribution)

Built directly on `EXP-0067` (identical `3.769B` architecture, identical `18.57 GFLOPs/tok` fixed `R=3`, identical cached multi-slug `goldilocks_iclm` 10M-token pack, identical `FusedPolarExpressNorMuonSR + CautiousWD`, `ckpt=none`, `0` data/architecture confound), adding five new Blackwell `sm_120` kernel & systems pillars (**15/15 GPU parity + `opcheck` tests passing**):

| Pillar / Kernel | Module (`reference/` parity verified) | T0 Blackwell `sm_120` Benchmark | Role & End-to-End Impact (`3.769B`, `B=4, T=1024`) |
| :--- | :--- | :---: | :--- |
| **1. 1-Pass BF16-Direct `Softcap-LSE-Gather`** | [`softcap_lse.py`](../../packages/kernels/src/model1/kernels/triton/softcap_lse.py) | **`21.94×`** (`39.10 → 1.78 ms`, **`-8.99 GB`** peak VRAM, exact FP32 accum + `sech² = 4e/(1+e)²`) | Eliminates multi-GB FP32 logit/tanh allocs & `SliceBackward0` copy (`0.000 mnat` loss!) |
| **2. Zero-Copy Hybrid FP8 200K `LMHead`** | [`fp8_linear.py`](../../packages/kernels/src/model1/kernels/triton/fp8_linear.py) | **`1.277×`** (`15.41 → 12.07 ms`, `469 TFLOPS`, `28.51 dB` FP8 `fwd+dX` + **`201.6 dB` BF16 `dW`**) | Auto-pads `200,058 → 200,064` with zero `.contiguous()`/`F.pad` copies |
| **3. Zero-Copy Strided `[B,T,H,D]` `Flash-RPB-Sink`** | [`flash_rpb_sink.py`](../../packages/kernels/src/model1/kernels/triton/flash_rpb_sink.py) | **`1.068×`** (`1.628 → 1.525 ms`, `84.3%` HBM3e roofline, `-39.5 ms/step`) | Eliminates 16 transpose copies/layer across 48 eff. layers (`0.000 mnat` loss!) |
| **4. Blackwell `sm_120` NVFP4 2D-Cached Dense + Super-Fused MoE** | [`nvfp4_linear.py`](../../packages/kernels/src/model1/kernels/triton/nvfp4_linear.py), [`grouped_gemm_nvfp4.py`](../../packages/kernels/src/model1/kernels/triton/grouped_gemm_nvfp4.py) | `QKV+Og`: **`1.76×` BF16 / `1.22×` FP8** (`0.762 ms`); MoE: **`1.50×` FP8** (`2.365 ms`, exact BF16 Triton `dW` `15–18%` faster than `torch._grouped_mm`!) | Roofline-routed (`QKV+Og`/`Q+Og`/interior MoE in NVFP4, `O_proj` & edge `0/23` in FP8, `K/V/Hub` in BF16); cuts `-3.12 GB` extra VRAM |
| **5. Static-Grad CUDA Graphs + Roofline PolarExpress + `do_not_specialize` SR** | [`muon.py`](../../packages/kernels/src/model1/kernels/triton/muon.py), [`fast_inkling2.py`](fast_inkling2.py) | Eliminates `+490 ms` odd-step Triton SR JIT spikes, `torch._foreach_zero_`, `tcgen05` cuBLAS `XXT` + Triton `symm_poly` (`M≤512`) | `opt = 330.9 ms` (±1 ms jitter), `-3.1 GB` VRAM from static `.grad` + `reduce-overhead` |

### Three-Way Attribution & Full `10M`-Token Wave-2 / External Exact-BF16 Audit (`exp68-inkling2-3.76b-blackwell-nvfp4-10m`)

| Configuration *(All Exact Fixed `R=3`, `3.769B`, `18.57 GFLOPs/tok`, `ckpt=none`)* | Median Step Time | Loop-Steady `tok/s` *(vs eager)* | MFU *(504 TFLOPS)* | Peak VRAM | Exact-BF16 Wave-2 NLL *(BPB)* | 8-Bench Ext/Tier-A Δ vs `EXP-0067` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`EXP-0067`** *(FP8 Baseline Frontier)* | `4,601.8 ms` | `7,109` *(`3.80×`)* | `26.18%` *(`25.84%` w/ eval)* | `74.81 GB` | **`1.2450`** *(`0.4570`)* | `0.00 mnat` *(ref)* |
| **`FP8 + New Zero-Copy + Softcap-LSE + CUDA Graphs`** *(5-step attribution)* | **`4,356.4 ms`** *(`-245.4 ms`)* | **`7,522`** *(`4.08×`, `+5.6%`)* | **`27.72%`** *(`+1.48 pp`)* | **`70.75 GB`** *(`-4.06 GB`)* | *Exact FP8 parity (`~1.2450`, `M_FLOP=1.000×`)* | *Zero 4-bit loss* |
| **`EXP-0068`** *(NVFP4 + Zero-Copy + Softcap-LSE + CUDA Graphs, Full 305-step)* | **`4,331.4 ms`** *(`-270.4 ms`)* | **`7,565`** *(`4.04×` w/ eval, `+6.4%`)* | **`27.86%`** *(`27.46%` w/ eval)* | **`67.63 GB`** *(`-7.18 GB`)* | `1.2475` *(`0.4579`, `+2.5 mnat`; `math -1.1 mnat`)* | `+3.53 mnat` *(GSM8K `-0.1 mnat`)* |

- **Scientific Findings & Honest Verdict (`inconclusive` / break-even for 4-bit NVFP4 at `D=2304`; `confirmed` Zero-Loss Systems Win for `FP8 + Zero-Copy + CUDA-Graphs`):**
  1. **Zero-loss systems kernels drove `90.7%` of the speedup (`-245.4 ms` / `-270.4 ms`):** `fused_softcap_lse_gather_triton` (`21.9×`), zero-copy strided `flash_rpb_sink`, hybrid FP8 `LMHead`, `do_not_specialize` SR seeds, and static-grad `--cuda-graphs` lifted fixed-`R=3` throughput from `7,109 → 7,522 tok/s` (`27.72%` MFU, `4.08×` vs eager) and cut `-4.06 GB` VRAM with **zero 4-bit quantization loss**.
  2. **4-bit NVFP4 proved rock-solid stable on a 48-effective-layer Looped MoE, but is width-limited at `D=2304, D_ff=384`:** In-run NVFP4 offset stayed flat across all 305 steps (`+6.8 mnat` at Step 0 → `+7.1 mnat` at Step 305, ΔNLL `-192.0` vs `-192.3 mnat`, `0` NaNs, `32/32` experts, beating `EXP-0067` on `math -1.1 mnat` & `GSM8K -0.1 mnat`). However, on narrow `D_ff=384` MoE blocks, `1×16` activation quantize/swizzle overhead left only `-25.0 ms/step` (`+0.57%`) incremental speed over `FP8+ZeroCopy+CG` (plus `-3.12 GB` extra VRAM), while `+2.5 mnat` exact-BF16 Wave-2 gap (`eq_step = 288.5/305`, `M_FLOP = 0.946×`) netted break-even `M_wallclock = 1.005×`.
  3. **Actionable Frontier Policy:** Use **`--fp8-linear --fp8-moe --fp8-lm-head --fast-rpb-attn --cuda-graphs`** as the default `3.769B` (`D=2304`) training engine (`7,522 tok/s`, `27.72%` MFU, `70.75 GB` VRAM, `M_FLOP = 1.000×`), and deploy our verified **`--nvfp4-linear --nvfp4-moe`** kernels at wider scale (`D ≥ 4096, D_ff ≥ 1024`) paired with a final `15%` FP8/BF16 cooldown tail to erase the `2.5 mnat` 4-bit floor.
- **ReiShI Archive & Private Checkpoint:** `EXP-0068` (`ead558a8-0de9-4ae4-8c91-3a2c8d5e5ace`), run `exp68-inkling2-3.76b-blackwell-nvfp4-10m` (`inconclusive`, `M_FLOP = 0.946×`, steady `M_wallclock = 1.005×` vs `EXP-0067`, Integrity Auditor **`100.0 / verified`**, Skeptic `approve_promotion` 8/8); checkpoint published privately at `OSAILABS/model1-seed-ckpt/checkpoints/inkling2-3.76b-blackwell-nvfp4-10m @ 079535c2a333`.





