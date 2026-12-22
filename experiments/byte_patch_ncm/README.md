# End-to-End Teacher-Taught Continuous Byte-Patch True-NCM

![Teacher-Taught Continuous Byte-Patch True-NCM Architecture](architecture.png)

Unifies the empirically proven OSAI Labs compute multipliers **without** a frozen discrete RVQ entropy bottleneck:

1. **Raw UTF-8 Byte Native (`V = 260`):** Replaces the `33.8M`-param / `39.7%`-FLOP 64K-BPE vocabulary tables with `0.13M` byte tables (`<0.5%` FLOPs), preserving exact digits, LaTeX, Python syntax, and character structure.
2. **Teacher-Taught Causal Dynamic Byte Patcher (H-Net / BLT style):** Strictly causal local byte encoder (`k=3,5,7` left-padded depthwise conv + 2 sliding-window causal Transformer blocks) paired with a causal boundary router supervised by our frozen `103M` `SeedV0Model` Teacher (`is_tok_start` boundaries + ratio balance targeting `~4.0` bytes/concept). Compresses raw bytes `~4x` into **continuous** semantic concepts with exact `0.000e+00` future-byte leakage.
3. **Deep Recurrent True-NCM Concept Core (`Preamble -> Core x R -> Coda`):** Runs ONLY on the `~4x`-compressed continuous concept stream (`1x` BPE sequence length!), combining Huginn Prelude injection, Cross-Loop Q/K refinement, Paired DiffAttn, Qwen3 output gating, QuatGP FFN, and **Full-Backbone True-NCM** (MoC-4 multi-hypothesis concept planner steering attention queries, FFN modulation, and Output FiLM + contrastive/multi-horizon/SIGReg + Teacher contextual concept distillation).
4. **Tiny Local Causal Byte Decoder + Dynamic-Skip KV Cache:** Unpacks each continuous concept into exact UTF-8 bytes via exact next-byte CE (`BPB = byte_ce / ln 2`), skipping the Main Recurrent Trunk on `~75%` of bytes during inference.

## Files

- `model.py` — `BytePatchTrueNCM`, `_RingRMSNorm` (fused Blackwell Triton), exact FP32 zero-shock `grow_width_2x()`, `_TeacherTaughtBoundaryRouter`, `_TrueNCMConceptPlanner`, `_ConceptTrunkBlock`, and bit-exact KV-cached dynamic-skip `generate_bytes`.
- `train_byte_patch_ncm.py` — Controlled `200M`-byte (`~50M` BPE-token equivalent) Blackwell training (`osailabs` 4-domain STEM & zero-BPE `roneneldan/TinyStories`), zero-shock `--init-ckpt --grow-2x` developmental rung-ladder transitions, held-out `BPB`, 160-prompt OOD reasoning, `FlopCounterMode` MFLOPs/byte, real dynamic-skip decode benchmark, and live Story/Math/Code/Science generations.
- `tests/test_byte_patch_ncm.py` — Adversarial exact `0.000e+00` future-byte Jacobian leakage proofs (dynamic, fixed-stride, & post-growth), exact FP32 zero-shock `grow_width_2x()` parity + Ring-1 gradient wakeup, bit-exact dynamic-skip KV-cache generation parity, and Teacher/Vision-JEPA integration tests.

## Blackwell Benchmark Results (`200M` Bytes ≈ `50M` BPE Tokens, `R = 3`, Held-Out `OSAILABS` 4-Domain Eval)

| Arm | Params | Developmental / Teacher Setup | Mean BPB (`R3`) | Math | Code | Web | Science | `R2 → R3` Lift | OOD 160-Prompt (`R3`) | Total Wall Time | `bs=1` Dynamic-Skip |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Discrete Byte-NCM (Prior Gate 2)** | `34.06M` | Frozen PIT-FSQ RVQ (`R=6`, `80M B`) | `7.2377` *(ELBO)* | — | — | — | — | — | — | — | `40.2k B/s` (`bs=16`) |
| **Arm B0 — Cold Raw Byte-Patch** | `26.73M` | Cold start, no teacher (`d_ff=1536`) | `1.7138` | `1.7910` | `1.0516` | `2.1948` | `1.8182` | `-0.0036` | `2.50%` | `8.0m` | `409.2 B/s` (`83.5%` skip) |
| **Arm B1 — Cold Teacher Byte-Patch** | `26.73M` | Cold start + frozen `103M` BPE Teacher (`96.5%` bnd F1, `cos=0.721`) | `1.6785` | `1.7520` | `1.0505` | `2.1380` | `1.7732` | `-0.0069` | `0.62%` | `10.3m` | `306.0 B/s` (`69.4%` skip) |
| **Phase 1 — Rung 0 TinyStories Sprint** | `6.20M` | Pure raw UTF-8 bytes on `roneneldan/TinyStories`, no teacher (`1.27M B/s`) | **`1.0508`** *(TinyStories)* | — | — | — | — | `-0.0072` | — | **`2.6m`** | `377.1 B/s` (`79.6%` skip) |
| **Arm B2 — Rung 0 → Zero-Shock Grow 2× → Raw STEM** | **`24.37M`** | Loaded Rung 0 (`FP32` drift `8.58e-6`, TinyStories `1.0508 → 1.0507`), NO teacher (`d_ff=1280`) | **`1.5670`** | **`1.6613`** | **`0.9291`** | **`2.0165`** | **`1.6611`** | **`-0.0110`** | **`7.50%`** (`R2 5.62% → R3 7.50%`) | **`9.5m`** (`2.6m + 6.9m`) | `331.4 B/s` (`82.4%` skip) |

### Key Takeaways
1. **Developmental Rung-Ladder (`Arm B2`) beats both Cold Start (`-0.1468 BPB`) AND `103M` Teacher Distillation (`-0.1115 BPB`) in LESS total wall-clock (`9.5m` vs `10.3m`) with `9%` fewer params (`24.37M` vs `26.73M`) and ZERO teacher model!**
2. **Sub-`1.0` Raw-Byte Code BPB (`0.9291`) & `3×–12×` OOD Reasoning Jump (`7.50%`):** Learning English word construction, punctuation, and spelling first at `1.27M B/s` on `6.20M` Rung 0 (`TinyStories`) unlocked `logic_bind = 15.62%`, `arith_s1 = 9.38%`, `counterfactual = 6.25%`, and doubled `R2 → R3` recurrent depth gain (`-0.0110 BPB`).
3. **Observed Trade-offs & Next-Stage Roadmap:** Pure `0%`-replay STEM shifted TinyStories `1.0507 → 2.1779 BPB` and unsupervised routing had `19.9%` BPE-boundary F1 (vs `96.5%` in Arm B1). See **[RFC 0001: Developmental STEM-in-Plain-English Synthetic Corpora & Zero-Shock Rung-Ladder Curriculum](../../docs/rfcs/0001-developmental-stem-english-rung-curriculum.md)** for the full synthetic primer + smooth rung-taper plan (and private HF backup manifest under `OSAILABS/model1-seed-ckpt/checkpoints/byte_patch_ncm/`).
