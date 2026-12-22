# End-to-End Teacher-Taught Continuous Byte-Patch True-NCM

![Teacher-Taught Continuous Byte-Patch True-NCM Architecture](architecture.png)

Unifies the empirically proven OSAI Labs compute multipliers **without** a frozen discrete RVQ entropy bottleneck:

1. **Raw UTF-8 Byte Native (`V = 260`):** Replaces the `33.8M`-param / `39.7%`-FLOP 64K-BPE vocabulary tables with `0.13M` byte tables (`<0.5%` FLOPs), preserving exact digits, LaTeX, Python syntax, and character structure.
2. **Teacher-Taught Causal Dynamic Byte Patcher (H-Net / BLT style):** Strictly causal local byte encoder (`k=3,5,7` left-padded depthwise conv + 2 sliding-window causal Transformer blocks) paired with a causal boundary router supervised by our frozen `103M` `SeedV0Model` Teacher (`is_tok_start` boundaries + ratio balance targeting `~4.0` bytes/concept). Compresses raw bytes `~4x` into **continuous** semantic concepts with exact `0.000e+00` future-byte leakage.
3. **Deep Recurrent True-NCM Concept Core (`Preamble -> Core x R -> Coda`):** Runs ONLY on the `~4x`-compressed continuous concept stream (`1x` BPE sequence length!), combining Huginn Prelude injection, Cross-Loop Q/K refinement, Paired DiffAttn, Qwen3 output gating, QuatGP FFN, and **Full-Backbone True-NCM** (MoC-4 multi-hypothesis concept planner steering attention queries, FFN modulation, and Output FiLM + contrastive/multi-horizon/SIGReg + Teacher contextual concept distillation).
4. **Tiny Local Causal Byte Decoder + Dynamic-Skip KV Cache:** Unpacks each continuous concept into exact UTF-8 bytes via exact next-byte CE (`BPB = byte_ce / ln 2`), skipping the Main Recurrent Trunk on `~75%` of bytes during inference.

## Files

- `model.py` — `BytePatchTrueNCM`, `_TeacherTaughtBoundaryRouter`, `_TrueNCMConceptPlanner`, `_ConceptTrunkBlock`, and exact KV-cached dynamic-skip `generate_bytes`.
- `train_byte_patch_ncm.py` — Controlled `200M`-byte (`~50M` BPE-token equivalent) Blackwell training, held-out 4-domain `BPB`, 160-prompt OOD reasoning, `FlopCounterMode` MFLOPs/byte, real dynamic-skip decode benchmark, and live Math/Code/Science generations.
- `tests/test_byte_patch_ncm.py` — Adversarial exact `0.000e+00` future-byte Jacobian leakage proofs (dynamic & fixed-stride), bit-exact dynamic-skip KV-cache generation parity, and Teacher/Vision-JEPA integration tests.
