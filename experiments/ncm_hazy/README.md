# Hazy-Research Multiscale Next-Concept Modeling (NCM) with Deep Recurrent Depth & Vision-Concept EMA-JEPA

![Recurrent Block-NCM + Vision-Concept EMA-JEPA Architecture](architecture.png)

Exploratory OSAI Labs architecture experiment implementing a full **Hazy-Research-style Multiscale Next-Concept Model** (`HazyResearch/ncm`) enhanced with:

1. **Lossless Clean-Context Block-AR + Coarse-to-Fine Parallel Generation (`RecurrentBlockNCM`):**
   - Past blocks stay in a **lossless exact-64K-token clean history stream** (`1x` standard KV cache, zero variable-name/digit corruption across blocks, arbitrary prompt lengths at inference).
   - Each `L = 64`-token block is generated coarse-to-fine in parallel across discrete residual VQ concept scales `(1 -> 2 -> 4 -> 8 -> 16 -> 32)` + a **lossless exact-64K-token final scale (`64`)** in **`7` parallel passes** (`+ 1` clean KV commit pass = `8` passes per `64` tokens).
   - Optimizes and reports the **exact, leak-free generative ELBO upper bound** per token:
     $$\text{ELBO NLL} = \frac{1}{L}\sum_{s=0}^{K-1} l_s \cdot \text{CE}_s + \text{CE}_{\text{tok}}$$
2. **Deep Recurrent Core (`Preamble -> Looped Core x R -> Coda`, `R = 2..8`):**
   - Combines **Huginn Prelude Anchor Injection**, **Cross-Loop Q/K refinement**, **Paired DiffAttn**, **Qwen3 Attention Output Gating**, and **QuatGP FFN** so parallel positions within each scale iteratively coordinate across recurrent depth without extra parameter bloat.
3. **Multiscale Vision-Concept EMA-JEPA Bridge (`VisionNCMJepaBridge`):**
   - Extracts a 2D multiscale visual concept pyramid `(1x1, 2x2, 4x4, 8x8) = 85` concepts + `1` cross-attended global `pred_c` summary (`86` prefix slots) from `NativePatchViT`.
   - Aligns the 2D visual concept pyramid with the 1D NCM text concept pyramid in a shared `d_jepa = 192` isotropic space via masked spatial Image I-JEPA, Bidirectional `V <-> C` predictors, symmetric InfoNCE, 17-knot Triton SIGReg, and an anti-collapse cosine-isometry prefix Block `-1` connector.

## Files

- `rvq_tokenizer.py` — Stage-1 `MultiscaleRVQTokenizer` (bidirectional recurrent encoder/decoder, per-scale L2-normalized EMA codebooks with dead-code revival, nested scale dropout).
- `ncm_model.py` — Stage-2 `RecurrentBlockNCM` (exact clean-context + scale-causal mask with document-aligned RoPE, incremental KV-cached 7-pass parallel decoding) and Stage-3 `VisionNCMJepaBridge`.
- `train_ncm_hazy.py` — 3-stage training, exact ELBO / per-domain / 160-prompt OOD reasoning / real GPU parallel-vs-AR decode benchmark, and Vision-Concept JEPA evaluation harness.
- `tests/test_ncm_hazy.py` — Unit tests including an exact `0.000e+00` adversarial Jacobian zero-leakage proof and bit-exact KV-cached vs uncached parallel generation parity.

## Usage (Blackwell GPU)

```bash
# Stage 1: Multiscale RVQ Tokenizer (50M tokens, 4-domain OSAILABS mix)
python -m experiments.ncm_hazy.train_ncm_hazy \
    --stage tokenizer --run-tag ncm-rvq-50m --target-tokens 50000000

# Stage 2: Deep Recurrent Block-NCM Generator A/B (R=2 vs R=6, 50M tokens)
python -m experiments.ncm_hazy.train_ncm_hazy \
    --stage generator --run-tag ncm-gen-r6-50m --rvq-ckpt /content/osai_cpt/runs/ncm-rvq-50m/ckpt_latest \
    --n-loops 6 --target-tokens 50000000

# Stage 3: Multiscale Vision-Concept EMA-JEPA Alignment
python -m experiments.ncm_hazy.train_ncm_hazy \
    --stage vision_jepa --run-tag ncm-vis-jepa-v1 \
    --rvq-ckpt /content/osai_cpt/runs/ncm-rvq-50m/ckpt_latest \
    --ncm-ckpt /content/osai_cpt/runs/ncm-gen-r6-50m/ckpt_latest \
    --vision-steps 1000 --batch-size 64
```
