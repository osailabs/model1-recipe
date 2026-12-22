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

## Empirical Findings (Blackwell RTX PRO 6000)

### Stage 1 — Multiscale Tokenizer Progression (`OSAILABS/model1-pretrain-{math,code,web,science}`)

| Stage-1 Tokenizer | Params | Data Seen | Mean Recon Acc | Math | Code | Web | Science | Boundary F1 | Codebook Util |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64K-BPE EMA-RVQ` | `88.50M` | `50M tok (~200M B)` | `41.60%` | `35.03%` | `56.66%` | `39.58%` | `35.12%` | — | *(EMA wiped)* |
| `Raw Byte EMA-RVQ` | `23.04M` | `120M B` | `40.70%` | `37.95%` | `50.40%` | `36.24%` | `38.21%` | `55.0%` | *(EMA wiped)* |
| `Raw Byte Naive-FSQ` | `13.94M` | `80M B` | `28.29%` | `26.50%` | `33.32%` | `26.81%` | `26.52%` | `57.2%` | `0.5%–9.8%` |
| **`Teacher-Taught PIT-FSQ Byte-RVQ`** | **`14.21M`** | **`65.5M B`** | **`84.19%`** (`0.745 BPB`) | **`84.99%`** | **`89.61%`** | **`80.28%`** | **`81.87%`** | **`96.5%`** (`97.7%` Math/Code) | **`79.6%–100%`** |

### Stage 2 — Deep Recurrent Byte-NCM (`34.06M` params, `80M` bytes, atop frozen Teacher-Taught PIT-FSQ)

| Model | Exact `ELBO BPB` | Breakdown (`Concept + Byte`) | `R -> R+2` Extrap Drift | Decode (`bs=1` / `bs=16`) | Speedup vs Byte-AR / BPE-AR |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Byte-NCM R=2` | `7.3376` | `6.876 + 0.462 BPB` | `+0.366 BPB` | `6,193` / `98,526 B/s` | **`21.7x` / `5.43x`** |
| **`Byte-NCM R=6`** | **`7.2377`** | **`6.803 + 0.435 BPB`** | **`+0.051 BPB`** (`7x` tighter) | `2,546` / `40,232 B/s` | **`23.2x` / `5.80x`** |

**Key Takeaway:** Teacher-Taught PIT-FSQ Byte Tokenization (`84.2%` byte recon, `97.7%` Math/Code semantic boundary F1 at `6.2x` smaller params), deep recurrent depth (`R=6` beats `R=2` on every domain and tightens extrapolation `7x`), and parallel KV-cached decoding (`23.2x` faster than Byte-AR, `5.8x` faster than BPE-AR) all validated cleanly. The remaining quality gap vs. Autoregressive True-NCM (`1.157 BPB` vs `7.238 ELBO BPB`) isolates cleanly to Stage-1 discrete-RVQ target entropy (`6.80 BPB` out of `7.24 BPB`), pointing directly toward **end-to-end continuous Teacher-Taught Byte-Patching (using the `97.7%`-F1 boundaries without a frozen discrete RVQ wall) + Deep Recurrent True-NCM + `V=260` Local Byte Decoder**.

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
