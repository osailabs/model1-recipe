# Request for Comments (RFCs)

Use RFCs for decisions that affect multiple teams or **Layer 0–2 contracts**:
- Canonical checkpoint format & parameter naming changes
- Core model architecture choices (e.g., dense vs. MoE, attention variant, tokenizer)
- JAX module library / sharding conventions (e.g., Flax NNX vs. Equinox vs. pure functional pytrees)
- Cross-backend precision / quantization specs (FP8, NVFP4, BFP8_B)
- Criteria for graduating from `model1-recipe` to `model2-recipe`

## Process
1. Copy [`0000-template.md`](0000-template.md) to `NNNN-short-title.md`.
2. Open a PR for asynchronous feedback from affected owners.
3. Once accepted, update the status header and link the implementing PRs.

## Index
- [`RFC 0001`](0001-developmental-stem-english-rung-curriculum.md) — **Developmental STEM-in-Plain-English Synthetic Corpora & Zero-Shock Rung-Ladder Curriculum** *(Draft — Proof-of-Concept validated on Blackwell)*
- [`RFC 0002`](0002-daughter-eim1-forensics-and-experiments.md) — **`Sauers/daughter-eim1` Architectural Forensics & Planned Single-Axis Compute-Multiplier Experiments** *(Draft — Forensics Complete, `D1`/`D2`/`D3` Registered in ReiShI)*
