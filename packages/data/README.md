# `model1.data` — Distillation, Sluice Classifier, Curriculum Mixer & Provenance

End-to-end corpus engineering pipeline for OSAI Labs `model1`, built around a verifiable cryptographic provenance trail (`ProvenanceLedger`).

## Pipeline Overview

```text
Raw Datasets (JSONL / Parquet / HF)
   │
   ├──► [1. Teacher Logit Distillation] (`distill.py`)
   │      • Open-weight teachers (e.g. Qwen4 FP8) -> top-K sparse logit shards + teacher ceilings
   │      • Extracts per-chunk NLL, in-context NLL drop (`ic_drop`), regime, domain & `data_value`
   │
   ├──► [2. Classifier Training] (`classifier.py`)
   │      • Trains compact multi-head JAX classifier on distilled teacher signals
   │      • Predicts `edu_score`, `data_value`, `nll`, `ic_drop`, `content_type` (6), `regime` (4)
   │
   ├──► [3. Sluice Box] (`sluice.py`, `dedup.py`)
   │      • Deterministic eval-holdout split (zero eval contamination)
   │      • Exact BLAKE2b + MinHash LSH fuzzy deduplication
   │      • Tier routing (`S` gold / `A` pretrain / `DROP`) -> ZSTD Parquet shards + `CurationReport`
   │
   └──► [4. Curriculum Mixer & Packer] (`mixer.py`)
          • Stage 1 pretrain (Tier S + A, deficit-tracked domain mix)
          • Stage 2 midtrain/anneal (`tier_s_only=true`, `stitch_long=true` same-doc chunk stitching)
          • Emits Mixed Parquet shards AND/OR packed `uint16`/`uint32` `.bin` shards + `DataManifest`
```

Every stage appends a tamper-evident, content-addressed `ProvenanceRecord` (`provenance.py`) linking parent record IDs, exact config SHA-256, model/teacher/classifier revisions, git SHA, input licenses, and per-shard SHA-256 hashes — ready for audit and Hugging Face Dataset Card export to `https://huggingface.co/OSAILABS`.

## CLI Quickstart

```bash
# Train distilled corpus classifier in JAX from teacher signal Parquet
uv run model1-data train-classifier --signals teacher_signals.parquet --out classifier.npz --ledger ledger.yaml

# Sift and deduplicate raw datasets into curated Parquet shards
uv run model1-data sluice --config recipes/data/sluice_default.yaml --inputs raw.jsonl --classifier classifier.npz --out out/curated --ledger ledger.yaml

# Mix curated domains into training Parquet + packed binary shards
uv run model1-data mix --config recipes/data/mixer_stage1_pretrain.yaml --out out/stage1 --ledger ledger.yaml

# Verify every SHA-256 digest & DAG link in the provenance trail
uv run model1-data verify-provenance --ledger ledger.yaml --check-files

# Trace upstream lineage or export a Hugging Face Dataset Card provenance section
uv run model1-data trace-lineage --ledger ledger.yaml --record-id <record_id>
uv run model1-data export-card --ledger ledger.yaml --record-id <record_id> --out DATASET_CARD.md
```
