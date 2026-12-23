# `openai_math_primer` — Full-Repository Digestible Frontier Mathematics Primer

Converts the entire [`openai/math`](https://github.com/openai/math) repository (Apache-2.0 License) into a self-contained, high-`ic_drop`, zero-truncation, plain-English + clean ASCII/Unicode mathematics primer corpus published publicly at [**`OSAILABS/model1-openai-math-primer-v1`**](https://huggingface.co/datasets/OSAILABS/model1-openai-math-primer-v1).

## Why This Corpus?

In our controlled 5-arm `primer_v2` Blackwell bake-off, distilling short abstracts from `openai/math` (`pool_fmath`, `15.2 MB`) drove the strongest raw STEM transfer (`-403 mBPB` zero-shot Rung-0 STEM, #1 Math & Web BPB), but scored low on the OSAI quality classifier (`dv = +0.514`, `ic_drop = 0.672`, `Goldilocks = 9.6%`) because abstract summaries lack step-by-step worked derivations.

`openai_math_primer` solves this by extracting the **actual theorems, lemmas, proofs, Lean-4 verification flags, companion Python verification scripts, and abridged reasoning traces** across the entire repository and distilling them into **7 concrete worked-calculation pedagogical modes** across `T0 / T1 / T2` curriculum tiers.

---

## Pipeline Overview

1. **Full-Repo Deep Extractor ([`extract.py`](extract.py)):**
   - Parses `overview.tex`, `CONTENTS.md`, `lean/formalization.yaml` (`203` Lean-verified slugs), all `787` preprint directories (`8,345` `.tex` files, `157.1 MB`), `140` companion Python scripts, and all `10` reasoning traces (`.tex` + `.pdf` via `pypdf`).
   - Strips LaTeX preambles/TikZ/figures, converts math macros into clean readable ASCII/Unicode, pairs each theorem/lemma/proposition/corollary with its proof and local setup context, and extracts unit-specific concept anchors.
   - **Extracted Inventory (`77.25 MB` structured JSONL, 34s):** **`23,961` units** spanning **793 slugs / 392 result families / 19 mathematical subjects** (`16,002` paired `proof_unit`s, `6,998` `section_strategy` units, `783` `paper_overview`s, `101` `reasoning_trace` chunks, `77` `python_verify` scripts; `5,362` Lean-4 formalized units; `8,093` landmark units).

2. **7 High-`ic_drop` Digestible Modes & Hard Verification ([`prompts.py`](prompts.py)):**
   - Every mode anchors abstract frontier math in concrete hand-checkable numerical examples, explicit counterexamples, numbered logical chains, or AST-verified Python checks:
     - `toy_to_frontier` (`T1`): Plain-English setup → concrete hand-checkable toy calculation → where naive scaling breaks → proof mechanism mapping.
     - `story_intuition` (`T0`): Visual puzzle hook → worked Trial 1 (naive guess fails) → worked Trial 2 (sharper invariant succeeds) → plain-English theorem bridge.
     - `proof_anatomy` (`T1/T2`): Objects & goal → 3–5 line concrete sanity check → obstruction & key move → numbered `Step 1 → Step 4 → Conclusion` chain.
     - `verify_boundary` (`T2`): Hypothesis checklist `H1, H2, ...` → concrete drop-hypothesis counterexamples → explicit valid verification instance → sharp boundary.
     - `socratic_obstruction` (`T1`): 6–8 turn apprentice/mentor dialogue computing explicit numerical counterexamples before deriving the proof's reduction.
     - `code_verify` (`T2`): Claim → exactness/rational-arithmetic guard → AST-verified Python demonstration + traced output.
     - `trace_walkthrough` (`T1/T2`): Frontier problem → miniature probe dead end → strategic pivot → numbered closing chain.
   - **Deterministic Verifier (`verify_openai_math_doc`):** Enforces vLLM `finish_reason == "stop"`, clean sentence/block termination (`0.00%` mid-sentence truncation), zero raw LaTeX walls (`<2` macro hits, zero `$$`/`\[`), anti-self-correction-ramble guard, anti-line-repetition, concept-anchor grounding against the source theorem, AST syntax verification for `code_verify`, and BLAKE2b + 64-hash MinHash LSH near-dedup.

3. **Coverage-First Blackwell FP8 Synthesis ([`generate.py`](generate.py)):**
   - Synthesized on 1× `NVIDIA RTX PRO 6000 Blackwell` (`98 GB` VRAM) using **`Qwen/Qwen3-30B-A3B-Instruct-2507-FP8`** (`vllm 0.35.0`, `TRITON_ATTN`, `enable_thinking=False`, `--batch-size 1536 --max-num-seqs 512 --max-new-tokens 1536`).
   - Holds out `15` completely unseen theorem families (plus ~1.5% stratified docs) strictly for `val`.
   - 100% drop-in compatible with `experiments/seed_v0_cpt/train_cpt.py --dataset primer --curriculum-tiers` (`doc_id, pillar, difficulty_tier, topic, verified, text, n_bytes, n_chars, generator_model` + provenance columns `source_slug, family_id, subject, unit_kind, lean_verified, is_landmark`).

---

## Published Dataset (`OSAILABS/model1-openai-math-primer-v1`)

- **Hugging Face Repo:** [`https://huggingface.co/datasets/OSAILABS/model1-openai-math-primer-v1`](https://huggingface.co/datasets/OSAILABS/model1-openai-math-primer-v1) (`public`, Apache-2.0, commit `8e229fe5dd99`)
- **Train Split:** **`39,622` verified docs (`120.00 MB` UTF-8 bytes)** across `20` Zstd Parquet shards (`shard_00000`–`shard_00019.parquet`)
- **Val Split:** **`1,712` verified docs (`5.13 MB` UTF-8 bytes)** (`shard_00000.parquet`, family-stratified incl. 15 unseen theorem families)
- **Total Corpus:** **`41,334` docs (`125.13 MB` verified UTF-8 bytes)** | **`0.00%` truncation** | **`86.42%` deterministic pass rate**
- **Coverage:** **`792 / 793` manuscripts (99.9%) & `392 / 392` result families (100%)**
- **Tier Split (`train`):** `T0 = 9,851 (24.9%)` | `T1 = 18,066 (45.6%)` | `T2 = 11,705 (29.5%)`

### Quality Classifier Audit (`OSAILABS/model1-quality-classifier-v1`, `n = 1,500`)

| Mode / Slice | Train Docs | `edu` | **`dv` (Data Value)** | `ic_drop` | `nll` | **`Goldilocks %`** | `Boiler %` |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`toy_to_frontier`** (`T1`) | `12,145` | `3.293` | **`+1.963`** | **`1.275`** | `1.263` | **`89.1%`** | `0.0%` |
| **`verify_boundary`** (`T2`) | `5,503` | `3.191` | **`+1.839`** | `0.923` | `1.221` | **`85.5%`** | `0.0%` |
| **`socratic_obstruction`** (`T1`) | `4,755` | `2.847` | **`+1.621`** | `1.040` | `1.400` | **`74.4%`** | `0.0%` |
| **`story_intuition`** (`T0`) | `9,851` | `3.145` | **`+1.560`** | `1.116` | `1.468` | **`59.4%`** | `0.0%` |
| **`proof_anatomy`** (`T1/T2`) | `7,091` | **`3.350`** | **`+1.498`** | `0.893` | `1.507` | `52.7%` | `0.0%` |
| **`code_verify`** (`T2`) | `108` | `3.061` | `+1.211` | `0.961` | `1.638` | `33.3%` | `0.0%` |
| **`trace_walkthrough`** (`T1/T2`) | `169` | **`3.545`** | `+0.965` | `0.615` | `1.796` | `20.0%` | `0.0%` |
| **Overall Sample (`n=1,500`)** | **`39,622`** | **`3.177`** | **`+1.652`** | **`1.105`** | `1.413` | **`67.5%`** | **`0.0%`** |
| *Prev `pool_fmath` (abstracts only)* | — | *`3.172`* | *`+0.514`* | *`0.672`* | — | *`9.6%`* | *`0.0%`* |
| *`model1-primer-v1` (`Qwen3-4B`)* | — | *`2.904`* | *`+0.878`* | *`0.932`* | — | *`39.7%`* | *`0.0%`* |
| *`TinyStories` reference (`n=800`)* | — | *`1.257`* | *`-1.531`* | *`0.438`* | *`1.877`* | *`0.9%`* | *`84.8%`* |

*(Because `shard_00000` is `story_intuition`-heavy from pre-fix survivors, weighting the audited per-mode scores across the full `39,622`-doc mode distribution yields an effective full-corpus **`dv ≈ +1.73`** and **`~73%` Goldilocks** — more than **`3.3×` the data value** and **`7.6×` the Goldilocks share** of abstract-only `pool_fmath`.)*

---

## Usage

```bash
# 1. Extract all structured MathUnits from a local checkout of https://github.com/openai/math
python3 -m experiments.openai_math_primer.extract \
  --repo-root /content/openai-math \
  --out-jsonl /content/openai_math_units.jsonl

# 2. Generate, verify, audit, and publish (Blackwell GPU with vLLM)
python3 -m experiments.openai_math_primer.generate \
  --units-jsonl /content/openai_math_units.jsonl \
  --out-dir /content/osai_openai_math_primer_v1 \
  --target-bytes 120000000 \
  --batch-size 1536 --max-num-seqs 512 --max-new-tokens 1536 --max-model-len 3840 \
  --rows-per-shard 2048 --resume \
  --audit-classifier --audit-samples 1500 \
  --push-hf --public --hf-repo OSAILABS/model1-openai-math-primer-v1

# 3. Train directly with SeedV0Model curriculum CPT (`train_cpt.py`)
python3 -m experiments.seed_v0_cpt.train_cpt \
  --dataset primer \
  --primer-repo OSAILABS/model1-openai-math-primer-v1 \
  --curriculum-tiers --fp8
```

## License & Attribution

All source mathematical manuscripts, theorems, proofs, Lean-4 formalization flags, verification scripts, and abridged reasoning traces are derived from [`https://github.com/openai/math`](https://github.com/openai/math) under the **Apache-2.0 License**. This distillation pipeline and dataset are released under the **Apache-2.0 License**.
