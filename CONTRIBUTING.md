# Contributing to `model1-recipe`

Welcome to OSAI Labs. This repo is designed so many contributors can move fast in parallel across architectures, custom kernels, data, training stages, and RL — without destabilizing shared infrastructure.

## Core Workflow: Sandbox -> Core Graduation

1. **Explore freely in [`experiments/`](experiments/):**
   - Put exploratory ideas, architecture ablations, novel RL objectives, and early kernel prototypes in `experiments/<topic_or_handle>/`.
   - Experiments may depend on any `packages/*` or `stages/*` package, **never the reverse**.
2. **Graduate proven work into core (`packages/`, `stages/`, `recipes/`):**
   - An idea graduates once it has reproducible evidence (scaling-law win, eval win, or throughput/memory win) and passes parity, lint, and layering checks.
   - Changes to **Layer 0–2 contracts** (checkpoint key spec, `ModelConfig`, `DataManifest`, kernel dispatch interface, or dependency rules) require a brief RFC in [`docs/rfcs/`](docs/rfcs/).

## Non-Negotiable Guardrails

### 1. Respect the Monorepo Dependency DAG
Run the automated architecture linter before opening a PR:
```bash
uv run python tools/check_layering.py
uv run pytest
uv run ruff check .
```
- Lower layers never import higher layers (`common` -> `kernels` -> `distributed`/`models`/`data`/`runtime`/`torch_bridge` -> `inference`/`evals`/`stages/*` -> `recipes`/`experiments`).
- Core JAX packages (`common`, `distributed`, `models`, `data`, `runtime`) **must not** hard-import `torch`. All PyTorch integration goes through `model1.torch_bridge`, backend-specific kernel hooks, or inference/RL rollout adapters.

### 2. Custom Kernel Parity
Every custom kernel (`cuda`, `triton`, `pallas`, `tt_metal`) must:
1. Have a clean mathematical reference in `packages/kernels/src/model1/kernels/reference/`.
2. Pass `model1.kernels.parity.assert_parity` across edge shapes (non-power-of-two sequence lengths, GQA ratios, mixed/low precision, gradient checks where applicable).
3. Include a microbenchmark script in `packages/kernels/bench/` showing speedups on target hardware.

### 3. Zero Binary Blobs in Git
Never commit model weights, tokenized datasets, Parquet/Arrow shards, checkpoints, or profiler traces. Commit only code, configs, RFCs, and content-addressed manifests (`model1.common.manifest.DataManifest`).

### 4. Graduating to `model2`
When OSAI Labs cuts `model2-recipe`, we carry forward the verified core (`packages/` + `stages/` + proven `recipes/`) and leave `experiments/` behind in `model1-recipe` as an archival snapshot. Keeping clean boundaries now makes that cut effortless.
