# AGENTS.md — Guide for Coding Agents in `model1-recipe`

This repository is the **OSAI Labs** generation-1 frontier model monorepo (`model1-recipe`). Many individual contributors direct agents here across modeling, custom kernels, distributed systems, data, training stages, and RL. Keep changes modular, verified, and respectful of the repo boundaries below.

## Core Context

- **Framework strategy:** **JAX-first** for modeling, training, and sharding, with **first-class PyTorch support** via `packages/torch_bridge` (canonical `<->` HuggingFace/PyTorch weight mapping, DLPack interop, vLLM/SGLang RL rollouts, and PyTorch kernel comparison).
- **Hardware targets:** Multi-backend by design — starting with **NVIDIA Blackwell (RTX PRO 6000 Blackwell)**, **Tenstorrent Blackhole (`p150a`)**, and **Google TPUs**, scaling to additional GPU/TPU/TT clusters. Never hardcode assumptions for a single accelerator.
- **Artifacts:** Published checkpoints, tokenizers, and datasets live on Hugging Face at `https://huggingface.co/OSAILABS` (and external object storage), **never in Git**.
- **Lifecycle:** Proven core work graduates cleanly into `model2-recipe` when a major generation shift occurs; exploratory work stays isolated in `experiments/`.

## Where Code Belongs

| Path | Put this here | Do NOT put here |
| :--- | :--- | :--- |
| `packages/common` | Layer 0 configs, backend detection, canonical checkpoint & data manifest schemas | Model code, `torch`/`jax` hard imports |
| `packages/kernels` | Pure NumPy math references (`reference/`), registry, parity checks, and hardware kernels (`cuda/`, `triton/`, `pallas/`, `tt_metal/`) | Stage-specific training loops |
| `packages/distributed`, `models`, `data`, `runtime` | Shared Layer 2 parallelism (`MeshSpec`), model blocks/configs, data mixing, and shared JAX training engine | Direct `torch` imports, duplicated stage trainers |
| `packages/torch_bridge` | Canonical `<->` HF/PyTorch key mapping, SafeTensors/OSAILABS export, DLPack interop | Core JAX training logic |
| `packages/inference`, `evals` | Unified serving/RL rollout protocols and `model1` adapters for the eval submodules | Raw eval benchmark repos (those live in `evals/`) |
| `stages/{pretrain,midtrain,posttrain,rl}` | Thin stage-specific objectives, curricula, chat/tool templates, RL algos, rollouts, verifiers/envs | Copy-pasted distributed trainers or cross-stage imports |
| `recipes/` | Official, schema-validated YAML configs (`tests/test_recipes.py` validates these) | Untested scratch sweeps |
| `experiments/<topic>/` | Fast contributor research, ablations, prototypes, and one `architecture.png` diagram per architecture experiment | Core code depended on by `packages/` or `stages/` |
| `evals/` | Pinned Git submodules (`pretrain-eval`, `general-eval`, `sft-eval`) | Unrequested edits inside submodules |

## Non-Negotiable Rules

1. **Respect the dependency DAG & PyTorch isolation:**
   - Enforced by `tools/check_layering.py`. Lower layers never import higher layers; core packages never import from `experiments/`.
   - Only `torch_bridge`, `kernels`, `inference`, and `rl` may import `torch` directly.
   - Keep heavy optional frameworks (`jax`, `torch`, `ttnn`, `vllm`) lazily imported or gated so CPU-only `uv sync --extra dev && uv run pytest` always works on any OS.
2. **Kernel parity is mandatory:**
   - Every custom kernel (`cuda`, `triton`, `pallas`, `tt_metal`) must have a mathematical reference in `packages/kernels/src/model1/kernels/reference/` and pass `model1.kernels.parity.assert_parity`.
3. **Zero large binary blobs in Git:**
   - Never commit weights (`.safetensors`, `.pt`, `.ckpt`), datasets (`.parquet`, `.npy`, `.tar`), or profiler traces. Commit code, YAML configs, RFCs, content-addressed manifests, and lightweight architecture documentation diagrams (`architecture.png`).
4. **One architecture diagram per architecture experiment:**
   - Every architecture experiment under `experiments/<arch>/` must include **one** clean, paper-style bottom-to-top flowchart (`experiments/<arch>/architecture.png`), embedded at the top of its `README.md`. Keep it to a single PNG per architecture (do not commit intermediate HTML/SVG scratch generators).
5. **Leave `evals/*` submodules untouched** unless the user explicitly asks to modify or bump an eval submodule.
6. **Layer 0–2 contract changes:** Keep canonical checkpoint keys (`model1.common.checkpoint`), `ModelConfig`, and `DataManifest` backward-compatible where possible; note breaking changes in `docs/rfcs/`.

## Verification Before Finishing

Run these fast checks after every code change:

```bash
uv run python tools/check_layering.py
uv run pytest
uv run ruff check .
uv run mypy packages stages tools
```

If you add a new workspace package under `packages/` or `stages/`, register its allowed dependencies in `tools/check_layering.py`, add its `src/` path to `[tool.mypy] mypy_path` in `pyproject.toml`, and include a `py.typed` marker.

## Git Workflow

- Follow the directing contributor's branch/commit instructions (by default on `main`, commit and push verified changes cleanly with concise commit messages).
- Never commit `.venv/`, compiler caches, or secrets/tokens.
