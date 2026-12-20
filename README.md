# OSAI Labs — `model1-recipe`

Generation-1 frontier model monorepo for **OSAI Labs**.

This repository holds the full vertical stack for designing, training, evaluating, and serving `model1` — from custom accelerator kernels and distributed runtimes to pretraining, midtraining, post-training, and RL research. When a major architectural or paradigm shift warrants a clean break, proven foundations graduate into `model2-recipe`.

## Design Principles

1. **JAX-first, with first-class PyTorch support:**
   - **JAX** is the primary training and modeling stack, targeting **Google TPUs** (XLA:TPU + Pallas), **NVIDIA GPUs** (XLA:GPU + Pallas/Triton + CUDA/CUTLASS via JAX FFI), and **Tenstorrent** (TT-XLA + TT-Metalium custom ops) from one coherent core.
   - **PyTorch** is supported as a first-class citizen via [`packages/torch_bridge`](packages/torch_bridge) — canonical checkpoint/parameter mapping, zero-copy DLPack interop, shared kernel parity testing, and direct compatibility with vLLM/SGLang for RL rollouts and HuggingFace export.
2. **One shared runtime, four clean research stages:**
   - Distributed systems, optimizers, precision policies, and checkpointing live once in `packages/`.
   - `stages/pretrain`, `stages/midtrain`, `stages/posttrain`, and `stages/rl` stay thin and focused on stage-specific objectives, curricula, environments, and algorithms.
3. **Strict bottom-up dependency DAG:**
   - Enforced automatically via [`tools/check_layering.py`](tools/check_layering.py) and `tests/test_architecture_dag.py`.
4. **Canonical checkpoints & reference kernel parity:**
   - Every custom kernel (`cuda`, `triton`, `pallas`, `tt_metal`) is validated against pure mathematical references in [`packages/kernels/src/model1/kernels/reference`](packages/kernels/src/model1/kernels/reference).
   - Checkpoints use a framework-agnostic canonical key spec so runs can move seamlessly between TPUs, Blackwell GPUs, and Tenstorrent cards.
5. **Zero blobs in Git (Artifacts on Hugging Face):**
   - Published checkpoints, tokenizers, and model artifacts live on Hugging Face at [`https://huggingface.co/OSAILABS`](https://huggingface.co/OSAILABS) (with working training checkpoints/datasets in external object storage). Git tracks only code, configs, RFCs, and content-addressed manifests.

## Repository Map

```text
model1-recipe/
├── docs/                  # Architecture spec, hardware guides (Blackwell/TT/TPU), RFCs
├── packages/              # Reusable core libraries (enforced bottom-up DAG)
│   ├── common/            #   Layer 0: configs, backend detection, canonical ckpt & data manifests
│   ├── kernels/           #   Layer 1: math reference, backend registry, parity harness, CUDA/Triton/Pallas/TT-Metal
│   ├── distributed/       #   Layer 2: multi-accelerator MeshSpec & sharding rules
│   ├── models/            #   Layer 2: canonical model specs & architecture registry
│   ├── data/              #   Layer 2: tokenization, packing, mixture & curriculum specs
│   ├── runtime/           #   Layer 2: shared JAX training loop, optimizers, precision/FP8/FP4 policies
│   ├── torch_bridge/      #   Layer 2: canonical<->HF/PyTorch weight mapping & DLPack interop
│   ├── inference/         #   Layer 3: unified serving & RL rollout engine protocols
│   └── evals/             #   Layer 3: model1 adapters & specs bridging the evals/ submodules
├── evals/                 # Pinned Git submodules (osailabs/pretrain-eval, general-eval, sft-eval)
├── stages/                # Layer 3: focused research & training stages
│   ├── pretrain/          #   Base LM pretraining, scaling sweeps, WSD/cosine schedules
│   ├── midtrain/          #   Long-context/RoPE extension, annealing, specialized mixes
│   ├── posttrain/         #   SFT, chat/tool templates, preference tuning (DPO), distillation
│   └── rl/                #   GRPO/PPO/RLVR algorithms, rollout orchestration, verifiers & envs
├── recipes/               # Layer 4: official reproducible model1 run configs (p150a, Blackwell, TPU)
├── experiments/           # Sandboxed contributor research (graduate proven ideas into core)
├── infra/                 # Cluster launchers (Slurm/K8s/TPU-VM) & Dockerfiles
├── tools/                 # Repo automation (layering linter, checkpoint tools)
└── tests/                 # Parity, layering DAG, recipe validation, and interop tests
```

## Quickstart

This repository uses [`uv`](https://docs.astral.sh/uv/) workspaces with hardware-specific optional extras so contributors only install the accelerator stack they need.

```bash
# Initialize pinned eval submodules (pretrain-eval, general-eval, sft-eval)
git submodule update --init --recursive

# Base workspace + dev tools (works on CPU anywhere: Linux, macOS, Windows)
uv sync --extra dev
uv run pytest
uv run python tools/check_layering.py

# Install an accelerator stack alongside dev tools:
uv sync --extra jax-cpu --extra dev          # Local JAX CPU development
uv sync --extra jax-cuda --extra dev         # NVIDIA Blackwell / H100 / B200 clusters
uv sync --extra jax-tpu --extra dev          # Google Cloud TPU VMs
uv sync --extra jax-cuda --extra torch --extra dev  # NVIDIA + PyTorch/vLLM interop
```

For Tenstorrent Blackhole (`p150a`+) setup (TT-XLA / TT-NN / TT-Metalium), see [`docs/hardware/tenstorrent.md`](docs/hardware/tenstorrent.md).

## Hardware Guides & Docs

- [`docs/architecture.md`](docs/architecture.md) — Monorepo dependency DAG, JAX-first + PyTorch bridge contract, and `model1 -> model2` graduation guidelines
- [`docs/hardware/blackwell.md`](docs/hardware/blackwell.md) — RTX PRO 6000 Blackwell & NVIDIA clusters
- [`docs/hardware/tenstorrent.md`](docs/hardware/tenstorrent.md) — Tenstorrent Blackhole `p150a` and TT pods
- [`docs/hardware/tpu.md`](docs/hardware/tpu.md) — Google TPUs (JAX + Pallas + Shardy/GSPMD)
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — Sandbox-to-core workflow, kernel parity requirements, and RFC process

## License

MIT + NO CLAUDE License (`MITNC-1.0`, `SPDX-License-Identifier: LicenseRef-MITNC-1.0`) — see [`LICENSE`](LICENSE).
