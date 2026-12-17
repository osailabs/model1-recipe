# `model1-recipe` Architecture

## 1. Monorepo Layering (Enforced DAG)

All packages under `packages/` and `stages/` share the PEP 420 namespace `model1.*` and follow a strict bottom-up dependency graph enforced by `tools/check_layering.py`:

```mermaid
flowchart BT
    common["Layer 0: model1.common\n(configs, backend detection, ckpt & data manifests)"]
    kernels["Layer 1: model1.kernels\n(reference ops, registry, parity, CUDA/Triton/Pallas/TT-Metal)"]

    distributed["Layer 2: model1.distributed\n(MeshSpec, sharding, collectives)"]
    models["Layer 2: model1.models\n(ModelConfig, blocks, registry)"]
    data["Layer 2: model1.data\n(tokenizers, packing, mixtures)"]
    runtime["Layer 2: model1.runtime\n(shared JAX trainer, precision, schedules)"]
    torch_bridge["Layer 2: model1.torch_bridge\n(canonical<->HF keys, DLPack, SafeTensors)"]

    inference["Layer 3: model1.inference\n(serving & rollout engine protocols)"]
    evals["Layer 3: model1.evals\n(probes, downstream & safety evals)"]
    pretrain["Layer 3: model1.pretrain"]
    midtrain["Layer 3: model1.midtrain"]
    posttrain["Layer 3: model1.posttrain"]
    rl["Layer 3: model1.rl\n(algos, rollout, envs/verifiers)"]

    recipes["Layer 4: recipes/ & experiments/"]

    kernels --> common
    distributed --> common
    models --> common
    models --> kernels
    models --> distributed
    data --> common
    runtime --> common
    runtime --> kernels
    runtime --> distributed
    runtime --> models
    runtime --> data
    torch_bridge --> common
    torch_bridge --> models

    inference --> common
    inference --> models
    inference --> torch_bridge
    evals --> common
    evals --> models
    evals --> inference

    pretrain --> runtime
    midtrain --> runtime
    posttrain --> runtime
    rl --> runtime
    rl --> inference
    rl --> evals

    recipes --> pretrain
    recipes --> midtrain
    recipes --> posttrain
    recipes --> rl
```

### Key Boundary Rules
1. **No upward imports.** A lower layer may never import from a higher layer.
2. **Stage isolation.** `pretrain`, `midtrain`, `posttrain`, and `rl` share mechanics via `model1.runtime` rather than duplicating trainers or importing across stages arbitrarily.
3. **PyTorch isolation.** Only `model1.torch_bridge`, backend-specific kernel hooks under `model1.kernels`, and rollout/eval adapters under `model1.inference` / `stages/rl/rollout` may import `torch`. Core JAX packages stay clean so TPU and Tenstorrent environments never need PyTorch installed.

## 2. JAX-First with First-Class PyTorch Support

| Concern | Primary Path (JAX) | PyTorch Interop Path |
| :--- | :--- | :--- |
| **Training & Sharding** | JAX + XLA (TPU, CUDA, TT-XLA) + explicit sharding / GSPMD / Shardy | Optional PyTorch reference / contributor ablations via `torch_bridge` |
| **Custom Kernels** | Pallas (TPU/GPU), Triton, JAX FFI -> CUDA/CUTLASS/CuTe, StableHLO custom calls -> TT-Metalium | PyTorch custom ops / Triton / CUDA verified against the exact same `model1.kernels.reference` ops |
| **Checkpoints & Publishing** | Orbax / sharded arrays adhering to `model1.common.checkpoint` canonical keys | Bidirectional conversion to SafeTensors / HuggingFace `state_dict` via `model1.torch_bridge` for publishing to [`https://huggingface.co/OSAILABS`](https://huggingface.co/OSAILABS) |
| **RL Rollouts & Serving** | Native JAX / TPU / TT-NN rollout engines | vLLM / SGLang rollout workers fed via canonical SafeTensors or zero-copy DLPack / IPC weight sync |

## 3. Lifecycle: `model1` -> `model2` -> `model3`

Each major generation gets its own focused monorepo:
- **During `model1`**: Everything lives here so cross-cutting changes (e.g., changing attention layout across kernels + model + checkpoint converter + RL rollout) land atomically in one PR.
- **At graduation to `model2`**: Proven Layer 0–3 packages and core stage harnesses seed `model2-recipe`; `experiments/` and `model1`-specific recipes remain archived here for reproducibility.
