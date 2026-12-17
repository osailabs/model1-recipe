# Evaluation Submodules (`evals/`)

OSAI Labs maintains standalone evaluation suites that are pinned into `model1-recipe` as Git submodules:

| Submodule | Repository | Stage |
| :--- | :--- | :--- |
| [`pretrain-eval`](pretrain-eval/) | `https://github.com/osailabs/pretrain-eval` | Pretrain & Midtrain (BPB domains, trajectory graphs, checkpoint sweeps, `CustomModelAdapter`) |
| [`general-eval`](general-eval/) | `https://github.com/osailabs/general-eval` | General capability benchmarks across base, post-trained, and RL models |
| [`sft-eval`](sft-eval/) | `https://github.com/osailabs/sft-eval` | Post-training / SFT instruction, chat, and tool-use evaluations |

## Submodule Commands

```bash
# Clone with all eval submodules:
git clone --recurse-submodules https://github.com/osailabs/model1-recipe.git

# Or initialize/update after cloning:
git submodule update --init --recursive

# Run pretrain-eval standalone (uses its own uv.lock):
cd evals/pretrain-eval && uv sync && uv run pretrain-eval validate
```

Integration hooks and `model1` checkpoint adapters (e.g., `pretrain-eval`'s `CustomModelAdapter`) live in [`packages/evals`](../packages/evals/).
