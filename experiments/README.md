# Experiments Sandbox

Create a dedicated subdirectory `experiments/<topic_or_handle>/` for exploratory research:
- Novel architecture blocks (hybrid SSM/attention, MoE routing variants, MTP heads, optimizers like Muon)
- Low-precision experiments (NVFP4 on Blackwell, BFP8_B on Tenstorrent, FP8 scaling laws)
- Custom RL algorithms, reward shaping, and verifier prototypes

## Rules
- Experiments may import freely from `packages/*` and `stages/*`.
- Nothing in `packages/`, `stages/`, or `recipes/` may import from `experiments/`.
- Once an idea proves itself (parity + scaling-law/eval/throughput win), graduate it cleanly into `packages/`, `stages/`, or `recipes/`.
- When OSAI Labs cuts `model2-recipe`, `experiments/` stays archived here.
