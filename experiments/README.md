# Experiments Sandbox

Create a dedicated subdirectory `experiments/<topic_or_handle>/` for exploratory research:
- Novel architecture blocks (hybrid SSM/attention, MoE routing variants, MTP heads, optimizers like Muon)
- Low-precision experiments (NVFP4 on Blackwell, BFP8_B on Tenstorrent, FP8 scaling laws)
- Custom RL algorithms, reward shaping, and verifier prototypes

## Rules
- Experiments may import freely from `packages/*` and `stages/*`.
- Nothing in `packages/`, `stages/`, or `recipes/` may import from `experiments/`.
- **One architecture diagram per architecture experiment:** Every architectural experiment under `experiments/<arch>/` must include a single paper-style flowchart image named `architecture.png` (clean white background, bottom-to-top dataflow, solid core path vs. dashed config-gated/auxiliary paths) embedded at the top of its `README.md`. Keep it to **one image per architecture** — do not commit intermediate HTML/SVG scratch files.
- Once an idea proves itself (parity + scaling-law/eval/throughput win), graduate it cleanly into `packages/`, `stages/`, or `recipes/`.
- When OSAI Labs cuts `model2-recipe`, `experiments/` stays archived here.
