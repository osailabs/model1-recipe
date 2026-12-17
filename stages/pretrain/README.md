# Stage 1: Pretraining (`model1.pretrain`)

Owns base language-model pretraining:
- Next-token prediction & auxiliary losses (e.g. z-loss, MoE load-balancing loss, MTP heads)
- Document-boundary causal masking & sequence packing policies
- Scaling-law sweep orchestration and token-budget schedules (WSD / cosine)

Shared training loop, sharding, checkpointing, and precision live in `packages/runtime` and `packages/distributed`.
