# Stage 4: RL Research (`model1.rl`)

Owns online reinforcement learning & verifiable reasoning research:
- **`algos/`:** Policy optimization algorithms (GRPO, PPO, REINFORCE++, RLOO, CISPO, KL/clipping ablations)
- **`rollout/`:** Sync and async trajectory generation driving `model1.inference.InferenceEngine` (JAX/TPU, vLLM/SGLang PyTorch, or TT-NN) with fast policy weight sync
- **`envs/`:** Verifiers (math, code execution sandboxes, formal proofs), multi-turn tool environments, and reward models
