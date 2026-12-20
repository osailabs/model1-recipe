# `seed_v0_cpt` — Model 1 Seed-v0 Continued Pretraining & Private Checkpoint Sync

![Model 1 Seed-v0 Architecture](architecture.png)

`experiments/seed_v0_cpt/` provides the clean PyTorch + Triton continued-pretraining (CPT) harness, 64K Rust `tiktoken` tokenizer loader, and **private** Hugging Face checkpoint synchronization for the OSAI Labs **Model 1 Seed-v0** lineage (`44.93M` backbone + `67.8 MB` separable Engram banks + `2.73M` Multi-Span EMA-JEPA head).

## Architecture Summary

- **Ring-Factored Vocabulary & Trunk:** `vocab_size = 65,536` (`n_vocab_rings = 2`, `d_vocab = 128`), trunk width `n_rings = 1, d_ring = 256` with `RingRMSNorm` for exact zero-shock progressive width growth (`grow_width_`).
- **Looped Core Topology:** `Preamble(1) → Core(4) × R(2..4) → Coda(1)` with 4 per-pass Block AttnRes loop adapters, Layer-0 value residual, and fixed-point extrapolation guard (`decay = 0.80, norm_cap = 1.05`).
- **Attention & Sparse MoE:** 2D-RoPE GQA (`4 Q / 2 KV`, `head_dim = 64`), 8-expert top-1 quaternion-gated (`QuatGP`) MoE (`d_exp = 256`) + shared hub (`d_hub = 128`) with auxiliary-free `router_bias` load balancing.
- **Separable Conditional Memory:** `hot_bigram` (`262,812 × 16`) and `gen_trigram` (`787,066 × 16`) causal prime-hashed Engram banks injected at sites `[0, 1]` with `p = 0.15` training bank dropout.
- **Auxiliary Multi-Span EMA-JEPA:** Action-free multi-block future latent predictor (`+1..4`, `+5..12`, `+13..20`), 17-knot FP32 isotropic Gaussian regularizer, and causal latent-intent head (0 inference overhead when detached).

## Private Checkpoint Policy

In-progress checkpoints are stored as pickle-free **SafeTensors + JSON** in the **private** Hugging Face repository `OSAILABS/model1-seed-ckpt` (`private=True` enforced by `hf_sync.py`) for cross-system syncing across Blackwell GPUs, Tenstorrent `p150a`, and TPUs. Checkpoints are only promoted to a public base repository when a complete base milestone is finalized.

## Quickstart (Blackwell GPU)

```bash
# Baseline held-out evaluation across OSAILABS/model1-pretrain-{math,code,web,science}
python -m experiments.seed_v0_cpt.train_cpt \
  --seed-tag seed-v0-rl \
  --eval-only

# Continued pretraining with joint Multi-Span EMA-JEPA & private HF checkpoint syncing
python -m experiments.seed_v0_cpt.train_cpt \
  --seed-tag seed-v0-rl \
  --run-tag cpt-v1-500m \
  --target-tokens 500000000 \
  --use-jepa \
  --hf-push-every 2000
```
