# Google TPUs (`tpu`)

Target hardware: Google Cloud TPU slices (v4 / v5e / v5p / v6e Trillium / Ironwood) for large-scale pretraining, midtraining, and scaling-law sweeps.

## Software Stack

```bash
uv sync --extra jax-tpu --extra dev
```

## Design Guidelines for TPU Efficiency

- **Sharding:** Use `model1.distributed.MeshSpec` mapped onto JAX `Mesh` / `NamedSharding` (GSPMD / Shardy). Prefer explicit sharding annotations at major layer boundaries so XLA layouts remain predictable and debuggable.
- **MXU-friendly shapes:** Keep `d_model`, `intermediate_size`, `head_dim` (`>= 128`), batch-per-chip, and `vocab_size` aligned to multiples of `128` (and `256` where practical) for peak MXU utilization.
- **Custom TPU Kernels (`packages/kernels/pallas/`):** Write fused FlashAttention, splash/ring attention, MoE GMM/megablocks, and fused cross-entropy kernels in **JAX Pallas (Mosaic TPU)**. Validate every kernel against `model1.kernels.reference` via `model1.kernels.parity`.
- **Cross-Hardware Checkpointing:** Save canonical checkpoints (Orbax / canonical key layout) to GCS/object storage so a run pretrained on a TPU slice can resume seamlessly on Blackwell GPUs for midtrain, post-train, or vLLM/SGLang RL rollouts.
