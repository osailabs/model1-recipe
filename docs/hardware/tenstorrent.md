# Tenstorrent Blackhole (`p150a` and TT Systems)

Target starting hardware: **Tenstorrent Blackhole p150a** (32 GB GDDR6 PCIe, Tensix cores), scaling up to multi-chip QuietBox / Galaxy topologies.

## Software Stack

Tenstorrent supports two complementary paths that plug cleanly into `model1-recipe`:

1. **JAX -> TT-XLA (Primary):**
   - Models written in standard JAX lower through **StableHLO -> TT-MLIR -> TT-NN / TT-Metalium**.
   - Keep shapes static and tile-friendly (multiples of `32` for Tensix `32x32` tiles) to avoid excessive recompilation or padding overhead.
2. **Custom Kernels via TT-NN / TT-Metalium (`packages/kernels/tt_metal/`):**
   - Hand-tuned Tensix compute/dataflow kernels written in TT-Metalium C++ or TT-NN ops.
   - Exposed into the JAX graph via StableHLO custom calls (or validated standalone via `model1.kernels.parity` against `model1.kernels.reference`).

## Setup Notes

Install the Tenstorrent SDK / `tt-xla` / `tt-metal` wheels matching your firmware and KMD version from Tenstorrent's official release channel, then install the repo workspace:

```bash
uv sync --extra tt --extra dev
```

## Practical Guidelines for `p150a` Runs

- Start with `recipes/model1_nano_p150a/pretrain.yaml` (tile-aligned hidden dims, `head_dim=64` or `128`, `vocab_size` padded to a multiple of `64`/`128`).
- Precision: start in `bf16` for parity with Blackwell and TPU runs; explore Tensix block-floating formats (`bfp8_b`, `bfp4_b`) via `PrecisionPolicy` once numerical baselines are locked.
- Always run `model1.kernels.parity` on CPU/Blackwell golden tensors to catch tile-padding or rounding drift early.
