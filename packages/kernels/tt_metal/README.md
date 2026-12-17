# Tenstorrent TT-Metalium & TT-NN Kernels

Custom kernels targeting **Tenstorrent Blackhole (`p150a`+)** and multi-chip TT systems.

## Conventions
- Place low-level C++ Tensix compute/dataflow kernels and TT-NN composite ops here.
- Wire ops into the JAX (`TT-XLA`) path via StableHLO custom calls, and register Python entrypoints with `@register_kernel(..., backend=Backend.TT, ...)`.
- Always test tile-aligned (`32x32`) and non-tile-aligned edge shapes against `model1.kernels.reference` via `model1.kernels.parity.assert_parity`.
