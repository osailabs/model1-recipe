# Kernel Microbenchmarks & Roofline Harness

Place standalone kernel latency, HBM/GDDR bandwidth, and TFLOP/s roofline benchmarks here.

Every benchmark PR graduating a kernel into `packages/kernels/` should report:
- Target accelerator & driver/firmware/compiler versions (e.g., RTX PRO 6000 Blackwell, Blackhole p150a, TPU v5p/v6e)
- Shape matrix (batch, seq_len, hidden_dim, head_dim, dtype)
- Numerical parity metrics (`max_abs_err`, `rms_err`, `cosine_sim`) vs. `model1.kernels.reference`
- Achieved throughput vs. hardware roofline (% peak TFLOP/s or % memory bandwidth)
