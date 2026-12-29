# ruff: noqa: B023
"""5-second microbench: real attn_dW latency (dense NV4 vs BF16 strided vs BF16 contig vs NV4-SR contig/strided)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kernels as K
import torch


def bench(fn, warmup=6, iters=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def main():
    dev = torch.device("cuda")
    for label, S, D, N in [("D512_qkv", 16384, 512, 1536), ("D512_wo", 16384, 512, 512), ("D768_qkv", 8192, 768, 2304)]:
        x = torch.randn(S, D, device=dev, dtype=torch.bfloat16)
        w = torch.randn(N, D, device=dev, dtype=torch.bfloat16) * 0.02
        dy = torch.randn(S, N, device=dev, dtype=torch.bfloat16) * 1e-4
        x_s2 = x[0::2].contiguous()
        x_s3 = x[0::3][: (S // 3 // 64) * 64].contiguous()
        k2 = x_s2.shape[0]
        k3 = x_s3.shape[0]
        x_c2 = x[:k2]
        x_c3 = x[:k3]

        t_nv_full = bench(lambda: K.nvfp4_bwd_gemms(x, w, dy, True, True, True, 7))
        t_dx_only = bench(lambda: K.nvfp4_bwd_gemms(x, w, dy, True, False, False, 0))
        t_bf_s2 = bench(lambda: (K.nvfp4_bwd_gemms(x, w, dy, True, False), dy[0::2].t() @ x_s2))
        t_bf_s3 = bench(lambda: (K.nvfp4_bwd_gemms(x, w, dy, True, False), dy[0::3][:k3].t() @ x_s3))
        t_bf_c2 = bench(lambda: (K.nvfp4_bwd_gemms(x, w, dy, True, False), dy[:k2].t() @ x_c2))
        t_bf_c3 = bench(lambda: (K.nvfp4_bwd_gemms(x, w, dy, True, False), dy[:k3].t() @ x_c3))
        t_nv_c2 = bench(lambda: (K.nvfp4_bwd_gemms(x, w, dy, True, False), K.nvfp4_bwd_gemms(x_c2, w, dy[:k2], False, True, True, 7)))
        t_nv_c3 = bench(lambda: (K.nvfp4_bwd_gemms(x, w, dy, True, False), K.nvfp4_bwd_gemms(x_c3, w, dy[:k3], False, True, True, 7)))
        t_nv_s2 = bench(lambda: (K.nvfp4_bwd_gemms(x, w, dy, True, False), K.nvfp4_bwd_gemms(x_s2, w, dy[0::2].contiguous(), False, True, True, 7)))
        # Fused idea: quant_nvfp4_dual on full dy, but dW slices only first k2 rows? (No, k2=S/2!)
        print(f"\n=== {label} (S={S}, D={D}, N={N}) ===")
        print(f"  NV4_full (dX+dW): {t_nv_full:.3f}ms | dX_only: {t_dx_only:.3f}ms")
        print(f"  BF16 dW: str50={t_bf_s2:.3f} str33={t_bf_s3:.3f} | contig50={t_bf_c2:.3f} contig33={t_bf_c3:.3f}")
        print(f"  NV4  dW: str50={t_nv_s2:.3f} | contig50={t_nv_c2:.3f} contig33={t_nv_c3:.3f}")


if __name__ == "__main__":
    main()
