# ruff: noqa: B023, E701, E702
"""Verify transpose_bitmask_row_to_col bit-exactness & latency at D=512, 768, 1024."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kernels as K
import torch


def bench(fn, warmup=10, iters=50):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters): fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / iters

def main():
    dev = torch.device("cuda")
    for label, S, _D, F in [("D512", 16384, 512, 1536), ("D768", 8192, 768, 2304), ("D1024", 4096, 1024, 3072)]:
        z = torch.randn(S, F, device=dev, dtype=torch.bfloat16) - 1.5
        h, rm, nnz = K.relu2_fwd_rowmask(z, alpha_tok=0.10)
        _cm_ref, _nnz_ref = K.pack_relu2_colmask(h, alpha_tok=0.10)
        # Re-pack exact nonzero of rm via colmask on (h > thresh)
        h_thr = torch.where(h > h.amax(dim=1, keepdim=True) * 0.10, h, torch.zeros_like(h))
        cm_ref2, nnz_ref2 = K.pack_relu2_colmask(h_thr, alpha_tok=0.0)
        cm_got = K.transpose_bitmask_row_to_col(rm)
        exact = bool((cm_got == cm_ref2).all().item())
        t_tr = bench(lambda: K.transpose_bitmask_row_to_col(rm))
        t_fp = bench(lambda: K.relu2_fwd_rowmask(z, alpha_tok=0.10))
        t_old = bench(lambda: (K.relu2_fwd(z), K.pack_relu2_colmask(h, alpha_tok=0.10)))
        print(f"{label}: bit_exact={exact} nnz_match={nnz.item()==nnz_ref2.item()} | fwd_rmask={t_fp:.3f}ms + trans={t_tr:.3f}ms = {t_fp+t_tr:.3f}ms vs old={t_old:.3f}ms")
        assert exact, f"Bitmask transpose mismatch on {label}!"

if __name__ == "__main__":
    main()
