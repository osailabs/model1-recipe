# ruff: noqa: B023
"""Profile real trained ReLU^2 hot-channel skewness & fix SM tail stragglers / atomic contention!"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import kernels as K
import torch
import torch.nn.functional as F
from bench import (
    StepContext,
    Sub1xConfig,
    Sub1xTransformer,
    TinyStoriesLoader,
    build_master_and_optimizer,
    sync_grads_and_step,
)


def bench(fn, warmup=6, iters=25):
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
    loader = TinyStoriesLoader(seq_len=512, seed=1337)
    cfg = Sub1xConfig(d_model=512, n_layers=8, n_heads=8, ff_dim=1536, seq_len=512, act="relu2", precision="mxfp8_all", use_fused_qkv_rope=True)
    m = Sub1xTransformer(cfg).to(dev, dtype=torch.bfloat16)
    opt, pairs = build_master_and_optimizer(m, lr=1.5e-3)
    sc = StepContext(dev, seed=0)
    sc.loss_scale = 1.0
    for s in range(1, 801):
        x, y = loader.next_batch(32, dev)
        sc.reset_step(s, exact_mode=False)
        m.forward_train(x, y, sc).backward()
        sync_grads_and_step(opt, pairs, 1.5e-3)

    x, y = loader.next_batch(32, dev)
    dy_dummy = torch.randn(16384, 512, device=dev, dtype=torch.bfloat16)
    print("\n=== REAL step=800 ReLU^2 Distribution & Kernel Latency (D=512, B=32, alpha=0.10) ===")
    with torch.no_grad():
        cur = m.tok_emb(x).to(torch.bfloat16)
        tot_mx = 0.0
        tot_best = 0.0
        for li, blk in enumerate(m.blocks):
            hn2 = blk.norm2(cur).reshape(-1, 512).contiguous()
            z = F.linear(hn2, blk.w1)
            h, rm, nnz_t = K.relu2_fwd_rowmask(z, alpha_tok=0.10)
            nnz_pct = float(nnz_t.item()) / (16384 * 1536) * 100.0
            cm = K.transpose_bitmask_row_to_col(rm)
            # Measure hot-channel skewness!
            mask_b = h > (h.amax(dim=1, keepdim=True) * 0.10)
            col_cnt = mask_b.sum(dim=0).float()
            row_cnt = mask_b.sum(dim=1).float()
            max_c, p99_c, med_c = int(col_cnt.max().item()), int(torch.quantile(col_cnt, 0.99).item()), int(col_cnt.median().item())
            max_r, med_r = int(row_cnt.max().item()), int(row_cnt.median().item())
            dead_c = float((col_cnt == 0).float().mean().item()) * 100.0

            def dense_mx():
                dh, dw2 = K.mxfp8_bwd_gemms(h, blk.w2, dy_dummy, True, True, use_dual=True)
                dzq, dzs, dztq, dzts = K.relu2_bwd_from_h_mxfp8_dual(h, dh)
                w1tq, w1ts = K.quant_mxfp8_trans(blk.w1)
                dx = K.mxfp8_mm(dzq, dzs, w1tq, w1ts, out_dtype=torch.bfloat16)
                xtq, xts = K.quant_mxfp8_trans(hn2)
                dw1 = K.mxfp8_mm(dztq, dzts, xtq, xts, out_dtype=torch.bfloat16)
                return dx, dw1, dw2

            t_mx = bench(dense_mx)
            t_csc = {bw: bench(lambda b=bw: K.exact_relu2_csc_mlp_bwd(hn2, dy_dummy, h, blk.w1, blk.w2, cm, block_w=b), warmup=4, iters=18) for bw in (8, 16, 32, 64, 128)}
            t_csr1 = bench(lambda: K.exact_relu2_csr_mlp_bwd(hn2, dy_dummy, h, blk.w1, blk.w2, rm, n_bufs=1, num_warps=4), warmup=4, iters=18)
            t_csr4 = bench(lambda: K.exact_relu2_csr_mlp_bwd(hn2, dy_dummy, h, blk.w1, blk.w2, rm, n_bufs=4, num_warps=4), warmup=4, iters=18)
            t_csr8 = bench(lambda: K.exact_relu2_csr_mlp_bwd(hn2, dy_dummy, h, blk.w1, blk.w2, rm, n_bufs=8, num_warps=4), warmup=4, iters=18)
            t_tr = bench(lambda: K.transpose_bitmask_row_to_col(rm), warmup=4, iters=18)
            best_t = min(t_mx, min(t_csc.values()) + t_tr, t_csr1, t_csr4, t_csr8)
            if li >= 1:
                tot_mx += t_mx
                tot_best += best_t
            print(
                f"L{li} nnz={nnz_pct:4.2f}% (dead={dead_c:4.1f}% col_med={med_c:4d} p99={p99_c:5d} max={max_c:5d} | row_med={med_r:3d} max={max_r:3d})"
            )
            print(
                f"   MX8={t_mx:.3f} | CSC[8/16/32/64/128]={t_csc[8]:.3f}/{t_csc[16]:.3f}/{t_csc[32]:.3f}/{t_csc[64]:.3f}/{t_csc[128]:.3f} (+tr={t_tr:.3f}) "
                f"| CSR[1b/4b/8b]={t_csr1:.3f}/{t_csr4:.3f}/{t_csr8:.3f}"
            )
            cur = blk.forward_exact(cur, m.rope_cos, m.rope_sin)
        print(f"L1-L7 SUM: Dense MX8={tot_mx:.2f}ms | Best Sparse={tot_best:.2f}ms (save {tot_mx-tot_best:.2f}ms/step!)")


if __name__ == "__main__":
    main()
