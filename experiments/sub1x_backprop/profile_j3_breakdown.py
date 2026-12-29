"""Fine-grained per-op CUDA Event profiler for Family J (J3_adw0.125_ns0.20_mxall / mxbwd)."""
from __future__ import annotations

import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import kernels as K
import torch
import torch.nn.functional as F


def bench(fn, warmup=10, iters=50):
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
    B, T, D, H, Fdim, V = 32, 512, 512, 8, 1536, 4096
    Dh = D // H
    S = B * T
    F_eff = 320  # round_64(0.20 * 1536)
    k_dw = 2048  # 0.125 * 16384
    h = torch.randn(S, D, device=dev, dtype=torch.bfloat16)
    dy = torch.randn(S, D, device=dev, dtype=torch.bfloat16)
    dqkv = torch.randn(S, 3 * D, device=dev, dtype=torch.bfloat16)
    wqkv = torch.randn(3 * D, D, device=dev, dtype=torch.bfloat16)
    wo = torch.randn(D, D, device=dev, dtype=torch.bfloat16)
    w1 = torch.randn(Fdim, D, device=dev, dtype=torch.bfloat16)
    w2 = torch.randn(D, Fdim, device=dev, dtype=torch.bfloat16)
    hh = F.relu(torch.randn(S, Fdim, device=dev, dtype=torch.bfloat16)).square()
    n_idx = torch.randperm(Fdim, device=dev)[:F_eff].sort().values
    h_s = hh.index_select(1, n_idx).contiguous()
    w1_s = w1.index_select(0, n_idx).contiguous()
    w2_s = w2.index_select(1, n_idx).contiguous()
    dh_s = torch.randn(S, F_eff, device=dev, dtype=torch.bfloat16)
    q = torch.randn(B, H, T, Dh, device=dev, dtype=torch.bfloat16)
    k = torch.randn(B, H, T, Dh, device=dev, dtype=torch.bfloat16)
    v = torch.randn(B, H, T, Dh, device=dev, dtype=torch.bfloat16)
    out, lse, csq, csk, mq, mk, ps, po, _ = torch.ops.aten._scaled_dot_product_flash_attention.default(q, k, v, 0.0, True, False)
    dout4 = torch.randn_like(out)
    qkv3 = torch.randn(B, T, 3 * D, device=dev, dtype=torch.bfloat16)
    qn = torch.ones(Dh, device=dev, dtype=torch.bfloat16)
    kn = torch.ones(Dh, device=dev, dtype=torch.bfloat16)
    cos = torch.ones(T, Dh // 2, device=dev, dtype=torch.bfloat16)
    sin = torch.zeros(T, Dh // 2, device=dev, dtype=torch.bfloat16)
    h_dw = h[:k_dw].contiguous()
    out_dw = h[:k_dw].contiguous()
    w_lm = torch.randn(V, D, device=dev, dtype=torch.bfloat16)
    dlog = torch.randn(S, V, device=dev, dtype=torch.bfloat16)
    logits = torch.randn(S, V, device=dev, dtype=torch.bfloat16)
    tgts = torch.randint(0, V, (S,), device=dev)
    _, lse_ce, _ = K.fused_ce_with_gradnorm(logits, tgts)

    print("=== 8-Layer Breakdown of J3_adw0.125_ns0.20_mxall (B=32, T=512, D=512) ===")
    items = [
        ("wo dX (mxfp8)", lambda: K.mxfp8_bwd_gemms(out_dw, wo, dy, True, False), 8),
        ("wo dW (bf16 0.125)", lambda: dy[:k_dw].t() @ out_dw, 8),
        ("FA bwd (8/8 heads)", lambda: torch.ops.aten._scaled_dot_product_flash_attention_backward.default(dout4, q, k, v, out, lse, csq, csk, mq, mk, 0.0, True, ps, po), 8),
        ("d_out transpose+contig", lambda: dy.view(B, T, H, Dh).transpose(1, 2).contiguous(), 8),
        ("qkv_rope_bwd (8/8)", lambda: K.fused_qkv_qknorm_rope_bwd(dout4, dout4, dout4, qkv3, qn, kn, cos, sin, H, Dh), 8),
        ("wqkv dX (mxfp8)", lambda: K.mxfp8_bwd_gemms(h_dw, wqkv, dqkv, True, False), 8),
        ("wqkv dW (bf16 0.125)", lambda: dqkv[:k_dw].t() @ h_dw, 8),
        ("MLP channel_l1", lambda: K.fast_channel_l1(hh, row_stride=16), 8),
        ("MLP topk+sort", lambda: torch.topk(torch.randn(Fdim, device=dev), F_eff, sorted=False)[1].sort(), 8),
        ("MLP index_select h", lambda: hh.index_select(1, n_idx).contiguous(), 8),
        ("MLP index_select w1+w2", lambda: (w1.index_select(0, n_idx).contiguous(), w2.index_select(1, n_idx).contiguous()), 8),
        ("MLP w2_s pair (mxfp8)", lambda: K.mxfp8_bwd_gemms(h_s, w2_s, dy, True, True, use_dual=True), 8),
        ("MLP w2_s pair (bf16)", lambda: (dy @ w2_s, dy.t() @ h_s), 8),
        ("MLP relu2_bwd_from_h", lambda: K.relu2_bwd_from_h(h_s, dh_s), 8),
        ("MLP w1_s pair (mxfp8)", lambda: K.mxfp8_bwd_gemms(h, w1_s, dh_s, True, True, use_dual=True), 8),
        ("MLP w1_s pair (bf16)", lambda: (dh_s @ w1_s, dh_s.t() @ h), 8),
        ("MLP zeros+index_copy dw1+2", lambda: (torch.zeros_like(w1).index_copy_(0, n_idx, w1_s), torch.zeros_like(w2).index_copy_(1, n_idx, w2_s)), 8),
        ("LM ce_bwd (1x)", lambda: K.fused_ce_bwd(logits, tgts, lse_ce, 1.0 / S), 1),
        ("LM dX (mxfp8, 1x)", lambda: K.mxfp8_bwd_gemms(h_dw, w_lm, dlog, True, False), 1),
        ("LM dW (bf16 0.125, 1x)", lambda: dlog[:k_dw].t() @ h_dw, 1),
        ("FWD w1+w2 (mxfp8)", lambda: (K.mxfp8_mm(*K.quant_mxfp8_row(h), *K.quant_mxfp8_row(w1)), K.mxfp8_mm(*K.quant_mxfp8_row(hh), *K.quant_mxfp8_row(w2))), 8),
        ("FWD relu2 (bf16)", lambda: K.relu2_fwd(hh), 8),
    ]
    total_bwd_mx = 0.0
    for nm, fn, mult in items:
        ms = bench(fn)
        t = ms * mult
        print(f"  {nm:28s}: {ms:.3f}ms x {mult} = {t:.2f}ms")
        if not nm.startswith("FWD") and "bf16)" not in nm:
            total_bwd_mx += t
    print(f"  SUM bwd components (est)    : {total_bwd_mx:.2f}ms")

if __name__ == "__main__":
    main()
