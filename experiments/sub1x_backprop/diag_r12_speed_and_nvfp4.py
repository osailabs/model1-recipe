# ruff: noqa: B023, E702
"""Fast (~45s) diagnostic:
1. Per-op RTX 5070 ms breakdown at step=400 on real ReLU^2 sparsity (D512_8L, B=32):
   - Dense BF16 / MXFP8 / NVFP4 for Attn, L0 MLP, L1-L7 MLP, LM_head
   - Family K (CSR 1b/4b/8b, CSC bw=4/8/16, auto) vs NeuronSparse Top-K (p=0.25/0.33/0.50 in NVFP4 & MXFP8)
   - Attn dW slices (str050, top50, str033, top35 in BF16)
2. Exact NVFP4 clipping/underflow & per-matrix gradient cosine vs exact BF16 at step=400:
   - mxfp8_all vs mxfp8_nvfp4_bwd (det) vs mxfp8_nvfp4_sr_bwd (SR)
   - Check dy/dz clipping fraction at inv_div=1/256 vs 1/128 vs 1/64
   - Check LM_head in MXFP8 vs NVFP4 & dX in MXFP8 + dW in NVFP4_SR!
"""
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


def cos(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    af, bf = a.float().flatten(), b.float().flatten()
    na, nb = af.norm(), bf.norm()
    if na == 0 or nb == 0:
        return 0.0, 0.0
    return float((af * bf).sum() / (na * nb)), float(na / nb)


def main():
    dev = torch.device("cuda")
    loader = TinyStoriesLoader(seq_len=512, seed=1337)
    cfg = Sub1xConfig(d_model=512, n_layers=8, n_heads=8, ff_dim=1536, seq_len=512, act="relu2", precision="mxfp8_all")
    m = Sub1xTransformer(cfg).to(dev, dtype=torch.bfloat16)
    opt, pairs = build_master_and_optimizer(m, lr=1.5e-3)
    sc = StepContext(dev, seed=0)
    sc.loss_scale = 1.0
    for s in range(1, 401):
        x, y = loader.next_batch(32, dev)
        sc.reset_step(s, exact_mode=False)
        m.forward_train(x, y, sc).backward()
        sync_grads_and_step(opt, pairs, 1.5e-3)
    print("Trained D512_8L to step=400.")

    # Capture real activations & gradients for L0, L4, L7, and LM_head
    x, y = loader.next_batch(32, dev)
    S, D, Fdim, V = 32 * 512, 512, 1536, 4096
    m.zero_grad(set_to_none=True)
    cur = m.tok_emb(x).to(torch.bfloat16)
    saved = {}
    for li, blk in enumerate(m.blocks):
        hn1 = blk.norm1(cur)
        hn1.retain_grad()
        qkv = F.linear(hn1, blk.wqkv)
        q, k, v = qkv.split(D, dim=-1)
        q = q.view(32, 512, 8, 64).transpose(1, 2)
        k = k.view(32, 512, 8, 64).transpose(1, 2)
        v = v.view(32, 512, 8, 64).transpose(1, 2)
        q = blk.q_norm(q); k = blk.k_norm(k)
        from methods import apply_rope
        q = apply_rope(q, m.rope_cos, m.rope_sin)
        k = apply_rope(k, m.rope_cos, m.rope_sin)
        ao = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous().view(32, 512, D)
        ao.retain_grad(); qkv.retain_grad()
        cur = cur + F.linear(ao, blk.wo)
        hn2 = blk.norm2(cur)
        hn2.retain_grad()
        z = F.linear(hn2, blk.w1)
        h = F.relu(z).square()
        h.retain_grad(); z.retain_grad()
        mo = F.linear(h, blk.w2)
        mo.retain_grad()
        cur = cur + mo
        saved[li] = (hn1, qkv, ao, hn2, z, h, mo, blk.wqkv.detach(), blk.wo.detach(), blk.w1.detach(), blk.w2.detach())
    hf = m.final_norm(cur).reshape(S, D)
    hf.retain_grad()
    w_lm = m.tok_emb.weight.to(torch.bfloat16)
    logits = F.linear(hf, w_lm)
    logits.retain_grad()
    loss = F.cross_entropy(logits.float(), y.reshape(-1))
    loss.backward()
    w_lm = w_lm.detach()

    print("\n=== 1. NVFP4 REAL CLIPPING / HEADROOM & GRAD COSINE (step=500) ===")
    tensors = [
        ("L0_dy_mlp", saved[0][6].grad.reshape(S, D), "dy"),
        ("L4_dy_mlp", saved[4][6].grad.reshape(S, D), "dy"),
        ("L7_dy_mlp", saved[7][6].grad.reshape(S, D), "dy"),
        ("L0_dz_mlp", saved[0][4].grad.reshape(S, Fdim), "dy"),
        ("L4_dqkv", saved[4][1].grad.reshape(S, 3 * D), "dy"),
        ("L4_dy_wo", saved[4][6].grad.reshape(S, D), "dy"),
        ("LM_dlogits", logits.grad.reshape(S, V), "dy"),
        ("L4_h_act", saved[4][5].detach().reshape(S, Fdim), "act"),
        ("L0_w1", saved[0][9], "w"),
        ("LM_w", w_lm, "w"),
    ]
    for nm, t, role in tensors:
        amax = float(t.abs().amax().item())
        gs = float(K._compute_nvfp4_gscale(t, role).item())
        max_repr = gs * 448.0 * 6.0
        clip_pct = float((t.abs() > max_repr).float().mean().item() * 100.0)
        q99 = float(t.reshape(-1)[::16].float().abs().quantile(0.9999).item())
        print(f"  {nm:12s}: amax={amax:.3e} q99.99={q99:.3e} gscale={gs:.3e} max_repr={max_repr:.3e} clip={clip_pct:.4f}% ratio(amax/max)={amax/max(max_repr,1e-30):.2f}x")

    print("\n=== 2. PER-OP REAL GRADIENT COSINE (MXFP8 vs NVFP4-det vs NVFP4-SR vs DX=MX8/DW=NV4-SR) ===")
    pairs_test = [
        ("L0_w2", saved[0][5].detach().reshape(S, Fdim), saved[0][10], saved[0][6].grad.reshape(S, D)),
        ("L0_w1", saved[0][3].detach().reshape(S, D), saved[0][9], saved[0][4].grad.reshape(S, Fdim)),
        ("L4_wqkv", saved[4][0].detach().reshape(S, D), saved[4][7], saved[4][1].grad.reshape(S, 3 * D)),
        ("L4_wo", saved[4][2].detach().reshape(S, D), saved[4][8], saved[4][6].grad.reshape(S, D)),
        ("L4_w2", saved[4][5].detach().reshape(S, Fdim), saved[4][10], saved[4][6].grad.reshape(S, D)),
        ("LM_head", hf.detach(), w_lm, logits.grad.reshape(S, V)),
    ]
    for nm, xx, ww, dy in pairs_test:
        dx_ref, dw_ref = dy @ ww, dy.t() @ xx
        dx_mx, dw_mx = K.mxfp8_bwd_gemms(xx, ww, dy, True, True, use_dual=True)
        dx_nd, dw_nd = K.nvfp4_bwd_gemms(xx, ww, dy, True, True, use_sr_dw=False, seed=42)
        _dx_ns, dw_ns = K.nvfp4_bwd_gemms(xx, ww, dy, True, True, use_sr_dw=True, seed=42)
        print(
            f"  {nm:8s} | MX8  dX={cos(dx_mx,dx_ref)[0]:.4f}({cos(dx_mx,dx_ref)[1]:.3f}) dW={cos(dw_mx,dw_ref)[0]:.4f}({cos(dw_mx,dw_ref)[1]:.3f})"
            f" | NV4d dX={cos(dx_nd,dx_ref)[0]:.4f}({cos(dx_nd,dx_ref)[1]:.3f}) dW={cos(dw_nd,dw_ref)[0]:.4f}({cos(dw_nd,dw_ref)[1]:.3f})"
            f" | NV4s dW={cos(dw_ns,dw_ref)[0]:.4f}({cos(dw_ns,dw_ref)[1]:.3f})"
        )

    print("\n=== 3. PER-OP REAL WALLCLOCK (ms/layer, D512_8L, B=32) ===")
    # LM head bwd
    xx, ww, dy = hf.detach().contiguous(), w_lm.contiguous(), logits.grad.reshape(S, V).contiguous()
    print(f"  LM_head bwd (16384x4096x512): BF16={bench(lambda:(dy@ww, dy.t()@xx)):.3f}ms | MX8={bench(lambda:K.mxfp8_bwd_gemms(xx,ww,dy,True,True)):.3f}ms | NV4={bench(lambda:K.nvfp4_bwd_gemms(xx,ww,dy,True,True)):.3f}ms")

    # Attn L4 bwd
    hx, wqkv, dqkv = saved[4][0].detach().reshape(S, D).contiguous(), saved[4][7].contiguous(), saved[4][1].grad.reshape(S, 3*D).contiguous()
    print(f"  L4 wqkv bwd (16384x1536x512): BF16={bench(lambda:(dqkv@wqkv, dqkv.t()@hx)):.3f}ms | MX8={bench(lambda:K.mxfp8_bwd_gemms(hx,wqkv,dqkv,True,True)):.3f}ms | NV4={bench(lambda:K.nvfp4_bwd_gemms(hx,wqkv,dqkv,True,True)):.3f}ms | NV4_dX+str50_BF16={bench(lambda:(K.nvfp4_bwd_gemms(hx,wqkv,dqkv,True,False), dqkv[::2].t()@hx[::2])):.3f}ms | MX8_dX+str50_BF16={bench(lambda:(K.mxfp8_bwd_gemms(hx,wqkv,dqkv,True,False), dqkv[::2].t()@hx[::2])):.3f}ms")

    # L1-L7 real MLP bwd shootout!
    print("\n  -- Real L1..L7 MLP backward (ms per layer & total L1..L7) --")
    tot_bf = tot_mx = tot_nv = tot_auto = tot_ns25_nv = tot_ns33_nv = tot_ns25_mx = 0.0
    for li in range(1, 8):
        xm = saved[li][3].detach().reshape(S, D).contiguous()
        hm = saved[li][5].detach().reshape(S, Fdim).contiguous()
        dm = saved[li][6].grad.reshape(S, D).contiguous()
        w1, w2 = saved[li][9].contiguous(), saved[li][10].contiguous()
        zm = saved[li][4].detach().reshape(S, Fdim).contiguous()
        t_bf = bench(lambda: (dm@w2, dm.t()@hm, K.relu2_bwd_from_h(hm, dm@w2).t()@xm, K.relu2_bwd_from_h(hm, dm@w2)@w1), 3, 12)
        def run_mx():
            dh, dw2 = K.mxfp8_bwd_gemms(hm, w2, dm, True, True)
            a, b, c, dd = K.relu2_bwd_from_h_mxfp8_dual(hm, dh)
            wt, ws = K.quant_mxfp8_trans(w1); xt, xs = K.quant_mxfp8_trans(xm)
            return K.mxfp8_mm(a, b, wt, ws), K.mxfp8_mm(c, dd, xt, xs), dw2
        def run_nv():
            dh, dw2 = K.nvfp4_bwd_gemms(hm, w2, dm, True, True)
            a, b, c, dd, g = K.relu2_bwd_from_h_nvfp4_dual(hm, dh)
            wt, ws, gw = K.quant_nvfp4_trans(w1, False, 0); xt, xs, gx = K.quant_nvfp4_trans(xm, False, 0)
            return K.nvfp4_mm(a, b, wt, ws, torch.bfloat16, g, gw), K.nvfp4_mm(c, dd, xt, xs, torch.bfloat16, g, gx), dw2
        h_rm, rm, nnz_t = K.relu2_fwd_rowmask(zm, alpha_tok=0.10)
        nnz_f = float(nnz_t.item()) / float(S * Fdim)
        cm = K.transpose_bitmask_row_to_col(rm)
        t_mx = bench(run_mx, 3, 12)
        t_nv = bench(run_nv, 3, 12)
        t_csr1 = bench(lambda: K.exact_relu2_csr_mlp_bwd(xm, dm, h_rm, w1, w2, rm, n_bufs=1), 3, 12)
        t_csr4 = bench(lambda: K.exact_relu2_csr_mlp_bwd(xm, dm, h_rm, w1, w2, rm, n_bufs=4), 3, 12)
        t_csc8 = bench(lambda: (K.transpose_bitmask_row_to_col(rm), K.exact_relu2_csc_mlp_bwd(xm, dm, h_rm, w1, w2, cm, block_w=8)), 3, 12)
        t_csc4 = bench(lambda: (K.transpose_bitmask_row_to_col(rm), K.exact_relu2_csc_mlp_bwd(xm, dm, h_rm, w1, w2, cm, block_w=4)), 3, 12)
        t_auto = min(t_csr1, t_csr4, t_csc8, t_csc4)
        # NeuronSparse Top-K p=0.25 (F=384) & p=0.33 (F=512) in NVFP4 & MXFP8!
        def run_ns(p_f, prec):
            kf = 384 if p_f == 0.25 else 512
            e = K.fast_channel_l2(hm, row_stride=16)
            idx = torch.topk(e, kf, sorted=False).indices.sort().values
            hs = hm.index_select(1, idx).contiguous()
            w1s = w1.index_select(0, idx).contiguous()
            w2s = w2.index_select(1, idx).contiguous()
            if prec == "nv4":
                dh, dw2 = K.nvfp4_bwd_gemms(hs, w2s, dm, True, True)
                a, b, c, dd, g = K.relu2_bwd_from_h_nvfp4_dual(hs, dh)
                wt, ws, gw = K.quant_nvfp4_trans(w1s, False, 0); xt, xs, gx = K.quant_nvfp4_trans(xm, False, 0)
                dx = K.nvfp4_mm(a, b, wt, ws, torch.bfloat16, g, gw)
                dw1 = K.nvfp4_mm(c, dd, xt, xs, torch.bfloat16, g, gx)
            else:
                dh, dw2 = K.mxfp8_bwd_gemms(hs, w2s, dm, True, True)
                a, b, c, dd = K.relu2_bwd_from_h_mxfp8_dual(hs, dh)
                wt, ws = K.quant_mxfp8_trans(w1s); xt, xs = K.quant_mxfp8_trans(xm)
                dx = K.mxfp8_mm(a, b, wt, ws, torch.bfloat16)
                dw1 = K.mxfp8_mm(c, dd, xt, xs, torch.bfloat16)
            o1 = torch.zeros_like(w1); o1.index_copy_(0, idx, dw1)
            o2 = torch.zeros_like(w2); o2.index_copy_(1, idx, dw2)
            return dx, o1, o2
        t_ns25_nv = bench(lambda: run_ns(0.25, "nv4"), 3, 12)
        t_ns33_nv = bench(lambda: run_ns(0.33, "nv4"), 3, 12)
        t_ns25_mx = bench(lambda: run_ns(0.25, "mx8"), 3, 12)
        tot_bf += t_bf; tot_mx += t_mx; tot_nv += t_nv; tot_auto += t_auto
        tot_ns25_nv += t_ns25_nv; tot_ns33_nv += t_ns33_nv; tot_ns25_mx += t_ns25_mx
        print(f"    L{li} (nnz={nnz_f*100:4.2f}%): BF16={t_bf:.3f} MX8={t_mx:.3f} NV4={t_nv:.3f} | CSR1={t_csr1:.3f} CSR4={t_csr4:.3f} CSC8={t_csc8:.3f} CSC4={t_csc4:.3f} | NS25_NV4={t_ns25_nv:.3f} NS33_NV4={t_ns33_nv:.3f} NS25_MX8={t_ns25_mx:.3f}")
    print(f"  TOTAL L1..L7 (ms): BF16={tot_bf:.2f} | MX8={tot_mx:.2f} | NV4={tot_nv:.2f} | BestK={tot_auto:.2f} | NS25_NV4={tot_ns25_nv:.2f} | NS33_NV4={tot_ns33_nv:.2f} | NS25_MX8={tot_ns25_mx:.2f}")


if __name__ == "__main__":
    main()
