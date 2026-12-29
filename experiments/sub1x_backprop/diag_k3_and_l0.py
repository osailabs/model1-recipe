# ruff: noqa: B007
"""Diagnose (1) strided-0.50 dW sensitivity (attn vs lm_head), (2) L0..L7 alpha_tok sparsity & cosines, (3) D=768 BLOCK_D parity."""
from __future__ import annotations

import math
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


def cos_and_nr(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    af, bf = a.float().flatten(), b.float().flatten()
    an = float(af.norm().item())
    bn = float(bf.norm().item())
    c = float((af * bf).sum().item()) / (an * bn + 1e-12)
    return c, an / (bn + 1e-12)


def main():
    dev = torch.device("cuda")

    # 1. Verify D=768 BLOCK_D parity in kernels.exact_relu2_csc_mlp_bwd!
    print("=== 1. Non-pow2 D=768 CSC Kernel Parity ===")
    S, D, Fdim = 8192, 768, 2304
    x7 = torch.randn(S, D, device=dev, dtype=torch.bfloat16)
    dy7 = torch.randn(S, D, device=dev, dtype=torch.bfloat16)
    w1_7 = torch.randn(Fdim, D, device=dev, dtype=torch.bfloat16) * 0.02
    w2_7 = torch.randn(D, Fdim, device=dev, dtype=torch.bfloat16) * 0.02
    h7 = ((torch.rand(S, Fdim, device=dev) < 0.02).bfloat16() * (torch.rand(S, Fdim, device=dev, dtype=torch.bfloat16) + 0.1)).contiguous()
    cm7, nnz7 = K.pack_relu2_colmask(h7, alpha_tok=0.0)
    dh7 = dy7 @ w2_7
    dw2_ref = dy7.t() @ h7
    dz7 = K.relu2_bwd_from_h(h7, dh7)
    dx_ref = dz7 @ w1_7
    dw1_ref = dz7.t() @ x7
    dx_c, dw1_c, dw2_c = K.exact_relu2_csc_mlp_bwd(x7, dy7, h7, w1_7, w2_7, cm7, block_w=128)
    print(f"  D=768 nnz={nnz7.item()/(S*Fdim)*100:.2f}% | cos dX={cos_and_nr(dx_c, dx_ref)[0]:.6f} dW1={cos_and_nr(dw1_c, dw1_ref)[0]:.6f} dW2={cos_and_nr(dw2_c, dw2_ref)[0]:.6f}")

    # 2. Train D=512 8L to step=600 and measure K3 & L0..L7 alpha_tok!
    print("\n=== 2. Training D=512 8L to step=600 (exact BF16) ===")
    loader = TinyStoriesLoader(seq_len=512, seed=1337)
    base_cfg = Sub1xConfig(d_model=512, n_layers=8, n_heads=8, ff_dim=1536, seq_len=512, act="relu2", precision="bf16")
    m = Sub1xTransformer(base_cfg).to(dev, dtype=torch.bfloat16)
    opt, pairs = build_master_and_optimizer(m, lr=1.5e-3)
    sc = StepContext(dev, seed=0)
    for s in range(1, 601):
        x, y = loader.next_batch(32, dev)
        sc.reset_step(s, exact_mode=True)
        m.forward_train(x, y, sc).backward()
        sync_grads_and_step(opt, pairs, 1.5e-3)

    x, y = loader.next_batch(32, dev)
    # Reference exact grads
    m.cfg = base_cfg
    for b in m.blocks:
        b.cfg = base_cfg
    sc.reset_step(601, exact_mode=True)
    m.forward_exact(x, y).backward()
    ref_g = {n: p.grad.float().clone() for n, p in m.named_parameters() if p.grad is not None}
    for p in m.parameters():
        p.grad = None

    print("\n=== 3. Strided 0.50 dW Unbiasedness & Cosine Diagnostic (step=601) ===")
    for tag, kw in [
        ("str050_both", dict(attn_dw_slice_p=0.50, lm_dw_slice_p=0.50, dw_slice_mode="strided")),
        ("str050_attn_only", dict(attn_dw_slice_p=0.50, lm_dw_slice_p=1.0, dw_slice_mode="strided")),
        ("str050_lm_only", dict(attn_dw_slice_p=1.0, lm_dw_slice_p=0.50, dw_slice_mode="strided")),
        ("str050_both_contig", dict(attn_dw_slice_p=0.50, lm_dw_slice_p=0.50, dw_slice_mode="contig")),
        ("str050_both_mx_dw", dict(attn_dw_slice_p=0.50, lm_dw_slice_p=0.50, dw_slice_mode="strided", dw_slice_bf16=False)),
    ]:
        cfg = Sub1xConfig(**{**base_cfg.__dict__, "precision": "mxfp8_all", "use_fused_qkv_rope": True, "use_zero_z_relu2": True, **kw})
        m.cfg = cfg
        for b in m.blocks:
            b.cfg = cfg
        sc.reset_step(601, exact_mode=False)
        sc.opt_step = 601
        m.forward_train(x, y, sc).backward()
        c_emb, nr_emb = cos_and_nr(m.tok_emb.weight.grad, ref_g["tok_emb.weight"])
        aq = [cos_and_nr(m.blocks[i].wqkv.grad, ref_g[f"blocks.{i}.wqkv"])[0] for i in range(8)]
        ao = [cos_and_nr(m.blocks[i].wo.grad, ref_g[f"blocks.{i}.wo"])[0] for i in range(8)]
        am = [cos_and_nr(m.blocks[i].w1.grad, ref_g[f"blocks.{i}.w1"])[0] for i in range(8)]
        # Also verify 2-step average for str050_both
        print(f"  [{tag:20s}] emb={c_emb:.4f}(nr={nr_emb:.3f}) wqkv={sum(aq)/8:.4f} wo={sum(ao)/8:.4f} mlp_w1={sum(am)/8:.4f}")
        for p in m.parameters():
            p.grad = None

    # Also test 2-slot average for str050_both (must be ~1.000 if zero bug!)
    cfg = Sub1xConfig(**{**base_cfg.__dict__, "precision": "bf16", "attn_dw_slice_p": 0.50, "lm_dw_slice_p": 0.50, "dw_slice_mode": "strided", "dw_slice_bf16": True, "use_fused_qkv_rope": True})
    m.cfg = cfg
    for b in m.blocks:
        b.cfg = cfg
    acc = {n: torch.zeros_like(v) for n, v in ref_g.items()}
    for st in (0, 1):
        sc.reset_step(st, exact_mode=False)
        sc.opt_step = st
        m.forward_train(x, y, sc).backward()
        for n, p in m.named_parameters():
            if p.grad is not None:
                acc[n] += p.grad.float() * 0.5
                p.grad = None
    dots = sum(float((acc[n] * ref_g[n]).sum().item()) for n in acc)
    nr = sum(float(ref_g[n].square().sum().item()) for n in acc)
    nv = sum(float(acc[n].square().sum().item()) for n in acc)
    print(f"  [str050_2slot_avg_bf16] cos={dots/(math.sqrt(nr*nv)+1e-12):.6f} norm_ratio={math.sqrt(nv)/(math.sqrt(nr)+1e-12):.5f}")

    # 4. Per-layer sparsity & cosine sweep on alpha_tok (including L0 and L7!)
    print("\n=== 4. Per-Layer Sparsity & Gradient Cosines vs alpha_tok (step=600) ===")
    with torch.no_grad():
        cur = m.tok_emb(x).to(torch.bfloat16)
        hs, xs_l, _dys = [], [], []
        for li, blk in enumerate(m.blocks):
            cur = cur + blk._attn_branch(cur, m.rope_cos, m.rope_sin, StepContext(dev), 0)
            hn2 = blk.norm2(cur).reshape(-1, 512)
            h_l = F.relu(F.linear(hn2, blk.w1)).square()
            xs_l.append(hn2)
            hs.append(h_l)
            cur = cur + F.linear(h_l, blk.w2).view_as(cur)
    # Grab true dy at each MLP via hooks
    dy_map = {}
    hooks = []
    for li, blk in enumerate(m.blocks):
        def mk_h(idx):
            def fn(mod, gi, go):
                dy_map[idx] = go[0].detach().reshape(-1, 512)
            return fn
        hooks.append(blk.norm2.register_forward_hook(lambda *a: None))
    # Simpler: re-run exact fwd storing MLP outputs with grad
    cur = m.tok_emb(x).to(torch.bfloat16)
    mlp_outs = []
    for li, blk in enumerate(m.blocks):
        h1 = blk.norm1(cur)
        qkv = F.linear(h1, blk.wqkv)
        q, k, v = qkv.split(512, dim=-1)
        q = F.rms_norm(q.view(32, 512, 8, 64).transpose(1, 2), (64,), blk.q_norm.weight, 1e-6)
        k = F.rms_norm(k.view(32, 512, 8, 64).transpose(1, 2), (64,), blk.k_norm.weight, 1e-6)
        v = v.view(32, 512, 8, 64).transpose(1, 2)
        from methods import apply_rope
        q, k = apply_rope(q, m.rope_cos, m.rope_sin), apply_rope(k, m.rope_cos, m.rope_sin)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous().view(32, 512, 512)
        cur = cur + F.linear(out, blk.wo)
        hn2 = blk.norm2(cur)
        hh = F.relu(F.linear(hn2, blk.w1)).square()
        mo = F.linear(hh, blk.w2)
        mo.retain_grad()
        mlp_outs.append((hn2.detach().reshape(-1, 512), hh.detach().reshape(-1, 1536), mo, blk.w1.detach(), blk.w2.detach()))
        cur = cur + mo
    hf = m.final_norm(cur)
    loss = F.cross_entropy(F.linear(hf, m.tok_emb.weight).reshape(-1, 4096).float(), y.reshape(-1))
    loss.backward()

    for alpha in (0.00, 0.05, 0.10, 0.15, 0.20, 0.30):
        print(f"  -- alpha_tok = {alpha:.2f} --")
        for li in (0, 1, 3, 5, 7):
            xl, hl, mo, w1l, w2l = mlp_outs[li]
            dyl = mo.grad.reshape(-1, 512)
            # exact ref
            dhl = dyl @ w2l
            dw2_r = dyl.t() @ hl
            dz_r = 2.0 * hl.float().sqrt().to(torch.bfloat16) * dhl
            dx_r = dz_r @ w1l
            dw1_r = dz_r.t() @ xl
            # thresh
            mask = hl > 0 if alpha == 0.0 else hl > hl.amax(dim=1, keepdim=True) * alpha
            nnz_p = float(mask.float().mean().item()) * 100.0
            hs_m = hl * mask
            dw2_m = dyl.t() @ hs_m
            dz_m = dz_r * mask
            dx_m = dz_m @ w1l
            dw1_m = dz_m.t() @ xl
            print(f"    L{li}: nnz={nnz_p:5.2f}% | cos dX={cos_and_nr(dx_m, dx_r)[0]:.4f} dW1={cos_and_nr(dw1_m, dw1_r)[0]:.4f} dW2={cos_and_nr(dw2_m, dw2_r)[0]:.4f}")


if __name__ == "__main__":
    main()
