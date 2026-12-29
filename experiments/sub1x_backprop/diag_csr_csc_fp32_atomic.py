# ruff: noqa: B023, E702
"""15s diagnostic: BF16 vs FP32 atomic_add in Family K CSR/CSC + alpha_tok cosine/norm!"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import kernels as K
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from bench import (
    StepContext,
    Sub1xConfig,
    Sub1xTransformer,
    TinyStoriesLoader,
    build_master_and_optimizer,
    sync_grads_and_step,
)


def bench(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def cos_nr(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    af, bf = a.float().flatten(), b.float().flatten()
    na, nb = af.norm(), bf.norm()
    if na == 0 or nb == 0:
        return 0.0, 0.0
    return float((af * bf).sum() / (na * nb)), float(na / nb)


@triton.jit
def _csc_fp32_kernel(
    x_ptr, dy_ptr, h_ptr, w1_ptr, w2t_ptr, col_mask_ptr,
    dx_ptr, dw1_ptr, dw2t_ptr,
    S, F, D, BLOCK_D: tl.constexpr, n_words,
    stride_xm, stride_dym, stride_hm,
    stride_w1f, stride_w2tf, stride_dxm,
    stride_dw1f, stride_dw2tf,
    BLOCK_W: tl.constexpr,
    FP32_DX: tl.constexpr,
):
    c = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    w_start = pid_s * BLOCK_W
    w_end = tl.minimum(w_start + BLOCK_W, n_words)
    mask_base = col_mask_ptr + c * n_words

    w1_c = tl.zeros((BLOCK_D,), dtype=tl.float32)
    w2_c = tl.zeros((BLOCK_D,), dtype=tl.float32)
    dw1_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    dw2_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    loaded = 0

    for wid in range(w_start, w_end):
        bits = tl.load(mask_base + wid).to(tl.int32)
        while bits != 0:
            if loaded == 0:
                w1_c = tl.load(w1_ptr + c * stride_w1f + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                w2_c = tl.load(w2t_ptr + c * stride_w2tf + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                loaded = 1
            bit_idx = tl.extra.cuda.libdevice.ffs(bits) - 1
            t = wid * 32 + bit_idx
            h_tc = tl.load(h_ptr + t * stride_hm + c).to(tl.float32)
            dy_t = tl.load(dy_ptr + t * stride_dym + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            x_t = tl.load(x_ptr + t * stride_xm + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            dh_tc = tl.sum(dy_t * w2_c, axis=0)
            dz_tc = 2.0 * tl.sqrt(h_tc) * dh_tc
            dw2_acc += h_tc * dy_t
            dw1_acc += dz_tc * x_t
            dx_v = dz_tc * w1_c
            tl.atomic_add(dx_ptr + t * stride_dxm + offs_d, dx_v if FP32_DX else dx_v.to(tl.bfloat16), mask=mask_d, sem="relaxed")
            bits = bits & (bits - 1)

    if loaded != 0:
        tl.atomic_add(dw1_ptr + c * stride_dw1f + offs_d, dw1_acc if FP32_DX else dw1_acc.to(tl.bfloat16), mask=mask_d, sem="relaxed")
        tl.atomic_add(dw2t_ptr + c * stride_dw2tf + offs_d, dw2_acc if FP32_DX else dw2_acc.to(tl.bfloat16), mask=mask_d, sem="relaxed")


@triton.jit
def _csr_fp32_kernel(
    x_ptr, dy_ptr, h_ptr, w1_ptr, w2t_ptr, rmask_ptr,
    dx_ptr, dw1_ptr, dw2t_ptr,
    S, F, D, BLOCK_D: tl.constexpr, n_words,
    stride_xm, stride_dym, stride_hm,
    stride_w1f, stride_w2tf, stride_dxm,
    stride_dw1f, stride_dw2tf,
):
    t = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    x_t = tl.load(x_ptr + t * stride_xm + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    dy_t = tl.load(dy_ptr + t * stride_dym + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    dx_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    rm_base = rmask_ptr + t * n_words
    for wid in range(n_words):
        bits = tl.load(rm_base + wid).to(tl.int32)
        while bits != 0:
            bit_idx = tl.extra.cuda.libdevice.ffs(bits) - 1
            c = wid * 32 + bit_idx
            h_tc = tl.load(h_ptr + t * stride_hm + c).to(tl.float32)
            w2_c = tl.load(w2t_ptr + c * stride_w2tf + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            w1_c = tl.load(w1_ptr + c * stride_w1f + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            dh_tc = tl.sum(dy_t * w2_c, axis=0)
            dz_tc = 2.0 * tl.sqrt(h_tc) * dh_tc
            dx_acc += dz_tc * w1_c
            tl.atomic_add(dw1_ptr + c * stride_dw1f + offs_d, dz_tc * x_t, mask=mask_d, sem="relaxed")
            tl.atomic_add(dw2t_ptr + c * stride_dw2tf + offs_d, h_tc * dy_t, mask=mask_d, sem="relaxed")
            bits = bits & (bits - 1)
    tl.store(dx_ptr + t * stride_dxm + offs_d, dx_acc.to(tl.bfloat16), mask=mask_d)


def main():
    dev = torch.device("cuda")
    loader = TinyStoriesLoader(seq_len=512, seed=1337)
    cfg = Sub1xConfig(d_model=512, n_layers=8, n_heads=8, ff_dim=1536, seq_len=512, act="relu2", precision="mxfp8_all")
    m = Sub1xTransformer(cfg).to(dev, dtype=torch.bfloat16)
    opt, pairs = build_master_and_optimizer(m, lr=1.5e-3)
    sc = StepContext(dev, seed=0)
    sc.loss_scale = 1.0
    for s in range(1, 501):
        x, y = loader.next_batch(32, dev)
        sc.reset_step(s, exact_mode=False)
        m.forward_train(x, y, sc).backward()
        sync_grads_and_step(opt, pairs, 1.5e-3)

    x, y = loader.next_batch(32, dev)
    S, D, Fdim = 32 * 512, 512, 1536
    m.zero_grad(set_to_none=True)
    cur = m.tok_emb(x).to(torch.bfloat16)
    saved = {}
    for li, blk in enumerate(m.blocks):
        cur = blk.forward_exact(cur, m.rope_cos, m.rope_sin) if li not in (4, 7) else cur
        if li in (4, 7):
            # Capture MLP inputs/outputs
            hn1 = blk.norm1(cur)
            qkv = F.linear(hn1, blk.wqkv)
            q, k, v = qkv.split(D, dim=-1)
            q = blk.q_norm(q.view(32, 512, 8, 64).transpose(1, 2))
            k = blk.k_norm(k.view(32, 512, 8, 64).transpose(1, 2))
            v = v.view(32, 512, 8, 64).transpose(1, 2)
            from methods import apply_rope
            q = apply_rope(q, m.rope_cos, m.rope_sin); k = apply_rope(k, m.rope_cos, m.rope_sin)
            ao = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous().view(32, 512, D)
            cur = cur + F.linear(ao, blk.wo)
            hn2 = blk.norm2(cur); z = F.linear(hn2, blk.w1); h = F.relu(z).square()
            mo = F.linear(h, blk.w2); mo.retain_grad()
            cur = cur + mo
            saved[li] = (hn2.detach().reshape(S, D), z.detach().reshape(S, Fdim), h.detach().reshape(S, Fdim), mo, blk.w1.detach(), blk.w2.detach())
    logits = F.linear(m.final_norm(cur).reshape(S, D), m.tok_emb.weight.to(torch.bfloat16))
    F.cross_entropy(logits.float(), y.reshape(-1)).backward()

    for li in (4, 7):
        xm, zm, hm, mo, w1, w2 = saved[li]
        dm = mo.grad.reshape(S, D).contiguous()
        # Exact FP32 reference!
        dh_ref = dm.float() @ w2.float()
        dz_ref = 2.0 * torch.relu(zm.float()) * dh_ref
        dx_ref = dz_ref @ w1.float()
        dw1_ref = dz_ref.t() @ xm.float()
        dw2_ref = dm.float().t() @ hm.float()
        print(f"\n=== Layer {li} Real Gradients (step=500, exact FP32 ref) ===")
        for alpha in (0.00, 0.01, 0.02, 0.05, 0.10):
            h_rm, rm, nnz_t = K.relu2_fwd_rowmask(zm, alpha_tok=alpha)
            nnz_p = float(nnz_t.item()) / float(S * Fdim) * 100.0
            cm = K.transpose_bitmask_row_to_col(rm)
            # BF16 CSC
            dx_b, dw1_b, dw2_b = K.exact_relu2_csc_mlp_bwd(xm, dm, h_rm, w1, w2, cm, block_w=8)
            # FP32 CSC
            w2t = w2.t().contiguous()
            dx_f = torch.zeros((S, D), device=dev, dtype=torch.float32)
            dw1_f = torch.zeros((Fdim, D), device=dev, dtype=torch.float32)
            dw2t_f = torch.zeros((Fdim, D), device=dev, dtype=torch.float32)
            _csc_fp32_kernel[(Fdim, (S // 32) // 8)](
                xm, dm, h_rm, w1, w2t, cm, dx_f, dw1_f, dw2t_f, S, Fdim, D, BLOCK_D=512, n_words=S // 32,
                stride_xm=D, stride_dym=D, stride_hm=Fdim, stride_w1f=D, stride_w2tf=D,
                stride_dxm=D, stride_dw1f=D, stride_dw2tf=D, BLOCK_W=8, FP32_DX=True, num_warps=1,
            )
            dw2_f = dw2t_f.t()
            tb = bench(lambda: K.exact_relu2_csc_mlp_bwd(xm, dm, h_rm, w1, w2, cm, block_w=8), 3, 15)
            def run_fp32():
                d_x = torch.zeros((S, D), device=dev, dtype=torch.float32)
                d_1 = torch.zeros((Fdim, D), device=dev, dtype=torch.float32)
                d_2 = torch.zeros((Fdim, D), device=dev, dtype=torch.float32)
                _csc_fp32_kernel[(Fdim, (S // 32) // 8)](
                    xm, dm, h_rm, w1, w2t, cm, d_x, d_1, d_2, S, Fdim, D, BLOCK_D=512, n_words=S // 32,
                    stride_xm=D, stride_dym=D, stride_hm=Fdim, stride_w1f=D, stride_w2tf=D,
                    stride_dxm=D, stride_dw1f=D, stride_dw2tf=D, BLOCK_W=8, FP32_DX=True, num_warps=1,
                )
                return d_x.to(torch.bfloat16), d_1.to(torch.bfloat16), d_2.t().to(torch.bfloat16)
            tf = bench(run_fp32, 3, 15)
            c_xb = cos_nr(dx_b, dx_ref); c_1b = cos_nr(dw1_b, dw1_ref); c_2b = cos_nr(dw2_b, dw2_ref)
            c_xf = cos_nr(dx_f, dx_ref); c_1f = cos_nr(dw1_f, dw1_ref); c_2f = cos_nr(dw2_f, dw2_ref)
            print(f"  a={alpha:.2f} nnz={nnz_p:5.2f}% | BF16 ({tb:.3f}ms): dX={c_xb[0]:.4f}({c_xb[1]:.3f}) dW1={c_1b[0]:.4f}({c_1b[1]:.3f}) dW2={c_2b[0]:.4f}({c_2b[1]:.3f})")
            print(f"                   | FP32 ({tf:.3f}ms): dX={c_xf[0]:.4f}({c_xf[1]:.3f}) dW1={c_1f[0]:.4f}({c_1f[1]:.3f}) dW2={c_2f[0]:.4f}({c_2f[1]:.3f})")
            if alpha in (0.05, 0.10):
                # Also time CSR BF16 vs CSR FP32
                tb_r = bench(lambda: K.exact_relu2_csr_mlp_bwd(xm, dm, h_rm, w1, w2, rm), 3, 15)
                def run_csr_f():
                    d_x = torch.empty_like(xm)
                    d_1 = torch.zeros((Fdim, D), device=dev, dtype=torch.float32)
                    d_2 = torch.zeros((Fdim, D), device=dev, dtype=torch.float32)
                    _csr_fp32_kernel[(S,)](
                        xm, dm, h_rm, w1, w2t, rm, d_x, d_1, d_2, S, Fdim, D, BLOCK_D=512, n_words=Fdim // 32,
                        stride_xm=D, stride_dym=D, stride_hm=Fdim, stride_w1f=D, stride_w2tf=D,
                        stride_dxm=D, stride_dw1f=D, stride_dw2tf=D, num_warps=2,
                    )
                    return d_x, d_1.to(torch.bfloat16), d_2.t().to(torch.bfloat16)
                tf_r = bench(run_csr_f, 3, 15)
                print(f"                   | CSR: BF16={tb_r:.3f}ms vs FP32={tf_r:.3f}ms")


if __name__ == "__main__":
    main()
