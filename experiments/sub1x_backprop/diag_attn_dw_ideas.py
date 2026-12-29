# ruff: noqa: B023, E701, E702, E741
"""Test Blackwell sm_120a FP4 / 2:4 capabilities + real step=800 cosine & 200-step loss of attention-dW approximations!"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import kernels as K
import torch
import torch.nn.functional as F
from bench import (
    Sub1xConfig,
    Sub1xTransformer,
    TinyStoriesLoader,
    build_master_and_optimizer,
    sync_grads_and_step,
    wsd_lr,
)


def check_sm120_caps():
    print("=== Blackwell sm_120a / PyTorch 2.11 Capabilities ===")
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} sm_{props.major}{props.minor} SMs={props.multi_processor_count} mem={props.total_memory/1e9:.2f}GB")
    for attr in ("float4_e2m1fn_x2", "float8_e4m3fn", "float8_e8m0fnu"):
        print(f"  torch.{attr}: {hasattr(torch, attr)}")
    print(f"  _scaled_mm: {hasattr(torch, '_scaled_mm')} | _scaled_mm_v2: {hasattr(torch.nn.functional, 'scaled_mm')}")
    print(f"  to_sparse_semi_structured: {hasattr(torch.sparse, 'to_sparse_semi_structured')}")
    try:
        from torch.sparse import to_sparse_semi_structured
        a = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
        # Apply 2:4 mask to a
        a4 = a.view(1024, 256, 4)
        _, idx = a4.abs().topk(2, dim=-1)
        m4 = torch.zeros_like(a4)
        m4.scatter_(-1, idx, 1.0)
        as24 = to_sparse_semi_structured((a4 * m4).view(1024, 1024))
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        for _ in range(5):
            _ = a @ b
            _ = torch.mm(as24, b)
        torch.cuda.synchronize()
        # Time BF16 2:4 on bigger LLM matrix (16384x1536 @ 1536x512)
        x = torch.randn(16384, 512, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(512, 1536, device="cuda", dtype=torch.bfloat16)
        w4 = w.view(512, 384, 4)
        _, wi = w4.abs().topk(2, dim=-1)
        wm = torch.zeros_like(w4).scatter_(-1, wi, 1.0)
        ws = to_sparse_semi_structured((w4 * wm).view(512, 1536))
        ev0.record()
        for _ in range(20):
            _ = x @ w
        ev1.record(); ev1.synchronize()
        t_dense = ev0.elapsed_time(ev1) / 20
        ev0.record()
        for _ in range(20):
            _ = torch.mm(x, ws)
        ev1.record(); ev1.synchronize()
        t_24 = ev0.elapsed_time(ev1) / 20
        print(f"  2:4 BF16 (16384x512 @ 512x1536): dense={t_dense:.3f}ms vs 2:4={t_24:.3f}ms (speedup={t_dense/t_24:.2f}x)")
    except Exception as e:
        print(f"  2:4 BF16 check failed: {e}")

    # Test FP8 _scaled_mm vs FP4 _scaled_mm!
    if hasattr(torch, "float4_e2m1fn_x2"):
        try:
            a = torch.zeros((16384, 256), device="cuda", dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
            b = torch.zeros((1536, 256), device="cuda", dtype=torch.uint8).view(torch.float4_e2m1fn_x2).t()
            sa = torch.full((16384 * 32,), 127, device="cuda", dtype=torch.uint8).view(torch.float8_e4m3fn)
            sb = torch.full((1536 * 32,), 127, device="cuda", dtype=torch.uint8).view(torch.float8_e4m3fn)
            out = torch._scaled_mm(a, b, sa, sb, out_dtype=torch.bfloat16)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            for _ in range(5):
                _ = torch._scaled_mm(a, b, sa, sb, out_dtype=torch.bfloat16)
            torch.cuda.synchronize()
            ev0.record()
            for _ in range(20):
                _ = torch._scaled_mm(a, b, sa, sb, out_dtype=torch.bfloat16)
            ev1.record(); ev1.synchronize()
            print(f"  NVFP4 _scaled_mm (16384x512 @ 512x1536): {ev0.elapsed_time(ev1)/20:.3f}ms!! out={out.shape}")
        except Exception as e:
            print(f"  NVFP4 _scaled_mm check failed: {e}")
    # Also test NVFP4 scale packing format via existing K.nvfp4_mm!
    try:
        x = torch.randn(16384, 512, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(1536, 512, device="cuda", dtype=torch.bfloat16)
        xq, xs, gx = K.quant_nvfp4_row(x, use_sr=False, seed=0)
        wq, ws, gw = K.quant_nvfp4_row(w, use_sr=False, seed=0)
        for _ in range(5):
            _ = K.nvfp4_mm(xq, xs, wq, ws, out_dtype=torch.bfloat16, gscale_a=gx, gscale_b=gw)
        torch.cuda.synchronize()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(20):
            _ = K.nvfp4_mm(xq, xs, wq, ws, out_dtype=torch.bfloat16, gscale_a=gx, gscale_b=gw)
        ev1.record(); ev1.synchronize()
        t_nv_mm = ev0.elapsed_time(ev1) / 20
        ev0.record()
        for _ in range(20):
            _ = x @ w.t()
        ev1.record(); ev1.synchronize()
        t_bf = ev0.elapsed_time(ev1) / 20
        mx_x, mx_xs = K.quant_mxfp8_row(x)
        mx_w, mx_ws = K.quant_mxfp8_row(w)
        ev0.record()
        for _ in range(20):
            _ = K.mxfp8_mm(mx_x, mx_xs, mx_w, mx_ws, out_dtype=torch.bfloat16)
        ev1.record(); ev1.synchronize()
        t_mx_mm = ev0.elapsed_time(ev1) / 20
        print(f"  16384x512@512x1536 MM ONLY: BF16={t_bf:.3f}ms | MXFP8={t_mx_mm:.3f}ms | NVFP4={t_nv_mm:.3f}ms (vs MX8 {t_mx_mm/t_nv_mm:.2f}x!)")
        # Also time quant_nvfp4_row vs quant_mxfp8_row!
        ev0.record()
        for _ in range(20):
            _ = K.quant_mxfp8_row(x)
        ev1.record(); ev1.synchronize()
        t_mx_q = ev0.elapsed_time(ev1) / 20
        ev0.record()
        for _ in range(20):
            _ = K.quant_nvfp4_row(x, use_sr=False, seed=0)
        ev1.record(); ev1.synchronize()
        t_nv_q = ev0.elapsed_time(ev1) / 20
        print(f"  16384x512 quant_row ONLY: MXFP8={t_mx_q:.3f}ms | NVFP4={t_nv_q:.3f}ms")
        # Check raw _scaled_mm across all exact Transformer shapes (with warmup!)
        import inspect
        print(f"  F.scaled_mm sig: {inspect.signature(torch.nn.functional.scaled_mm)}")
        print("  --- GEMM-only (ms) across Transformer shapes ---")
        for lbl, M, Kdim, N in [
            ("D512_qkv_dx", 16384, 1536, 512),
            ("D512_qkv_dw", 1536, 16384, 512),
            ("D512_wo_dx",  16384, 512, 512),
            ("D512_mlp_dx", 16384, 512, 1536),
            ("D512_lm_dx",  16384, 4096, 512),
            ("D512_lm_dw",  4096, 16384, 512),
            ("D768_qkv_dx", 8192, 2304, 768),
            ("D768_qkv_dw", 2304, 8192, 768),
            ("D768_mlp_dx", 8192, 768, 2304),
            ("D1024_qkv_dx", 4096, 3072, 1024),
            ("D1024_mlp_dx", 4096, 1024, 3072),
        ]:
            a = torch.randn(M, Kdim, device="cuda", dtype=torch.bfloat16)
            b = torch.randn(N, Kdim, device="cuda", dtype=torch.bfloat16)
            amx, asmx = K.quant_mxfp8_row(a)
            bmx, bsmx = K.quant_mxfp8_row(b)
            anv, asnv, _ = K.quant_nvfp4_row(a, use_sr=False, seed=0)
            bnv, bsnv, _ = K.quant_nvfp4_row(b, use_sr=False, seed=0)
            for _ in range(5):
                _ = a @ b.t()
                _ = torch._scaled_mm(amx, bmx.t(), scale_a=asmx, scale_b=bsmx, out_dtype=torch.bfloat16)
                _ = torch._scaled_mm(anv, bnv.t(), scale_a=asnv, scale_b=bsnv, out_dtype=torch.bfloat16)
            torch.cuda.synchronize()
            ev0.record()
            for _ in range(25): _ = a @ b.t()
            ev1.record(); ev1.synchronize(); tb = ev0.elapsed_time(ev1)/25
            ev0.record()
            for _ in range(25): _ = torch._scaled_mm(amx, bmx.t(), scale_a=asmx, scale_b=bsmx, out_dtype=torch.bfloat16)
            ev1.record(); ev1.synchronize(); tm = ev0.elapsed_time(ev1)/25
            ev0.record()
            for _ in range(25): _ = torch._scaled_mm(anv, bnv.t(), scale_a=asnv, scale_b=bsnv, out_dtype=torch.bfloat16)
            ev1.record(); ev1.synchronize(); tn = ev0.elapsed_time(ev1)/25
            print(f"    {lbl:14s}: BF16={tb:.3f} | MXFP8={tm:.3f} ({tb/tm:.2f}x) | NVFP4_raw={tn:.3f} ({tb/tn:.2f}x vs BF, {tm/tn:.2f}x vs MX8)")
    except Exception as e:
        print(f"  NVFP4 K.nvfp4_mm bench failed: {e}")


def cos_and_nr(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    af, bf = a.float(), b.float()
    c = float((af * bf).sum() / (af.norm() * bf.norm() + 1e-12))
    nr = float(bf.norm() / (af.norm() + 1e-12))
    return c, nr


def diag_attn_dw_cosine():
    print("\n=== Step=300 Real Cosine Similarity of Attention dW Approximations ===")
    dev = torch.device("cuda")
    torch.manual_seed(1337)
    loader = TinyStoriesLoader(seq_len=512, seed=1337)
    cfg = Sub1xConfig(d_model=512, n_layers=8, n_heads=8, ff_dim=1536, seq_len=512, act="relu2",
                      precision="bf16", use_fused_qkv_rope=False, use_zero_z_relu2=False)
    m = Sub1xTransformer(cfg).to(dev, dtype=torch.bfloat16)
    opt, pairs = build_master_and_optimizer(m, lr=1.5e-3)
    for s in range(300):
        x, y = loader.next_batch(32, dev)
        l = m.forward_exact(x, y); l.backward()
        sync_grads_and_step(opt, pairs, wsd_lr(s, 2000, 1.5e-3))

    # Capture real (x, dy) entering wqkv and wo + global CE gnorm at step 300!
    x, y = loader.next_batch(32, dev)
    # Forward hooks on norm1 (input to wqkv) and wo via manual pass
    with torch.enable_grad():
        cur = m.tok_emb(x).to(torch.bfloat16)
        feats = []
        for li, blk in enumerate(m.blocks):
            hn1 = blk.norm1(cur)
            B, T, D = hn1.shape
            qkv = F.linear(hn1, blk.wqkv)
            qkv.retain_grad()
            q, k, v = qkv.split(D, dim=-1)
            q = q.view(B, T, blk.n_heads, blk.head_dim).transpose(1, 2)
            k = k.view(B, T, blk.n_heads, blk.head_dim).transpose(1, 2)
            v = v.view(B, T, blk.n_heads, blk.head_dim).transpose(1, 2)
            q = blk.q_norm(q); k = blk.k_norm(k)
            from methods import apply_rope
            q = apply_rope(q, m.rope_cos, m.rope_sin)
            k = apply_rope(k, m.rope_cos, m.rope_sin)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            out_2d = out.transpose(1, 2).contiguous().view(B * T, D)
            out_2d.retain_grad()
            ao = F.linear(out_2d, blk.wo).view(B, T, D)
            ao.retain_grad()
            cur = cur + ao
            hn2 = blk.norm2(cur)
            h = F.relu(F.linear(hn2, blk.w1)).square()
            cur = cur + F.linear(h, blk.w2)
            feats.append((li, hn1.reshape(B * T, D), qkv, out_2d, ao))
        logits = F.linear(m.final_norm(cur).reshape(-1, 512), m.tok_emb.weight)
        _, _, gnorm = K.fused_ce_with_gradnorm(logits.detach(), y.reshape(-1))
        loss = F.cross_entropy(logits.float(), y.reshape(-1))
        loss.backward()

    # Wait: capture dy_wo = ao.grad
    S = 16384
    g_top50 = torch.topk(gnorm, S // 2, sorted=False).indices
    g_top33 = torch.topk(gnorm, S // 3, sorted=False).indices
    g_top25 = torch.topk(gnorm, S // 4, sorted=False).indices
    modes = ["str50", "str33", "g_top50", "g_top33", "g_top25", "loc_top50", "loc_top33", "loc_top25", "loc_top25_str25", "rank128", "rank64"]
    agg = {md: {"wqkv_c": [], "wqkv_nr": [], "wo_c": [], "wo_nr": []} for md in modes}
    with torch.no_grad():
        for li, hn1, qkv, out_2d, ao in feats:
            dqkv = qkv.grad.reshape(S, -1)
            dy_wo = ao.grad.reshape(S, -1)
            dw_qkv_ex = dqkv.t() @ hn1
            dw_wo_ex = dy_wo.t() @ out_2d
            ln_qkv = dqkv.float().square().sum(dim=1)
            ln_wo = dy_wo.float().square().sum(dim=1)
            # Energy fraction captured by top-50% tokens!
            e50 = float(torch.topk(ln_wo, S // 2).values.sum() / ln_wo.sum())
            if li in (0, 3, 7):
                print(f"  L{li} ||dy_wo||^2 top-50% energy = {e50*100:.1f}% | ||dy_wo||^2 top-25% = {float(torch.topk(ln_wo, S//4).values.sum()/ln_wo.sum())*100:.1f}%")

            def eval_sub(md, dw_q, dw_o):
                c1, n1 = cos_and_nr(dw_qkv_ex, dw_q)
                c2, n2 = cos_and_nr(dw_wo_ex, dw_o)
                agg[md]["wqkv_c"].append(c1); agg[md]["wqkv_nr"].append(n1)
                agg[md]["wo_c"].append(c2); agg[md]["wo_nr"].append(n2)

            for p_name, step_s in [("str50", 2), ("str33", 3)]:
                eval_sub(p_name, (dqkv[::step_s].t() @ hn1[::step_s]) * step_s, (dy_wo[::step_s].t() @ out_2d[::step_s]) * step_s)
            for p_name, idx in [("g_top50", g_top50), ("g_top33", g_top33), ("g_top25", g_top25)]:
                eval_sub(p_name, dqkv[idx].t() @ hn1[idx], dy_wo[idx].t() @ out_2d[idx])
            for p_name, k in [("loc_top50", S // 2), ("loc_top33", S // 3), ("loc_top25", S // 4)]:
                iq = torch.topk(ln_qkv, k, sorted=False).indices
                io = torch.topk(ln_wo, k, sorted=False).indices
                eval_sub(p_name, dqkv[iq].t() @ hn1[iq], dy_wo[io].t() @ out_2d[io])
            # Hybrid unbiased HT-style: top-25% (exact w=1) + uniform 25% of remaining (w=3)
            iq_all = torch.topk(ln_qkv, S, sorted=True).indices
            io_all = torch.topk(ln_wo, S, sorted=True).indices
            k1, k2 = S // 4, S // 4
            iq_t, iq_r = iq_all[:k1], iq_all[k1:][::3][:k2]
            io_t, io_r = io_all[:k1], io_all[k1:][::3][:k2]
            eval_sub("loc_top25_str25",
                     dqkv[iq_t].t() @ hn1[iq_t] + 3.0 * (dqkv[iq_r].t() @ hn1[iq_r]),
                     dy_wo[io_t].t() @ out_2d[io_t] + 3.0 * (dy_wo[io_r].t() @ out_2d[io_r]))
            # Subspace/Gaussian rank-r dW only (100% exact dX!)
            for r_name, r in [("rank128", 128), ("rank64", 64)]:
                P = torch.randn(512, r, device=dev, dtype=torch.bfloat16) * (1.0 / math.sqrt(r))
                eval_sub(r_name, (dqkv.t() @ (hn1 @ P)) @ P.t(), (dy_wo.t() @ (out_2d @ P)) @ P.t())

    for md in modes:
        a = agg[md]
        print(f"  [{md:16s}] wqkv cos={sum(a['wqkv_c'])/8:.4f} (nr={sum(a['wqkv_nr'])/8:.3f}) | wo cos={sum(a['wo_c'])/8:.4f} (nr={sum(a['wo_nr'])/8:.3f})")

    # Also test NVFP4 accuracy & F.scaled_mm 2-level epilogue speed on REAL step=300 dqkv & dy_wo!
    print("\n=== NVFP4 Real step=300 Cosine & F.scaled_mm 2-level Check ===")
    print("  _ScalingType:", [x for x in dir(torch.nn.functional._ScalingType) if not x.startswith('_')])
    print("  _SwizzleType:", [x for x in dir(torch.nn.functional._SwizzleType) if not x.startswith('_')])
    _, hn1, qkv, out_2d, ao = feats[4]
    dqkv = qkv.grad.reshape(S, -1).contiguous()
    dw_ref = dqkv.t() @ hn1
    dx_ref = dqkv @ m.blocks[4].wqkv
    for label, use_sr in [("NVFP4_det", False), ("NVFP4_sr", True)]:
        aq, as_, ag = K.quant_nvfp4_trans(dqkv, use_sr=use_sr, seed=7)
        bq, bs_, bg = K.quant_nvfp4_trans(hn1, use_sr=False, seed=0)
        dw = K.nvfp4_mm(aq, as_, bq, bs_, torch.bfloat16, ag, bg)
        c_dw, nr_dw = cos_and_nr(dw_ref, dw)
        dq, ds_, dg = K.quant_nvfp4_row(dqkv, use_sr=use_sr, seed=9)
        wq, ws_, wg = K.quant_nvfp4_trans(m.blocks[4].wqkv, use_sr=False, seed=0)
        dx = K.nvfp4_mm(dq, ds_, wq, ws_, torch.bfloat16, dg, wg)
        c_dx, nr_dx = cos_and_nr(dx_ref, dx)
        print(f"  [{label:12s}] dqkv amax={dqkv.abs().max().item():.4e} | dX cos={c_dx:.5f} (nr={nr_dx:.4f}) | dW cos={c_dw:.5f} (nr={nr_dw:.4f})")
    # Compare MXFP8 too!
    amx, asmx = K.quant_mxfp8_trans(dqkv); bmx, bsmx = K.quant_mxfp8_trans(hn1)
    c_dw, nr_dw = cos_and_nr(dw_ref, K.mxfp8_mm(amx, asmx, bmx, bsmx))
    dmx, dsmx = K.quant_mxfp8_row(dqkv); wmx, wsmx = K.quant_mxfp8_trans(m.blocks[4].wqkv)
    c_dx, nr_dx = cos_and_nr(dx_ref, K.mxfp8_mm(dmx, dsmx, wmx, wsmx))
    print(f"  [{'MXFP8':12s}] dX cos={c_dx:.5f} (nr={nr_dx:.4f}) | dW cos={c_dw:.5f} (nr={nr_dw:.4f})")
    # Test F.scaled_mm with 2-level [block_s, gscale]!
    try:
        ST = torch.nn.functional._ScalingType
        SW = torch.nn.functional._SwizzleType
        aq, as_, ag = K.quant_nvfp4_row(dqkv, use_sr=False, seed=0)
        wq, ws_, wg = K.quant_nvfp4_trans(m.blocks[4].wqkv, use_sr=False, seed=0)
        out2 = torch.nn.functional.scaled_mm(
            aq, wq.t(),
            scale_a=[as_, ag.view(1)], scale_recipe_a=[ST.BlockWise1x16, ST.TensorWise],
            scale_b=[ws_, wg.view(1)], scale_recipe_b=[ST.BlockWise1x16, ST.TensorWise],
            swizzle_a=SW.SWIZZLE_32_4_4, swizzle_b=SW.SWIZZLE_32_4_4,
            output_dtype=torch.bfloat16,
        )
        c2, nr2 = cos_and_nr(dx_ref, out2)
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(5):
            _ = torch.nn.functional.scaled_mm(
                aq, wq.t(),
                scale_a=[as_, ag.view(1)], scale_recipe_a=[ST.BlockWise1x16, ST.TensorWise],
                scale_b=[ws_, wg.view(1)], scale_recipe_b=[ST.BlockWise1x16, ST.TensorWise],
                swizzle_a=SW.SWIZZLE_32_4_4, swizzle_b=SW.SWIZZLE_32_4_4,
                output_dtype=torch.bfloat16,
            )
        torch.cuda.synchronize()
        ev0.record()
        for _ in range(30):
            _ = torch.nn.functional.scaled_mm(
                aq, wq.t(),
                scale_a=[as_, ag.view(1)], scale_recipe_a=[ST.BlockWise1x16, ST.TensorWise],
                scale_b=[ws_, wg.view(1)], scale_recipe_b=[ST.BlockWise1x16, ST.TensorWise],
                swizzle_a=SW.SWIZZLE_32_4_4, swizzle_b=SW.SWIZZLE_32_4_4,
                output_dtype=torch.bfloat16,
            )
        ev1.record(); ev1.synchronize()
        print(f"  [F.scaled_mm 2-level NVFP4] SUCCESS!! {ev0.elapsed_time(ev1)/30:.3f}ms!! cos={c2:.5f} nr={nr2:.4f}")
    except Exception as e:
        print(f"  [F.scaled_mm 2-level NVFP4] err: {e}")


if __name__ == "__main__":
    diag_attn_dw_cosine()
