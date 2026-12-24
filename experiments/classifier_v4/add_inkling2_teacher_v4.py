"""Extract real 26.4B `thinkingmachines/Inkling-2-Mini-Base` frontier looped-MoE logits for CompressNet-v4.1.

Reads the cached Wave-1 + Wave-2 `distill_v4_bundle.pt` (zero HF dataset re-download!), selects
ALL held-out val GT docs (`2,877`) + a stratified train subset (`--n-train`, default `9,000`) from
`gt_indices`, runs `Inkling2LoopForCausalLM` (`26.4B` total / `5.4B` active, 48 effective layers)
in BF16 on Blackwell with exact `logit_softcap`, and extracts:
  - 7 CompressNet anatomy metrics (`nll`, `ic_drop`, `ent_mean`, `ent_std`, `dec_frac`, `exe_frac`, `mass16`)
  - Dense 128-patch local `(nll, ent)` curves resampled directly onto `v4`'s byte-patch grid
  - Exact overlap correlation matrix (`Inkling-2-Mini-Base 26.4B` <-> `Qwen3-4B-Base` <-> `CompressNet-v3`)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

INKLING_MODEL = "thinkingmachines/Inkling-2-Mini-Base"
INKLING_REV = "b733a3f3232b24bf3f8015d80ca16705d972d40a"
MAX_BYTES = 4096
PATCH_BYTES = 32
N_PATCHES = MAX_BYTES // PATCH_BYTES  # 128


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract Inkling-2-Mini-Base (26.4B) logits on cached v4 bundle")
    ap.add_argument("--bundle", type=Path, default=Path("/content/osai_clf_v4/dataset/distill_v4_bundle.pt"))
    ap.add_argument("--out", type=Path, default=Path("/content/osai_clf_v4/dataset/inkling2_gt_v4.pt"))
    ap.add_argument("--n-train", type=int, default=9000, help="Stratified train GT docs to score (plus ALL val GT)")
    ap.add_argument("--llm-bs", type=int, default=20, help="Batch size on 98GB Blackwell")
    ap.add_argument("--max-tok", type=int, default=1024, help="Max Inkling-2 tokens per doc")
    ap.add_argument("--experts-impl", type=str, default="grouped_mm", help="grouped_mm | eager | batched_mm")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    device = "cuda"
    t0 = time.perf_counter()

    print(f"Loading cached bundle {args.bundle} ...", flush=True)
    d = torch.load(args.bundle, weights_only=False)
    raw_bytes: torch.Tensor = d["raw_bytes"]
    valid_bytes: torch.Tensor = d["valid_bytes"]
    is_val: torch.Tensor = d["is_val"]
    domains: list[str] = d["domains"]
    gt_indices: torch.Tensor = d["gt_indices"]
    gt_valid: torch.Tensor = d["gt_valid"]
    q3_raw_all: torch.Tensor = d["gt_targets_raw"]
    v3_pr_all: torch.Tensor = d["v3_pred_raw"]

    # Select ALL valid held-out val GT positions + stratified train GT positions from `gt_indices`
    gt_valid_np = gt_valid.numpy()
    gt_is_val = is_val[gt_indices].numpy() & gt_valid_np
    gt_is_tr = (~is_val[gt_indices].numpy()) & gt_valid_np

    val_pos = np.where(gt_is_val)[0].tolist()
    tr_by_dom: dict[str, list[int]] = {}
    for pos in np.where(gt_is_tr)[0].tolist():
        g_idx = int(gt_indices[pos].item())
        tr_by_dom.setdefault(domains[g_idx], []).append(pos)

    dom_weights = {"code": 0.27, "science": 0.27, "web": 0.24, "math": 0.11, "slop": 0.11}
    tr_pos: list[int] = []
    for dom, w in dom_weights.items():
        pool = tr_by_dom.get(dom, [])
        take = min(len(pool), int(args.n_train * w))
        tr_pos.extend(pool[:take])

    selected_gt_pos = sorted(set(val_pos + tr_pos))
    n_sel = len(selected_gt_pos)
    print(
        f"Selected {n_sel:,} stratified Wave-2 docs from cached bundle "
        f"(train={len(tr_pos):,}, held-out val={len(val_pos):,})",
        flush=True,
    )

    # Decode exact UTF-8 text from cached uint8 tensors (zero HF re-download!)
    sel_global_idx = [int(gt_indices[p].item()) for p in selected_gt_pos]
    sel_texts: list[str] = []
    sel_vbytes = np.zeros((n_sel,), dtype=np.int32)
    for k, gi in enumerate(sel_global_idx):
        vb = int(valid_bytes[gi].item())
        sel_vbytes[k] = vb
        sel_texts.append(raw_bytes[gi, :vb].numpy().tobytes().decode("utf-8", errors="ignore"))

    print(
        f"Loading {INKLING_MODEL}@{INKLING_REV[:10]} (26.4B / 5.4B active looped MoE, experts={args.experts_impl})...",
        flush=True,
    )
    t_load = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(INKLING_MODEL, revision=INKLING_REV, token=token)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    llm = Inkling2LoopForCausalLM.from_pretrained(
        INKLING_MODEL,
        revision=INKLING_REV,
        dtype=torch.bfloat16,
        device_map=device,
        experts_implementation=args.experts_impl,
        token=token,
    )
    llm.eval()
    print(
        f"Loaded Inkling-2-Mini-Base in {time.perf_counter() - t_load:.1f}s | "
        f"VRAM={torch.cuda.memory_allocated() / 1e9:.2f} GB",
        flush=True,
    )

    ink_y = np.zeros((n_sel, 7), dtype=np.float32)
    ink_pp = np.zeros((n_sel, N_PATCHES, 2), dtype=np.float16)
    ink_valid = np.zeros((n_sel,), dtype=np.bool_)

    # Sort by text length for tight batch padding & high Blackwell utilization
    order = np.argsort([len(t) for t in sel_texts]).tolist()
    t_score = time.perf_counter()
    done = 0

    for s0 in range(0, n_sel, args.llm_bs):
        batch_ord = order[s0 : s0 + args.llm_bs]
        batch_texts = [sel_texts[i] for i in batch_ord]

        enc = tok(
            batch_texts,
            truncation=True,
            max_length=args.max_tok,
            padding=True,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device, non_blocking=True)
        attn_mask = enc["attention_mask"].to(device, non_blocking=True)
        bs_cur, seq_t = input_ids.shape
        if seq_t < 24:
            done += bs_cur
            continue

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hidden = llm.model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                use_cache=False,
            ).last_hidden_state

            h_shift = hidden[:, :-1, :]
            t_shift = input_ids[:, 1:]
            m_shift = attn_mask[:, 1:]
            t_len = h_shift.shape[1]

            nll_tok = torch.zeros((bs_cur, t_len), dtype=torch.float32, device=device)
            ent_tok = torch.zeros((bs_cur, t_len), dtype=torch.float32, device=device)
            m16_tok = torch.zeros((bs_cur, t_len), dtype=torch.float32, device=device)

            # Chunked lm_head + exact Inkling-2 logit_softcap (30.0) over 200K vocab -> <4 GB peak!
            slice_t = 64
            for c0 in range(0, t_len, slice_t):
                c1 = min(t_len, c0 + slice_t)
                logits = llm.logit_softcap(llm.lm_head(h_shift[:, c0:c1, :]).float())
                lse = torch.logsumexp(logits, dim=-1)
                tgt_l = logits.gather(-1, t_shift[:, c0:c1].unsqueeze(-1)).squeeze(-1)
                nll_tok[:, c0:c1] = (lse - tgt_l).clamp(0.0, 15.0)
                top_v, _ = torch.topk(logits, k=16, dim=-1)
                tlp = (top_v - lse.unsqueeze(-1)).clamp(max=0.0)
                probs = torch.exp(tlp)
                m16 = probs.sum(dim=-1).clamp(0.0, 1.0)
                ent16 = -(probs * tlp).sum(dim=-1)
                rem = (1.0 - m16).clamp(min=0.0)
                ent_tok[:, c0:c1] = ent16 + rem * (-tlp[:, :, -1] + 1.0)
                m16_tok[:, c0:c1] = m16

        nll_cpu = nll_tok.cpu()
        ent_cpu = ent_tok.cpu()
        m16_cpu = m16_tok.cpu()
        m_cpu = m_shift.cpu()

        for bi, local_i in enumerate(batch_ord):
            vl = int(m_cpu[bi].sum().item())
            if vl < 20:
                continue
            nl = nll_cpu[bi, :vl]
            en = ent_cpu[bi, :vl]
            m16 = m16_cpu[bi, :vl]
            q = max(4, vl // 4)
            ink_y[local_i] = [
                float(nl.mean().item()),
                float(nl[:q].mean().item() - nl[vl - q :].mean().item()),
                float(en.mean().item()),
                float(en.std().item()),
                float((en > 1.5).float().mean().item()),
                float((en < 0.3).float().mean().item()),
                float(m16.mean().item()),
            ]
            ink_valid[local_i] = True

            dp = int(np.clip((int(sel_vbytes[local_i]) + PATCH_BYTES - 1) // PATCH_BYTES, 4, N_PATCHES))
            curve = torch.stack([nl, en], dim=0).unsqueeze(0)
            res = F.interpolate(curve, size=dp, mode="linear", align_corners=False).squeeze(0).transpose(0, 1)
            ink_pp[local_i, :dp] = res.to(torch.float16).numpy()

        done += bs_cur
        if done >= n_sel or (done // args.llm_bs) % 25 == 0:
            dt = time.perf_counter() - t_score
            print(
                f"  [Inkling-2-Mini-Base 26.4B] {done:6,d}/{n_sel:,d} docs "
                f"({done / max(0.1, dt):5.2f} docs/s | {dt / 60:.1f}m)",
                flush=True,
            )

    # Compute honest train-only teacher agreement correlations (Inkling-2 26.4B <-> Qwen3-4B <-> v3)
    sel_gt_pos_arr = np.asarray(selected_gt_pos, dtype=np.int64)
    sel_global_arr = np.asarray(sel_global_idx, dtype=np.int64)
    tr_ov = (~is_val[sel_global_arr].numpy()) & ink_valid
    q3_sub = q3_raw_all[sel_gt_pos_arr].numpy()
    v3_sub = v3_pr_all[sel_global_arr].numpy()
    corr_q3: dict[str, float] = {}
    corr_v3: dict[str, float] = {}
    for k in range(7):
        corr_q3[f"t{k}_r"] = round(float(np.corrcoef(ink_y[tr_ov, k], q3_sub[tr_ov, k])[0, 1]), 4)
        corr_v3[f"t{k}_r"] = round(float(np.corrcoef(ink_y[tr_ov, k], v3_sub[tr_ov, k])[0, 1]), 4)

    meta = {
        "teacher_model": INKLING_MODEL,
        "teacher_revision": INKLING_REV,
        "n_selected": n_sel,
        "n_valid": int(ink_valid.sum()),
        "n_train_valid": int(tr_ov.sum()),
        "n_val_valid": int((is_val[sel_global_arr].numpy() & ink_valid).sum()),
        "corr_inkling2_vs_qwen3": corr_q3,
        "corr_inkling2_vs_v3": corr_v3,
        "extract_minutes": round((time.perf_counter() - t0) / 60.0, 2),
    }

    payload = {
        "gt_pos": torch.from_numpy(sel_gt_pos_arr),       # index into bundle["gt_indices"]
        "global_indices": torch.from_numpy(sel_global_arr),  # index into bundle["raw_bytes"]
        "targets_raw": torch.from_numpy(ink_y),           # [n_sel, 7] fp32
        "patch_raw": torch.from_numpy(ink_pp),            # [n_sel, 128, 2] fp16
        "valid": torch.from_numpy(ink_valid),             # [n_sel] bool
        "meta": meta,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(args.out)
    meta_path = args.out.with_name("inkling2_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSAVED {args.out} ({args.out.stat().st_size / 1e6:.1f} MB) in {meta['extract_minutes']:.2f}m", flush=True)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
