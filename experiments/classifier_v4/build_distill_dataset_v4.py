"""Build the multi-teacher Wave-2 distillation + real Qwen3-4B-Base ground-truth dataset for CompressNet-v4.

Pipeline (runs directly on Blackwell RTX PRO 6000 in ~10-14 minutes):
  1. Streams ~240,000 stratified documents across ALL Wave-1 & Wave-2 domains:
       - Code    : OpenCoder (algorithmic, synth_snippet, synth_qa, fineweb-code), dolmino/stackexchange,
                   OSAILABS/model1-pretrain-code
       - Science : Nemotron-STEM-SFT, Nemotron-RQA, dolmino/pes2o (.json.gz),
                   OSAILABS/model1-pretrain-science, OSAILABS/model1-openai-math-primer-v1
       - Web     : smollm-corpus/cosmopedia-v2, fineweb-edu/sample/100BT,
                   OSAILABS/model1-pretrain-web, roneneldan/TinyStories (simple prose anchor)
       - Math    : OSAILABS/model1-pretrain-math
       - Anti-Slop Suite: mined low-edu/boilerplate web & code + realistic synthetic AI-slop wrappers,
                   SEO/cookie/nav spam, listicle filler, duplicated degeneration loops, & garbled dumps
  2. Teacher 1 (All ~240K docs, ~2 min): Accelerated CompressNet-v3 (`OSAILABS/model1-quality-classifier-v1`,
     ProcessPool tiktoken + fullgraph torch.compile) produces continuous targets (`pred_raw`,
     `reg_probs`, `edu`, `ct_probs`, resampled 128-patch `(nll, ent)`).
  3. Teacher 2 (24,000 stratified Wave-2 docs, ~5-7 min): REAL `Qwen/Qwen3-4B-Base` (ungated Apache-2.0)
     computes exact ground-truth token-level `(nll, ic_drop, ent_mean, ent_std, dec_frac, exe_frac,
     mass16)` + true 128-patch `(nll, ent)` curves using the exact CompressNet-v3 anatomy formulas!
  4. Saves a compact `.pt` dataset bundle with strict 92%/8% stratified train/val split (zero overlap).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import fnmatch
import gzip
import hashlib
import importlib.util
import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from model1.data.hf_publish import format_messages_plain

V3_REPO = "OSAILABS/model1-quality-classifier-v1"
V3_REV = "b9c962ab908082aa404f492c7386c231d82dda49"
TEACHER_LLM = "Qwen/Qwen3-4B-Base"
MAX_BYTES = 4096
PATCH_BYTES = 32
N_PATCHES = MAX_BYTES // PATCH_BYTES  # 128

# Balanced multi-domain Wave-1 + Wave-2 sampling plan (~235K real docs + ~18K synthetic/perturbed slop)
# Format: (slug, repo_id, pattern, domain, quota, clean_slop_anchor, max_shards_to_pull)
# clean_slop_anchor: 0 = verified non-slop clean anchor, -1 = unlabeled raw (auto-mine junk if v3 low)
SAMPLING_PLAN: list[tuple[str, str, str, str, int, int, int]] = [
    # --- Code (~66K) ---
    ("opc_algorithmic", "OpenCoder-LLM/opc-annealing-corpus", "algorithmic_corpus/*.jsonl", "code", 14000, 0, 3),
    ("opc_synth_snippet", "OpenCoder-LLM/opc-annealing-corpus", "synthetic_code_snippet/*.jsonl", "code", 12000, -1, 2),
    ("opc_synth_qa", "OpenCoder-LLM/opc-annealing-corpus", "synthetic_qa/*.jsonl", "code", 12000, -1, 2),
    ("opc_fineweb_code", "OpenCoder-LLM/opc-fineweb-code-corpus", "data/train-*.parquet", "code", 18000, -1, 3),
    ("dolmino_stackexchange", "allenai/dolmino-mix-1124", "data/stackexchange/stackexchange-*.json.gz", "code", 6000, 0, 2),
    ("osai_code_s", "OSAILABS/model1-pretrain-code", "data/*/tier_s/*.parquet", "code", 4000, 0, 3),
    # --- Science (~66K) ---
    ("nemotron_stem_sft", "nvidia/Nemotron-Pretraining-Specialized-v1", "Nemotron-Pretraining-STEM-SFT/*.parquet", "science", 16000, -1, 2),
    ("nemotron_rqa", "nvidia/Nemotron-Pretraining-Specialized-v1", "Nemotron-Pretraining-RQA/*.parquet", "science", 16000, -1, 2),
    ("dolmino_pes2o", "allenai/dolmino-mix-1124", "data/pes2o/pes2o-*.json.gz", "science", 20000, 0, 1),
    ("osai_science_s", "OSAILABS/model1-pretrain-science", "data/*/tier_s/*.parquet", "science", 6000, 0, 4),
    ("osai_openai_math_primer", "OSAILABS/model1-openai-math-primer-v1", "data/train/shard_*.parquet", "science", 8000, 0, 3),
    # --- Web / Prose (~62K) ---
    ("smollm_cosmopedia_v2", "HuggingFaceTB/smollm-corpus", "cosmopedia-v2/train-*.parquet", "web", 20000, -1, 2),
    ("fineweb_edu_100bt", "HuggingFaceFW/fineweb-edu", "sample/100BT/*.parquet", "web", 24000, -1, 2),
    ("osai_web_s", "OSAILABS/model1-pretrain-web", "data/*/tier_s/*.parquet", "web", 10000, 0, 4),
    ("tinystories", "roneneldan/TinyStories", "data/train-*.parquet", "web", 8000, 0, 1),
    # --- Math (~26K) ---
    ("osai_math_s", "OSAILABS/model1-pretrain-math", "data/*/tier_s/*.parquet", "math", 16000, 0, 4),
    ("osai_math_a", "OSAILABS/model1-pretrain-math", "data/*/tier_a/*.parquet", "math", 10000, 0, 3),
]

# Realistic AI-slop / SEO / boilerplate templates for explicit Anti-Slop supervision
_SLOP_INTROS = [
    "Certainly! Let's dive into the fascinating world of this topic! In today's rapidly evolving landscape, understanding these key concepts is more important than ever before.\n\n",
    "Sure thing! Here is a comprehensive, easy-to-follow guide that delves deeply into everything you need to know. Let's embark on this exciting journey together!\n\n",
    "Absolutely! In the ever-changing modern era, it is crucial to navigate the intricate tapestry of this subject. Below, we explore the top game-changing insights:\n\n",
    "Great question! Let's unpack this step by step in a clear, engaging, and accessible way so you can unlock the full potential of these transformative ideas.\n\n",
    "Welcome to our ultimate guide! Don't forget to subscribe, hit the bell icon, accept all cookies, and check out our sponsored affiliate links below for exclusive deals!\n\n",
]
_SLOP_OUTROS = [
    "\n\nIn conclusion, it is important to note that this multifaceted topic plays a pivotal and indispensable role in shaping our future. By staying informed and embracing innovation, we can all thrive in this dynamic landscape!",
    "\n\nOverall, navigating these complexities requires a holistic, balanced approach. Remember, every journey starts with a single step—stay curious, keep learning, and share this article with your friends!",
    "\n\nTerms of Service | Privacy Policy | Cookie Preferences | Copyright 2026 All Rights Reserved | Sign Up For Our Weekly Newsletter | Click Here To Read More Sponsored Content.",
]
_SLOP_BULLETS = [
    "- **Key Takeaway**: It plays a vital role in driving meaningful, transformative impact across diverse industries.",
    "- **Innovation & Synergy**: Leveraging cutting-edge best practices empowers stakeholders to unlock unprecedented value.",
    "- **Holistic Perspective**: A comprehensive framework ensures seamless integration and sustainable long-term excellence.",
    "- **Future-Ready Growth**: Embracing adaptability and forward-thinking strategies fosters resilience in dynamic environments.",
    "- **Actionable Insights**: Prioritizing alignment and collaboration delivers measurable outcomes at every stage.",
]
_LICENSE_WALL = (
    "// Copyright (c) 2001-2026 Example Corp. All rights reserved.\n"
    "// Redistribution and use in source and binary forms, with or without modification,\n"
    "// are permitted provided that the following conditions are met:\n"
    "// 1. Redistributions of source code must retain the above copyright notice.\n"
    "// 2. Neither the name of the copyright holder nor its contributors may be used.\n"
    "// THIS SOFTWARE IS PROVIDED AS IS WITHOUT WARRANTY OF ANY KIND.\n"
)


def _extract_text_generic(obj: dict[str, Any]) -> str:
    for k in ("text", "content", "body", "document"):
        val = obj.get(k)
        if val and isinstance(val, str) and len(val.strip()) > 0:
            return val.strip()
    if obj.get("messages"):
        return format_messages_plain(obj["messages"])
    if obj.get("prompt") and (obj.get("response") or obj.get("completion")):
        return f"### Prompt\n{obj['prompt']}\n\n### Response\n{obj.get('response') or obj.get('completion')}"
    if obj.get("question") and obj.get("answer"):
        return f"### Question\n{obj['question']}\n\n### Answer\n{obj['answer']}"
    return ""


def _sample_from_source(
    api: HfApi,
    slug: str,
    repo_id: str,
    pattern: str,
    domain: str,
    quota: int,
    clean_anchor: int,
    max_shards: int,
    tmp_dir: Path,
    token: str | None,
    rng: random.Random,
) -> list[tuple[str, str, str, int]]:
    """Return list of `(text, domain, slug, slop_anchor)` sampled cleanly from up to `max_shards`."""
    try:
        files = sorted(
            f
            for f in api.list_repo_files(repo_id, repo_type="dataset")
            if fnmatch.fnmatch(f, pattern)
        )
    except Exception as exc:
        print(f"  [WARN] Failed listing {repo_id} ({pattern}): {exc}", flush=True)
        return []
    if not files:
        print(f"  [WARN] No files matched {repo_id} :: {pattern}", flush=True)
        return []

    # Spread picks across early/mid/late shards for high diversity!
    if len(files) <= max_shards:
        chosen = files
    else:
        idxs = np.linspace(0, len(files) - 1, max_shards, dtype=int).tolist()
        chosen = [files[i] for i in dict.fromkeys(idxs)]

    per_shard_target = max(500, int(quota / len(chosen) * 1.25))
    collected: list[tuple[str, str, str, int]] = []
    seen: set[bytes] = set()
    sdir = tmp_dir / slug
    sdir.mkdir(parents=True, exist_ok=True)

    for rel in chosen:
        if len(collected) >= quota:
            break
        local_p = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=rel,
                repo_type="dataset",
                local_dir=str(sdir),
                token=token,
            )
        )
        shard_docs: list[str] = []
        try:
            nl = local_p.name.lower()
            if nl.endswith(".parquet"):
                pf = pq.ParquetFile(local_p)
                avail = set(pf.schema_arrow.names)
                cols = [c for c in ("text", "content", "messages", "prompt", "response", "question", "answer") if c in avail]
                if not cols:
                    cols = list(pf.schema_arrow.names[:3])
                # Stride across row groups so we don't only grab the first few rows
                rg_step = max(1, pf.num_row_groups // 12)
                for rg in range(0, pf.num_row_groups, rg_step):
                    tbl = pf.read_row_group(rg, columns=cols)
                    if "text" in cols:
                        for raw in tbl.column("text").to_pylist():
                            if raw and isinstance(raw, str):
                                s = raw.strip()
                                if 220 <= len(s) <= 80_000:
                                    shard_docs.append(s)
                    elif "messages" in cols:
                        for raw in tbl.column("messages").to_pylist():
                            s = format_messages_plain(raw)
                            if 220 <= len(s) <= 80_000:
                                shard_docs.append(s)
                    else:
                        col_d = {c: tbl.column(c).to_pylist() for c in cols}
                        for i in range(tbl.num_rows):
                            s = _extract_text_generic({c: col_d[c][i] for c in cols})
                            if 220 <= len(s) <= 80_000:
                                shard_docs.append(s)
                    if len(shard_docs) >= per_shard_target * 3:
                        break
            elif nl.endswith((".jsonl", ".ndjson", ".json")):
                with local_p.open("r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        try:
                            obj = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(obj, dict):
                            s = _extract_text_generic(obj)
                            if 220 <= len(s) <= 80_000:
                                shard_docs.append(s)
                        if len(shard_docs) >= per_shard_target * 3:
                            break
            elif nl.endswith((".json.gz", ".jsonl.gz", ".ndjson.gz")):
                with gzip.open(local_p, "rt", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        try:
                            obj = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(obj, dict):
                            s = _extract_text_generic(obj)
                            if 220 <= len(s) <= 80_000:
                                shard_docs.append(s)
                        if len(shard_docs) >= per_shard_target * 3:
                            break
        finally:
            local_p.unlink(missing_ok=True)

        rng.shuffle(shard_docs)
        taken = 0
        for txt in shard_docs:
            h = hashlib.blake2b(txt[:1024].encode("utf-8", errors="ignore"), digest_size=8).digest()
            if h in seen:
                continue
            seen.add(h)
            collected.append((txt, domain, slug, clean_anchor))
            taken += 1
            if taken >= per_shard_target or len(collected) >= quota:
                break

    shutil.rmtree(sdir, ignore_errors=True)
    print(f"  Sampled [{slug:25s}] domain={domain:7s} -> {len(collected):6,d} docs", flush=True)
    return collected


def _generate_synthetic_slop(
    seed_docs: list[tuple[str, str, str, int]], n_slop: int, rng: random.Random
) -> list[tuple[str, str, str, int]]:
    """Build diverse hard-negative Anti-Slop docs (LLM fluff, repetition loops, SEO/license walls, hex/junk)."""
    out: list[tuple[str, str, str, int]] = []
    for i in range(n_slop):
        mode = i % 5
        base_txt = seed_docs[rng.randrange(len(seed_docs))][0]
        if mode == 0:
            # Generic LLM sycophantic fluff + hollow buzzword bullets + generic outro
            bullets = "\n".join(rng.sample(_SLOP_BULLETS, k=rng.randint(3, 5)))
            snip = base_txt[: rng.randint(180, 420)]
            txt = rng.choice(_SLOP_INTROS) + snip + "\n\n### Key Insights\n" + bullets + rng.choice(_SLOP_OUTROS)
        elif mode == 1:
            # Repetition / degeneration loop (duplicated sentences/paragraphs)
            seg = base_txt[: rng.randint(120, 360)].strip()
            reps = rng.randint(6, 14)
            txt = "\n\n".join([seg] * reps)
        elif mode == 2:
            # License / copyright boilerplate wall + trivial auto-generated code stubs
            txt = (_LICENSE_WALL * rng.randint(3, 6)) + "\n".join(
                f"public static final int FIELD_{k} = {k * 17};" for k in range(rng.randint(25, 60))
            )
        elif mode == 3:
            # SEO / cookie / navigation / link farm spam wrapped around thin snippet
            nav = " | ".join(["Home", "About", "Blog", "Shop", "Deals", "Login", "Sign Up", "Contact", "FAQ"] * 4)
            txt = (
                f"{nav}\n\nBUY NOW BEST PRICE 2026 TOP 10 REVIEWS CLICK HERE!\n"
                + base_txt[: rng.randint(150, 320)]
                + f"\n\n{nav}\n"
                + rng.choice(_SLOP_OUTROS)
            )
        else:
            # Hex / numeric table / CSV / auto-generated log dump
            if i % 2 == 0:
                rows = [
                    ", ".join(f"0x{rng.randrange(0, 0xFFFF):04x}" for _ in range(12))
                    for _ in range(rng.randint(20, 45))
                ]
                txt = "const uint16_t LOOKUP_TABLE[] = {\n  " + ",\n  ".join(rows) + "\n};"
            else:
                rows = [
                    f"2026-12-24T12:{k % 60:02d}:{rng.randrange(60):02d}Z INFO worker_{k % 8} status=OK latency_ms={rng.randint(1, 9)}"
                    for k in range(rng.randint(30, 60))
                ]
                txt = "\n".join(rows)
        out.append((txt, "slop", f"synth_slop_m{mode}", 1))
    return out


# ProcessPool tiktoken globals for fast Teacher-1 (v3) scoring
_V3_ENC: Any = None
_V3_PAD: int = 248044


def _init_v3_worker(model_dir: str, mod_path: str, pad_id: int) -> None:
    global _V3_ENC, _V3_PAD
    _V3_PAD = pad_id
    spec = importlib.util.spec_from_file_location("v3_tok_w", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _V3_ENC = mod.load_tiktoken_encoder(model_dir)


def _v3_encode_chunk(texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    enc_list = _V3_ENC.encode_ordinary_batch([t[:6500] for t in texts], num_threads=1)
    n = len(enc_list)
    arr = np.full((n, 1024), _V3_PAD, dtype=np.int32)
    lens = np.zeros((n,), dtype=np.int32)
    for i, toks in enumerate(enc_list):
        tl = min(len(toks), 1024)
        lens[i] = max(tl, 32)
        if tl > 0:
            arr[i, :tl] = toks[:tl]
    return arr, lens


def _resample_patches(patch_src: torch.Tensor, src_plen: torch.Tensor, dst_plen: torch.Tensor) -> torch.Tensor:
    """Geometrically align variable-length `[B, 128, 2]` token patches onto byte-patch grid `[B, 128, 2]`."""
    b_size = patch_src.shape[0]
    out = torch.zeros_like(patch_src)
    for i in range(b_size):
        sp = int(src_plen[i].item())
        dp = int(dst_plen[i].item())
        if sp <= 0 or dp <= 0:
            continue
        if sp == dp:
            out[i, :dp] = patch_src[i, :sp]
        else:
            # [1, 2, sp] -> [1, 2, dp]
            seg = patch_src[i, :sp].transpose(0, 1).unsqueeze(0)
            res = F.interpolate(seg, size=dp, mode="linear", align_corners=False)
            out[i, :dp] = res.squeeze(0).transpose(0, 1)
    return out


def _score_with_v3_teacher(
    texts: list[str],
    valid_bytes_np: np.ndarray,
    token: str | None,
    device: str = "cuda",
    gpu_bs: int = 1024,
) -> dict[str, torch.Tensor]:
    """Run compiled CompressNet-v3 (`OSAILABS/model1-quality-classifier-v1`) on all texts."""
    t0 = time.perf_counter()
    model_dir = Path(snapshot_download(repo_id=V3_REPO, revision=V3_REV, token=token))
    mod_path = model_dir / "modeling_quality_classifier.py"
    spec = importlib.util.spec_from_file_location("v3_mod", mod_path)
    assert spec is not None and spec.loader is not None
    v3_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v3_mod)
    v3_model, _cfg = v3_mod.load_from_local_dir(model_dir, device=device)

    # Zero-host-sync compiled wrapper for v3 (pass model explicitly so cleanup doesn't clash with closure)
    @torch.no_grad()
    def _v3_nosync(input_ids: torch.Tensor, valid_lens: torch.Tensor, m: Any = v3_model):
        _b_size, seq_len = input_ids.shape
        dev = input_ids.device
        ids = input_ids.long()
        idx_a = ids & (m.n_buckets - 1)
        idx_b = ((ids * 2654435761) >> 12) & (m.n_buckets - 1)
        x = torch.cat([m.emb_a(idx_a), m.emb_b(idx_b)], dim=-1)
        pos_t = torch.arange(seq_len, device=dev).unsqueeze(0)
        x = x * (pos_t < valid_lens.unsqueeze(1)).unsqueeze(-1).to(x.dtype)
        xt = x.transpose(1, 2)
        h1 = F.silu(torch.cat([m.conv_k3(xt), m.conv_k7(xt), m.conv_k15(xt)], dim=1))
        h = m.stem_norm(F.silu(m.conv_s2(h1)).transpose(1, 2))
        n_p = h.size(1)
        p_lens = ((valid_lens.long() + 7) // 8).clamp(min=4, max=n_p)
        pos_p = torch.arange(n_p, device=dev).unsqueeze(0)
        p_mask = pos_p < p_lens.unsqueeze(1)
        sdpa_mask = p_mask[:, None, None, :]
        cos, sin = v3_mod._precompute_rope_1d(n_p, m.head_dim, device=dev)
        v0 = None
        for blk in m.blocks:
            h, v0 = blk(h, v0, sdpa_mask, cos, sin)
        h = m.final_norm(h)
        patch_pred = F.softplus(m.patch_head(h).float())
        pnll, pent = patch_pred[:, :, 0], patch_pred[:, :, 1]
        pm_f = p_mask.float()
        pm_f3 = pm_f.unsqueeze(-1)
        p_cnt = pm_f.sum(dim=1).clamp(min=1.0)
        p_cnt3 = p_cnt.unsqueeze(-1)
        m_all = (h * pm_f3).sum(dim=1) / p_cnt3
        s_all = ((((h - m_all.unsqueeze(1)) ** 2) * pm_f3).sum(dim=1) / p_cnt3 + 1e-5).sqrt()
        q_sz = (p_lens // 4).clamp(min=1).unsqueeze(1)
        m_q1 = (pos_p < q_sz).float()
        m_q4 = ((pos_p >= (p_lens.unsqueeze(1) - q_sz)) & p_mask).float()
        m_q1_h = (h * m_q1.unsqueeze(-1)).sum(dim=1) / m_q1.sum(dim=1, keepdim=True).clamp(min=1.0)
        m_q4_h = (h * m_q4.unsqueeze(-1)).sum(dim=1) / m_q4.sum(dim=1, keepdim=True).clamp(min=1.0)
        p_nll_mean = (pnll * pm_f).sum(dim=1) / p_cnt
        p_nll_q1 = (pnll * m_q1).sum(dim=1) / m_q1.sum(dim=1).clamp(min=1.0)
        p_nll_q4 = (pnll * m_q4).sum(dim=1) / m_q4.sum(dim=1).clamp(min=1.0)
        p_ic_drop = p_nll_q1 - p_nll_q4
        p_ent_mean = (pent * pm_f).sum(dim=1) / p_cnt
        p_ent_std = ((((pent - p_ent_mean.unsqueeze(1)) ** 2) * pm_f).sum(dim=1) / p_cnt + 1e-5).sqrt()
        p_nll_std = ((((pnll - p_nll_mean.unsqueeze(1)) ** 2) * pm_f).sum(dim=1) / p_cnt + 1e-5).sqrt()
        patch_sum = torch.stack([p_nll_mean, p_ic_drop, p_ent_mean, p_ent_std, p_nll_std, p_nll_q4], dim=-1)
        seq_stats = v3_mod.compute_seq_stats(input_ids, valid_lens)
        s_feat = m.stats_proj(seq_stats.to(h.dtype))
        pooled = torch.cat([m_all, s_all, m_q1_h, m_q4_h, m_q4_h - m_q1_h, s_feat, patch_sum.to(h.dtype)], dim=-1)
        feat = m.shared_head(pooled)
        raw_res = m.reg_head(feat).float()
        base_anchor = torch.zeros_like(raw_res)
        base_anchor[:, 0] = (p_nll_mean - m.y_mean[0]) / m.y_std[0]
        base_anchor[:, 1] = (p_ic_drop - m.y_mean[1]) / m.y_std[1]
        base_anchor[:, 2] = (p_ent_mean - m.y_mean[2]) / m.y_std[2]
        base_anchor[:, 3] = (p_ent_std - m.y_mean[3]) / m.y_std[3]
        pred_raw = (base_anchor + raw_res) * m.y_std + m.y_mean
        reg_probs = F.softmax(m.cls_head(feat).float(), dim=-1)
        pred_edu = 5.0 * torch.sigmoid(m.edu_head(feat).float().squeeze(-1))
        ct_probs = F.softmax(m.ctype_head(feat).float(), dim=-1)
        return pred_raw, reg_probs, pred_edu, ct_probs, patch_pred

    v3_fast = torch.compile(_v3_nosync, mode="default", fullgraph=True)

    n = len(texts)
    chunk_sz = 8192
    print(f"\n=== Teacher 1: Scoring {n:,} docs with compiled CompressNet-v3 (ProcessPool=16) ===", flush=True)
    all_pr = np.zeros((n, 7), dtype=np.float32)
    all_rp = np.zeros((n, 4), dtype=np.float32)
    all_edu = np.zeros((n,), dtype=np.float32)
    all_ct = np.zeros((n, 6), dtype=np.float32)
    all_pp = np.zeros((n, N_PATCHES, 2), dtype=np.float16)
    all_bpf = np.zeros((n,), dtype=np.float32)

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=16,
        initializer=_init_v3_worker,
        initargs=(str(model_dir), str(mod_path), int(v3_mod.PAD_ID)),
    ) as pool:
        for start in range(0, n, chunk_sz):
            end = min(n, start + chunk_sz)
            sub = texts[start:end]
            n_sub = len(sub)
            sub_parts = [sub[i::16] for i in range(16)]
            enc_parts = list(pool.map(_v3_encode_chunk, sub_parts))
            # Reassemble in exact order
            x_np = np.empty((n_sub, 1024), dtype=np.int32)
            l_np = np.empty((n_sub,), dtype=np.int32)
            for p_i, (xa, la) in enumerate(enc_parts):
                x_np[p_i::16] = xa
                l_np[p_i::16] = la

            dst_plen_all = torch.from_numpy(((valid_bytes_np[start:end].astype(np.int64) + PATCH_BYTES - 1) // PATCH_BYTES).clip(4, N_PATCHES))
            for s0 in range(0, n_sub, gpu_bs):
                s1 = min(n_sub, s0 + gpu_bs)
                xb = torch.from_numpy(x_np[s0:s1]).to(device, non_blocking=True)
                lb = torch.from_numpy(l_np[s0:s1]).to(device, non_blocking=True)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pr, rp, edu, ct, pp = v3_fast(xb, lb)
                src_pl = ((lb.long() + 7) // 8).clamp(min=4, max=N_PATCHES).cpu()
                dst_pl = dst_plen_all[s0:s1]
                pp_cpu = pp.float().cpu()
                # Boil patch frac on original v3 grid
                pos = torch.arange(N_PATCHES).unsqueeze(0)
                pm = pos < src_pl.unsqueeze(1)
                bpf = ((pp_cpu[:, :, 0] < 0.30) & pm).float().sum(dim=1) / pm.float().sum(dim=1).clamp(min=1.0)
                pp_aligned = _resample_patches(pp_cpu, src_pl, dst_pl)

                gi0, gi1 = start + s0, start + s1
                all_pr[gi0:gi1] = pr.float().cpu().numpy()
                all_rp[gi0:gi1] = rp.float().cpu().numpy()
                all_edu[gi0:gi1] = edu.float().cpu().numpy()
                all_ct[gi0:gi1] = ct.float().cpu().numpy()
                all_pp[gi0:gi1] = pp_aligned.to(torch.float16).numpy()
                all_bpf[gi0:gi1] = bpf.numpy()

            if end == n or (end // chunk_sz) % 6 == 0:
                dt = time.perf_counter() - t0
                print(f"  [v3] {end:7,d}/{n:,d} docs ({dt:.1f}s)", flush=True)

    del v3_model, v3_fast
    torch.cuda.empty_cache()
    return {
        "pred_raw": torch.from_numpy(all_pr),
        "reg_probs": torch.from_numpy(all_rp),
        "edu": torch.from_numpy(all_edu),
        "ct_probs": torch.from_numpy(all_ct),
        "patch_pred": torch.from_numpy(all_pp),
        "boil_patch_frac": torch.from_numpy(all_bpf),
        "v3_y_mean": torch.from_numpy(all_pr.mean(axis=0)),
        "v3_y_std": torch.from_numpy(np.maximum(all_pr.std(axis=0), 1e-4)),
    }


def _score_with_qwen3_ground_truth(
    texts: list[str],
    valid_bytes_np: np.ndarray,
    indices: np.ndarray,
    token: str | None,
    device: str = "cuda",
    llm_bs: int = 16,
    max_tok: int = 1024,
) -> dict[str, torch.Tensor]:
    """Run REAL `Qwen/Qwen3-4B-Base` on `indices` to extract exact CompressNet-v3 anatomy ground truth!"""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    n_gt = len(indices)
    print(
        f"\n=== Teacher 2: Extracting REAL {TEACHER_LLM} ground truth on {n_gt:,} Wave-2 docs (bs={llm_bs}) ===",
        flush=True,
    )
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(TEACHER_LLM, token=token)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    llm = AutoModelForCausalLM.from_pretrained(
        TEACHER_LLM,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        token=token,
    ).to(device)
    llm.eval()

    gt_y = np.zeros((n_gt, 7), dtype=np.float32)
    gt_pp = np.zeros((n_gt, N_PATCHES, 2), dtype=np.float16)
    gt_valid = np.zeros((n_gt,), dtype=np.bool_)

    # Sort indices by approximate char length for tight padding & 2x faster prefill!
    lens_sort = np.argsort([len(texts[int(i)][:MAX_BYTES]) for i in indices])
    ordered_pos = lens_sort.tolist()

    done = 0
    for s0 in range(0, n_gt, llm_bs):
        pos_batch = ordered_pos[s0 : s0 + llm_bs]
        doc_idxs = [int(indices[p]) for p in pos_batch]
        batch_texts = [texts[i][:MAX_BYTES] for i in doc_idxs]

        enc = tok(
            batch_texts,
            truncation=True,
            max_length=max_tok,
            padding=True,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device, non_blocking=True)
        attn_mask = enc["attention_mask"].to(device, non_blocking=True)
        bs_cur, seq_t = input_ids.shape
        if seq_t < 32:
            continue

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            # Use backbone + chunked lm_head to avoid huge [B, T, 152K] FP32 peaks!
            hidden = llm.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).last_hidden_state
            lm_w = llm.lm_head.weight
            # Shift for next-token prediction: predict token[1:] from hidden[:-1]
            h_shift = hidden[:, :-1, :]  # [B, T-1, D]
            t_shift = input_ids[:, 1:]   # [B, T-1]
            m_shift = attn_mask[:, 1:]   # [B, T-1]
            t_len = h_shift.shape[1]

            nll_tok = torch.zeros((bs_cur, t_len), dtype=torch.float32, device=device)
            ent_tok = torch.zeros((bs_cur, t_len), dtype=torch.float32, device=device)
            m16_tok = torch.zeros((bs_cur, t_len), dtype=torch.float32, device=device)

            slice_t = 128
            for c0 in range(0, t_len, slice_t):
                c1 = min(t_len, c0 + slice_t)
                logits = F.linear(h_shift[:, c0:c1, :], lm_w).float()  # [B, slice, V]
                lse = torch.logsumexp(logits, dim=-1)  # [B, slice]
                tgt_l = logits.gather(-1, t_shift[:, c0:c1].unsqueeze(-1)).squeeze(-1)
                nll_tok[:, c0:c1] = (lse - tgt_l).clamp(0.0, 15.0)
                # Exact top-16 approximation identical to extract_patch_anatomy_v3.py!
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

        for bi, (pos_idx, doc_i) in enumerate(zip(pos_batch, doc_idxs, strict=True)):
            vl = int(m_cpu[bi].sum().item())
            if vl < 24:
                continue
            nl = nll_cpu[bi, :vl]
            en = ent_cpu[bi, :vl]
            m16 = m16_cpu[bi, :vl]
            q = max(4, vl // 4)
            seq_nll = float(nl.mean().item())
            ic_drop = float(nl[:q].mean().item() - nl[vl - q :].mean().item())
            ent_mean = float(en.mean().item())
            ent_std = float(en.std().item())
            dec_frac = float((en > 1.5).float().mean().item())
            exe_frac = float((en < 0.3).float().mean().item())
            seq_m16 = float(m16.mean().item())

            gt_y[pos_idx] = [seq_nll, ic_drop, ent_mean, ent_std, dec_frac, exe_frac, seq_m16]
            gt_valid[pos_idx] = True

            # Resample token-level (nll, ent) curve directly onto v4's active byte-patch grid!
            dp = int(np.clip((int(valid_bytes_np[doc_i]) + PATCH_BYTES - 1) // PATCH_BYTES, 4, N_PATCHES))
            curve = torch.stack([nl, en], dim=0).unsqueeze(0)  # [1, 2, vl]
            res = F.interpolate(curve, size=dp, mode="linear", align_corners=False).squeeze(0).transpose(0, 1)
            gt_pp[pos_idx, :dp] = res.to(torch.float16).numpy()

        done += bs_cur
        if done >= n_gt or (done // llm_bs) % 100 == 0:
            dt = time.perf_counter() - t0
            print(f"  [Qwen3-4B-Base] {done:6,d}/{n_gt:,d} docs ({done/max(0.1,dt):.1f} docs/s | {dt/60:.1f}m)", flush=True)

    del llm
    torch.cuda.empty_cache()
    return {
        "indices": torch.from_numpy(indices.astype(np.int64)),
        "targets_raw": torch.from_numpy(gt_y),
        "patch_raw": torch.from_numpy(gt_pp),
        "valid": torch.from_numpy(gt_valid),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build multi-teacher CompressNet-v4 distillation dataset")
    ap.add_argument("--out-dir", type=Path, default=Path("/content/osai_clf_v4/dataset"))
    ap.add_argument("--scale", type=float, default=1.0, help="Scale factor on doc quotas (1.0=~240K docs)")
    ap.add_argument("--gt-docs", type=int, default=24000, help="Stratified docs scored with real Qwen3-4B-Base")
    ap.add_argument("--llm-bs", type=int, default=16, help="Qwen3-4B-Base batch size on Blackwell")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    api = HfApi(token=token)
    rng = random.Random(args.seed)
    np.random.seed(args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = args.out_dir / "_tmp_dl"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    print("=== Stage 1: Sampling Balanced Wave-1 + Wave-2 Multi-Domain Corpus ===", flush=True)
    all_docs: list[tuple[str, str, str, int]] = []
    for slug, repo_id, pat, dom, quota, clean_anchor, max_sh in SAMPLING_PLAN:
        q = max(200, int(quota * args.scale))
        docs = _sample_from_source(
            api, slug, repo_id, pat, dom, q, clean_anchor, max_sh, tmp_dir, token, rng
        )
        all_docs.extend(docs)

    n_synth_slop = max(1000, int(18000 * args.scale))
    synth_slop = _generate_synthetic_slop(all_docs, n_synth_slop, rng)
    all_docs.extend(synth_slop)
    print(f"  Generated {len(synth_slop):,} synthetic Anti-Slop hard negatives", flush=True)

    rng.shuffle(all_docs)
    n_total = len(all_docs)
    texts = [d[0] for d in all_docs]
    domains = [d[1] for d in all_docs]
    slugs = [d[2] for d in all_docs]
    slop_anchor = np.asarray([d[3] for d in all_docs], dtype=np.int8)

    # Pack raw UTF-8 bytes [N, 4096] uint8 + valid_bytes [N] int32 (~1.0 GB RAM for 250K docs!)
    print(f"Packing {n_total:,} docs into [N, {MAX_BYTES}] uint8 UTF-8 byte tensors...", flush=True)
    raw_bytes = np.zeros((n_total, MAX_BYTES), dtype=np.uint8)
    valid_bytes = np.zeros((n_total,), dtype=np.int32)
    for i, txt in enumerate(texts):
        b = txt[: MAX_BYTES + 512].encode("utf-8", errors="ignore")
        bl = min(len(b), MAX_BYTES)
        raw_bytes[i, :bl] = np.frombuffer(b[:bl], dtype=np.uint8)
        valid_bytes[i] = max(bl, 64)

    # Stage 2: Score ALL docs with Teacher 1 (accelerated CompressNet-v3)
    v3_out = _score_with_v3_teacher(texts, valid_bytes, token=token)

    # Build final Anti-Slop supervision labels & mask:
    #   - Explicit clean anchors (`slop_anchor == 0` AND v3 agrees non-boilerplate) -> slop=0.0, mask=1
    #   - Explicit synthetic slop (`slop_anchor == 1`) -> slop=1.0, mask=1
    #   - Auto-mined real web/code junk (`slop_anchor == -1` AND (v3 p_trivia>0.55 OR boil_patch_frac>0.45 OR edu<1.55)) -> slop=1.0, mask=1
    #   - Auto-mined high-substance raw Wave-2 (`slop_anchor == -1` AND v3 edu>=3.6 AND p_trivia<0.10 AND boil<0.20) -> slop=0.0, mask=1
    v3_edu = v3_out["edu"].numpy()
    v3_pt = v3_out["ct_probs"].numpy()[:, 5]
    v3_bpf = v3_out["boil_patch_frac"].numpy()
    v3_reg = v3_out["reg_probs"].numpy().argmax(axis=-1)

    slop_label = np.zeros((n_total,), dtype=np.float32)
    slop_mask = np.zeros((n_total,), dtype=np.float32)

    is_clean_anchor = (slop_anchor == 0) & (v3_pt < 0.25) & (v3_reg != 0)
    is_synth_slop = slop_anchor == 1
    # Require low edu (< 2.25) before mining real junk so clean predictable Python/C++ code is never flagged!
    is_mined_junk = (slop_anchor == -1) & (v3_edu < 2.25) & (
        (v3_pt > 0.50) | (v3_bpf > 0.45) | (v3_reg == 0) | (v3_edu < 1.55)
    )
    is_mined_clean = (slop_anchor == -1) & (v3_edu >= 3.30) & (v3_pt < 0.12) & (v3_reg != 0)

    slop_label[is_clean_anchor | is_mined_clean] = 0.0
    slop_mask[is_clean_anchor | is_mined_clean] = 1.0
    slop_label[is_synth_slop | is_mined_junk] = 1.0
    slop_mask[is_synth_slop | is_mined_junk] = 1.0

    # Also nudge v3 targets for synthetic slop so edu/trivia/regime stay coherent on synthetic AI fluff
    v3_edu_adj = v3_edu.copy()
    v3_edu_adj[is_synth_slop] = np.minimum(v3_edu_adj[is_synth_slop], 1.15)
    v3_out["edu"] = torch.from_numpy(v3_edu_adj)

    print(
        f"  Anti-Slop labels: clean={int((slop_mask == 1).sum() - (slop_label == 1).sum()):,} | "
        f"slop={int((slop_label == 1).sum()):,} (synth={int(is_synth_slop.sum()):,}, "
        f"mined_real_junk={int(is_mined_junk.sum()):,})",
        flush=True,
    )

    # Strict stratified 92% train / 8% val split by source_slug
    is_val = np.zeros((n_total,), dtype=np.bool_)
    by_slug: dict[str, list[int]] = {}
    for i, sl in enumerate(slugs):
        by_slug.setdefault(sl, []).append(i)
    for idxs in by_slug.values():
        n_v = max(20, int(len(idxs) * 0.08))
        is_val[idxs[:n_v]] = True

    # Select stratified subset for Teacher 2 (REAL Qwen3-4B-Base ground truth):
    # Guarantee exact 10% of gt_docs come strictly from `is_val` for uncontaminated v3 vs v4 bake-off!
    dom_buckets_tr: dict[str, list[int]] = {}
    dom_buckets_va: dict[str, list[int]] = {}
    for i, dom in enumerate(domains):
        (dom_buckets_va if is_val[i] else dom_buckets_tr).setdefault(dom, []).append(i)

    gt_target = min(args.gt_docs, n_total)
    gt_va_target = max(1000, int(gt_target * 0.12))
    gt_tr_target = gt_target - gt_va_target

    gt_idxs: list[int] = []
    dom_weights = {"code": 0.27, "science": 0.27, "web": 0.24, "math": 0.11, "slop": 0.11}
    for dom, w in dom_weights.items():
        tr_pool = dom_buckets_tr.get(dom, [])
        va_pool = dom_buckets_va.get(dom, [])
        gt_idxs.extend(tr_pool[: min(len(tr_pool), int(gt_tr_target * w))])
        gt_idxs.extend(va_pool[: min(len(va_pool), int(gt_va_target * w))])
    gt_indices = np.asarray(sorted(set(gt_idxs)), dtype=np.int64)

    qwen3_out = _score_with_qwen3_ground_truth(
        texts, valid_bytes, gt_indices, token=token, llm_bs=args.llm_bs
    )

    # Fit affine calibration (Qwen3-4B-Base -> v3 scale) strictly on TRAIN GT docs only (zero val leakage!)
    gt_is_tr = (~is_val[gt_indices]) & qwen3_out["valid"].numpy()
    q3_raw = qwen3_out["targets_raw"].numpy()
    v3_pr = v3_out["pred_raw"].numpy()[gt_indices]
    affine_a = np.ones((7,), dtype=np.float32)
    affine_b = np.zeros((7,), dtype=np.float32)
    corr_report: dict[str, float] = {}
    for k in range(7):
        x = q3_raw[gt_is_tr, k]
        y = v3_pr[gt_is_tr, k]
        vx = float(np.var(x))
        if vx > 1e-6:
            cov = float(np.mean((x - x.mean()) * (y - y.mean())))
            a = float(np.clip(cov / vx, 0.25, 4.0))
            b = float(y.mean() - a * x.mean())
            affine_a[k] = a
            affine_b[k] = b
            r = float(np.corrcoef(x, y)[0, 1])
            corr_report[f"t{k}_r"] = round(r, 4)
    print(f"  Qwen3-4B-Base <-> v3 Train Overlap Correlations: {corr_report}", flush=True)

    # Calibrated Qwen3 ground truth (preserves exact real Qwen3 ranking & Wave-2 sensitivity on v3 scale!)
    q3_cal = q3_raw * affine_a[None, :] + affine_b[None, :]
    q3_pp_cal = qwen3_out["patch_raw"].float().numpy()
    q3_pp_cal[:, :, 0] = np.clip(q3_pp_cal[:, :, 0] * affine_a[0] + affine_b[0], 0.0, 12.0)
    q3_pp_cal[:, :, 1] = np.clip(q3_pp_cal[:, :, 1] * affine_a[2] + affine_b[2], 0.0, 12.0)

    payload = {
        "raw_bytes": torch.from_numpy(raw_bytes),          # [N, 4096] uint8
        "valid_bytes": torch.from_numpy(valid_bytes),      # [N] int32
        "is_val": torch.from_numpy(is_val),                # [N] bool
        "domains": domains,
        "slugs": slugs,
        "v3_pred_raw": v3_out["pred_raw"],                 # [N, 7] fp32
        "v3_reg_probs": v3_out["reg_probs"],               # [N, 4] fp32
        "v3_edu": v3_out["edu"],                           # [N] fp32
        "v3_ct_probs": v3_out["ct_probs"],                 # [N, 6] fp32
        "v3_patch_pred": v3_out["patch_pred"],             # [N, 128, 2] fp16
        "slop_label": torch.from_numpy(slop_label),        # [N] fp32
        "slop_mask": torch.from_numpy(slop_mask),          # [N] fp32
        "gt_indices": qwen3_out["indices"],                # [M] int64
        "gt_valid": qwen3_out["valid"],                    # [M] bool
        "gt_targets_raw": qwen3_out["targets_raw"],        # [M, 7] fp32 (uncalibrated Qwen3-4B-Base)
        "gt_targets_cal": torch.from_numpy(q3_cal.astype(np.float32)),  # [M, 7] fp32
        "gt_patch_cal": torch.from_numpy(q3_pp_cal.astype(np.float16)), # [M, 128, 2] fp16
        "affine_a": torch.from_numpy(affine_a),
        "affine_b": torch.from_numpy(affine_b),
        "meta": {
            "n_total": n_total,
            "n_train": int((~is_val).sum()),
            "n_val": int(is_val.sum()),
            "n_gt_total": int(qwen3_out["valid"].sum().item()),
            "n_gt_val": int((is_val[gt_indices] & qwen3_out["valid"].numpy()).sum()),
            "v3_repo": V3_REPO,
            "v3_rev": V3_REV,
            "teacher_llm": TEACHER_LLM,
            "overlap_corr": corr_report,
            "build_minutes": round((time.perf_counter() - t_start) / 60.0, 2),
        },
    }

    out_pt = args.out_dir / "distill_v4_bundle.pt"
    tmp_pt = out_pt.with_suffix(".pt.tmp")
    torch.save(payload, tmp_pt)
    tmp_pt.replace(out_pt)
    (args.out_dir / "dataset_meta.json").write_text(json.dumps(payload["meta"], indent=2), encoding="utf-8")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(
        f"\nDONE! Saved {out_pt} ({out_pt.stat().st_size / 1e9:.2f} GB) in {payload['meta']['build_minutes']:.2f}m\n"
        + json.dumps(payload["meta"], indent=2),
        flush=True,
    )


if __name__ == "__main__":
    main()
