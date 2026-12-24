"""CPU-stage preparation for Inkling-2-Mini-Base (26.1B -> ~3.6B) pruning & healing on Lightning/Cloud.

Runs completely on CPU (zero GPU cost!) before swapping the studio to RTX PRO 6000 / H200:
  1. Pre-downloads `thinkingmachines/Inkling-2-Mini-Base` (19 GB NVFP4/MXFP8) into persistent HF cache.
  2. Streams Tier-S shards from `OSAILABS/model1-pretrain-{math,code,science,web}` (zero eval leakage).
  3. Pre-tokenizes & packs with Inkling-2's exact 200K tokenizer into three non-overlapping uint32 tensors:
       - `calib_tokens.pt` : balanced 4-domain REAP calibration sequences (default 2,048 x 1024 = 2.10M tok)
       - `val_tokens.pt`   : balanced 4-domain held-out eval sequences (default 256 x 1024 = 262K tok)
       - `heal_tokens.pt`  : balanced 4-domain healing/distillation pack (default 50M tok, ~200 MB on disk)
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from transformers import AutoTokenizer

INKLING_MODEL = "thinkingmachines/Inkling-2-Mini-Base"
INKLING_REV = "b733a3f3232b24bf3f8015d80ca16705d972d40a"

DOMAIN_REPOS: dict[str, str] = {
    "math": "OSAILABS/model1-pretrain-math",
    "code": "OSAILABS/model1-pretrain-code",
    "science": "OSAILABS/model1-pretrain-science",
    "web": "OSAILABS/model1-pretrain-web",
}


def _collect_domain_tokens(
    *,
    api: HfApi,
    tok: AutoTokenizer,
    domain: str,
    repo_id: str,
    target_tokens: int,
    tmp_dir: Path,
    token: str | None,
    rng: random.Random,
) -> np.ndarray:
    """Stream Tier-S (falling back to Tier-A) Parquet shards and tokenize up to `target_tokens`."""
    all_files = sorted(api.list_repo_files(repo_id, repo_type="dataset"))
    tier_s = [f for f in all_files if "/tier_s/" in f and f.endswith(".parquet")]
    tier_a = [f for f in all_files if "/tier_a/" in f and f.endswith(".parquet")]
    # Spread picks across distinct sources inside each repo for rich diversity
    rng.shuffle(tier_s)
    rng.shuffle(tier_a)
    candidates = tier_s + tier_a
    if not candidates:
        raise RuntimeError(f"No curated Parquet shards found in {repo_id}")

    eos = int(tok.eos_token_id if tok.eos_token_id is not None else 199999)
    buf: list[np.ndarray] = []
    tot = 0
    dom_tmp = tmp_dir / domain
    dom_tmp.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    for rel in candidates:
        if tot >= target_tokens:
            break
        local_p = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=rel,
                repo_type="dataset",
                local_dir=str(dom_tmp),
                token=token,
            )
        )
        try:
            pf = pq.ParquetFile(local_p)
            for rg in range(pf.num_row_groups):
                if tot >= target_tokens:
                    break
                texts = pf.read_row_group(rg, columns=["text"]).column("text").to_pylist()
                clean = [str(t).strip() for t in texts if t and len(str(t).strip()) >= 160]
                if not clean:
                    continue
                # Batch tokenize with Rust backend in 1024-doc chunks
                for s0 in range(0, len(clean), 1024):
                    if tot >= target_tokens:
                        break
                    enc = tok(clean[s0 : s0 + 1024], add_special_tokens=False)["input_ids"]
                    flat: list[int] = []
                    for seq in enc:
                        if len(seq) >= 32:
                            flat.extend(seq)
                            flat.append(eos)
                    if flat:
                        arr = np.asarray(flat, dtype=np.int32)
                        buf.append(arr)
                        tot += arr.size
        finally:
            local_p.unlink(missing_ok=True)

    shutil.rmtree(dom_tmp, ignore_errors=True)
    merged = np.concatenate(buf, axis=0)[:target_tokens]
    print(
        f"  [{domain:7s}] {repo_id:32s} -> {merged.size / 1e6:6.2f}M tokens in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return merged


def _pack_to_seqs(tokens_1d: np.ndarray, seq_len: int) -> torch.Tensor:
    n_seq = tokens_1d.size // seq_len
    return torch.from_numpy(tokens_1d[: n_seq * seq_len].reshape(n_seq, seq_len).copy())


def main() -> None:
    ap = argparse.ArgumentParser(description="Pre-download Inkling-2-Mini-Base & build 4-domain pruning/healing packs")
    ap.add_argument("--work-dir", type=Path, default=Path("/teamspace/studios/this_studio/inkling2_prune_work"))
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--calib-seqs-per-domain", type=int, default=512, help="512x4 = 2048 calib seqs (2.1M tok)")
    ap.add_argument("--val-seqs-per-domain", type=int, default=64, help="64x4 = 256 val seqs (262K tok)")
    ap.add_argument("--heal-tokens-m", type=float, default=50.0, help="Total healing tokens (millions) across 4 domains")
    ap.add_argument("--skip-model-download", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    api = HfApi(token=token)
    rng = random.Random(args.seed)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    data_dir = args.work_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = args.work_dir / "_tmp"

    t_all = time.perf_counter()
    if not args.skip_model_download:
        print(f"=== [1/2] Pre-downloading {INKLING_MODEL}@{INKLING_REV[:10]} (~19 GB) ===", flush=True)
        snap = snapshot_download(
            repo_id=INKLING_MODEL,
            revision=INKLING_REV,
            token=token,
        )
        print(f"  Cached cleanly at: {snap} ({time.perf_counter() - t_all:.1f}s)", flush=True)

    print("\n=== [2/2] Building Balanced 4-Domain Calibration / Eval / Healing Packs ===", flush=True)
    tok = AutoTokenizer.from_pretrained(INKLING_MODEL, revision=INKLING_REV, token=token)

    calib_toks_per_dom = args.calib_seqs_per_domain * args.seq_len
    val_toks_per_dom = args.val_seqs_per_domain * args.seq_len
    heal_toks_per_dom = int((args.heal_tokens_m * 1e6) // 4)
    # Round heal tokens down to exact seq_len multiple
    heal_toks_per_dom = (heal_toks_per_dom // args.seq_len) * args.seq_len
    need_per_dom = val_toks_per_dom + calib_toks_per_dom + heal_toks_per_dom

    calib_parts: dict[str, torch.Tensor] = {}
    val_parts: dict[str, torch.Tensor] = {}
    heal_list: list[torch.Tensor] = []

    for dom, repo_id in DOMAIN_REPOS.items():
        arr = _collect_domain_tokens(
            api=api,
            tok=tok,
            domain=dom,
            repo_id=repo_id,
            target_tokens=need_per_dom,
            tmp_dir=tmp_dir,
            token=token,
            rng=rng,
        )
        # Strict non-overlapping split: val first, then calib, then heal
        v_end = val_toks_per_dom
        c_end = v_end + calib_toks_per_dom
        val_parts[dom] = _pack_to_seqs(arr[:v_end], args.seq_len)
        calib_parts[dom] = _pack_to_seqs(arr[v_end:c_end], args.seq_len)
        heal_list.append(_pack_to_seqs(arr[c_end:], args.seq_len))

    # Interleave calibration & healing sequences deterministically across all 4 domains
    calib_all = torch.cat([calib_parts[d] for d in DOMAIN_REPOS], dim=0)
    g = torch.Generator().manual_seed(args.seed)
    calib_all = calib_all[torch.randperm(calib_all.shape[0], generator=g)]

    heal_all = torch.cat(heal_list, dim=0)
    heal_all = heal_all[torch.randperm(heal_all.shape[0], generator=g)]

    torch.save({"tokens": calib_all, "by_domain": calib_parts, "seq_len": args.seq_len}, data_dir / "calib_tokens.pt")
    torch.save({"by_domain": val_parts, "seq_len": args.seq_len}, data_dir / "val_tokens.pt")
    torch.save({"tokens": heal_all, "seq_len": args.seq_len}, data_dir / "heal_tokens.pt")
    shutil.rmtree(tmp_dir, ignore_errors=True)

    print(
        f"\nREADY! Built all packs in {(time.perf_counter() - t_all) / 60:.2f}m:\n"
        f"  calib_tokens.pt : {tuple(calib_all.shape)} ({calib_all.numel() / 1e6:.2f}M tok)\n"
        f"  val_tokens.pt   : 4 domains x {args.val_seqs_per_domain} seqs ({val_toks_per_dom * 4 / 1e3:.0f}K tok)\n"
        f"  heal_tokens.pt  : {tuple(heal_all.shape)} ({heal_all.numel() / 1e6:.2f}M tok)",
        flush=True,
    )


if __name__ == "__main__":
    main()
