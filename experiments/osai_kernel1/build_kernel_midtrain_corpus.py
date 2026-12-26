"""Phase-1 Kernel & Systems Midtrain Corpus Builder (CPU-Only, Anti-Leakage Filtered).

Curates, AST-validates, deduplicates, and pre-tokenizes an ultra-high-density GPU Triton &
Systems Midtrain corpus directly on a CPU machine (zero GPU time burned!) using the exact
`EXP-0067` tokenizer:

  1. Production open-source Triton & GPU kernel repos (shallow git clone):
     - `triton-lang/triton` (tutorials, python/triton, python/triton_kernels)
     - `linkedin/Liger-Kernel` (production fused fwd+bwd RMSNorm/CE/SwiGLU/RoPE kernels)
     - `FlagOpen/FlagGems` (broad PyTorch op suite in Triton fwd+bwd)
     - `Dao-AILab/flash-attention` (`flash_attn/ops/triton` FlashAttention fwd+bwd)
     - `fla-org/flash-linear-attention` (`fla/ops` chunked scans, convs, linear attention)
     - `NVIDIA/cutlass` (`python/CuTeDSL` + docs for Hopper/Blackwell Tensor Core tiling)
  2. Clean non-sealed `model1-recipe` kernel sources (`packages/kernels/src/model1/kernels/`),
     enforced by a strict sealed-task leakage firewall so NONE of the 8 `sealed_model1`
     tasks appear in Midtrain.
  3. High-density Hopper/Blackwell (`sm_90`/`sm_100`/`sm_120`) Triton Engineering Primers
     + procedural `KernelFuzzer` spec & memory-traffic/autograd guides.
  4. Optional Wave-2 Code + Math Replay Anchor (`OSAILABS/model1-pretrain-{code,math}`,
     default ~20% token share) to prevent catastrophic forgetting of general reasoning.

Outputs flat `[N_seq, seq_len + 1]` `uint32`/`int32` PyTorch packs (`train_kernel_midtrain.pt`,
`val_kernel_midtrain.pt`, and `corpus_manifest.json`) ready for `train_kernel_midtrain.py`.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from model1.rl.envs.kernel_fuzzer import generate_fuzzed_kernel_tasks
from model1.rl.envs.kernel_tasks import list_kernel_tasks


@dataclass(frozen=True)
class RepoSource:
    name: str
    url: str
    include_subdirs: tuple[str, ...]
    extensions: tuple[str, ...] = (".py", ".md", ".rst")
    require_triton_keyword: bool = False
    weight_copies: int = 1


_KERNEL_REPOS: tuple[RepoSource, ...] = (
    RepoSource(
        name="triton",
        url="https://github.com/triton-lang/triton.git",
        include_subdirs=("python/tutorials", "python/triton_kernels", "python/triton/language", "python/triton/runtime", "docs"),
        extensions=(".py", ".rst", ".md"),
        weight_copies=2,
    ),
    RepoSource(
        name="liger_kernel",
        url="https://github.com/linkedin/Liger-Kernel.git",
        include_subdirs=("src/liger_kernel/ops", "src/liger_kernel/transformers"),
        extensions=(".py",),
        weight_copies=3,
    ),
    RepoSource(
        name="flaggems",
        url="https://github.com/FlagOpen/FlagGems.git",
        include_subdirs=("src/flag_gems/ops", "src/flag_gems/fused", "src/flag_gems/runtime/backend/_nvidia"),
        extensions=(".py",),
        weight_copies=1,
    ),
    RepoSource(
        name="unsloth_kernels",
        url="https://github.com/unslothai/unsloth.git",
        include_subdirs=("unsloth/kernels",),
        extensions=(".py",),
        require_triton_keyword=True,
        weight_copies=3,
    ),
    RepoSource(
        name="tritonbench",
        url="https://github.com/meta-pytorch/tritonbench.git",
        include_subdirs=("tritonbench/operators", "tritonbench/kernels"),
        extensions=(".py",),
        require_triton_keyword=True,
        weight_copies=2,
    ),
    RepoSource(
        name="sglang_triton",
        url="https://github.com/sgl-project/sglang.git",
        include_subdirs=(
            "python/sglang/srt/layers/attention/triton_ops",
            "python/sglang/srt/layers/moe/fused_moe_triton",
            "python/sglang/srt/layers/quantization",
        ),
        extensions=(".py",),
        require_triton_keyword=True,
        weight_copies=2,
    ),
    RepoSource(
        name="flash_attention_triton",
        url="https://github.com/Dao-AILab/flash-attention.git",
        include_subdirs=("flash_attn/ops/triton",),
        extensions=(".py",),
        weight_copies=3,
    ),
    RepoSource(
        name="flash_linear_attention",
        url="https://github.com/fla-org/flash-linear-attention.git",
        include_subdirs=("fla/ops",),
        extensions=(".py",),
        weight_copies=2,
    ),
    RepoSource(
        name="cutlass_cute",
        url="https://github.com/NVIDIA/cutlass.git",
        include_subdirs=("examples/python/CuTeDSL", "media/docs"),
        extensions=(".py", ".md"),
        weight_copies=1,
    ),
)

# Strict Anti-Goodhart leakage firewall — any file touching our 8 sealed_model1 tasks is excluded!
_SEALED_BLOCKLIST_SUBSTRINGS: tuple[str, ...] = (
    "sealed_dyn_short_conv_4tap",
    "sealed_message_gate_fused",
    "sealed_copy_pointer_fusion",
    "sealed_gqa_dkdv_reduce",
    "sealed_normuon_fused_row_apply",
    "sealed_rpb_rank16_toeplitz_bwd",
    "sealed_ekv_stage_norm_add",
    "sealed_sliding_rpb_sink_attn",
    "_fast_dyn_short_conv_4tap",
    "Inkling2LoopMessageGate",
    "flash_rpb_sink",
)

_SYSTEMS_PRIMERS: tuple[tuple[str, str], ...] = (
    (
        "primer_roofline_hopper_blackwell.md",
        """# GPU Triton Kernel Optimization Primer: Hopper (H100/H200 sm_90) & Blackwell (B200 sm_100 / sm_120)

## 1. Roofline First: Compute-Bound vs Memory-Bandwidth-Bound
Every GPU kernel optimization begins by computing **Arithmetic Intensity** (`AI = FLOPs / Bytes_Moved`):
- **H200 SXM (`sm_90`):** 989 TFLOPS BF16, 1979 TFLOPS FP8, **4800 GB/s HBM3e**, 132 SMs, 228 KB shared memory/SM.
  - Ridge point (BF16): `989e12 / 4.8e12 = 206 FLOPs/byte`.
- **H100 SXM (`sm_90`):** 989 TFLOPS BF16, 1979 TFLOPS FP8, **3350 GB/s HBM3**, 132 SMs, 228 KB shared memory/SM.
  - Ridge point (BF16): `295 FLOPs/byte`.
- **RTX PRO 6000 Blackwell (`sm_120`):** 504 TFLOPS BF16, 1008 TFLOPS FP8, **1792 GB/s GDDR7**, 188 SMs, 101.4 KB SMEM/SM.
  - Ridge point (BF16): `281 FLOPs/byte`.

### Practical Consequences
1. **L1/L2 ops (RMSNorm, LayerNorm, SwiGLU, RoPE, Softmax, ShortConv, Optimizer updates)** have `AI < 20 FLOPs/byte` — they are **100% memory-bandwidth-bound**.
   - Goal: **minimize HBM round-trips** (1 read + 1 write per tensor). Never materialize intermediate FP32 `[B, T, V]` or `[M, D]` buffers in HBM.
   - Use 128-bit vectorized coalesced loads along the innermost stride-1 dimension (`BLOCK_D >= 128`, power of 2).
   - Keep `n_spills == 0` (local memory register spills destroy memory-bound kernels!).
2. **L3 ops (Grouped GEMM, FlashAttention, Linear+Epilogue, Cut-Cross-Entropy)** have high `AI` when tiled in SRAM.
   - Use **L2-cache PID swizzling** (`GROUP_SIZE_M = 8`) so adjacent CTAs reuse A/B tiles from L2 instead of refetching from HBM.
   - Accumulate `tl.dot(a, b)` in `tl.float32`, fuse epilogues (residual add, bias, softcap, activation) directly inside SRAM registers before `tl.store`.
   - Tune `num_stages` (3-4 on Hopper/Blackwell with 228 KB SMEM; 2-3 when SMEM <= 101 KB) and `num_warps` (4 or 8).

## 2. Numerical Stability & Exact Backward Passes in FP32
- Always cast BF16/FP16 inputs to `tl.float32` before reductions (`sum`, `max`, `mean`, `rsqrt`), exponentials, and transcendentals.
- **Overflow-free `tanh(x)` and `sech^2(x)`:**
  ```python
  ax = tl.abs(x)
  e = tl.exp2((-2.0 * 1.4426950408889634) * ax)  # strictly in (0, 1], never overflows!
  den = 1.0 + e
  t = (1.0 - e) / den
  tanh_x = tl.where(x >= 0.0, t, -t)
  sech2_x = (4.0 * e) / (den * den)
  ```
- **Online Softmax / LogSumExp (FlashAttention-2 style):** track running `(m_i, l_i)` in FP32 using `tl.exp2((x - m_new) * LOG2E)`; update `acc = acc * alpha + tl.dot(p, v)`.
- **Backward Passes Without Atomics:**
  - For rowwise norms (`RMSNorm`/`LayerNorm`), save `inv_rms` (and `mean`) `[M]` from forward. Compute `dx` in 1 pass per row, and accumulate partial `dw` over `NUM_SMS` row chunks into `[NUM_SMS, D]` followed by a tiny deterministic reduction kernel (zero `tl.atomic_add` contention + 100% bitwise determinism!).
  - For RoPE backward, negate `sin` (`-sin`) — exact orthogonal transpose!
  - Always handle arbitrary strides via explicit `stride_0, stride_1, ...` arguments and `int64` pointer offsets (`row.to(tl.int64) * stride_row`) so non-contiguous and 4D-transposed tensors (`qkv.transpose(1, 2)`) never corrupt memory or overflow `int32` at large batch sizes!
- **Boundary Masking:** Always guard both `tl.load(..., mask=m, other=0.0)` and `tl.store(..., mask=m)` on non-power-of-2 shapes. For `max` reductions, pass `other=-float('inf')` so masked lanes never distort row maxima.
""",
    ),
    (
        "primer_triton_autograd_patterns.md",
        """# Production PyTorch + Triton Autograd & Custom-Op Integration Guide

## Pattern 1: Clean `torch.autograd.Function` with Stride Safety
```python
import torch
import triton
import triton.language as tl

@triton.jit
def _fused_res_rmsnorm_fwd(
    x_ptr, r_ptr, w_ptr, y_ptr, h_ptr, inv_ptr,
    sx0, sr0, sy0, sh0,
    D: tl.constexpr, EPS: tl.constexpr, BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    m = cols < D
    x = tl.load(x_ptr + row * sx0 + cols, mask=m, other=0.0).to(tl.float32)
    r = tl.load(r_ptr + row * sr0 + cols, mask=m, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=m, other=0.0).to(tl.float32)
    h = x + r
    mean_sq = tl.sum(h * h, axis=0) / D
    inv = tl.rsqrt(mean_sq + EPS)
    y = h * inv * w
    tl.store(h_ptr + row * sh0 + cols, h.to(h_ptr.dtype.element_ty), mask=m)
    tl.store(y_ptr + row * sy0 + cols, y.to(y_ptr.dtype.element_ty), mask=m)
    tl.store(inv_ptr + row, inv)
```
Key invariants verified by `KernelGym`:
1. Never mutate `x`, `r`, or `w` in-place; allocate fresh output tensors (`torch.empty`).
2. Check inner stride: `xc = x if x.stride(-1) == 1 else x.contiguous()`, while preserving outer non-contiguous strides via `xc.stride(0)`.
3. Cast `program_id(0)` to `tl.int64` before multiplying by `stride` to prevent 32-bit offset wraparound.
4. Keep `D` / `BLOCK_D` annotated with `: tl.constexpr` and avoid passing dynamic batch/sequence lengths `M` as `tl.constexpr` (prevents JIT recompile traps!).
""",
    ),
)


def _is_sealed_leak(path_str: str, text: str) -> bool:
    low_p = path_str.lower()
    if "kernel_tasks.py" in low_p or "sealed_" in low_p:
        return True
    return any(bad in text for bad in _SEALED_BLOCKLIST_SUBSTRINGS)


def _clone_or_update_repo(repo: RepoSource, clone_root: Path) -> Path | None:
    dst = clone_root / repo.name
    if dst.exists() and (dst / ".git").exists():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["git", "clone", "--depth", "1", "--filter=blob:none", repo.url, str(dst)]
    print(f"  [CLONE] {repo.name} <- {repo.url}", flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        print(f"  [WARN] Failed to clone {repo.name}: {res.stderr[-300:]}", flush=True)
        return None
    return dst


def _collect_repo_documents(repo: RepoSource, repo_dir: Path) -> list[tuple[str, str, int]]:
    docs: list[tuple[str, str, int]] = []
    for sub in repo.include_subdirs:
        base = repo_dir / sub
        if not base.exists():
            continue
        for fp in sorted(base.rglob("*")):
            if not fp.is_file() or fp.suffix.lower() not in repo.extensions:
                continue
            rel = fp.relative_to(repo_dir).as_posix()
            # Skip tiny stubs, __init__, or huge auto-generated blobs
            if fp.name == "__init__.py" or fp.stat().st_size < 250 or fp.stat().st_size > 250_000:
                continue
            try:
                raw = fp.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            if _is_sealed_leak(rel, raw):
                continue
            if fp.suffix == ".py":
                try:
                    ast.parse(raw)
                except SyntaxError:
                    continue
                if repo.require_triton_keyword and "triton" not in raw:
                    continue
            header = f"# File: {repo.name}/{rel}\n"
            docs.append((f"{repo.name}/{rel}", header + raw.strip(), repo.weight_copies))
    return docs


def _collect_local_model1_kernels(repo_root: Path) -> list[tuple[str, str, int]]:
    docs: list[tuple[str, str, int]] = []
    kdir = repo_root / "packages" / "kernels" / "src" / "model1" / "kernels"
    if not kdir.exists():
        return docs
    for fp in sorted(kdir.rglob("*.py")):
        if fp.name == "__init__.py" or fp.stat().st_size < 200:
            continue
        raw = fp.read_text(encoding="utf-8", errors="ignore")
        rel = fp.relative_to(repo_root).as_posix()
        if _is_sealed_leak(rel, raw):
            continue
        try:
            ast.parse(raw)
        except SyntaxError:
            continue
        docs.append((f"model1/{rel}", f"# File: {rel}\n{raw.strip()}", 2))
    return docs


def _build_fuzzer_spec_docs(n_tasks: int, seed: int) -> list[tuple[str, str, int]]:
    """Build clean specification + roofline analysis docs from procedural non-sealed tasks."""
    docs: list[tuple[str, str, int]] = []
    tasks = generate_fuzzed_kernel_tasks(n_tasks, seed=seed)
    for t in tasks:
        doc = (
            f"# Triton Kernel Specification [{t.task_id}] ({t.tier})\n"
            f"# Name: {t.name}\n"
            f"# Objective: {t.description}\n"
            f"# Benchmark Shape: {t.bench_shape} | dtype: {t.dtype} | require_backward: {t.require_backward}\n"
            f"# Optimization Guidance: {t.hints}\n\n"
            f"{t.reference_code.strip()}\n"
        )
        docs.append((f"fuzzer/{t.task_id}", doc, 1))
    return docs


def _stream_wave2_replay_docs(
    *,
    target_tokens: int,
    tok: Any,
    seed: int,
    token: str | None,
) -> list[str]:
    """Stream clean OSAILABS Wave-2 code + math documents as an anti-forgetting replay anchor."""
    if target_tokens <= 0:
        return []
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(token=token)
    rng = random.Random(seed)
    replay_texts: list[str] = []
    est_tokens = 0
    for repo_id in ("OSAILABS/model1-pretrain-code", "OSAILABS/model1-pretrain-math"):
        per_dom_target = target_tokens // 2
        dom_toks = 0
        try:
            files = [f for f in api.list_repo_files(repo_id=repo_id, repo_type="dataset") if f.endswith(".parquet") and f.startswith("data/")]
        except Exception as exc:
            print(f"  [WARN] Could not list {repo_id}: {exc}", flush=True)
            continue
        # Reserve last shard per group identically to train_cpt_inkling2.py (zero eval leakage!)
        by_grp: dict[str, list[str]] = {}
        for f in sorted(files):
            by_grp.setdefault("/".join(f.split("/")[:-1]), []).append(f)
        train_files: list[str] = []
        for fl in by_grp.values():
            train_files.extend(fl[:-1] if len(fl) >= 2 else fl)
        rng.shuffle(train_files)
        for sf in train_files:
            if dom_toks >= per_dom_target:
                break
            try:
                lp = hf_hub_download(repo_id=repo_id, filename=sf, repo_type="dataset", token=token)
                tbl = pq.read_table(lp, columns=["text"])
                texts = tbl["text"].to_pylist()
            except Exception:
                continue
            rng.shuffle(texts)
            for txt in texts:
                if not txt:
                    continue
                s = str(txt).strip()
                if len(s) < 200 or len(s) > 40_000:
                    continue
                if _is_sealed_leak("wave2", s):
                    continue
                n_tok = max(1, len(s) // 4)
                replay_texts.append(s)
                dom_toks += n_tok
                est_tokens += n_tok
                if dom_toks >= per_dom_target:
                    break
        print(f"  [REPLAY] {repo_id}: ~{dom_toks / 1e6:.2f}M est tokens collected", flush=True)
    return replay_texts


def _pack_token_ids(
    docs_tokens: list[list[int]],
    *,
    seq_len: int,
    eos_id: int,
    rng: random.Random,
) -> torch.Tensor:
    order = list(range(len(docs_tokens)))
    rng.shuffle(order)
    flat: list[int] = []
    for idx in order:
        flat.extend(docs_tokens[idx])
        flat.append(eos_id)
    chunk = seq_len
    n_seq = len(flat) // chunk
    if n_seq == 0:
        return torch.empty((0, chunk), dtype=torch.int32)
    arr = torch.tensor(flat[: n_seq * chunk], dtype=torch.int32).view(n_seq, chunk)
    return arr


def main() -> None:
    ap = argparse.ArgumentParser(description="Build & pre-tokenize Phase-1 OSAI-Kernel-1 Midtrain corpus on CPU")
    ap.add_argument("--ckpt-dir", type=Path, required=True, help="Path to EXP-0067 checkpoint dir (for tokenizer)")
    ap.add_argument("--out-dir", type=Path, default=Path.home() / "data" / "kernel_midtrain")
    ap.add_argument("--clone-dir", type=Path, default=Path.home() / "data" / "kernel_repos")
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--fuzzer-docs", type=int, default=400)
    ap.add_argument("--replay-tokens-m", type=float, default=6.0, help="Wave-2 code+math replay anchor in millions of tokens")
    ap.add_argument("--skip-replay", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.ckpt_dir)
    eos_id = int(tok.eos_token_id if tok.eos_token_id is not None else 0)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    # Sanity-verify sealed task IDs are all in blocklist
    sealed_ids = [t.task_id for t in list_kernel_tasks(split="sealed_model1")]
    for sid in sealed_ids:
        assert sid in _SEALED_BLOCKLIST_SUBSTRINGS, f"Sealed task {sid} missing from blocklist!"

    print("=== Phase-1 Kernel & Systems Midtrain Corpus Curation ===", flush=True)
    raw_docs: list[tuple[str, str, int, str]] = []  # (key, text, copies, source)

    # 1. Production open-source Triton/GPU repos
    for repo in _KERNEL_REPOS:
        rdir = _clone_or_update_repo(repo, args.clone_dir)
        if rdir is None:
            continue
        rdocs = _collect_repo_documents(repo, rdir)
        print(f"  [SOURCE] {repo.name:24s}: {len(rdocs):4d} AST-clean files (weight={repo.weight_copies}x)", flush=True)
        for k, txt, w in rdocs:
            raw_docs.append((k, txt, w, repo.name))

    # 2. Clean non-sealed local model1 kernels
    local_docs = _collect_local_model1_kernels(args.repo_root)
    print(f"  [SOURCE] {'model1_kernels':24s}: {len(local_docs):4d} non-sealed files", flush=True)
    for k, txt, w in local_docs:
        raw_docs.append((k, txt, w, "model1_kernels"))

    # 3. Primers + procedural KernelFuzzer specs (always train-only)
    for pname, ptxt in _SYSTEMS_PRIMERS:
        raw_docs.append((f"primer/{pname}", ptxt.strip(), 4, "systems_primer"))
    for k, txt, w in _build_fuzzer_spec_docs(args.fuzzer_docs, seed=args.seed):
        raw_docs.append((k, txt, w, "kernel_fuzzer"))

    # Exact SHA-256 content dedup + deterministic 5% holdout on real repo files
    seen_hashes: set[str] = set()
    train_texts: list[tuple[str, int, str]] = []
    val_texts: list[tuple[str, str]] = []

    for key, txt, copies, src in raw_docs:
        h = hashlib.sha256(txt.encode("utf-8")).hexdigest()
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        # Deterministic holdout strictly on real kernel code repos (never primers/fuzzer)
        key_bucket = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) / float(0xFFFFFFFF)
        if src not in ("systems_primer", "kernel_fuzzer") and key_bucket < args.val_frac:
            val_texts.append((txt, src))
        else:
            train_texts.append((txt, copies, src))

    # 4. Tokenize kernel train + val documents
    print(f"\nTokenizing {len(train_texts)} unique kernel train docs + {len(val_texts)} held-out val docs...", flush=True)
    train_tok_lists: list[list[int]] = []
    source_tok_counts: dict[str, int] = {}
    train_kernel_bytes = 0
    train_kernel_tokens = 0
    for txt, copies, src in train_texts:
        ids = tok.encode(txt, add_special_tokens=False)
        if len(ids) < 32:
            continue
        for _ in range(copies):
            train_tok_lists.append(ids)
            source_tok_counts[src] = source_tok_counts.get(src, 0) + len(ids)
            train_kernel_tokens += len(ids)
            train_kernel_bytes += len(txt.encode("utf-8"))

    val_tok_lists: list[list[int]] = []
    val_bytes = 0
    val_tokens = 0
    for txt, _src in val_texts:
        ids = tok.encode(txt, add_special_tokens=False)
        if len(ids) < 32:
            continue
        val_tok_lists.append(ids)
        val_tokens += len(ids)
        val_bytes += len(txt.encode("utf-8"))

    # 5. Wave-2 code + math anti-forgetting replay anchor
    if not args.skip_replay and args.replay_tokens_m > 0:
        replay_target = int(args.replay_tokens_m * 1_000_000)
        replay_docs = _stream_wave2_replay_docs(
            target_tokens=replay_target, tok=tok, seed=args.seed, token=token
        )
        rep_toks = 0
        for rtxt in replay_docs:
            ids = tok.encode(rtxt, add_special_tokens=False)
            if len(ids) >= 32:
                train_tok_lists.append(ids)
                rep_toks += len(ids)
        source_tok_counts["wave2_code_math_replay"] = rep_toks

    rng = random.Random(args.seed)
    train_pack = _pack_token_ids(train_tok_lists, seq_len=args.seq_len, eos_id=eos_id, rng=rng)
    val_pack = _pack_token_ids(val_tok_lists, seq_len=args.seq_len, eos_id=eos_id, rng=random.Random(args.seed + 1))

    train_bpt = train_kernel_bytes / max(1, train_kernel_tokens)
    val_bpt = val_bytes / max(1, val_tokens)

    train_pt = args.out_dir / f"train_kernel_midtrain_s{args.seq_len}.pt"
    val_pt = args.out_dir / f"val_kernel_midtrain_s{args.seq_len}.pt"
    manifest_p = args.out_dir / "corpus_manifest.json"

    torch.save(
        {
            "tokens": train_pack,
            "seq_len": args.seq_len,
            "bytes_per_token": train_bpt,
            "source_token_counts": source_tok_counts,
        },
        train_pt,
    )
    torch.save(
        {
            "tokens": val_pack,
            "seq_len": args.seq_len,
            "bytes_per_token": val_bpt,
            "n_val_docs": len(val_tok_lists),
        },
        val_pt,
    )
    manifest: dict[str, Any] = {
        "seq_len": args.seq_len,
        "train_seqs": int(train_pack.shape[0]),
        "train_total_tokens": int(train_pack.shape[0] * args.seq_len),
        "val_seqs": int(val_pack.shape[0]),
        "val_total_tokens": int(val_pack.shape[0] * args.seq_len),
        "kernel_bytes_per_token": round(train_bpt, 4),
        "val_bytes_per_token": round(val_bpt, 4),
        "source_token_counts": source_tok_counts,
        "sealed_firewall_ids": sealed_ids,
        "train_pt": str(train_pt),
        "val_pt": str(val_pt),
    }
    manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n=== KERNEL MIDTRAIN CORPUS READY ===", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
