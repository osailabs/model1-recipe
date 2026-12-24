"""High-throughput GPU streaming Hugging Face curator & provenance publisher for OSAI Labs.

Supports BOTH:
  1. `OSAILABS/model1-quality-classifier-v4` (`INPUT_MODE="utf8_bytes"`): Zero-BPE UTF-8 byte
     streaming + fullgraph `torch.compile` + Anti-Slop filtering (40M-55M+ tok-eq/s on Blackwell).
  2. `OSAILABS/model1-quality-classifier-v1` (`CompressNet-v3`, BPE mode): GIL-free
     `ProcessPoolExecutor` `tiktoken` (50M+ tok/s CPU) + zero-host-sync fullgraph `torch.compile`
     (26M-36M tok/s GPU, exact weight parity).

Streams `.parquet`, `.jsonl`, `.ndjson`, `.json.gz`, `.jsonl.gz`, `.jsonl.zst` shards with
parallel HF prefetching, deterministic 1% eval holdout before scoring, BLAKE2b dedup, async Zstd
Parquet writing, interleaved multi-domain recipe execution, `--skip-completed` resume, tamper-evident
hash-chained provenance ledgers, and incremental publishing to `https://huggingface.co/OSAILABS`.

Usage:
    python tools/curate_osailabs_hf.py \\
        --recipe recipes/data/osailabs_wave2_balance.yaml \\
        --work-dir /content/osai_curate \\
        --gpu-bs 1024 --workers 16 --publish --clean-after-source --skip-completed
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import fnmatch
import gzip
import hashlib
import importlib
import importlib.util
import io
import json
import os
import queue
import shutil
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from model1.common.manifest import DataManifest, ShardEntry
from model1.data.hf_publish import (
    HFCurationRecipe,
    HFUpstreamSource,
    build_hf_dataset_card,
    extract_row_text_and_meta,
    format_messages_plain,
)
from model1.data.provenance import (
    ArtifactRef,
    ModelRef,
    ProvenanceLedger,
    ProvenanceStage,
    make_provenance_record,
    sha256_file,
)

# Exact 17-column schema shared seamlessly across Wave-1 & Wave-2 HF repos.
CURATED_SCHEMA = pa.schema(
    [
        ("doc_id", pa.string()),
        ("source_slug", pa.string()),
        ("upstream_repo", pa.string()),
        ("upstream_revision", pa.string()),
        ("license", pa.string()),
        ("quality_tier", pa.string()),
        ("text", pa.string()),
        ("data_value", pa.float32()),
        ("edu_score", pa.float32()),
        ("nll", pa.float32()),
        ("ic_drop", pa.float32()),
        ("p_gold", pa.float32()),
        ("p_trivia", pa.float32()),
        ("boil_patch_frac", pa.float32()),
        ("regime", pa.string()),
        ("n_chars", pa.int32()),
        ("tok_len", pa.int32()),
    ]
)

# Worker-process globals for GIL-free tiktoken ProcessPoolExecutor (v1/v3 mode)
_PROC_ENC: Any = None
_PROC_PAD_ID: int = 248044


def _init_tiktoken_worker(model_dir: str, mod_path: str, pad_id: int) -> None:
    global _PROC_ENC, _PROC_PAD_ID
    _PROC_PAD_ID = pad_id
    spec = importlib.util.spec_from_file_location("osailabs_qc_worker", mod_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load classifier module in worker from {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _PROC_ENC = mod.load_tiktoken_encoder(model_dir)


def _proc_tokenize_texts(
    texts: list[str],
) -> tuple[list[tuple[int, np.ndarray, np.ndarray, list[int]]], int]:
    """ProcessPool worker: encode `texts` with Rust tiktoken (zero GIL!) & bucket into 512/768/1024."""
    clipped = [t[:6500] for t in texts]
    encoded = _PROC_ENC.encode_ordinary_batch(clipped, num_threads=1)
    buckets: dict[int, tuple[list[list[int]], list[int], list[int]]] = {
        512: ([], [], []),
        768: ([], [], []),
        1024: ([], [], []),
    }
    n_short = 0
    pad_id = _PROC_PAD_ID
    for idx, toks in enumerate(encoded):
        tok_len = min(len(toks), 1024)
        if tok_len < 64:
            n_short += 1
            continue
        b_len = 512 if tok_len <= 512 else (768 if tok_len <= 768 else 1024)
        buckets[b_len][0].append(toks[:tok_len] + [pad_id] * (b_len - tok_len))
        buckets[b_len][1].append(tok_len)
        buckets[b_len][2].append(idx)

    out: list[tuple[int, np.ndarray, np.ndarray, list[int]]] = []
    for b_len in (512, 768, 1024):
        rows, lens, idxs = buckets[b_len]
        if rows:
            out.append(
                (b_len, np.asarray(rows, dtype=np.int32), np.asarray(lens, dtype=np.int32), idxs)
            )
    return out, n_short


def _pack_utf8_record_batch(
    records: list[tuple[str, str, str]],
    *,
    buckets: tuple[int, ...] = (1024, 2048, 4096),
    min_bytes: int = 200,
    max_bytes: int = 4096,
) -> tuple[list[tuple[int, np.ndarray, np.ndarray, list[tuple[str, str, str]]]], int]:
    """Ultra-fast zero-BPE UTF-8 byte bucketing for Classifier v4 (>140M tok-eq/s per thread!)."""
    by_b: dict[int, tuple[list[bytes], list[int], list[tuple[str, str, str]]]] = {
        b: ([], [], []) for b in buckets
    }
    n_short = 0
    b_sorted = sorted(buckets)
    b_max = b_sorted[-1]
    for rec in records:
        raw = rec[1][: max_bytes + 512].encode("utf-8", errors="ignore")
        blen = min(len(raw), max_bytes)
        if blen < min_bytes:
            n_short += 1
            continue
        chosen = b_max
        for b_lim in b_sorted:
            if blen <= b_lim:
                chosen = b_lim
                break
        by_b[chosen][0].append(raw[:blen])
        by_b[chosen][1].append(blen)
        by_b[chosen][2].append(rec)

    out: list[tuple[int, np.ndarray, np.ndarray, list[tuple[str, str, str]]]] = []
    for b_lim in b_sorted:
        chunks, lens, meta = by_b[b_lim]
        if not chunks:
            continue
        arr = np.zeros((len(chunks), b_lim), dtype=np.uint8)
        for row_i, raw_b in enumerate(chunks):
            arr[row_i, : len(raw_b)] = np.frombuffer(raw_b, dtype=np.uint8)
        out.append((b_lim, arr, np.asarray(lens, dtype=np.int32), meta))
    return out, n_short


def _is_eval_holdout(doc_id: str, holdout_mod: int) -> bool:
    if holdout_mod <= 0:
        return False
    digest = hashlib.blake2b(doc_id.encode("utf-8", errors="ignore"), digest_size=8).digest()
    return (int.from_bytes(digest, "little") % holdout_mod) == 0


def _iter_jsonl_stream(
    fh: Any, source: HFUpstreamSource, start_idx: int
) -> Iterator[tuple[str, str, str]]:
    idx = start_idx
    for line in fh:
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            yield extract_row_text_and_meta(obj, source, idx)
            idx += 1


def _iter_fast_file_records(
    path: Path, source: HFUpstreamSource, start_idx: int
) -> Iterator[tuple[str, str, str]]:
    """Fast columnar Parquet / streaming JSONL / `.json.gz` / `.jsonl.zst` extractor."""
    name_l = path.name.lower()
    idx = start_idx
    if name_l.endswith(".parquet"):
        pf = pq.ParquetFile(path)
        avail = set(pf.schema_arrow.names)
        wanted = [
            c
            for c in (
                source.doc_id_column,
                "id",
                "doc_id",
                source.text_column,
                source.messages_column,
                source.license_column,
                "problem",
                "solution",
                "expected_answer",
                "question",
                "answer",
                "prompt",
                "response",
            )
            if c in avail
        ]
        cols = list(dict.fromkeys(wanted)) or list(pf.schema_arrow.names)

        has_direct_text = source.text_column in cols
        has_direct_msgs = (not has_direct_text) and (source.messages_column in cols)
        id_col = (
            source.doc_id_column
            if source.doc_id_column in cols
            else ("id" if "id" in cols else ("doc_id" if "doc_id" in cols else None))
        )
        lic_col = source.license_column if source.license_column in cols else None

        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=cols)
            n_rows = tbl.num_rows
            if has_direct_text or has_direct_msgs:
                ids_c = tbl.column(id_col).to_pylist() if id_col else [None] * n_rows
                lics_c = tbl.column(lic_col).to_pylist() if lic_col else [None] * n_rows
                body_c = (
                    tbl.column(source.text_column).to_pylist()
                    if has_direct_text
                    else tbl.column(source.messages_column).to_pylist()
                )
                for raw_id, raw_body, raw_lic in zip(ids_c, body_c, lics_c, strict=True):
                    doc_id = (
                        str(raw_id).strip()
                        if raw_id is not None and str(raw_id).strip()
                        else f"{source.source_slug}:{idx}"
                    )
                    idx += 1
                    if isinstance(raw_lic, list):
                        lic = (
                            ",".join(str(x).strip() for x in raw_lic if str(x).strip())
                            or source.default_license
                        )
                    elif raw_lic is not None and str(raw_lic).strip():
                        lic = str(raw_lic).strip()
                    else:
                        lic = source.default_license
                    text = (
                        str(raw_body).strip()
                        if (has_direct_text and raw_body)
                        else (format_messages_plain(raw_body) if raw_body else "")
                    )
                    yield doc_id, text, lic
            else:
                col_lists = {c: tbl.column(c).to_pylist() for c in cols}
                for i in range(n_rows):
                    row = {c: col_lists[c][i] for c in cols}
                    yield extract_row_text_and_meta(row, source, idx)
                    idx += 1
    elif name_l.endswith((".jsonl", ".ndjson", ".json")):
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            yield from _iter_jsonl_stream(f, source, idx)
    elif name_l.endswith((".jsonl.gz", ".json.gz", ".ndjson.gz")):
        with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
            yield from _iter_jsonl_stream(f, source, idx)
    elif name_l.endswith((".jsonl.zst", ".json.zst", ".ndjson.zst")):
        zstd = importlib.import_module("zstandard")
        with path.open("rb") as raw_f:
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(raw_f) as reader:
                text_stream = io.TextIOWrapper(reader, encoding="utf-8", errors="ignore")
                yield from _iter_jsonl_stream(text_stream, source, idx)
    else:
        raise ValueError(f"Unsupported upstream shard format: {path}")


def _build_v1_zero_sync_predict(classifier_mod: Any, model: Any) -> Any:
    """Wrap `QualityClassifierV1` (`CompressNet-v3`) in a zero-host-sync fullgraph-compilable fn."""
    torch = importlib.import_module("torch")
    F = importlib.import_module("torch.nn.functional")

    @torch.no_grad()
    def _predict_v1_nosync(
        input_ids: Any, valid_lens: Any, use_mask: bool
    ) -> tuple[Any, Any, Any, Any, Any]:
        _b_size, seq_len = input_ids.shape
        device = input_ids.device
        ids = input_ids.long()
        idx_a = ids & (model.n_buckets - 1)
        idx_b = ((ids * 2654435761) >> 12) & (model.n_buckets - 1)
        x = torch.cat([model.emb_a(idx_a), model.emb_b(idx_b)], dim=-1)
        if use_mask:
            pos_t = torch.arange(seq_len, device=device).unsqueeze(0)
            x = x * (pos_t < valid_lens.unsqueeze(1)).unsqueeze(-1).to(x.dtype)
        xt = x.transpose(1, 2)
        h1 = F.silu(torch.cat([model.conv_k3(xt), model.conv_k7(xt), model.conv_k15(xt)], dim=1))
        h = model.stem_norm(F.silu(model.conv_s2(h1)).transpose(1, 2))
        n_patches = h.size(1)
        patch_lens = ((valid_lens.long() + 7) // 8).clamp(min=4, max=n_patches)
        pos_p = torch.arange(n_patches, device=device).unsqueeze(0)
        p_mask = pos_p < patch_lens.unsqueeze(1)
        sdpa_mask = p_mask[:, None, None, :] if use_mask else None
        cos, sin = classifier_mod._precompute_rope_1d(n_patches, model.head_dim, device=device)
        v0 = None
        for blk in model.blocks:
            h, v0 = blk(h, v0, sdpa_mask, cos, sin)
        h = model.final_norm(h)
        patch_pred = F.softplus(model.patch_head(h).float())
        pnll, pent = patch_pred[:, :, 0], patch_pred[:, :, 1]
        pm_f = p_mask.float()
        pm_f3 = pm_f.unsqueeze(-1)
        p_cnt = pm_f.sum(dim=1).clamp(min=1.0)
        p_cnt3 = p_cnt.unsqueeze(-1)
        m_all = (h * pm_f3).sum(dim=1) / p_cnt3
        s_all = ((((h - m_all.unsqueeze(1)) ** 2) * pm_f3).sum(dim=1) / p_cnt3 + 1e-5).sqrt()
        q_sz = (patch_lens // 4).clamp(min=1).unsqueeze(1)
        m_q1 = (pos_p < q_sz).float()
        m_q4 = ((pos_p >= (patch_lens.unsqueeze(1) - q_sz)) & p_mask).float()
        m_q1_h = (h * m_q1.unsqueeze(-1)).sum(dim=1) / m_q1.sum(dim=1, keepdim=True).clamp(min=1.0)
        m_q4_h = (h * m_q4.unsqueeze(-1)).sum(dim=1) / m_q4.sum(dim=1, keepdim=True).clamp(min=1.0)
        p_nll_mean = (pnll * pm_f).sum(dim=1) / p_cnt
        p_nll_q1 = (pnll * m_q1).sum(dim=1) / m_q1.sum(dim=1).clamp(min=1.0)
        p_nll_q4 = (pnll * m_q4).sum(dim=1) / m_q4.sum(dim=1).clamp(min=1.0)
        p_ic_drop = p_nll_q1 - p_nll_q4
        p_ent_mean = (pent * pm_f).sum(dim=1) / p_cnt
        p_ent_std = ((((pent - p_ent_mean.unsqueeze(1)) ** 2) * pm_f).sum(dim=1) / p_cnt + 1e-5).sqrt()
        p_nll_std = ((((pnll - p_nll_mean.unsqueeze(1)) ** 2) * pm_f).sum(dim=1) / p_cnt + 1e-5).sqrt()
        patch_sum = torch.stack(
            [p_nll_mean, p_ic_drop, p_ent_mean, p_ent_std, p_nll_std, p_nll_q4], dim=-1
        )
        seq_stats = classifier_mod.compute_seq_stats(input_ids, valid_lens)
        s_feat = model.stats_proj(seq_stats.to(h.dtype))
        pooled = torch.cat(
            [m_all, s_all, m_q1_h, m_q4_h, m_q4_h - m_q1_h, s_feat, patch_sum.to(h.dtype)], dim=-1
        )
        feat = model.shared_head(pooled)
        raw_res = model.reg_head(feat).float()
        base_anchor = torch.zeros_like(raw_res)
        base_anchor[:, 0] = (p_nll_mean - model.y_mean[0]) / model.y_std[0]
        base_anchor[:, 1] = (p_ic_drop - model.y_mean[1]) / model.y_std[1]
        base_anchor[:, 2] = (p_ent_mean - model.y_mean[2]) / model.y_std[2]
        base_anchor[:, 3] = (p_ent_std - model.y_mean[3]) / model.y_std[3]
        pred_norm = base_anchor + raw_res
        pred_raw = pred_norm * model.y_std + model.y_mean
        reg_probs = F.softmax(model.cls_head(feat).float(), dim=-1)
        pred_edu = 5.0 * torch.sigmoid(model.edu_head(feat).float().squeeze(-1))
        ct_probs = F.softmax(model.ctype_head(feat).float(), dim=-1)
        return pred_raw, reg_probs, pred_edu, ct_probs, patch_pred

    return _predict_v1_nosync


def _load_classifier(
    *,
    repo_id: str,
    revision: str,
    local_dir: Path | None,
    device: str,
    token: str | None,
    use_compile: bool,
) -> tuple[Any, Any, Any, Any, dict[str, Any], dict[str, str], Path, Path]:
    """Load classifier from HF Hub or local directory and prepare compiled fast-path predictor."""
    torch = importlib.import_module("torch")
    if local_dir is not None:
        mod_path = local_dir / "modeling_quality_classifier.py"
        if not mod_path.exists():
            mod_path = local_dir / "modeling_quality_classifier_v4.py"
        spec = importlib.util.spec_from_file_location("osailabs_quality_classifier", mod_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to load local classifier module from {mod_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        model, cfg = mod.load_from_local_dir(local_dir, device=device)
        enc = None if getattr(mod, "INPUT_MODE", "tiktoken") == "utf8_bytes" else mod.load_tiktoken_encoder(local_dir)
        prov = {
            "repo_id": repo_id,
            "revision": "local",
            "weights_sha256": sha256_file(local_dir / "model.safetensors"),
            "input_mode": getattr(mod, "INPUT_MODE", "tiktoken"),
        }
        model_dir = local_dir
    else:
        hf_hub = importlib.import_module("huggingface_hub")
        api = hf_hub.HfApi(token=token)
        info = api.model_info(repo_id, revision=revision)
        resolved_sha = str(info.sha or revision or "main")
        model_dir = Path(
            hf_hub.snapshot_download(repo_id=repo_id, revision=resolved_sha, token=token)
        )
        mod_path = model_dir / "modeling_quality_classifier.py"
        spec = importlib.util.spec_from_file_location("osailabs_quality_classifier", mod_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to load classifier module from {mod_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        model, enc, cfg, prov = mod.load_from_hf(
            repo_id=repo_id,
            revision=resolved_sha,
            device=device,
            token=token,
        )

    input_mode = getattr(mod, "INPUT_MODE", "tiktoken")
    use_cuda = device.startswith("cuda")

    if input_mode == "utf8_bytes":
        pred_fn = model.predict_all
        if use_compile and use_cuda:
            pred_fn = torch.compile(model.predict_all, mode="default", fullgraph=True)
    else:
        raw_fn = _build_v1_zero_sync_predict(mod, model)
        pred_fn = torch.compile(raw_fn, mode="default", fullgraph=True) if (use_compile and use_cuda) else raw_fn

    return mod, model, pred_fn, enc, cfg, prov, model_dir, mod_path


def _write_parquet_atomic(buf_snapshot: dict[str, list[Any]], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".parquet.tmp")
    pq.write_table(
        pa.table(buf_snapshot, schema=CURATED_SCHEMA),
        tmp,
        compression="zstd",
        compression_level=3,
    )
    tmp.replace(out_path)
    return out_path


def _tokenize_bucket_batch_threaded(
    enc: Any,
    pad_id: int,
    records: list[tuple[str, str, str]],
) -> tuple[list[tuple[int, np.ndarray, np.ndarray, list[tuple[str, str, str]]]], int]:
    """Fallback threaded `tiktoken` tokenizer (used only when `--workers 1` or on CPU tests)."""
    encoded = enc.encode_ordinary_batch([r[1][:6500] for r in records], num_threads=1)
    buckets: dict[int, tuple[list[list[int]], list[int], list[tuple[str, str, str]]]] = {
        512: ([], [], []),
        768: ([], [], []),
        1024: ([], [], []),
    }
    n_short = 0
    for rec, toks in zip(records, encoded, strict=True):
        tok_len = min(len(toks), 1024)
        if tok_len < 64:
            n_short += 1
            continue
        b_len = 512 if tok_len <= 512 else (768 if tok_len <= 768 else 1024)
        buckets[b_len][0].append(toks[:tok_len] + [pad_id] * (b_len - tok_len))
        buckets[b_len][1].append(tok_len)
        buckets[b_len][2].append(rec)

    out: list[tuple[int, np.ndarray, np.ndarray, list[tuple[str, str, str]]]] = []
    for b_len in (512, 768, 1024):
        rows, lens, meta = buckets[b_len]
        if rows:
            out.append(
                (b_len, np.asarray(rows, dtype=np.int32), np.asarray(lens, dtype=np.int32), meta)
            )
    return out, n_short


def curate_upstream_source(
    *,
    source: HFUpstreamSource,
    recipe: HFCurationRecipe,
    classifier_mod: Any,
    pred_fn: Any,
    enc: Any,
    proc_pool: concurrent.futures.ProcessPoolExecutor | None,
    classifier_prov: dict[str, str],
    repo_stage_dir: Path,
    tmp_cache_dir: Path,
    token: str | None,
    device: str,
    gpu_bs: int,
    n_workers: int,
    max_shards_override: int | None,
    prefetch_threads: int = 2,
) -> tuple[dict[str, Any], list[ArtifactRef], list[ArtifactRef], list[ShardEntry]]:
    """Stream one upstream HF source with parallel shard prefetch + fast CPU/GPU scoring + async Parquet write."""
    torch = importlib.import_module("torch")
    hf_hub = importlib.import_module("huggingface_hub")
    api = hf_hub.HfApi(token=token)

    input_mode = getattr(classifier_mod, "INPUT_MODE", "tiktoken")
    is_byte_mode = input_mode == "utf8_bytes"
    patch_div = int(getattr(classifier_mod, "PATCH_BYTES", 32)) if is_byte_mode else 8

    t0 = time.perf_counter()
    info = api.dataset_info(source.repo_id, revision=source.revision)
    pinned_rev = str(info.sha or source.revision)
    all_files = api.list_repo_files(source.repo_id, repo_type="dataset", revision=pinned_rev)

    matched = [
        fpath
        for fpath in sorted(all_files)
        if any(fnmatch.fnmatch(fpath, pat) for pat in source.file_patterns)
    ]
    if source.shard_start is not None or source.shard_end is not None:
        matched = matched[source.shard_start : source.shard_end]
    shard_cap = max_shards_override if max_shards_override is not None else source.max_shards
    if shard_cap is not None and shard_cap > 0:
        matched = matched[:shard_cap]
    if not matched:
        raise ValueError(
            f"No shards matched for [{source.source_slug}] in {source.repo_id} "
            f"(patterns={source.file_patterns}, slice={source.shard_start}:{source.shard_end})"
        )

    print(
        f"\n=== Curating [{source.source_slug}] from {source.repo_id}@{pinned_rev[:10]} "
        f"({len(matched)} shards [{source.shard_start}:{source.shard_end}] -> {source.target_repo} | mode={input_mode}) ===",
        flush=True,
    )

    source_data_dir = repo_stage_dir / "data" / source.source_slug
    if source_data_dir.exists():
        shutil.rmtree(source_data_dir)
    tier_s_dir = source_data_dir / "tier_s"
    tier_a_dir = source_data_dir / "tier_a"

    buf_s: dict[str, list[Any]] = {f.name: [] for f in CURATED_SCHEMA}
    buf_a: dict[str, list[Any]] = {f.name: [] for f in CURATED_SCHEMA}
    idx_s = 0
    idx_a = 0
    saved_s: list[Path] = []
    saved_a: list[Path] = []
    input_refs: list[ArtifactRef] = []

    # Async Zstd Parquet writer pool (keeps GPU unblocked during compression!)
    write_exec = concurrent.futures.ThreadPoolExecutor(max_workers=2)
    write_futs: list[tuple[bool, concurrent.futures.Future[Path]]] = []

    def _enqueue_flush(buf: dict[str, list[Any]], out_dir: Path, shard_idx: int, is_s: bool) -> int:
        if not buf["text"]:
            return shard_idx
        snap = {k: list(v) for k, v in buf.items()}
        for v in buf.values():
            v.clear()
        sp = out_dir / f"shard_{shard_idx:05d}.parquet"
        write_futs.append((is_s, write_exec.submit(_write_parquet_atomic, snap, sp)))
        return shard_idx + 1

    dl_q: queue.Queue[Any] = queue.Queue(maxsize=max(3, prefetch_threads + 1))
    raw_q: queue.Queue[Any] = queue.Queue(maxsize=32)
    tok_q: queue.Queue[Any] = queue.Queue(maxsize=32)
    sentinel = object()
    counters: dict[str, int] = {
        "raw_rows": 0,
        "held_out_eval": 0,
        "skipped_len": 0,
        "deduped_exact": 0,
        "shards_done": 0,
    }
    seen_hashes: set[bytes] = set()
    thread_errs: list[BaseException] = []

    def _download_one(shard_rel: str, dl_dir: Path) -> tuple[Path, ArtifactRef]:
        local_file = Path(
            hf_hub.hf_hub_download(
                repo_id=source.repo_id,
                filename=shard_rel,
                repo_type="dataset",
                revision=pinned_rev,
                local_dir=str(dl_dir),
                token=token,
            )
        )
        ref = ArtifactRef(
            name=f"{source.source_slug}/{Path(shard_rel).name}",
            uri=f"hf://datasets/{source.repo_id}@{pinned_rev}/{shard_rel}",
            sha256=sha256_file(local_file),
            format=local_file.suffix.lstrip(".") or "parquet",
            size_bytes=local_file.stat().st_size,
            license=source.default_license,
            split="raw",
        )
        return local_file, ref

    def _downloader() -> None:
        try:
            dl_dir = tmp_cache_dir / source.source_slug
            dl_dir.mkdir(parents=True, exist_ok=True)
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, prefetch_threads)) as dpool:
                pending: list[concurrent.futures.Future[tuple[Path, ArtifactRef]]] = []
                it = iter(matched)
                for _ in range(max(1, prefetch_threads + 1)):
                    try:
                        pending.append(dpool.submit(_download_one, next(it), dl_dir))
                    except StopIteration:
                        break
                while pending:
                    fut = pending.pop(0)
                    with contextlib.suppress(StopIteration):
                        pending.append(dpool.submit(_download_one, next(it), dl_dir))
                    dl_q.put(fut.result())
        except BaseException as exc:  # pragma: no cover - runtime safety
            thread_errs.append(exc)
        finally:
            dl_q.put(sentinel)

    # Number of frontend prep worker threads (byte-mode needs only 4 threads for >500M tok-eq/s!)
    prep_threads = 4 if is_byte_mode else (min(n_workers, 8) if proc_pool is not None else max(1, n_workers))
    batch_chunk_size = 4096 if is_byte_mode else 2048

    def _reader() -> None:
        try:
            batch: list[tuple[str, str, str]] = []
            row_idx = 0
            while True:
                item = dl_q.get()
                if item is sentinel:
                    break
                local_file, ref = item
                input_refs.append(ref)
                try:
                    for doc_id, text, lic in _iter_fast_file_records(local_file, source, row_idx):
                        counters["raw_rows"] += 1
                        row_idx += 1
                        if _is_eval_holdout(doc_id, source.eval_holdout_mod):
                            counters["held_out_eval"] += 1
                            continue
                        tlen = len(text)
                        if not (source.min_chars <= tlen <= source.max_chars):
                            counters["skipped_len"] += 1
                            continue
                        norm = (
                            " ".join(text[:1800].split()) + f"|{tlen // 250}"
                        ).encode("utf-8", errors="ignore")
                        h = hashlib.blake2b(norm, digest_size=10).digest()
                        if h in seen_hashes:
                            counters["deduped_exact"] += 1
                            continue
                        seen_hashes.add(h)
                        batch.append((doc_id, text, lic))
                        if len(batch) >= batch_chunk_size:
                            raw_q.put(batch)
                            batch = []
                    counters["shards_done"] += 1
                finally:
                    if local_file.exists():
                        local_file.unlink(missing_ok=True)
            if batch:
                raw_q.put(batch)
        except BaseException as exc:  # pragma: no cover - runtime safety
            thread_errs.append(exc)
        finally:
            for _ in range(prep_threads):
                raw_q.put(sentinel)

    def _prep_worker() -> None:
        try:
            while True:
                job = raw_q.get()
                if job is sentinel:
                    tok_q.put(sentinel)
                    return
                if is_byte_mode:
                    tok_q.put(_pack_utf8_record_batch(job))
                elif proc_pool is not None:
                    texts = [r[1] for r in job]
                    b_raw, n_sh = proc_pool.submit(_proc_tokenize_texts, texts).result()
                    b_with_meta = [
                        (b_len, x_np, l_np, [job[i] for i in idxs])
                        for b_len, x_np, l_np, idxs in b_raw
                    ]
                    tok_q.put((b_with_meta, n_sh))
                else:
                    tok_q.put(_tokenize_bucket_batch_threaded(enc, classifier_mod.PAD_ID, job))
        except BaseException as exc:  # pragma: no cover - runtime safety
            thread_errs.append(exc)
            tok_q.put(sentinel)

    dt_thread = threading.Thread(target=_downloader, daemon=True)
    rt_thread = threading.Thread(target=_reader, daemon=True)
    workers = [threading.Thread(target=_prep_worker, daemon=True) for _ in range(prep_threads)]
    dt_thread.start()
    rt_thread.start()
    for w in workers:
        w.start()

    docs_scored = 0
    skipped_short_tok = 0
    kept_s = 0
    kept_a = 0
    tok_scored = 0
    tok_s = 0
    tok_a = 0
    sum_edu_all = 0.0
    sum_edu_kept = 0.0
    sum_dv_all = 0.0
    sum_dv_kept = 0.0
    sum_slop_all = 0.0
    sum_slop_kept = 0.0
    reg_counts = np.zeros(4, dtype=np.int64)
    seen_licenses: set[str] = {source.default_license}

    use_cuda = device.startswith("cuda")
    done_w = 0
    last_log = time.perf_counter()

    while done_w < prep_threads:
        item = tok_q.get()
        if item is sentinel:
            done_w += 1
            continue
        bucket_list, n_sh = item
        skipped_short_tok += n_sh

        for b_len, x_np, l_np, meta in bucket_list:
            n_batch = int(x_np.shape[0])
            tok_scored += int(l_np.sum()) // 4 if is_byte_mode else int(l_np.sum())
            x_t = torch.from_numpy(x_np)
            l_t = torch.from_numpy(l_np)
            n_p_max = b_len // patch_div

            p_list, rp_list, e_list, ct_list, bpf_list, sl_list = [], [], [], [], [], []
            with torch.no_grad():
                for s0 in range(0, n_batch, gpu_bs):
                    xb = x_t[s0 : s0 + gpu_bs].to(device, non_blocking=use_cuda)
                    lb = l_t[s0 : s0 + gpu_bs].to(device, non_blocking=use_cuda)
                    if use_cuda:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            res = pred_fn(xb, lb, True)
                    else:
                        res = pred_fn(xb, lb, True)
                    if len(res) == 6:
                        pr, rp, edu, ct, pp, pslop = res
                    else:
                        pr, rp, edu, ct, pp = res
                        pslop = None
                    p_lens = ((lb.long() + patch_div - 1) // patch_div).clamp(min=4, max=n_p_max)
                    pos = torch.arange(n_p_max, device=xb.device).unsqueeze(0)
                    pm = pos < p_lens.unsqueeze(1)
                    bpf = ((pp[:, :, 0] < 0.30) & pm).float().sum(dim=1) / pm.float().sum(dim=1).clamp(min=1.0)
                    p_list.append(pr.float().cpu().numpy())
                    rp_list.append(rp.float().cpu().numpy())
                    e_list.append(edu.float().cpu().numpy())
                    ct_list.append(ct.float().cpu().numpy())
                    bpf_list.append(bpf.float().cpu().numpy())
                    if pslop is not None:
                        sl_list.append(pslop.float().cpu().numpy())

            p_arr = np.concatenate(p_list, axis=0)
            rp_arr = np.concatenate(rp_list, axis=0)
            edu_arr = np.concatenate(e_list, axis=0)
            ct_arr = np.concatenate(ct_list, axis=0)
            bpf_arr = np.concatenate(bpf_list, axis=0)
            slop_arr = np.concatenate(sl_list, axis=0) if sl_list else None
            if slop_arr is not None:
                dv_arr = classifier_mod.compute_data_value(p_arr, rp_arr, edu_arr, ct_arr, slop_arr)
                sum_slop_all += float(slop_arr.sum())
            else:
                dv_arr = classifier_mod.compute_data_value(p_arr, rp_arr, edu_arr, ct_arr)
            reg_arr = rp_arr.argmax(axis=-1)

            docs_scored += n_batch
            sum_edu_all += float(edu_arr.sum())
            sum_dv_all += float(dv_arr.sum())
            for ri in range(4):
                reg_counts[ri] += int((reg_arr == ri).sum())

            slop_ok_s = (slop_arr < source.tier_s_max_p_slop) if slop_arr is not None else True
            slop_ok_a = (slop_arr < source.tier_a_max_p_slop) if slop_arr is not None else True

            mask_s = (
                (edu_arr >= source.tier_s_min_edu)
                & (p_arr[:, 0] >= source.min_nll)
                & (p_arr[:, 0] <= source.tier_s_max_nll)
                & (p_arr[:, 1] >= source.tier_s_min_ic_drop)
                & (ct_arr[:, 5] < source.tier_s_max_p_trivia)
                & (bpf_arr < source.tier_s_max_boil_frac)
                & ((reg_arr == 1) | (reg_arr == 3))
                & slop_ok_s
            )
            mask_a = (
                (~mask_s)
                & (edu_arr >= source.tier_a_min_edu)
                & (p_arr[:, 0] >= source.min_nll)
                & (p_arr[:, 0] <= source.tier_a_max_nll)
                & (ct_arr[:, 5] < source.tier_a_max_p_trivia)
                & (bpf_arr < source.tier_a_max_boil_frac)
                & (reg_arr != 0)
                & slop_ok_a
            )

            keep_idx = np.where(mask_s | mask_a)[0]
            if keep_idx.size > 0:
                sum_edu_kept += float(edu_arr[keep_idx].sum())
                sum_dv_kept += float(dv_arr[keep_idx].sum())
                if slop_arr is not None:
                    sum_slop_kept += float(slop_arr[keep_idx].sum())
                reg_names = classifier_mod.REGIME_NAMES
                for i in keep_idx.tolist():
                    doc_id, txt, lic = meta[i]
                    seen_licenses.add(lic)
                    is_s = bool(mask_s[i])
                    est_tok = max(int(l_np[i]) // 4 if is_byte_mode else int(l_np[i]), len(txt) // 4)
                    target_buf = buf_s if is_s else buf_a
                    if is_s:
                        kept_s += 1
                        tok_s += est_tok
                    else:
                        kept_a += 1
                        tok_a += est_tok

                    target_buf["doc_id"].append(doc_id)
                    target_buf["source_slug"].append(source.source_slug)
                    target_buf["upstream_repo"].append(source.repo_id)
                    target_buf["upstream_revision"].append(pinned_rev)
                    target_buf["license"].append(lic)
                    target_buf["quality_tier"].append("S" if is_s else "A")
                    target_buf["text"].append(txt)
                    target_buf["data_value"].append(float(dv_arr[i]))
                    target_buf["edu_score"].append(float(edu_arr[i]))
                    target_buf["nll"].append(float(p_arr[i, 0]))
                    target_buf["ic_drop"].append(float(p_arr[i, 1]))
                    target_buf["p_gold"].append(float(rp_arr[i, 1]))
                    target_buf["p_trivia"].append(float(ct_arr[i, 5]))
                    target_buf["boil_patch_frac"].append(float(bpf_arr[i]))
                    target_buf["regime"].append(reg_names[int(reg_arr[i])])
                    target_buf["n_chars"].append(len(txt))
                    target_buf["tok_len"].append(est_tok)

                    if is_s and len(buf_s["text"]) >= recipe.rows_per_output_shard:
                        idx_s = _enqueue_flush(buf_s, tier_s_dir, idx_s, True)
                    elif (not is_s) and len(buf_a["text"]) >= recipe.rows_per_output_shard:
                        idx_a = _enqueue_flush(buf_a, tier_a_dir, idx_a, False)

        now = time.perf_counter()
        if now - last_log >= 20.0:
            dt = now - t0
            slop_msg = (
                f" slop={sum_slop_all / max(1, docs_scored):.3f}->{sum_slop_kept / max(1, kept_s + kept_a):.3f}"
                if is_byte_mode
                else ""
            )
            print(
                f"  [{source.source_slug:28s}] sh={counters['shards_done']:3d}/{len(matched):3d} "
                f"scored={docs_scored:9,d} dup={counters['deduped_exact']:6,d} | "
                f"S={kept_s:7,d} ({tok_s / 1e6:6.1f}M) A={kept_a:7,d} ({tok_a / 1e6:6.1f}M) | "
                f"{tok_scored / max(0.01, dt) / 1e6:5.2f}M tok/s{slop_msg} | {dt / 60:.1f}m",
                flush=True,
            )
            last_log = now

    idx_s = _enqueue_flush(buf_s, tier_s_dir, idx_s, True)
    idx_a = _enqueue_flush(buf_a, tier_a_dir, idx_a, False)
    for is_s, fut in write_futs:
        sp = fut.result()
        if is_s:
            saved_s.append(sp)
        else:
            saved_a.append(sp)
    write_exec.shutdown(wait=True)

    dt_thread.join()
    rt_thread.join()
    for w in workers:
        w.join()
    if thread_errs:
        raise thread_errs[0]

    dl_dir = tmp_cache_dir / source.source_slug
    if dl_dir.exists():
        shutil.rmtree(dl_dir, ignore_errors=True)

    output_refs: list[ArtifactRef] = []
    manifest_entries: list[ShardEntry] = []
    for sp in (*saved_s, *saved_a):
        pf = pq.ParquetFile(sp)
        n_rows = int(pf.metadata.num_rows)
        col = pf.read(columns=["tok_len"]).column("tok_len")
        n_tok = int(sum(int(x) for x in col.to_pylist() if x is not None))
        digest = sha256_file(sp)
        sz = sp.stat().st_size
        rel = sp.relative_to(repo_stage_dir).as_posix()
        output_refs.append(
            ArtifactRef(
                name=rel,
                uri=f"hf://datasets/{source.target_repo}/{rel}",
                sha256=digest,
                format="parquet",
                num_records=n_rows,
                num_tokens=n_tok,
                size_bytes=sz,
                license=source.default_license,
                split="train",
            )
        )
        manifest_entries.append(
            ShardEntry(
                uri=rel,
                sha256=digest,
                num_tokens=n_tok,
                num_documents=n_rows,
                size_bytes=sz,
            )
        )

    dt = time.perf_counter() - t0
    kept_total = kept_s + kept_a
    report: dict[str, Any] = {
        "source_slug": source.source_slug,
        "upstream_repo_id": source.repo_id,
        "upstream_revision": pinned_rev,
        "target_repo": source.target_repo,
        "domain": source.domain,
        "license": ",".join(sorted(seen_licenses)),
        "classifier_provenance": classifier_prov,
        "shards_processed": len(matched),
        "raw_rows": counters["raw_rows"],
        "held_out_eval_docs": counters["held_out_eval"],
        "skipped_length_or_short_tok": counters["skipped_len"] + skipped_short_tok,
        "deduped_exact": counters["deduped_exact"],
        "docs_scored": docs_scored,
        "scored_tokens_m": round(tok_scored / 1e6, 3),
        "sustained_m_tok_s": round((tok_scored / 1e6) / max(0.01, dt), 2),
        "wall_min": round(dt / 60.0, 2),
        "kept_tier_s": kept_s,
        "tier_s_tokens_m": round(tok_s / 1e6, 3),
        "kept_tier_a": kept_a,
        "tier_a_tokens_m": round(tok_a / 1e6, 3),
        "total_kept": kept_total,
        "keep_rate_pct": round(kept_total / max(1, docs_scored) * 100.0, 2),
        "mean_edu_all": round(sum_edu_all / max(1, docs_scored), 3),
        "mean_edu_kept": round(sum_edu_kept / max(1, kept_total), 3) if kept_total else 0.0,
        "mean_dv_all": round(sum_dv_all / max(1, docs_scored), 3),
        "mean_dv_kept": round(sum_dv_kept / max(1, kept_total), 3) if kept_total else 0.0,
        "regime_pct": {
            classifier_mod.REGIME_NAMES[i]: round(float(reg_counts[i]) / max(1, docs_scored) * 100.0, 2)
            for i in range(4)
        },
        "output_shards_tier_s": len(saved_s),
        "output_shards_tier_a": len(saved_a),
    }
    if is_byte_mode:
        report["mean_slop_all"] = round(sum_slop_all / max(1, docs_scored), 4)
        report["mean_slop_kept"] = round(sum_slop_kept / max(1, kept_total), 4) if kept_total else 0.0
    print(
        f"  DONE [{source.source_slug}] in {report['wall_min']:.2f}m ({report['sustained_m_tok_s']:.2f}M tok/s) | "
        f"scored={docs_scored:,} -> kept={kept_total:,} ({report['keep_rate_pct']:.1f}%, "
        f"S={report['tier_s_tokens_m']:.2f}M + A={report['tier_a_tokens_m']:.2f}M tok) | "
        f"Edu: {report['mean_edu_all']:.2f}->{report['mean_edu_kept']:.2f}",
        flush=True,
    )
    return report, input_refs, output_refs, manifest_entries


def _sync_existing_provenance(
    *,
    api: Any,
    target_repo: str,
    prov_dir: Path,
    token: str | None,
) -> tuple[ProvenanceLedger | None, list[dict[str, Any]], list[ShardEntry]]:
    """Pull any existing `provenance/` metadata from an already-published HF repo for incremental merges."""
    hf_hub = importlib.import_module("huggingface_hub")
    ledger: ProvenanceLedger | None = None
    existing_reports: list[dict[str, Any]] = []
    existing_shards: list[ShardEntry] = []

    try:
        files = set(api.list_repo_files(target_repo, repo_type="dataset"))
    except Exception:
        return None, [], []

    for fname in ("provenance/ledger.json", "provenance/curation_report.json", "provenance/manifest.json"):
        if fname not in files:
            continue
        p = Path(
            hf_hub.hf_hub_download(
                repo_id=target_repo,
                filename=fname,
                repo_type="dataset",
                local_dir=str(prov_dir.parent),
                token=token,
            )
        )
        if fname.endswith("ledger.json"):
            ledger = ProvenanceLedger.load(p)
        elif fname.endswith("curation_report.json"):
            data = json.loads(p.read_text(encoding="utf-8"))
            existing_reports = list(data.get("sources", []))
        elif fname.endswith("manifest.json"):
            m = DataManifest.from_dict(json.loads(p.read_text(encoding="utf-8")))
            existing_shards = list(m.shards)
    return ledger, existing_reports, existing_shards


def run_recipe(
    *,
    recipe_path: Path,
    work_dir: Path,
    device: str,
    gpu_bs: int,
    n_workers: int,
    publish: bool,
    clean_after_source: bool,
    only_repos: set[str] | None,
    only_sources: set[str] | None,
    max_shards_override: int | None,
    token: str | None,
    use_compile: bool = True,
    skip_completed: bool = False,
    local_classifier_dir: Path | None = None,
    prefetch_threads: int = 2,
) -> dict[str, Any]:
    hf_hub = importlib.import_module("huggingface_hub")
    api = hf_hub.HfApi(token=token)
    recipe = HFCurationRecipe.from_yaml(recipe_path)
    selected_sources = [
        s
        for s in recipe.sources
        if (only_repos is None or s.target_repo in only_repos)
        and (only_sources is None or s.source_slug in only_sources)
    ]
    if not selected_sources:
        raise ValueError("No sources matched --only-repo / --only-source filters")

    print(
        f"Loading classifier {recipe.classifier_repo_id}@{recipe.classifier_revision} "
        f"(compile={use_compile}, local={local_classifier_dir}) on {device}...",
        flush=True,
    )
    classifier_mod, _model, pred_fn, enc, _cfg, classifier_prov, model_dir, mod_path = _load_classifier(
        repo_id=recipe.classifier_repo_id,
        revision=recipe.classifier_revision,
        local_dir=local_classifier_dir,
        device=device,
        token=token,
        use_compile=use_compile,
    )
    clf_model_ref = ModelRef(
        model_id=classifier_prov["repo_id"],
        revision=classifier_prov["revision"],
        weights_sha256=classifier_prov["weights_sha256"],
        role="classifier",
    )

    input_mode = getattr(classifier_mod, "INPUT_MODE", "tiktoken")
    proc_pool: concurrent.futures.ProcessPoolExecutor | None = None
    if input_mode != "utf8_bytes" and n_workers > 1:
        n_procs = min(max(2, n_workers), 16)
        print(f"Starting GIL-free ProcessPoolExecutor({n_procs}) for tiktoken...", flush=True)
        proc_pool = concurrent.futures.ProcessPoolExecutor(
            max_workers=n_procs,
            initializer=_init_tiktoken_worker,
            initargs=(str(model_dir), str(mod_path), int(classifier_mod.PAD_ID)),
        )

    # Pre-initialize per-target-repo state so interleaved multi-domain recipes execute in exact order!
    repo_states: dict[str, dict[str, Any]] = {}
    for src in selected_sources:
        target_repo = src.target_repo
        if target_repo in repo_states:
            continue
        repo_slug = target_repo.replace("/", "__")
        repo_stage_dir = work_dir / "repos" / repo_slug
        prov_dir = repo_stage_dir / "provenance"
        prov_dir.mkdir(parents=True, exist_ok=True)
        ledger_path = prov_dir / "ledger.json"

        remote_ledger, remote_reports, remote_shards = (
            _sync_existing_provenance(api=api, target_repo=target_repo, prov_dir=prov_dir, token=token)
            if (publish or skip_completed)
            else (None, [], [])
        )
        ledger = (
            remote_ledger
            if remote_ledger is not None
            else (
                ProvenanceLedger.load(ledger_path)
                if ledger_path.exists()
                else ProvenanceLedger(ledger_name=f"{target_repo}-ledger", hf_org=recipe.hf_org)
            )
        )
        repo_states[target_repo] = {
            "repo_stage_dir": repo_stage_dir,
            "prov_dir": prov_dir,
            "ledger_path": ledger_path,
            "ledger": ledger,
            "reports_by_slug": {str(r["source_slug"]): r for r in remote_reports},
            "shards_by_uri": {s.uri: s for s in remote_shards},
            "domain": src.domain,
            "published_sha": None,
        }

    tmp_cache_dir = work_dir / "_tmp_stream"
    summary: dict[str, Any] = {"recipe": recipe.recipe_name, "classifier": classifier_prov, "repos": {}}

    try:
        for src in selected_sources:
            target_repo = src.target_repo
            st = repo_states[target_repo]
            if skip_completed and src.source_slug in st["reports_by_slug"]:
                print(
                    f"  [SKIP COMPLETED] {target_repo} :: {src.source_slug} already present in remote provenance.",
                    flush=True,
                )
                continue

            rep, in_refs, out_refs, new_entries = curate_upstream_source(
                source=src,
                recipe=recipe,
                classifier_mod=classifier_mod,
                pred_fn=pred_fn,
                enc=enc,
                proc_pool=proc_pool,
                classifier_prov=classifier_prov,
                repo_stage_dir=st["repo_stage_dir"],
                tmp_cache_dir=tmp_cache_dir,
                token=token,
                device=device,
                gpu_bs=gpu_bs,
                n_workers=n_workers,
                max_shards_override=max_shards_override,
                prefetch_threads=prefetch_threads,
            )
            st["reports_by_slug"][src.source_slug] = rep
            prefix = f"data/{src.source_slug}/"
            st["shards_by_uri"] = {
                u: s for u, s in st["shards_by_uri"].items() if not u.startswith(prefix)
            }
            for entry in new_entries:
                st["shards_by_uri"][entry.uri] = entry

            rec = make_provenance_record(
                stage=ProvenanceStage.SLUICE_CURATE,
                name=f"{target_repo}:{src.source_slug}",
                model_refs=(clf_model_ref,),
                config_snapshot=src.to_dict(),
                inputs=tuple(in_refs),
                outputs=tuple(out_refs),
                metrics=rep,
                notes=f"Curated {src.repo_id}@{rep['upstream_revision'][:12]} into {target_repo}",
            )
            st["ledger"] = st["ledger"].append(rec)
            errors = st["ledger"].verify()
            if errors:
                raise RuntimeError(f"Provenance verification failed for {target_repo}: {errors}")
            st["ledger"].save(st["ledger_path"])

            all_reports = list(st["reports_by_slug"].values())
            all_record_ids = [r.record_id for r in st["ledger"].records]
            all_licenses = [
                x.strip()
                for r in all_reports
                for x in str(r.get("license", "")).split(",")
                if x.strip()
            ]
            manifest = DataManifest(
                name=target_repo,
                version=recipe.recipe_name,
                tokenizer_id="utf8-bytes" if input_mode == "utf8_bytes" else "Qwen/Qwen4-35B-A3B",
                format="parquet",
                shards=tuple(st["shards_by_uri"][k] for k in sorted(st["shards_by_uri"])),
            )
            (st["prov_dir"] / "manifest.json").write_text(
                json.dumps(manifest.to_dict(), indent=2), encoding="utf-8"
            )
            (st["prov_dir"] / "curation_report.json").write_text(
                json.dumps(
                    {
                        "repo_id": target_repo,
                        "domain": st["domain"],
                        "recipe": recipe.recipe_name,
                        "classifier": classifier_prov,
                        "ledger_record_ids": all_record_ids,
                        "sources": all_reports,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            card = build_hf_dataset_card(
                repo_id=target_repo,
                domain=st["domain"],
                recipe_name=recipe.recipe_name,
                classifier_provenance=classifier_prov,
                source_reports=all_reports,
                licenses=all_licenses,
                ledger_record_ids=all_record_ids,
            )
            (st["repo_stage_dir"] / "README.md").write_text(card, encoding="utf-8")

            if publish:
                print(
                    f"\n>>> Publishing [{src.source_slug}] + updated provenance to "
                    f"https://huggingface.co/datasets/{target_repo} ...",
                    flush=True,
                )
                api.create_repo(
                    repo_id=target_repo,
                    repo_type="dataset",
                    private=recipe.private_repos,
                    exist_ok=True,
                )
                api.upload_folder(
                    folder_path=str(st["repo_stage_dir"]),
                    repo_id=target_repo,
                    repo_type="dataset",
                    commit_message=f"Add curated {src.source_slug} shards + verified provenance ({recipe.recipe_name})",
                    ignore_patterns=["_tmp/*", "*.tmp"],
                )
                info = api.dataset_info(target_repo)
                st["published_sha"] = str(info.sha or "main")
                print(f"    PUBLISHED {target_repo} [{src.source_slug}] @ {st['published_sha']}", flush=True)

                if clean_after_source:
                    src_dir = st["repo_stage_dir"] / "data" / src.source_slug
                    if src_dir.exists():
                        shutil.rmtree(src_dir, ignore_errors=True)
                    print(f"    Cleaned local staged Parquet for {src.source_slug}", flush=True)
    finally:
        if proc_pool is not None:
            proc_pool.shutdown(wait=True)

    for target_repo, st in repo_states.items():
        summary["repos"][target_repo] = {
            "domain": st["domain"],
            "published_sha": st["published_sha"],
            "sources": list(st["reports_by_slug"].values()),
            "manifest_shards": len(st["shards_by_uri"]),
            "ledger_records": [r.record_id for r in st["ledger"].records],
        }

    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate and publish OSAI Labs datasets on Hugging Face")
    parser.add_argument("--recipe", type=Path, default=Path("recipes/data/osailabs_nemotron_v1.yaml"))
    parser.add_argument("--work-dir", type=Path, default=Path("/content/osai_curate"))
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--gpu-bs", type=int, default=1024, help="GPU batch size (1024 optimal on Blackwell L2)")
    parser.add_argument("--workers", type=int, default=16, help="Worker processes (v3 BPE) or threads (v4 bytes)")
    parser.add_argument("--prefetch-threads", type=int, default=2, help="Concurrent HF shard download threads")
    parser.add_argument("--only-repo", action="append", default=None, help="Filter to specific target repo(s)")
    parser.add_argument("--only-source", action="append", default=None, help="Filter to specific source slug(s)")
    parser.add_argument("--max-shards", type=int, default=None, help="Optional per-source shard cap for pilot runs")
    parser.add_argument("--local-classifier-dir", type=Path, default=None, help="Optional local classifier directory")
    parser.add_argument("--no-compile", action="store_true", help="Disable fullgraph torch.compile inference")
    parser.add_argument(
        "--skip-completed",
        action="store_true",
        help="Skip source_slugs already recorded in remote HF provenance/curation_report.json",
    )
    parser.add_argument("--publish", action="store_true", help="Upload curated Parquet + provenance to HF org")
    parser.add_argument(
        "--clean-after-source",
        action="store_true",
        help="Delete local staged Parquet after each source publishes (keeps Colab disk bounded)",
    )
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    run_recipe(
        recipe_path=args.recipe,
        work_dir=args.work_dir,
        device=args.device,
        gpu_bs=args.gpu_bs,
        n_workers=args.workers,
        publish=args.publish,
        clean_after_source=args.clean_after_source,
        only_repos=set(args.only_repo) if args.only_repo else None,
        only_sources=set(args.only_source) if args.only_source else None,
        max_shards_override=args.max_shards,
        token=token,
        use_compile=not args.no_compile,
        skip_completed=args.skip_completed,
        local_classifier_dir=args.local_classifier_dir,
        prefetch_threads=args.prefetch_threads,
    )


if __name__ == "__main__":
    main()
