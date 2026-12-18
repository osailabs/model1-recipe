"""High-throughput GPU streaming Hugging Face curator & provenance publisher for OSAI Labs.

Streams upstream Hugging Face dataset shards with async prefetching and columnar Parquet reads
(bounded RAM & SSD for Colab / RTX PRO 6000 Blackwell / GPU nodes), excludes deterministic eval
holdout documents before scoring, deduplicates via BLAKE2b, scores with
`OSAILABS/model1-quality-classifier-v1`, writes Zstd Parquet shards partitioned into `tier_s/` and
`tier_a/`, verifies a tamper-evident hash-chained provenance ledger, generates HF Dataset Cards,
and incrementally publishes each completed source to `https://huggingface.co/OSAILABS`.

Usage:
    python tools/curate_osailabs_hf.py \\
        --recipe recipes/data/osailabs_nemotron_v1.yaml \\
        --work-dir /content/osai_curate \\
        --gpu-bs 2048 --workers 24 --publish --clean-after-source
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import importlib
import importlib.util
import json
import os
import queue
import shutil
import threading
import time
from collections import defaultdict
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


def _is_eval_holdout(doc_id: str, holdout_mod: int) -> bool:
    if holdout_mod <= 0:
        return False
    digest = hashlib.blake2b(doc_id.encode("utf-8", errors="ignore"), digest_size=8).digest()
    return (int.from_bytes(digest, "little") % holdout_mod) == 0


def _iter_fast_file_records(
    path: Path, source: HFUpstreamSource, start_idx: int
) -> Iterator[tuple[str, str, str]]:
    """Fast columnar Parquet / streaming JSONL extractor yielding `(doc_id, text, license)`."""
    suf = path.suffix.lower()
    idx = start_idx
    if suf == ".parquet":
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
        # Deduplicate preserving order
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
    elif suf in (".jsonl", ".ndjson"):
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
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
    else:
        raise ValueError(f"Unsupported upstream shard format: {path}")


def _load_classifier_from_hf(
    repo_id: str,
    revision: str,
    device: str,
    token: str | None,
) -> tuple[Any, Any, Any, dict[str, Any], dict[str, str]]:
    hf_hub = importlib.import_module("huggingface_hub")
    mod_path = hf_hub.hf_hub_download(
        repo_id=repo_id,
        filename="modeling_quality_classifier.py",
        revision=revision,
        token=token,
    )
    spec = importlib.util.spec_from_file_location("osailabs_quality_classifier", mod_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load classifier module from {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model, enc, cfg, prov = mod.load_from_hf(
        repo_id=repo_id,
        revision=revision,
        device=device,
        token=token,
    )
    return mod, model, enc, cfg, prov


def _tokenize_bucket_batch(
    enc: Any,
    pad_id: int,
    records: list[tuple[str, str, str]],
) -> tuple[list[tuple[int, np.ndarray, np.ndarray, list[tuple[str, str, str]]]], int]:
    """Tokenize `(doc_id, text, license)` records into `(512, 768, 1024)` length buckets."""
    buckets: dict[int, tuple[list[list[int]], list[int], list[tuple[str, str, str]]]] = {
        512: ([], [], []),
        768: ([], [], []),
        1024: ([], [], []),
    }
    n_short = 0
    for rec in records:
        text = rec[1]
        toks = enc.encode(text[:6500], disallowed_special=())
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


def _flush_tier_shard(
    buf: dict[str, list[Any]],
    out_dir: Path,
    shard_idx: int,
) -> tuple[Path | None, int]:
    if not buf["text"]:
        return None, shard_idx
    out_dir.mkdir(parents=True, exist_ok=True)
    sp = out_dir / f"shard_{shard_idx:05d}.parquet"
    tmp = sp.with_suffix(".parquet.tmp")
    pq.write_table(
        pa.table(buf, schema=CURATED_SCHEMA),
        tmp,
        compression="zstd",
        compression_level=3,
    )
    tmp.replace(sp)
    for vals in buf.values():
        vals.clear()
    return sp, shard_idx + 1


def curate_upstream_source(
    *,
    source: HFUpstreamSource,
    recipe: HFCurationRecipe,
    classifier_mod: Any,
    model: Any,
    enc: Any,
    classifier_prov: dict[str, str],
    repo_stage_dir: Path,
    tmp_cache_dir: Path,
    token: str | None,
    device: str,
    gpu_bs: int,
    n_workers: int,
    max_shards_override: int | None,
) -> tuple[dict[str, Any], list[ArtifactRef], list[ArtifactRef], list[ShardEntry]]:
    """Stream one upstream HF source with async shard prefetch + columnar read + GPU scoring."""
    torch = importlib.import_module("torch")
    hf_hub = importlib.import_module("huggingface_hub")
    api = hf_hub.HfApi(token=token)

    t0 = time.perf_counter()
    info = api.dataset_info(source.repo_id, revision=source.revision)
    pinned_rev = str(info.sha or source.revision)
    all_files = api.list_repo_files(source.repo_id, repo_type="dataset", revision=pinned_rev)

    matched: list[str] = []
    for fpath in sorted(all_files):
        if any(fnmatch.fnmatch(fpath, pat) for pat in source.file_patterns):
            matched.append(fpath)
    shard_cap = max_shards_override if max_shards_override is not None else source.max_shards
    if shard_cap is not None and shard_cap > 0:
        matched = matched[:shard_cap]

    print(
        f"\n=== Curating [{source.source_slug}] from {source.repo_id}@{pinned_rev[:10]} "
        f"({len(matched)} shards -> {source.target_repo}) ===",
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

    dl_q: queue.Queue[Any] = queue.Queue(maxsize=2)
    raw_q: queue.Queue[Any] = queue.Queue(maxsize=48)
    tok_q: queue.Queue[Any] = queue.Queue(maxsize=48)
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

    def _downloader() -> None:
        try:
            dl_dir = tmp_cache_dir / source.source_slug
            dl_dir.mkdir(parents=True, exist_ok=True)
            for shard_rel in matched:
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
                dl_q.put((local_file, ref))
        except BaseException as exc:  # pragma: no cover - runtime safety
            thread_errs.append(exc)
        finally:
            dl_q.put(sentinel)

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
                        if len(batch) >= 2048:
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
            for _ in range(n_workers):
                raw_q.put(sentinel)

    def _worker() -> None:
        while True:
            job = raw_q.get()
            if job is sentinel:
                tok_q.put(sentinel)
                return
            tok_q.put(_tokenize_bucket_batch(enc, classifier_mod.PAD_ID, job))

    dt_thread = threading.Thread(target=_downloader, daemon=True)
    rt_thread = threading.Thread(target=_reader, daemon=True)
    workers = [threading.Thread(target=_worker, daemon=True) for _ in range(n_workers)]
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
    reg_counts = np.zeros(4, dtype=np.int64)
    seen_licenses: set[str] = {source.default_license}

    use_cuda = device.startswith("cuda")
    done_w = 0
    last_log = time.perf_counter()

    while done_w < n_workers:
        item = tok_q.get()
        if item is sentinel:
            done_w += 1
            continue
        bucket_list, n_sh = item
        skipped_short_tok += n_sh

        for b_len, x_np, l_np, meta in bucket_list:
            n_batch = int(x_np.shape[0])
            tok_scored += int(l_np.sum())
            x_t = torch.from_numpy(x_np)
            l_t = torch.from_numpy(l_np)
            n_p_max = b_len // 8

            p_list, rp_list, e_list, ct_list, bpf_list = [], [], [], [], []
            with torch.no_grad():
                for s0 in range(0, n_batch, gpu_bs):
                    xb = x_t[s0 : s0 + gpu_bs].to(device, non_blocking=use_cuda)
                    lb = l_t[s0 : s0 + gpu_bs].to(device, non_blocking=use_cuda)
                    if use_cuda:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            pr, rp, edu, ct, pp = model.predict_all(xb, lb)
                    else:
                        pr, rp, edu, ct, pp = model.predict_all(xb, lb)
                    p_lens = ((lb.long() + 7) // 8).clamp(min=4, max=n_p_max)
                    pos = torch.arange(n_p_max, device=xb.device).unsqueeze(0)
                    pm = pos < p_lens.unsqueeze(1)
                    bpf = ((pp[:, :, 0] < 0.30) & pm).float().sum(dim=1) / pm.float().sum(dim=1).clamp(min=1.0)
                    p_list.append(pr.float().cpu().numpy())
                    rp_list.append(rp.float().cpu().numpy())
                    e_list.append(edu.float().cpu().numpy())
                    ct_list.append(ct.float().cpu().numpy())
                    bpf_list.append(bpf.float().cpu().numpy())

            p_arr = np.concatenate(p_list, axis=0)
            rp_arr = np.concatenate(rp_list, axis=0)
            edu_arr = np.concatenate(e_list, axis=0)
            ct_arr = np.concatenate(ct_list, axis=0)
            bpf_arr = np.concatenate(bpf_list, axis=0)
            dv_arr = classifier_mod.compute_data_value(p_arr, rp_arr, edu_arr, ct_arr)
            reg_arr = rp_arr.argmax(axis=-1)

            docs_scored += n_batch
            sum_edu_all += float(edu_arr.sum())
            sum_dv_all += float(dv_arr.sum())
            for ri in range(4):
                reg_counts[ri] += int((reg_arr == ri).sum())

            mask_s = (
                (edu_arr >= source.tier_s_min_edu)
                & (p_arr[:, 0] >= source.min_nll)
                & (p_arr[:, 0] <= source.tier_s_max_nll)
                & (p_arr[:, 1] >= source.tier_s_min_ic_drop)
                & (ct_arr[:, 5] < source.tier_s_max_p_trivia)
                & (bpf_arr < source.tier_s_max_boil_frac)
                & ((reg_arr == 1) | (reg_arr == 3))
            )
            mask_a = (
                (~mask_s)
                & (edu_arr >= source.tier_a_min_edu)
                & (p_arr[:, 0] >= source.min_nll)
                & (p_arr[:, 0] <= source.tier_a_max_nll)
                & (ct_arr[:, 5] < source.tier_a_max_p_trivia)
                & (bpf_arr < source.tier_a_max_boil_frac)
                & (reg_arr != 0)
            )
            keep_idx = np.where(mask_s | mask_a)[0]
            if keep_idx.size > 0:
                sum_edu_kept += float(edu_arr[keep_idx].sum())
                sum_dv_kept += float(dv_arr[keep_idx].sum())
                for i in keep_idx:
                    doc_id, txt, lic = meta[int(i)]
                    seen_licenses.add(lic)
                    is_s = bool(mask_s[i])
                    est_tok = max(int(l_np[i]), len(txt) // 4)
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
                    target_buf["regime"].append(classifier_mod.REGIME_NAMES[int(reg_arr[i])])
                    target_buf["n_chars"].append(len(txt))
                    target_buf["tok_len"].append(est_tok)

                    if is_s and len(buf_s["text"]) >= recipe.rows_per_output_shard:
                        sp, idx_s = _flush_tier_shard(buf_s, tier_s_dir, idx_s)
                        if sp is not None:
                            saved_s.append(sp)
                    elif (not is_s) and len(buf_a["text"]) >= recipe.rows_per_output_shard:
                        sp, idx_a = _flush_tier_shard(buf_a, tier_a_dir, idx_a)
                        if sp is not None:
                            saved_a.append(sp)

        now = time.perf_counter()
        if now - last_log >= 20.0:
            dt = now - t0
            print(
                f"  [{source.source_slug:28s}] sh={counters['shards_done']:3d}/{len(matched):3d} "
                f"scored={docs_scored:9,d} dup={counters['deduped_exact']:6,d} | "
                f"S={kept_s:7,d} ({tok_s / 1e6:6.1f}M) A={kept_a:7,d} ({tok_a / 1e6:6.1f}M) | "
                f"{tok_scored / max(0.01, dt) / 1e6:5.2f}M tok/s | {dt / 60:.1f}m",
                flush=True,
            )
            last_log = now

    sp_s, idx_s = _flush_tier_shard(buf_s, tier_s_dir, idx_s)
    if sp_s is not None:
        saved_s.append(sp_s)
    sp_a, idx_a = _flush_tier_shard(buf_a, tier_a_dir, idx_a)
    if sp_a is not None:
        saved_a.append(sp_a)

    dt_thread.join()
    rt_thread.join()
    for w in workers:
        w.join()
    if thread_errs:
        raise thread_errs[0]

    # Clean temp download subdir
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
    report = {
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
        f"Loading classifier {recipe.classifier_repo_id}@{recipe.classifier_revision} on {device}...",
        flush=True,
    )
    classifier_mod, model, enc, _cfg, classifier_prov = _load_classifier_from_hf(
        recipe.classifier_repo_id,
        recipe.classifier_revision,
        device=device,
        token=token,
    )
    clf_model_ref = ModelRef(
        model_id=classifier_prov["repo_id"],
        revision=classifier_prov["revision"],
        weights_sha256=classifier_prov["weights_sha256"],
        role="classifier",
    )

    by_target: dict[str, list[HFUpstreamSource]] = defaultdict(list)
    for src in selected_sources:
        by_target[src.target_repo].append(src)

    tmp_cache_dir = work_dir / "_tmp_stream"
    summary: dict[str, Any] = {"recipe": recipe.recipe_name, "classifier": classifier_prov, "repos": {}}

    for target_repo, sources in by_target.items():
        repo_slug = target_repo.replace("/", "__")
        repo_stage_dir = work_dir / "repos" / repo_slug
        prov_dir = repo_stage_dir / "provenance"
        prov_dir.mkdir(parents=True, exist_ok=True)
        ledger_path = prov_dir / "ledger.json"

        remote_ledger, remote_reports, remote_shards = (
            _sync_existing_provenance(api=api, target_repo=target_repo, prov_dir=prov_dir, token=token)
            if publish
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
        reports_by_slug: dict[str, dict[str, Any]] = {
            str(r["source_slug"]): r for r in remote_reports
        }
        shards_by_uri: dict[str, ShardEntry] = {s.uri: s for s in remote_shards}
        domain = sources[0].domain
        published_sha = None

        for src in sources:
            rep, in_refs, out_refs, new_entries = curate_upstream_source(
                source=src,
                recipe=recipe,
                classifier_mod=classifier_mod,
                model=model,
                enc=enc,
                classifier_prov=classifier_prov,
                repo_stage_dir=repo_stage_dir,
                tmp_cache_dir=tmp_cache_dir,
                token=token,
                device=device,
                gpu_bs=gpu_bs,
                n_workers=n_workers,
                max_shards_override=max_shards_override,
            )
            reports_by_slug[src.source_slug] = rep
            # Replace any prior shard entries for this source_slug cleanly
            prefix = f"data/{src.source_slug}/"
            shards_by_uri = {u: s for u, s in shards_by_uri.items() if not u.startswith(prefix)}
            for entry in new_entries:
                shards_by_uri[entry.uri] = entry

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
            ledger = ledger.append(rec)
            errors = ledger.verify()
            if errors:
                raise RuntimeError(f"Provenance verification failed for {target_repo}: {errors}")
            ledger.save(ledger_path)

            all_reports = list(reports_by_slug.values())
            all_record_ids = [r.record_id for r in ledger.records]
            all_licenses = [
                x.strip()
                for r in all_reports
                for x in str(r.get("license", "")).split(",")
                if x.strip()
            ]
            manifest = DataManifest(
                name=target_repo,
                version=recipe.recipe_name,
                tokenizer_id="Qwen/Qwen4-35B-A3B",
                format="parquet",
                shards=tuple(shards_by_uri[k] for k in sorted(shards_by_uri)),
            )
            (prov_dir / "manifest.json").write_text(
                json.dumps(manifest.to_dict(), indent=2), encoding="utf-8"
            )
            (prov_dir / "curation_report.json").write_text(
                json.dumps(
                    {
                        "repo_id": target_repo,
                        "domain": domain,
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
                domain=domain,
                recipe_name=recipe.recipe_name,
                classifier_provenance=classifier_prov,
                source_reports=all_reports,
                licenses=all_licenses,
                ledger_record_ids=all_record_ids,
            )
            (repo_stage_dir / "README.md").write_text(card, encoding="utf-8")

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
                    folder_path=str(repo_stage_dir),
                    repo_id=target_repo,
                    repo_type="dataset",
                    commit_message=f"Add curated {src.source_slug} shards + verified provenance ({recipe.recipe_name})",
                    ignore_patterns=["_tmp/*", "*.tmp"],
                )
                info = api.dataset_info(target_repo)
                published_sha = str(info.sha or "main")
                print(f"    PUBLISHED {target_repo} [{src.source_slug}] @ {published_sha}", flush=True)

                if clean_after_source:
                    src_dir = repo_stage_dir / "data" / src.source_slug
                    if src_dir.exists():
                        shutil.rmtree(src_dir, ignore_errors=True)
                    print(f"    Cleaned local staged Parquet for {src.source_slug}", flush=True)

        summary["repos"][target_repo] = {
            "domain": domain,
            "published_sha": published_sha,
            "sources": list(reports_by_slug.values()),
            "manifest_shards": len(shards_by_uri),
            "ledger_records": [r.record_id for r in ledger.records],
        }

    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate and publish OSAI Labs datasets on Hugging Face")
    parser.add_argument("--recipe", type=Path, default=Path("recipes/data/osailabs_nemotron_v1.yaml"))
    parser.add_argument("--work-dir", type=Path, default=Path("/content/osai_curate"))
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--gpu-bs", type=int, default=2048, help="Batch size (1024-2048 recommended on Blackwell)")
    parser.add_argument("--workers", type=int, default=24, help="Parallel tiktoken worker threads")
    parser.add_argument("--only-repo", action="append", default=None, help="Filter to specific target repo(s)")
    parser.add_argument("--only-source", action="append", default=None, help="Filter to specific source slug(s)")
    parser.add_argument("--max-shards", type=int, default=None, help="Optional per-source shard cap for pilot runs")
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
    )


if __name__ == "__main__":
    main()
