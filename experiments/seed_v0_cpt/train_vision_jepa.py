"""Multimodal Vision-Text JEPA + PLE Training over Hugging Face Embedded-Image Parquet Datasets.

Supports two stages atop private `OSAILABS/model1-seed-ckpt`:
  - `align` (Stage 1): Freezes the pretrained text trunk & text EMA-JEPA anchor while training the
    Native-Resolution 2D-RoPE `VisionJepaBridge` (Image-Space I-JEPA + Bidirectional Vision<->Text
    JEPA + InfoNCE + Joint Isotropic Reg + Multimodal Caption/QA CE).
  - `joint` (Stage 2): Unfreezes the text backbone, attaches zero-shock Ring-Isolated PLE (`d_ple=64`),
    and jointly trains multimodal vision-language + text-JEPA while preserving text capabilities.

Default high-quality ungated HF image-text sources (all embedded image bytes in Parquet):
  - `lmms-lab/LLaVA-ReCap-558K` (dense visual recaptions of 558K real-world scenes)
  - `HuggingFaceM4/FineVision` (`densefusion_1m`, `sharegpt4o`, `localized_narratives`, `CoSyn_400k_chart`)
    filtered by FineVision's built-in visual-dependency and image-correspondence quality ratings.

Usage (Blackwell GPU):
    python -m experiments.seed_v0_cpt.train_vision_jepa \
        --seed-tag seed-v0-rl \
        --run-tag seed-v0-vis-s1 \
        --stage align \
        --steps 4000 \
        --batch-size 64 \
        --hf-push-every 1000
"""

from __future__ import annotations

import argparse
import io
import json
import math
import queue
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.seed_v0_cpt.hf_sync import (
    DEFAULT_PRIVATE_CKPT_REPO,
    download_seed_bundle,
    upload_checkpoint_tag,
)
from experiments.seed_v0_cpt.jepa import MultiSpanJepaConfig, MultiSpanJepaHead
from experiments.seed_v0_cpt.kernels import chunked_linear_ce
from experiments.seed_v0_cpt.model import SeedV0Model
from experiments.seed_v0_cpt.optim import BatchedMuonAdamW
from experiments.seed_v0_cpt.ple import PerLayerEmbeddingBank, PLEConfig
from experiments.seed_v0_cpt.tokenizer import Model1Tokenizer64K
from experiments.seed_v0_cpt.train_cpt import (
    DEFAULT_DOMAIN_REPOS,
    StreamingHFMixLoader,
    build_eval_batches,
    discover_domain_pools,
    evaluate_domains,
)
from experiments.seed_v0_cpt.vision_jepa import (
    VISION_END_ID,
    VISION_PATCH_ID,
    VISION_START_ID,
    VisionJepaBridge,
    VisionJepaConfig,
    connector_isometry_loss,
    connector_variance_loss,
)

# ImageNet RGB normalization constants
_IMG_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_IMG_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


@dataclass(frozen=True)
class VisionSourceSpec:
    name: str
    repo_id: str
    subdir_prefix: str | None
    weight: float
    schema_kind: str  # "llava_recap" | "finevision" | "imagenet_vl" | "class_label"
    min_corr_rating: int = 4
    min_vis_dep: int = 3
    label_prefix: str = "Label"
    min_target_len: int = 8


DEFAULT_VISION_SOURCES: tuple[VisionSourceSpec, ...] = (
    VisionSourceSpec(
        name="llava_recap_558k",
        repo_id="lmms-lab/LLaVA-ReCap-558K",
        subdir_prefix="data/",
        weight=0.50,
        schema_kind="llava_recap",
    ),
    VisionSourceSpec(
        name="fv_densefusion",
        repo_id="HuggingFaceM4/FineVision",
        subdir_prefix="densefusion_1m/",
        weight=0.20,
        schema_kind="finevision",
        min_corr_rating=4,
        min_vis_dep=3,
    ),
    VisionSourceSpec(
        name="fv_sharegpt4o",
        repo_id="HuggingFaceM4/FineVision",
        subdir_prefix="sharegpt4o/",
        weight=0.15,
        schema_kind="finevision",
        min_corr_rating=4,
        min_vis_dep=3,
    ),
    VisionSourceSpec(
        name="fv_localized_narr",
        repo_id="HuggingFaceM4/FineVision",
        subdir_prefix="localized_narratives/",
        weight=0.10,
        schema_kind="finevision",
        min_corr_rating=4,
        min_vis_dep=3,
    ),
    VisionSourceSpec(
        name="fv_cosyn_chart",
        repo_id="HuggingFaceM4/FineVision",
        subdir_prefix="CoSyn_400k_chart/",
        weight=0.05,
        schema_kind="finevision",
        min_corr_rating=4,
        min_vis_dep=3,
    ),
)

LABELLED_VISION_SOURCES: tuple[VisionSourceSpec, ...] = (
    VisionSourceSpec(
        name="imagenet_vl",
        repo_id="visual-layer/imagenet-1k-vl-enriched",
        subdir_prefix="data/",
        weight=0.35,
        schema_kind="imagenet_vl",
        label_prefix="Label",
    ),
    VisionSourceSpec(
        name="sun397",
        repo_id="tanganke/sun397",
        subdir_prefix="data/",
        weight=0.10,
        schema_kind="class_label",
        label_prefix="Scene",
    ),
    VisionSourceSpec(
        name="food101",
        repo_id="ethz/food101",
        subdir_prefix="data/",
        weight=0.10,
        schema_kind="class_label",
        label_prefix="Food",
    ),
    VisionSourceSpec(
        name="fv_densefusion",
        repo_id="HuggingFaceM4/FineVision",
        subdir_prefix="densefusion_1m/",
        weight=0.15,
        schema_kind="finevision",
        min_corr_rating=4,
        min_vis_dep=3,
    ),
    VisionSourceSpec(
        name="fv_sharegpt4o",
        repo_id="HuggingFaceM4/FineVision",
        subdir_prefix="sharegpt4o/",
        weight=0.10,
        schema_kind="finevision",
        min_corr_rating=4,
        min_vis_dep=3,
    ),
    VisionSourceSpec(
        name="fv_cosyn_chart",
        repo_id="HuggingFaceM4/FineVision",
        subdir_prefix="CoSyn_400k_chart/",
        weight=0.10,
        schema_kind="finevision",
        min_corr_rating=4,
        min_vis_dep=3,
    ),
    VisionSourceSpec(
        name="llava_recap_558k",
        repo_id="lmms-lab/LLaVA-ReCap-558K",
        subdir_prefix="data/",
        weight=0.10,
        schema_kind="llava_recap",
    ),
)


@dataclass(frozen=True)
class VisionShardPool:
    spec: VisionSourceSpec
    train_shards: list[str]
    eval_shards: list[str]


def discover_vision_pools(sources: tuple[VisionSourceSpec, ...]) -> list[VisionShardPool]:
    from huggingface_hub import HfApi  # type: ignore[import-not-found]

    api = HfApi()
    repo_files_cache: dict[str, list[str]] = {}
    pools: list[VisionShardPool] = []

    for spec in sources:
        if spec.weight <= 0.0:
            continue
        if spec.repo_id not in repo_files_cache:
            info = api.dataset_info(spec.repo_id)
            repo_files_cache[spec.repo_id] = sorted(
                s.rfilename for s in (info.siblings or []) if s.rfilename.endswith(".parquet")
            )
        files = repo_files_cache[spec.repo_id]
        if spec.subdir_prefix:
            files = [f for f in files if f.startswith(spec.subdir_prefix)]
        if len(files) < 2:
            continue

        # Prefer official train vs validation/test splits when present; else hold out final shard
        train_files = [f for f in files if "/train" in f or f.startswith("train")]
        eval_files = [
            f
            for f in files
            if "/val" in f or "/test" in f or f.startswith("val") or f.startswith("test")
        ]
        if train_files and eval_files:
            pools.append(
                VisionShardPool(
                    spec=spec,
                    train_shards=train_files,
                    eval_shards=[eval_files[0]],
                )
            )
        else:
            pools.append(
                VisionShardPool(
                    spec=spec,
                    train_shards=files[:-1],
                    eval_shards=[files[-1]],
                )
            )
    if not pools:
        raise RuntimeError("No multimodal Parquet shards found across configured HF vision repos.")
    return pools


def _extract_class_names(pf: Any) -> list[str]:
    """Read Hugging Face ClassLabel names from Parquet Arrow schema metadata."""
    meta = pf.schema_arrow.metadata or {}
    raw = meta.get(b"huggingface")
    if not raw:
        return []
    try:
        hf_meta = json.loads(raw.decode("utf-8", errors="ignore"))
        feats = hf_meta.get("info", {}).get("features", {})
        lbl = feats.get("label", {})
        names = lbl.get("names", [])
        return [str(x) for x in names] if isinstance(names, list) else []
    except Exception:
        return []


def _format_class_label(raw_name: str, *, primary_only: bool = True) -> str:
    txt = raw_name.split(",")[0] if primary_only else raw_name
    return txt.replace("_", " ").replace("/", " ").strip()


def _parse_vision_row(
    row: dict[str, Any], spec: VisionSourceSpec, class_names: list[str]
) -> tuple[bytes, str, str] | None:
    """Parse one Parquet row into `(image_bytes, prompt_text, target_text)` or None."""
    if spec.schema_kind == "imagenet_vl":
        img_obj = row.get("image")
        img_bytes = img_obj.get("bytes") if isinstance(img_obj, dict) else None
        if not img_bytes:
            return None
        lbl_val = row.get("label")
        if lbl_val is None:
            return None
        if isinstance(lbl_val, int) and 0 <= lbl_val < len(class_names):
            cls_name = _format_class_label(class_names[lbl_val], primary_only=True)
        else:
            cls_name = _format_class_label(str(lbl_val), primary_only=True)
        if not cls_name:
            return None

        cap = str(row.get("caption_enriched") or "").strip().replace("\n", " ")
        objs: list[str] = []
        raw_bboxes = row.get("label_bbox_enriched")
        if isinstance(raw_bboxes, list):
            seen: set[str] = {cls_name.lower()}
            for item in raw_bboxes:
                if not isinstance(item, dict):
                    continue
                conf = float(item.get("confidence", 0.0) or 0.0)
                olbl = str(item.get("label", "")).strip()
                if conf >= 0.45 and olbl and olbl.lower() not in seen:
                    seen.add(olbl.lower())
                    objs.append(olbl)
                    if len(objs) >= 4:
                        break
        parts = [f"{spec.label_prefix}: {cls_name}."]
        if objs:
            parts.append(f"Objects: {', '.join(objs)}.")
        if cap:
            parts.append(cap)
        return (img_bytes, "", " ".join(parts))

    if spec.schema_kind == "class_label":
        img_obj = row.get("image")
        img_bytes = img_obj.get("bytes") if isinstance(img_obj, dict) else None
        if not img_bytes:
            return None
        lbl_val = row.get("label")
        if lbl_val is None:
            return None
        if isinstance(lbl_val, int) and 0 <= lbl_val < len(class_names):
            cls_name = _format_class_label(class_names[lbl_val], primary_only=True)
        else:
            cls_name = _format_class_label(str(lbl_val), primary_only=True)
        if not cls_name:
            return None
        return (img_bytes, "", f"{spec.label_prefix}: {cls_name}.")

    if spec.schema_kind == "llava_recap":
        img_obj = row.get("image")
        img_bytes = img_obj.get("bytes") if isinstance(img_obj, dict) else None
        convs = row.get("conversations") or []
        if not img_bytes or not convs:
            return None
        target = ""
        for turn in convs:
            frm = str(turn.get("from", "")).lower()
            val = str(turn.get("value", "")).replace("<image>", "").strip()
            if frm in ("gpt", "assistant") and val:
                target = val
                break
        if len(target) >= 12:
            return (img_bytes, "", target)
        return None

    # Default: FineVision schema
    ic_min = row.get("image_correspondence_min")
    vd_min = row.get("visual_dependency_min")
    if ic_min is not None and int(ic_min) < spec.min_corr_rating:
        return None
    if vd_min is not None and int(vd_min) < spec.min_vis_dep:
        return None
    imgs = row.get("images") or []
    texts = row.get("texts") or []
    if not imgs or not texts:
        return None
    img_obj = imgs[0]
    img_bytes = img_obj.get("bytes") if isinstance(img_obj, dict) else None
    if not img_bytes:
        return None
    turn = texts[0]
    prompt = str(turn.get("user", "")).replace("<image>", "").strip()
    target = str(turn.get("assistant", "")).strip()
    low_p = prompt.lower()
    if (not prompt) or (
        len(prompt) < 80
        and any(k in low_p for k in ("describe", "caption", "what do you see", "detail"))
        and "?" not in prompt
    ):
        prompt = ""
    if len(target) >= int(spec.min_target_len):
        return (img_bytes, prompt, target)
    return None


def _parquet_read_columns(cols: set[str], spec: VisionSourceSpec) -> list[str]:
    if spec.schema_kind == "imagenet_vl":
        want = ["image", "label", "caption_enriched", "label_bbox_enriched"]
    elif spec.schema_kind == "class_label":
        want = ["image", "label"]
    elif spec.schema_kind == "llava_recap":
        want = ["image", "conversations"]
    else:
        want = ["images", "texts", "image_correspondence_min", "visual_dependency_min"]
    return [c for c in want if c in cols]


def _extract_image_text_pairs(
    local_path: str, spec: VisionSourceSpec, *, max_rows: int | None = None
) -> list[tuple[bytes, str, str]]:
    """Return list of `(image_bytes, prompt_text, target_text)` tuples from one Parquet shard."""
    import pyarrow.parquet as pq  # type: ignore[import-not-found]

    pf = pq.ParquetFile(local_path)
    cols = set(pf.schema_arrow.names)
    class_names = _extract_class_names(pf)
    read_cols = _parquet_read_columns(cols, spec)
    pairs: list[tuple[bytes, str, str]] = []
    for batch in pf.iter_batches(batch_size=512, columns=read_cols):
        for row in batch.to_pylist():
            parsed = _parse_vision_row(row, spec, class_names)
            if parsed is not None:
                pairs.append(parsed)
                if max_rows is not None and len(pairs) >= max_rows:
                    return pairs
    return pairs


def _decode_image_bytes(img_bytes: bytes, image_size: int) -> np.ndarray | None:
    """Decode RGB image bytes -> normalized CHW float32 array `[3, H, W]`."""
    from PIL import Image  # type: ignore[import-not-found]

    try:
        with Image.open(io.BytesIO(img_bytes)) as im:
            rgb = im.convert("RGB").resize((image_size, image_size), Image.Resampling.BICUBIC)
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
            chw = np.transpose(arr, (2, 0, 1))
            return (chw - _IMG_MEAN) / _IMG_STD
    except Exception:
        return None


def _pack_multimodal_batch(
    decoded: list[tuple[np.ndarray, str, str]],
    tokenizer: Model1Tokenizer64K,
    *,
    n_vis_tokens: int,
    max_text_len: int,
) -> dict[str, np.ndarray]:
    """Pack batch into aligned multimodal sequence + pure-text JEPA sequence."""
    b_size = len(decoded)
    # Multimodal sequence: [<|vision_start|>, <|vision_patch|> x N_v, <|vision_end|>, prompt, target, EOD]
    vis_prefix_len = n_vis_tokens + 2
    mm_seq_len = vis_prefix_len + max_text_len
    pad_id = tokenizer.pad_id
    eod_id = tokenizer.eod_id

    images = np.stack([x[0] for x in decoded], axis=0)  # [B, 3, H, W]
    mm_ids = np.full((b_size, mm_seq_len), pad_id, dtype=np.int64)
    mm_targets = np.full((b_size, mm_seq_len), -100, dtype=np.int64)
    vis_mask = np.zeros((b_size, mm_seq_len), dtype=np.bool_)

    txt_ids = np.full((b_size, max_text_len), pad_id, dtype=np.int64)
    txt_mask = np.zeros((b_size, max_text_len), dtype=np.bool_)

    prompts = [f"Question: {p}\nAnswer: " if p else "" for _, p, _ in decoded]
    targets_str = [t for _, _, t in decoded]
    p_toks_list = [
        tokenizer.encode_ordinary(pr) if pr else [] for pr in prompts
    ]
    t_toks_list = tokenizer.encode_ordinary_batch(targets_str, num_threads=8)

    for i, (p_toks, t_toks) in enumerate(zip(p_toks_list, t_toks_list, strict=True)):
        mm_ids[i, 0] = VISION_START_ID
        mm_ids[i, 1 : 1 + n_vis_tokens] = VISION_PATCH_ID
        vis_mask[i, 1 : 1 + n_vis_tokens] = True
        mm_ids[i, 1 + n_vis_tokens] = VISION_END_ID

        # Truncate prompt gently so answer/caption always fits
        p_use = p_toks[: min(len(p_toks), max(16, max_text_len // 3))]
        rem = max_text_len - len(p_use)
        t_use = [*t_toks[:max(1, rem - 1)], eod_id]
        full_txt = (p_use + t_use)[:max_text_len]
        mm_ids[i, vis_prefix_len : vis_prefix_len + len(full_txt)] = full_txt

        # Next-token shift targets ONLY for assistant/caption tokens!
        # Predicting token at pos `k` uses logits from pos `k - 1`
        ans_start = vis_prefix_len + len(p_use)
        ans_end = vis_prefix_len + len(full_txt)
        for pos in range(ans_start, ans_end):
            mm_targets[i, pos - 1] = mm_ids[i, pos]

        # Pure-text target/caption tokens for leak-free Cross-Modal Vision <-> Text JEPA
        jepa_toks = t_toks[:max_text_len]
        if not jepa_toks:
            jepa_toks = [eod_id]
        txt_ids[i, : len(jepa_toks)] = jepa_toks
        txt_mask[i, : len(jepa_toks)] = True

    return {
        "images": images,
        "mm_ids": mm_ids,
        "mm_targets": mm_targets,
        "vis_mask": vis_mask,
        "txt_ids": txt_ids,
        "txt_mask": txt_mask,
    }


class StreamingHFVisionLoader:
    """Async multi-threaded HF Parquet image-text streamer with parallel JPEG decoding."""

    def __init__(
        self,
        pools: list[VisionShardPool],
        tokenizer: Model1Tokenizer64K,
        *,
        image_size: int = 256,
        n_vis_tokens: int = 64,
        max_text_len: int = 128,
        batch_size: int = 64,
        seed: int = 42,
        decode_workers: int = 16,
        prefetch_batches: int = 6,
        cache_dir: str | Path = "/content/osai_cpt/hf_vision_cache",
    ) -> None:
        self.pools = pools
        self.tokenizer = tokenizer
        self.image_size = int(image_size)
        self.n_vis_tokens = int(n_vis_tokens)
        self.max_text_len = int(max_text_len)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.decode_workers = int(decode_workers)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._queue: queue.Queue[dict[str, np.ndarray]] = queue.Queue(maxsize=max(2, prefetch_batches))
        self._stop = threading.Event()
        self._err: BaseException | None = None
        self._src_counts: dict[str, int] = {p.spec.name: 0 for p in pools}
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

        try:
            rng = random.Random(self.seed)
            weights = [p.spec.weight for p in self.pools]
            w_sum = sum(weights)
            norm_weights = [w / w_sum for w in weights]

            # Deterministic exact per-batch quotas matching source weights (eliminates shard starvation!)
            raw_counts = [w * self.batch_size for w in norm_weights]
            base_counts = [math.floor(c) for c in raw_counts]
            rem_slots = self.batch_size - sum(base_counts)
            fracs = sorted(
                range(len(self.pools)), key=lambda i: raw_counts[i] - base_counts[i], reverse=True
            )
            for idx in fracs[:rem_slots]:
                base_counts[idx] += 1

            cache_root = self.cache_dir.resolve()

            class _VisionSourceCursor:
                def __init__(self, pool: VisionShardPool, cur_seed: int) -> None:
                    self.pool = pool
                    self._rng = random.Random(cur_seed)
                    self.shards = list(pool.train_shards)
                    self._rng.shuffle(self.shards)
                    self.shard_idx = 0
                    self._cur_lp: str | None = None
                    self._batch_iter: Any = None
                    self._class_names: list[str] = []
                    self._buf: list[tuple[bytes, str, str]] = []

                def _evict_current(self) -> None:
                    if not self._cur_lp:
                        return
                    try:
                        p_obj = Path(self._cur_lp)
                        real_p = p_obj.resolve()
                        p_obj.unlink(missing_ok=True)
                        if real_p.exists() and str(real_p).startswith(str(cache_root)):
                            real_p.unlink(missing_ok=True)
                    except OSError:
                        pass
                    self._cur_lp = None

                def _open_next(self) -> None:
                    self._evict_current()
                    if self.shard_idx >= len(self.shards):
                        self._rng.shuffle(self.shards)
                        self.shard_idx = 0
                    shard = self.shards[self.shard_idx]
                    self.shard_idx += 1
                    lp = hf_hub_download(
                        repo_id=self.pool.spec.repo_id,
                        repo_type="dataset",
                        filename=shard,
                        cache_dir=str(cache_root),
                    )
                    self._cur_lp = lp
                    pf = pq.ParquetFile(lp)
                    self._class_names = _extract_class_names(pf)
                    read_cols = _parquet_read_columns(set(pf.schema_arrow.names), self.pool.spec)
                    self._batch_iter = pf.iter_batches(batch_size=256, columns=read_cols)

                def take_pairs(self, n_need: int, stop_ev: threading.Event) -> list[tuple[bytes, str, str]]:
                    while len(self._buf) < n_need and not stop_ev.is_set():
                        if self._batch_iter is None:
                            self._open_next()
                        try:
                            batch = next(self._batch_iter)
                        except StopIteration:
                            self._batch_iter = None
                            continue
                        parsed_chunk: list[tuple[bytes, str, str]] = []
                        for row in batch.to_pylist():
                            item = _parse_vision_row(row, self.pool.spec, self._class_names)
                            if item is not None:
                                parsed_chunk.append(item)
                        if parsed_chunk:
                            self._rng.shuffle(parsed_chunk)
                            self._buf.extend(parsed_chunk)
                    out = self._buf[:n_need]
                    del self._buf[:n_need]
                    return out

            # Run one lightweight prefetch thread per source so HF shard downloads, Parquet I/O,
            # and PIL decoding across all 7 sources happen fully in parallel (zero GPU stalls!).
            per_src_workers = max(2, self.decode_workers // max(1, len(self.pools)))
            src_queues: list[queue.Queue[list[tuple[np.ndarray, str, str]]]] = [
                queue.Queue(maxsize=4) for _ in self.pools
            ]
            src_errs: list[BaseException | None] = [None for _ in self.pools]

            def _source_producer(si: int, pool: VisionShardPool, cnt: int) -> None:
                try:
                    cur = _VisionSourceCursor(pool, self.seed + 101 * (si + 1))
                    dpool: list[tuple[np.ndarray, str, str]] = []
                    with ThreadPoolExecutor(max_workers=per_src_workers) as ex:
                        while not self._stop.is_set():
                            pull = max(cnt * 2, 64)
                            raw_chunk = cur.take_pairs(pull, self._stop)
                            if not raw_chunk:
                                break
                            imgs = list(
                                ex.map(lambda r: _decode_image_bytes(r[0], self.image_size), raw_chunk)
                            )
                            for arr, (_, prm, tgt) in zip(imgs, raw_chunk, strict=True):
                                if arr is not None:
                                    dpool.append((arr, prm, tgt))
                            while len(dpool) >= cnt and not self._stop.is_set():
                                take = dpool[:cnt]
                                del dpool[:cnt]
                                while not self._stop.is_set():
                                    try:
                                        src_queues[si].put(take, timeout=0.5)
                                        break
                                    except queue.Full:
                                        continue
                except BaseException as exc:
                    src_errs[si] = exc

            producers: list[threading.Thread] = []
            for si, (pool, cnt) in enumerate(zip(self.pools, base_counts, strict=True)):
                if cnt > 0:
                    th = threading.Thread(
                        target=_source_producer, args=(si, pool, cnt), daemon=True
                    )
                    th.start()
                    producers.append(th)

            while not self._stop.is_set():
                batch_items: list[tuple[np.ndarray, str, str]] = []
                for si, (pool, cnt) in enumerate(zip(self.pools, base_counts, strict=True)):
                    if cnt <= 0:
                        continue
                    while not self._stop.is_set():
                        if src_errs[si] is not None:
                            raise RuntimeError(
                                f"Vision source producer [{pool.spec.name}] failed"
                            ) from src_errs[si]
                        try:
                            take = src_queues[si].get(timeout=0.5)
                            batch_items.extend(take)
                            self._src_counts[pool.spec.name] += len(take)
                            break
                        except queue.Empty:
                            continue
                if self._stop.is_set():
                    return
                if len(batch_items) < self.batch_size:
                    continue
                rng.shuffle(batch_items)
                packed = _pack_multimodal_batch(
                    batch_items[: self.batch_size],
                    self.tokenizer,
                    n_vis_tokens=self.n_vis_tokens,
                    max_text_len=self.max_text_len,
                )
                while not self._stop.is_set():
                    try:
                        self._queue.put(packed, timeout=0.5)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            self._err = exc

    def next_batch(self, device: torch.device) -> dict[str, torch.Tensor]:
        while True:
            if self._err is not None:
                raise RuntimeError("StreamingHFVisionLoader failed") from self._err
            try:
                raw = self._queue.get(timeout=0.5)
                return {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in raw.items()}
            except queue.Empty:
                continue

    def source_summary(self) -> dict[str, float]:
        tot = max(1, sum(self._src_counts.values()))
        return {k: round(100.0 * v / tot, 1) for k, v in self._src_counts.items()}

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)


def build_vision_eval_batches(
    pools: list[VisionShardPool],
    tokenizer: Model1Tokenizer64K,
    *,
    image_size: int = 256,
    n_vis_tokens: int = 64,
    max_text_len: int = 128,
    eval_size: int = 192,
    batch_size: int = 64,
    cache_dir: str | Path = "/content/osai_cpt/hf_vision_cache",
) -> tuple[list[dict[str, np.ndarray]], list[tuple[str, str]], list[dict[str, np.ndarray]]]:
    """Build deterministic held-out mixed & pure-label eval batches + diverse caption previews."""
    from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

    by_pool: list[list[tuple[np.ndarray, str, str, str]]] = []
    label_items: list[tuple[np.ndarray, str, str]] = []
    per_pool = max(24, (eval_size + len(pools) - 1) // max(1, len(pools)))

    for pool in pools:
        lp = hf_hub_download(
            repo_id=pool.spec.repo_id,
            repo_type="dataset",
            filename=pool.eval_shards[0],
            cache_dir=str(cache_dir),
        )
        pairs = _extract_image_text_pairs(lp, pool.spec, max_rows=per_pool * 3)
        pool_rows: list[tuple[np.ndarray, str, str, str]] = []
        for img_b, prm, tgt in pairs:
            arr = _decode_image_bytes(img_b, image_size)
            if arr is None:
                continue
            pool_rows.append((arr, prm, tgt, pool.spec.name))
            if pool.spec.schema_kind in ("imagenet_vl", "class_label") and len(pool_rows) <= 32:
                label_items.append((arr, prm, tgt))
            if len(pool_rows) >= per_pool:
                break
        if pool_rows:
            by_pool.append(pool_rows)

    # Interleave sources round-robin so every eval batch & sample[0..3] covers all sources
    items: list[tuple[np.ndarray, str, str]] = []
    previews: list[tuple[str, str]] = []
    max_len = max((len(r) for r in by_pool), default=0)
    for idx in range(max_len):
        for rlist in by_pool:
            if idx < len(rlist):
                arr, prm, tgt, sname = rlist[idx]
                items.append((arr, prm, tgt))
                previews.append((sname, tgt[:160]))

    batches: list[dict[str, np.ndarray]] = []
    for i in range(0, len(items) - batch_size + 1, batch_size):
        batches.append(
            _pack_multimodal_batch(
                items[i : i + batch_size],
                tokenizer,
                n_vis_tokens=n_vis_tokens,
                max_text_len=max_text_len,
            )
        )

    label_batches: list[dict[str, np.ndarray]] = []
    if len(label_items) >= batch_size:
        label_rng = random.Random(123)
        label_rng.shuffle(label_items)
        label_batches.append(
            _pack_multimodal_batch(
                label_items[:batch_size],
                tokenizer,
                n_vis_tokens=n_vis_tokens,
                max_text_len=max_text_len,
            )
        )
    return batches, previews, label_batches


@torch.no_grad()
def evaluate_vision_jepa(
    model: SeedV0Model,
    jepa_head: MultiSpanJepaHead,
    vbridge: VisionJepaBridge,
    eval_batches: list[dict[str, np.ndarray]],
    *,
    device: torch.device,
    n_loops: int = 2,
) -> dict[str, float]:
    """Measure retrieval R@1/R@5 (batch=64), real vs shuffled VLM CE grounding gap, and JEPA SL1."""
    was_m, was_j, was_v = model.training, jepa_head.training, vbridge.training
    model.eval()
    jepa_head.eval()
    vbridge.eval()
    use_bf16 = device.type == "cuda"

    ce_real_sum = 0.0
    ce_shuf_sum = 0.0
    r1_sum = 0.0
    r5_sum = 0.0
    v2t_sum = 0.0
    img_sl1_sum = 0.0
    vcos_sum = 0.0
    n_b = max(1, len(eval_batches))

    for raw in eval_batches:
        b = {k: torch.from_numpy(v).to(device) for k, v in raw.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            vis_embeds, z_vis, pred_t = vbridge.encode_for_trunk(b["images"])
            _, post_off_cos = connector_isometry_loss(vis_embeds, z_vis, pred_t)
            _, loss_real = model(
                b["mm_ids"],
                targets=b["mm_targets"],
                return_logits=False,
                n_loops=n_loops,
                visual_embeds=vis_embeds,
                visual_mask=b["vis_mask"],
                ignore_index=-100,
            )
            # Shuffled images control: proves model reads the actual image instead of language prior!
            vis_shuf = torch.roll(vis_embeds, shifts=1, dims=0)
            _, loss_shuf = model(
                b["mm_ids"],
                targets=b["mm_targets"],
                return_logits=False,
                n_loops=n_loops,
                visual_embeds=vis_shuf,
                visual_mask=b["vis_mask"],
                ignore_index=-100,
            )
            _, txt_partial = model.run_trunk(b["txt_ids"], n_loops=n_loops)
            z_txt = jepa_head.state_proj(txt_partial)
            z_txt_tgt = (
                jepa_head.target_proj(txt_partial)
                if jepa_head.target_proj is not None
                else z_txt
            )
            z_tgt_all, z_vis_tgt = vbridge.encode_target_latents(b["images"])
            _, s_img = vbridge.compute_image_jepa_loss(b["images"], cached_z_tgt_all=z_tgt_all)
            _, s_xm = vbridge.compute_cross_modal_jepa_loss(
                b["images"],
                z_txt,
                z_txt_tgt,
                text_mask=b["txt_mask"],
                cached_z_vis=z_vis,
                cached_pred_t=pred_t,
                cached_z_vis_tgt=z_vis_tgt,
            )

            # Image -> Text retrieval R@1 and R@5 using cross-attended JEPA predictor `pred_t`
            v_vec = F.normalize(pred_t.float(), dim=-1, eps=1e-6)
            w_m = b["txt_mask"].float().unsqueeze(-1)
            t_pool = (z_txt.float() * w_m).sum(dim=1) / w_m.sum(dim=1).clamp_min(1.0)
            t_vec = F.normalize(t_pool, dim=-1, eps=1e-6)
            sim = v_vec @ t_vec.t()
            labels = torch.arange(sim.size(0), device=device)
            r1 = float((sim.argmax(dim=-1) == labels).float().mean().item()) * 100.0
            top5 = sim.topk(min(5, sim.size(1)), dim=-1).indices
            r5 = float((top5 == labels.unsqueeze(1)).any(dim=1).float().mean().item()) * 100.0

        assert loss_real is not None and loss_shuf is not None
        ce_real_sum += float(loss_real.item())
        ce_shuf_sum += float(loss_shuf.item())
        r1_sum += r1
        r5_sum += r5
        v2t_sum += s_xm["v2t_sl1"]
        img_sl1_sum += s_img["img_jepa_sl1"]
        vcos_sum += post_off_cos

    if was_m:
        model.train()
    if was_j:
        jepa_head.train()
    if was_v:
        vbridge.train()

    ce_r = ce_real_sum / n_b
    ce_s = ce_shuf_sum / n_b
    return {
        "vlm_ce_real": round(ce_r, 4),
        "vlm_ce_shuf": round(ce_s, 4),
        "grounding_gap": round(ce_s - ce_r, 4),
        "vis_off_cos": round(vcos_sum / n_b, 4),
        "ret_r1_pct": round(r1_sum / n_b, 2),
        "ret_r5_pct": round(r5_sum / n_b, 2),
        "v2t_sl1": round(v2t_sum / n_b, 4),
        "img_jepa_sl1": round(img_sl1_sum / n_b, 4),
    }


@torch.no_grad()
def sample_caption_preview(
    model: SeedV0Model,
    vbridge: VisionJepaBridge,
    tokenizer: Model1Tokenizer64K,
    eval_batch: dict[str, np.ndarray],
    *,
    device: torch.device,
    n_samples: int = 2,
    max_new_tokens: int = 40,
    n_loops: int = 2,
) -> list[str]:
    """Greedy-decode short captions from held-out images to inspect visual grounding directly."""
    was_m, was_v = model.training, vbridge.training
    model.eval()
    vbridge.eval()
    use_bf16 = device.type == "cuda"

    imgs = torch.from_numpy(eval_batch["images"][:n_samples]).to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        vis_embeds, _, _ = vbridge.encode_for_trunk(imgs)
    n_vis = vis_embeds.shape[1]

    prefix = [VISION_START_ID, *([VISION_PATCH_ID] * n_vis), VISION_END_ID]
    seq = torch.tensor(prefix, device=device, dtype=torch.long).unsqueeze(0).expand(n_samples, -1).clone()

    for _ in range(max_new_tokens):
        vis_mask = torch.zeros_like(seq, dtype=torch.bool)
        vis_mask[:, 1 : 1 + n_vis] = True
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits, _ = model(
                seq,
                return_logits=True,
                n_loops=n_loops,
                visual_embeds=vis_embeds,
                visual_mask=vis_mask,
            )
        assert logits is not None
        next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        seq = torch.cat([seq, next_tok], dim=1)

    outputs: list[str] = []
    start = len(prefix)
    for i in range(n_samples):
        gen_ids = seq[i, start:].tolist()
        if tokenizer.eod_id in gen_ids:
            gen_ids = gen_ids[: gen_ids.index(tokenizer.eod_id)]
        outputs.append(tokenizer.decode(gen_ids).strip().replace("\n", " "))

    if was_m:
        model.train()
    if was_v:
        vbridge.train()
    return outputs


def cosine_warmup_scale(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Vision-Text JEPA + PLE Training for Model 1 Seed-v0")
    p.add_argument("--hf-ckpt-repo", type=str, default=DEFAULT_PRIVATE_CKPT_REPO)
    p.add_argument("--seed-tag", type=str, default="seed-v0-rl")
    p.add_argument("--run-tag", type=str, default="seed-v0-vis-s1")
    p.add_argument("--stage", type=str, choices=["align", "joint"], default="align")
    p.add_argument("--work-dir", type=Path, default=Path("/content/osai_cpt"))
    p.add_argument("--local-ckpt-root", type=Path, default=Path("/content/checkpoints/model1-seed-ckpt"))
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--max-text-len", type=int, default=128)
    p.add_argument("--lr-vision", type=float, default=4e-4)
    p.add_argument("--lr-connector", type=float, default=1e-3)
    p.add_argument("--lr-muon", type=float, default=1.2e-4)
    p.add_argument("--lr-adamw", type=float, default=6e-5)
    p.add_argument(
        "--lr-jepa",
        type=float,
        default=None,
        help="Optional LR for Text JEPA head during joint stage (defaults to 2 * lr-adamw with unfreeze ramp)",
    )
    p.add_argument(
        "--text-seq-len",
        type=int,
        default=256,
        help="Sequence length for interleaved OSAILABS text CPT steps and text retention eval",
    )
    p.add_argument("--ortho-mode", type=str, choices=["polar_express", "ns5"], default="polar_express")
    p.add_argument("--cautious-wd", action="store_true")
    p.add_argument("--normuon", action="store_true")
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--w-vlm-ce", type=float, default=1.0)
    p.add_argument("--w-img-jepa", type=float, default=1.0)
    p.add_argument("--w-xm-jepa", type=float, default=1.0)
    p.add_argument("--w-conn-var", type=float, default=0.5)
    p.add_argument("--w-conn-iso", type=float, default=4.0)
    p.add_argument(
        "--reset-connector",
        action="store_true",
        help="Keep pretrained Vision+JEPA weights from --seed-tag while re-initializing trunk_connector",
    )
    p.add_argument(
        "--init-vision-from",
        type=Path,
        default=None,
        help="Optional local checkpoint dir to warm-start Vision Tower + JEPA predictors (fresh trunk_connector)",
    )
    p.add_argument(
        "--init-vision-tag",
        type=str,
        default=None,
        help="Optional private HF checkpoint tag in --hf-ckpt-repo to warm-start Vision Tower + JEPA predictors",
    )
    p.add_argument("--attach-ple", action="store_true")
    p.add_argument("--ple-dim", type=int, default=64)
    p.add_argument(
        "--unfreeze-after",
        type=int,
        default=0,
        help="When stage=align, automatically transition to joint training (unfreeze backbone+PLE) after N steps",
    )
    p.add_argument(
        "--text-interleave-every",
        type=int,
        default=4,
        help="During joint stage, run 1 pure-text OSAILABS CPT+JEPA step every K vision steps (0 disables)",
    )
    p.add_argument("--decode-workers", type=int, default=16)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--hf-push-every", type=int, default=1000)
    p.add_argument("--no-hf-push", action="store_true")
    p.add_argument(
        "--fp8-lm-head",
        action="store_true",
        help="Experimental: per-tensor Blackwell FP8 Cut CE (keep disabled / exact BF16 Cut CE for sharp pretrained logits)",
    )
    p.add_argument(
        "--compile",
        action="store_true",
        help="Enable zero-graph-break torch.compile over the model trunk & Vision-JEPA bridge",
    )
    p.add_argument(
        "--compile-mode",
        type=str,
        choices=["default", "reduce-overhead", "max-autotune-no-cudagraphs"],
        default="default",
        help="torch.compile Inductor mode when --compile is enabled",
    )
    p.add_argument(
        "--vision-mix",
        type=str,
        choices=["labelled", "legacy"],
        default="labelled",
        help="Image-text data mix: 'labelled' (ImageNet-1K VL + SUN397 + Food101 + FineVision + LLaVA-ReCap) or 'legacy'",
    )
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        print(f"Device: {torch.cuda.get_device_name(0)}")

    ckpt_dir = args.local_ckpt_root / "checkpoints" / args.seed_tag
    tok_dir = args.local_ckpt_root / "tokenizer"
    if not (ckpt_dir / "model.safetensors").exists() or not (tok_dir / "tokenizer_config.json").exists():
        ckpt_dir, tok_dir = download_seed_bundle(
            repo_id=args.hf_ckpt_repo, tag=args.seed_tag, local_dir=args.local_ckpt_root
        )

    tokenizer = Model1Tokenizer64K(tok_dir)
    model, seed_meta = SeedV0Model.load_safetensors_dir(ckpt_dir, device=device, load_engrams=True)
    seed_tokens = int(seed_meta.get("tokens_seen", 0))
    seed_step = int(seed_meta.get("step", 0))

    if args.attach_ple and model.ple_bank is None:
        ple_cfg = PLEConfig(
            vocab_size=model.vocab_size,
            n_physical_layers=len(model.all_layers()),
            d_ple=args.ple_dim,
            alpha_init=0.0,
        )
        model.attach_ple_bank_(
            PerLayerEmbeddingBank(ple_cfg, n_rings=model.cfg.n_rings, d_ring=model.cfg.d_ring)
        )
        print(f"Attached zero-shock PLE: d_ple={args.ple_dim}")

    if (ckpt_dir / "jepa_head.safetensors").exists():
        jepa_head = MultiSpanJepaHead.load_safetensors(ckpt_dir, device=device)
    else:
        jepa_head = MultiSpanJepaHead(
            MultiSpanJepaConfig(d_model=model.d_model, d_vocab=model.d_vocab)
        ).to(device)

    init_vis_dir = args.init_vision_from
    if init_vis_dir is None and args.init_vision_tag:
        cand = args.local_ckpt_root / "checkpoints" / args.init_vision_tag
        if not (cand / "vision_jepa.safetensors").exists():
            cand, _ = download_seed_bundle(
                repo_id=args.hf_ckpt_repo, tag=args.init_vision_tag, local_dir=args.local_ckpt_root
            )
        init_vis_dir = cand

    if init_vis_dir is not None and (init_vis_dir / "vision_jepa.safetensors").exists():
        vcfg = VisionJepaConfig(
            d_jepa=jepa_head.cfg.d_jepa,
            n_rings=model.cfg.n_rings,
            d_ring=model.cfg.d_ring,
        )
        vbridge = VisionJepaBridge(vcfg).to(device)
        n_loaded, n_fresh = vbridge.load_pretrained_vision_only_(init_vis_dir)
        print(
            f"Warm-started Vision+JEPA from {init_vis_dir} "
            f"(loaded={n_loaded} tensors, fresh connector={n_fresh} tensors)"
        )
    elif (ckpt_dir / "vision_jepa.safetensors").exists():
        if args.reset_connector:
            vcfg = VisionJepaConfig(
                d_jepa=jepa_head.cfg.d_jepa,
                n_rings=model.cfg.n_rings,
                d_ring=model.cfg.d_ring,
            )
            vbridge = VisionJepaBridge(vcfg).to(device)
            n_loaded, n_fresh = vbridge.load_pretrained_vision_only_(ckpt_dir)
            print(
                f"Resumed Vision+JEPA from [{args.seed_tag}] with fresh trunk_connector "
                f"(loaded={n_loaded} tensors, fresh={n_fresh} tensors)"
            )
        else:
            vbridge = VisionJepaBridge.load_safetensors(ckpt_dir, device=device)
            print(f"Resumed Vision-JEPA bridge from [{args.seed_tag}]")
    else:
        vcfg = VisionJepaConfig(
            d_jepa=jepa_head.cfg.d_jepa,
            n_rings=model.cfg.n_rings,
            d_ring=model.cfg.d_ring,
        )
        vbridge = VisionJepaBridge(vcfg).to(device)
        print(
            f"Initialized Vision-JEPA bridge: total={sum(p.numel() for p in vbridge.parameters()):,} "
            f"(trainable={sum(p.numel() for p in vbridge.parameters() if p.requires_grad):,})"
        )

    # 1 global cross-attended JEPA summary token + (H/32)*(W/32) spatial patch tokens
    n_vis_tokens = 1 + (args.image_size // (vbridge.cfg.patch_size * vbridge.cfg.merge_size)) ** 2
    print(
        f"Stage={args.stage} | image_size={args.image_size} -> {n_vis_tokens} visual tokens (1 global + {n_vis_tokens - 1} spatial) | "
        f"max_text_len={args.max_text_len}"
    )

    # Configure trainability by stage (supports automatic Stage 1 align -> Stage 2 joint unfreeze!)
    backbone_unfrozen = args.stage == "joint"
    model_opt: BatchedMuonAdamW | None = None
    jepa_opt: torch.optim.Optimizer | None = None
    text_loader: StreamingHFMixLoader | None = None
    text_eval_data: dict[str, tuple[np.ndarray, float]] = {}

    def enable_joint_training() -> None:
        nonlocal backbone_unfrozen, model_opt, jepa_opt, text_loader, text_eval_data
        backbone_unfrozen = True
        for p in model.parameters():
            p.requires_grad_(True)
        for p in jepa_head.parameters():
            p.requires_grad_(True)
        if jepa_head.target_proj is not None:
            for p in jepa_head.target_proj.parameters():
                p.requires_grad_(False)
        model.train()
        jepa_head.train()
        model_opt = BatchedMuonAdamW(
            model,
            lr_muon=args.lr_muon,
            lr_adamw=args.lr_adamw,
            gate_mult=2.0,
            engram_lr_mult=2.0,
            ortho_mode=args.ortho_mode,
            cautious_wd=args.cautious_wd,
            use_normuon=args.normuon,
        )
        lr_jepa = float(args.lr_jepa) if args.lr_jepa is not None else float(args.lr_adamw) * 2.0
        jepa_opt = torch.optim.AdamW(
            [p for p in jepa_head.parameters() if p.requires_grad],
            lr=lr_jepa,
            betas=(0.9, 0.95),
            weight_decay=0.01,
            fused=(device.type == "cuda"),
        )
        if args.text_interleave_every > 0 and text_loader is None:
            t_pools = discover_domain_pools(DEFAULT_DOMAIN_REPOS)
            text_eval_data = build_eval_batches(
                t_pools,
                tokenizer,
                seq_len=args.text_seq_len,
                eval_tokens_per_domain=65536,
                cache_dir=args.work_dir / "hf_cache",
            )
            text_loader = StreamingHFMixLoader(
                t_pools,
                tokenizer,
                seq_len=args.text_seq_len,
                batch_size=args.batch_size,
                seed=args.seed + 7,
                tok_threads=12,
                prefetch_batches=12,
                cache_dir=args.work_dir / "hf_cache",
            )
            t_base = evaluate_domains(model, text_eval_data, device=device, n_loops=2)
            print(f"  [Joint Stage Text Baseline R2 (seq={args.text_seq_len})] {json.dumps(t_base.get('mean'))}", flush=True)

    if backbone_unfrozen:
        enable_joint_training()
    else:
        for p in model.parameters():
            p.requires_grad_(False)
        for p in jepa_head.parameters():
            p.requires_grad_(False)
        model.eval()
        jepa_head.eval()

    conn_params = [p for n, p in vbridge.named_parameters() if p.requires_grad and n.startswith("trunk_connector.")]
    enc_params = [p for n, p in vbridge.named_parameters() if p.requires_grad and not n.startswith("trunk_connector.")]
    vis_params = enc_params + conn_params
    vis_opt = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": args.lr_vision, "base_lr": args.lr_vision},
            {"params": conn_params, "lr": args.lr_connector, "base_lr": args.lr_connector},
        ],
        betas=(0.9, 0.95),
        weight_decay=0.01,
        fused=(device.type == "cuda"),
    )

    sources = LABELLED_VISION_SOURCES if args.vision_mix == "labelled" else DEFAULT_VISION_SOURCES
    pools = discover_vision_pools(sources)
    print(f"Vision mix [{args.vision_mix}] ({len(pools)} balanced per-batch sources):")
    for pool in pools:
        print(
            f"  Vision [{pool.spec.name:18s}] w={pool.spec.weight:.2f} | "
            f"train={len(pool.train_shards):3d} | eval={len(pool.eval_shards)} | {pool.spec.repo_id}"
        )

    eval_batches, eval_previews, label_eval_batches = build_vision_eval_batches(
        pools,
        tokenizer,
        image_size=args.image_size,
        n_vis_tokens=n_vis_tokens,
        max_text_len=args.max_text_len,
        eval_size=192,
        batch_size=64,
        cache_dir=args.work_dir / "hf_vision_cache",
    )

    def run_full_eval() -> dict[str, float]:
        ev = evaluate_vision_jepa(model, jepa_head, vbridge, eval_batches, device=device, n_loops=2)
        if label_eval_batches:
            lev = evaluate_vision_jepa(
                model, jepa_head, vbridge, label_eval_batches, device=device, n_loops=2
            )
            ev["label_ce_real"] = lev["vlm_ce_real"]
            ev["label_gap"] = lev["grounding_gap"]
            ev["label_r1_pct"] = lev["ret_r1_pct"]
            ev["label_r5_pct"] = lev["ret_r5_pct"]
        if text_eval_data:
            t_ev = evaluate_domains(model, text_eval_data, device=device, n_loops=2)
            ev["text_mean_loss"] = t_ev.get("mean", {}).get("loss", 0.0)
            ev["text_mean_bpb"] = t_ev.get("mean", {}).get("bpb", 0.0)
        return ev

    base_metrics = run_full_eval()
    print(f"  [Baseline Eval] {json.dumps(base_metrics)}", flush=True)

    loader = StreamingHFVisionLoader(
        pools,
        tokenizer,
        image_size=args.image_size,
        n_vis_tokens=n_vis_tokens,
        max_text_len=args.max_text_len,
        batch_size=args.batch_size,
        seed=args.seed,
        decode_workers=args.decode_workers,
        prefetch_batches=10,
        cache_dir=args.work_dir / "hf_vision_cache",
    )

    run_dir = args.work_dir / "runs" / args.run_tag
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "vision_metrics.jsonl"

    def save_and_push(step_i: int, n_imgs: int, n_txt_tok: int, metrics: dict[str, float]) -> None:
        if not math.isfinite(float(metrics.get("vlm_ce_real", 0.0))):
            raise RuntimeError(f"Refusing to push non-finite vision eval at step={step_i}: {metrics}")
        for nm, p in list(model.named_parameters()) + list(vbridge.named_parameters()):
            if not torch.isfinite(p).all():
                raise RuntimeError(f"Refusing to push checkpoint with non-finite weight {nm!r}")
        ckpt_out = run_dir / "ckpt_latest"
        model.save_safetensors_dir(
            ckpt_out,
            tag=args.run_tag,
            stage=f"vision_jepa_{args.stage}",
            tokens_seen=seed_tokens + n_txt_tok,
            step=seed_step + step_i,
            notes=f"Vision-Text JEPA ({args.stage}, mix={args.vision_mix}) over {n_imgs:,} labelled images.",
            extra={
                "parent_tag": args.seed_tag,
                "vision_mix": args.vision_mix,
                "vision_steps": step_i,
                "images_seen": n_imgs,
                "interleaved_text_tokens": n_txt_tok,
                "vision_eval": metrics,
                "vision_sources_pct": loader.source_summary(),
            },
        )
        jepa_head.save_safetensors(ckpt_out)
        vbridge.save_safetensors(ckpt_out)
        if not args.no_hf_push:
            lbl_str = (
                f" | lbl_gap={metrics['label_gap']:+.4f} lbl_R@1={metrics['label_r1_pct']}%"
                if "label_gap" in metrics
                else ""
            )
            oid = upload_checkpoint_tag(
                ckpt_out,
                tag=args.run_tag,
                repo_id=args.hf_ckpt_repo,
                commit_message=(
                    f"Private Vision-JEPA ({args.stage}, {args.vision_mix}) {args.run_tag}: {n_imgs:,} imgs | "
                    f"R@1={metrics['ret_r1_pct']}% | gap={metrics['grounding_gap']:+.4f}{lbl_str}"
                ),
            )
            print(f"  >>> Pushed private HF {args.hf_ckpt_repo}/checkpoints/{args.run_tag} @ {oid[:10]}", flush=True)

    vbridge.train()
    use_bf16 = device.type == "cuda"
    if args.compile and device.type == "cuda":
        torch._dynamo.config.cache_size_limit = 32
        vbridge.vision_encoder.compile(mode=args.compile_mode)
        vbridge.target_vision_encoder.compile(mode=args.compile_mode)
        run_trunk_fn: Any = torch.compile(model.run_trunk, mode=args.compile_mode)
    else:
        run_trunk_fn = model.run_trunk
    lr_jepa_base = float(args.lr_jepa) if args.lr_jepa is not None else float(args.lr_adamw) * 2.0
    t0 = time.perf_counter()
    images_seen = 0
    text_tokens_seen = 0
    last_eval = base_metrics

    try:
        for step_i in range(1, args.steps + 1):
            if (
                not backbone_unfrozen
                and args.unfreeze_after > 0
                and step_i == args.unfreeze_after + 1
            ):
                print(
                    f"\n>>> Transitioning Stage 1 (align) -> Stage 2 (joint + PLE + text interleave) at step {step_i}!",
                    flush=True,
                )
                enable_joint_training()

            lr_s = cosine_warmup_scale(step_i - 1, args.steps, args.warmup_steps, min_ratio=0.1)
            for pg in vis_opt.param_groups:
                pg["lr"] = float(pg["base_lr"]) * lr_s
            unfreeze_s = (
                min(1.0, float(step_i - args.unfreeze_after) / 200.0)
                if args.unfreeze_after > 0
                else 1.0
            )
            if model_opt is not None:
                # Warmup backbone LR smoothly over 200 steps after unfreezing
                model_opt.set_lr_scale(lr_s * unfreeze_s)
            if jepa_opt is not None:
                for pg in jepa_opt.param_groups:
                    pg["lr"] = lr_jepa_base * lr_s * unfreeze_s

            vis_opt.zero_grad(set_to_none=True)
            if model_opt is not None:
                model_opt.zero_grad(set_to_none=True)
            if jepa_opt is not None:
                jepa_opt.zero_grad(set_to_none=True)

            b = loader.next_batch(device)
            images_seen += int(b["images"].shape[0])

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                # 1. Leak-free pure-text JEPA anchor latents
                if not backbone_unfrozen:
                    with torch.no_grad():
                        _, txt_partial = run_trunk_fn(b["txt_ids"], n_loops=2)
                        z_txt_on = jepa_head.state_proj(txt_partial)
                        z_txt_tgt = (
                            jepa_head.target_proj(txt_partial)
                            if jepa_head.target_proj is not None
                            else z_txt_on
                        )
                else:
                    _, txt_partial = run_trunk_fn(b["txt_ids"], n_loops=2)
                    z_txt_on = jepa_head.state_proj(txt_partial)
                    with torch.no_grad():
                        z_txt_tgt = (
                            jepa_head.target_proj(txt_partial.detach())
                            if jepa_head.target_proj is not None
                            else z_txt_on.detach()
                        )

                # 2. Single-pass Online & EMA ViT encoding shared across I-JEPA, Cross-Modal JEPA & VLM CE
                vis_embeds, z_vis_m, pred_t_m = vbridge.encode_for_trunk(b["images"])
                z_tgt_all, z_vis_tgt = vbridge.encode_target_latents(b["images"])
                loss_img, s_img = vbridge.compute_image_jepa_loss(
                    b["images"], cached_z_tgt_all=z_tgt_all
                )
                loss_xm, s_xm = vbridge.compute_cross_modal_jepa_loss(
                    b["images"],
                    z_txt_on,
                    z_txt_tgt,
                    text_mask=b["txt_mask"],
                    cached_z_vis=z_vis_m,
                    cached_pred_t=pred_t_m,
                    cached_z_vis_tgt=z_vis_tgt,
                )

                # 3. Multimodal Caption/QA CE + Scale-Invariant JEPA Isometry (prevents soft-prompt collapse!)
                loss_cvar = connector_variance_loss(vis_embeds, target_std=0.25)
                loss_iso, post_off_cos = connector_isometry_loss(vis_embeds, z_vis_m, pred_t_m)
                h_vocab, _ = run_trunk_fn(
                    b["mm_ids"],
                    n_loops=2,
                    visual_embeds=vis_embeds,
                    visual_mask=b["vis_mask"],
                )
                loss_ce = chunked_linear_ce(
                    h_vocab,
                    model._lm_head_weight(),
                    b["mm_targets"],
                    ignore_index=-100,
                    use_fp8=args.fp8_lm_head,
                )

                total_loss = (
                    float(args.w_vlm_ce) * loss_ce
                    + float(args.w_img_jepa) * loss_img
                    + float(args.w_xm_jepa) * loss_xm
                    + float(args.w_conn_var) * loss_cvar
                    + float(args.w_conn_iso) * loss_iso
                )

            total_loss.backward()
            gn_v = nn.utils.clip_grad_norm_(vis_params, args.grad_clip)
            gn_m = nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip) if model_opt is not None else None
            gn_j = nn.utils.clip_grad_norm_(jepa_head.parameters(), args.grad_clip) if jepa_opt is not None else None
            mm_ok = torch.isfinite(total_loss.detach()) & torch.isfinite(gn_v)
            if gn_m is not None:
                mm_ok = mm_ok & torch.isfinite(gn_m)
            if gn_j is not None:
                mm_ok = mm_ok & torch.isfinite(gn_j)
            if not bool(mm_ok.item()):
                print(
                    f"  [WARN non-finite MM step={step_i}] loss={float(total_loss.detach().item())} "
                    f"gn_v={float(gn_v.item())} -> skipping step",
                    flush=True,
                )
                vis_opt.zero_grad(set_to_none=True)
                if model_opt is not None:
                    model_opt.zero_grad(set_to_none=True)
                if jepa_opt is not None:
                    jepa_opt.zero_grad(set_to_none=True)
                continue
            vis_opt.step()
            vbridge.ema_update_()

            if model_opt is not None:
                model_opt.step()
                model.update_moe_load_balance_()
            if jepa_opt is not None:
                jepa_opt.step()
                jepa_head.ema_update_()

            # Interleaved pure-text OSAILABS CPT + PLE + Text-JEPA step during Stage 2
            if (
                backbone_unfrozen
                and text_loader is not None
                and model_opt is not None
                and args.text_interleave_every > 0
                and step_i % args.text_interleave_every == 0
            ):
                model_opt.zero_grad(set_to_none=True)
                if jepa_opt is not None:
                    jepa_opt.zero_grad(set_to_none=True)
                tx, ty = text_loader.next_batch(device)
                text_tokens_seen += int(ty.numel())
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    th_vocab, t_partial = run_trunk_fn(tx, n_loops=2)
                    t_ce = chunked_linear_ce(
                        th_vocab, model._lm_head_weight(), ty, use_fp8=args.fp8_lm_head
                    )
                    t_jepa, _ = jepa_head.compute_jepa_losses(model, tx, ty, t_partial)
                    t_tot = t_ce + t_jepa
                t_tot.backward()
                t_gn_m = nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                t_gn_j = (
                    nn.utils.clip_grad_norm_(jepa_head.parameters(), args.grad_clip)
                    if jepa_opt is not None
                    else None
                )
                t_ok = torch.isfinite(t_tot.detach()) & torch.isfinite(t_gn_m)
                if t_gn_j is not None:
                    t_ok = t_ok & torch.isfinite(t_gn_j)
                if bool(t_ok.item()):
                    model_opt.step()
                    model.update_moe_load_balance_()
                    if jepa_opt is not None:
                        jepa_opt.step()
                        jepa_head.ema_update_()
                else:
                    print(
                        f"  [WARN non-finite text-interleave step={step_i}] loss={float(t_tot.detach().item())} -> skipping",
                        flush=True,
                    )
                    model_opt.zero_grad(set_to_none=True)
                    if jepa_opt is not None:
                        jepa_opt.zero_grad(set_to_none=True)

            if step_i % args.log_every == 0 or step_i == 1:
                elapsed = max(1e-3, time.perf_counter() - t0)
                ips = images_seen / elapsed
                vis_bstd = float(vis_embeds.detach().float().std(dim=0).mean().item())
                rec = {
                    "step": step_i,
                    "images_seen": images_seen,
                    "vlm_ce": round(float(loss_ce.detach().item()), 4),
                    "img_sl1": round(s_img["img_jepa_sl1"], 4),
                    "v2t_sl1": round(s_xm["v2t_sl1"], 4),
                    "t2v_sl1": round(s_xm["t2v_sl1"], 4),
                    "nce": round(s_xm["align_nce"], 4),
                    "vis_bstd": round(vis_bstd, 4),
                    "vis_cos": round(post_off_cos, 4),
                    "iso": round(float(loss_iso.detach().item()), 4),
                    "imgs_per_s": round(ips, 1),
                }
                with log_path.open("a", encoding="utf-8") as lf:
                    lf.write(json.dumps(rec) + "\n")
                print(
                    f"  step={step_i:5d}/{args.steps} | imgs={images_seen:7,d} | "
                    f"ce={rec['vlm_ce']:.4f} | v2t={rec['v2t_sl1']:.4f} | "
                    f"nce={rec['nce']:.3f} | bstd={rec['vis_bstd']:.3f} | "
                    f"vcos={rec['vis_cos']:.3f} | iso={rec['iso']:.3f} | "
                    f"{ips:6.1f} img/s | {elapsed/60:.1f}m",
                    flush=True,
                )

            if args.eval_every > 0 and (step_i % args.eval_every == 0 or step_i == args.steps):
                last_eval = run_full_eval()
                print(
                    f"  [EVAL step={step_i}] {json.dumps(last_eval)} | mix={loader.source_summary()}",
                    flush=True,
                )
                if eval_batches:
                    n_prev = min(4, len(eval_previews))
                    gens = sample_caption_preview(
                        model, vbridge, tokenizer, eval_batches[0], device=device, n_samples=n_prev
                    )
                    for gi, gtxt in enumerate(gens):
                        ref_src, ref_txt = eval_previews[gi]
                        print(f"    sample[{gi}] ({ref_src}) GEN: {gtxt[:140]}", flush=True)
                        print(f"    sample[{gi}] ({ref_src}) REF: {ref_txt[:140]}", flush=True)
                with log_path.open("a", encoding="utf-8") as lf:
                    lf.write(json.dumps({"eval_step": step_i, "eval": last_eval}) + "\n")

            if args.hf_push_every > 0 and step_i % args.hf_push_every == 0 and step_i < args.steps:
                save_and_push(step_i, images_seen, text_tokens_seen, last_eval)

        save_and_push(args.steps, images_seen, text_tokens_seen, last_eval)
    finally:
        loader.close()
        if text_loader is not None:
            text_loader.close()

    print(
        f"DONE Vision-JEPA [{args.run_tag}]: {images_seen:,} images, "
        f"+{text_tokens_seen:,} text tok | final={json.dumps(last_eval)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
