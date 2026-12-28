#!/usr/bin/env python3
"""Build an audited 50M-token TinyStories corpus with a 4,096-vocab ByteLevel BPE tokenizer.

Designed for Quartz v0.2 vs. Standard Transformer (FP8) head-to-head training with
compatibility for both HuggingFace `tokenizers` and Zeller's pure-Zig `BpeTokenizer`
(`zeller/src/core/tokenizer.zig`).

Pure Python stdlib is imported at module top level so CPU-only CI (`uv run pytest`,
`uv run ruff check`) works without optional ML/data packages. Heavy dependencies
(`numpy`, `pyarrow`, `tokenizers`) are imported lazily inside functions.

Example (in WSL2 Ubuntu):
    cd /tmp && ~/.local/bin/uv run --no-project \\
        --with numpy --with pyarrow --with "tokenizers<1" \\
        python3 /mnt/z/model1-recipe/experiments/quartz_tinystories/build_tinystories_50m.py \\
        --output-dir /home/cameron/quartz_data/tinystories_50m_v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CORPUS_VERSION = 1
CORPUS_NAME = "tinystories-50m-v1"
DATASET_REPO = "roneneldan/TinyStories"
HF_RESOLVE_BASE = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/main"

VAL_PARQUET = "data/validation-00000-of-00001-869c898b519ad725.parquet"
TRAIN_PARQUETS: tuple[str, ...] = (
    "data/train-00000-of-00004-2d5a1467fff1081b.parquet",
    "data/train-00001-of-00004-5852b56a2bd28fd9.parquet",
    "data/train-00002-of-00004-a26307300439e943.parquet",
    "data/train-00003-of-00004-d243063613e5a057.parquet",
)

EXPECTED_VOCAB_SIZE = 4096
FP8_VOCAB_ALIGN = 128
EOS_TOKEN = "<|endoftext|>"
EXPECTED_EOS_ID = 0

DEFAULT_SHARD_TOKENS = 2_097_152  # 2^21 tokens per train shard (~8 MiB uint32_le)
DEFAULT_NUM_TRAIN_SHARDS = 25  # 52,428,800 train tokens total
DEFAULT_VAL_TOKENS = 1_048_576  # 2^20 held-out validation tokens (~4 MiB uint32_le)
DEFAULT_SEQ_LEN = 512
DEFAULT_TOKENIZER_TRAIN_STORIES = 50_000
DEFAULT_TOKENIZER_MIN_FREQ = 2
DEFAULT_MIN_STORY_CHARS = 32
DEFAULT_ENCODE_BATCH_SIZE = 4096
DEFAULT_AUDIT_DECODE_BATCH_SIZE = 4096
DEFAULT_SEED = 1337
DEFAULT_OUTPUT_DIR = "/home/cameron/quartz_data/tinystories_50m_v1"
DEFAULT_CACHE_DIR = "/home/cameron/.cache/tinystories_parquet"


@dataclass
class DedupFirewall:
    """Global train/val deduplication firewall keyed by normalized SHA-256."""

    val_norm_sha: set[bytes] = field(default_factory=set)
    val_line_sha: set[bytes] = field(default_factory=set)
    train_norm_sha: set[bytes] = field(default_factory=set)
    train_line_sha: set[bytes] = field(default_factory=set)

    dropped_non_str: int = 0
    dropped_short: int = 0
    dropped_invalid_utf8: int = 0
    stripped_literal_eos_stories: int = 0
    dropped_val_intra_norm: int = 0
    dropped_val_intra_line: int = 0
    dropped_train_vs_val_norm: int = 0
    dropped_train_vs_val_line: int = 0
    dropped_train_intra_norm: int = 0
    dropped_train_intra_line: int = 0
    accepted_val_stories: int = 0
    accepted_train_stories: int = 0

    def try_add_val(self, norm_sha: bytes, line_sha: bytes) -> bool:
        if norm_sha in self.val_norm_sha:
            self.dropped_val_intra_norm += 1
            return False
        if line_sha in self.val_line_sha:
            self.dropped_val_intra_line += 1
            return False
        self.val_norm_sha.add(norm_sha)
        self.val_line_sha.add(line_sha)
        self.accepted_val_stories += 1
        return True

    def try_add_train(self, norm_sha: bytes, line_sha: bytes) -> bool:
        if norm_sha in self.val_norm_sha:
            self.dropped_train_vs_val_norm += 1
            return False
        if line_sha in self.val_line_sha:
            self.dropped_train_vs_val_line += 1
            return False
        if norm_sha in self.train_norm_sha:
            self.dropped_train_intra_norm += 1
            return False
        if line_sha in self.train_line_sha:
            self.dropped_train_intra_line += 1
            return False
        self.train_norm_sha.add(norm_sha)
        self.train_line_sha.add(line_sha)
        self.accepted_train_stories += 1
        return True

    def to_dict(self) -> dict[str, int]:
        return {
            "accepted_val_stories": self.accepted_val_stories,
            "accepted_train_stories": self.accepted_train_stories,
            "dropped_non_str": self.dropped_non_str,
            "dropped_short": self.dropped_short,
            "dropped_invalid_utf8": self.dropped_invalid_utf8,
            "stripped_literal_eos_stories": self.stripped_literal_eos_stories,
            "dropped_val_intra_norm": self.dropped_val_intra_norm,
            "dropped_val_intra_line": self.dropped_val_intra_line,
            "dropped_train_vs_val_norm": self.dropped_train_vs_val_norm,
            "dropped_train_vs_val_line": self.dropped_train_vs_val_line,
            "dropped_train_intra_norm": self.dropped_train_intra_norm,
            "dropped_train_intra_line": self.dropped_train_intra_line,
        }


@dataclass
class CleanStory:
    """One normalized, firewalled story prior to tokenization."""

    text: str
    utf8_bytes: int
    norm_sha: bytes
    line_sha: bytes


def normalize_text(text: str) -> str:
    """Normalize line endings for deterministic tokenization and byte accounting."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def compute_dedup_hashes(text: str) -> tuple[bytes, bytes]:
    """Return `(normalized_sha256, line_stripped_sha256)` as raw 32-byte digests."""
    lowered = text.lower()
    norm_key = " ".join(lowered.split()).encode("utf-8")
    line_key = "\n".join(line for raw in lowered.split("\n") if (line := raw.strip())).encode(
        "utf-8"
    )
    return hashlib.sha256(norm_key).digest(), hashlib.sha256(line_key).digest()


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 of a file using streaming reads."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def download_parquet(
    remote_rel_path: str,
    cache_dir: Path,
    *,
    force: bool = False,
    retries: int = 3,
) -> Path:
    """Download a Hugging Face Parquet file via HTTPS into `cache_dir` atomically."""
    local_path = cache_dir / Path(remote_rel_path).name
    if local_path.exists() and local_path.stat().st_size > 0 and not force:
        print(
            f"[download] Using cached {local_path} ({local_path.stat().st_size / 1e6:.1f} MB)",
            flush=True,
        )
        return local_path

    cache_dir.mkdir(parents=True, exist_ok=True)
    url = f"{HF_RESOLVE_BASE}/{remote_rel_path}"
    tmp_path = local_path.with_suffix(local_path.suffix + f".tmp.{os.getpid()}")

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            print(f"[download] ({attempt}/{retries}) {url}", flush=True)
            t0 = time.monotonic()
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "model1-recipe-quartz-tinystories/1.0"},
            )
            bytes_written = 0
            with urllib.request.urlopen(req, timeout=180) as resp, tmp_path.open("wb") as out:
                expected_len = resp.headers.get("Content-Length")
                expected_bytes = int(expected_len) if expected_len and expected_len.isdigit() else None
                while chunk := resp.read(1 << 20):
                    out.write(chunk)
                    bytes_written += len(chunk)
            if expected_bytes is not None and bytes_written != expected_bytes:
                raise OSError(
                    f"Short download for {url}: got {bytes_written} bytes, expected {expected_bytes}"
                )
            if bytes_written == 0:
                raise OSError(f"Empty download for {url}")
            os.replace(tmp_path, local_path)
            elapsed = time.monotonic() - t0
            rate = (bytes_written / 1e6) / max(elapsed, 1e-6)
            print(
                f"[download] Saved {local_path} ({bytes_written / 1e6:.1f} MB in {elapsed:.1f}s, "
                f"{rate:.1f} MB/s)",
                flush=True,
            )
            return local_path
        except (OSError, urllib.error.URLError) as exc:
            last_err = exc
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(2.0 * attempt)

    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_err}")


def read_parquet_texts(parquet_path: Path) -> list[Any]:
    """Read the `text` column from a local Parquet file."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(str(parquet_path))
    names = pf.schema_arrow.names
    if "text" not in names:
        raise ValueError(f"{parquet_path} missing 'text' column; found {names}")
    table = pf.read(columns=["text"])
    texts: list[Any] = table["text"].to_pylist()
    del table
    return texts


def clean_and_firewall_stories(
    raw_texts: list[Any],
    firewall: DedupFirewall,
    *,
    is_val: bool,
    min_story_chars: int,
) -> list[CleanStory]:
    """Normalize, sanitize, and deduplicate raw story strings through `firewall`."""
    accepted: list[CleanStory] = []
    for raw in raw_texts:
        if not isinstance(raw, str):
            firewall.dropped_non_str += 1
            continue
        text = normalize_text(raw)
        if EOS_TOKEN in text:
            text = text.replace(EOS_TOKEN, "")
            firewall.stripped_literal_eos_stories += 1
        if len(text.strip()) < min_story_chars:
            firewall.dropped_short += 1
            continue
        try:
            utf8_bytes = len(text.encode("utf-8"))
        except UnicodeEncodeError:
            firewall.dropped_invalid_utf8 += 1
            continue
        norm_sha, line_sha = compute_dedup_hashes(text)
        ok = (
            firewall.try_add_val(norm_sha, line_sha)
            if is_val
            else firewall.try_add_train(norm_sha, line_sha)
        )
        if not ok:
            continue
        accepted.append(
            CleanStory(
                text=text,
                utf8_bytes=utf8_bytes,
                norm_sha=norm_sha,
                line_sha=line_sha,
            )
        )
    return accepted


def train_bytelevel_bpe_tokenizer(
    train_texts: list[str],
    out_path: Path,
    *,
    vocab_size: int,
    min_frequency: int,
) -> dict[str, Any]:
    """Train a 4,096-vocab HuggingFace ByteLevel BPE tokenizer compatible with Zeller Zig."""
    try:
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    except ImportError as exc:
        raise RuntimeError(
            "BPE training requires HuggingFace `tokenizers<1` (with `trainers.BpeTrainer`). "
            'Run with: uv run --no-project --with "tokenizers<1" ...'
        ) from exc

    t0 = time.monotonic()
    tok = Tokenizer(models.BPE())
    tok.normalizer = None
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.post_processor = None

    alphabet = pre_tokenizers.ByteLevel.alphabet()
    if len(alphabet) != 256:
        raise RuntimeError(f"Expected 256 ByteLevel alphabet symbols, got {len(alphabet)}")

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=[EOS_TOKEN],
        initial_alphabet=alphabet,
        show_progress=False,
    )
    tok.train_from_iterator(train_texts, trainer=trainer, length=len(train_texts))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out_path))
    elapsed = time.monotonic() - t0

    meta = validate_tokenizer_file(out_path, expected_vocab_size=vocab_size)
    meta["train_stories"] = len(train_texts)
    meta["min_frequency"] = min_frequency
    meta["train_elapsed_sec"] = round(elapsed, 2)
    return meta


def load_tokenizer_for_batch(tok_path: Path) -> tuple[Any, dict[str, Any]]:
    """Load `tokenizer.json` and return `(compiled_tokenizer, encode_kwargs)`."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_path))
    compiled = tok.compile() if hasattr(tok, "compile") else tok
    try:
        compiled.encode_batch(["hello"], add_special_tokens=False, encode_special_tokens=True)
        encode_kwargs: dict[str, Any] = {
            "add_special_tokens": False,
            "encode_special_tokens": True,
        }
    except TypeError:
        encode_kwargs = {"add_special_tokens": False}
    return compiled, encode_kwargs


def validate_tokenizer_file(tok_path: Path, *, expected_vocab_size: int) -> dict[str, Any]:
    """Validate structural compatibility with both HF `tokenizers` and Zeller `BpeTokenizer`."""
    from tokenizers import pre_tokenizers

    with tok_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    if raw.get("normalizer") is not None:
        raise RuntimeError(f"Expected normalizer=null for Zig parity, got {raw.get('normalizer')!r}")

    pre = raw.get("pre_tokenizer")
    if (
        not isinstance(pre, dict)
        or pre.get("type") != "ByteLevel"
        or pre.get("add_prefix_space") is not False
        or pre.get("use_regex") is not True
    ):
        raise RuntimeError(
            "Expected pre_tokenizer=ByteLevel(add_prefix_space=false, use_regex=true), "
            f"got {pre!r}"
        )

    dec = raw.get("decoder")
    if not isinstance(dec, dict) or dec.get("type") != "ByteLevel":
        raise RuntimeError(f"Expected decoder.type='ByteLevel', got {dec!r}")

    model = raw.get("model")
    if not isinstance(model, dict) or model.get("type") != "BPE":
        raise RuntimeError(f"Expected model.type='BPE', got {model!r}")

    vocab = model.get("vocab", {})
    merges = model.get("merges", [])
    added_tokens = raw.get("added_tokens", [])
    if not isinstance(vocab, dict) or not isinstance(merges, list):
        raise RuntimeError("Invalid model.vocab or model.merges structure in tokenizer.json")

    compiled, encode_kwargs = load_tokenizer_for_batch(tok_path)
    vocab_size = int(compiled.get_vocab_size())
    if vocab_size != expected_vocab_size:
        raise RuntimeError(f"Expected vocab_size={expected_vocab_size}, got {vocab_size}")
    if vocab_size % FP8_VOCAB_ALIGN != 0:
        raise RuntimeError(
            f"vocab_size={vocab_size} is not divisible by {FP8_VOCAB_ALIGN} for FP8 alignment"
        )

    eos_id = compiled.token_to_id(EOS_TOKEN)
    if eos_id != EXPECTED_EOS_ID:
        raise RuntimeError(f"Expected {EOS_TOKEN!r} id={EXPECTED_EOS_ID}, got {eos_id!r}")

    # Verify all 256 GPT-2 ByteLevel single-byte symbols exist in vocab.
    missing_bytes = [sym for sym in pre_tokenizers.ByteLevel.alphabet() if sym not in vocab]
    if missing_bytes:
        raise RuntimeError(
            f"Tokenizer missing {len(missing_bytes)} ByteLevel alphabet symbols: {missing_bytes[:5]}"
        )

    # Verify dense ID coverage [0, vocab_size).
    seen_ids = set(int(v) for v in vocab.values())
    for at in added_tokens:
        if isinstance(at, dict) and isinstance(at.get("id"), int):
            seen_ids.add(int(at["id"]))
    if len(seen_ids) != vocab_size or min(seen_ids) != 0 or max(seen_ids) != vocab_size - 1:
        raise RuntimeError(
            f"Non-dense token IDs: count={len(seen_ids)}, min={min(seen_ids)}, max={max(seen_ids)}"
        )

    # Quick round-trip sanity check over TinyStories-style prose & edge cases.
    probes = [
        "Once upon a time, there was a little girl named Lily.",
        "\"Don't go there!\" said Tom's friend.\n\nIt's a bright, sunny day—yay!",
        "  Leading spaces, tabs\tand numbers: 1234567!  \n",
    ]
    for sample in probes:
        enc = compiled.encode_batch([sample], **encode_kwargs)[0]
        dec_text = compiled.decode(list(enc.ids), skip_special_tokens=False)
        if dec_text != sample:
            raise RuntimeError(
                f"Tokenizer round-trip mismatch!\n  orig: {sample!r}\n  dec:  {dec_text!r}"
            )

    return {
        "vocab_size": vocab_size,
        "fp8_vocab_align_128": vocab_size % FP8_VOCAB_ALIGN == 0,
        "eos_token": EOS_TOKEN,
        "eos_id": int(eos_id),
        "num_merges": len(merges),
        "num_added_tokens": len(added_tokens),
        "normalizer": raw.get("normalizer"),
        "pre_tokenizer": pre,
        "decoder": dec,
        "roundtrip_probes_passed": len(probes),
        "sha256": sha256_file(tok_path),
    }


def pack_stories_to_tokens(
    stories: list[CleanStory],
    tok: Any,
    encode_kwargs: dict[str, Any],
    *,
    target_tokens: int,
    eos_id: int,
    vocab_size: int,
    batch_size: int,
    exact_tail_decode: bool,
    split_label: str,
) -> tuple[Any, dict[str, Any], list[CleanStory]]:
    """Encode stories in batches and pack EOS-delimited IDs into exact `target_tokens` uint32_le."""
    import numpy as np

    t0 = time.monotonic()
    stream: list[int] = []
    used_stories: list[CleanStory] = []
    utf8_bytes = 0
    tail_truncated = False
    tail_kept_tokens = 0
    cursor = 0
    n = len(stories)

    while cursor < n and len(stream) < target_tokens:
        batch = stories[cursor : cursor + batch_size]
        cursor += len(batch)
        encodings = tok.encode_batch([s.text for s in batch], **encode_kwargs)

        for story, enc in zip(batch, encodings, strict=True):
            if len(stream) >= target_tokens:
                break
            ids = list(enc.ids)
            if not ids:
                continue
            for tid in ids:
                if tid == eos_id:
                    raise RuntimeError(
                        f"Unexpected interior EOS token id={eos_id} produced in {split_label}"
                    )
                if not (0 <= tid < vocab_size):
                    raise RuntimeError(
                        f"Token ID {tid} out of range [0, {vocab_size}) in {split_label}"
                    )

            doc_tokens = [*ids, eos_id]
            remaining = target_tokens - len(stream)
            used_stories.append(story)

            if len(doc_tokens) <= remaining:
                stream.extend(doc_tokens)
                utf8_bytes += story.utf8_bytes
            else:
                prefix = doc_tokens[:remaining]
                stream.extend(prefix)
                tail_truncated = True
                tail_kept_tokens = remaining
                if exact_tail_decode:
                    prefix_text = tok.decode(prefix, skip_special_tokens=True)
                    utf8_bytes += len(prefix_text.encode("utf-8"))
                else:
                    utf8_bytes += round(story.utf8_bytes * (remaining / len(doc_tokens)))
                break

    if len(stream) != target_tokens:
        raise RuntimeError(
            f"{split_label} token pack short: got {len(stream):,}, need {target_tokens:,}"
        )

    arr = np.asarray(stream, dtype="<u4")
    eos_count = int(np.count_nonzero(arr == eos_id))
    elapsed = time.monotonic() - t0
    stats: dict[str, Any] = {
        "tokens": int(arr.size),
        "eos_count": eos_count,
        "non_eos_tokens": int(arr.size - eos_count),
        "stories_packed": len(used_stories),
        "tail_truncated": tail_truncated,
        "tail_kept_tokens": tail_kept_tokens,
        "utf8_bytes": int(utf8_bytes),
        "bytes_per_token": utf8_bytes / float(target_tokens),
        "elapsed_sec": round(elapsed, 2),
    }

    if exact_tail_decode:
        decoded_full = tok.decode(stream, skip_special_tokens=True)
        decoded_utf8_bytes = len(decoded_full.encode("utf-8"))
        stats["decoded_utf8_bytes"] = int(decoded_utf8_bytes)
        stats["decoded_bytes_per_token"] = decoded_utf8_bytes / float(target_tokens)

    print(
        f"[{split_label}] Packed {arr.size:,} tok ({len(used_stories):,} stories, "
        f"eos={eos_count:,}, bpt={stats['bytes_per_token']:.6f}) in {elapsed:.1f}s",
        flush=True,
    )
    return arr, stats, used_stories


def select_val_prompts(
    val_stories: list[CleanStory],
    tok: Any,
    encode_kwargs: dict[str, Any],
    *,
    count: int = 3,
) -> list[dict[str, Any]]:
    """Select `count` clean, diverse held-out validation story previews for qualitative eval."""
    candidates = [s for s in val_stories if 250 <= len(s.text) <= 900]
    if len(candidates) < count:
        candidates = val_stories[:count]

    picked: list[dict[str, Any]] = []
    stride = max(1, len(candidates) // count)
    for idx in range(count):
        story = candidates[min(idx * stride, len(candidates) - 1)]
        enc = tok.encode_batch([story.text], **encode_kwargs)[0]
        full_ids = list(enc.ids)
        # First sentence (up to ~120 chars) as a clean generation prompt prefix.
        dot_pos = story.text.find(".")
        if 16 <= dot_pos <= 140:
            prompt = story.text[: dot_pos + 1]
        else:
            prompt = story.text[:80].rsplit(" ", 1)[0]
        prompt_ids = list(tok.encode_batch([prompt], **encode_kwargs)[0].ids)
        picked.append(
            {
                "index": idx,
                "prompt": prompt,
                "prompt_tokens": len(prompt_ids),
                "prompt_token_ids": prompt_ids,
                "full_text": story.text,
                "full_utf8_bytes": story.utf8_bytes,
                "full_tokens": len(full_ids),
                "first_32_token_ids": full_ids[:32],
                "sha256": hashlib.sha256(story.text.encode("utf-8")).hexdigest(),
            }
        )
    return picked


def split_token_stream_by_eos(ids: Any, eos_id: int) -> list[list[int]]:
    """Split a 1D integer token array on `eos_id` boundaries into complete stories."""
    import numpy as np

    eos_positions = np.flatnonzero(ids == eos_id)
    docs: list[list[int]] = []
    start = 0
    for pos_np in eos_positions:
        pos = int(pos_np)
        if pos > start:
            docs.append(ids[start:pos].tolist())
        start = pos + 1
    return docs


def independent_post_write_audit(
    staging_dir: Path,
    *,
    raw_val_stories: list[CleanStory],
    raw_train_stories: list[CleanStory],
    expected_vocab_size: int,
    expected_eos_id: int,
    shard_tokens: int,
    num_train_shards: int,
    val_tokens: int,
    seq_len: int,
    min_story_chars: int,
    decode_batch_size: int,
) -> dict[str, Any]:
    """Independently re-read written binary shards and verify zero train/val leakage."""
    import numpy as np

    t0 = time.monotonic()
    tok_path = staging_dir / "tokenizer.json"
    tok_meta = validate_tokenizer_file(tok_path, expected_vocab_size=expected_vocab_size)
    tok, _ = load_tokenizer_for_batch(tok_path)

    # 1. Raw pre-pack SHA-256 firewall check across all packed stories (incl. truncated tail).
    raw_val_norm = {s.norm_sha for s in raw_val_stories}
    raw_val_line = {s.line_sha for s in raw_val_stories}
    raw_train_val_norm_overlap = 0
    raw_train_val_line_overlap = 0
    raw_train_seen: set[bytes] = set()
    raw_train_intra_dup = 0
    for s in raw_train_stories:
        if s.norm_sha in raw_val_norm:
            raw_train_val_norm_overlap += 1
        if s.line_sha in raw_val_line:
            raw_train_val_line_overlap += 1
        if s.norm_sha in raw_train_seen:
            raw_train_intra_dup += 1
        raw_train_seen.add(s.norm_sha)

    # 2. Read & verify val/val_tinystories.bin directly from disk.
    val_path = staging_dir / "val" / "val_tinystories.bin"
    val_raw = val_path.read_bytes()
    if len(val_raw) != val_tokens * 4:
        raise RuntimeError(
            f"Val shard size mismatch: got {len(val_raw)} bytes, expected {val_tokens * 4}"
        )
    val_arr = np.frombuffer(val_raw, dtype="<u4")
    val_min = int(val_arr.min())
    val_max = int(val_arr.max())
    if val_min < 0 or val_max >= expected_vocab_size:
        raise RuntimeError(f"Val token ID out of range: min={val_min}, max={val_max}")

    val_seq_hashes: set[bytes] = set()
    if val_arr.size % seq_len == 0:
        for row in val_arr.reshape(-1, seq_len):
            val_seq_hashes.add(hashlib.sha256(row.tobytes()).digest())

    val_tok_docs = split_token_stream_by_eos(val_arr, expected_eos_id)
    val_tok_doc_hashes: set[bytes] = set()
    val_dec_norm: set[bytes] = set()
    val_dec_line: set[bytes] = set()
    for i in range(0, len(val_tok_docs), decode_batch_size):
        chunk = val_tok_docs[i : i + decode_batch_size]
        for ids in chunk:
            val_tok_doc_hashes.add(hashlib.sha256(np.asarray(ids, dtype="<u4").tobytes()).digest())
        decoded = tok.decode_batch(chunk, skip_special_tokens=True)
        for text in decoded:
            norm = normalize_text(text)
            if len(norm.strip()) < min_story_chars:
                continue
            n_sha, l_sha = compute_dedup_hashes(norm)
            val_dec_norm.add(n_sha)
            val_dec_line.add(l_sha)

    val_decoded_full = tok.decode(val_arr.tolist(), skip_special_tokens=True)
    val_decoded_bytes = len(val_decoded_full.encode("utf-8"))
    val_eos_count = int(np.count_nonzero(val_arr == expected_eos_id))
    val_sha256 = sha256_file(val_path)

    # 3. Read & verify all 25 train shards directly from disk.
    total_train_tokens = 0
    total_train_eos = 0
    global_min = val_min
    global_max = val_max
    train_val_seq_overlap = 0
    train_chunks: list[Any] = []
    train_shard_meta: list[dict[str, Any]] = []

    for shard_idx in range(num_train_shards):
        rel = f"train/shard_{shard_idx:05d}.bin"
        tpath = staging_dir / rel
        raw_bytes = tpath.read_bytes()
        expected_bytes = shard_tokens * 4
        if len(raw_bytes) != expected_bytes:
            raise RuntimeError(
                f"Train shard size mismatch for {rel}: got {len(raw_bytes)}, expected {expected_bytes}"
            )
        arr = np.frombuffer(raw_bytes, dtype="<u4")
        arr_min = int(arr.min())
        arr_max = int(arr.max())
        if arr_min < 0 or arr_max >= expected_vocab_size:
            raise RuntimeError(f"Train token ID out of range in {rel}: min={arr_min}, max={arr_max}")
        global_min = min(global_min, arr_min)
        global_max = max(global_max, arr_max)
        total_train_tokens += int(arr.size)
        eos_n = int(np.count_nonzero(arr == expected_eos_id))
        total_train_eos += eos_n

        if val_seq_hashes and arr.size % seq_len == 0:
            for row in arr.reshape(-1, seq_len):
                if hashlib.sha256(row.tobytes()).digest() in val_seq_hashes:
                    train_val_seq_overlap += 1

        train_chunks.append(arr)
        train_shard_meta.append(
            {
                "path": rel,
                "tokens": int(arr.size),
                "bytes": len(raw_bytes),
                "eos_count": eos_n,
                "min_id": arr_min,
                "max_id": arr_max,
                "sha256": hashlib.sha256(raw_bytes).hexdigest(),
            }
        )

    expected_train_tokens = shard_tokens * num_train_shards
    if total_train_tokens != expected_train_tokens:
        raise RuntimeError(
            f"Total train tokens mismatch: got {total_train_tokens}, expected {expected_train_tokens}"
        )

    # 4. Decode every complete EOS-delimited train story from disk and check against val.
    full_train = np.concatenate(train_chunks)
    del train_chunks
    train_tok_docs = split_token_stream_by_eos(full_train, expected_eos_id)
    del full_train

    dec_train_val_norm_overlap = 0
    dec_train_val_line_overlap = 0
    dec_train_val_tok_overlap = 0
    dec_train_intra_dup = 0
    dec_train_checked = 0
    dec_train_seen: set[bytes] = set()

    for i in range(0, len(train_tok_docs), decode_batch_size):
        chunk = train_tok_docs[i : i + decode_batch_size]
        for ids in chunk:
            tok_sha = hashlib.sha256(np.asarray(ids, dtype="<u4").tobytes()).digest()
            if tok_sha in val_tok_doc_hashes:
                dec_train_val_tok_overlap += 1
        decoded = tok.decode_batch(chunk, skip_special_tokens=True)
        for text in decoded:
            norm = normalize_text(text)
            if len(norm.strip()) < min_story_chars:
                continue
            dec_train_checked += 1
            n_sha, l_sha = compute_dedup_hashes(norm)
            if n_sha in val_dec_norm:
                dec_train_val_norm_overlap += 1
            if l_sha in val_dec_line:
                dec_train_val_line_overlap += 1
            if n_sha in dec_train_seen:
                dec_train_intra_dup += 1
            else:
                dec_train_seen.add(n_sha)

    total_overlap = (
        raw_train_val_norm_overlap
        + raw_train_val_line_overlap
        + dec_train_val_norm_overlap
        + dec_train_val_line_overlap
        + dec_train_val_tok_overlap
        + train_val_seq_overlap
    )
    if total_overlap != 0:
        raise RuntimeError(
            "FIREWALL VIOLATION: non-zero train/val overlap detected "
            f"(raw_norm={raw_train_val_norm_overlap}, raw_line={raw_train_val_line_overlap}, "
            f"dec_norm={dec_train_val_norm_overlap}, dec_line={dec_train_val_line_overlap}, "
            f"tok_doc={dec_train_val_tok_overlap}, seq{seq_len}={train_val_seq_overlap})"
        )

    elapsed = time.monotonic() - t0
    print(
        f"[audit] PASSED in {elapsed:.1f}s: train={total_train_tokens:,} tok "
        f"({num_train_shards} shards), val={val_tokens:,} tok, "
        f"id_range=[{global_min}, {global_max}], overlap={total_overlap}",
        flush=True,
    )
    return {
        "audit": {
            "verified": True,
            "dtype": "uint32_le",
            "global_min_token_id": global_min,
            "global_max_token_id": global_max,
            "train_shards_verified": num_train_shards,
            "train_tokens_verified": total_train_tokens,
            "train_eos_count_verified": total_train_eos,
            "val_tokens_verified": val_tokens,
            "val_eos_count_verified": val_eos_count,
            "val_decoded_utf8_bytes_verified": val_decoded_bytes,
            "val_sha256": val_sha256,
            "val_complete_docs_hashed": len(val_dec_norm),
            "decoded_train_docs_checked": dec_train_checked,
            "raw_train_val_norm_sha_overlap": raw_train_val_norm_overlap,
            "raw_train_val_line_sha_overlap": raw_train_val_line_overlap,
            "raw_train_intra_dup_count": raw_train_intra_dup,
            "decoded_train_val_norm_sha_overlap": dec_train_val_norm_overlap,
            "decoded_train_val_line_sha_overlap": dec_train_val_line_overlap,
            "decoded_train_val_tok_doc_overlap": dec_train_val_tok_overlap,
            "decoded_train_intra_norm_dup": dec_train_intra_dup,
            f"train_val_seq{seq_len}_overlap": train_val_seq_overlap,
            "train_val_overlap_hits": total_overlap,
            "audit_elapsed_sec": round(elapsed, 2),
        },
        "train_shards": train_shard_meta,
        "tokenizer_check": tok_meta,
    }


def atomic_replace_directory(staging_dir: Path, output_dir: Path) -> None:
    """Atomically promote `staging_dir` to `output_dir` without leaving partial state."""
    backup_dir: Path | None = None
    try:
        if output_dir.exists():
            backup_dir = output_dir.parent / f".{output_dir.name}.backup.{os.getpid()}"
            if backup_dir.exists():
                shutil.rmtree(backup_dir)
            os.replace(output_dir, backup_dir)
        os.replace(staging_dir, output_dir)
    except Exception:
        if backup_dir is not None and backup_dir.exists() and not output_dir.exists():
            os.replace(backup_dir, output_dir)
        raise
    else:
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir)


def build_corpus(args: argparse.Namespace) -> dict[str, Any]:
    """Run download, firewall, BPE training, packing, audit, and atomic promotion."""
    t_start = time.monotonic()
    output_dir = Path(os.path.expanduser(args.output_dir)).resolve()
    cache_dir = Path(os.path.expanduser(args.cache_dir)).resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = output_dir.parent / f".{output_dir.name}.staging.{os.getpid()}"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=False)

    vocab_size: int = args.vocab_size
    shard_tokens: int = args.shard_tokens
    num_train_shards: int = args.num_train_shards
    val_tokens: int = args.val_tokens
    total_train_tokens = shard_tokens * num_train_shards

    if vocab_size % FP8_VOCAB_ALIGN != 0:
        raise ValueError(f"vocab_size={vocab_size} must be a multiple of {FP8_VOCAB_ALIGN}")

    print(
        f"[build] {CORPUS_NAME}: {num_train_shards} train shards x {shard_tokens:,} tok = "
        f"{total_train_tokens:,} train tok, val={val_tokens:,} tok, vocab_size={vocab_size}",
        flush=True,
    )

    try:
        # Step 1: Download & firewall official validation split FIRST.
        val_parquet_path = download_parquet(VAL_PARQUET, cache_dir, force=args.force_download)
        raw_val_texts = read_parquet_texts(val_parquet_path)
        firewall = DedupFirewall()
        val_stories = clean_and_firewall_stories(
            raw_val_texts,
            firewall,
            is_val=True,
            min_story_chars=args.min_story_chars,
        )
        del raw_val_texts
        print(
            f"[val] Loaded {len(val_stories):,} unique official val stories "
            f"(intra_norm_drop={firewall.dropped_val_intra_norm:,}, "
            f"intra_line_drop={firewall.dropped_val_intra_line:,})",
            flush=True,
        )
        rng_val = random.Random(args.seed + 1)
        rng_val.shuffle(val_stories)

        # Step 2: Download official train parquet shard(s) & filter through val firewall.
        train_stories: list[CleanStory] = []
        train_parquets_used: list[str] = []
        # TinyStories averages ~4.0-4.3 chars/token at 4K vocab -> require comfortable headroom.
        approx_chars_needed = int(total_train_tokens * 5.2)
        collected_chars = 0

        for rel_parquet in TRAIN_PARQUETS:
            t_parquet_path = download_parquet(rel_parquet, cache_dir, force=args.force_download)
            raw_train_texts = read_parquet_texts(t_parquet_path)
            accepted = clean_and_firewall_stories(
                raw_train_texts,
                firewall,
                is_val=False,
                min_story_chars=args.min_story_chars,
            )
            del raw_train_texts
            train_stories.extend(accepted)
            collected_chars += sum(s.utf8_bytes for s in accepted)
            train_parquets_used.append(rel_parquet)
            print(
                f"[train] {rel_parquet}: +{len(accepted):,} firewalled stories "
                f"(total={len(train_stories):,}, {collected_chars / 1e6:.1f} MB, "
                f"vs_val_norm_drop={firewall.dropped_train_vs_val_norm:,}, "
                f"vs_val_line_drop={firewall.dropped_train_vs_val_line:,})",
                flush=True,
            )
            if collected_chars >= approx_chars_needed and len(train_stories) >= args.tokenizer_train_stories:
                break

        rng_train = random.Random(args.seed)
        rng_train.shuffle(train_stories)

        # Step 3: Train 4,096-vocab ByteLevel BPE STRICTLY on firewalled train stories only.
        tok_n = min(args.tokenizer_train_stories, len(train_stories))
        tok_train_texts = [s.text for s in train_stories[:tok_n]]
        tok_path = staging_dir / "tokenizer.json"
        tok_meta = train_bytelevel_bpe_tokenizer(
            tok_train_texts,
            tok_path,
            vocab_size=vocab_size,
            min_frequency=args.tokenizer_min_freq,
        )
        del tok_train_texts
        print(
            f"[tokenizer] Trained vocab_size={tok_meta['vocab_size']} "
            f"(merges={tok_meta['num_merges']}, eos_id={tok_meta['eos_id']}, "
            f"div128={tok_meta['fp8_vocab_align_128']}) on {tok_n:,} train stories "
            f"in {tok_meta['train_elapsed_sec']:.1f}s",
            flush=True,
        )

        # Step 4: Pack held-out validation split (`val/val_tinystories.bin`).
        tok, encode_kwargs = load_tokenizer_for_batch(tok_path)
        val_arr, val_stats, used_val_stories = pack_stories_to_tokens(
            val_stories,
            tok,
            encode_kwargs,
            target_tokens=val_tokens,
            eos_id=EXPECTED_EOS_ID,
            vocab_size=vocab_size,
            batch_size=args.encode_batch_size,
            exact_tail_decode=True,
            split_label="val",
        )
        val_out = staging_dir / "val" / "val_tinystories.bin"
        val_out.parent.mkdir(parents=True, exist_ok=True)
        val_out.write_bytes(val_arr.tobytes(order="C"))

        val_prompts = select_val_prompts(used_val_stories, tok, encode_kwargs, count=3)
        (staging_dir / "val_prompts.json").write_text(
            json.dumps(val_prompts, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        # Step 5: Pack train split (`train/shard_00000.bin` .. `shard_00024.bin`).
        train_arr, train_stats, used_train_stories = pack_stories_to_tokens(
            train_stories,
            tok,
            encode_kwargs,
            target_tokens=total_train_tokens,
            eos_id=EXPECTED_EOS_ID,
            vocab_size=vocab_size,
            batch_size=args.encode_batch_size,
            exact_tail_decode=False,
            split_label="train",
        )
        train_dir = staging_dir / "train"
        train_dir.mkdir(parents=True, exist_ok=True)
        for shard_idx in range(num_train_shards):
            start = shard_idx * shard_tokens
            end = start + shard_tokens
            shard_path = train_dir / f"shard_{shard_idx:05d}.bin"
            shard_path.write_bytes(train_arr[start:end].tobytes(order="C"))
        del train_arr

        # Step 6: Independent post-write audit from disk.
        audit_result = independent_post_write_audit(
            staging_dir,
            raw_val_stories=used_val_stories,
            raw_train_stories=used_train_stories,
            expected_vocab_size=vocab_size,
            expected_eos_id=EXPECTED_EOS_ID,
            shard_tokens=shard_tokens,
            num_train_shards=num_train_shards,
            val_tokens=val_tokens,
            seq_len=args.seq_len,
            min_story_chars=args.min_story_chars,
            decode_batch_size=args.audit_decode_batch_size,
        )

        # Step 7: Write manifest.json with exact BPB accounting & provenance.
        total_elapsed = time.monotonic() - t_start
        manifest: dict[str, Any] = {
            "corpus_name": CORPUS_NAME,
            "corpus_version": CORPUS_VERSION,
            "dataset_repo": DATASET_REPO,
            "val_parquet": VAL_PARQUET,
            "train_parquets": train_parquets_used,
            "seed": args.seed,
            "dtype": "uint32_le",
            "seq_len": args.seq_len,
            "vocab_size": vocab_size,
            "fp8_vocab_align_128": vocab_size % FP8_VOCAB_ALIGN == 0,
            "eos_token": EOS_TOKEN,
            "eos_id": EXPECTED_EOS_ID,
            "train_tokens": total_train_tokens,
            "shard_tokens": shard_tokens,
            "num_train_shards": num_train_shards,
            "train_shards": [s["path"] for s in audit_result["train_shards"]],
            "train_shard_metadata": audit_result["train_shards"],
            "val_tokens": val_tokens,
            "val_shard": "val/val_tinystories.bin",
            "val_utf8_bytes": val_stats["utf8_bytes"],
            "val_decoded_utf8_bytes": val_stats["decoded_utf8_bytes"],
            "val_bytes_per_token": val_stats["bytes_per_token"],
            "val_decoded_bytes_per_token": val_stats["decoded_bytes_per_token"],
            "val_eos_count": val_stats["eos_count"],
            "val_stories_packed": val_stats["stories_packed"],
            "val_tail_truncated": val_stats["tail_truncated"],
            "val_tail_kept_tokens": val_stats["tail_kept_tokens"],
            "train_utf8_bytes_est": train_stats["utf8_bytes"],
            "train_bytes_per_token_est": train_stats["bytes_per_token"],
            "train_eos_count": train_stats["eos_count"],
            "train_stories_packed": train_stats["stories_packed"],
            "train_val_overlap_hits": audit_result["audit"]["train_val_overlap_hits"],
            "tokenizer_file": "tokenizer.json",
            "tokenizer": tok_meta,
            "val_prompts_file": "val_prompts.json",
            "val_previews": [
                {
                    "index": p["index"],
                    "prompt": p["prompt"],
                    "full_tokens": p["full_tokens"],
                    "full_utf8_bytes": p["full_utf8_bytes"],
                    "sha256": p["sha256"],
                }
                for p in val_prompts
            ],
            "firewall": firewall.to_dict(),
            "audit": audit_result["audit"],
            "build_elapsed_sec": round(total_elapsed, 2),
        }
        (staging_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        # Step 8: Atomic promote staging_dir -> output_dir.
        atomic_replace_directory(staging_dir, output_dir)
        print(
            f"[done] Built {output_dir} in {total_elapsed:.1f}s | "
            f"val_bpt={manifest['val_bytes_per_token']:.8f} | "
            f"train_val_overlap_hits={manifest['train_val_overlap_hits']}",
            flush=True,
        )
        return manifest
    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build audited 50M-token TinyStories corpus with 4,096-vocab ByteLevel BPE."
    )
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    parser.add_argument("--vocab-size", type=int, default=EXPECTED_VOCAB_SIZE)
    parser.add_argument("--shard-tokens", type=int, default=DEFAULT_SHARD_TOKENS)
    parser.add_argument("--num-train-shards", type=int, default=DEFAULT_NUM_TRAIN_SHARDS)
    parser.add_argument("--val-tokens", type=int, default=DEFAULT_VAL_TOKENS)
    parser.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    parser.add_argument(
        "--tokenizer-train-stories", type=int, default=DEFAULT_TOKENIZER_TRAIN_STORIES
    )
    parser.add_argument("--tokenizer-min-freq", type=int, default=DEFAULT_TOKENIZER_MIN_FREQ)
    parser.add_argument("--min-story-chars", type=int, default=DEFAULT_MIN_STORY_CHARS)
    parser.add_argument("--encode-batch-size", type=int, default=DEFAULT_ENCODE_BATCH_SIZE)
    parser.add_argument(
        "--audit-decode-batch-size", type=int, default=DEFAULT_AUDIT_DECODE_BATCH_SIZE
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--force-download", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    build_corpus(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
