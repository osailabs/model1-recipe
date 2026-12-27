#!/usr/bin/env python3
"""Build a deterministic, strictly firewalled 4-domain STEM corpus for p150a Zeller pretraining.

Pure Python stdlib is imported at module top level so CPU-only CI (`uv run pytest`,
`uv run ruff check`) works without optional ML/data packages. Heavy dependencies
(`huggingface_hub`, `numpy`, `pyarrow`, `tokenizers`) are imported lazily inside functions.

Example (on devbox):
    ~/.local/bin/uv run \\
        --with huggingface_hub --with pyarrow --with tokenizers --with numpy \\
        python3 ~/model1-recipe/experiments/p150a_zeller_pretrain/build_p150a_stem_corpus.py \\
        --output-dir ~/zeller_tt_data/stem4dom_100m_v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CORPUS_VERSION = 1
CORPUS_NAME = "osai-p150a-stem4dom-100m-v1"
TOKENIZER_REPO = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
TOKENIZER_FILENAME = "tokenizer.json"
EXPECTED_VOCAB_SIZE = 32000
TILE_ALIGN = 64
EXPECTED_EOS_TOKEN = "</s>"

DEFAULT_SEQ_LEN = 512
DEFAULT_SHARD_TOKENS = 2_097_152  # 4,096 seqs of 512
DEFAULT_NUM_TRAIN_SHARDS = 50  # 104,857,600 train tokens (26,214,400 / domain)
DEFAULT_VAL_TOKENS_PER_DOMAIN = 262_144  # 512 seqs of 512 (1,048,576 total val)
DEFAULT_MIN_DOC_CHARS = 32
DEFAULT_ENCODE_BATCH_SIZE = 2048
DEFAULT_SEED = 1337
DEFAULT_OUTPUT_DIR = "~/zeller_tt_data/stem4dom_100m_v1"

DOMAIN_ORDER: tuple[str, ...] = ("code", "math", "science", "web")


@dataclass(frozen=True)
class SubSourceSpec:
    """Specification for one HuggingFace parquet sub-source inside a domain."""

    domain: str
    name: str
    repo_id: str
    train_prefix: str
    val_prefix: str | None
    weight: float
    fallback_train_prefix: str | None = None
    pool_all_train_shards: bool = False


SUB_SOURCES: tuple[SubSourceSpec, ...] = (
    # Code (25% of train = 26,214,400 tok): 6 tier_s sub-sources equally weighted.
    SubSourceSpec(
        domain="code",
        name="dolmino_stackexchange",
        repo_id="OSAILABS/model1-pretrain-code",
        train_prefix="data/dolmino_stackexchange/tier_s/",
        val_prefix=None,
        fallback_train_prefix="data/dolmino_stackexchange/tier_a/",
        weight=1.0 / 6.0,
    ),
    SubSourceSpec(
        domain="code",
        name="nemotron_scientific_coding",
        repo_id="OSAILABS/model1-pretrain-code",
        train_prefix="data/nemotron_scientific_coding/tier_s/",
        val_prefix=None,
        fallback_train_prefix="data/nemotron_scientific_coding/tier_a/",
        weight=1.0 / 6.0,
    ),
    SubSourceSpec(
        domain="code",
        name="opc_algorithmic",
        repo_id="OSAILABS/model1-pretrain-code",
        train_prefix="data/opc_algorithmic/tier_s/",
        val_prefix=None,
        fallback_train_prefix="data/opc_algorithmic/tier_a/",
        weight=1.0 / 6.0,
    ),
    SubSourceSpec(
        domain="code",
        name="opc_fineweb_code_p01",
        repo_id="OSAILABS/model1-pretrain-code",
        train_prefix="data/opc_fineweb_code_p01/tier_s/",
        val_prefix=None,
        fallback_train_prefix="data/opc_fineweb_code_p01/tier_a/",
        weight=1.0 / 6.0,
    ),
    SubSourceSpec(
        domain="code",
        name="opc_synth_qa",
        repo_id="OSAILABS/model1-pretrain-code",
        train_prefix="data/opc_synth_qa/tier_s/",
        val_prefix=None,
        fallback_train_prefix="data/opc_synth_qa/tier_a/",
        weight=1.0 / 6.0,
    ),
    SubSourceSpec(
        domain="code",
        name="opc_synth_snippets",
        repo_id="OSAILABS/model1-pretrain-code",
        train_prefix="data/opc_synth_snippets/tier_s/",
        val_prefix=None,
        fallback_train_prefix="data/opc_synth_snippets/tier_a/",
        weight=1.0 / 6.0,
    ),
    # Math (25% of train = 26,214,400 tok): 40% OpenAI math primer + 60% pretrain-math tier_s.
    SubSourceSpec(
        domain="math",
        name="openai_math_primer_v1",
        repo_id="OSAILABS/model1-openai-math-primer-v1",
        train_prefix="data/train/",
        val_prefix="data/val/",
        weight=0.40,
        pool_all_train_shards=True,
    ),
    SubSourceSpec(
        domain="math",
        name="nemotron_infinibyte_reasoning",
        repo_id="OSAILABS/model1-pretrain-math",
        train_prefix="data/nemotron_infinibyte_reasoning/tier_s/",
        val_prefix=None,
        fallback_train_prefix="data/nemotron_infinibyte_reasoning/tier_a/",
        weight=0.20,
    ),
    SubSourceSpec(
        domain="math",
        name="nemotron_math_textbooks",
        repo_id="OSAILABS/model1-pretrain-math",
        train_prefix="data/nemotron_math_textbooks/tier_s/",
        val_prefix=None,
        fallback_train_prefix="data/nemotron_math_textbooks/tier_a/",
        weight=0.20,
    ),
    SubSourceSpec(
        domain="math",
        name="nemotron_math_v2",
        repo_id="OSAILABS/model1-pretrain-math",
        train_prefix="data/nemotron_math_v2/tier_s/",
        val_prefix=None,
        fallback_train_prefix="data/nemotron_math_v2/tier_a/",
        weight=0.20,
    ),
    # Science (25% of train = 26,214,400 tok): 4 tier_s source families equally weighted.
    SubSourceSpec(
        domain="science",
        name="dolmino_pes2o_p01",
        repo_id="OSAILABS/model1-pretrain-science",
        train_prefix="data/dolmino_pes2o_p01/tier_s/",
        val_prefix=None,
        fallback_train_prefix="data/dolmino_pes2o_p01/tier_a/",
        weight=0.25,
    ),
    SubSourceSpec(
        domain="science",
        name="nemotron_rqa_p01",
        repo_id="OSAILABS/model1-pretrain-science",
        train_prefix="data/nemotron_rqa_p01/tier_s/",
        val_prefix=None,
        fallback_train_prefix="data/nemotron_rqa_p01/tier_a/",
        weight=0.25,
    ),
    SubSourceSpec(
        domain="science",
        name="nemotron_science_v1",
        repo_id="OSAILABS/model1-pretrain-science",
        train_prefix="data/nemotron_science_v1/tier_s/",
        val_prefix=None,
        fallback_train_prefix="data/nemotron_science_v1/tier_a/",
        weight=0.25,
    ),
    SubSourceSpec(
        domain="science",
        name="nemotron_stem_sft_p01",
        repo_id="OSAILABS/model1-pretrain-science",
        train_prefix="data/nemotron_stem_sft_p01/tier_s/",
        val_prefix=None,
        fallback_train_prefix="data/nemotron_stem_sft_p01/tier_a/",
        weight=0.25,
    ),
    # Web (25% of train = 26,214,400 tok): 3 tier_s source families equally weighted.
    SubSourceSpec(
        domain="web",
        name="fineweb_edu_100bt_p01",
        repo_id="OSAILABS/model1-pretrain-web",
        train_prefix="data/fineweb_edu_100bt_p01/tier_s/",
        val_prefix=None,
        fallback_train_prefix="data/fineweb_edu_100bt_p01/tier_a/",
        weight=1.0 / 3.0,
    ),
    SubSourceSpec(
        domain="web",
        name="nemotron_wiki_rewrite",
        repo_id="OSAILABS/model1-pretrain-web",
        train_prefix="data/nemotron_wiki_rewrite/tier_s/",
        val_prefix=None,
        fallback_train_prefix="data/nemotron_wiki_rewrite/tier_a/",
        weight=1.0 / 3.0,
    ),
    SubSourceSpec(
        domain="web",
        name="smollm_cosmopedia_v2_p01",
        repo_id="OSAILABS/model1-pretrain-web",
        train_prefix="data/smollm_cosmopedia_v2_p01/tier_s/",
        val_prefix=None,
        fallback_train_prefix="data/smollm_cosmopedia_v2_p01/tier_a/",
        weight=1.0 / 3.0,
    ),
)


@dataclass
class EncodedDoc:
    """One deduplicated and tokenized document."""

    text: str
    utf8_bytes: int
    token_ids: list[int]
    norm_sha: bytes
    line_sha: bytes
    source_name: str


@dataclass
class DedupFirewall:
    """Tracks normalized and line-stripped SHA-256 digests globally across splits."""

    val_norm: set[bytes] = field(default_factory=set)
    val_line: set[bytes] = field(default_factory=set)
    train_norm: set[bytes] = field(default_factory=set)
    train_line: set[bytes] = field(default_factory=set)
    dropped_short: int = 0
    dropped_invalid_utf8: int = 0
    dropped_val_intra_norm: int = 0
    dropped_val_intra_line: int = 0
    dropped_train_vs_val_norm: int = 0
    dropped_train_vs_val_line: int = 0
    dropped_train_intra_norm: int = 0
    dropped_train_intra_line: int = 0
    accepted_val_docs: int = 0
    accepted_train_docs: int = 0

    def try_add_val(self, norm_sha: bytes, line_sha: bytes) -> bool:
        if norm_sha in self.val_norm:
            self.dropped_val_intra_norm += 1
            return False
        if line_sha in self.val_line:
            self.dropped_val_intra_line += 1
            return False
        self.val_norm.add(norm_sha)
        self.val_line.add(line_sha)
        self.accepted_val_docs += 1
        return True

    def try_add_train(self, norm_sha: bytes, line_sha: bytes) -> bool:
        if norm_sha in self.val_norm:
            self.dropped_train_vs_val_norm += 1
            return False
        if line_sha in self.val_line:
            self.dropped_train_vs_val_line += 1
            return False
        if norm_sha in self.train_norm:
            self.dropped_train_intra_norm += 1
            return False
        if line_sha in self.train_line:
            self.dropped_train_intra_line += 1
            return False
        self.train_norm.add(norm_sha)
        self.train_line.add(line_sha)
        self.accepted_train_docs += 1
        return True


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


def allocate_quotas(total: int, weights: list[float]) -> list[int]:
    """Deterministically allocate integer quotas summing exactly to `total`."""
    weight_sum = sum(weights)
    raw = [total * (w / weight_sum) for w in weights]
    floored = [math.floor(x) for x in raw]
    remainder = total - sum(floored)
    order = sorted(range(len(weights)), key=lambda i: (-(raw[i] - floored[i]), i))
    for i in order[:remainder]:
        floored[i] += 1
    assert sum(floored) == total
    return floored


def stable_seed(base_seed: int, label: str) -> int:
    """Derive a reproducible 64-bit integer seed from `base_seed` and `label`."""
    digest = hashlib.sha256(f"{base_seed}:{label}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


class TokenizerAdapter:
    """Compatibility wrapper supporting both `tokenizers < 1.0` and `tokenizers >= 1.0`."""

    def __init__(self, tok_path: Path) -> None:
        from tokenizers import Tokenizer

        with tok_path.open("r", encoding="utf-8") as f:
            raw = json.load(f)

        raw_model_vocab = raw.get("model", {}).get("vocab", {})
        if not isinstance(raw_model_vocab, dict) or not raw_model_vocab:
            raise ValueError(f"tokenizer.json missing model.vocab dict: {tok_path}")

        max_id = len(raw_model_vocab) - 1
        for added in raw.get("added_tokens", []):
            if isinstance(added, dict) and isinstance(added.get("id"), int):
                max_id = max(max_id, added["id"])
        raw_vocab_size = max(len(raw_model_vocab), max_id + 1)

        tok = Tokenizer.from_file(str(tok_path))
        compiled = tok.compile() if hasattr(tok, "compile") else tok

        self._tok = compiled
        self.vocab_size = int(compiled.get_vocab_size())
        if self.vocab_size != raw_vocab_size:
            raise RuntimeError(
                f"Tokenizer vocab mismatch: compiled={self.vocab_size}, json={raw_vocab_size}"
            )
        if self.vocab_size % TILE_ALIGN != 0:
            raise RuntimeError(
                f"Tokenizer vocab_size={self.vocab_size} is not divisible by {TILE_ALIGN}"
            )
        if self.vocab_size != EXPECTED_VOCAB_SIZE:
            raise RuntimeError(
                f"Expected vocab_size={EXPECTED_VOCAB_SIZE}, got {self.vocab_size}"
            )

        eos_id = compiled.token_to_id(EXPECTED_EOS_TOKEN)
        if eos_id is None:
            raise RuntimeError(f"Missing EOS token {EXPECTED_EOS_TOKEN!r} in {tok_path}")
        self.eos_id = int(eos_id)
        if not (0 <= self.eos_id < self.vocab_size):
            raise RuntimeError(f"Invalid eos_id={self.eos_id} for vocab_size={self.vocab_size}")

        # `tokenizers >= 1.0` supports `encode_special_tokens=True` so literal "</s>"
        # inside source documents does not inject synthetic EOS boundaries.
        try:
            self._tok.encode_batch(["hello"], add_special_tokens=False, encode_special_tokens=True)
            self._encode_kwargs: dict[str, Any] = {
                "add_special_tokens": False,
                "encode_special_tokens": True,
            }
        except TypeError:
            self._encode_kwargs = {"add_special_tokens": False}

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        encodings = self._tok.encode_batch(texts, **self._encode_kwargs)
        return [list(enc.ids) for enc in encodings]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return str(self._tok.decode(ids, skip_special_tokens=skip_special_tokens))


def download_tokenizer(repo_id: str, filename: str, dst_path: Path) -> Path:
    """Download `tokenizer.json` from HuggingFace Hub and copy it into `dst_path`."""
    from huggingface_hub import hf_hub_download

    cached = Path(hf_hub_download(repo_id=repo_id, filename=filename, repo_type="model"))
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cached, dst_path)
    return dst_path


def list_repo_parquets(repo_cache: dict[str, list[str]], repo_id: str) -> list[str]:
    """Cached listing of `.parquet` files inside a HuggingFace dataset repo."""
    if repo_id not in repo_cache:
        from huggingface_hub import HfApi

        api = HfApi()
        files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
        repo_cache[repo_id] = sorted(f for f in files if f.endswith(".parquet"))
    return repo_cache[repo_id]


def read_parquet_texts(repo_id: str, remote_path: str) -> list[str]:
    """Download one parquet shard and read only its `text` column."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    local_path = hf_hub_download(repo_id=repo_id, filename=remote_path, repo_type="dataset")
    pf = pq.ParquetFile(local_path)
    if "text" not in pf.schema_arrow.names:
        raise ValueError(
            f"{repo_id}:{remote_path} missing 'text' column; got {pf.schema_arrow.names}"
        )
    table = pf.read(columns=["text"])
    texts = table["text"].to_pylist()
    del table
    return texts


def clean_and_dedup_candidates(
    raw_texts: list[Any],
    firewall: DedupFirewall,
    *,
    is_val: bool,
    min_doc_chars: int,
    max_tokens_needed: int,
    source_name: str,
    tokenizer: TokenizerAdapter,
    batch_size: int,
) -> tuple[list[EncodedDoc], int, int]:
    """Filter, globally dedup, and tokenize candidate docs until `max_tokens_needed` is reached.

    Returns `(accepted_docs, total_tokens_including_eos, batch_cursor_exhausted)`.
    """
    accepted: list[EncodedDoc] = []
    total_tokens = 0
    cursor = 0
    n = len(raw_texts)

    while cursor < n and total_tokens < max_tokens_needed:
        batch_texts: list[str] = []
        batch_meta: list[tuple[str, int, bytes, bytes]] = []

        while cursor < n and len(batch_texts) < batch_size:
            raw = raw_texts[cursor]
            cursor += 1
            if not isinstance(raw, str):
                firewall.dropped_short += 1
                continue
            text = normalize_text(raw)
            if len(text.strip()) < min_doc_chars:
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
            batch_texts.append(text)
            batch_meta.append((text, utf8_bytes, norm_sha, line_sha))

        if not batch_texts:
            continue

        encoded_batch = tokenizer.encode_batch(batch_texts)
        for (text, utf8_bytes, norm_sha, line_sha), ids in zip(
            batch_meta, encoded_batch, strict=True
        ):
            if not ids:
                continue
            for tid in ids:
                if not (0 <= tid < tokenizer.vocab_size):
                    raise RuntimeError(
                        f"Token ID {tid} out of range [0, {tokenizer.vocab_size}) in {source_name}"
                    )
            doc_tokens = [*ids, tokenizer.eos_id]
            accepted.append(
                EncodedDoc(
                    text=text,
                    utf8_bytes=utf8_bytes,
                    token_ids=doc_tokens,
                    norm_sha=norm_sha,
                    line_sha=line_sha,
                    source_name=source_name,
                )
            )
            total_tokens += len(doc_tokens)

    return accepted, total_tokens, cursor


def select_split_shards(
    all_parquets: list[str],
    spec: SubSourceSpec,
) -> tuple[list[str], list[str], list[str]]:
    """Return `(val_candidate_shards, train_primary_shards, train_fallback_shards)`."""
    primary = [f for f in all_parquets if f.startswith(spec.train_prefix)]
    if not primary:
        raise FileNotFoundError(f"No parquet files found for {spec.repo_id}:{spec.train_prefix}")

    if spec.val_prefix is not None:
        val_shards = [f for f in all_parquets if f.startswith(spec.val_prefix)]
        if not val_shards:
            raise FileNotFoundError(f"No val parquets found for {spec.repo_id}:{spec.val_prefix}")
        train_primary = list(primary)
    else:
        if len(primary) < 2:
            raise RuntimeError(
                f"Sub-source {spec.repo_id}:{spec.train_prefix} has only {len(primary)} shard; "
                "need >=2 for strict shard-level train/val split."
            )
        # Reserve the tail shard(s) exclusively for validation; never read them for train.
        val_shards = [primary[-1]]
        train_primary = list(primary[:-1])

    train_fallback: list[str] = []
    if spec.fallback_train_prefix is not None:
        train_fallback = [f for f in all_parquets if f.startswith(spec.fallback_train_prefix)]

    return val_shards, train_primary, train_fallback


def collect_subsource_docs(
    spec: SubSourceSpec,
    shards: list[str],
    *,
    is_val: bool,
    target_tokens: int,
    firewall: DedupFirewall,
    tokenizer: TokenizerAdapter,
    seed: int,
    min_doc_chars: int,
    batch_size: int,
    pool_all_shards: bool,
    fallback_shards: list[str] | None = None,
    reserved_shards: set[str] | None = None,
) -> tuple[list[EncodedDoc], dict[str, Any]]:
    """Collect deduplicated tokenized docs for one sub-source up to `target_tokens`."""
    split_tag = "val" if is_val else "train"
    rng = random.Random(stable_seed(seed, f"{spec.domain}:{spec.name}:{split_tag}"))
    docs: list[EncodedDoc] = []
    total_tokens = 0
    shards_used: list[str] = []
    tiers_used: list[str] = []

    def mark_tier(path: str) -> None:
        tier = "tier_s" if "/tier_s/" in path else ("tier_a" if "/tier_a/" in path else "default")
        if tier not in tiers_used:
            tiers_used.append(tier)

    if pool_all_shards:
        pooled_texts: list[str] = []
        for shard in shards:
            if reserved_shards is not None and shard in reserved_shards:
                continue
            shard_texts = read_parquet_texts(spec.repo_id, shard)
            pooled_texts.extend(shard_texts)
            shards_used.append(shard)
            mark_tier(shard)
        rng.shuffle(pooled_texts)
        chunk_docs, chunk_tokens, _ = clean_and_dedup_candidates(
            pooled_texts,
            firewall,
            is_val=is_val,
            min_doc_chars=min_doc_chars,
            max_tokens_needed=target_tokens,
            source_name=spec.name,
            tokenizer=tokenizer,
            batch_size=batch_size,
        )
        docs.extend(chunk_docs)
        total_tokens += chunk_tokens
        del pooled_texts
    else:
        ordered_candidates = list(shards)
        if fallback_shards:
            ordered_candidates.extend(fallback_shards)

        for shard in ordered_candidates:
            if total_tokens >= target_tokens:
                break
            if reserved_shards is not None and shard in reserved_shards:
                continue
            shard_texts = read_parquet_texts(spec.repo_id, shard)
            rng.shuffle(shard_texts)
            remaining = target_tokens - total_tokens
            chunk_docs, chunk_tokens, _ = clean_and_dedup_candidates(
                shard_texts,
                firewall,
                is_val=is_val,
                min_doc_chars=min_doc_chars,
                max_tokens_needed=remaining,
                source_name=spec.name,
                tokenizer=tokenizer,
                batch_size=batch_size,
            )
            docs.extend(chunk_docs)
            total_tokens += chunk_tokens
            shards_used.append(shard)
            mark_tier(shard)
            del shard_texts

    if total_tokens < target_tokens:
        raise RuntimeError(
            f"Insufficient tokens for {spec.domain}/{spec.name} ({split_tag}): "
            f"got {total_tokens}, need {target_tokens}"
        )

    # Trim excess full docs (only after we know we have >= target_tokens), keeping order shuffled.
    trimmed: list[EncodedDoc] = []
    kept_tokens = 0
    for doc in docs:
        if kept_tokens >= target_tokens:
            break
        trimmed.append(doc)
        kept_tokens += len(doc.token_ids)

    info = {
        "repo_id": spec.repo_id,
        "weight": spec.weight,
        "target_tokens": target_tokens,
        "collected_tokens": kept_tokens,
        "docs": len(trimmed),
        "tiers_used": tiers_used,
        "shards_used": shards_used,
    }
    return trimmed, info


def pack_val_domain(
    docs: list[EncodedDoc],
    target_tokens: int,
    tokenizer: TokenizerAdapter,
) -> tuple[Any, int, int, float, int]:
    """Pack validation docs into an exact `target_tokens` `uint32_le` array and byte count.

    Returns `(arr_u4, exact_utf8_bytes, decoded_utf8_bytes, bytes_per_token, docs_used)`.
    """
    import numpy as np

    stream: list[int] = []
    utf8_bytes = 0
    docs_used = 0
    for doc in docs:
        remaining = target_tokens - len(stream)
        if remaining <= 0:
            break
        docs_used += 1
        if len(doc.token_ids) <= remaining:
            stream.extend(doc.token_ids)
            utf8_bytes += doc.utf8_bytes
        else:
            prefix = doc.token_ids[:remaining]
            stream.extend(prefix)
            prefix_text = tokenizer.decode(prefix, skip_special_tokens=True)
            utf8_bytes += len(prefix_text.encode("utf-8"))
            break

    if len(stream) != target_tokens:
        raise RuntimeError(f"Validation pack short: got {len(stream)}, need {target_tokens}")

    decoded_full = tokenizer.decode(stream, skip_special_tokens=True)
    decoded_utf8_bytes = len(decoded_full.encode("utf-8"))
    arr = np.asarray(stream, dtype="<u4")
    bpt = utf8_bytes / float(target_tokens)
    return arr, utf8_bytes, decoded_utf8_bytes, bpt, docs_used


def pack_train_domain(
    docs: list[EncodedDoc],
    target_tokens: int,
) -> tuple[Any, int, int, float, list[EncodedDoc]]:
    """Pack train docs into an exact `target_tokens` `uint32_le` array.

    Returns `(arr_u4, exact_utf8_bytes_est, docs_used, approx_bpt, used_docs)`.
    """
    import numpy as np

    stream: list[int] = []
    utf8_bytes = 0
    used_docs: list[EncodedDoc] = []
    for doc in docs:
        remaining = target_tokens - len(stream)
        if remaining <= 0:
            break
        used_docs.append(doc)
        if len(doc.token_ids) <= remaining:
            stream.extend(doc.token_ids)
            utf8_bytes += doc.utf8_bytes
        else:
            stream.extend(doc.token_ids[:remaining])
            # Proportional estimate for the single truncated tail document across 26M tokens.
            utf8_bytes += round(doc.utf8_bytes * (remaining / len(doc.token_ids)))
            break

    if len(stream) != target_tokens:
        raise RuntimeError(f"Train pack short: got {len(stream)}, need {target_tokens}")

    arr = np.asarray(stream, dtype="<u4")
    bpt = utf8_bytes / float(target_tokens)
    return arr, utf8_bytes, len(used_docs), bpt, used_docs


def write_interleaved_train_shards(
    domain_arrays: dict[str, Any],
    train_dir: Path,
    *,
    seq_len: int,
    shard_tokens: int,
    num_shards: int,
) -> list[str]:
    """Interleave domain sequences round-robin `[code, math, science, web]` into train shards."""
    import numpy as np

    n_domains = len(DOMAIN_ORDER)
    if shard_tokens % (seq_len * n_domains) != 0:
        raise ValueError(
            f"shard_tokens={shard_tokens} must be divisible by seq_len * {n_domains} = {seq_len * n_domains}"
        )

    seqs_per_domain_per_shard = shard_tokens // (seq_len * n_domains)
    train_dir.mkdir(parents=True, exist_ok=True)
    shard_rel_paths: list[str] = []

    domain_views = {
        dom: domain_arrays[dom].reshape(num_shards * seqs_per_domain_per_shard, seq_len)
        for dom in DOMAIN_ORDER
    }

    for shard_idx in range(num_shards):
        start = shard_idx * seqs_per_domain_per_shard
        end = start + seqs_per_domain_per_shard
        shard_matrix = np.empty((seqs_per_domain_per_shard * n_domains, seq_len), dtype="<u4")
        for dom_idx, dom in enumerate(DOMAIN_ORDER):
            shard_matrix[dom_idx::n_domains] = domain_views[dom][start:end]

        rel = f"train/shard_{shard_idx:05d}.bin"
        out_path = train_dir.parent / rel
        out_path.write_bytes(shard_matrix.tobytes(order="C"))
        shard_rel_paths.append(rel)

    return shard_rel_paths


def split_token_stream_by_eos(ids: Any, eos_id: int) -> list[list[int]]:
    """Split a 1D integer token array on `eos_id` boundaries into complete documents."""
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
    expected_domain_hashes: dict[str, str],
    raw_val_docs: dict[str, list[EncodedDoc]],
    raw_train_docs: dict[str, list[EncodedDoc]],
    min_doc_chars: int,
) -> dict[str, Any]:
    """Independently re-read written `.bin` shards + `manifest.json` + `tokenizer.json` and audit."""
    import numpy as np

    t0 = time.monotonic()
    manifest_path = staging_dir / "manifest.json"
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    tok_path = staging_dir / "tokenizer.json"
    tokenizer = TokenizerAdapter(tok_path)
    assert manifest["vocab_size"] == tokenizer.vocab_size == EXPECTED_VOCAB_SIZE
    assert manifest["vocab_size"] % TILE_ALIGN == 0
    assert manifest["eos_id"] == tokenizer.eos_id

    seq_len = int(manifest["seq_len"])
    shard_tokens = int(manifest["shard_tokens"])
    eos_id = tokenizer.eos_id
    vocab_size = tokenizer.vocab_size
    n_domains = len(DOMAIN_ORDER)
    seqs_per_domain_per_shard = shard_tokens // (seq_len * n_domains)

    # 1. Raw pre-pack doc hash check across all kept val & train documents.
    raw_val_norm: set[bytes] = set()
    raw_val_line: set[bytes] = set()
    for dom in DOMAIN_ORDER:
        for doc in raw_val_docs[dom]:
            raw_val_norm.add(doc.norm_sha)
            raw_val_line.add(doc.line_sha)

    raw_train_val_norm_overlap = 0
    raw_train_val_line_overlap = 0
    raw_train_norm_seen: set[bytes] = set()
    raw_train_line_seen: set[bytes] = set()
    raw_train_intra_dup = 0
    for dom in DOMAIN_ORDER:
        for doc in raw_train_docs[dom]:
            if doc.norm_sha in raw_val_norm:
                raw_train_val_norm_overlap += 1
            if doc.line_sha in raw_val_line:
                raw_train_val_line_overlap += 1
            if doc.norm_sha in raw_train_norm_seen or doc.line_sha in raw_train_line_seen:
                raw_train_intra_dup += 1
            raw_train_norm_seen.add(doc.norm_sha)
            raw_train_line_seen.add(doc.line_sha)

    # 2. Read & verify all 4 written val shards directly from disk.
    val_decoded_norm: set[bytes] = set()
    val_decoded_line: set[bytes] = set()
    val_tok_doc_hashes: set[bytes] = set()
    val_seq512_hashes: set[bytes] = set()
    val_stats: dict[str, dict[str, Any]] = {}
    global_max_tok = -1
    global_min_tok = vocab_size

    for dom in DOMAIN_ORDER:
        vmeta = manifest["val_domains"][dom]
        vpath = staging_dir / vmeta["shard"]
        raw_bytes = vpath.read_bytes()
        if len(raw_bytes) % 4 != 0:
            raise RuntimeError(f"Val shard byte size not divisible by 4: {vpath}")
        arr = np.frombuffer(raw_bytes, dtype="<u4")
        if int(arr.size) != int(vmeta["tokens"]):
            raise RuntimeError(
                f"Val shard token count mismatch for {dom}: file={arr.size}, manifest={vmeta['tokens']}"
            )
        if arr.size % seq_len != 0:
            raise RuntimeError(f"Val shard not divisible by seq_len={seq_len}: {vpath}")

        arr_min = int(arr.min())
        arr_max = int(arr.max())
        if arr_min < 0 or arr_max >= vocab_size:
            raise RuntimeError(
                f"Val shard token out of range in {dom}: min={arr_min}, max={arr_max}"
            )
        global_min_tok = min(global_min_tok, arr_min)
        global_max_tok = max(global_max_tok, arr_max)

        # Verify every 512-token block hash and every eos-delimited decoded doc.
        mat = arr.reshape(-1, seq_len)
        for row in mat:
            val_seq512_hashes.add(hashlib.sha256(row.tobytes()).digest())

        decoded_full = tokenizer.decode(arr.tolist(), skip_special_tokens=True)
        decoded_bytes = len(decoded_full.encode("utf-8"))
        manifest_bytes = int(vmeta["utf8_bytes"])
        bpt_ratio = decoded_bytes / float(manifest_bytes) if manifest_bytes > 0 else 0.0

        val_docs_tok = split_token_stream_by_eos(arr, eos_id)
        hashed_val_docs = 0
        for tok_doc in val_docs_tok:
            tok_bytes = np.asarray(tok_doc, dtype="<u4").tobytes()
            val_tok_doc_hashes.add(hashlib.sha256(tok_bytes).digest())
            text = normalize_text(tokenizer.decode(tok_doc, skip_special_tokens=True))
            if len(text.strip()) < min_doc_chars:
                continue
            n_sha, l_sha = compute_dedup_hashes(text)
            val_decoded_norm.add(n_sha)
            val_decoded_line.add(l_sha)
            hashed_val_docs += 1

        val_stats[dom] = {
            "tokens": int(arr.size),
            "min_token_id": arr_min,
            "max_token_id": arr_max,
            "eos_count": int(np.count_nonzero(arr == eos_id)),
            "manifest_utf8_bytes": manifest_bytes,
            "decoded_utf8_bytes": decoded_bytes,
            "decoded_vs_manifest_byte_ratio": round(bpt_ratio, 6),
            "bytes_per_token": float(vmeta["bytes_per_token"]),
            "decoded_complete_docs_hashed": hashed_val_docs,
        }

    # 3. Read & verify all written train shards directly from disk.
    train_shards = list(manifest["train_shards"])
    expected_train_tokens = int(manifest["train_tokens"])
    total_train_tokens = 0
    train_val_seq512_overlap = 0
    first_5_domain_tokens: Counter[str] = Counter()
    domain_stream_chunks: dict[str, list[Any]] = {dom: [] for dom in DOMAIN_ORDER}
    per_domain_tokens: Counter[str] = Counter()

    for shard_idx, rel in enumerate(train_shards):
        tpath = staging_dir / rel
        raw_bytes = tpath.read_bytes()
        if len(raw_bytes) != shard_tokens * 4:
            raise RuntimeError(
                f"Train shard size mismatch for {rel}: got {len(raw_bytes)}, expected {shard_tokens * 4}"
            )
        arr = np.frombuffer(raw_bytes, dtype="<u4")
        if arr.size % seq_len != 0:
            raise RuntimeError(f"Train shard not divisible by seq_len={seq_len}: {rel}")

        arr_min = int(arr.min())
        arr_max = int(arr.max())
        if arr_min < 0 or arr_max >= vocab_size:
            raise RuntimeError(
                f"Train shard token out of range in {rel}: min={arr_min}, max={arr_max}"
            )
        global_min_tok = min(global_min_tok, arr_min)
        global_max_tok = max(global_max_tok, arr_max)
        total_train_tokens += int(arr.size)

        mat = arr.reshape(seqs_per_domain_per_shard * n_domains, seq_len)
        for row in mat:
            if hashlib.sha256(row.tobytes()).digest() in val_seq512_hashes:
                train_val_seq512_overlap += 1

        for dom_idx, dom in enumerate(DOMAIN_ORDER):
            dom_slice = mat[dom_idx::n_domains].copy()
            domain_stream_chunks[dom].append(dom_slice.reshape(-1))
            per_domain_tokens[dom] += int(dom_slice.size)
            if shard_idx < 5:
                first_5_domain_tokens[dom] += int(dom_slice.size)

    if total_train_tokens != expected_train_tokens:
        raise RuntimeError(
            f"Total train tokens mismatch: file={total_train_tokens}, manifest={expected_train_tokens}"
        )

    # 4. De-interleave and decode every complete eos-delimited train doc from written `.bin`.
    decoded_train_val_norm_overlap = 0
    decoded_train_val_line_overlap = 0
    decoded_train_val_tok_doc_overlap = 0
    decoded_train_intra_norm_dup = 0
    decoded_train_docs_checked = 0
    train_decoded_norm_seen: set[bytes] = set()
    domain_stream_sha_match: dict[str, bool] = {}

    for dom in DOMAIN_ORDER:
        full_dom = np.concatenate(domain_stream_chunks[dom])
        dom_sha = hashlib.sha256(full_dom.tobytes()).hexdigest()
        matched = dom_sha == expected_domain_hashes[dom]
        domain_stream_sha_match[dom] = matched
        if not matched:
            raise RuntimeError(f"De-interleaved train stream SHA mismatch for domain={dom}")

        dom_tok_docs = split_token_stream_by_eos(full_dom, eos_id)
        for tok_doc in dom_tok_docs:
            tok_sha = hashlib.sha256(np.asarray(tok_doc, dtype="<u4").tobytes()).digest()
            if tok_sha in val_tok_doc_hashes:
                decoded_train_val_tok_doc_overlap += 1
            text = normalize_text(tokenizer.decode(tok_doc, skip_special_tokens=True))
            if len(text.strip()) < min_doc_chars:
                continue
            decoded_train_docs_checked += 1
            n_sha, l_sha = compute_dedup_hashes(text)
            if n_sha in val_decoded_norm:
                decoded_train_val_norm_overlap += 1
            if l_sha in val_decoded_line:
                decoded_train_val_line_overlap += 1
            if n_sha in train_decoded_norm_seen:
                decoded_train_intra_norm_dup += 1
            else:
                train_decoded_norm_seen.add(n_sha)

        del domain_stream_chunks[dom]
        del full_dom

    total_train_val_overlap = (
        raw_train_val_norm_overlap
        + raw_train_val_line_overlap
        + decoded_train_val_norm_overlap
        + decoded_train_val_line_overlap
        + decoded_train_val_tok_doc_overlap
        + train_val_seq512_overlap
    )
    if total_train_val_overlap != 0:
        raise RuntimeError(
            f"FIREWALL VIOLATION: non-zero train/val overlap detected "
            f"(raw_norm={raw_train_val_norm_overlap}, raw_line={raw_train_val_line_overlap}, "
            f"dec_norm={decoded_train_val_norm_overlap}, dec_line={decoded_train_val_line_overlap}, "
            f"tok_doc={decoded_train_val_tok_doc_overlap}, seq512={train_val_seq512_overlap})"
        )

    elapsed = time.monotonic() - t0
    return {
        "verified": True,
        "dtype": "uint32_le",
        "seq_len_divisible": True,
        "global_min_token_id": global_min_tok,
        "global_max_token_id": global_max_tok,
        "train_shards_verified": len(train_shards),
        "train_tokens_verified": total_train_tokens,
        "per_domain_train_tokens_verified": {dom: per_domain_tokens[dom] for dom in DOMAIN_ORDER},
        "first_10m_domain_tokens": {dom: first_5_domain_tokens[dom] for dom in DOMAIN_ORDER},
        "domain_stream_sha_match": domain_stream_sha_match,
        "raw_train_val_norm_sha_overlap": raw_train_val_norm_overlap,
        "raw_train_val_line_sha_overlap": raw_train_val_line_overlap,
        "raw_train_intra_dup_count": raw_train_intra_dup,
        "decoded_train_docs_checked": decoded_train_docs_checked,
        "decoded_train_val_norm_sha_overlap": decoded_train_val_norm_overlap,
        "decoded_train_val_line_sha_overlap": decoded_train_val_line_overlap,
        "decoded_train_val_tok_doc_overlap": decoded_train_val_tok_doc_overlap,
        "decoded_train_intra_norm_dup": decoded_train_intra_norm_dup,
        "train_val_seq512_overlap": train_val_seq512_overlap,
        "train_val_sha_overlap": total_train_val_overlap,
        "val_verification": val_stats,
        "audit_elapsed_sec": round(elapsed, 2),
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
    """Run the full download, firewall, pack, write, audit, and atomic promote pipeline."""
    t_start = time.monotonic()
    output_dir = Path(os.path.expanduser(args.output_dir)).resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = output_dir.parent / f".{output_dir.name}.staging.{os.getpid()}"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=False)

    seq_len: int = args.seq_len
    shard_tokens: int = args.shard_tokens
    num_train_shards: int = args.num_train_shards
    val_tokens_per_domain: int = args.val_tokens_per_domain
    total_train_tokens = shard_tokens * num_train_shards
    n_domains = len(DOMAIN_ORDER)

    if total_train_tokens % n_domains != 0:
        raise ValueError(
            f"total_train_tokens={total_train_tokens} must be divisible by {n_domains}"
        )
    if shard_tokens % (seq_len * n_domains) != 0:
        raise ValueError(
            f"shard_tokens={shard_tokens} must be divisible by seq_len * {n_domains}"
        )
    if val_tokens_per_domain % seq_len != 0:
        raise ValueError(
            f"val_tokens_per_domain={val_tokens_per_domain} must be divisible by seq_len={seq_len}"
        )

    train_tokens_per_domain = total_train_tokens // n_domains
    print(
        f"[build] Target: {num_train_shards} train shards x {shard_tokens:,} tok = "
        f"{total_train_tokens:,} train tok ({train_tokens_per_domain:,}/domain), "
        f"val={val_tokens_per_domain:,}/domain ({val_tokens_per_domain * n_domains:,} total)",
        flush=True,
    )

    try:
        # Step 1: Download & validate tile-aligned 32K BPE tokenizer.
        tok_dst = staging_dir / TOKENIZER_FILENAME
        download_tokenizer(TOKENIZER_REPO, TOKENIZER_FILENAME, tok_dst)
        tokenizer = TokenizerAdapter(tok_dst)
        print(
            f"[tokenizer] {TOKENIZER_REPO}: vocab_size={tokenizer.vocab_size} "
            f"(div64={tokenizer.vocab_size % 64 == 0}), eos_id={tokenizer.eos_id}",
            flush=True,
        )

        # Step 2: Plan strictly disjoint val vs train shards for every sub-source.
        repo_cache: dict[str, list[str]] = {}
        subsource_plans: dict[str, tuple[list[str], list[str], list[str]]] = {}
        for spec in SUB_SOURCES:
            parquets = list_repo_parquets(repo_cache, spec.repo_id)
            subsource_plans[f"{spec.domain}:{spec.name}"] = select_split_shards(parquets, spec)

        firewall = DedupFirewall()
        source_manifest: dict[str, dict[str, Any]] = {dom: {} for dom in DOMAIN_ORDER}
        raw_val_docs: dict[str, list[EncodedDoc]] = {}
        raw_train_docs: dict[str, list[EncodedDoc]] = {}

        # Step 3: Build ALL 4 frozen held-out validation sets FIRST (firewall barrier).
        val_domains_meta: dict[str, dict[str, Any]] = {}
        reserved_val_shards_by_repo: dict[str, set[str]] = {}

        for dom in DOMAIN_ORDER:
            dom_specs = [s for s in SUB_SOURCES if s.domain == dom]
            dom_val_quotas = allocate_quotas(val_tokens_per_domain, [s.weight for s in dom_specs])
            pooled_dom_val_docs: list[EncodedDoc] = []

            for spec, quota in zip(dom_specs, dom_val_quotas, strict=True):
                val_shards, _, _ = subsource_plans[f"{spec.domain}:{spec.name}"]
                print(f"[val] {dom}/{spec.name}: target={quota:,} tok from {val_shards}", flush=True)
                docs, info = collect_subsource_docs(
                    spec,
                    val_shards,
                    is_val=True,
                    target_tokens=quota,
                    firewall=firewall,
                    tokenizer=tokenizer,
                    seed=args.seed,
                    min_doc_chars=args.min_doc_chars,
                    batch_size=args.encode_batch_size,
                    pool_all_shards=spec.val_prefix is not None,
                )
                pooled_dom_val_docs.extend(docs)
                source_manifest[dom][spec.name] = {"val": info}
                reserved_val_shards_by_repo.setdefault(spec.repo_id, set()).update(
                    info["shards_used"]
                )

            rng = random.Random(stable_seed(args.seed, f"shuffle_val:{dom}"))
            rng.shuffle(pooled_dom_val_docs)
            raw_val_docs[dom] = pooled_dom_val_docs

            val_arr, utf8_bytes, decoded_utf8_bytes, bpt, docs_used = pack_val_domain(
                pooled_dom_val_docs, val_tokens_per_domain, tokenizer
            )
            rel_path = f"val_{dom}/shard_00000.bin"
            out_path = staging_dir / rel_path
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(val_arr.tobytes(order="C"))

            val_domains_meta[dom] = {
                "shard": rel_path,
                "tokens": val_tokens_per_domain,
                "utf8_bytes": int(utf8_bytes),
                "bytes_per_token": round(bpt, 6),
                "decoded_utf8_bytes": int(decoded_utf8_bytes),
                "docs_packed": docs_used,
            }
            print(
                f"[val] wrote {rel_path}: {val_tokens_per_domain:,} tok, "
                f"{utf8_bytes:,} B, {bpt:.4f} B/tok (decoded={decoded_utf8_bytes:,} B, docs={docs_used})",
                flush=True,
            )

        # Step 4: Build ALL 4 train domains strictly after val firewall is populated.
        domain_arrays: dict[str, Any] = {}
        domain_hashes: dict[str, str] = {}
        domain_train_stats: dict[str, dict[str, Any]] = {}

        for dom in DOMAIN_ORDER:
            dom_specs = [s for s in SUB_SOURCES if s.domain == dom]
            dom_train_quotas = allocate_quotas(
                train_tokens_per_domain, [s.weight for s in dom_specs]
            )
            pooled_dom_train_docs: list[EncodedDoc] = []

            for spec, quota in zip(dom_specs, dom_train_quotas, strict=True):
                _, train_primary, train_fallback = subsource_plans[f"{spec.domain}:{spec.name}"]
                reserved = reserved_val_shards_by_repo.get(spec.repo_id, set())
                print(
                    f"[train] {dom}/{spec.name}: target={quota:,} tok "
                    f"(primary_shards={len(train_primary)}, pool_all={spec.pool_all_train_shards})",
                    flush=True,
                )
                docs, info = collect_subsource_docs(
                    spec,
                    train_primary,
                    is_val=False,
                    target_tokens=quota,
                    firewall=firewall,
                    tokenizer=tokenizer,
                    seed=args.seed,
                    min_doc_chars=args.min_doc_chars,
                    batch_size=args.encode_batch_size,
                    pool_all_shards=spec.pool_all_train_shards,
                    fallback_shards=train_fallback,
                    reserved_shards=reserved,
                )
                pooled_dom_train_docs.extend(docs)
                source_manifest[dom][spec.name]["train"] = info
                print(
                    f"[train]   got {info['collected_tokens']:,} tok in {info['docs']:,} docs "
                    f"(tiers={info['tiers_used']}, shards_used={len(info['shards_used'])})",
                    flush=True,
                )

            rng = random.Random(stable_seed(args.seed, f"shuffle_train:{dom}"))
            rng.shuffle(pooled_dom_train_docs)
            train_arr, utf8_bytes, docs_used, approx_bpt, used_docs = pack_train_domain(
                pooled_dom_train_docs, train_tokens_per_domain
            )
            domain_arrays[dom] = train_arr
            raw_train_docs[dom] = used_docs
            domain_hashes[dom] = hashlib.sha256(train_arr.tobytes(order="C")).hexdigest()
            domain_train_stats[dom] = {
                "tokens": train_tokens_per_domain,
                "docs_packed": docs_used,
                "approx_utf8_bytes": int(utf8_bytes),
                "approx_bytes_per_token": round(approx_bpt, 6),
                "stream_sha256": domain_hashes[dom],
            }
            del pooled_dom_train_docs

        # Step 5: Round-robin interleave `[code, math, science, web]` into 50 train shards.
        train_shard_paths = write_interleaved_train_shards(
            domain_arrays,
            staging_dir / "train",
            seq_len=seq_len,
            shard_tokens=shard_tokens,
            num_shards=num_train_shards,
        )
        del domain_arrays
        print(f"[train] wrote {len(train_shard_paths)} interleaved shards", flush=True)

        # Step 6: Write initial manifest.json, then run independent post-write audit.
        manifest: dict[str, Any] = {
            "version": CORPUS_VERSION,
            "name": CORPUS_NAME,
            "tokenizer": TOKENIZER_REPO,
            "tokenizer_file": TOKENIZER_FILENAME,
            "vocab_size": tokenizer.vocab_size,
            "eos_id": tokenizer.eos_id,
            "dtype": "uint32_le",
            "seq_len": seq_len,
            "shard_tokens": shard_tokens,
            "train_tokens": total_train_tokens,
            "train_shards": train_shard_paths,
            "domain_slot_order": list(DOMAIN_ORDER),
            "interleave_stride_tokens": seq_len,
            "domain_train_tokens": {dom: train_tokens_per_domain for dom in DOMAIN_ORDER},
            "val_domains": val_domains_meta,
            "seed": args.seed,
            "min_doc_chars": args.min_doc_chars,
            "domain_train_stats": domain_train_stats,
            "sources": source_manifest,
            "dedup_audit": {
                "train_val_sha_overlap": 0,
                "firewall_counters": {
                    "accepted_val_docs": firewall.accepted_val_docs,
                    "accepted_train_docs": firewall.accepted_train_docs,
                    "dropped_short": firewall.dropped_short,
                    "dropped_invalid_utf8": firewall.dropped_invalid_utf8,
                    "dropped_val_intra_norm": firewall.dropped_val_intra_norm,
                    "dropped_val_intra_line": firewall.dropped_val_intra_line,
                    "dropped_train_vs_val_norm": firewall.dropped_train_vs_val_norm,
                    "dropped_train_vs_val_line": firewall.dropped_train_vs_val_line,
                    "dropped_train_intra_norm": firewall.dropped_train_intra_norm,
                    "dropped_train_intra_line": firewall.dropped_train_intra_line,
                },
            },
        }
        manifest_path = staging_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        print("[audit] running independent post-write decoded verification pass...", flush=True)
        audit_result = independent_post_write_audit(
            staging_dir,
            expected_domain_hashes=domain_hashes,
            raw_val_docs=raw_val_docs,
            raw_train_docs=raw_train_docs,
            min_doc_chars=args.min_doc_chars,
        )
        manifest["dedup_audit"].update(audit_result)
        manifest["build_elapsed_sec"] = round(time.monotonic() - t_start, 2)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        # Step 7: Atomic staging directory rename into output_dir.
        atomic_replace_directory(staging_dir, output_dir)
        print(
            f"[done] atomically promoted {output_dir} in {manifest['build_elapsed_sec']}s "
            f"(max_tok={audit_result['global_max_token_id']}, "
            f"overlap={audit_result['train_val_sha_overlap']})",
            flush=True,
        )
        return manifest

    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build deterministic 4-domain STEM corpus + frozen val suite for p150a Zeller."
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help=f"Final output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    parser.add_argument("--shard-tokens", type=int, default=DEFAULT_SHARD_TOKENS)
    parser.add_argument("--num-train-shards", type=int, default=DEFAULT_NUM_TRAIN_SHARDS)
    parser.add_argument(
        "--val-tokens-per-domain", type=int, default=DEFAULT_VAL_TOKENS_PER_DOMAIN
    )
    parser.add_argument("--min-doc-chars", type=int, default=DEFAULT_MIN_DOC_CHARS)
    parser.add_argument("--encode-batch-size", type=int, default=DEFAULT_ENCODE_BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    build_corpus(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
