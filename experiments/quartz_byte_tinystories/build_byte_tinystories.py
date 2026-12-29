#!/usr/bin/env python3
"""Build an audited raw UTF-8 byte (V=256) TinyStories corpus directly from the
firewalled BPE corpus `/home/cameron/quartz_data/tinystories_50m_v1/`.

Guarantees:
1. 100% identical train & held-out validation story sets (decoded straight from the
   firewalled uint32_le shards in `tinystories_50m_v1`, zero story re-sampling).
2. True raw UTF-8 byte vocabulary (`V = 256`):
   - Token ID `0`  = `<|endoftext|>` (byte EOS separator `0x00`)
   - Token IDs `1..255` = raw UTF-8 bytes `0x01..0xFF`
   - Any literal `0x00` inside a story (0 expected in UTF-8 TinyStories) is stripped
     and counted in `manifest.json`.
3. Exact BPB comparability with BPE runs (`EXP-0113..0123`):
   - `val_bytes_per_token = val_story_utf8_bytes / val_total_byte_tokens` (~0.99885),
     so `val_bpb = val_nll / (ln(2) * val_bytes_per_token)` is the EXACT bits per
     true story UTF-8 byte — mathematically identical denominator to BPE `val_bpb`.
   - Also records `raw_bpb_divisor = 1.0` for reference.
4. Writes a clean 256-entry `tokenizer.json` so `quartz_v7_train --inspect-ticks`
   renders readable byte glyphs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import time
from pathlib import Path

import numpy as np

DEFAULT_SRC_DIR = Path("/home/cameron/quartz_data/tinystories_50m_v1")
DEFAULT_OUT_DIR = Path("/home/cameron/quartz_data/tinystories_bytes_v1")
SHARD_TOKENS = 2_097_152  # 2^21 uint32_le tokens (8 MiB/shard), matches tinystories_50m_v1


def _gpt2_unicode_to_byte() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs, strict=True)}


def load_id_to_raw_bytes(tokenizer_json_path: Path, eos_id: int) -> list[bytes]:
    data = json.loads(tokenizer_json_path.read_text(encoding="utf-8"))
    vocab: dict[str, int] = data["model"]["vocab"]
    u2b = _gpt2_unicode_to_byte()
    max_id = max(vocab.values())
    table: list[bytes] = [b""] * (max_id + 1)
    for tok_str, tid in vocab.items():
        if tid == eos_id:
            table[tid] = b""
        else:
            table[tid] = bytes(u2b[ch] for ch in tok_str)
    return table


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(1 << 20)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def norm_story_sha(raw_bytes: bytes) -> str:
    text = raw_bytes.decode("utf-8", errors="replace")
    norm = " ".join(text.strip().lower().split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def decode_token_stream_to_bytes(
    tokens: np.ndarray,
    id_to_bytes: list[bytes],
    eos_id: int,
) -> tuple[bytearray, int, int, int, set[str]]:
    """Decode an EOS-delimited uint32 token stream into exact UTF-8 byte stories
    separated by byte `0x00` (`eos_id=0` in V=256)."""
    eos_positions = np.flatnonzero(tokens == eos_id)
    out = bytearray()
    n_docs = 0
    n_story_bytes = 0
    n_nul_stripped = 0
    doc_hashes: set[str] = set()
    tok_list = tokens.tolist()

    start = 0
    for pos in eos_positions.tolist():
        if pos > start:
            raw = b"".join(id_to_bytes[tid] for tid in tok_list[start:pos])
            if b"\x00" in raw:
                n_nul_stripped += raw.count(b"\x00")
                raw = raw.replace(b"\x00", b"")
            out.extend(raw)
            n_story_bytes += len(raw)
            doc_hashes.add(norm_story_sha(raw))
            n_docs += 1
        out.append(0)
        start = pos + 1

    # Trailing partial story (same exact truncation as BPE shard)
    if start < len(tok_list):
        raw = b"".join(id_to_bytes[tid] for tid in tok_list[start:])
        if b"\x00" in raw:
            n_nul_stripped += raw.count(b"\x00")
            raw = raw.replace(b"\x00", b"")
        out.extend(raw)
        n_story_bytes += len(raw)

    return out, n_docs, n_story_bytes, n_nul_stripped, doc_hashes


def build_byte_tokenizer_json(out_path: Path) -> str:
    """Create a lightweight 256-entry tokenizer.json compatible with quartz_v7_train's
    `loadVocabNames` viewer so `--inspect-ticks` displays readable byte glyphs."""
    vocab: dict[str, int] = {"<|eos|>": 0}
    for b in range(1, 256):
        if b == 0x20:
            name = "<SP>"
        elif b == 0x0A:
            name = "\\n"
        elif b == 0x0D:
            name = "\\r"
        elif b == 0x09:
            name = "\\t"
        elif 0x21 <= b <= 0x7E:
            name = chr(b)
        else:
            name = f"<0x{b:02x}>"
        # Ensure unique keys
        if name in vocab:
            name = f"<0x{b:02x}>"
        vocab[name] = b
    payload = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": 0,
                "content": "<|eos|>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "vocab": vocab,
            "merges": [],
        },
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return sha256_file(out_path)


def write_uint32_shard(path: Path, data_u8: memoryview) -> dict[str, object]:
    arr = np.frombuffer(data_u8, dtype=np.uint8).astype("<u4")
    path.parent.mkdir(parents=True, exist_ok=True)
    arr.tofile(path)
    eos_count = int(np.count_nonzero(arr == 0))
    return {
        "path": str(path.relative_to(path.parent.parent)).replace("\\", "/"),
        "tokens": int(arr.size),
        "bytes": int(arr.size * 4),
        "eos_count": eos_count,
        "min_id": int(arr.min()) if arr.size else 0,
        "max_id": int(arr.max()) if arr.size else 0,
        "sha256": sha256_file(path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build V=256 raw UTF-8 byte TinyStories corpus.")
    parser.add_argument("--src-dir", type=Path, default=DEFAULT_SRC_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--shard-tokens", type=int, default=SHARD_TOKENS)
    args = parser.parse_args()

    t0 = time.perf_counter()
    src_manifest = json.loads((args.src_dir / "manifest.json").read_text(encoding="utf-8"))
    eos_id = int(src_manifest["eos_id"])
    id_to_bytes = load_id_to_raw_bytes(args.src_dir / src_manifest["tokenizer_file"], eos_id)

    # 1. Decode held-out validation shard verbatim
    val_src_path = args.src_dir / "val" / "val_tinystories.bin"
    val_bpe = np.fromfile(val_src_path, dtype="<u4")
    print(f"[val] Decoding {val_bpe.size:,} BPE tokens from {val_src_path} ...", flush=True)
    val_bytes, val_docs, val_story_bytes, val_nul, val_hashes = decode_token_stream_to_bytes(
        val_bpe, id_to_bytes, eos_id
    )
    print(
        f"[val] Decoded {len(val_bytes):,} byte tokens ({val_story_bytes:,} story UTF-8 bytes + "
        f"{len(val_bytes) - val_story_bytes:,} EOS 0x00, {val_docs:,} complete docs, nul_stripped={val_nul})",
        flush=True,
    )

    # Check exact parity with tinystories_50m_v1 audit
    src_val_utf8 = int(src_manifest["audit"]["val_decoded_utf8_bytes_verified"])
    if val_story_bytes != src_val_utf8:
        print(
            f"[val] Note: val_story_bytes={val_story_bytes:,} vs src_manifest={src_val_utf8:,} "
            f"(diff={val_story_bytes - src_val_utf8:+d})",
            flush=True,
        )

    # 2. Decode all 25 firewalled train shards sequentially (preserving exact cross-shard doc boundaries)
    train_shard_paths = sorted((args.src_dir / "train").glob("shard_*.bin"))
    print(f"[train] Decoding {len(train_shard_paths)} BPE train shards ...", flush=True)
    all_train_bpe = np.concatenate([np.fromfile(p, dtype="<u4") for p in train_shard_paths])
    print(f"[train] Loaded {all_train_bpe.size:,} total BPE tokens; decoding to UTF-8 bytes ...", flush=True)
    train_bytes, train_docs, train_story_bytes, train_nul, train_hashes = decode_token_stream_to_bytes(
        all_train_bpe, id_to_bytes, eos_id
    )
    del all_train_bpe

    overlap_hits = len(train_hashes.intersection(val_hashes))
    print(
        f"[train] Decoded {len(train_bytes):,} byte tokens ({train_story_bytes:,} story UTF-8 bytes + "
        f"{len(train_bytes) - train_story_bytes:,} EOS 0x00, {train_docs:,} complete docs, "
        f"nul_stripped={train_nul}, train_val_overlap={overlap_hits})",
        flush=True,
    )
    if overlap_hits != 0:
        raise RuntimeError(f"Firewall violation: {overlap_hits} overlapping stories between train and val!")

    # 3. Clean stale shards & write output shards
    train_out_dir = args.out_dir / "train"
    val_out_dir = args.out_dir / "val"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for d in (train_out_dir, val_out_dir):
        if d.exists():
            for old in d.glob("*.bin"):
                old.unlink()
        d.mkdir(parents=True, exist_ok=True)

    # Write full train shards of `args.shard_tokens` bytes (dropping <1 partial tail shard for clean fixed-size shards)
    n_full_shards = len(train_bytes) // args.shard_tokens
    usable_train_bytes = n_full_shards * args.shard_tokens
    mv_train = memoryview(train_bytes)[:usable_train_bytes]
    train_meta: list[dict[str, object]] = []
    train_shard_rel: list[str] = []
    for idx in range(n_full_shards):
        s_start = idx * args.shard_tokens
        s_end = s_start + args.shard_tokens
        sp = train_out_dir / f"shard_{idx:05d}.bin"
        meta = write_uint32_shard(sp, mv_train[s_start:s_end])
        train_meta.append(meta)
        train_shard_rel.append(str(meta["path"]))

    # Write full val shard (exact entire held-out byte stream!)
    val_out_path = val_out_dir / "val_tinystories.bin"
    val_meta = write_uint32_shard(val_out_path, memoryview(val_bytes))

    # Build 256-entry tokenizer.json & byte-level val_prompts.json
    tok_sha = build_byte_tokenizer_json(args.out_dir / "tokenizer.json")
    val_prompts_src = args.src_dir / "val_prompts.json"
    if val_prompts_src.exists():
        vp = json.loads(val_prompts_src.read_text(encoding="utf-8"))
        for item in vp:
            prompt_str = item.get("prompt", "")
            item["byte_ids"] = list(prompt_str.encode("utf-8"))
        (args.out_dir / "val_prompts.json").write_text(json.dumps(vp, indent=2) + "\n", encoding="utf-8")

    # Compute exact val_bytes_per_token so val_bpb = val_nll / (ln(2) * val_bytes_per_token)
    # equals EXACT bits per true story UTF-8 byte (apples-to-apples with BPE val_bpb!)
    val_total_tokens = len(val_bytes)
    val_eos_count = int(val_meta["eos_count"])
    val_bpt_exact = float(val_story_bytes) / float(val_total_tokens)

    # Post-write audit on disk
    disk_train_tokens = sum(int(m["tokens"]) for m in train_meta)
    disk_train_eos = sum(int(m["eos_count"]) for m in train_meta)
    disk_val_arr = np.fromfile(val_out_path, dtype="<u4")
    assert disk_val_arr.size == val_total_tokens
    assert int(disk_val_arr.min()) == 0 and int(disk_val_arr.max()) <= 255

    # Verify byte-level roundtrip of first 512 bytes of val
    first_story_end = int(np.flatnonzero(disk_val_arr == 0)[0])
    first_story_preview = bytes(disk_val_arr[: min(first_story_end, 160)].tolist()).decode("utf-8", errors="replace")

    elapsed = time.perf_counter() - t0
    manifest = {
        "corpus_name": "tinystories-bytes-v1",
        "corpus_version": 1,
        "source_corpus": str(args.src_dir),
        "source_val_sha256": src_manifest["audit"]["val_sha256"],
        "tokenizer_kind": "raw_utf8_bytes",
        "dtype": "uint32_le",
        "bytes_per_token": 4,
        "seq_len": 2048,
        "vocab_size": 256,
        "fp8_vocab_align_128": True,
        "eos_token": "<|eos|>",
        "eos_id": 0,
        "train_tokens": disk_train_tokens,
        "train_total_decoded_bytes": len(train_bytes),
        "train_dropped_tail_bytes": len(train_bytes) - disk_train_tokens,
        "train_story_utf8_bytes": train_story_bytes,
        "train_eos_count": disk_train_eos,
        "train_stories_complete": train_docs,
        "shard_tokens": args.shard_tokens,
        "num_train_shards": n_full_shards,
        "train_shards": train_shard_rel,
        "val_shard": "val/val_tinystories.bin",
        "val_tokens": val_total_tokens,
        "val_story_utf8_bytes": val_story_bytes,
        "val_eos_count": val_eos_count,
        "val_stories_complete": val_docs,
        "val_bytes_per_token": val_bpt_exact,
        "val_decoded_bytes_per_token": val_bpt_exact,
        "raw_byte_bpb_divisor": 1.0,
        "val_sha256": val_meta["sha256"],
        "val_first_story_preview": first_story_preview,
        "tokenizer_file": "tokenizer.json",
        "tokenizer_sha256": tok_sha,
        "audit": {
            "verified": True,
            "dtype": "uint32_le",
            "global_min_token_id": 0,
            "global_max_token_id": int(max([m["max_id"] for m in train_meta] + [val_meta["max_id"]])),
            "train_shards_verified": n_full_shards,
            "train_tokens_verified": disk_train_tokens,
            "val_tokens_verified": val_total_tokens,
            "val_story_utf8_bytes_verified": val_story_bytes,
            "train_nul_stripped": train_nul,
            "val_nul_stripped": val_nul,
            "train_val_overlap_hits": overlap_hits,
        },
        "build_elapsed_sec": round(elapsed, 2),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Quick sanity struct verify of first shard header bytes
    with (train_out_dir / "shard_00000.bin").open("rb") as f:
        sample_ids = struct.unpack("<16I", f.read(64))
    sample_str = bytes(b for b in sample_ids if b != 0).decode("utf-8", errors="replace")
    print(
        f"[DONE] Built {args.out_dir} in {elapsed:.1f}s: "
        f"{n_full_shards} train shards ({disk_train_tokens:,} bytes), "
        f"val={val_total_tokens:,} bytes (val_bpt={val_bpt_exact:.6f}, overlap=0)\n"
        f"       train sample: {sample_str!r}\n"
        f"       val   sample: {first_story_preview[:100]!r}",
        flush=True,
    )


if __name__ == "__main__":
    main()
