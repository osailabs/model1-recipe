"""Pickle-free 64K BPE tokenizer loader (`model1_64k.tiktoken` + `tokenizer_config.json`).

Uses Rust `tiktoken.Encoding` when available (~1000x faster than Python BPE) with a
bit-identical pure-Python `regex` fallback for minimal CPU environments.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Model1Tokenizer64KConfig:
    """JSON metadata bundled alongside `model1_64k.tiktoken`."""

    vocab_size: int = 65536
    n_mergeable_pieces: int = 65504
    eod_id: int = 65504
    pad_id: int = 65519
    pat_str: str = ""
    tiktoken_file: str = "model1_64k.tiktoken"
    special_tokens: dict[str, int] | None = None


class Model1Tokenizer64K:
    """Bit-exact 64K byte-level BPE tokenizer backed by Rust `tiktoken` (or pure-Python fallback)."""

    def __init__(self, tokenizer_dir: str | Path) -> None:
        self.root = Path(tokenizer_dir)
        cfg_path = self.root / "tokenizer_config.json"
        raw_cfg: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.vocab_size = int(raw_cfg.get("vocab_size", 65536))
        self.eod_id = int(raw_cfg.get("eod_id", 65504))
        self.pad_id = int(raw_cfg.get("pad_id", 65519))
        self.pat_str = str(raw_cfg["pat_str"])
        self.special_tokens: dict[str, int] = {
            str(k): int(v) for k, v in raw_cfg.get("special_tokens", {}).items()
        }

        tik_path = self.root / str(raw_cfg.get("tiktoken_file", "model1_64k.tiktoken"))
        mergeable_ranks: dict[bytes, int] = {}
        pieces: list[bytes] = []
        for line in tik_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            b64_piece, rank_str = line.split(" ", 1)
            piece = base64.b64decode(b64_piece)
            rank = int(rank_str)
            mergeable_ranks[piece] = rank
            pieces.append(piece)

        self._mergeable_ranks = mergeable_ranks
        self._pieces = pieces
        special_by_id = {tid: tok.encode("utf-8") for tok, tid in self.special_tokens.items()}
        while len(self._pieces) < self.vocab_size:
            tid = len(self._pieces)
            self._pieces.append(b"\n\n" if tid == self.eod_id else special_by_id.get(tid, b""))

        self._enc: Any = None
        self._pat: Any = None
        try:
            import tiktoken  # type: ignore[import-not-found]

            self._enc = tiktoken.Encoding(
                name="model1_64k",
                pat_str=self.pat_str,
                mergeable_ranks=self._mergeable_ranks,
                special_tokens=self.special_tokens,
            )
        except Exception:
            import regex  # type: ignore[import-not-found]

            self._pat = regex.compile(self.pat_str)

    @property
    def backend(self) -> str:
        return "tiktoken" if self._enc is not None else "python_regex"

    def encode_ordinary(self, text: str) -> list[int]:
        """Encode plain text without interpreting special-token strings."""
        if self._enc is not None:
            return list(self._enc.encode_ordinary(text))
        out: list[int] = []
        ranks = self._mergeable_ranks
        for match in self._pat.finditer(text):
            chunk = match.group(0).encode("utf-8")
            direct = ranks.get(chunk)
            if direct is not None:
                out.append(direct)
                continue
            parts = [bytes([b]) for b in chunk]
            while len(parts) > 1:
                best_rank: int | None = None
                best_idx = -1
                for i in range(len(parts) - 1):
                    r = ranks.get(parts[i] + parts[i + 1])
                    if r is not None and (best_rank is None or r < best_rank):
                        best_rank = r
                        best_idx = i
                if best_idx < 0:
                    break
                parts[best_idx : best_idx + 2] = [parts[best_idx] + parts[best_idx + 1]]
            out.extend(ranks[p] for p in parts)
        return out

    def encode_ordinary_batch(self, texts: Sequence[str], num_threads: int = 8) -> list[list[int]]:
        """Multi-threaded batch encoding via Rust `tiktoken` (or sequential fallback)."""
        if self._enc is not None:
            return list(
                self._enc.encode_ordinary_batch(list(texts), num_threads=max(1, int(num_threads)))
            )
        return [self.encode_ordinary(t) for t in texts]

    def decode(self, ids: Sequence[int]) -> str:
        """Decode token IDs back to UTF-8 text."""
        return b"".join(self._pieces[int(t)] for t in ids).decode("utf-8", errors="replace")
