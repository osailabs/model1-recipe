"""Zero-PyTorch Online GRPO / DAPO + Multi-Turn Self-Debug RLVR Orchestrator for Zeller.

Stage 3 of OSAI-Kernel-2 (`Inkling-2-3.76B-Grafted`).
Uses 100% pure Python stdlib (ZERO PyTorch / JAX / third-party dependencies):
  - Rollouts: zero-Python `zeller --serve` (FP8 weights + FP8 KV cache + OpenAI HTTP API)
  - Verification: live `ZellerKernelGym v2` (`nvcc --ptxas-options=-v` + FP64 + 128 MB L2-flush
    + Zig `0.14.1` `ReleaseSafe` leak check & `ReleaseFast` timer)
  - Tokenization: zero-Python `zeller --tokenize-test <tok> --tokenize-jsonl -`
    (with optional lazy `tokenizers` fallback if `zeller` binary is unavailable)
  - Logprob extraction (`pi_old`, `pi_ref`): zero-Python `zeller --rlvr-logp-in`
  - Policy-gradient updates (FP8 + NorMuon / AdamW + DAPO clip-higher + Schulman k3 KL):
    zero-Python `zeller --rlvr-train`

Binary trajectory format (`ZRLV` v1, little-endian):
  Header (64 bytes):
    <4s magic="ZRLV", u32 version=1, u32 n_seqs, u32 seq_len,
     u32 flags (bit0=has_old_logp, bit1=has_ref_logp),
     u64 total_active_tokens, 36B reserved=0>
  Body (N = n_seqs * seq_len contiguous LE arrays):
    input_ids[N] u32, target_ids[N] u32 (0xFFFFFFFF masked),
    token_weights[N] f32 (pre-normalized signed advantage or SFT weight),
    [old_logp[N] f32], [ref_logp[N] f32].

Usage (H200):
  python experiments/osai_kernel2/run_zeller_grpo.py \\
    --zeller-bin ~/zeller/zig-out/bin/zeller \\
    --init-ckpt /home/riftuser/checkpoints/inkling2-stage2b \\
    --out-dir /home/riftuser/runs/k2_grpo_v1 \\
    --sft-warmup-jsonl /home/riftuser/zeller_data/k2_verified_synth_v1/verified_synth_midtrain.jsonl \\
    --sft-warmup-steps 8 \\
    --skills cuda_bw_fusion,zig_systems,cuda_tensor_decode \\
    --iters 20 --group-size 8 --turn2-repairs 2 --eval-every 5
"""

from __future__ import annotations

import argparse
import array
import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from .eval_zeller_gym import (
        _normalize_completion,
        build_turn1_prompt,
        build_turn2_prompt,
        evaluate_suite,
    )
    from .skill_tasks import VALID_SKILLS, KernelSkillTask, list_tasks
    from .zeller_kernel_gym import (
        GPUHardwareProfile,
        ZellerVerifyResult,
        detect_hardware_profile,
        extract_code_block,
        verify_candidate,
    )
except ImportError:
    from eval_zeller_gym import (  # type: ignore[no-redef]
        _normalize_completion,
        build_turn1_prompt,
        build_turn2_prompt,
        evaluate_suite,
    )
    from skill_tasks import VALID_SKILLS, KernelSkillTask, list_tasks  # type: ignore[no-redef]
    from zeller_kernel_gym import (  # type: ignore[no-redef]
        GPUHardwareProfile,
        ZellerVerifyResult,
        detect_hardware_profile,
        extract_code_block,
        verify_candidate,
    )


# ---------------------------------------------------------------------------
# Constants & Binary ZRLV v1 Format
# ---------------------------------------------------------------------------

ZRLV_MAGIC = b"ZRLV"
ZRLV_VERSION = 1
ZRLV_HEADER_STRUCT = struct.Struct("<4sIIIIQ36s")
ZRLV_HEADER_BYTES = 64
ZRLV_FLAG_OLD_LOGP = 1 << 0
ZRLV_FLAG_REF_LOGP = 1 << 1
MASKED_TARGET_ID = 0xFFFFFFFF
V_UNPADDED = 200058


@dataclass(frozen=True)
class PackedTrajectory:
    """One tokenized prompt+completion RLVR/SFT trajectory before batch packing."""

    prompt_ids: list[int]
    comp_ids: list[int]
    advantage: float
    task_id: str = ""
    skill: str = ""
    turn: int = 1
    reward: float = 0.0
    passed: bool = False
    is_anchor: bool = False


@dataclass(frozen=True)
class ZrlvBatchMeta:
    n_seqs: int
    seq_len: int
    flags: int
    total_active_tokens: int


def _le_u32_bytes(vals: Sequence[int]) -> bytes:
    arr = array.array("I", (int(v) & 0xFFFFFFFF for v in vals))
    if sys.byteorder != "little":
        arr.byteswap()
    return arr.tobytes()


def _le_f32_bytes(vals: Sequence[float]) -> bytes:
    arr = array.array("f", (float(v) for v in vals))
    if sys.byteorder != "little":
        arr.byteswap()
    return arr.tobytes()


def _read_le_u32(raw: bytes, offset: int, count: int) -> list[int]:
    arr = array.array("I")
    arr.frombytes(raw[offset : offset + count * 4])
    if sys.byteorder != "little":
        arr.byteswap()
    return list(arr)


def _read_le_f32(raw: bytes, offset: int, count: int) -> list[float]:
    arr = array.array("f")
    arr.frombytes(raw[offset : offset + count * 4])
    if sys.byteorder != "little":
        arr.byteswap()
    return list(arr)


def pack_zrlv_bytes(
    trajectories: Sequence[PackedTrajectory],
    *,
    seq_len: int,
    normalize_by_active: bool = True,
    step_seqs: int = 0,
    old_logps: Sequence[Sequence[float]] | None = None,
    ref_logps: Sequence[Sequence[float]] | None = None,
    v_valid: int = V_UNPADDED,
) -> tuple[bytes, ZrlvBatchMeta]:
    """Pack causal next-token-shifted trajectories into `ZRLV` v1 bytes.

    Shifting invariant (prompt length P, completion length C):
      - `seq = prompt_ids + comp_ids` (truncated to `seq_len`)
      - `input_ids[i] = seq[i]` for `i < len(seq)` else `0`
      - `target_ids[i] = seq[i + 1]` for completion target positions `i in [P - 1, P + C - 2]`
        (so the first completion token `comp_ids[0]` is predicted from `prompt_ids[-1]`)
      - All prompt, tail, and padding positions get `target_ids = 0xFFFFFFFF` and `weight = 0.0`.
    """
    if seq_len < 2:
        raise ValueError(f"seq_len must be >= 2, got {seq_len}")
    if not trajectories:
        raise ValueError("Cannot pack empty trajectory list into ZRLV")
    if old_logps is not None and len(old_logps) != len(trajectories):
        raise ValueError("old_logps length mismatch")
    if ref_logps is not None and len(ref_logps) != len(trajectories):
        raise ValueError("ref_logps length mismatch")

    rows_in: list[list[int]] = []
    rows_tgt: list[list[int]] = []
    rows_raw_adv: list[tuple[int, int, float]] = []
    rows_old: list[list[float]] | None = [] if old_logps is not None else None
    rows_ref: list[list[float]] | None = [] if ref_logps is not None else None
    total_active = 0

    for idx, tr in enumerate(trajectories):
        if not tr.prompt_ids or not tr.comp_ids:
            continue
        p_ids = [int(x) for x in tr.prompt_ids]
        c_ids = [int(x) for x in tr.comp_ids]
        if any(x < 0 or x >= v_valid for x in p_ids) or any(x < 0 or x >= v_valid for x in c_ids):
            continue
        if len(p_ids) >= seq_len:
            # Keep the tail of the prompt only if impossible? Safer: skip overly long prompt.
            continue
        max_comp = seq_len - len(p_ids)
        c_ids = c_ids[:max_comp]
        if not c_ids:
            continue

        seq = p_ids + c_ids
        in_row = [0] * seq_len
        tgt_row = [MASKED_TARGET_ID] * seq_len
        for i, tok in enumerate(seq):
            in_row[i] = tok

        start_pred = len(p_ids) - 1
        end_pred = len(seq) - 1  # exclusive: predicts seq[start_pred+1 .. end_pred] == c_ids
        if end_pred <= start_pred:
            continue
        for i in range(start_pred, end_pred):
            tgt_row[i] = seq[i + 1]
        active_cnt = end_pred - start_pred
        total_active += active_cnt

        rows_in.append(in_row)
        rows_tgt.append(tgt_row)
        rows_raw_adv.append((start_pred, end_pred, float(tr.advantage)))

        if rows_old is not None and old_logps is not None:
            ol = [0.0] * seq_len
            src = old_logps[idx]
            for i in range(start_pred, end_pred):
                val = float(src[i]) if i < len(src) else 0.0
                ol[i] = val if math.isfinite(val) else 0.0
            rows_old.append(ol)
        if rows_ref is not None and ref_logps is not None:
            rl = [0.0] * seq_len
            src = ref_logps[idx]
            for i in range(start_pred, end_pred):
                val = float(src[i]) if i < len(src) else 0.0
                rl[i] = val if math.isfinite(val) else 0.0
            rows_ref.append(rl)

    if not rows_in or total_active == 0:
        raise ValueError("No valid trajectories fit inside seq_len")

    n_seqs = len(rows_in)
    # Compute exact denominator per optimizer step chunk when step_seqs > 0 (e.g. multi-step SFT warmup)
    # so every optimizer step has exact mean-per-active-token gradient magnitude.
    step_denoms: list[float] = [1.0] * n_seqs
    if normalize_by_active:
        chunk_sz = step_seqs if (step_seqs > 0 and step_seqs < n_seqs) else n_seqs
        for s0 in range(0, n_seqs, chunk_sz):
            s1 = min(s0 + chunk_sz, n_seqs)
            chunk_active = sum(rows_raw_adv[j][1] - rows_raw_adv[j][0] for j in range(s0, s1))
            d_val = float(max(chunk_active, 1))
            for j in range(s0, s1):
                step_denoms[j] = d_val

    flat_in: list[int] = []
    flat_tgt: list[int] = []
    flat_w: list[float] = []
    flat_old: list[float] = []
    flat_ref: list[float] = []

    for i in range(n_seqs):
        flat_in.extend(rows_in[i])
        flat_tgt.extend(rows_tgt[i])
        s_p, e_p, adv = rows_raw_adv[i]
        w_row = [0.0] * seq_len
        w_tok = adv / step_denoms[i] if math.isfinite(adv) else 0.0
        for pos in range(s_p, e_p):
            w_row[pos] = w_tok
        flat_w.extend(w_row)
        if rows_old is not None:
            flat_old.extend(rows_old[i])
        if rows_ref is not None:
            flat_ref.extend(rows_ref[i])

    flags = 0
    if rows_old is not None:
        flags |= ZRLV_FLAG_OLD_LOGP
    if rows_ref is not None:
        flags |= ZRLV_FLAG_REF_LOGP

    header = ZRLV_HEADER_STRUCT.pack(
        ZRLV_MAGIC, ZRLV_VERSION, n_seqs, seq_len, flags, total_active, b"\x00" * 36
    )
    parts = [header, _le_u32_bytes(flat_in), _le_u32_bytes(flat_tgt), _le_f32_bytes(flat_w)]
    if rows_old is not None:
        parts.append(_le_f32_bytes(flat_old))
    if rows_ref is not None:
        parts.append(_le_f32_bytes(flat_ref))
    meta = ZrlvBatchMeta(n_seqs=n_seqs, seq_len=seq_len, flags=flags, total_active_tokens=total_active)
    return b"".join(parts), meta


def write_zrlv_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def read_zrlv_file(path: Path) -> tuple[ZrlvBatchMeta, list[int], list[int], list[float], list[float] | None, list[float] | None]:
    raw = path.read_bytes()
    if len(raw) < ZRLV_HEADER_BYTES:
        raise ValueError(f"Truncated ZRLV header: {path}")
    magic, ver, n_seqs, seq_len, flags, total_active, _res = ZRLV_HEADER_STRUCT.unpack_from(raw, 0)
    if magic != ZRLV_MAGIC or ver != ZRLV_VERSION:
        raise ValueError(f"Invalid ZRLV magic/version: {magic!r} v{ver}")
    n_elem = n_seqs * seq_len
    has_old = (flags & ZRLV_FLAG_OLD_LOGP) != 0
    has_ref = (flags & ZRLV_FLAG_REF_LOGP) != 0
    n_arr = 3 + int(has_old) + int(has_ref)
    if len(raw) != ZRLV_HEADER_BYTES + n_arr * n_elem * 4:
        raise ValueError(f"ZRLV length mismatch: got {len(raw)}")
    off = ZRLV_HEADER_BYTES
    in_ids = _read_le_u32(raw, off, n_elem)
    off += n_elem * 4
    tgt_ids = _read_le_u32(raw, off, n_elem)
    off += n_elem * 4
    weights = _read_le_f32(raw, off, n_elem)
    off += n_elem * 4
    old_lp: list[float] | None = None
    ref_lp: list[float] | None = None
    if has_old:
        old_lp = _read_le_f32(raw, off, n_elem)
        off += n_elem * 4
    if has_ref:
        ref_lp = _read_le_f32(raw, off, n_elem)
    return (
        ZrlvBatchMeta(n_seqs=n_seqs, seq_len=seq_len, flags=flags, total_active_tokens=total_active),
        in_ids,
        tgt_ids,
        weights,
        old_lp,
        ref_lp,
    )


def patch_zrlv_logps(
    zrlv_path: Path,
    *,
    old_logp_path: Path | None = None,
    ref_logp_path: Path | None = None,
    v_valid: int = V_UNPADDED,
) -> ZrlvBatchMeta:
    """Attach little-endian `[n_seqs * seq_len] f32` logprobs atomically into a ZRLV file."""
    meta, in_ids, tgt_ids, weights, cur_old, cur_ref = read_zrlv_file(zrlv_path)
    n_elem = meta.n_seqs * meta.seq_len
    new_old = cur_old
    new_ref = cur_ref

    if old_logp_path is not None:
        raw_old = old_logp_path.read_bytes()
        if len(raw_old) != n_elem * 4:
            raise ValueError(f"old_logp size mismatch: {len(raw_old)} != {n_elem * 4}")
        vals = _read_le_f32(raw_old, 0, n_elem)
        new_old = [
            (vals[i] if (tgt_ids[i] < v_valid and math.isfinite(vals[i])) else 0.0)
            for i in range(n_elem)
        ]

    if ref_logp_path is not None:
        raw_ref = ref_logp_path.read_bytes()
        if len(raw_ref) != n_elem * 4:
            raise ValueError(f"ref_logp size mismatch: {len(raw_ref)} != {n_elem * 4}")
        vals = _read_le_f32(raw_ref, 0, n_elem)
        new_ref = [
            (vals[i] if (tgt_ids[i] < v_valid and math.isfinite(vals[i])) else 0.0)
            for i in range(n_elem)
        ]

    flags = 0
    if new_old is not None:
        flags |= ZRLV_FLAG_OLD_LOGP
    if new_ref is not None:
        flags |= ZRLV_FLAG_REF_LOGP

    header = ZRLV_HEADER_STRUCT.pack(
        ZRLV_MAGIC, ZRLV_VERSION, meta.n_seqs, meta.seq_len, flags, meta.total_active_tokens, b"\x00" * 36
    )
    parts = [header, _le_u32_bytes(in_ids), _le_u32_bytes(tgt_ids), _le_f32_bytes(weights)]
    if new_old is not None:
        parts.append(_le_f32_bytes(new_old))
    if new_ref is not None:
        parts.append(_le_f32_bytes(new_ref))
    write_zrlv_atomic(zrlv_path, b"".join(parts))
    return ZrlvBatchMeta(
        n_seqs=meta.n_seqs,
        seq_len=meta.seq_len,
        flags=flags,
        total_active_tokens=meta.total_active_tokens,
    )


# ---------------------------------------------------------------------------
# Pure-Zig Tokenizer Bridge (`zeller --tokenize-test --tokenize-jsonl -`)
# ---------------------------------------------------------------------------


class ZellerTokenizerBridge:
    """Zero-Python batch tokenizer backed by Zeller's pure-Zig 200K BPE engine."""

    def __init__(self, zeller_bin: str | None, tokenizer_path: Path, *, chunk_size: int = 64) -> None:
        self.zeller_bin = zeller_bin
        self.tokenizer_path = tokenizer_path
        self.chunk_size = max(1, chunk_size)
        self.eos_id: int | None = None
        self._hf_tok: Any = None

    def _ensure_hf_fallback(self) -> Any:
        if self._hf_tok is None:
            from tokenizers import Tokenizer  # type: ignore[import-not-found]

            self._hf_tok = Tokenizer.from_file(str(self.tokenizer_path))
            for cand in ("<|end_of_text|>", "<|endoftext|>", "<|im_end|>", "</s>"):
                tid = self._hf_tok.token_to_id(cand)
                if tid is not None:
                    self.eos_id = int(tid)
                    break
        return self._hf_tok

    def encode_batch(self, texts: Sequence[str]) -> list[list[int]]:
        if not texts:
            return []
        if self.zeller_bin and Path(self.zeller_bin).exists():
            out: list[list[int]] = []
            for start in range(0, len(texts), self.chunk_size):
                chunk = texts[start : start + self.chunk_size]
                stdin_payload = "\n".join(json.dumps(t, ensure_ascii=False) for t in chunk) + "\n"
                proc = subprocess.run(
                    [
                        self.zeller_bin,
                        "--tokenize-test",
                        str(self.tokenizer_path),
                        "--tokenize-jsonl",
                        "-",
                    ],
                    input=stdin_payload,
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"zeller --tokenize-jsonl failed (rc={proc.returncode}): {proc.stderr[:400]}"
                    )
                parsed = json.loads(proc.stdout.strip().splitlines()[-1])
                if self.eos_id is None and parsed.get("eos_id") is not None:
                    self.eos_id = int(parsed["eos_id"])
                results = parsed.get("results", [])
                if len(results) != len(chunk):
                    raise RuntimeError(
                        f"Tokenizer result count mismatch: expected {len(chunk)}, got {len(results)}"
                    )
                out.extend([[int(tid) for tid in r["ids"]] for r in results])
            return out

        tok = self._ensure_hf_fallback()
        return [[int(tid) for tid in tok.encode(t).ids] for t in texts]


# ---------------------------------------------------------------------------
# Anti-Leakage Firewall & Verified Synth JSONL Loader
# ---------------------------------------------------------------------------


def build_eval_firewall_tokens() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Build dynamic substring and word-boundary blocklists covering all val & sealed tasks."""
    substrings: set[str] = {
        "block_attn_res",
        "blockattnres",
        "gelu_tanh_res",
        "engram_inject",
        "message_gate",
        "msggate",
        "splitmix64",
        "bpe_merge",
        "ring_batcher",
        "roofline_analyzer",
        "fp8_kv_decode",
        "moe_scatter_combine",
    }
    words: set[str] = set()
    for split in ("val", "sealed"):
        for task in list_tasks(split=split):
            substrings.add(task.task_id.lower())
            if task.entrypoint:
                substrings.add(task.entrypoint.lower())
            for sym in task.required_symbols:
                words.add(sym)
    return tuple(sorted(substrings)), tuple(sorted(words))


def _record_hits_firewall(
    text: str,
    meta_str: str,
    substrings: tuple[str, ...],
    words: tuple[str, ...],
) -> bool:
    low = (meta_str + "\n" + text).lower()
    if any(sub in low for sub in substrings):
        return True
    return any(len(w) >= 5 and re.search(rf"\b{re.escape(w)}\b", text) for w in words)


def _split_prompt_completion(rec: dict[str, Any]) -> tuple[str, str] | None:
    if isinstance(rec.get("prompt"), str) and isinstance(rec.get("completion"), str):
        return rec["prompt"], rec["completion"]
    txt = rec.get("text")
    if not isinstance(txt, str) or not txt.strip():
        return None
    for marker in ("\n\n### Assistant\n", "### Assistant\n"):
        pos = txt.find(marker)
        if pos >= 0:
            p = txt[: pos + len(marker)]
            c = txt[pos + len(marker) :]
            if p.strip() and c.strip():
                return p, c
    return None


def load_verified_synth_pairs(
    jsonl_path: Path,
    *,
    max_pairs: int = 0,
    skills: Sequence[str] | None = None,
) -> list[tuple[str, str, str]]:
    """Load firewall-clean `(prompt, completion, skill_hint)` pairs from JSONL."""
    if not jsonl_path.exists():
        raise FileNotFoundError(f"JSONL not found: {jsonl_path}")
    subs, words = build_eval_firewall_tokens()
    allowed_langs: set[str] | None = None
    if skills:
        allowed_langs = set()
        for sk in skills:
            allowed_langs.add("zig" if sk == "zig_systems" else "cuda")

    pairs: list[tuple[str, str, str]] = []
    skipped_fw = 0
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue
            pc = _split_prompt_completion(rec)
            if pc is None:
                continue
            prompt, comp = pc
            meta_str = " ".join(str(rec.get(k, "")) for k in ("id", "family", "variant", "kind", "skill", "lang"))
            if _record_hits_firewall(prompt + "\n" + comp, meta_str, subs, words):
                skipped_fw += 1
                continue
            is_zig = ("```zig" in comp) or ("zig" in str(rec.get("lang", "")).lower())
            lang_hint = "zig" if is_zig else "cuda"
            if allowed_langs is not None and lang_hint not in allowed_langs:
                continue
            pairs.append((prompt, comp, "zig_systems" if is_zig else "cuda_bw_fusion"))
            if max_pairs > 0 and len(pairs) >= max_pairs:
                break
    if skipped_fw:
        print(f"[Firewall] Filtered {skipped_fw} val/sealed-adjacent records from {jsonl_path}", flush=True)
    return pairs


# ---------------------------------------------------------------------------
# Dr.GRPO Advantage Calculation & Replay Winners Buffer
# ---------------------------------------------------------------------------


def compute_drgrpo_advantages(
    rewards: Sequence[float],
    *,
    neg_adv_scale: float = 0.5,
    max_abs_adv: float = 2.0,
    min_group_spread: float = 1e-4,
) -> list[float] | None:
    """Compute length-unbiased Dr.GRPO group-centered advantages (no std division).

    Returns `None` if the group is degenerate (`max(r) - min(r) < min_group_spread`).
    """
    if len(rewards) < 2:
        return None
    r_vals = [float(r) if math.isfinite(r) else 0.0 for r in rewards]
    if (max(r_vals) - min(r_vals)) < min_group_spread:
        return None
    mean_r = sum(r_vals) / float(len(r_vals))
    advs: list[float] = []
    for r in r_vals:
        a = r - mean_r
        if a < 0.0:
            a *= neg_adv_scale
        a = max(-max_abs_adv, min(max_abs_adv, a))
        advs.append(a)
    return advs


def compute_turn2_advantage(
    prev_reward: float,
    new_reward: float,
    *,
    prev_passed: bool,
    new_passed: bool,
    comeback_bonus: float = 1.25,
    neg_adv_scale: float = 0.5,
    max_abs_adv: float = 2.0,
) -> float:
    """Compute self-debug Turn-2 advantage relative to the Turn-1 attempt."""
    delta = float(new_reward) - float(prev_reward)
    if (not prev_passed) and new_passed:
        delta = max(delta, 0.25) * comeback_bonus
    elif delta < 0.0:
        delta *= neg_adv_scale
    return max(-max_abs_adv, min(max_abs_adv, delta))


class ReplayWinnersBuffer:
    """Persistent JSONL replay buffer of highest-reward verified passing completions."""

    def __init__(self, path: Path, *, max_per_task: int = 4) -> None:
        self.path = path
        self.max_per_task = max(1, max_per_task)
        self.by_task: dict[str, list[dict[str, Any]]] = {}
        self._seen_hashes: set[str] = set()
        if path.exists():
            self._load()

    def _load(self) -> None:
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict) or not rec.get("task_id") or not rec.get("completion"):
                continue
            h = str(rec.get("code_hash") or hashlib.sha256(str(rec["completion"]).encode("utf-8")).hexdigest()[:16])
            if h in self._seen_hashes:
                continue
            self._seen_hashes.add(h)
            rec["code_hash"] = h
            self.by_task.setdefault(str(rec["task_id"]), []).append(rec)
        for tid in list(self.by_task):
            self.by_task[tid].sort(key=lambda r: float(r.get("reward", 0.0)), reverse=True)
            self.by_task[tid] = self.by_task[tid][: self.max_per_task]

    def add(self, task: KernelSkillTask, prompt: str, completion: str, res: ZellerVerifyResult, *, turn: int) -> bool:
        if not res.passed or res.reward < 0.65:
            return False
        code_norm = extract_code_block(completion, lang=task.lang).strip()
        h = hashlib.sha256(code_norm.encode("utf-8")).hexdigest()[:16]
        if h in self._seen_hashes:
            return False
        rec = {
            "task_id": task.task_id,
            "skill": task.skill,
            "lang": task.lang,
            "turn": int(turn),
            "reward": float(res.reward),
            "grade": res.osu_grade,
            "speedup": float(res.speedup_vs_ref),
            "code_hash": h,
            "prompt": prompt,
            "completion": completion,
        }
        bucket = self.by_task.setdefault(task.task_id, [])
        bucket.append(rec)
        bucket.sort(key=lambda r: float(r.get("reward", 0.0)), reverse=True)
        kept = bucket[: self.max_per_task]
        self.by_task[task.task_id] = kept
        if any(x["code_hash"] == h for x in kept):
            self._seen_hashes.add(h)
            return True
        return False

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        for tid in sorted(self.by_task):
            for rec in self.by_task[tid]:
                lines.append(json.dumps(rec, ensure_ascii=False))
        tmp = self.path.with_suffix(".jsonl.tmp")
        tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        os.replace(tmp, self.path)

    def sample_for_task(self, task_id: str, limit: int = 1) -> list[dict[str, Any]]:
        return list(self.by_task.get(task_id, [])[:limit])

    def sample_for_skills(self, skills: Sequence[str], limit: int = 2) -> list[dict[str, Any]]:
        allowed = set(skills)
        pool = [rec for recs in self.by_task.values() for rec in recs if rec.get("skill") in allowed]
        pool.sort(key=lambda r: float(r.get("reward", 0.0)), reverse=True)
        return pool[:limit]


# ---------------------------------------------------------------------------
# Zero-Python Zeller Subprocess Managers (`--serve`, `--rlvr-logp-in`, `--rlvr-train`)
# ---------------------------------------------------------------------------


def _http_get_json(url: str, timeout_s: float = 5.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post_json(url: str, payload: dict[str, Any], timeout_s: float = 300.0) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


class ZellerServerProc:
    """Context manager for `zeller --serve`, guaranteeing clean HBM release on exit."""

    def __init__(
        self,
        *,
        zeller_bin: str,
        ckpt_dir: Path,
        host: str,
        port: int,
        batch: int,
        max_seq: int,
        weight_fp8: bool,
        kv_fp8: bool,
        log_path: Path,
        startup_timeout_s: float = 180.0,
    ) -> None:
        self.zeller_bin = zeller_bin
        self.ckpt_dir = ckpt_dir
        self.host = host
        self.port = port
        self.batch = batch
        self.max_seq = max_seq
        self.weight_fp8 = weight_fp8
        self.kv_fp8 = kv_fp8
        self.log_path = log_path
        self.startup_timeout_s = startup_timeout_s
        self.proc: subprocess.Popen[str] | None = None
        self._log_fh: Any = None

    @property
    def api_base(self) -> str:
        return f"http://{self.host}:{self.port}"

    def __enter__(self) -> ZellerServerProc:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_fh = self.log_path.open("w", encoding="utf-8")
        cmd = [
            self.zeller_bin,
            "--inkling2-dir",
            str(self.ckpt_dir),
            "--serve",
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--batch",
            str(self.batch),
            "--max-seq",
            str(self.max_seq),
            "--weight-fp8",
            "1" if self.weight_fp8 else "0",
            "--kv-fp8",
            "1" if self.kv_fp8 else "0",
        ]
        self.proc = subprocess.Popen(
            cmd, stdout=self._log_fh, stderr=subprocess.STDOUT, text=True
        )
        deadline = time.monotonic() + self.startup_timeout_s
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-1000:]
                raise RuntimeError(
                    f"zeller --serve exited early (rc={self.proc.returncode}):\n{tail}"
                )
            try:
                _http_get_json(f"{self.api_base}/health", timeout_s=2.0)
                return self
            except Exception:
                time.sleep(1.0)
        self.__exit__(None, None, None)
        raise TimeoutError(f"zeller --serve failed to become healthy within {self.startup_timeout_s}s")

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.send_signal(signal.SIGTERM)
                self.proc.wait(timeout=15)
            except Exception:
                try:
                    self.proc.kill()
                    self.proc.wait(timeout=5)
                except Exception:
                    pass
        self.proc = None
        if self._log_fh is not None:
            self._log_fh.close()
            self._log_fh = None


def sample_raw_completions(
    api_base: str,
    prompt: str,
    *,
    n: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    seed: int,
    stop: Sequence[str] | None = None,
) -> list[tuple[str, str]]:
    """Sample `n` completions and return `(raw_text, finish_reason)` tuples."""
    payload: dict[str, Any] = {
        "model": "osai-kernel",
        "prompt": prompt,
        "n": int(n),
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "top_k": int(top_k),
        "seed": int(seed),
    }
    if stop:
        payload["stop"] = list(stop)
    cur_prompt = prompt
    cur_max_tokens = int(max_tokens)
    for attempt in range(4):
        payload["prompt"] = cur_prompt
        payload["max_tokens"] = cur_max_tokens
        try:
            resp = _http_post_json(api_base.rstrip("/") + "/v1/completions", payload)
            choices = resp.get("choices", [])
            return [(str(c.get("text", "")), str(c.get("finish_reason", "length"))) for c in choices]
        except urllib.error.HTTPError as exc:
            err_body = ""
            with contextlib.suppress(Exception):
                err_body = exc.read().decode("utf-8", errors="replace")[:300]
            if exc.code != 400 or attempt == 3:
                print(f"[Warn] /v1/completions HTTP {exc.code} (attempt {attempt + 1}/4): {err_body}", flush=True)
                if exc.code == 400:
                    return []
                raise
            # Shrink max_tokens first, then trim prompt middle if prompt exceeds serve_max_seq
            if cur_max_tokens > 384:
                cur_max_tokens = max(256, cur_max_tokens // 2)
            elif len(cur_prompt) > 1200:
                keep = int(len(cur_prompt) * 0.65)
                head_len = keep // 2
                tail_len = keep - head_len
                cur_prompt = cur_prompt[:head_len] + "\n... [truncated] ...\n" + cur_prompt[-tail_len:]
            else:
                cur_max_tokens = max(128, cur_max_tokens // 2)
    return []


def _format_training_completion(
    raw_text: str,
    finish_reason: str,
    *,
    prefilled_fence: bool,
) -> str:
    """Preserve exact continuation tokens after the prompt, restoring closing fence on stop."""
    text = raw_text or ""
    if prefilled_fence:
        if finish_reason == "stop":
            return text.rstrip() + "\n```"
        end_idx = text.find("```")
        if end_idx >= 0:
            return text[: end_idx + 3]
    return text


def run_zeller_logp(
    *,
    zeller_bin: str,
    ckpt_dir: Path,
    zrlv_in: Path,
    logp_out: Path,
    batch: int,
    cce_chunk: int = 1024,
) -> dict[str, Any]:
    cmd = [
        zeller_bin,
        "--inkling2-dir",
        str(ckpt_dir),
        "--rlvr-logp-in",
        str(zrlv_in),
        "--rlvr-logp-out",
        str(logp_out),
        "--batch",
        str(batch),
        "--cce-chunk",
        str(cce_chunk),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"zeller --rlvr-logp-in failed (rc={proc.returncode}):\n{proc.stderr[-1000:]}\n{proc.stdout[-500:]}"
        )
    for line in reversed(proc.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                pass
    return {"raw_stdout": proc.stdout[-500:]}


def _optim_state_compatible(
    ckpt_dir: Path,
    *,
    batch: int,
    grad_accum: int,
    seq_len: int,
    precision: str,
    optimizer: str,
) -> bool:
    st_path = ckpt_dir / "trainer_state.json"
    opt_path = ckpt_dir / "optim.safetensors"
    if not st_path.exists() or not opt_path.exists():
        return False
    try:
        st = json.loads(st_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return (
        bool(st.get("has_optim", False))
        and st.get("batch") == batch
        and st.get("grad_accum") == grad_accum
        and st.get("seq") == seq_len
        and st.get("precision") == precision
        and st.get("optimizer") == optimizer
    )


def run_zeller_rlvr_train(
    *,
    zeller_bin: str,
    ckpt_dir: Path,
    resume_dir: Path | None,
    zrlv_path: Path,
    save_ckpt_dir: Path,
    log_jsonl: Path,
    batch: int,
    grad_accum: int,
    epochs: int,
    kl_beta: float,
    clip_low: float,
    clip_high: float,
    lr: float,
    lr_graft: float,
    muon_lr: float,
    wd: float,
    grad_clip: float,
    precision: str,
    optimizer: str,
    save_optim: bool,
    cce_chunk: int = 1024,
) -> list[dict[str, Any]]:
    cmd = [
        zeller_bin,
        "--inkling2-dir",
        str(ckpt_dir),
        "--rlvr-train",
        str(zrlv_path),
        "--rlvr-epochs",
        str(epochs),
        "--kl-beta",
        str(kl_beta),
        "--clip-low",
        str(clip_low),
        "--clip-high",
        str(clip_high),
        "--batch",
        str(batch),
        "--grad-accum",
        str(grad_accum),
        "--lr",
        str(lr),
        "--lr-graft",
        str(lr_graft),
        "--muon-lr",
        str(muon_lr),
        "--wd",
        str(wd),
        "--grad-clip",
        str(grad_clip),
        "--precision",
        precision,
        "--optimizer",
        optimizer,
        "--save-acts",
        "full",
        "--cuda-graph",
        "0",
        "--cce-chunk",
        str(cce_chunk),
        "--save-optim",
        "1" if save_optim else "0",
        "--save-ckpt-dir",
        str(save_ckpt_dir),
        "--log-jsonl",
        str(log_jsonl),
    ]
    if resume_dir is not None:
        cmd.extend(["--resume-dir", str(resume_dir)])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"zeller --rlvr-train failed (rc={proc.returncode}):\n{proc.stderr[-1200:]}\n{proc.stdout[-800:]}"
        )
    events: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line.startswith('{"event":"rlvr_step"'):
            with contextlib.suppress(json.JSONDecodeError):
                events.append(json.loads(line))
    return events


def _atomic_swap_dir(src_new: Path, dst_cur: Path) -> None:
    """Replace `dst_cur` with `src_new` cleanly on POSIX/Windows."""
    backup = dst_cur.with_name(dst_cur.name + ".old_tmp")
    if backup.exists():
        shutil.rmtree(backup)
    if dst_cur.exists():
        os.replace(dst_cur, backup)
    os.replace(src_new, dst_cur)
    if backup.exists():
        shutil.rmtree(backup, ignore_errors=True)


def _copy_checkpoint_dir(src: Path, dst: Path) -> None:
    tmp = dst.with_name(dst.name + ".copy_tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(src, tmp)
    _atomic_swap_dir(tmp, dst)


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _encode_trajectories(
    bridge: ZellerTokenizerBridge,
    raw_items: Sequence[tuple[str, str, float, str, str, int, float, bool, bool]],
    *,
    append_eos_on_pass: bool = True,
) -> list[PackedTrajectory]:
    if not raw_items:
        return []
    prompts = [it[0] for it in raw_items]
    comps = [it[1] for it in raw_items]
    p_toks = bridge.encode_batch(prompts)
    c_toks = bridge.encode_batch(comps)
    out: list[PackedTrajectory] = []
    for it, p_ids, c_ids in zip(raw_items, p_toks, c_toks, strict=True):
        _p, _c, adv, tid, sk, turn, rew, passed, is_anchor = it
        c_list = list(c_ids)
        if (
            append_eos_on_pass
            and (passed or is_anchor)
            and bridge.eos_id is not None
            and (not c_list or c_list[-1] != bridge.eos_id)
        ):
            c_list.append(bridge.eos_id)
        out.append(
            PackedTrajectory(
                prompt_ids=p_ids,
                comp_ids=c_list,
                advantage=adv,
                task_id=tid,
                skill=sk,
                turn=turn,
                reward=rew,
                passed=passed,
                is_anchor=is_anchor,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Verification Pool (Parallel Zig + Serialized GPU CUDA Lock)
# ---------------------------------------------------------------------------


def verify_candidates_batch(
    items: Sequence[tuple[KernelSkillTask, str]],
    *,
    hw: GPUHardwareProfile,
    arch: str = "auto",
    nvcc_bin: str = "auto",
    zig_bin: str = "auto",
    zig_workers: int = 4,
) -> list[ZellerVerifyResult]:
    """Verify Zig candidates in parallel and serialize CUDA timing behind one GPU lock."""
    results: list[ZellerVerifyResult | None] = [None] * len(items)
    cuda_lock = threading.Lock()

    def _run_one(idx: int, task: KernelSkillTask, cand_text: str) -> tuple[int, ZellerVerifyResult]:
        if task.lang == "cuda":
            with cuda_lock:
                res = verify_candidate(
                    task, cand_text, arch=arch, nvcc_bin=nvcc_bin, zig_bin=zig_bin, hw=hw
                )
        else:
            res = verify_candidate(
                task, cand_text, arch=arch, nvcc_bin=nvcc_bin, zig_bin=zig_bin, hw=hw
            )
        return idx, res

    n_workers = max(1, min(zig_workers, len(items)))
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(_run_one, i, t, c) for i, (t, c) in enumerate(items)]
        for fut in as_completed(futs):
            idx, res = fut.result()
            results[idx] = res
    return [r for r in results if r is not None]


# ---------------------------------------------------------------------------
# Stage 0 Masked-SFT Primer + Evaluation Helper
# ---------------------------------------------------------------------------


def run_sft_warmup(
    args: argparse.Namespace,
    *,
    cur_ckpt: Path,
    bridge: ZellerTokenizerBridge,
    skills: Sequence[str],
    out_dir: Path,
    metrics_path: Path,
) -> bool:
    warmup_jsonl = Path(args.sft_warmup_jsonl)
    target_seqs = args.sft_warmup_steps * args.train_batch * args.grad_accum
    pairs = load_verified_synth_pairs(warmup_jsonl, max_pairs=target_seqs, skills=skills)
    if not pairs:
        print(f"[SFT Warmup] No eligible records found in {warmup_jsonl}; skipping.", flush=True)
        return False

    print(
        f"[SFT Warmup] Packing {len(pairs)} firewall-clean synth pairs "
        f"(steps~={math.ceil(len(pairs) / (args.train_batch * args.grad_accum))}) -> ZRLV",
        flush=True,
    )
    raw_items = [
        (p, c, 1.0, "synth_sft", sk, 1, 1.0, True, True)
        for (p, c, sk) in pairs
    ]
    trajs = _encode_trajectories(bridge, raw_items, append_eos_on_pass=True)
    sft_step_seqs = args.train_batch * max(args.grad_accum, 1)
    zrlv_bytes, meta = pack_zrlv_bytes(
        trajs, seq_len=args.seq_len, normalize_by_active=True, step_seqs=sft_step_seqs
    )
    zrlv_path = out_dir / "zrlv" / "stage0_sft_warmup.zrlv"
    write_zrlv_atomic(zrlv_path, zrlv_bytes)

    next_ckpt = out_dir / "ckpt_next"
    train_log = out_dir / "logs" / "stage0_sft_train.jsonl"
    train_log.parent.mkdir(parents=True, exist_ok=True)
    events = run_zeller_rlvr_train(
        zeller_bin=args.zeller_bin,
        ckpt_dir=cur_ckpt,
        resume_dir=None,
        zrlv_path=zrlv_path,
        save_ckpt_dir=next_ckpt,
        log_jsonl=train_log,
        batch=args.train_batch,
        grad_accum=args.grad_accum,
        epochs=1,
        kl_beta=0.0,
        clip_low=args.clip_low,
        clip_high=args.clip_high,
        lr=args.sft_lr,
        lr_graft=args.sft_lr_graft,
        muon_lr=args.sft_muon_lr,
        wd=args.wd,
        grad_clip=args.grad_clip,
        precision=args.precision,
        optimizer=args.optimizer,
        save_optim=True,
        cce_chunk=args.cce_chunk,
    )
    _atomic_swap_dir(next_ckpt, cur_ckpt)
    mean_nll = (
        sum(float(e.get("mean_active_nll", 0.0)) for e in events) / len(events)
        if events
        else 0.0
    )
    _append_jsonl(
        metrics_path,
        {
            "event": "stage0_sft_warmup",
            "n_seqs": meta.n_seqs,
            "active_tokens": meta.total_active_tokens,
            "n_steps": len(events),
            "mean_active_nll": round(mean_nll, 5),
        },
    )
    print(
        f"[SFT Warmup] Done: n_seqs={meta.n_seqs} active={meta.total_active_tokens} "
        f"steps={len(events)} mean_nll={mean_nll:.4f}",
        flush=True,
    )
    return True


def run_val_eval(
    args: argparse.Namespace,
    *,
    ckpt_dir: Path,
    skills: Sequence[str],
    out_dir: Path,
    tag: str,
) -> dict[str, Any]:
    skill_filter = skills[0] if len(skills) == 1 else None
    eval_json = out_dir / "evals" / f"val_{tag}.json"
    eval_log = out_dir / "logs" / f"serve_eval_{tag}.log"
    with ZellerServerProc(
        zeller_bin=args.zeller_bin,
        ckpt_dir=ckpt_dir,
        host="127.0.0.1",
        port=args.port,
        batch=args.serve_batch,
        max_seq=args.serve_max_seq,
        weight_fp8=True,
        kv_fp8=True,
        log_path=eval_log,
        startup_timeout_s=args.serve_timeout,
    ) as srv:
        report = evaluate_suite(
            api_base=srv.api_base,
            skill=skill_filter,
            split="val",
            k=args.eval_k,
            turns=args.eval_turns,
            max_tokens=args.max_new_tokens,
            temperature=args.eval_temp,
            top_p=args.top_p,
            top_k=args.top_k,
            seed=args.seed,
            use_think=args.use_think,
            arch=args.arch,
            nvcc_bin=args.nvcc,
            zig_bin=args.zig,
            json_out=str(eval_json),
            tag=tag,
        )
    overall = report.get("overall", {})
    return {
        "val_compile_rate": float(overall.get("compile_rate", 0.0)),
        "val_pass_at_1": float(overall.get("pass_at_1", 0.0)),
        "val_pass_at_k": float(overall.get("pass_at_k", 0.0)),
        "val_osu_pp": float(overall.get("weighted_osu_pp", 0.0)),
    }


# ---------------------------------------------------------------------------
# Main Online GRPO / DAPO + Multi-Turn Self-Debug Loop
# ---------------------------------------------------------------------------


def _parse_skills(spec: str) -> list[str]:
    out = [s.strip() for s in spec.split(",") if s.strip()]
    if not out:
        raise ValueError("Empty --skills list")
    for s in out:
        if s not in VALID_SKILLS:
            raise ValueError(f"Unknown skill {s!r}; expected subset of {VALID_SKILLS}")
    return out


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Zero-PyTorch Online GRPO/DAPO + Multi-Turn Self-Debug RLVR for Zeller"
    )
    p.add_argument("--zeller-bin", default=None, help="Path to compiled CUDA Zeller binary")
    p.add_argument("--init-ckpt", default=None, help="Initial Inkling-2 checkpoint directory")
    p.add_argument("--ref-ckpt", default=None, help="Frozen reference checkpoint (defaults to --init-ckpt)")
    p.add_argument("--tokenizer", default=None, help="Path to tokenizer.json (defaults to <init-ckpt>/tokenizer.json)")
    p.add_argument("--out-dir", default=None, help="Output run directory (checkpoints, logs, replay buffer)")
    p.add_argument("--skills", default="cuda_bw_fusion,zig_systems,cuda_tensor_decode")
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--group-size", type=int, default=8, help="Turn-1 completions per task (G)")
    p.add_argument("--turn2-repairs", type=int, default=2, help="Turn-2 self-debug repairs per task")
    p.add_argument("--comeback-bonus", type=float, default=1.25, help="Advantage multiplier for T1 fail -> T2 pass")
    p.add_argument("--neg-adv-scale", type=float, default=0.5, help="Damping factor on negative advantages")
    p.add_argument("--max-abs-adv", type=float, default=2.0)
    p.add_argument("--kl-beta", type=float, default=0.01)
    p.add_argument("--clip-low", type=float, default=0.20)
    p.add_argument("--clip-high", type=float, default=0.28)
    p.add_argument("--rlvr-epochs", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=1536, help="Packed training sequence length (ZRLV)")
    p.add_argument("--train-batch", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--cce-chunk", type=int, default=1024)
    p.add_argument("--precision", default="fp8", choices=("fp8", "bf16"))
    p.add_argument("--optimizer", default="normuon", choices=("normuon", "adamw"))
    p.add_argument("--lr", type=float, default=2e-6)
    p.add_argument("--lr-graft", type=float, default=1e-5)
    p.add_argument("--muon-lr", type=float, default=2e-5)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    # Optional Stage 0 Masked-SFT Primer
    p.add_argument("--sft-warmup-jsonl", default=None)
    p.add_argument("--sft-warmup-steps", type=int, default=0)
    p.add_argument("--sft-lr", type=float, default=1e-5)
    p.add_argument("--sft-lr-graft", type=float, default=5e-5)
    p.add_argument("--sft-muon-lr", type=float, default=1e-4)
    # Degenerate group recovery (Replay + Anchor)
    p.add_argument("--anchor-jsonl", default=None, help="Optional verified synth JSONL for degenerate-group anchors")
    p.add_argument("--anchor-weight", type=float, default=0.5)
    p.add_argument("--replay-max-per-task", type=int, default=4)
    p.add_argument("--min-active-trajs", type=int, default=4)
    # Serve & Eval
    p.add_argument("--port", type=int, default=18088)
    p.add_argument("--serve-batch", type=int, default=8)
    p.add_argument("--serve-max-seq", type=int, default=2048)
    p.add_argument("--serve-timeout", type=float, default=180.0)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--use-think", action="store_true")
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--eval-k", type=int, default=4)
    p.add_argument("--eval-turns", type=int, default=2)
    p.add_argument("--eval-temp", type=float, default=0.6)
    p.add_argument("--zig-workers", type=int, default=4)
    p.add_argument("--arch", default="auto")
    p.add_argument("--nvcc", default="auto")
    p.add_argument("--zig", default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--self-test", action="store_true", help="Run pure-CPU unit test of ZRLV packing and Dr.GRPO math")
    return p


def run_self_test() -> int:
    """Pure-CPU smoke test for ZRLV v1 round-trip, causal shift, firewall, and Dr.GRPO math."""
    import tempfile

    trajs = [
        PackedTrajectory(
            prompt_ids=[10, 11, 12],
            comp_ids=[20, 21, 22],
            advantage=0.5,
            task_id="t1",
            skill="cuda_bw_fusion",
            reward=1.2,
            passed=True,
        ),
        PackedTrajectory(
            prompt_ids=[30, 31],
            comp_ids=[40, 41],
            advantage=-0.25,
            task_id="t2",
            skill="zig_systems",
            reward=0.1,
            passed=False,
        ),
    ]
    raw, meta = pack_zrlv_bytes(trajs, seq_len=8, normalize_by_active=True)
    assert meta.n_seqs == 2 and meta.seq_len == 8 and meta.total_active_tokens == 5
    assert len(raw) == 64 + 3 * 16 * 4

    with tempfile.TemporaryDirectory() as td:
        zp = Path(td) / "batch.zrlv"
        write_zrlv_atomic(zp, raw)
        m2, in_ids, tgt_ids, weights, ol, rl = read_zrlv_file(zp)
        assert m2 == meta and ol is None and rl is None
        # Seq 0: prompt=[10,11,12] (P=3), comp=[20,21,22] (C=3) -> predict at indices 2,3,4
        assert in_ids[:8] == [10, 11, 12, 20, 21, 22, 0, 0]
        assert tgt_ids[:8] == [MASKED_TARGET_ID, MASKED_TARGET_ID, 20, 21, 22, MASKED_TARGET_ID, MASKED_TARGET_ID, MASKED_TARGET_ID]
        assert abs(weights[2] - 0.1) < 1e-6 and weights[1] == 0.0 and weights[5] == 0.0
        # Seq 1: prompt=[30,31] (P=2), comp=[40,41] (C=2) -> predict at indices 1,2
        assert tgt_ids[8:16] == [MASKED_TARGET_ID, 40, 41, MASKED_TARGET_ID, MASKED_TARGET_ID, MASKED_TARGET_ID, MASKED_TARGET_ID, MASKED_TARGET_ID]
        assert abs(weights[9] - (-0.05)) < 1e-6 and weights[8] == 0.0

        # Patch old_logp & ref_logp
        lp_old_p = Path(td) / "old.f32"
        lp_ref_p = Path(td) / "ref.f32"
        lp_old_p.write_bytes(_le_f32_bytes([-1.0 - 0.1 * i for i in range(16)]))
        lp_ref_p.write_bytes(_le_f32_bytes([-0.8 - 0.1 * i for i in range(16)]))
        m3 = patch_zrlv_logps(zp, old_logp_path=lp_old_p, ref_logp_path=lp_ref_p)
        assert m3.flags == (ZRLV_FLAG_OLD_LOGP | ZRLV_FLAG_REF_LOGP)
        _m, _in, _tg, _w, got_old, got_ref = read_zrlv_file(zp)
        assert got_old is not None and got_ref is not None
        assert got_old[0] == 0.0 and abs(got_old[2] - (-1.2)) < 1e-6
        assert got_ref[0] == 0.0 and abs(got_ref[2] - (-1.0)) < 1e-6

    # Dr.GRPO advantages & degenerate group rejection
    assert compute_drgrpo_advantages([0.0, 0.0, 0.0, 0.0]) is None
    advs = compute_drgrpo_advantages([0.0, 0.0, 1.0, 1.0], neg_adv_scale=0.5)
    assert advs is not None and [round(x, 4) for x in advs] == [-0.25, -0.25, 0.5, 0.5]
    # Comeback bonus
    t2_adv = compute_turn2_advantage(0.0, 1.0, prev_passed=False, new_passed=True, comeback_bonus=1.25)
    assert abs(t2_adv - 1.25) < 1e-6
    t2_reg = compute_turn2_advantage(0.8, 0.2, prev_passed=True, new_passed=False, neg_adv_scale=0.5)
    assert abs(t2_reg - (-0.3)) < 1e-6

    # Firewall blocks val/sealed task tokens
    subs, words = build_eval_firewall_tokens()
    assert _record_hits_firewall("implement osai_rmsnorm_bwd_ex", "", subs, words)
    assert _record_hits_firewall("pub fn analyzeRoofline()", "", subs, words)
    assert not _record_hits_firewall("implement osai_rmsnorm_fwd_fast", "", subs, words)

    print("SELF_TEST_OK: ZRLV v1 round-trip, causal shift, logp patch, Dr.GRPO math, comeback bonus, and firewall passed.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()

    if not args.zeller_bin or not args.init_ckpt or not args.out_dir:
        parser.error("--zeller-bin, --init-ckpt, and --out-dir are required (or pass --self-test)")

    skills = _parse_skills(args.skills)
    init_ckpt = Path(args.init_ckpt)
    ref_ckpt = Path(args.ref_ckpt) if args.ref_ckpt else init_ckpt
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = Path(args.tokenizer) if args.tokenizer else (init_ckpt / "tokenizer.json")
    cur_ckpt = out_dir / "cur_ckpt"
    best_ckpt = out_dir / "best_ckpt"
    metrics_path = out_dir / "metrics.jsonl"
    replay = ReplayWinnersBuffer(out_dir / "replay_winners.jsonl", max_per_task=args.replay_max_per_task)
    bridge = ZellerTokenizerBridge(args.zeller_bin, tok_path)
    hw = detect_hardware_profile()

    if not cur_ckpt.exists():
        print(f"[Init] Seeding cur_ckpt from {init_ckpt} -> {cur_ckpt}", flush=True)
        _copy_checkpoint_dir(init_ckpt, cur_ckpt)

    train_tasks: list[KernelSkillTask] = []
    for sk in skills:
        train_tasks.extend(list_tasks(skill=sk, split="train"))
    if not train_tasks:
        raise ValueError(f"No train tasks found for skills={skills}")

    anchor_pairs: list[tuple[str, str, str]] = []
    if args.anchor_jsonl:
        anchor_pairs = load_verified_synth_pairs(Path(args.anchor_jsonl), skills=skills)
        print(f"[Anchor] Loaded {len(anchor_pairs)} firewall-clean verified synth anchors.", flush=True)

    print(
        f"OSAI-Kernel-2 Zero-PyTorch Zeller GRPO/DAPO | skills={skills} | train_tasks={len(train_tasks)} "
        f"| iters={args.iters} G={args.group_size} T2={args.turn2_repairs} | kl={args.kl_beta} "
        f"clip=[{args.clip_low},{args.clip_high}] | {hw.prompt_header()}",
        flush=True,
    )

    # Optional Stage 0 Masked-SFT Primer
    if args.sft_warmup_jsonl and args.sft_warmup_steps > 0:
        run_sft_warmup(
            args,
            cur_ckpt=cur_ckpt,
            bridge=bridge,
            skills=skills,
            out_dir=out_dir,
            metrics_path=metrics_path,
        )

    best_score: tuple[float, float, float, float] = (-1.0, -1.0, -1.0, -1.0)
    if args.eval_every > 0:
        ev0 = run_val_eval(args, ckpt_dir=cur_ckpt, skills=skills, out_dir=out_dir, tag="iter_0000")
        best_score = (ev0["val_osu_pp"], ev0["val_pass_at_k"], ev0["val_pass_at_1"], ev0["val_compile_rate"])
        _copy_checkpoint_dir(cur_ckpt, best_ckpt)
        _append_jsonl(metrics_path, {"event": "eval", "iter": 0, **ev0, "is_best": True})

    stop_strs = None if args.use_think else ["```"]
    anchor_cursor = 0

    for it in range(1, args.iters + 1):
        t_iter0 = time.monotonic()
        serve_log = out_dir / "logs" / f"serve_rollout_{it:04d}.log"

        # 1-3. Start zeller --serve, sample Turn-1 + Turn-2 self-debug repairs, verify live, stop server
        turn1_raw_items: list[tuple[KernelSkillTask, str, str, str]] = []  # (task, prompt, train_comp, verify_comp)
        turn2_tasks_meta: list[tuple[KernelSkillTask, str, str, ZellerVerifyResult]] = []

        with ZellerServerProc(
            zeller_bin=args.zeller_bin,
            ckpt_dir=cur_ckpt,
            host="127.0.0.1",
            port=args.port,
            batch=args.serve_batch,
            max_seq=args.serve_max_seq,
            weight_fp8=True,
            kv_fp8=True,
            log_path=serve_log,
            startup_timeout_s=args.serve_timeout,
        ) as srv:
            # Sample Turn-1 completions
            for ti, task in enumerate(train_tasks):
                prompt1 = build_turn1_prompt(task, hw, use_think=args.use_think)
                choices = sample_raw_completions(
                    srv.api_base,
                    prompt1,
                    n=args.group_size,
                    max_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    seed=args.seed + it * 10007 + ti * 131,
                    stop=stop_strs,
                )
                for raw_text, fin in choices:
                    t_comp = _format_training_completion(raw_text, fin, prefilled_fence=not args.use_think)
                    v_comp = _normalize_completion(raw_text, task, prefilled_fence=not args.use_think)
                    turn1_raw_items.append((task, prompt1, t_comp, v_comp))

            # Verify Turn-1 candidates in parallel (Zig) / serialized GPU lock (CUDA)
            t1_results = verify_candidates_batch(
                [(x[0], x[3]) for x in turn1_raw_items],
                hw=hw,
                arch=args.arch,
                nvcc_bin=args.nvcc,
                zig_bin=args.zig,
                zig_workers=args.zig_workers,
            )

            # Group Turn-1 results by task & schedule Turn-2 repairs
            by_task_t1: dict[str, list[tuple[str, str, ZellerVerifyResult]]] = {}
            for (task, prompt1, t_comp, v_comp), res in zip(turn1_raw_items, t1_results, strict=True):
                by_task_t1.setdefault(task.task_id, []).append((prompt1, t_comp, res))
                replay.add(task, prompt1, t_comp, res, turn=1)
                # Keep failed or suboptimal attempts as candidates for Turn-2 repair
                _ = v_comp

            turn2_raw_items: list[tuple[KernelSkillTask, str, str, str, ZellerVerifyResult]] = []
            if args.turn2_repairs > 0:
                for ti, task in enumerate(train_tasks):
                    group = by_task_t1.get(task.task_id, [])
                    failed = [g for g in group if not g[2].passed]
                    if not failed:
                        continue
                    # Prioritize highest-reward failed attempts (closest to passing!)
                    failed.sort(key=lambda g: (g[2].compile_ok, g[2].reward), reverse=True)
                    picks = [failed[j % len(failed)] for j in range(args.turn2_repairs)]
                    for j, (_p1, prev_t_comp, prev_res) in enumerate(picks):
                        prev_code = extract_code_block(
                            _normalize_completion(prev_t_comp, task, prefilled_fence=not args.use_think),
                            lang=task.lang,
                        )
                        prompt2 = build_turn2_prompt(task, hw, prev_code, prev_res)
                        choices2 = sample_raw_completions(
                            srv.api_base,
                            prompt2,
                            n=1,
                            max_tokens=args.max_new_tokens,
                            temperature=max(0.25, args.temperature * 0.75),
                            top_p=args.top_p,
                            top_k=args.top_k,
                            seed=args.seed + it * 10007 + ti * 131 + 500 + j,
                            stop=stop_strs,
                        )
                        if choices2:
                            raw2, fin2 = choices2[0]
                            t_comp2 = _format_training_completion(raw2, fin2, prefilled_fence=True)
                            v_comp2 = _normalize_completion(raw2, task, prefilled_fence=True)
                            turn2_raw_items.append((task, prompt2, t_comp2, v_comp2, prev_res))
                            turn2_tasks_meta.append((task, prompt2, t_comp2, prev_res))

            t2_results: list[ZellerVerifyResult] = []
            if turn2_raw_items:
                t2_results = verify_candidates_batch(
                    [(x[0], x[3]) for x in turn2_raw_items],
                    hw=hw,
                    arch=args.arch,
                    nvcc_bin=args.nvcc,
                    zig_bin=args.zig,
                    zig_workers=args.zig_workers,
                )
        # Server is now completely stopped -> 100% H200 HBM free for training!

        # 5. Compute Dr.GRPO advantages + Turn-2 comeback bonuses + replay/anchor recovery
        raw_pack_items: list[tuple[str, str, float, str, str, int, float, bool, bool]] = []
        n_degen_groups = 0
        for task in train_tasks:
            group = by_task_t1.get(task.task_id, [])
            rewards = [g[2].reward for g in group]
            advs = compute_drgrpo_advantages(
                rewards, neg_adv_scale=args.neg_adv_scale, max_abs_adv=args.max_abs_adv
            )
            if advs is None:
                n_degen_groups += 1
                # Recover signal from replay buffer winners for this task if all failed
                if group and not any(g[2].passed for g in group):
                    for wr in replay.sample_for_task(task.task_id, limit=1):
                        raw_pack_items.append(
                            (
                                str(wr["prompt"]),
                                str(wr["completion"]),
                                float(args.anchor_weight),
                                task.task_id,
                                task.skill,
                                int(wr.get("turn", 1)),
                                float(wr.get("reward", 1.0)),
                                True,
                                True,
                            )
                        )
                continue
            for (p1, t_comp, res), adv in zip(group, advs, strict=True):
                if abs(adv) < 1e-6:
                    continue
                raw_pack_items.append(
                    (p1, t_comp, adv, task.task_id, task.skill, 1, res.reward, res.passed, False)
                )

        n_t2_comebacks = 0
        for (task, prompt2, t_comp2, prev_res), res2 in zip(turn2_tasks_meta, t2_results, strict=True):
            replay.add(task, prompt2, t_comp2, res2, turn=2)
            if (not prev_res.passed) and res2.passed:
                n_t2_comebacks += 1
            adv2 = compute_turn2_advantage(
                prev_res.reward,
                res2.reward,
                prev_passed=prev_res.passed,
                new_passed=res2.passed,
                comeback_bonus=args.comeback_bonus,
                neg_adv_scale=args.neg_adv_scale,
                max_abs_adv=args.max_abs_adv,
            )
            if abs(adv2) >= 1e-4:
                raw_pack_items.append(
                    (prompt2, t_comp2, adv2, task.task_id, task.skill, 2, res2.reward, res2.passed, False)
                )

        # Inject replay winners or verified synth anchors if batch is sparse/degenerate
        if len(raw_pack_items) < args.min_active_trajs:
            for wr in replay.sample_for_skills(skills, limit=args.min_active_trajs - len(raw_pack_items)):
                raw_pack_items.append(
                    (
                        str(wr["prompt"]),
                        str(wr["completion"]),
                        float(args.anchor_weight),
                        str(wr["task_id"]),
                        str(wr["skill"]),
                        int(wr.get("turn", 1)),
                        float(wr.get("reward", 1.0)),
                        True,
                        True,
                    )
                )
        if len(raw_pack_items) < args.min_active_trajs and anchor_pairs:
            need = args.min_active_trajs - len(raw_pack_items)
            for _ in range(need):
                p_s, c_s, sk_s = anchor_pairs[anchor_cursor % len(anchor_pairs)]
                anchor_cursor += 1
                raw_pack_items.append(
                    (p_s, c_s, float(args.anchor_weight), "synth_anchor", sk_s, 1, 1.0, True, True)
                )

        replay.save()

        # Rollout summary metrics
        t1_comp_rate = sum(1 for r in t1_results if r.compile_ok) / max(len(t1_results), 1)
        t1_pass_rate = sum(1 for r in t1_results if r.passed) / max(len(t1_results), 1)
        t1_mean_rew = sum(r.reward for r in t1_results) / max(len(t1_results), 1)

        if not raw_pack_items:
            print(f"[Iter {it:03d}] All groups degenerate & no replay/anchor available; skipping update.", flush=True)
            _append_jsonl(
                metrics_path,
                {
                    "event": "iter",
                    "iter": it,
                    "skipped": True,
                    "train_compile_rate": round(t1_comp_rate, 4),
                    "train_pass_rate": round(t1_pass_rate, 4),
                    "train_mean_reward": round(t1_mean_rew, 4),
                    "degen_groups": n_degen_groups,
                },
            )
            continue

        # 6. Pack ZRLV, extract old_logp & ref_logp via zero-Python zeller --rlvr-logp-in, and train!
        trajs = _encode_trajectories(bridge, raw_pack_items, append_eos_on_pass=True)
        zrlv_bytes, meta = pack_zrlv_bytes(trajs, seq_len=args.seq_len, normalize_by_active=True)
        zrlv_path = out_dir / "zrlv" / f"iter_{it:04d}.zrlv"
        write_zrlv_atomic(zrlv_path, zrlv_bytes)

        old_lp_path = out_dir / "zrlv" / f"iter_{it:04d}.old.f32"
        ref_lp_path = out_dir / "zrlv" / f"iter_{it:04d}.ref.f32"
        run_zeller_logp(
            zeller_bin=args.zeller_bin,
            ckpt_dir=cur_ckpt,
            zrlv_in=zrlv_path,
            logp_out=old_lp_path,
            batch=max(args.train_batch, 4),
            cce_chunk=args.cce_chunk,
        )
        eff_ref_lp: Path | None = None
        if args.kl_beta > 0.0:
            run_zeller_logp(
                zeller_bin=args.zeller_bin,
                ckpt_dir=ref_ckpt,
                zrlv_in=zrlv_path,
                logp_out=ref_lp_path,
                batch=max(args.train_batch, 4),
                cce_chunk=args.cce_chunk,
            )
            eff_ref_lp = ref_lp_path
        patch_zrlv_logps(zrlv_path, old_logp_path=old_lp_path, ref_logp_path=eff_ref_lp)
        old_lp_path.unlink(missing_ok=True)
        ref_lp_path.unlink(missing_ok=True)

        use_resume = _optim_state_compatible(
            cur_ckpt,
            batch=args.train_batch,
            grad_accum=args.grad_accum,
            seq_len=args.seq_len,
            precision=args.precision,
            optimizer=args.optimizer,
        )
        next_ckpt = out_dir / "ckpt_next"
        train_log = out_dir / "logs" / f"train_iter_{it:04d}.jsonl"
        events = run_zeller_rlvr_train(
            zeller_bin=args.zeller_bin,
            ckpt_dir=cur_ckpt,
            resume_dir=cur_ckpt if use_resume else None,
            zrlv_path=zrlv_path,
            save_ckpt_dir=next_ckpt,
            log_jsonl=train_log,
            batch=args.train_batch,
            grad_accum=args.grad_accum,
            epochs=args.rlvr_epochs,
            kl_beta=args.kl_beta,
            clip_low=args.clip_low,
            clip_high=args.clip_high,
            lr=args.lr,
            lr_graft=args.lr_graft,
            muon_lr=args.muon_lr,
            wd=args.wd,
            grad_clip=args.grad_clip,
            precision=args.precision,
            optimizer=args.optimizer,
            save_optim=True,
            cce_chunk=args.cce_chunk,
        )
        _atomic_swap_dir(next_ckpt, cur_ckpt)

        pg_loss = sum(float(e.get("pg_loss", 0.0)) for e in events) / max(len(events), 1)
        mean_kl = sum(float(e.get("mean_kl", 0.0)) for e in events) / max(len(events), 1)
        clip_frac = sum(float(e.get("clip_frac", 0.0)) for e in events) / max(len(events), 1)
        grad_norm = sum(float(e.get("grad_norm", 0.0)) for e in events) / max(len(events), 1)

        rec: dict[str, Any] = {
            "event": "iter",
            "iter": it,
            "n_seqs": meta.n_seqs,
            "active_tokens": meta.total_active_tokens,
            "train_compile_rate": round(t1_comp_rate, 4),
            "train_pass_rate": round(t1_pass_rate, 4),
            "train_mean_reward": round(t1_mean_rew, 4),
            "degen_groups": n_degen_groups,
            "turn2_comebacks": n_t2_comebacks,
            "pg_loss": round(pg_loss, 6),
            "mean_kl": round(mean_kl, 6),
            "clip_frac": round(clip_frac, 4),
            "grad_norm": round(grad_norm, 4),
            "resumed_optim": use_resume,
            "wall_s": round(time.monotonic() - t_iter0, 1),
        }

        # 7. Periodic val eval & best checkpoint promotion
        if args.eval_every > 0 and ((it % args.eval_every == 0) or it == args.iters):
            ev = run_val_eval(args, ckpt_dir=cur_ckpt, skills=skills, out_dir=out_dir, tag=f"iter_{it:04d}")
            score = (ev["val_osu_pp"], ev["val_pass_at_k"], ev["val_pass_at_1"], ev["val_compile_rate"])
            is_best = score > best_score
            if is_best:
                best_score = score
                _copy_checkpoint_dir(cur_ckpt, best_ckpt)
            rec.update(ev)
            rec["is_best"] = is_best

        _append_jsonl(metrics_path, rec)
        print(
            f"[Iter {it:03d}/{args.iters}] comp={100*t1_comp_rate:5.1f}% pass={100*t1_pass_rate:5.1f}% "
            f"rew={t1_mean_rew:.3f} t2_cb={n_t2_comebacks} seqs={meta.n_seqs} "
            f"pg={pg_loss:.4f} kl={mean_kl:.4f} clip={100*clip_frac:4.1f}% gn={grad_norm:.2f} "
            f"wall={rec['wall_s']:.1f}s"
            + (f" | VAL pp={rec['val_osu_pp']:.2f} p@k={100*rec['val_pass_at_k']:.1f}% best={rec['is_best']}" if "val_osu_pp" in rec else ""),
            flush=True,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
