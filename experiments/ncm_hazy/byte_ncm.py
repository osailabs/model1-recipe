"""Teacher-Taught Byte-Level Multiscale Next-Concept Modeling (Byte-NCM).

Compounds three synergistic mechanisms:
  1. **Raw UTF-8 Byte Vocabulary (`V = 260`):**
     Eliminates the `67M`-param / `40%`-FLOP 64K-BPE vocabulary wall (`0.26M` byte tables!),
     eliminates BPE character/digit/LaTeX glitches, and aligns with smooth `~1.3 bits/byte` entropy.
  2. **Teacher-Taught Byte RVQ Tokenizer (`ByteMultiscaleRVQTokenizer`):**
     Uses a frozen pretrained 64K-BPE Model 1 (`SeedV0Model`) as a semantic teacher during Stage 1:
       - Contextual semantic distillation aligning BOTH byte encoder states and quantized RVQ
         reconstructions to Teacher contextual hidden states (solving raw-byte cold-start!).
       - Teacher per-byte surprisal weighting focusing codebook capacity on high-information math
         digits, LaTeX commands, and variable names instead of boilerplate.
       - Teacher semantic boundary supervision (`is_tok_start`) anchoring word/symbol boundaries.
  3. **Deep Recurrent Clean-Patch Byte-NCM (`RecurrentBlockByteNCM`):**
     Compresses past clean bytes into lossless 4-byte patches (`64` patches / `256` bytes = `1x`
     BPE-equivalent KV cache!), runs a deep recurrent core (`R = 2..8`) over multiscale concept
     scales `(1, 2, 4, 8, 16, 32, 64)` + final patch scale `64`, and expands in 1 parallel local
     byte pass to emit **`256` exact UTF-8 bytes in `8` parallel trunk passes** (`~30x` fewer
     decode passes than Byte-AR, `~8x` fewer than BPE-AR!), optimizing exact tokenizer-free `BPB`.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.ncm_hazy.ncm_model import (
    TrunkKVCache,
    _ncm_scale_positions,
    _RecurrentNCMBlock,
    build_clean_ncm_mask_and_pos,
)
from experiments.ncm_hazy.rvq_tokenizer import _BiDirBlock, _FSQScaleCodebook, _ScaleCodebook
from experiments.seed_v0_cpt.tokenizer import Model1Tokenizer64K

BYTE_VOCAB_SIZE = 260
BYTE_EOD_ID = 256
BYTE_PAD_ID = 257
BYTE_BOS_ID = 258
BYTE_MASK_ID = 259


def decode_byte_ids(ids: list[int] | np.ndarray | torch.Tensor) -> str:
    """Decode raw byte IDs (`0..255`, skipping specials `>= 256`) back to UTF-8 text."""
    if isinstance(ids, torch.Tensor):
        seq = ids.detach().cpu().tolist()
    elif isinstance(ids, np.ndarray):
        seq = ids.tolist()
    else:
        seq = list(ids)
    raw = bytes(int(b) for b in seq if 0 <= int(b) < 256)
    return raw.decode("utf-8", errors="replace")


def encode_text_to_bytes(text: str, *, add_eod: bool = False) -> list[int]:
    out = list(text.encode("utf-8"))
    if add_eod:
        out.append(BYTE_EOD_ID)
    return out


class BpeToByteAligner:
    """Deterministic bit-exact expander from 64K BPE token sequences to aligned UTF-8 byte blocks.

    For each BPE row `bpe_ids[i]`, emits exact UTF-8 bytes plus per-byte alignment maps back to
    the parent BPE token index, semantic start boundary (`is_tok_start`), and parent byte length.
    """

    def __init__(self, tokenizer: Model1Tokenizer64K) -> None:
        self.eod_id = int(tokenizer.eod_id)
        self.pad_id = int(tokenizer.pad_id)
        self._byte_pieces: list[list[int]] = []
        for tid, raw in enumerate(tokenizer._pieces):
            if tid == self.eod_id:
                self._byte_pieces.append([BYTE_EOD_ID])
            elif tid == self.pad_id:
                self._byte_pieces.append([])
            elif raw:
                self._byte_pieces.append(list(raw))
            else:
                self._byte_pieces.append([])

    def align_batch(
        self,
        bpe_ids: np.ndarray | torch.Tensor,
        *,
        total_bytes: int,
    ) -> dict[str, np.ndarray]:
        """Expand `[B, T_bpe]` -> aligned `[B, total_bytes]` byte IDs, parent indices, starts, & lengths."""
        arr = bpe_ids.detach().cpu().numpy() if isinstance(bpe_ids, torch.Tensor) else np.asarray(bpe_ids)
        b_sz, t_bpe = arr.shape
        out_bytes = np.full((b_sz, total_bytes), BYTE_PAD_ID, dtype=np.int64)
        out_parent = np.zeros((b_sz, total_bytes), dtype=np.int64)
        out_start = np.zeros((b_sz, total_bytes), dtype=np.float32)
        out_len = np.ones((b_sz, total_bytes), dtype=np.float32)
        out_valid = np.zeros((b_sz, total_bytes), dtype=np.bool_)

        pieces = self._byte_pieces
        n_pieces = len(pieces)
        for i in range(b_sz):
            pos = 0
            row = arr[i]
            for t in range(t_bpe):
                tid = int(row[t])
                if tid < 0 or tid >= n_pieces:
                    continue
                bs = pieces[tid]
                blen = len(bs)
                if blen == 0:
                    continue
                take = min(blen, total_bytes - pos)
                out_bytes[i, pos : pos + take] = bs[:take]
                out_parent[i, pos : pos + take] = t
                out_start[i, pos] = 1.0
                out_len[i, pos : pos + take] = float(blen)
                out_valid[i, pos : pos + take] = True
                pos += take
                if pos >= total_bytes:
                    break
        return {
            "byte_ids": out_bytes,
            "parent_tok_idx": out_parent,
            "is_tok_start": out_start,
            "tok_byte_len": out_len,
            "valid_mask": out_valid,
        }


class FrozenBpeTeacher:
    """Frozen pretrained 64K-BPE `SeedV0Model` providing semantic latents & surprisal per byte."""

    def __init__(
        self,
        ckpt_dir: str | Path,
        *,
        device: torch.device,
        n_loops: int = 2,
    ) -> None:
        from experiments.seed_v0_cpt.model import SeedV0Model

        model, meta = SeedV0Model.load_safetensors_dir(ckpt_dir, device=device, load_engrams=True)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self.model = model
        self.meta = meta
        self.device = device
        self.n_loops = int(n_loops)
        self.d_teacher = int(model.d_model)

    @torch.no_grad()
    def extract_byte_supervision(
        self,
        bpe_ids: torch.Tensor,
        parent_tok_idx: torch.Tensor,
        tok_byte_len: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run 1 frozen teacher pass on `bpe_ids [B, T_bpe]` -> `(teacher_h_byte [B, L_b, D_t], surprisal_w [B, L_b])`."""
        b_sz, t_bpe = bpe_ids.shape
        use_bf16 = self.device.type == "cuda"
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            h_vocab, h_full = self.model.run_trunk(bpe_ids, n_loops=self.n_loops)
            w_lm = self.model._lm_head_weight()

            # Compute exact per-token next-token NLL chunkwise without materializing [B, T, 65536]
            tok_nll = torch.zeros((b_sz, t_bpe), device=self.device, dtype=torch.float32)
            if t_bpe > 1:
                hv_flat = h_vocab[:, :-1, :].reshape(-1, h_vocab.size(-1))
                tgt_flat = bpe_ids[:, 1:].reshape(-1)
                n_tot = hv_flat.size(0)
                chunk = 1024
                nll_chunks: list[torch.Tensor] = []
                w_dt = w_lm.to(hv_flat.dtype)
                for off in range(0, n_tot, chunk):
                    lg = F.linear(hv_flat[off : off + chunk], w_dt).float()
                    nll_chunks.append(F.cross_entropy(lg, tgt_flat[off : off + chunk], reduction="none"))
                nll_next = torch.cat(nll_chunks, dim=0).view(b_sz, t_bpe - 1)
                tok_nll[:, 1:] = nll_next
                tok_nll[:, 0] = nll_next.mean(dim=1)

        # Gather exact contextual Teacher semantic vectors + per-byte surprisal weights!
        p_idx = parent_tok_idx.clamp(0, t_bpe - 1)
        h_gather = torch.gather(
            h_full,
            dim=1,
            index=p_idx.unsqueeze(-1).expand(-1, -1, h_full.size(-1)),
        )
        nll_gather = torch.gather(tok_nll, dim=1, index=p_idx)
        surprisal_per_byte = nll_gather / tok_byte_len.clamp_min(1.0)
        mean_s = surprisal_per_byte.mean().clamp_min(1e-3)
        surprisal_w = (0.5 + 0.5 * (surprisal_per_byte / mean_s)).clamp(0.5, 3.0)
        return h_gather.detach(), surprisal_w.detach()


# ---------------------------------------------------------------------------
# Stage 1: Teacher-Taught Byte Multiscale RVQ Tokenizer
# ---------------------------------------------------------------------------


@dataclass
class ByteMultiscaleRVQConfig:
    vocab_size: int = BYTE_VOCAB_SIZE
    block_len: int = 256  # 256 raw UTF-8 bytes (~64 BPE tokens!)
    d_model: int = 512
    n_heads: int = 8
    d_ff: int = 1024
    n_enc_layers: int = 4
    n_dec_layers: int = 4
    enc_loops: int = 2
    dec_loops: int = 2
    scales: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)
    quant_mode: str = "fsq"  # "fsq" (collapse-free 8^4=4096 hypercube!) | "ema"
    fsq_levels: tuple[int, ...] = (8, 8, 8, 8)
    codebook_size: int = 4096
    code_dim: int = 64
    ema_decay: float = 0.99
    dead_code_threshold: float = 1.0
    commit_weight: float = 0.25
    nested_dropout_prob: float = 0.25
    # Teacher-Taught distillation settings (0 disables for raw-byte control arm!)
    d_teacher: int = 512
    w_teacher_sem: float = 1.0
    w_teacher_boundary: float = 0.25
    use_teacher_surprisal_weight: bool = True

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ByteMultiscaleRVQConfig:
        d = dict(raw)
        if "scales" in d:
            d["scales"] = tuple(int(x) for x in d["scales"])
        if "fsq_levels" in d:
            d["fsq_levels"] = tuple(int(x) for x in d["fsq_levels"])
        valid = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in valid})


class _MultiScaleByteConvStem(nn.Module):
    """Multi-scale character n-gram depthwise conv stem (`k = 3, 5, 7`) giving raw bytes local syntax."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.c3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model, bias=False)
        self.c5 = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=d_model, bias=False)
        self.c7 = nn.Conv1d(d_model, d_model, kernel_size=7, padding=3, groups=d_model, bias=False)
        self.fuse = nn.Linear(3 * d_model, d_model, bias=False)
        self.norm = nn.RMSNorm(d_model, eps=1e-6)
        self.alpha = nn.Parameter(torch.full((1,), 0.2, dtype=torch.float32))
        nn.init.normal_(self.fuse.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)
        cat = torch.cat((self.c3(xt), self.c5(xt), self.c7(xt)), dim=1).transpose(1, 2)
        return x + self.alpha.to(x.dtype) * self.norm(self.fuse(F.silu(cat)))


class ByteMultiscaleRVQTokenizer(nn.Module):
    """Stage-1 Teacher-Taught Byte-Level Multiscale Residual VQ Tokenizer (`V = 260`, `L = 256` bytes)."""

    def __init__(self, cfg: ByteMultiscaleRVQConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.byte_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.byte_emb.weight, std=0.02)
        self.byte_stem = _MultiScaleByteConvStem(cfg.d_model)

        self.enc_layers = nn.ModuleList(
            [_BiDirBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.n_enc_layers * cfg.enc_loops) for _ in range(cfg.n_enc_layers)]
        )
        self.enc_step_emb = nn.Parameter(torch.randn(max(1, cfg.enc_loops), 1, 1, cfg.d_model) * 0.01)

        if cfg.quant_mode == "fsq":
            self.codebooks = nn.ModuleList(
                [_FSQScaleCodebook(cfg.d_model, levels=cfg.fsq_levels) for _ in cfg.scales]
            )
            cfg.codebook_size = int(self.codebooks[0].codebook_size)
        else:
            self.codebooks = nn.ModuleList(
                [
                    _ScaleCodebook(
                        cfg.d_model,
                        cfg.codebook_size,
                        cfg.code_dim,
                        ema_decay=cfg.ema_decay,
                        dead_code_threshold=cfg.dead_code_threshold,
                    )
                    for _ in cfg.scales
                ]
            )

        self.dec_layers = nn.ModuleList(
            [_BiDirBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.n_dec_layers * cfg.dec_loops) for _ in range(cfg.n_dec_layers)]
        )
        self.dec_step_emb = nn.Parameter(torch.randn(max(1, cfg.dec_loops), 1, 1, cfg.d_model) * 0.01)
        self.dec_norm = nn.RMSNorm(cfg.d_model, eps=1e-6)
        self.byte_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        nn.init.normal_(self.byte_head.weight, std=0.02)

        # Training-only Teacher-Taught distillation heads (0 FLOPs at Stage-2/inference!)
        self.teacher_sem_proj = nn.Linear(cfg.d_model, cfg.d_teacher, bias=False)
        self.teacher_quant_proj = nn.Linear(cfg.d_model, cfg.d_teacher, bias=False)
        self.boundary_head = nn.Linear(cfg.d_model, 1, bias=True)
        nn.init.normal_(self.teacher_sem_proj.weight, std=0.02)
        nn.init.normal_(self.teacher_quant_proj.weight, std=0.02)
        nn.init.normal_(self.boundary_head.weight, std=0.02)
        nn.init.constant_(self.boundary_head.bias, -1.0)

        d_head = cfg.d_model // cfg.n_heads
        inv_f = 1.0 / (10000.0 ** (torch.arange(0, d_head, 2, dtype=torch.float32) / d_head))
        t_pos = torch.arange(max(256, cfg.block_len), dtype=torch.float32)
        ang = torch.outer(t_pos, inv_f)
        self.register_buffer("_rope_cos", torch.cos(ang).contiguous(), persistent=False)
        self.register_buffer("_rope_sin", torch.sin(ang).contiguous(), persistent=False)

    @property
    def n_scales(self) -> int:
        return len(self.cfg.scales)

    def _encode_dense(self, x_bytes: torch.Tensor) -> torch.Tensor:
        t_len = x_bytes.shape[1]
        cos, sin = self._rope_cos[:t_len], self._rope_sin[:t_len]
        h = self.byte_stem(self.byte_emb(x_bytes))
        for r in range(self.cfg.enc_loops):
            h = h + self.enc_step_emb[r].to(h.dtype)
            for ly in self.enc_layers:
                h = ly(h, cos, sin)
        return h

    def _decode_from_h(self, h_hat: torch.Tensor) -> torch.Tensor:
        t_len = h_hat.shape[1]
        cos, sin = self._rope_cos[:t_len], self._rope_sin[:t_len]
        h = h_hat
        for r in range(self.cfg.dec_loops):
            h = h + self.dec_step_emb[r].to(h.dtype)
            for ly in self.dec_layers:
                h = ly(h, cos, sin)
        return self.dec_norm(h)

    @torch.no_grad()
    def encode_to_codes(self, x_bytes: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Encode `[B, L_bytes]` -> `(codes_list [K x (B, l_s)], prefix_feats [K x (B, L_bytes, D)])`."""
        h = self._encode_dense(x_bytes)
        res = h
        h_acc = torch.zeros_like(h)
        codes_list: list[torch.Tensor] = []
        prefix_feats: list[torch.Tensor] = []
        for cb, s_len in zip(self.codebooks, self.cfg.scales, strict=True):
            assert isinstance(cb, (_ScaleCodebook, _FSQScaleCodebook))
            prefix_feats.append(h_acc.clone())
            delta_up, codes, _, _ = cb.quantize_residual(res, s_len, update_ema=False)
            codes_list.append(codes)
            h_acc = h_acc + delta_up
            res = res - delta_up
        return codes_list, prefix_feats

    @torch.no_grad()
    def decode_codes_to_logits(
        self,
        codes_list: list[torch.Tensor],
        *,
        max_scales: int | None = None,
    ) -> torch.Tensor:
        n_use = self.n_scales if max_scales is None else max(1, min(self.n_scales, int(max_scales)))
        h_acc: torch.Tensor | None = None
        for s_i in range(n_use):
            cb = self.codebooks[s_i]
            assert isinstance(cb, (_ScaleCodebook, _FSQScaleCodebook))
            delta = cb.lookup_and_upsample(codes_list[s_i], self.cfg.block_len)
            h_acc = delta if h_acc is None else (h_acc + delta)
        assert h_acc is not None
        h_dec = self._decode_from_h(h_acc)
        return F.linear(h_dec, self.byte_head.weight.to(h_dec.dtype))

    def forward(
        self,
        x_bytes: torch.Tensor,
        *,
        teacher_h: torch.Tensor | None = None,
        teacher_surprisal_w: torch.Tensor | None = None,
        is_tok_start: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        max_scales: int | None = None,
        apply_nested_dropout: bool = True,
        update_ema: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Stage-1 forward with optional Teacher semantic distillation, boundary loss, & surprisal weighting."""
        h_enc = self._encode_dense(x_bytes)
        res = h_enc
        h_acc = torch.zeros_like(h_enc)
        commit_sum = h_enc.new_zeros((), dtype=torch.float32)

        n_use = self.n_scales if max_scales is None else max(1, min(self.n_scales, int(max_scales)))
        if (
            self.training
            and apply_nested_dropout
            and self.cfg.nested_dropout_prob > 0.0
            and max_scales is None
            and torch.rand((), device=x_bytes.device).item() < self.cfg.nested_dropout_prob
        ):
            n_use = int(torch.randint(1, self.n_scales + 1, (), device=x_bytes.device).item())

        for s_i in range(n_use):
            cb = self.codebooks[s_i]
            assert isinstance(cb, (_ScaleCodebook, _FSQScaleCodebook))
            delta_up, _, c_loss, _ = cb.quantize_residual(res, self.cfg.scales[s_i], update_ema=update_ema)
            h_acc = h_acc + delta_up
            res = res - delta_up
            commit_sum = commit_sum + c_loss

        commit_mean = commit_sum / float(n_use)
        h_dec = self._decode_from_h(h_acc)
        # Tiny 260-way exact byte head (instant, zero chunked-CE memory overhead!)
        logits = F.linear(h_dec, self.byte_head.weight.to(h_dec.dtype)).float()
        ce_per_byte = F.cross_entropy(
            logits.reshape(-1, self.cfg.vocab_size),
            x_bytes.reshape(-1),
            ignore_index=BYTE_PAD_ID,
            reduction="none",
        ).view_as(x_bytes)

        val_f = (x_bytes != BYTE_PAD_ID).float() if valid_mask is None else valid_mask.float()
        unweighted_ce = (ce_per_byte * val_f).sum() / val_f.sum().clamp_min(1.0)
        if teacher_surprisal_w is not None and self.cfg.use_teacher_surprisal_weight:
            w_eff = teacher_surprisal_w.float() * val_f
            recon_loss = (ce_per_byte * w_eff).sum() / w_eff.sum().clamp_min(1.0)
        else:
            recon_loss = unweighted_ce

        # Teacher semantic latent distillation (aligns BOTH dense encoder AND quantized RVQ pyramid!)
        t_sem_loss = h_enc.new_zeros((), dtype=torch.float32)
        t_cos = h_enc.new_zeros((), dtype=torch.float32)
        if teacher_h is not None and self.cfg.w_teacher_sem > 0.0:
            th_n = F.rms_norm(teacher_h.detach().float(), (teacher_h.size(-1),))
            pe_n = F.rms_norm(self.teacher_sem_proj(h_enc).float(), (teacher_h.size(-1),))
            pq_n = F.rms_norm(self.teacher_quant_proj(h_acc).float(), (teacher_h.size(-1),))
            l_enc_t = F.smooth_l1_loss(pe_n, th_n) + (1.0 - F.cosine_similarity(pe_n, th_n, dim=-1)).mean()
            l_qnt_t = F.smooth_l1_loss(pq_n, th_n) + (1.0 - F.cosine_similarity(pq_n, th_n, dim=-1)).mean()
            t_sem_loss = 0.5 * (l_enc_t + l_qnt_t)
            t_cos = F.cosine_similarity(pq_n, th_n, dim=-1).mean().detach()

        # Teacher semantic word/subword boundary supervision
        bnd_loss = h_enc.new_zeros((), dtype=torch.float32)
        if is_tok_start is not None and self.cfg.w_teacher_boundary > 0.0:
            b_logits = self.boundary_head(h_enc).squeeze(-1).float()
            pos_w = b_logits.new_tensor(3.0)  # ~1 in 4 bytes is a semantic BPE boundary
            b_per = F.binary_cross_entropy_with_logits(
                b_logits, is_tok_start.float(), pos_weight=pos_w, reduction="none"
            )
            bnd_loss = (b_per * val_f).sum() / val_f.sum().clamp_min(1.0)

        total = (
            recon_loss
            + float(self.cfg.commit_weight) * commit_mean
            + float(self.cfg.w_teacher_sem) * t_sem_loss
            + float(self.cfg.w_teacher_boundary) * bnd_loss
        )
        return total, {
            "recon_ce": unweighted_ce.detach(),
            "weighted_ce": recon_loss.detach(),
            "commit": commit_mean.detach(),
            "teacher_sem": t_sem_loss.detach(),
            "teacher_cos": t_cos,
            "boundary": bnd_loss.detach(),
        }

    def codebook_utilization(self) -> list[float]:
        out: list[float] = []
        for cb in self.codebooks:
            if isinstance(cb, _FSQScaleCodebook):
                out.append(cb.utilization_pct())
            else:
                assert isinstance(cb, _ScaleCodebook)
                alive = float((cb.ema_count >= self.cfg.dead_code_threshold).float().mean().item()) * 100.0
                out.append(round(alive, 1))
        return out

    def reset_utilization_(self) -> None:
        for cb in self.codebooks:
            if isinstance(cb, _FSQScaleCodebook):
                cb.reset_seen_()

    def save_safetensors_dir(self, out_dir: str | Path, *, extra: dict[str, Any] | None = None) -> Path:
        from safetensors.torch import save_file  # type: ignore[import-not-found]

        dst = Path(out_dir)
        dst.mkdir(parents=True, exist_ok=True)
        sd = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        save_file(sd, str(dst / "byte_rvq.safetensors"))
        meta: dict[str, Any] = {"cfg": asdict(self.cfg)}
        if extra:
            meta["extra"] = extra
        (dst / "byte_rvq_config.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return dst

    @classmethod
    def load_safetensors_dir(
        cls, ckpt_dir: str | Path, *, device: torch.device | str = "cpu"
    ) -> tuple[ByteMultiscaleRVQTokenizer, dict[str, Any]]:
        from safetensors.torch import load_file  # type: ignore[import-not-found]

        root = Path(ckpt_dir)
        meta: dict[str, Any] = json.loads((root / "byte_rvq_config.json").read_text(encoding="utf-8"))
        cfg = ByteMultiscaleRVQConfig.from_dict(meta["cfg"])
        model = cls(cfg)
        sd = load_file(str(root / "byte_rvq.safetensors"), device="cpu")
        model.load_state_dict(sd, strict=True)
        return model.to(device), meta


# ---------------------------------------------------------------------------
# Stage 2: Deep Recurrent Clean-Patch Byte-NCM Generator
# ---------------------------------------------------------------------------


@dataclass
class RecurrentBlockByteNCMConfig:
    vocab_size: int = BYTE_VOCAB_SIZE
    block_bytes: int = 256
    patch_size: int = 4  # 256 bytes -> 64 lossless clean patches (= 1x BPE context length!)
    scales: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)
    codebook_size: int = 4096
    d_model: int = 512
    d_local: int = 256
    n_local_dec_layers: int = 2
    n_heads: int = 8
    n_kv_heads: int = 4
    d_ff: int = 1024
    n_preamble: int = 1
    n_core: int = 4
    n_coda: int = 1
    n_loops: int = 6
    max_loop_adapters: int = 8
    loop_extrap_decay: float = 0.85
    mlp_mode: str = "quat_gp"
    use_diff_attn: bool = True
    use_cross_loop_attn: bool = True
    use_huginn_prelude: bool = True
    coarse_balance_weight: float = 0.15

    @property
    def patches_per_block(self) -> int:
        assert self.block_bytes % self.patch_size == 0
        return self.block_bytes // self.patch_size

    @property
    def n_concept_scales(self) -> int:
        return len(self.scales)

    @property
    def slots_per_block(self) -> int:
        """Trunk slots per 256-byte block: `sum(scales) + patches_per_block` (e.g. `127 + 64 = 191`)."""
        return sum(self.scales) + self.patches_per_block

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> RecurrentBlockByteNCMConfig:
        d = dict(raw)
        if "scales" in d:
            d["scales"] = tuple(int(x) for x in d["scales"])
        valid = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in valid})


class _CausalBytePatchEncoder(nn.Module):
    """Lossless causal 4-byte patch encoder mapping `[B, N_p * 4]` raw bytes -> `[B, N_p, d_model]`.

    Uses a strictly causal depthwise conv (padding on left only!) before 4-byte non-overlapping
    patch packing, guaranteeing ZERO future byte leakage across patch boundaries!
    """

    def __init__(self, vocab_size: int, d_local: int, d_model: int, patch_size: int = 4) -> None:
        super().__init__()
        self.patch_size = int(patch_size)
        self.d_local = int(d_local)
        self.byte_emb = nn.Embedding(vocab_size, d_local)
        self.causal_conv = nn.Conv1d(d_local, d_local, kernel_size=patch_size, groups=d_local, bias=False)
        self.pack_proj = nn.Linear(patch_size * d_local, d_model, bias=False)
        self.out_norm = nn.RMSNorm(d_model, eps=1e-6)
        nn.init.normal_(self.byte_emb.weight, std=0.02)
        nn.init.normal_(self.pack_proj.weight, std=0.02)

    def forward(self, raw_bytes: torch.Tensor) -> torch.Tensor:
        b_sz, t_b = raw_bytes.shape
        rem = t_b % self.patch_size
        if rem != 0:
            pad_n = self.patch_size - rem
            pad_t = torch.full((b_sz, pad_n), BYTE_PAD_ID, device=raw_bytes.device, dtype=raw_bytes.dtype)
            raw_bytes = torch.cat((raw_bytes, pad_t), dim=1)
            t_b = raw_bytes.shape[1]
        h = self.byte_emb(raw_bytes)  # [B, T_b, d_local]
        # Strictly causal left padding (`kernel_size - 1` on left, `0` on right!)
        ht = F.pad(h.transpose(1, 2), (self.patch_size - 1, 0))
        h = h + F.silu(self.causal_conv(ht)).transpose(1, 2)
        n_p = t_b // self.patch_size
        packed = h.reshape(b_sz, n_p, self.patch_size * self.d_local)
        return self.out_norm(self.pack_proj(packed))


class _LocalParallelByteExpander(nn.Module):
    """Lightweight parallel decoder expanding `[B, 64, d_model]` + `[B, 256, d_model]` -> `[B, 256, 260]`."""

    def __init__(
        self,
        d_model: int,
        d_local: int,
        patch_size: int,
        block_bytes: int,
        vocab_size: int,
        n_layers: int = 2,
    ) -> None:
        super().__init__()
        self.patch_size = int(patch_size)
        self.d_local = int(d_local)
        self.expand_patch = nn.Linear(d_model, patch_size * d_local, bias=False)
        self.concept_proj = nn.Linear(d_model, d_local, bias=False)
        self.sub_pos_emb = nn.Embedding(block_bytes, d_local)
        self.layers = nn.ModuleList(
            [_BiDirBlock(d_local, max(2, d_local // 64), d_local * 2, n_layers) for _ in range(n_layers)]
        )
        self.final_norm = nn.RMSNorm(d_local, eps=1e-6)
        self.byte_head = nn.Linear(d_local, vocab_size, bias=False)
        nn.init.normal_(self.expand_patch.weight, std=0.02)
        nn.init.normal_(self.concept_proj.weight, std=0.02)
        nn.init.normal_(self.sub_pos_emb.weight, std=0.02)
        nn.init.normal_(self.byte_head.weight, std=0.02)

        d_h = d_local // max(2, d_local // 64)
        inv_f = 1.0 / (10000.0 ** (torch.arange(0, d_h, 2, dtype=torch.float32) / d_h))
        ang = torch.outer(torch.arange(block_bytes, dtype=torch.float32), inv_f)
        self.register_buffer("_rope_cos", torch.cos(ang).contiguous(), persistent=False)
        self.register_buffer("_rope_sin", torch.sin(ang).contiguous(), persistent=False)
        self.register_buffer("_pos_idx", torch.arange(block_bytes, dtype=torch.long), persistent=False)

    def forward(self, h_patches: torch.Tensor, full_concept_feat: torch.Tensor) -> torch.Tensor:
        """Return exact byte logits `[B, 256, 260]` in 1 parallel pass."""
        b_sz, n_p, _ = h_patches.shape
        l_b = n_p * self.patch_size
        h_exp = self.expand_patch(h_patches).reshape(b_sz, l_b, self.d_local)
        h_con = self.concept_proj(full_concept_feat.to(h_exp.dtype))
        h = h_exp + h_con + self.sub_pos_emb(self._pos_idx[:l_b]).to(h_exp.dtype)
        cos, sin = self._rope_cos[:l_b], self._rope_sin[:l_b]
        for ly in self.layers:
            h = ly(h, cos, sin)
        return F.linear(self.final_norm(h), self.byte_head.weight.to(h.dtype))


class RecurrentBlockByteNCM(nn.Module):
    """Deep Recurrent Clean-Patch Byte-NCM: generates `256` UTF-8 bytes in `8` parallel trunk passes!"""

    def __init__(self, cfg: RecurrentBlockByteNCMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        n_eff = cfg.n_preamble + cfg.n_loops * cfg.n_core + cfg.n_coda
        self.n_total_scales = cfg.n_concept_scales + 1  # 7 concept scales + 1 final 64-patch byte scale

        self.clean_patch_enc = _CausalBytePatchEncoder(
            cfg.vocab_size, cfg.d_local, cfg.d_model, patch_size=cfg.patch_size
        )

        self.in_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.scale_emb = nn.Embedding(self.n_total_scales, cfg.d_model)
        self.slot_emb = nn.Embedding(cfg.slots_per_block, cfg.d_model)
        self.bos_concept = nn.Parameter(torch.randn(1, 1, cfg.d_model) * 0.02)
        nn.init.normal_(self.in_proj.weight, std=0.02)
        nn.init.normal_(self.scale_emb.weight, std=0.02)
        nn.init.normal_(self.slot_emb.weight, std=0.02)

        self.preamble = nn.ModuleList(
            [
                _RecurrentNCMBlock(
                    cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ff, n_eff,
                    mlp_mode=cfg.mlp_mode, use_diff_attn=cfg.use_diff_attn, use_cross_loop_attn=False,
                )
                for _ in range(cfg.n_preamble)
            ]
        )
        self.core = nn.ModuleList(
            [
                _RecurrentNCMBlock(
                    cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ff, n_eff,
                    mlp_mode=cfg.mlp_mode, use_diff_attn=cfg.use_diff_attn,
                    use_cross_loop_attn=cfg.use_cross_loop_attn,
                )
                for _ in range(cfg.n_core)
            ]
        )
        self.coda = nn.ModuleList(
            [
                _RecurrentNCMBlock(
                    cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ff, n_eff,
                    mlp_mode=cfg.mlp_mode, use_diff_attn=cfg.use_diff_attn, use_cross_loop_attn=False,
                )
                for _ in range(cfg.n_coda)
            ]
        )

        n_ad = max(cfg.max_loop_adapters, cfg.n_loops)
        self.loop_step_emb = nn.Parameter(torch.randn(n_ad, 1, 1, cfg.d_model) * 0.01)
        self.loop_attn_scales = nn.Parameter(torch.ones(n_ad, cfg.n_core, dtype=torch.float32))
        self.loop_ffn_scales = nn.Parameter(torch.ones(n_ad, cfg.n_core, dtype=torch.float32))
        if cfg.use_huginn_prelude:
            self.prelude_norm = nn.RMSNorm(cfg.d_model, eps=1e-6)
            self.prelude_alpha = nn.Parameter(torch.zeros((n_ad,), dtype=torch.float32))

        self.final_norm = nn.RMSNorm(cfg.d_model, eps=1e-6)
        self.scale_heads = nn.ModuleList(
            [nn.Linear(cfg.d_model, cfg.codebook_size, bias=False) for _ in cfg.scales]
        )
        for sh in self.scale_heads:
            nn.init.normal_(sh.weight, std=0.02)

        self.byte_expander = _LocalParallelByteExpander(
            cfg.d_model, cfg.d_local, cfg.patch_size, cfg.block_bytes, cfg.vocab_size, cfg.n_local_dec_layers
        )

        full_scales = (*cfg.scales, cfg.patches_per_block)
        scale_ids: list[int] = []
        offsets: list[int] = []
        cur_off = 0
        for s_i, s_len in enumerate(full_scales):
            offsets.append(cur_off)
            scale_ids.extend([s_i] * int(s_len))
            cur_off += int(s_len)
        self._scale_offsets = tuple(offsets)
        self.register_buffer("_slot_scale_ids", torch.tensor(scale_ids, dtype=torch.long), persistent=False)
        self.register_buffer("_slot_local_ids", torch.arange(cfg.slots_per_block, dtype=torch.long), persistent=False)
        d_head = cfg.d_model // cfg.n_heads
        inv_f = 1.0 / (10000.0 ** (torch.arange(0, d_head, 2, dtype=torch.float32) / d_head))
        self.register_buffer("_rope_inv_f", inv_f, persistent=False)

    def _rope_from_pos(self, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ang = torch.outer(pos.float(), self._rope_inv_f.to(pos.device))
        return torch.cos(ang).contiguous(), torch.sin(ang).contiguous()

    def build_scale_input(self, s_i: int, prefix_feat: torch.Tensor | None, batch_size: int) -> torch.Tensor:
        full_scales = (*self.cfg.scales, self.cfg.patches_per_block)
        s_len = int(full_scales[s_i])
        dev = self.in_proj.weight.device
        dt = self.in_proj.weight.dtype if prefix_feat is None else prefix_feat.dtype
        if s_i == 0:
            chunk = self.bos_concept.to(device=dev, dtype=dt).expand(batch_size, s_len, self.cfg.d_model)
        else:
            assert prefix_feat is not None
            pooled = F.adaptive_avg_pool1d(prefix_feat.transpose(1, 2).float(), s_len).transpose(1, 2).to(dt)
            chunk = self.in_proj(pooled)
        off = self._scale_offsets[s_i]
        return (
            chunk
            + self.scale_emb(self._slot_scale_ids[off : off + s_len]).to(dt)
            + self.slot_emb(self._slot_local_ids[off : off + s_len]).to(dt)
        )

    def build_block_inputs(self, prefix_feats_all: list[torch.Tensor], n_blocks: int) -> torch.Tensor:
        bn, _, d_m = prefix_feats_all[0].shape
        b_sz = bn // int(n_blocks)
        chunks = [
            self.build_scale_input(s_i, None if s_i == 0 else prefix_feats_all[s_i], bn)
            for s_i in range(self.n_total_scales)
        ]
        return torch.cat(chunks, dim=1).reshape(b_sz, int(n_blocks) * self.cfg.slots_per_block, d_m)

    def run_recurrent_trunk(
        self,
        h_in: torch.Tensor,
        attn_mask: torch.Tensor | None,
        pos_ids: torch.Tensor,
        *,
        n_loops: int | None = None,
        past_cache: TrunkKVCache | None = None,
        return_cache: bool = False,
    ) -> tuple[torch.Tensor, TrunkKVCache | None]:
        cur_loops = self.cfg.n_loops if n_loops is None else max(1, int(n_loops))
        cos, sin = self._rope_from_pos(pos_ids)
        new_cache: TrunkKVCache | None = {"pre": [], "core": [], "coda": []} if return_cache else None

        h = h_in
        for idx, ly in enumerate(self.preamble):
            pkv = None if past_cache is None else past_cache["pre"][idx]
            h, _, nkv = ly(h, cos, sin, attn_mask, past_kv=pkv)
            if new_cache is not None:
                new_cache["pre"].append(nkv)
        h_pre = h

        n_ad = self.loop_step_emb.shape[0]
        n_core = len(self.core)
        loop_qk: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * n_core
        for r in range(cur_loops):
            ad_idx = min(r, n_ad - 1)
            extra = max(0, r - (n_ad - 1))
            extrap_scale = (float(self.cfg.loop_extrap_decay) ** extra) if extra > 0 else 1.0
            if self.cfg.use_huginn_prelude and r >= 1:
                h = h + (self.prelude_alpha[ad_idx].to(h.dtype) * extrap_scale) * self.prelude_norm(h_pre)
            if extra == 0:
                h = h + self.loop_step_emb[ad_idx].to(h.dtype)
            for i, ly in enumerate(self.core):
                a_sc = self.loop_attn_scales[ad_idx, i] * extrap_scale
                f_sc = self.loop_ffn_scales[ad_idx, i] * extrap_scale
                pkv = None if past_cache is None else past_cache["core"][r * n_core + i]
                h, cur_qk, nkv = ly(
                    h, cos, sin, attn_mask,
                    prev_qk=loop_qk[i] if self.cfg.use_cross_loop_attn else None,
                    past_kv=pkv, attn_scale=a_sc, ffn_scale=f_sc,
                )
                if self.cfg.use_cross_loop_attn:
                    loop_qk[i] = cur_qk
                if new_cache is not None:
                    new_cache["core"].append(nkv)

        for idx, ly in enumerate(self.coda):
            pkv = None if past_cache is None else past_cache["coda"][idx]
            h, _, nkv = ly(h, cos, sin, attn_mask, past_kv=pkv)
            if new_cache is not None:
                new_cache["coda"].append(nkv)
        return self.final_norm(h), new_cache

    def forward_blocks(
        self,
        x_byte_blocks: torch.Tensor,
        byte_rvq: ByteMultiscaleRVQTokenizer,
        *,
        prefix_embeds: torch.Tensor | None = None,
        n_loops: int | None = None,
        ignore_index: int = BYTE_PAD_ID,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Teacher-forced Stage-2 forward over `x_byte_blocks: [B, N_blk, 256]`.

        Computes the exact, tokenizer-free generative ELBO directly in nats/byte & BPB:
          `elbo_nll_byte = (sum_{s=0}^{K-1} l_s * CE_s) / 256 + CE_byte`
          `elbo_bpb = elbo_nll_byte / ln(2)`
        """
        b_sz, n_blk, l_b = x_byte_blocks.shape
        assert l_b == self.cfg.block_bytes
        x_flat = x_byte_blocks.reshape(b_sz * n_blk, l_b)

        with torch.no_grad():
            codes_list, prefix_feats = byte_rvq.encode_to_codes(x_flat)
            last_cb = byte_rvq.codebooks[-1]
            assert isinstance(last_cb, (_ScaleCodebook, _FSQScaleCodebook))
            full_concept_feat = prefix_feats[-1] + last_cb.lookup_and_upsample(codes_list[-1], l_b)
            prefix_feats_all = [*prefix_feats, full_concept_feat]

        h_ncm = self.build_block_inputs(prefix_feats_all, n_blk)
        dt = h_ncm.dtype
        parts: list[torch.Tensor] = []
        n_pref = 0
        if prefix_embeds is not None:
            n_pref = int(prefix_embeds.shape[1])
            parts.append(prefix_embeds.to(dt))

        n_clean_patches = 0
        if n_blk > 1:
            clean_bytes = x_byte_blocks[:, :-1, :].reshape(b_sz, (n_blk - 1) * l_b)
            h_clean = self.clean_patch_enc(clean_bytes).to(dt)
            n_clean_patches = int(h_clean.shape[1])
            parts.append(h_clean)

        parts.append(h_ncm)
        h_in = torch.cat(parts, dim=1)
        mask, pos_ids = build_clean_ncm_mask_and_pos(
            n_blk,
            self.cfg.scales,
            self.cfg.patches_per_block,
            n_prefix=n_pref,
            n_clean_tokens=n_clean_patches,
            device=x_byte_blocks.device,
        )
        h_out, _ = self.run_recurrent_trunk(h_in, mask, pos_ids, n_loops=n_loops)
        h_blk = h_out[:, n_pref + n_clean_patches :, :].reshape(
            b_sz * n_blk, self.cfg.slots_per_block, self.cfg.d_model
        )

        offset = 0
        scale_losses: list[torch.Tensor] = []
        concept_nll_byte = h_blk.new_zeros((), dtype=torch.float32)
        for s_i, s_len in enumerate(self.cfg.scales):
            h_s = h_blk[:, offset : offset + s_len, :]
            logits_s = self.scale_heads[s_i](h_s).float()
            loss_s = F.cross_entropy(logits_s.reshape(-1, self.cfg.codebook_size), codes_list[s_i].reshape(-1))
            scale_losses.append(loss_s)
            concept_nll_byte = concept_nll_byte + (float(s_len) / float(l_b)) * loss_s
            offset += s_len

        h_patch_final = h_blk[:, offset : offset + self.cfg.patches_per_block, :]
        byte_logits = self.byte_expander(h_patch_final, full_concept_feat).float()
        byte_ce = F.cross_entropy(
            byte_logits.reshape(-1, self.cfg.vocab_size), x_flat.reshape(-1), ignore_index=ignore_index
        )
        elbo_nll_byte = concept_nll_byte + byte_ce
        scale_ce_mean = sum(scale_losses[1:], scale_losses[0]) / float(len(scale_losses))
        train_loss = elbo_nll_byte + float(self.cfg.coarse_balance_weight) * (
            scale_ce_mean / float(self.cfg.patch_size)
        )
        return train_loss, {
            "elbo_nll_byte": elbo_nll_byte.detach(),
            "elbo_bpb": (elbo_nll_byte / math.log(2.0)).detach(),
            "concept_nll_byte": concept_nll_byte.detach(),
            "byte_ce": byte_ce.detach(),
            "per_scale_ce": [float(s.detach().item()) for s in scale_losses],
            "h_blk_concepts": h_blk[:, :offset, :],  # exposed directly for VisionNCMJepaBridge!
        }

    @torch.no_grad()
    def prefill_clean_bytes(
        self,
        *,
        clean_bytes: torch.Tensor | None = None,
        prefix_embeds: torch.Tensor | None = None,
        n_loops: int | None = None,
        past_cache: TrunkKVCache | None = None,
        past_pos_offset: int = 0,
    ) -> tuple[TrunkKVCache | None, int]:
        parts: list[torch.Tensor] = []
        n_pref = 0
        dt = self.in_proj.weight.dtype
        dev = self.in_proj.weight.device
        if prefix_embeds is not None and prefix_embeds.shape[1] > 0:
            n_pref = int(prefix_embeds.shape[1])
            parts.append(prefix_embeds.to(device=dev, dtype=dt))
        n_clean = 0
        if clean_bytes is not None and clean_bytes.shape[1] > 0:
            h_c = self.clean_patch_enc(clean_bytes).to(dt)
            n_clean = int(h_c.shape[1])
            parts.append(h_c)
        if not parts:
            return past_cache, past_pos_offset

        h_in = torch.cat(parts, dim=1)
        t_new = n_pref + n_clean
        t_past = 0 if past_cache is None else int(past_cache["pre"][0][0].shape[2])
        pos_ids = torch.arange(past_pos_offset, past_pos_offset + t_new, device=dev, dtype=torch.float32)

        mask = torch.zeros((1, 1, t_new, t_past + t_new), device=dev, dtype=torch.bool)
        if n_pref > 0:
            mask[:, :, :n_pref, t_past : t_past + n_pref] = True
        if n_clean > 0:
            mask[:, :, n_pref:, : t_past + n_pref] = True
            tril = torch.tril(torch.ones((n_clean, n_clean), device=dev, dtype=torch.bool))
            mask[:, :, n_pref:, t_past + n_pref :] = tril

        _, new_cache = self.run_recurrent_trunk(
            h_in, mask, pos_ids, n_loops=n_loops, past_cache=past_cache, return_cache=True
        )
        return new_cache, past_pos_offset + t_new

    @torch.no_grad()
    def generate_byte_block_parallel(
        self,
        byte_rvq: ByteMultiscaleRVQTokenizer,
        *,
        batch_size: int = 1,
        context_bytes: torch.Tensor | None = None,
        prefix_embeds: torch.Tensor | None = None,
        past_cache: TrunkKVCache | None = None,
        past_pos_offset: int = 0,
        n_loops: int | None = None,
        temperature: float = 0.0,
        use_kv_cache: bool = True,
        commit_to_cache: bool = False,
        device: torch.device | str = "cuda",
    ) -> tuple[torch.Tensor, list[torch.Tensor], TrunkKVCache | None, int]:
        """Generate `256` raw UTF-8 bytes in ONLY `8` parallel trunk passes + 1 local byte pass!"""
        l_b = self.cfg.block_bytes
        p_blk = self.cfg.patches_per_block
        d_m = self.cfg.d_model
        dev = torch.device(device)
        dt = self.in_proj.weight.dtype
        full_scales = (*self.cfg.scales, p_blk)

        if context_bytes is not None:
            batch_size = int(context_bytes.shape[0])
        elif prefix_embeds is not None:
            batch_size = int(prefix_embeds.shape[0])
        elif past_cache is not None:
            batch_size = int(past_cache["pre"][0][0].shape[0])

        h_acc = torch.zeros((batch_size, l_b, d_m), device=dev, dtype=dt)
        gen_codes: list[torch.Tensor] = []

        if use_kv_cache:
            ctx_cache = past_cache
            base_pos = int(past_pos_offset)
            if ctx_cache is None and (prefix_embeds is not None or context_bytes is not None):
                ctx_cache, base_pos = self.prefill_clean_bytes(
                    clean_bytes=context_bytes, prefix_embeds=prefix_embeds, n_loops=n_loops
                )

            blk_cache = ctx_cache
            for s_i, s_len in enumerate(full_scales):
                h_s_in = self.build_scale_input(s_i, None if s_i == 0 else h_acc, batch_size)
                pos_s = _ncm_scale_positions(float(base_pos), s_len, p_blk, dev)
                h_s_out, blk_cache = self.run_recurrent_trunk(
                    h_s_in,
                    attn_mask=None,
                    pos_ids=pos_s,
                    n_loops=n_loops,
                    past_cache=blk_cache,
                    return_cache=(s_i < len(full_scales) - 1),
                )
                if s_i < len(self.cfg.scales):
                    logits_s = self.scale_heads[s_i](h_s_out).float()
                    if temperature > 0.0:
                        probs = F.softmax(logits_s / temperature, dim=-1)
                        codes_s = torch.multinomial(probs.reshape(-1, probs.size(-1)), 1).view(batch_size, s_len)
                    else:
                        codes_s = logits_s.argmax(dim=-1)
                    gen_codes.append(codes_s)
                    cb = byte_rvq.codebooks[s_i]
                    assert isinstance(cb, (_ScaleCodebook, _FSQScaleCodebook))
                    h_acc = h_acc + cb.lookup_and_upsample(codes_s, l_b).to(dt)
                else:
                    byte_logits = self.byte_expander(h_s_out, h_acc).float()
                    if temperature > 0.0:
                        probs = F.softmax(byte_logits / temperature, dim=-1)
                        out_bytes = torch.multinomial(probs.reshape(-1, probs.size(-1)), 1).view(batch_size, l_b)
                    else:
                        out_bytes = byte_logits.argmax(dim=-1)
                    if commit_to_cache:
                        ctx_cache, base_pos = self.prefill_clean_bytes(
                            clean_bytes=out_bytes,
                            n_loops=n_loops,
                            past_cache=ctx_cache,
                            past_pos_offset=base_pos,
                        )
                    return out_bytes, gen_codes, ctx_cache, base_pos
            raise RuntimeError("Unreachable")

        # Exact uncached reference path for numerical parity verification
        n_pref = 0 if prefix_embeds is None else int(prefix_embeds.shape[1])
        h_clean = None if (context_bytes is None or context_bytes.shape[1] == 0) else self.clean_patch_enc(context_bytes).to(dt)
        n_clean = 0 if h_clean is None else int(h_clean.shape[1])
        gen_pref_feats: list[torch.Tensor] = []
        for s_i, s_len in enumerate(full_scales):
            gen_pref_feats.append(h_acc.clone())
            padded_pref = gen_pref_feats + [h_acc] * (len(full_scales) - len(gen_pref_feats))
            cur_blk_h = self.build_block_inputs(padded_pref, 1)
            parts: list[torch.Tensor] = []
            if prefix_embeds is not None:
                parts.append(prefix_embeds.to(dt))
            if h_clean is not None:
                parts.append(h_clean)
            parts.append(cur_blk_h)
            h_in = torch.cat(parts, dim=1)

            s_tot = h_in.shape[1]
            mask = torch.zeros((1, 1, s_tot, s_tot), device=dev, dtype=torch.bool)
            if n_pref > 0:
                mask[:, :, :n_pref, :n_pref] = True
            if n_clean > 0:
                mask[:, :, n_pref : n_pref + n_clean, :n_pref] = True
                tril = torch.tril(torch.ones((n_clean, n_clean), device=dev, dtype=torch.bool))
                mask[:, :, n_pref : n_pref + n_clean, n_pref : n_pref + n_clean] = tril
            ncm_off = n_pref + n_clean
            mask[:, :, ncm_off:, :ncm_off] = True
            s_ids_t = self._slot_scale_ids.to(dev)
            mask[:, :, ncm_off:, ncm_off:] = s_ids_t[None, :] <= s_ids_t[:, None]

            pos_parts = [torch.arange(0, n_pref + n_clean, device=dev, dtype=torch.float32)]
            for sl in full_scales:
                pos_parts.append(_ncm_scale_positions(float(n_pref + n_clean), sl, p_blk, dev))
            pos_ids = torch.cat(pos_parts, dim=0)

            h_out, _ = self.run_recurrent_trunk(h_in, mask, pos_ids, n_loops=n_loops)
            cur_out = h_out[:, ncm_off:, :]
            off = self._scale_offsets[s_i]
            h_s = cur_out[:, off : off + s_len, :]
            if s_i < len(self.cfg.scales):
                codes_s = self.scale_heads[s_i](h_s).float().argmax(dim=-1)
                gen_codes.append(codes_s)
                cb = byte_rvq.codebooks[s_i]
                assert isinstance(cb, (_ScaleCodebook, _FSQScaleCodebook))
                h_acc = h_acc + cb.lookup_and_upsample(codes_s, l_b).to(dt)
            else:
                out_bytes = self.byte_expander(h_s, h_acc).float().argmax(dim=-1)
                return out_bytes, gen_codes, None, n_pref + n_clean + p_blk
        raise RuntimeError("Unreachable")

    def save_safetensors_dir(self, out_dir: str | Path, *, extra: dict[str, Any] | None = None) -> Path:
        from safetensors.torch import save_file  # type: ignore[import-not-found]

        dst = Path(out_dir)
        dst.mkdir(parents=True, exist_ok=True)
        sd = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        save_file(sd, str(dst / "byte_ncm.safetensors"))
        meta: dict[str, Any] = {"cfg": asdict(self.cfg)}
        if extra:
            meta["extra"] = extra
        (dst / "byte_ncm_config.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return dst

    @classmethod
    def load_safetensors_dir(
        cls, ckpt_dir: str | Path, *, device: torch.device | str = "cpu"
    ) -> tuple[RecurrentBlockByteNCM, dict[str, Any]]:
        from safetensors.torch import load_file  # type: ignore[import-not-found]

        root = Path(ckpt_dir)
        meta: dict[str, Any] = json.loads((root / "byte_ncm_config.json").read_text(encoding="utf-8"))
        cfg = RecurrentBlockByteNCMConfig.from_dict(meta["cfg"])
        model = cls(cfg)
        sd = load_file(str(root / "byte_ncm.safetensors"), device="cpu")
        model.load_state_dict(sd, strict=True)
        return model.to(device), meta
