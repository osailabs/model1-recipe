"""Stage 1: Hazy-Research-style Multiscale Residual VQ-VAE Tokenizer for Text Blocks.

Encodes a block of `L` BPE tokens (default `L = 64`) into a coarse-to-fine pyramid of discrete
residual concept codes across `scales` (e.g. `(1, 2, 4, 8, 16, 32)` or `(1, 2, 4, 8, 16, 32, 64)`),
each with its own L2-normalized EMA-updated codebook (plus automatic dead-code revival) and
nested scale dropout so every coarse prefix carries maximal semantic structure.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.seed_v0_cpt.kernels import chunked_linear_ce, rope_qk_interleaved, swiglu_packed


@dataclass
class MultiscaleRVQConfig:
    vocab_size: int = 65536
    block_len: int = 64
    d_model: int = 512
    n_heads: int = 8
    d_ff: int = 1024
    n_enc_layers: int = 4
    n_dec_layers: int = 4
    enc_loops: int = 2
    dec_loops: int = 2
    scales: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
    codebook_size: int = 4096
    code_dim: int = 64
    ema_decay: float = 0.99
    dead_code_threshold: float = 1.0
    commit_weight: float = 0.25
    nested_dropout_prob: float = 0.25

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> MultiscaleRVQConfig:
        d = dict(raw)
        if "scales" in d:
            d["scales"] = tuple(int(x) for x in d["scales"])
        valid = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in valid})


class _BiDirBlock(nn.Module):
    """Bidirectional pre-norm Transformer block with RoPE & SwiGLU for Stage-1 block encoding/decoding."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, n_layers: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        res_std = 0.02 / math.sqrt(2.0 * max(1, n_layers))

        self.ln1 = nn.RMSNorm(self.d_model, eps=1e-6)
        self.w_qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.w_o = nn.Linear(self.d_model, self.d_model, bias=False)
        self.ln2 = nn.RMSNorm(self.d_model, eps=1e-6)
        self.w_uv = nn.Linear(self.d_model, 2 * d_ff, bias=False)
        self.w_ffo = nn.Linear(d_ff, self.d_model, bias=False)

        nn.init.normal_(self.w_qkv.weight, std=0.02)
        nn.init.normal_(self.w_o.weight, std=res_std)
        nn.init.normal_(self.w_uv.weight, std=0.02)
        nn.init.normal_(self.w_ffo.weight, std=res_std)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b_sz, t_len, _ = x.shape
        qkv = self.w_qkv(self.ln1(x))
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(b_sz, t_len, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(b_sz, t_len, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(b_sz, t_len, self.n_heads, self.d_head).transpose(1, 2)
        q, k = rope_qk_interleaved(q, k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        x = x + self.w_o(y.transpose(1, 2).reshape(b_sz, t_len, self.d_model))
        x = x + self.w_ffo(swiglu_packed(self.w_uv(self.ln2(x))))
        return x


class _ScaleCodebook(nn.Module):
    """Single-scale L2-normalized EMA-updated VQ codebook with automatic dead-code revival."""

    def __init__(
        self,
        d_model: int,
        codebook_size: int,
        code_dim: int,
        ema_decay: float = 0.99,
        dead_code_threshold: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.codebook_size = int(codebook_size)
        self.code_dim = int(code_dim)
        self.ema_decay = float(ema_decay)
        self.dead_code_threshold = float(dead_code_threshold)

        self.in_norm = nn.RMSNorm(self.d_model, eps=1e-6)
        self.proj_in = nn.Linear(self.d_model, self.code_dim, bias=False)
        self.proj_out = nn.Linear(self.code_dim, self.d_model, bias=False)
        # Lightweight 1D depthwise refinement conv after upsampling back to block_len
        self.refine_conv = nn.Conv1d(
            self.d_model, self.d_model, kernel_size=3, padding=1, groups=self.d_model, bias=False
        )
        self.refine_alpha = nn.Parameter(torch.zeros((1,), dtype=torch.float32))
        nn.init.normal_(self.proj_in.weight, std=0.02)
        nn.init.normal_(self.proj_out.weight, std=0.02)
        nn.init.normal_(self.refine_conv.weight, std=0.02)

        cb_init = F.normalize(torch.randn(self.codebook_size, self.code_dim), dim=-1)
        self.register_buffer("codebook", cb_init)
        self.register_buffer("ema_count", torch.ones(self.codebook_size, dtype=torch.float32))
        self.register_buffer("ema_sum", cb_init.clone())
        self.register_buffer("_last_usage", torch.zeros(self.codebook_size, dtype=torch.float32), persistent=False)

    def lookup_and_upsample(self, codes: torch.Tensor, target_len: int) -> torch.Tensor:
        """Map discrete codes `[B, l_s]` -> upsampled residual feature `[B, target_len, D]`."""
        q = F.embedding(codes, self.codebook)  # [B, l_s, code_dim]
        h_s = self.proj_out(q.to(self.proj_out.weight.dtype))  # [B, l_s, D]
        if h_s.size(1) != target_len:
            h_up = F.interpolate(
                h_s.transpose(1, 2).float(),
                size=target_len,
                mode="linear" if h_s.size(1) > 1 else "nearest",
                align_corners=False if h_s.size(1) > 1 else None,
            ).to(h_s.dtype)
        else:
            h_up = h_s.transpose(1, 2)
        h_ref = h_up + self.refine_alpha.to(h_up.dtype) * self.refine_conv(h_up)
        return h_ref.transpose(1, 2).contiguous()

    def quantize_residual(
        self,
        res: torch.Tensor,
        scale_len: int,
        *,
        update_ema: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pool `res [B, L, D]` to `scale_len`, quantize, return `(delta_up, codes, commit_loss, z_q_s)`."""
        b_sz, t_len, _ = res.shape
        if scale_len < t_len:
            r_s = F.adaptive_avg_pool1d(res.transpose(1, 2).float(), scale_len).transpose(1, 2).to(res.dtype)
        else:
            r_s = res

        z_raw = self.proj_in(self.in_norm(r_s))  # [B, l_s, code_dim]
        z_f = F.normalize(z_raw.float(), dim=-1, eps=1e-6)
        cb_f = F.normalize(self.codebook.float(), dim=-1, eps=1e-6)

        z_flat = z_f.reshape(-1, self.code_dim)
        # Cosine similarity (max dot == min Euclidean distance on unit sphere!)
        sim = torch.matmul(z_flat, cb_f.t())
        codes_flat = sim.argmax(dim=-1)
        codes = codes_flat.view(b_sz, scale_len)
        q_flat = F.embedding(codes_flat, cb_f)
        q_f = q_flat.view(b_sz, scale_len, self.code_dim)

        commit_loss = F.mse_loss(z_f, q_f.detach())
        # Straight-through estimator
        z_st = (z_f + (q_f - z_f).detach()).to(res.dtype)

        if self.training and update_ema and not torch.compiler.is_compiling():
            with torch.no_grad():
                counts = torch.bincount(codes_flat, minlength=self.codebook_size).float()
                sums = torch.zeros_like(self.ema_sum)
                sums.index_add_(0, codes_flat, z_flat)
                d_ema = self.ema_decay
                self.ema_count.mul_(d_ema).add_(counts, alpha=1.0 - d_ema)
                self.ema_sum.mul_(d_ema).add_(sums, alpha=1.0 - d_ema)

                # Dead-code revival: re-seed unused codes from random active batch encodings
                dead = self.ema_count < self.dead_code_threshold
                n_dead = int(dead.sum().item())
                if n_dead > 0 and z_flat.size(0) > 0:
                    perm = torch.randint(0, z_flat.size(0), (n_dead,), device=z_flat.device)
                    repl = F.normalize(z_flat[perm] + 0.01 * torch.randn_like(z_flat[perm]), dim=-1)
                    self.ema_sum[dead] = repl
                    self.ema_count[dead] = 1.0

                new_cb = F.normalize(self.ema_sum / self.ema_count.unsqueeze(-1).clamp_min(1e-5), dim=-1, eps=1e-6)
                self.codebook.copy_(new_cb)
                self._last_usage.copy_(counts)
        elif not torch.compiler.is_compiling():
            with torch.no_grad():
                self._last_usage.copy_(torch.bincount(codes_flat, minlength=self.codebook_size).float())

        h_s = self.proj_out(z_st)  # [B, l_s, D]
        if scale_len != t_len:
            h_up = F.interpolate(
                h_s.transpose(1, 2).float(),
                size=t_len,
                mode="linear" if scale_len > 1 else "nearest",
                align_corners=False if scale_len > 1 else None,
            ).to(res.dtype)
        else:
            h_up = h_s.transpose(1, 2)
        delta_up = (h_up + self.refine_alpha.to(h_up.dtype) * self.refine_conv(h_up)).transpose(1, 2).contiguous()
        return delta_up, codes, commit_loss, h_s


class _FSQScaleCodebook(nn.Module):
    """Finite Scalar Quantization (`FSQ`, levels=(8,8,8,8) -> K=4096) with zero codebook collapse.

    Maps each scale residual nonlinearly into a 4D hypercube `{-3.5..+3.5}^4` (`8^4 = 4,096` exact
    discrete codes), then projects nonlinearly (`4 -> 256 -> D`) so all 4,096 vertices span full
    `d_model` dimensions. Zero EMA drift, zero dead-code resets, 100% `torch.compile`-friendly!
    """

    def __init__(
        self,
        d_model: int,
        levels: tuple[int, ...] = (8, 8, 8, 8),
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.levels = tuple(int(v) for v in levels)
        self.d_fsq = len(self.levels)
        k_tot = 1
        bases: list[int] = []
        for lv in reversed(self.levels):
            bases.append(k_tot)
            k_tot *= lv
        bases.reverse()
        self.codebook_size = k_tot
        self.register_buffer("_levels_f", torch.tensor(self.levels, dtype=torch.float32), persistent=False)
        self.register_buffer("_half_f", (self._levels_f - 1.0) * 0.5, persistent=False)
        self.register_buffer("_bases", torch.tensor(bases, dtype=torch.long), persistent=False)
        self.register_buffer("_levels_l", torch.tensor(self.levels, dtype=torch.long), persistent=False)
        self.register_buffer("_seen_mask", torch.zeros(k_tot, dtype=torch.bool), persistent=False)
        self.register_buffer("_run_mean", torch.zeros(self.d_fsq, dtype=torch.float32))
        self.register_buffer("_run_var", torch.ones(self.d_fsq, dtype=torch.float32))

        self.in_norm = nn.RMSNorm(self.d_model, eps=1e-6)
        self.enc_mlp = nn.Sequential(
            nn.Linear(self.d_model, hidden_dim, bias=False),
            nn.GELU(),
            nn.Linear(hidden_dim, self.d_fsq, bias=False),
        )
        # Nonlinear decoder MLP unlocks full d_model rank from the 4D FSQ hypercube!
        self.dec_mlp = nn.Sequential(
            nn.Linear(self.d_fsq, hidden_dim, bias=True),
            nn.GELU(),
            nn.Linear(hidden_dim, self.d_model, bias=False),
        )
        self.refine_conv = nn.Conv1d(
            self.d_model, self.d_model, kernel_size=3, padding=1, groups=self.d_model, bias=False
        )
        self.refine_alpha = nn.Parameter(torch.full((1,), 0.25, dtype=torch.float32))
        self.out_scale = nn.Parameter(torch.full((1,), 1.0, dtype=torch.float32))
        for m in (*self.enc_mlp, *self.dec_mlp):
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
        nn.init.normal_(self.refine_conv.weight, std=0.02)

    def _upsample_and_refine(self, h_s: torch.Tensor, target_len: int) -> torch.Tensor:
        if h_s.size(1) != target_len:
            h_up = F.interpolate(
                h_s.transpose(1, 2).float(),
                size=target_len,
                mode="linear" if h_s.size(1) > 1 else "nearest",
                align_corners=False if h_s.size(1) > 1 else None,
            ).to(h_s.dtype)
        else:
            h_up = h_s.transpose(1, 2)
        h_ref = (h_up + self.refine_alpha.to(h_up.dtype) * self.refine_conv(h_up)) * self.out_scale.to(h_up.dtype)
        return h_ref.transpose(1, 2).contiguous()

    def lookup_and_upsample(self, codes: torch.Tensor, target_len: int) -> torch.Tensor:
        """Exact deterministic unpack of discrete integer codes `[B, l_s]` -> `[B, target_len, D]`."""
        coords = [(codes // self._bases[i]) % self._levels_l[i] for i in range(self.d_fsq)]
        q_idx = torch.stack(coords, dim=-1).float()
        q_norm = (q_idx - self._half_f) / self._half_f.clamp_min(1.0)
        h_s = self.dec_mlp(q_norm.to(self.dec_mlp[0].weight.dtype))
        return self._upsample_and_refine(h_s, target_len)

    def quantize_residual(
        self,
        res: torch.Tensor,
        scale_len: int,
        *,
        update_ema: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        t_len = res.shape[1]
        if scale_len < t_len:
            r_s = F.adaptive_avg_pool1d(res.transpose(1, 2).float(), scale_len).transpose(1, 2).to(res.dtype)
        else:
            r_s = res

        z = self.enc_mlp(self.in_norm(r_s)).float()  # [B, l_s, d_fsq]
        # Collapse-proof Batch/Running Standardization: forces all d_fsq axes to span ALL 8 bins {-3.5..+3.5}!
        if self.training and update_ema and z.shape[0] * z.shape[1] > 1:
            b_mean = z.mean(dim=(0, 1))
            b_var = z.var(dim=(0, 1), unbiased=False).clamp_min(1e-4)
            if not torch.compiler.is_compiling():
                with torch.no_grad():
                    self._run_mean.mul_(0.95).add_(b_mean.detach(), alpha=0.05)
                    self._run_var.mul_(0.95).add_(b_var.detach(), alpha=0.05)
            z_std = (z - b_mean) / torch.sqrt(b_var + 1e-5)
        else:
            z_std = (z - self._run_mean) / torch.sqrt(self._run_var.clamp_min(1e-4) + 1e-5)

        half = self._half_f
        # Exact Gaussian CDF -> Uniform(0, 1) probability integral transform!
        # Maps N(0, 1) uniformly across ALL L_i bins {0..L_i-1} -> ~95-100% codebook utilization from Step 1!
        u01 = 0.5 * (1.0 + torch.erf(z_std * 0.70710678))
        z_s = u01 * self._levels_f - 0.5
        q_idx = torch.round(z_s).clamp(torch.zeros_like(half), self._levels_f - 1.0)
        q_st = z_s + (q_idx - z_s).detach()
        q_norm = (q_st - half) / half.clamp_min(1.0)

        codes = (q_idx.long() * self._bases).sum(dim=-1)
        if not torch.compiler.is_compiling():
            with torch.no_grad():
                self._seen_mask.index_fill_(0, codes.reshape(-1), True)

        # Gentle decorrelation loss across the d_fsq axes (maximizes entropy across all 4,096 codes!)
        zf = z_std.reshape(-1, self.d_fsq)
        if zf.shape[0] > 4:
            cov = (zf.t() @ zf) / float(zf.shape[0])
            eye = torch.eye(self.d_fsq, device=zf.device, dtype=torch.float32)
            q_err = (cov - eye).square().mean() * 0.1
        else:
            q_err = z.new_zeros((), dtype=torch.float32)

        h_s = self.dec_mlp(q_norm.to(res.dtype))
        delta_up = self._upsample_and_refine(h_s, t_len)
        return delta_up, codes, q_err, h_s

    def reset_seen_(self) -> None:
        self._seen_mask.zero_()

    def utilization_pct(self) -> float:
        return round(float(self._seen_mask.float().mean().item()) * 100.0, 1)


class MultiscaleRVQTokenizer(nn.Module):
    """Stage-1 Hazy-Research Multiscale Residual VQ-VAE Tokenizer with Recurrent Depth."""

    def __init__(self, cfg: MultiscaleRVQConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)

        self.enc_layers = nn.ModuleList(
            [_BiDirBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.n_enc_layers * cfg.enc_loops) for _ in range(cfg.n_enc_layers)]
        )
        self.enc_step_emb = nn.Parameter(torch.randn(max(1, cfg.enc_loops), 1, 1, cfg.d_model) * 0.01)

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
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        nn.init.normal_(self.lm_head.weight, std=0.02)

        d_head = cfg.d_model // cfg.n_heads
        inv_f = 1.0 / (10000.0 ** (torch.arange(0, d_head, 2, dtype=torch.float32) / d_head))
        t_pos = torch.arange(max(64, cfg.block_len), dtype=torch.float32)
        ang = torch.outer(t_pos, inv_f)
        self.register_buffer("_rope_cos", torch.cos(ang).contiguous(), persistent=False)
        self.register_buffer("_rope_sin", torch.sin(ang).contiguous(), persistent=False)

    @property
    def n_scales(self) -> int:
        return len(self.cfg.scales)

    def _encode_dense(self, x_tok: torch.Tensor) -> torch.Tensor:
        t_len = x_tok.shape[1]
        cos, sin = self._rope_cos[:t_len], self._rope_sin[:t_len]
        h = self.tok_emb(x_tok)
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
    def encode_to_codes(self, x_tok: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Encode token blocks `[B, L]` into discrete multiscale codes + cumulative prefix inputs!

        Returns:
          - `codes_list`: list of `K` tensors `codes_s [B, scales[s]]` (ground-truth targets for Stage 2)
          - `prefix_feats`: list of `K` tensors `h_prefix_s [B, L, D]` where `prefix_feats[s]` is the
            cumulative sum of upsampled quantized codes from strictly coarser scales `0..s-1`
            (`prefix_feats[0] = 0`).
        """
        h = self._encode_dense(x_tok)
        res = h
        h_acc = torch.zeros_like(h)
        codes_list: list[torch.Tensor] = []
        prefix_feats: list[torch.Tensor] = []
        for cb, s_len in zip(self.codebooks, self.cfg.scales, strict=True):
            assert isinstance(cb, _ScaleCodebook)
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
        """Decode discrete multiscale codes back into exact `[B, L, V]` token logits."""
        n_use = self.n_scales if max_scales is None else max(1, min(self.n_scales, int(max_scales)))
        h_acc: torch.Tensor | None = None
        for s_i in range(n_use):
            cb = self.codebooks[s_i]
            assert isinstance(cb, _ScaleCodebook)
            delta = cb.lookup_and_upsample(codes_list[s_i], self.cfg.block_len)
            h_acc = delta if h_acc is None else (h_acc + delta)
        assert h_acc is not None
        h_dec = self._decode_from_h(h_acc)
        return F.linear(h_dec, self.lm_head.weight.to(h_dec.dtype))

    def forward(
        self,
        x_tok: torch.Tensor,
        *,
        max_scales: int | None = None,
        apply_nested_dropout: bool = True,
        update_ema: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Full Stage-1 RVQ-VAE forward returning `(total_loss, stats_dict)`."""
        h = self._encode_dense(x_tok)
        res = h
        h_acc = torch.zeros_like(h)
        commit_sum = h.new_zeros((), dtype=torch.float32)

        n_use = self.n_scales if max_scales is None else max(1, min(self.n_scales, int(max_scales)))
        if (
            self.training
            and apply_nested_dropout
            and self.cfg.nested_dropout_prob > 0.0
            and max_scales is None
            and torch.rand((), device=x_tok.device).item() < self.cfg.nested_dropout_prob
        ):
            n_use = int(torch.randint(1, self.n_scales + 1, (), device=x_tok.device).item())

        for s_i in range(n_use):
            cb = self.codebooks[s_i]
            assert isinstance(cb, _ScaleCodebook)
            delta_up, _, c_loss, _ = cb.quantize_residual(
                res, self.cfg.scales[s_i], update_ema=update_ema
            )
            h_acc = h_acc + delta_up
            res = res - delta_up
            commit_sum = commit_sum + c_loss

        commit_mean = commit_sum / float(n_use)
        h_dec = self._decode_from_h(h_acc)
        recon_ce = chunked_linear_ce(h_dec, self.lm_head.weight, x_tok)
        total = recon_ce + float(self.cfg.commit_weight) * commit_mean
        return total, {
            "recon_ce": recon_ce.detach(),
            "commit": commit_mean.detach(),
            "n_use": torch.tensor(float(n_use), device=x_tok.device),
        }

    def codebook_utilization(self) -> list[float]:
        out: list[float] = []
        for cb in self.codebooks:
            assert isinstance(cb, _ScaleCodebook)
            alive = float((cb.ema_count >= self.cfg.dead_code_threshold).float().mean().item()) * 100.0
            out.append(round(alive, 1))
        return out

    def save_safetensors_dir(self, out_dir: str | Path, *, extra: dict[str, Any] | None = None) -> Path:
        from safetensors.torch import save_file  # type: ignore[import-not-found]

        dst = Path(out_dir)
        dst.mkdir(parents=True, exist_ok=True)
        sd = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        save_file(sd, str(dst / "rvq_tokenizer.safetensors"))
        meta: dict[str, Any] = {"cfg": asdict(self.cfg)}
        if extra:
            meta["extra"] = extra
        (dst / "rvq_config.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return dst

    @classmethod
    def load_safetensors_dir(
        cls, ckpt_dir: str | Path, *, device: torch.device | str = "cpu"
    ) -> tuple[MultiscaleRVQTokenizer, dict[str, Any]]:
        from safetensors.torch import load_file  # type: ignore[import-not-found]

        root = Path(ckpt_dir)
        meta: dict[str, Any] = json.loads((root / "rvq_config.json").read_text(encoding="utf-8"))
        cfg = MultiscaleRVQConfig.from_dict(meta["cfg"])
        model = cls(cfg)
        sd = load_file(str(root / "rvq_tokenizer.safetensors"), device="cpu")
        model.load_state_dict(sd, strict=True)
        return model.to(device), meta
