"""Separable, Ring-Isolated Per-Layer Embeddings (PLE) with Zero-Shock Attach & SafeTensors I/O.

Provides collision-free per-token unigram lookup memory injected into every physical layer
(`Preamble`, `Core[0..n_core-1]`, `Coda`) via a single fused `nn.Embedding` gather per forward:
  - Ring-isolated projections (`RingRMSNorm` + per-ring `alpha_in` / `alpha_out`) guarantee exact
    `0.000e+00` drift on `grow_width_` and on zero-shock attach (`alpha_init = 0.0`).
  - Multimodal-safe: strictly masks PLE deltas to `0.0` at visual patch token positions.
  - Training PLE dropout (`dropout_p = 0.10`) prevents core atrophy and supports hot-detaching.
  - Host-RAM offloadable (`ple.safetensors` + `ple_config.json`) alongside Engram tables.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.seed_v0_cpt.kernels import ring_rmsnorm, rmsnorm_silu_mul


@dataclass
class PLEConfig:
    vocab_size: int = 65536
    n_physical_layers: int = 6
    d_ple: int = 64
    dropout_p: float = 0.10
    alpha_init: float = 0.0
    loop_decay_gamma: float = 0.75
    eps: float = 1e-6

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PLEConfig:
        valid = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in raw.items() if k in valid})


class PLESiteGate(nn.Module):
    """Per-layer ring-isolated multiplicative PLE gate (`silu(W_in(norm(h))) * norm(e_l)`)."""

    def __init__(
        self,
        d_ple: int,
        n_rings: int,
        d_ring: int,
        *,
        alpha_init: float = 0.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_ple = d_ple
        self.n_rings = n_rings
        self.d_ring = d_ring
        self.eps = eps

        self.h_norm_w = nn.ParameterList([nn.Parameter(torch.ones(d_ring)) for _ in range(n_rings)])
        self.e_norm_w = nn.Parameter(torch.ones(d_ple))

        self.w_in_rings = nn.ModuleList()
        self.w_out_rings = nn.ModuleList()
        self.alpha_in = nn.ParameterList()
        self.alpha_out = nn.ParameterList()

        for c in range(n_rings):
            w_in = nn.Linear(d_ring, d_ple, bias=False)
            w_out = nn.Linear(d_ple, d_ring, bias=False)
            nn.init.normal_(w_in.weight, std=0.02)
            nn.init.normal_(w_out.weight, std=0.02)
            self.w_in_rings.append(w_in)
            self.w_out_rings.append(w_out)
            self.alpha_in.append(nn.Parameter(torch.ones(1) if c == 0 else torch.zeros(1)))
            self.alpha_out.append(nn.Parameter(torch.ones(1) if c == 0 else torch.zeros(1)))

        self.site_alpha = nn.Parameter(torch.full((1,), float(alpha_init), dtype=torch.float32))

    def grow_rings_(self, delta_c: int) -> list[tuple[nn.Parameter, str]]:
        dev = self.w_in_rings[0].weight.device
        dt = self.w_in_rings[0].weight.dtype
        added: list[tuple[nn.Parameter, str]] = []
        for _ in range(delta_c):
            hw = nn.Parameter(torch.ones(self.d_ring, device=dev, dtype=torch.float32))
            w_in = nn.Linear(self.d_ring, self.d_ple, bias=False).to(device=dev, dtype=dt)
            w_out = nn.Linear(self.d_ple, self.d_ring, bias=False).to(device=dev, dtype=dt)
            nn.init.normal_(w_in.weight, std=0.02)
            nn.init.normal_(w_out.weight, std=0.02)
            ai = nn.Parameter(torch.zeros(1, device=dev, dtype=torch.float32))
            ao = nn.Parameter(torch.zeros(1, device=dev, dtype=torch.float32))
            self.h_norm_w.append(hw)
            self.w_in_rings.append(w_in)
            self.w_out_rings.append(w_out)
            self.alpha_in.append(ai)
            self.alpha_out.append(ao)
            added.extend(
                [
                    (hw, "nodecay"),
                    (w_in.weight, "adamw"),
                    (w_out.weight, "adamw"),
                    (ai, "gate"),
                    (ao, "gate"),
                ]
            )
        self.n_rings += delta_c
        return added

    def forward(
        self,
        h: torch.Tensor,
        e_layer: torch.Tensor,
        *,
        gate_scale: float | torch.Tensor = 1.0,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute residual delta `[B, T, n_rings * d_ring]` for one layer."""
        b_size, t_len, _ = h.shape
        hw = (
            self.h_norm_w[0].unsqueeze(0)
            if self.n_rings == 1
            else torch.stack(list(self.h_norm_w), dim=0)
        )
        hn = ring_rmsnorm(h, hw, self.eps)

        if self.n_rings == 1:
            g_in = F.linear(hn * self.alpha_in[0].to(h.dtype), self.w_in_rings[0].weight)
        else:
            ai = torch.cat(list(self.alpha_in), dim=0).to(h.dtype)
            hn_sc = (
                hn.view(b_size, t_len, self.n_rings, self.d_ring) * ai.view(1, 1, self.n_rings, 1)
            ).reshape(b_size, t_len, -1)
            w_in_cat = torch.cat([m.weight for m in self.w_in_rings], dim=1)
            g_in = F.linear(hn_sc, w_in_cat)

        gated = rmsnorm_silu_mul(g_in, e_layer, self.e_norm_w, self.eps)

        if self.n_rings == 1:
            out = F.linear(gated, self.w_out_rings[0].weight) * self.alpha_out[0].to(h.dtype)
        else:
            w_out_cat = torch.cat([m.weight for m in self.w_out_rings], dim=0)
            ao = torch.cat(list(self.alpha_out), dim=0).to(h.dtype).view(1, 1, self.n_rings, 1)
            out = (
                F.linear(gated, w_out_cat).view(b_size, t_len, self.n_rings, self.d_ring) * ao
            ).reshape(b_size, t_len, -1)

        if isinstance(gate_scale, torch.Tensor):
            scale = self.site_alpha.to(h.dtype) * gate_scale.to(device=h.device, dtype=h.dtype)
        else:
            scale = self.site_alpha.to(h.dtype) * float(gate_scale)
        delta = out * scale.view(1, 1, 1)
        if token_mask is not None:
            delta = delta * token_mask.to(delta.dtype).unsqueeze(-1)
        return delta


class PerLayerEmbeddingBank(nn.Module):
    """Single-gather Per-Layer Embedding table + ring-isolated gates across all physical layers."""

    def __init__(self, cfg: PLEConfig, n_rings: int, d_ring: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_rings = n_rings
        self.d_ring = d_ring
        self.n_physical_layers = cfg.n_physical_layers
        self.d_ple = cfg.d_ple

        self.table = nn.Embedding(cfg.vocab_size, cfg.n_physical_layers * cfg.d_ple)
        nn.init.normal_(self.table.weight, std=0.02)

        self.site_gates = nn.ModuleList(
            [
                PLESiteGate(
                    d_ple=cfg.d_ple,
                    n_rings=n_rings,
                    d_ring=d_ring,
                    alpha_init=cfg.alpha_init,
                    eps=cfg.eps,
                )
                for _ in range(cfg.n_physical_layers)
            ]
        )

    def grow_rings_(self, delta_c: int) -> list[tuple[nn.Parameter, str]]:
        added: list[tuple[nn.Parameter, str]] = []
        for sg in self.site_gates:
            added.extend(sg.grow_rings_(delta_c))
        self.n_rings += delta_c
        return added

    def insert_layers_(
        self, insert_idx: int, delta_layers: int
    ) -> tuple[nn.Parameter, nn.Parameter, list[tuple[nn.Parameter, str]]]:
        """Insert `delta_layers` zero-init PLE layer slots at `insert_idx` (`0.0` Step-0 drift).

        Returns `(old_table_weight, new_table_weight, added_gate_params)` so the caller can
        patch optimizer state seamlessly.
        """
        delta = int(delta_layers)
        pos = max(0, min(int(insert_idx), self.n_physical_layers))
        old_l = self.n_physical_layers
        new_l = old_l + delta
        dev = self.table.weight.device
        dt = self.table.weight.dtype

        old_w = self.table.weight
        old_3d = old_w.data.view(self.cfg.vocab_size, old_l, self.d_ple)
        new_slice = torch.empty((self.cfg.vocab_size, delta, self.d_ple), device=dev, dtype=dt)
        nn.init.normal_(new_slice, std=0.02)
        new_3d = torch.cat((old_3d[:, :pos, :], new_slice, old_3d[:, pos:, :]), dim=1).contiguous()
        new_tbl = nn.Embedding(self.cfg.vocab_size, new_l * self.d_ple).to(device=dev, dtype=dt)
        with torch.no_grad():
            new_tbl.weight.copy_(new_3d.reshape(self.cfg.vocab_size, new_l * self.d_ple))
        self.table = new_tbl

        added: list[tuple[nn.Parameter, str]] = []
        new_gates: list[PLESiteGate] = []
        for _ in range(delta):
            sg = PLESiteGate(
                d_ple=self.d_ple,
                n_rings=self.n_rings,
                d_ring=self.d_ring,
                alpha_init=0.0,
                eps=self.cfg.eps,
            ).to(device=dev, dtype=dt)
            with torch.no_grad():
                for a in sg.alpha_in:
                    a.fill_(1.0)
                for a in sg.alpha_out:
                    a.fill_(1.0)
                sg.site_alpha.zero_()
            new_gates.append(sg)
            for nm, p in sg.named_parameters():
                if any(k in nm for k in ("site_alpha", "alpha_in", "alpha_out")):
                    added.append((p, "gate"))
                elif p.ndim >= 2:
                    added.append((p, "adamw"))
                else:
                    added.append((p, "nodecay"))

        cur_gates = list(self.site_gates)
        self.site_gates = nn.ModuleList(cur_gates[:pos] + new_gates + cur_gates[pos:])
        self.n_physical_layers = new_l
        self.cfg.n_physical_layers = new_l
        return old_w, self.table.weight, added

    def remap_layers_(self, layer_source_indices: list[int]) -> None:
        """Clone & remap PLE layers (e.g., when unrolling looped Core passes into physical layers)."""
        dev = self.table.weight.device
        dt = self.table.weight.dtype
        old_3d = self.table.weight.data.view(self.cfg.vocab_size, self.n_physical_layers, self.d_ple)
        idx_t = torch.tensor(layer_source_indices, device=dev, dtype=torch.long)
        new_3d = old_3d.index_select(1, idx_t).contiguous()
        new_l = len(layer_source_indices)
        new_tbl = nn.Embedding(self.cfg.vocab_size, new_l * self.d_ple).to(device=dev, dtype=dt)
        with torch.no_grad():
            new_tbl.weight.copy_(new_3d.reshape(self.cfg.vocab_size, new_l * self.d_ple))
        self.table = new_tbl

        import copy

        old_gates = list(self.site_gates)
        self.site_gates = nn.ModuleList([copy.deepcopy(old_gates[i]) for i in layer_source_indices])
        self.n_physical_layers = new_l
        self.cfg.n_physical_layers = new_l

    def lookup_all(
        self, token_ids: torch.Tensor, *, visual_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """One fused gather -> `[B, T, n_physical_layers, d_ple]` (zeroed at visual positions)."""
        b_size, t_len = token_ids.shape
        safe_ids = token_ids.clamp(0, self.cfg.vocab_size - 1)
        raw = self.table(safe_ids).view(b_size, t_len, self.n_physical_layers, self.d_ple)
        if visual_mask is not None:
            text_mask = (~visual_mask).to(raw.dtype).unsqueeze(-1).unsqueeze(-1)
            raw = raw * text_mask
        return raw

    def sample_dropout_scale(
        self, device: torch.device, *, apply_dropout: bool
    ) -> float | torch.Tensor:
        p = float(self.cfg.dropout_p)
        if not apply_dropout or p <= 0.0:
            return 1.0
        keep = (torch.rand((), device=device, dtype=torch.float32) >= p).to(torch.float32)
        return keep * (1.0 / (1.0 - p))

    def apply_layer(
        self,
        layer_idx: int,
        h: torch.Tensor,
        ple_all: torch.Tensor,
        *,
        gate_scale: float | torch.Tensor = 1.0,
        visual_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if layer_idx >= len(self.site_gates):
            return h
        text_mask = (~visual_mask) if visual_mask is not None else None
        return h + self.site_gates[layer_idx](
            h,
            ple_all[:, :, layer_idx, :],
            gate_scale=gate_scale,
            token_mask=text_mask,
        )

    def save_safetensors(self, out_dir: str | Path) -> tuple[Path, Path]:
        from safetensors.torch import save_file  # type: ignore[import-not-found]

        dst = Path(out_dir)
        dst.mkdir(parents=True, exist_ok=True)
        wp = dst / "ple.safetensors"
        cp = dst / "ple_config.json"
        sd = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        save_file(sd, str(wp))
        meta = {
            "cfg": asdict(self.cfg),
            "n_rings": self.n_rings,
            "d_ring": self.d_ring,
            "params": sum(v.numel() for v in sd.values()),
        }
        cp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return wp, cp

    @classmethod
    def load_safetensors(
        cls, ckpt_dir: str | Path, *, device: torch.device | str = "cpu"
    ) -> PerLayerEmbeddingBank:
        from safetensors.torch import load_file  # type: ignore[import-not-found]

        root = Path(ckpt_dir)
        meta: dict[str, Any] = json.loads((root / "ple_config.json").read_text(encoding="utf-8"))
        cfg = PLEConfig.from_dict(meta["cfg"])
        bank = cls(cfg=cfg, n_rings=int(meta["n_rings"]), d_ring=int(meta["d_ring"]))
        sd = load_file(str(root / "ple.safetensors"), device="cpu")
        bank.load_state_dict(sd, strict=True)
        return bank.to(device)
