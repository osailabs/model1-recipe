"""Separable, hot-swappable conditional memory (Engram banks) with SafeTensors I/O.

Preserves exact 63-bit causal multi-head prime hashing and ring-isolated `EngramSiteGate`
so pretrained Engram tables load with exact 0.0 numerical parity and support both GPU-hot
and host-CPU offloaded execution.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.seed_v0_cpt.kernels import (
    HAS_TRITON,
    causal_dwconv1d_silu_add,
    engram_dot_gate,
    engram_hash,
    ring_rmsnorm,
)

_HASH_MULTS = (
    0x9E3779B97F4A7C15 & 0x7FFFFFFFFFFFFFFF,
    0xBF58476D1CE4E5B9 & 0x7FFFFFFFFFFFFFFF,
    0x94D049BB133111EB & 0x7FFFFFFFFFFFFFFF,
    0x517CC1B727220A95 & 0x7FFFFFFFFFFFFFFF,
    0x2545F4914F6CDD1D & 0x7FFFFFFFFFFFFFFF,
    0x6C62272E07BB0142 & 0x7FFFFFFFFFFFFFFF,
)


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def _next_prime(n: int) -> int:
    c = max(2, int(n))
    if c % 2 == 0 and c > 2:
        c += 1
    while not _is_prime(c):
        c += 2
    return c


@dataclass
class EngramBankSpec:
    name: str
    ngrams: tuple[tuple[int, ...], ...] = ((0, 1),)
    n_heads: int = 4
    n_buckets: int = 65536
    d_head: int = 16
    dropout_p: float = 0.15
    tier: str = "hot"
    alpha_init: float = 0.25
    conv_kernel: int = 4
    seed_offset: int = 0

    @property
    def total_heads(self) -> int:
        return len(self.ngrams) * self.n_heads

    @property
    def d_bank(self) -> int:
        return self.total_heads * self.d_head

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> EngramBankSpec:
        ngrams = tuple(tuple(int(x) for x in pat) for pat in raw["ngrams"])
        return cls(
            name=str(raw["name"]),
            ngrams=ngrams,
            n_heads=int(raw.get("n_heads", 4)),
            n_buckets=int(raw.get("n_buckets", 65536)),
            d_head=int(raw.get("d_head", 16)),
            dropout_p=float(raw.get("dropout_p", 0.15)),
            tier=str(raw.get("tier", "hot")),
            alpha_init=float(raw.get("alpha_init", 0.25)),
            conv_kernel=int(raw.get("conv_kernel", 4)),
            seed_offset=int(raw.get("seed_offset", 0)),
        )


class EngramSiteGate(nn.Module):
    """Context-gated causal Engram injection site, ring-isolated for zero-shock width growth."""

    def __init__(
        self,
        d_bank: int,
        n_rings: int,
        d_ring: int,
        alpha_init: float = 0.25,
        conv_kernel: int = 4,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_bank = d_bank
        self.n_rings = n_rings
        self.d_ring = d_ring
        self.conv_kernel = conv_kernel
        self.eps = eps

        self.h_norm_w = nn.ParameterList([nn.Parameter(torch.ones(d_ring)) for _ in range(n_rings)])
        self.k_norm_w = nn.ParameterList([nn.Parameter(torch.ones(d_ring)) for _ in range(n_rings)])
        self.u_norm_w = nn.ParameterList([nn.Parameter(torch.ones(d_ring)) for _ in range(n_rings)])

        self.wk_rings = nn.ModuleList()
        self.wv_rings = nn.ModuleList()
        self.dwconv_rings = nn.ModuleList()
        self.gamma_k = nn.ParameterList()
        self.alpha_v = nn.ParameterList()
        self.conv_alpha = nn.ParameterList()

        for c in range(n_rings):
            wk = nn.Linear(d_bank, d_ring, bias=False)
            wv = nn.Linear(d_bank, d_ring, bias=False)
            nn.init.normal_(wk.weight, std=0.02)
            nn.init.normal_(wv.weight, std=0.02)
            conv = nn.Conv1d(d_ring, d_ring, kernel_size=conv_kernel, groups=d_ring, bias=False)
            nn.init.zeros_(conv.weight)
            self.wk_rings.append(wk)
            self.wv_rings.append(wv)
            self.dwconv_rings.append(conv)
            self.gamma_k.append(nn.Parameter(torch.ones(1) if c == 0 else torch.zeros(1)))
            self.alpha_v.append(nn.Parameter(torch.ones(1) if c == 0 else torch.zeros(1)))
            self.conv_alpha.append(nn.Parameter(torch.ones(1) if c == 0 else torch.zeros(1)))

        self.site_alpha = nn.Parameter(torch.full((1,), float(alpha_init), dtype=torch.float32))

    def grow_rings_(self, delta_c: int) -> list[tuple[nn.Parameter, str]]:
        dev = self.wk_rings[0].weight.device
        dt = self.wk_rings[0].weight.dtype
        added: list[tuple[nn.Parameter, str]] = []
        for _ in range(delta_c):
            hw = nn.Parameter(torch.ones(self.d_ring, device=dev, dtype=torch.float32))
            kw = nn.Parameter(torch.ones(self.d_ring, device=dev, dtype=torch.float32))
            uw = nn.Parameter(torch.ones(self.d_ring, device=dev, dtype=torch.float32))
            self.h_norm_w.append(hw)
            self.k_norm_w.append(kw)
            self.u_norm_w.append(uw)

            wk = nn.Linear(self.d_bank, self.d_ring, bias=False).to(device=dev, dtype=dt)
            wv = nn.Linear(self.d_bank, self.d_ring, bias=False).to(device=dev, dtype=dt)
            nn.init.normal_(wk.weight, std=0.02)
            nn.init.normal_(wv.weight, std=0.02)
            conv = nn.Conv1d(
                self.d_ring, self.d_ring, kernel_size=self.conv_kernel, groups=self.d_ring, bias=False
            ).to(device=dev, dtype=dt)
            nn.init.zeros_(conv.weight)
            gk = nn.Parameter(torch.zeros(1, device=dev, dtype=torch.float32))
            av = nn.Parameter(torch.zeros(1, device=dev, dtype=torch.float32))
            ca = nn.Parameter(torch.zeros(1, device=dev, dtype=torch.float32))

            self.wk_rings.append(wk)
            self.wv_rings.append(wv)
            self.dwconv_rings.append(conv)
            self.gamma_k.append(gk)
            self.alpha_v.append(av)
            self.conv_alpha.append(ca)
            added.extend(
                [
                    (hw, "nodecay"),
                    (kw, "nodecay"),
                    (uw, "nodecay"),
                    (wk.weight, "adamw"),
                    (wv.weight, "adamw"),
                    (conv.weight, "adamw"),
                    (gk, "gate"),
                    (av, "gate"),
                    (ca, "gate"),
                ]
            )
        self.n_rings += delta_c
        return added

    def forward(self, h: torch.Tensor, e_bank: torch.Tensor, gate_scale: torch.Tensor) -> torch.Tensor:
        b_size, t_len, _ = h.shape
        e_in = e_bank.to(h.dtype)

        hw = (
            self.h_norm_w[0].unsqueeze(0)
            if self.n_rings == 1
            else torch.stack(list(self.h_norm_w), dim=0)
        )
        hn = ring_rmsnorm(h, hw, self.eps)

        if self.n_rings == 1:
            k_cat = self.wk_rings[0](e_in)
            v_cat = self.wv_rings[0](e_in) * self.alpha_v[0].to(h.dtype)
        else:
            wk_w = torch.cat([m.weight for m in self.wk_rings], dim=0)
            wv_w = torch.cat([m.weight for m in self.wv_rings], dim=0)
            k_cat = F.linear(e_in, wk_w)
            av = torch.cat(list(self.alpha_v), dim=0).to(h.dtype).view(1, 1, self.n_rings, 1)
            v_cat = (
                F.linear(e_in, wv_w).view(b_size, t_len, self.n_rings, self.d_ring) * av
            ).reshape(b_size, t_len, -1)

        kw = (
            self.k_norm_w[0].unsqueeze(0)
            if self.n_rings == 1
            else torch.stack(list(self.k_norm_w), dim=0)
        )
        kn = ring_rmsnorm(k_cat, kw, self.eps)

        gk = (
            self.gamma_k[0]
            if self.n_rings == 1
            else torch.cat(list(self.gamma_k), dim=0)
        )
        u = engram_dot_gate(hn, kn, v_cat, gk, self.d_ring)

        uw = (
            self.u_norm_w[0].unsqueeze(0)
            if self.n_rings == 1
            else torch.stack(list(self.u_norm_w), dim=0)
        )
        un = ring_rmsnorm(u, uw, self.eps)
        cw = (
            self.dwconv_rings[0].weight
            if self.n_rings == 1
            else torch.cat([m.weight for m in self.dwconv_rings], dim=0)
        )
        ca = (
            self.conv_alpha[0]
            if self.n_rings == 1
            else torch.cat(list(self.conv_alpha), dim=0)
        )
        scale = self.site_alpha.float() * gate_scale.float()
        return causal_dwconv1d_silu_add(un, cw, ca, u, scale, self.d_ring)


class EngramBank(nn.Module):
    """Self-contained prime-bucketed Engram conditional memory bank."""

    def __init__(self, spec: EngramBankSpec, n_rings: int, d_ring: int, n_sites: int = 2) -> None:
        super().__init__()
        self.spec = spec
        self.n_rings = n_rings
        self.d_ring = d_ring
        self.n_sites = n_sites
        self.d_bank = spec.d_bank
        self._cpu_offloaded = False

        primes: list[int] = []
        offsets: list[int] = []
        pattern_ids: list[int] = []
        head_seeds: list[int] = []
        cur_off = 0
        cursor = spec.n_buckets
        h_global = 0
        for pi, _pat in enumerate(spec.ngrams):
            for _hi in range(spec.n_heads):
                p = _next_prime(cursor)
                primes.append(p)
                offsets.append(cur_off)
                pattern_ids.append(pi)
                salt = (
                    (spec.seed_offset + 1) * 0x517CC1B7 + (h_global + 1) * 0x9E3779B9
                ) & 0x7FFFFFFF
                head_seeds.append(salt)
                cur_off += p
                cursor = p + 97
                h_global += 1

        self.total_buckets = cur_off
        self.register_buffer("primes", torch.tensor(primes, dtype=torch.int64), persistent=False)
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.int64), persistent=False)
        self.register_buffer(
            "head_seeds", torch.tensor(head_seeds, dtype=torch.int64), persistent=False
        )
        max_pat_len = max(len(pat) for pat in spec.ngrams)
        pat_offs = torch.zeros((len(spec.ngrams), max_pat_len), dtype=torch.int32)
        pat_lens = torch.zeros((len(spec.ngrams),), dtype=torch.int32)
        for pi, pat in enumerate(spec.ngrams):
            pat_lens[pi] = len(pat)
            for s_i, off in enumerate(pat):
                pat_offs[pi, s_i] = int(off)
        self.register_buffer("_pat_offs", pat_offs, persistent=False)
        self.register_buffer("_pat_lens", pat_lens, persistent=False)
        self.register_buffer("_pat_ids", torch.tensor(pattern_ids, dtype=torch.int32), persistent=False)
        self.register_buffer(
            "_hash_mults", torch.tensor(_HASH_MULTS, dtype=torch.int64), persistent=False
        )
        self._pattern_ids = tuple(pattern_ids)
        self._max_offset = max(max(pat) for pat in spec.ngrams)

        self.table = nn.Embedding(self.total_buckets, spec.d_head)
        nn.init.normal_(self.table.weight, std=0.02)

        self.site_gates = nn.ModuleList(
            [
                EngramSiteGate(
                    d_bank=self.d_bank,
                    n_rings=n_rings,
                    d_ring=d_ring,
                    alpha_init=spec.alpha_init,
                    conv_kernel=spec.conv_kernel,
                )
                for _ in range(n_sites)
            ]
        )

    def grow_rings_(self, delta_c: int) -> list[tuple[nn.Parameter, str]]:
        added: list[tuple[nn.Parameter, str]] = []
        for sg in self.site_gates:
            added.extend(sg.grow_rings_(delta_c))
        self.n_rings += delta_c
        return added

    def zero_init_gates_(self) -> None:
        with torch.no_grad():
            for sg in self.site_gates:
                sg.site_alpha.zero_()

    def _compute_hash_indices(self, idx: torch.Tensor) -> torch.Tensor:
        if HAS_TRITON and idx.is_cuda and len(self._pattern_ids) <= 32:
            dev = idx.device
            return engram_hash(
                idx,
                self._pat_offs.to(dev),
                self._pat_lens.to(dev),
                self._pat_ids.to(dev),
                self.primes.to(dev),
                self.offsets.to(dev),
                self.head_seeds.to(dev),
                self._hash_mults.to(dev),
            )
        x64 = idx.to(torch.int64)
        t_len = x64.shape[1]
        shifts: list[torch.Tensor] = [x64]
        for o in range(1, self._max_offset + 1):
            shifts.append(torch.zeros_like(x64) if o >= t_len else F.pad(x64[:, :-o], (o, 0), value=0))

        pat_hashes: list[torch.Tensor] = []
        for pat in self.spec.ngrams:
            acc = torch.zeros_like(x64)
            for slot_i, off in enumerate(pat):
                tok = shifts[off] + 1
                m = _HASH_MULTS[slot_i % len(_HASH_MULTS)]
                acc = acc ^ ((tok * m) & 0x7FFFFFFFFFFFFFFF)
            acc = (acc ^ (acc >> 17)) * _HASH_MULTS[4]
            acc = (acc ^ (acc >> 31)) & 0x7FFFFFFFFFFFFFFF
            pat_hashes.append(acc)

        primes = self.primes.to(idx.device)
        offsets = self.offsets.to(idx.device)
        seeds = self.head_seeds.to(idx.device)
        head_idx_list: list[torch.Tensor] = []
        for h_i, pi in enumerate(self._pattern_ids):
            m_h = _HASH_MULTS[(h_i + 1) % len(_HASH_MULTS)]
            z = ((pat_hashes[pi] ^ seeds[h_i]) * m_h) & 0x7FFFFFFFFFFFFFFF
            z = (z ^ (z >> 23)) & 0x7FFFFFFFFFFFFFFF
            head_idx_list.append(torch.remainder(z, primes[h_i]) + offsets[h_i])
        return torch.stack(head_idx_list, dim=-1)

    def lookup(self, idx: torch.Tensor) -> torch.Tensor:
        h_idx = self._compute_hash_indices(idx)
        b_size, t_len, _ = h_idx.shape
        return self.table(h_idx).reshape(b_size, t_len, self.d_bank)

    def apply_site(
        self, site_idx: int, h: torch.Tensor, e_bank: torch.Tensor, gate_scale: torch.Tensor
    ) -> torch.Tensor:
        return self.site_gates[site_idx](h, e_bank, gate_scale)

    def save_safetensors(self, out_dir: str | Path) -> tuple[Path, Path]:
        from safetensors.torch import save_file  # type: ignore[import-not-found]

        root = Path(out_dir)
        root.mkdir(parents=True, exist_ok=True)
        weights_path = root / f"{self.spec.name}.safetensors"
        meta_path = root / f"{self.spec.name}.json"
        sd = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        save_file(sd, str(weights_path))
        meta = {
            "spec": asdict(self.spec),
            "n_rings": self.n_rings,
            "d_ring": self.d_ring,
            "n_sites": self.n_sites,
            "params": sum(v.numel() for v in sd.values()),
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return weights_path, meta_path

    @classmethod
    def load_safetensors(
        cls,
        meta_path: str | Path,
        device: torch.device | str = "cpu",
    ) -> EngramBank:
        from safetensors.torch import load_file  # type: ignore[import-not-found]

        mp = Path(meta_path)
        meta: dict[str, Any] = json.loads(mp.read_text(encoding="utf-8"))
        spec = EngramBankSpec.from_dict(meta["spec"])
        bank = cls(
            spec=spec,
            n_rings=int(meta["n_rings"]),
            d_ring=int(meta["d_ring"]),
            n_sites=int(meta["n_sites"]),
        )
        wp = mp.with_suffix(".safetensors")
        sd = load_file(str(wp), device="cpu")
        bank.load_state_dict(sd, strict=True)
        return bank.to(device)
