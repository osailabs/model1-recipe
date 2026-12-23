"""Shape-batched Polar Express / NS-5 (Nor)Muon + Fused AdamW + Cautious WD + High-LR Engram Optimizer."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from experiments.seed_v0_cpt.model import SeedV0Model
from model1.kernels.triton import polar_express_triton, symm_poly_gram_triton, symm_xxt_triton


def _batched_newton_schulz_5(grad_batch: torch.Tensor) -> torch.Tensor:
    """Batched 5-step quintic Newton-Schulz orthogonalization using symmetric Gram kernels."""
    transpose = grad_batch.shape[1] > grad_batch.shape[2]
    x = grad_batch.bfloat16() if grad_batch.is_cuda else grad_batch.float()
    if transpose:
        x = x.transpose(1, 2).contiguous()
    norms = x.float().pow(2).sum(dim=(1, 2), keepdim=True).sqrt().to(x.dtype) + 1e-7
    x = x / norms
    for _ in range(5):
        a = symm_xxt_triton(x)
        b = symm_poly_gram_triton(a, -4.7750, 2.0315)
        x = torch.baddbmm(x, b, x, beta=3.4445, alpha=1.0)
    if transpose:
        x = x.transpose(1, 2).contiguous()
    return x.to(grad_batch.dtype)


def _batched_orthogonalize(grad_batch: torch.Tensor, ortho_mode: str) -> torch.Tensor:
    if ortho_mode == "polar_express":
        return polar_express_triton(grad_batch, n_steps=5, safety_factor=1.01)
    if ortho_mode == "ns5":
        return _batched_newton_schulz_5(grad_batch)
    raise ValueError(f"Unsupported ortho_mode={ortho_mode!r}; expected 'polar_express' or 'ns5'")


def _apply_normuon_neuron_norm(
    orth_batch: torch.Tensor,
    v_stack: torch.Tensor,
    *,
    reduce_dim: int,
    beta2: float,
    eps: float = 1e-6,
    min_rel_var: float = 0.10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """NorMuon neuron-wise second-moment normalization with exact Frobenius norm preservation.

    Bounds relative neuron boost to `<= 1 / sqrt(min_rel_var)` (~3.16x at `min_rel_var=0.10`) so
    quiet or newly grown neurons cannot spike and break Polar Express's spectral norm bound.

    Args:
        orth_batch: `[B, M, N]` orthogonalized Polar Express / NS-5 updates.
        v_stack: `[B, M, 1]` (if `reduce_dim == 2`) or `[B, 1, N]` (if `reduce_dim == 1`) EMA buffer.
            Entries <= 0 are treated as uninitialized (Step-1 cold start initializes directly to `v_cur`).
        reduce_dim: axis summed/averaged over (`2` normalizes rows / output neurons of `nn.Linear`,
            `1` normalizes columns / output neurons of transposed `x @ W` expert weights).
    Returns:
        `(normalized_updates [B, M, N], updated_v_stack)`.
    """
    o32 = orth_batch.float()
    v_cur = o32.square().mean(dim=reduce_dim, keepdim=True)
    # Step-1 cold start: where v_stack <= 0, initialize directly to v_cur (exact zero cold-start bias)
    v_init = torch.where(v_stack > 0.0, v_stack, v_cur)
    v_new = v_init.lerp(v_cur, 1.0 - float(beta2))

    # Relative variance floor prevents near-zero rows/cols from exploding by 100x-10000x
    neuron_dim = 1 if reduce_dim == 2 else 2
    v_floor = (v_new.mean(dim=neuron_dim, keepdim=True) * float(min_rel_var)).clamp_min(float(eps))
    o_norm = o32 * torch.rsqrt(torch.maximum(v_new, v_floor))
    orig_fnorm = o32.square().sum(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-8)
    new_fnorm = o_norm.square().sum(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-8)
    o_hat = o_norm * (orig_fnorm / new_fnorm)
    return o_hat, v_new


class BatchedMuonAdamW(torch.optim.Optimizer):
    """Shape-batched Moonlight-scaled (Nor)Muon (Polar Express / NS-5) + Fused AdamW + Cautious WD."""

    def __init__(
        self,
        model: SeedV0Model,
        *,
        lr_muon: float = 9e-4,
        lr_adamw: float = 4.5e-4,
        weight_decay: float = 0.01,
        gate_mult: float = 4.0,
        engram_lr_mult: float = 4.0,
        router_lr_mult: float = 1.0,
        ortho_mode: str = "polar_express",
        cautious_wd: bool = False,
        use_normuon: bool = False,
        normuon_beta2: float = 0.95,
    ) -> None:
        if ortho_mode not in ("polar_express", "ns5"):
            raise ValueError(f"Unsupported ortho_mode={ortho_mode!r}")
        self.ortho_mode = str(ortho_mode)
        self.cautious_wd = bool(cautious_wd)
        self.use_normuon = bool(use_normuon)
        self.normuon_beta2 = float(normuon_beta2)
        muon_2d: list[nn.Parameter] = []
        muon_exp_uv: list[nn.Parameter] = []
        muon_exp_o: list[nn.Parameter] = []
        adam_decay: list[nn.Parameter] = []
        adam_nodecay: list[nn.Parameter] = []
        adam_gates: list[nn.Parameter] = []
        adam_engram: list[nn.Parameter] = []
        adam_router: list[nn.Parameter] = []

        gate_tokens = (
            "alpha_",
            "head_alphas",
            "emb_v_alphas",
            "head_v_alphas",
            "chunk_alphas",
            "in_alphas",
            "group_alphas",
            "gated_alphas",
            "gamma_rings",
            "site_alpha",
            "gamma_k",
            "alpha_v",
            "conv_alpha",
            "step_emb_alphas",
            "pre_add_alphas",
            "attn_scales",
            "moe_scales",
            "pin4_c_ref",
            "pin4_c_odd",
            "x0_alphas",
            "backout_alphas",
            "mhc_alpha",
            "mhc_dyn_alpha",
            "diff_lambda",
            "canon_b_alpha",
            "canon_d_alphas",
            "loc_canon_alpha",
            "tau_surp",
        )

        for nm, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if (
                nm.startswith("engram_banks.") or nm.startswith("ple_bank.")
            ) and nm.endswith(".table.weight"):
                adam_engram.append(p)
            elif (
                "router_beta" in nm
                or "v_res_logit" in nm
                or "k_res_logit" in nm
                or "pin4_v_rings" in nm
                or "pin4_w_rings" in nm
                or "b_gate" in nm
                or "b_out_gate" in nm
                or "b_bnd_bias" in nm
                or "c_bos" in nm
                or "m_logits" in nm
                or "A_log" in nm
                or "dt_bias" in nm
                or "beta_bias" in nm
                or "o_norm" in nm
                or "c_norm" in nm
                or "c_pred_norm" in nm
                or "c_kv_norm" in nm
                or "c_h2_norm" in nm
                or "plan_q_norm" in nm
                or "ncm_router_norm" in nm
            ):
                adam_nodecay.append(p)
            elif any(tok in nm for tok in gate_tokens):
                adam_gates.append(p)
            elif nm.endswith(".w_uv") and (".experts." in nm or ".gated_experts." in nm):
                muon_exp_uv.append(p)
            elif nm.endswith(".w_o") and (".experts." in nm or ".gated_experts." in nm):
                muon_exp_o.append(p)
            elif (
                nm.startswith("block_layers.")
                and p.ndim == 2
                and "router_rings" not in nm
                and "w_ncm_router" not in nm
                and ".mhc." not in nm
            ):
                muon_2d.append(p)
            elif "router_rings" in nm or "w_ncm_router" in nm:
                adam_router.append(p)
            elif p.ndim >= 2:
                adam_decay.append(p)
            else:
                adam_nodecay.append(p)

        groups = [
            {
                "params": muon_2d,
                "kind": "muon_2d",
                "tag": "muon",
                "lr": lr_muon,
                "base_lr": lr_muon,
                "momentum": 0.95,
                "weight_decay": weight_decay,
            },
            {
                "params": muon_exp_uv,
                "kind": "muon_exp_uv",
                "tag": "muon_exp_uv",
                "lr": lr_muon,
                "base_lr": lr_muon,
                "momentum": 0.95,
                "weight_decay": weight_decay,
            },
            {
                "params": muon_exp_o,
                "kind": "muon_exp_o",
                "tag": "muon_exp_o",
                "lr": lr_muon,
                "base_lr": lr_muon,
                "momentum": 0.95,
                "weight_decay": weight_decay,
            },
            {
                "params": adam_decay,
                "kind": "adamw",
                "tag": "adamw",
                "lr": lr_adamw,
                "base_lr": lr_adamw,
                "betas": (0.9, 0.95),
                "eps": 1e-8,
                "weight_decay": weight_decay,
            },
            {
                "params": adam_nodecay,
                "kind": "adamw",
                "tag": "nodecay",
                "lr": lr_adamw,
                "base_lr": lr_adamw,
                "betas": (0.9, 0.95),
                "eps": 1e-8,
                "weight_decay": 0.0,
            },
            {
                "params": adam_gates,
                "kind": "adamw",
                "tag": "gate",
                "lr": lr_adamw * gate_mult,
                "base_lr": lr_adamw * gate_mult,
                "betas": (0.9, 0.95),
                "eps": 1e-8,
                "weight_decay": 0.0,
            },
            {
                "params": adam_engram,
                "kind": "adamw",
                "tag": "engram_table",
                "lr": lr_adamw * engram_lr_mult,
                "base_lr": lr_adamw * engram_lr_mult,
                "betas": (0.9, 0.95),
                "eps": 1e-8,
                "weight_decay": 0.0,
            },
            {
                "params": adam_router,
                "kind": "adamw",
                "tag": "router",
                "lr": lr_adamw * router_lr_mult,
                "base_lr": lr_adamw * router_lr_mult,
                "betas": (0.9, 0.95),
                "eps": 1e-8,
                "weight_decay": weight_decay,
            },
        ]
        super().__init__(groups, {})

    def set_lr_scale(self, scale: float) -> None:
        for pg in self.param_groups:
            pg["lr"] = float(pg["base_lr"]) * float(scale)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = closure() if closure is not None else None
        for pg in self.param_groups:
            kind = pg["kind"]
            lr = float(pg["lr"])
            wd = float(pg["weight_decay"])
            if kind in ("muon_2d", "muon_exp_uv", "muon_exp_o"):
                beta = float(pg["momentum"])
                ps_all: list[torch.Tensor] = []
                gs_f32: list[torch.Tensor] = []
                bufs_all: list[torch.Tensor] = []
                for p in pg["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(g, dtype=torch.float32)
                    ps_all.append(p)
                    gs_f32.append(g if g.dtype == torch.float32 else g.float())
                    bufs_all.append(st["buf"])
                if not ps_all:
                    continue

                # Vectorized multi-tensor Nesterov momentum (collapses ~300 launches -> 3!)
                torch._foreach_mul_(bufs_all, beta)
                torch._foreach_add_(bufs_all, gs_f32)
                us_in = torch._foreach_add(gs_f32, bufs_all, alpha=beta)

                buckets: dict[
                    tuple[int, int, torch.device, torch.dtype], list[tuple[torch.Tensor, torch.Tensor]]
                ] = {}
                for p, u_in in zip(ps_all, us_in, strict=True):
                    buckets.setdefault((u_in.shape[0], u_in.shape[1], p.device, p.dtype), []).append(
                        (p, u_in)
                    )
                for (m_dim, n_dim, _dev, p_dtype), items in buckets.items():
                    ps = [p for p, _ in items]
                    if kind == "muon_exp_uv":
                        d_exp = n_dim // 2
                        scale = 0.2 * math.sqrt(float(max(m_dim, d_exp)))
                        n_items = len(items)
                        u_stack = torch.stack([u for _, u in items], dim=0)
                        g_stack = (
                            u_stack.view(n_items, m_dim, 2, d_exp)
                            .transpose(1, 2)
                            .reshape(n_items * 2, m_dim, d_exp)
                            .contiguous()
                        )
                        u2_flat = _batched_orthogonalize(g_stack, self.ortho_mode)
                        if self.use_normuon:
                            v_shape = (2, 1, d_exp)
                            v_list: list[torch.Tensor] = []
                            for p in ps:
                                st_p = self.state[p]
                                if "normuon_v" not in st_p or st_p["normuon_v"].shape != v_shape:
                                    st_p["normuon_v"] = torch.zeros(
                                        v_shape, device=p.device, dtype=torch.float32
                                    )
                                v_list.append(st_p["normuon_v"])
                            v_stack = torch.cat(v_list, dim=0)
                            u2_flat, v_new = _apply_normuon_neuron_norm(
                                u2_flat,
                                v_stack,
                                reduce_dim=1,
                                beta2=self.normuon_beta2,
                            )
                            torch._foreach_copy_(v_list, list(v_new.view(n_items, 2, 1, d_exp).unbind(0)))
                        u2_cat = (
                            u2_flat.view(n_items, 2, m_dim, d_exp)
                            .transpose(1, 2)
                            .reshape(n_items, m_dim, n_dim)
                            .to(p_dtype)
                        )
                        us = list(u2_cat.unbind(0))
                    else:
                        scale = 0.2 * math.sqrt(float(max(m_dim, n_dim)))
                        u_orth = _batched_orthogonalize(
                            torch.stack([u for _, u in items], dim=0), self.ortho_mode
                        )
                        if self.use_normuon:
                            # nn.Linear [out, in] -> normalize rows (reduce_dim=2);
                            # transposed ExpertLeaf w_o [d_exp, d_in] -> normalize cols (reduce_dim=1)
                            reduce_dim = 2 if kind == "muon_2d" else 1
                            v_shape_2d = (m_dim, 1) if reduce_dim == 2 else (1, n_dim)
                            v_list_2d: list[torch.Tensor] = []
                            for p in ps:
                                st_p = self.state[p]
                                if "normuon_v" not in st_p or st_p["normuon_v"].shape != v_shape_2d:
                                    st_p["normuon_v"] = torch.zeros(
                                        v_shape_2d, device=p.device, dtype=torch.float32
                                    )
                                v_list_2d.append(st_p["normuon_v"])
                            v_stack_2d = torch.stack(v_list_2d, dim=0)
                            u_orth, v_new_2d = _apply_normuon_neuron_norm(
                                u_orth,
                                v_stack_2d,
                                reduce_dim=reduce_dim,
                                beta2=self.normuon_beta2,
                            )
                            torch._foreach_copy_(v_list_2d, list(v_new_2d.unbind(0)))
                        us = list(u_orth.to(p_dtype).unbind(0))
                    if wd != 0.0:
                        if self.cautious_wd:
                            # Pure multi-tensor Cautious WD: sign(u * p).clamp_min(0) == 1[u * p > 0]
                            masks = torch._foreach_mul(ps, us)
                            torch._foreach_sign_(masks)
                            torch._foreach_clamp_min_(masks, 0.0)
                            torch._foreach_mul_(masks, ps)
                            torch._foreach_add_(ps, masks, alpha=-lr * wd)
                        else:
                            torch._foreach_mul_(ps, 1.0 - lr * wd)
                    torch._foreach_add_(ps, us, alpha=-lr * scale)
            else:
                b1, b2 = pg["betas"]
                eps = float(pg["eps"])
                cuda_buckets: dict[
                    tuple[torch.device, torch.dtype],
                    tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]],
                ] = {}
                cpu_items: list[torch.Tensor] = []
                for p in pg["params"]:
                    if p.grad is None:
                        continue
                    if p.is_cuda and hasattr(torch, "_fused_adamw_"):
                        st = self.state[p]
                        if "step_t" not in st:
                            st["step_t"] = torch.zeros((), device=p.device, dtype=torch.float32)
                            st["exp_avg"] = torch.zeros_like(p)
                            st["exp_avg_sq"] = torch.zeros_like(p)
                        key = (p.device, p.dtype)
                        bkt = cuda_buckets.setdefault(key, ([], [], [], [], []))
                        bkt[0].append(p)
                        bkt[1].append(p.grad.to(p.dtype))
                        bkt[2].append(st["exp_avg"])
                        bkt[3].append(st["exp_avg_sq"])
                        bkt[4].append(st["step_t"])
                    else:
                        cpu_items.append(p)

                for ps_b, gs_b, ms_b, vs_b, steps_b in cuda_buckets.values():
                    # torch._fused_adamw_ expects 1-indexed state_steps (0 -> 1 - beta^0 == 0 -> NaN!)
                    torch._foreach_add_(steps_b, 1.0)
                    fused_wd = 0.0 if (self.cautious_wd and wd != 0.0) else wd
                    torch._fused_adamw_(
                        ps_b,
                        gs_b,
                        ms_b,
                        vs_b,
                        [],
                        steps_b,
                        amsgrad=False,
                        lr=lr,
                        beta1=b1,
                        beta2=b2,
                        weight_decay=fused_wd,
                        eps=eps,
                        maximize=False,
                    )
                    if self.cautious_wd and wd != 0.0:
                        # sign(adam_update * p) == sign(exp_avg * p) since denom > 0 strictly
                        masks = torch._foreach_mul(ps_b, ms_b)
                        torch._foreach_sign_(masks)
                        torch._foreach_clamp_min_(masks, 0.0)
                        torch._foreach_mul_(masks, ps_b)
                        torch._foreach_add_(ps_b, masks, alpha=-lr * wd)

                for p in cpu_items:
                    assert p.grad is not None
                    g = p.grad.float()
                    st = self.state[p]
                    if "step" not in st:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(g)
                        st["exp_avg_sq"] = torch.zeros_like(g)
                    st["step"] += 1
                    m = st["exp_avg"]
                    v = st["exp_avg_sq"]
                    m.mul_(b1).add_(g, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    bc1 = 1.0 - b1 ** st["step"]
                    bc2 = 1.0 - b2 ** st["step"]
                    denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                    step_size = lr / bc1
                    upd = (m / denom).to(p.dtype)
                    if wd != 0.0:
                        if self.cautious_wd:
                            p.add_(p * (upd * p > 0).to(p.dtype), alpha=-lr * wd)
                        else:
                            p.mul_(1.0 - lr * wd)
                    p.add_(upd, alpha=-step_size)
        return loss
