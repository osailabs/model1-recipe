"""Self-distillation healing for pruned trainable BF16 `Inkling-2-3.6B-Base` (`26.1B -> 3.6B`).

Recovers post-pruning perplexity & reasoning accuracy while preserving a 100% clean, un-quantized,
trainable BF16 `Inkling2LoopForCausalLM` Hugging Face checkpoint:
  - `--mode online`: live frozen 26.1B teacher Top-64 KL + CE distillation.
      * On 96GB RTX PRO 6000 (`free_vram < 60 GB`): uses `StochasticBF16FactoredAdamW` (BF16 1st
        moment + factored FP32 2nd moment + exact IEEE-754 stochastic rounding on BF16 weights ->
        only ~7.4 GB optimizer VRAM, zero vanishing small-LR updates, full Adam momentum!).
      * On 141GB H200 or `--mode ce` (`free_vram >= 60 GB`): uses full FP32 Master-Weight AdamW.
  - `--mode ce`: fast student-only continued pretraining on 4-domain Tier-S OSAI data (~32 GB VRAM).
  - DeepSeek-V3 auxiliary-loss-free router bias balancing (`e_score_correction_bias`) updates after
    every optimizer step so all kept experts stay active & balanced without distorting gradients.
  - Logs structured `train_metrics.jsonl` + `heal_report.json` ready for ReiShI S3 archival & ingest.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import types
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopForCausalLM,
    eager_attention_forward,
)

from experiments.inkling2_prune.reap_prune_inkling2 import (
    INKLING_MODEL,
    INKLING_REV,
    evaluate_4domain_ppl,
    verify_trainable_backward,
)


def _copy_fp32_to_bf16_sr_(dst_bf16: torch.Tensor, src_fp32: torch.Tensor) -> None:
    """Exact unbiased IEEE-754 stochastic rounding from finite FP32 -> BF16 (sign-magnitude safe)."""
    x_i32 = src_fp32.view(torch.int32)
    rand_u16 = torch.randint(0, 65536, x_i32.shape, device=x_i32.device, dtype=torch.int32)
    r_i32 = (x_i32 + rand_u16) & (-65536)
    dst_bf16.copy_(r_i32.view(torch.float32).to(torch.bfloat16))


class StochasticBF16FactoredAdamW:
    """Low-VRAM AdamW (~7.4 GB for 3.6B params) with zero BF16 underflow.

    - BF16 params: BF16 1st moment `m` + factored FP32 2nd moment (`v_r`, `v_c`) for >=2D tensors
      (full FP32 `v` for 1D tensors) + exact IEEE-754 stochastic rounding into BF16 weights.
    - FP32 params (routers, convs, attn_res, message_gates): exact standard FP32 AdamW.
    """

    def __init__(
        self,
        param_groups: list[dict[str, Any]],
        *,
        betas: tuple[float, float] = (0.9, 0.95),
        weight_decay: float = 0.01,
        eps: float = 1e-8,
    ) -> None:
        self.param_groups: list[dict[str, Any]] = [
            {**pg, "params": [p for p in pg["params"] if p.requires_grad]} for pg in param_groups
        ]
        self.betas = betas
        self.weight_decay = weight_decay
        self.eps = eps
        self.state: dict[int, dict[str, Any]] = {}
        self.step_num = 0

    def zero_grad(self, set_to_none: bool = True) -> None:
        for pg in self.param_groups:
            for p in pg["params"]:
                if set_to_none:
                    p.grad = None
                elif p.grad is not None:
                    p.grad.zero_()

    @torch.no_grad()
    def step(self) -> None:
        self.step_num += 1
        b1, b2 = self.betas
        bc1 = 1.0 - b1**self.step_num
        bc2 = 1.0 - b2**self.step_num

        for pg in self.param_groups:
            lr = float(pg["lr"])
            for p in pg["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                pid = id(p)
                st = self.state.get(pid)
                is_bf16 = p.dtype == torch.bfloat16
                use_factored = is_bf16 and p.ndim >= 2 and p.numel() >= 4096

                if st is None:
                    st = {}
                    st["m"] = torch.zeros_like(p, dtype=torch.bfloat16 if is_bf16 else torch.float32)
                    if use_factored:
                        # Factor over the last two dimensions (works cleanly for 2D [M,N] and 3D [E,M,N] MoE!)
                        st["v_r"] = torch.zeros(p.shape[:-1], device=p.device, dtype=torch.float32)
                        st["v_c"] = torch.zeros((*p.shape[:-2], p.shape[-1]), device=p.device, dtype=torch.float32)
                    else:
                        st["v"] = torch.zeros_like(p, dtype=torch.float32)
                    self.state[pid] = st

                # Update 1st moment in FP32, store back cleanly
                m_f = st["m"].float().mul_(b1).add_(g, alpha=1.0 - b1)
                if is_bf16:
                    _copy_fp32_to_bf16_sr_(st["m"], m_f)
                else:
                    st["m"].copy_(m_f)

                # Update 2nd moment (factored FP32 for large BF16 matrices/MoE, exact FP32 otherwise)
                g2 = g.square()
                if use_factored:
                    vr = st["v_r"].mul_(b2).add_(g2.mean(dim=-1), alpha=1.0 - b2)
                    vc = st["v_c"].mul_(b2).add_(g2.mean(dim=-2), alpha=1.0 - b2)
                    v_mean = vr.mean(dim=-1, keepdim=True).clamp(min=1e-12)
                    v_est = (vr.unsqueeze(-1) * vc.unsqueeze(-2)) / v_mean.unsqueeze(-1)
                    denom = (v_est / bc2).sqrt_().add_(self.eps)
                else:
                    v = st["v"].mul_(b2).add_(g2, alpha=1.0 - b2)
                    denom = (v / bc2).sqrt_().add_(self.eps)

                update = (m_f / bc1).div_(denom)
                wd = self.weight_decay if p.ndim >= 2 else 0.0
                w_f = p.float()
                if wd > 0.0:
                    w_f.mul_(1.0 - lr * wd)
                w_f.add_(update, alpha=-lr)

                if is_bf16:
                    _copy_fp32_to_bf16_sr_(p.data, w_f)
                else:
                    p.data.copy_(w_f)


class MasterFP32AdamW:
    """Full FP32 master-weight AdamW wrapper (used on H200 / CE mode when free VRAM >= 60 GB)."""

    def __init__(
        self,
        param_groups: list[dict[str, Any]],
        *,
        betas: tuple[float, float] = (0.9, 0.95),
        weight_decay: float = 0.01,
    ) -> None:
        self._pairs: list[tuple[nn.Parameter, nn.Parameter]] = []
        opt_groups: list[dict[str, Any]] = []
        for pg in param_groups:
            lr_g = float(pg["lr"])
            lr_mult = float(pg.get("lr_mult", 1.0))
            decay_m: list[nn.Parameter] = []
            nodecay_m: list[nn.Parameter] = []
            for p in pg["params"]:
                if not p.requires_grad:
                    continue
                mp = nn.Parameter(p.detach().float().clone())
                self._pairs.append((p, mp))
                if p.ndim >= 2:
                    decay_m.append(mp)
                else:
                    nodecay_m.append(mp)
            if decay_m:
                opt_groups.append({"params": decay_m, "lr": lr_g, "lr_mult": lr_mult, "weight_decay": weight_decay})
            if nodecay_m:
                opt_groups.append({"params": nodecay_m, "lr": lr_g, "lr_mult": lr_mult, "weight_decay": 0.0})
        self._opt = torch.optim.AdamW(
            opt_groups,
            betas=betas,
            fused=torch.cuda.is_available(),
        )
        self.param_groups = self._opt.param_groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p, mp in self._pairs:
            if set_to_none:
                p.grad = None
                mp.grad = None
            else:
                if p.grad is not None:
                    p.grad.zero_()
                if mp.grad is not None:
                    mp.grad.zero_()

    @torch.no_grad()
    def step(self) -> None:
        for p, mp in self._pairs:
            if p.grad is not None:
                mp.grad = p.grad.float()
        self._opt.step()
        for p, mp in self._pairs:
            p.data.copy_(mp.data.to(dtype=p.dtype))


class AuxFreeRouterBalancer:
    """DeepSeek-V3 auxiliary-loss-free load balancer via `e_score_correction_bias` updates."""

    def __init__(self, model: Inkling2LoopForCausalLM, *, gamma: float = 1e-3, device: str = "cuda") -> None:
        self.model = model
        self.gamma = gamma
        self.n_layers = int(model.config.num_hidden_layers)
        self.n_experts = int(model.config.n_routed_experts)
        self.counts = torch.zeros((self.n_layers, self.n_experts), dtype=torch.float64, device=device)
        self._hooks: list[Any] = []
        for l_idx in range(self.n_layers):
            self._hooks.append(model.model.layers[l_idx].mlp.gate.register_forward_hook(self._make_hook(l_idx)))

    def _make_hook(self, l_idx: int) -> Any:
        n_exp = self.n_experts

        def _hook(_mod: nn.Module, _inp: tuple[torch.Tensor, ...], out: tuple[torch.Tensor, ...]) -> None:
            if not self.model.training:
                return
            sel = out[2].reshape(-1)
            bc = torch.bincount(sel, minlength=n_exp).to(dtype=torch.float64)
            self.counts[l_idx] += bc

        return _hook

    @torch.no_grad()
    def update_biases(self) -> dict[str, float]:
        """Nudge each layer's `e_score_correction_bias` toward uniform expert utilization."""
        tot = self.counts.sum(dim=-1, keepdim=True)
        valid = tot.squeeze(-1) > 0
        min_share = 1.0
        max_share = 0.0
        active_sum = 0.0
        n_valid = 0
        if valid.any():
            shares = self.counts / tot.clamp(min=1.0)
            target = 1.0 / self.n_experts
            for l_idx in range(self.n_layers):
                if not bool(valid[l_idx].item()):
                    continue
                n_valid += 1
                sh = shares[l_idx]
                min_share = min(min_share, float(sh.min().item()))
                max_share = max(max_share, float(sh.max().item()))
                active_sum += float((self.counts[l_idx] > 0).sum().item())
                if self.gamma > 0.0:
                    delta = torch.sign(target - sh).to(dtype=torch.float32) * self.gamma
                    self.model.model.layers[l_idx].mlp.gate.e_score_correction_bias.add_(delta)
        self.counts.zero_()
        return {
            "active_exp_mean": round(active_sum / max(1, n_valid), 2),
            "min_exp_share": round(min_share if n_valid else 0.0, 4),
            "max_exp_share": round(max_share if n_valid else 0.0, 4),
        }

    def close(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


_FLEX_CACHE: dict[tuple[int, str], tuple[Any, Any]] = {}


def enable_inkling2_fast_kernels(
    model: Inkling2LoopForCausalLM,
    *,
    seq_len: int = 1024,
    compile_experts: bool = True,
) -> None:
    """Enable exact Flash-style FlexAttention + closed-form sink scaling + compiled MoE experts.

    Replaces Inkling-2's unfused O(T^2) eager attention + relative-position gather with PyTorch's
    fused `flex_attention` (enable_gqa=True, causal block_mask, return_lse=True) and exact closed-form
    per-token sink scaling `out * sigmoid(lse - sink)`, plus in-place `.compile()` on MoE experts
    (preserving exact `state_dict` keys for `save_pretrained`).
    """
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention

    device = next(model.parameters()).device
    if device.type != "cuda":
        return

    cache_key = (seq_len, str(device))
    if cache_key not in _FLEX_CACHE:
        bmask = create_block_mask(
            lambda b, h, q_idx, kv_idx: q_idx >= kv_idx,
            B=None,
            H=None,
            Q_LEN=seq_len,
            KV_LEN=seq_len,
            device=device,
        )
        flex_c = torch.compile(flex_attention)
        _FLEX_CACHE[cache_key] = (bmask, flex_c)
    bmask, flex_c = _FLEX_CACHE[cache_key]

    # Register exact FlexAttention + closed-form sink handler for fixed seq_len (falls back to eager otherwise)
    def inkling2_flex_attention(
        module: nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        scaling: float,
        dropout: float = 0.0,
        position_bias: torch.Tensor | None = None,
        sinks: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if (
            query.shape[2] == seq_len
            and key.shape[2] == seq_len
            and position_bias is not None
            and sinks is not None
            and dropout == 0.0
        ):
            rel_logits = position_bias  # [B, H, T, rel_extent] directly from fast rpb.forward!
            max_d = int(rel_logits.shape[-1]) - 1

            def smod(score: torch.Tensor, b: Any, h: Any, q_idx: Any, kv_idx: Any) -> torch.Tensor:
                dist = (q_idx - kv_idx).clamp(0, max_d)
                return score + rel_logits[b, h, q_idx, dist]

            out, lse = flex_c(
                query,
                key,
                value,
                score_mod=smod,
                block_mask=bmask,
                scale=scaling,
                enable_gqa=True,
                return_lse=True,
            )
            gate = torch.sigmoid(lse.float() - sinks.squeeze(-1).float()).unsqueeze(-1)
            out = (out.float() * gate).to(query.dtype).transpose(1, 2).contiguous()
            return out, None
        return eager_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling=scaling,
            dropout=dropout,
            position_bias=position_bias,
            sinks=sinks,
            **kwargs,
        )

    ALL_ATTENTION_FUNCTIONS["inkling2_flex"] = inkling2_flex_attention
    model.config._attn_implementation = "inkling2_flex"

    # Patch each layer's relative_position_bias to skip O(T^2) gather/masked_fill at seq_len (flex score_mod indexes directly!)
    for layer in model.model.layers:
        rpb = layer.self_attn.relative_position_bias
        orig_rpb_fwd = rpb.forward

        def _make_fast_rpb(orig_fn: Any) -> Any:
            def _fast_rpb(
                self_rpb: nn.Module,
                hidden_states: torch.Tensor,
                relative_distance: torch.Tensor,
                position_ids: torch.Tensor,
            ) -> torch.Tensor:
                if (
                    hidden_states.shape[1] == seq_len
                    and relative_distance.shape[-1] == seq_len
                    and getattr(model.config, "_attn_implementation", None) == "inkling2_flex"
                ):
                    rs = self_rpb.linear(hidden_states).view(*hidden_states.shape[:-1], self_rpb.num_heads, -1)
                    rs = self_rpb.norm(rs, position_ids)
                    return (rs @ self_rpb.proj).transpose(1, 2).contiguous()
                return orig_fn(hidden_states, relative_distance, position_ids)

            return _fast_rpb

        rpb.forward = types.MethodType(_make_fast_rpb(orig_rpb_fwd), rpb)
        if compile_experts:
            # In-place compile preserves exact state_dict keys (zero `_orig_mod.` prefix!)
            layer.mlp.experts.compile()


def _chunked_kl_ce_backward(
    student: Inkling2LoopForCausalLM,
    s_hidden: torch.Tensor,
    targets: torch.Tensor,
    t_hidden: torch.Tensor | None,
    teacher: Inkling2LoopForCausalLM | None,
    *,
    grad_accum: int,
    kl_alpha: float = 0.70,
    kl_temp: float = 1.5,
    top_k: int = 64,
    slice_t: int = 256,
) -> tuple[float, float, float]:
    """Exact chunked-backward Top-K KL + CE over 200K vocab (<1.5 GB peak logits instead of ~16 GB!).

    Backpropagates each `slice_t` chunk through `lm_head` + `logit_softcap` immediately so the
    200K-vocab FP32 logit graph is freed before the next slice allocates, then runs a single
    `s_hidden.backward(d_hidden)` through the 48-layer looped trunk (100% mathematically identical!).
    """
    t_len = s_hidden.shape[1]
    n_slices = (t_len + slice_t - 1) // slice_t
    scale = 1.0 / (n_slices * grad_accum)
    d_hidden = torch.empty_like(s_hidden)
    loss_acc = 0.0
    ce_acc = 0.0
    kl_acc = 0.0

    for c0 in range(0, t_len, slice_t):
        c1 = min(t_len, c0 + slice_t)
        h_c = s_hidden[:, c0:c1, :].detach().requires_grad_(True)
        s_logits = student.logit_softcap(student.lm_head(h_c).float())
        tgt_c = targets[:, c0:c1]
        ce = F.cross_entropy(s_logits.reshape(-1, s_logits.size(-1)), tgt_c.reshape(-1))
        ce_acc += float(ce.detach().item())

        if teacher is not None and t_hidden is not None and kl_alpha > 0.0:
            with torch.no_grad():
                # Softcap tanh(x/30)*30 is strictly monotonic -> topk in BF16 gives identical top-64 indices at 2x less HBM!
                t_logits_bf = teacher.lm_head(t_hidden[:, c0:c1, :])
                t_top_bf, t_top_i = torch.topk(t_logits_bf, k=top_k, dim=-1)
                t_top_v = teacher.logit_softcap(t_top_bf.float())
                t_probs = F.softmax(t_top_v / kl_temp, dim=-1)
                t_logp = torch.log(t_probs.clamp(min=1e-9))
                del t_logits_bf, t_top_bf, t_top_v
            s_top_v = s_logits.gather(-1, t_top_i)
            s_logp = F.log_softmax(s_top_v / kl_temp, dim=-1)
            kl = (t_probs * (t_logp - s_logp)).sum(dim=-1).mean() * (kl_temp * kl_temp)
            kl_acc += float(kl.detach().item())
            chunk_loss = (1.0 - kl_alpha) * ce + kl_alpha * kl
        else:
            chunk_loss = ce

        loss_acc += float(chunk_loss.detach().item())
        (chunk_loss * scale).backward()
        assert h_c.grad is not None
        d_hidden[:, c0:c1, :] = h_c.grad
        del h_c, s_logits, ce, chunk_loss

    s_hidden.backward(d_hidden)
    return loss_acc / n_slices, ce_acc / n_slices, kl_acc / n_slices


def main() -> None:
    ap = argparse.ArgumentParser(description="Heal pruned trainable BF16 Inkling-2-3.6B-Base via KL+CE distillation")
    ap.add_argument("--work-dir", type=Path, default=Path("/teamspace/studios/this_studio/inkling2_prune_work"))
    ap.add_argument("--student-ckpt", type=Path, required=True, help="Path to pruned BF16 Inkling2LoopForCausalLM dir")
    ap.add_argument(
        "--out-dir", type=Path, default=Path("/teamspace/studios/this_studio/inkling2_prune_work/healed_3.6b")
    )
    ap.add_argument("--mode", choices=("online", "ce"), default="online", help="online=26B KL+CE | ce=student-only CE")
    ap.add_argument("--target-tokens-m", type=float, default=20.0, help="Healing token budget in millions")
    ap.add_argument("--micro-bs", type=int, default=2, help="Microbatch sequences (1024 tok each)")
    ap.add_argument("--grad-accum", type=int, default=16, help="Grad accumulation steps (2x16x1024 = 32,768 tok/step)")
    ap.add_argument("--lr", type=float, default=2.0e-4, help="Peak healing LR for pruned MoE experts & routers")
    ap.add_argument("--lr-backbone-mult", type=float, default=0.5, help="LR multiplier for untouched shared backbone")
    ap.add_argument("--kl-alpha", type=float, default=0.70, help="KL vs CE blend in online mode")
    ap.add_argument("--kl-temp", type=float, default=1.5)
    ap.add_argument("--router-bias-gamma", type=float, default=1e-3, help="DeepSeek-V3 aux-free router balance gamma")
    ap.add_argument("--grad-ckpt", action="store_true", help="Enable activation checkpointing (recommended on 96GB)")
    ap.add_argument("--no-fast-kernels", action="store_true", help="Disable FlexAttention+sink & compiled MoE speedup")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=250, help="Save rolling best/latest HF checkpoint every N steps")
    ap.add_argument("--publish-repo", type=str, default="", help="Optional HF repo ID to publish healed checkpoint")
    ap.add_argument("--private", action="store_true", help="Keep HF upload private if --publish-repo is set")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    experts_impl = "grouped_mm" if device == "cuda" else "eager"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = args.work_dir / "data"

    heal_d = torch.load(data_dir / "heal_tokens.pt", weights_only=False)
    val_d = torch.load(data_dir / "val_tokens.pt", weights_only=False)
    heal_tokens: torch.Tensor = heal_d["tokens"]  # [N, 1024]
    val_by_dom: dict[str, torch.Tensor] = val_d["by_domain"]
    seq_len = int(heal_d["seq_len"])

    print(f"Loading pruned trainable BF16 student from {args.student_ckpt} ...", flush=True)
    student = Inkling2LoopForCausalLM.from_pretrained(
        args.student_ckpt,
        dtype=torch.bfloat16,
        device_map=device,
        experts_implementation=experts_impl,
    )
    if args.grad_ckpt:
        if hasattr(student, "activation_checkpointing_enable"):
            student.activation_checkpointing_enable()
        else:
            student.gradient_checkpointing_enable()
        print("  Enabled student activation checkpointing", flush=True)

    teacher: Inkling2LoopForCausalLM | None = None
    if args.mode == "online":
        print(f"Loading frozen 26.1B teacher {INKLING_MODEL}@{INKLING_REV[:10]} for online KL+CE ...", flush=True)
        teacher = Inkling2LoopForCausalLM.from_pretrained(
            INKLING_MODEL,
            revision=INKLING_REV,
            dtype=torch.bfloat16,
            device_map=device,
            experts_implementation=experts_impl,
            token=token,
        )
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    if device == "cuda" and not args.no_fast_kernels:
        print("Enabling Inkling-2 FlexAttention+Sink + compiled MoE experts on student & teacher ...", flush=True)
        enable_inkling2_fast_kernels(student, seq_len=seq_len, compile_experts=True)
        if teacher is not None:
            enable_inkling2_fast_kernels(teacher, seq_len=seq_len, compile_experts=True)

    # Differential LR groups: full LR on pruned MoE experts & routers, gentler LR on untouched 26B shared backbone
    moe_params: list[nn.Parameter] = []
    bb_params: list[nn.Parameter] = []
    for name, p in student.named_parameters():
        if not p.requires_grad:
            continue
        if ".mlp." in name:
            moe_params.append(p)
        else:
            bb_params.append(p)
    param_groups = [
        {"params": moe_params, "lr": args.lr, "lr_mult": 1.0},
        {"params": bb_params, "lr": args.lr * args.lr_backbone_mult, "lr_mult": args.lr_backbone_mult},
    ]

    free_vram_gb = (torch.cuda.mem_get_info()[0] / 1e9) if device == "cuda" else 0.0
    if device == "cuda" and free_vram_gb >= 60.0:
        opt: Any = MasterFP32AdamW(param_groups, betas=(0.9, 0.95), weight_decay=0.01)
        opt_name = "MasterFP32AdamW(fused)"
    else:
        opt = StochasticBF16FactoredAdamW(param_groups, betas=(0.9, 0.95), weight_decay=0.01)
        opt_name = "StochasticBF16FactoredAdamW(low-VRAM)"

    balancer = AuxFreeRouterBalancer(student, gamma=args.router_bias_gamma, device=device)

    toks_per_step = args.micro_bs * args.grad_accum * seq_len
    total_steps = max(1, int((args.target_tokens_m * 1e6) // toks_per_step))
    warmup_steps = max(10, int(total_steps * 0.06))
    print(
        f"=== Healing Inkling-2-3.6B ({args.mode} | {opt_name} | free_VRAM={free_vram_gb:.1f} GB) ===\n"
        f"  steps={total_steps} | tok/step={toks_per_step:,} | target={total_steps * toks_per_step / 1e6:.2f}M tok | "
        f"lr_moe={args.lr:.2e} lr_bb={args.lr * args.lr_backbone_mult:.2e} "
        f"(moe={sum(p.numel() for p in moe_params)/1e9:.2f}B, bb={sum(p.numel() for p in bb_params)/1e9:.2f}B)",
        flush=True,
    )

    pre_eval = evaluate_4domain_ppl(student, val_by_dom, device=device, bs=8, max_seqs_per_domain=32)
    print(f"  [EVAL step=   0] {json.dumps(pre_eval)}", flush=True)

    metrics_f = (args.out_dir / "train_metrics.jsonl").open("w", encoding="utf-8")
    eval_history: list[dict[str, Any]] = [{"step": 0, "tokens_m": 0.0, **pre_eval}]
    best_val_nll = float(pre_eval["mean_nll"])
    tok_cache = AutoTokenizer.from_pretrained(args.student_ckpt)
    ckpt_best_dir = args.out_dir / "hf_model_best"

    def _save_snapshot(dst: Path, step_idx: int, ev_rec: dict[str, Any]) -> None:
        dst.mkdir(parents=True, exist_ok=True)
        prev_attn = student.config._attn_implementation
        student.config._attn_implementation = "eager"
        try:
            student.save_pretrained(dst, safe_serialization=True)
            tok_cache.save_pretrained(dst)
        finally:
            student.config._attn_implementation = prev_attn
        snap_rep = {
            "mode": args.mode,
            "optimizer": opt_name,
            "student_source": str(args.student_ckpt),
            "n_params": sum(p.numel() for p in student.parameters()),
            "step": step_idx,
            "tokens_healed_m": round(step_idx * toks_per_step / 1e6, 2),
            "wall_minutes": round((time.perf_counter() - t0) / 60.0, 2),
            "peak_vram_gb": round((torch.cuda.max_memory_allocated() / 1e9) if device == "cuda" else 0.0, 2),
            "pre_eval": pre_eval,
            "latest_eval": ev_rec,
            "eval_history": eval_history,
            "hf_export_dir": str(dst),
        }
        (args.out_dir / "heal_report.json").write_text(json.dumps(snap_rep, indent=2), encoding="utf-8")
        print(f"  [CKPT SAVED] {dst} @ step={step_idx} (mean_ppl={ev_rec['mean_ppl']:.2f})", flush=True)

    n_seqs = heal_tokens.shape[0]
    ptr = 0
    t0 = time.perf_counter()

    try:
        for step in range(1, total_steps + 1):
            if step <= warmup_steps:
                lr_cur = args.lr * (step / warmup_steps)
            else:
                prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                lr_cur = args.lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr_cur * float(pg.get("lr_mult", 1.0))

            student.train()
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            step_ce = 0.0
            step_kl = 0.0

            for _ in range(args.grad_accum):
                if ptr + args.micro_bs > n_seqs:
                    ptr = 0
                xb = heal_tokens[ptr : ptr + args.micro_bs].to(device, dtype=torch.long, non_blocking=True)
                ptr += args.micro_bs

                t_hid = None
                if teacher is not None:
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        t_hid = teacher.model(input_ids=xb, use_cache=False).last_hidden_state[:, :-1, :]

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                    s_hid = student.model(input_ids=xb, use_cache=False).last_hidden_state[:, :-1, :]
                    loss_v, ce_v, kl_v = _chunked_kl_ce_backward(
                        student,
                        s_hid,
                        xb[:, 1:],
                        t_hid,
                        teacher,
                        grad_accum=args.grad_accum,
                        kl_alpha=args.kl_alpha,
                        kl_temp=args.kl_temp,
                    )
                del s_hid, t_hid
                step_loss += loss_v / args.grad_accum
                step_ce += ce_v / args.grad_accum
                step_kl += kl_v / args.grad_accum

            grad_norm = float(torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0).item())
            opt.step()
            bal_stats = balancer.update_biases()

            dt = time.perf_counter() - t0
            tok_seen = step * toks_per_step
            tps = tok_seen / max(0.1, dt)
            peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if device == "cuda" else 0.0
            rec = {
                "step": step,
                "tokens": tok_seen,
                "loss": round(step_loss, 4),
                "ce": round(step_ce, 4),
                "kl": round(step_kl, 4),
                "lr": lr_cur,
                "grad_norm": round(grad_norm, 3),
                "tok_per_s": round(tps, 1),
                "peak_vram_gb": round(peak_gb, 2),
                **bal_stats,
            }
            metrics_f.write(json.dumps(rec) + "\n")
            metrics_f.flush()

            if step == 1 or step % 10 == 0 or step == total_steps:
                print(
                    f"  step={step:4d}/{total_steps} | +{tok_seen/1e6:5.2f}M tok | "
                    f"loss={step_loss:.4f} (ce={step_ce:.4f} kl={step_kl:.4f}) | "
                    f"exp={bal_stats['active_exp_mean']:.1f}/{student.config.n_routed_experts} "
                    f"[{bal_stats['min_exp_share']*100:.1f}%..{bal_stats['max_exp_share']*100:.1f}%] | "
                    f"gnorm={grad_norm:.2f} | lr={lr_cur:.2e} | {tps/1e3:5.1f}k tok/s | "
                    f"vram={peak_gb:.1f}GB | {dt/60:.1f}m",
                    flush=True,
                )

            if step % args.eval_every == 0 or step == total_steps:
                ev = evaluate_4domain_ppl(student, val_by_dom, device=device, bs=8, max_seqs_per_domain=32)
                eval_history.append({"step": step, "tokens_m": round(tok_seen / 1e6, 2), **ev})
                print(f"  [EVAL step={step:4d}] {json.dumps(ev)}", flush=True)
                if float(ev["mean_nll"]) < best_val_nll and (step % args.save_every == 0 or step == total_steps):
                    best_val_nll = float(ev["mean_nll"])
                    _save_snapshot(ckpt_best_dir, step, ev)
            elif args.save_every > 0 and step % args.save_every == 0:
                ev = evaluate_4domain_ppl(student, val_by_dom, device=device, bs=8, max_seqs_per_domain=32)
                eval_history.append({"step": step, "tokens_m": round(tok_seen / 1e6, 2), **ev})
                print(f"  [EVAL step={step:4d}] {json.dumps(ev)}", flush=True)
                if float(ev["mean_nll"]) < best_val_nll:
                    best_val_nll = float(ev["mean_nll"])
                    _save_snapshot(ckpt_best_dir, step, ev)
    finally:
        balancer.close()
        metrics_f.close()

    if teacher is not None:
        del teacher
        if device == "cuda":
            torch.cuda.empty_cache()

    student.config._attn_implementation = "eager"
    verify_trainable_backward(student, device=device)
    ckpt_out = args.out_dir / "hf_model"
    ckpt_out.mkdir(parents=True, exist_ok=True)
    student.save_pretrained(ckpt_out, safe_serialization=True)
    tok = AutoTokenizer.from_pretrained(args.student_ckpt)
    tok.save_pretrained(ckpt_out)

    report = {
        "mode": args.mode,
        "optimizer": opt_name,
        "student_source": str(args.student_ckpt),
        "n_params": sum(p.numel() for p in student.parameters()),
        "tokens_healed_m": round(total_steps * toks_per_step / 1e6, 2),
        "wall_minutes": round((time.perf_counter() - t0) / 60.0, 2),
        "peak_vram_gb": round((torch.cuda.max_memory_allocated() / 1e9) if device == "cuda" else 0.0, 2),
        "pre_eval": pre_eval,
        "post_eval": eval_history[-1],
        "eval_history": eval_history,
        "hf_export_dir": str(ckpt_out),
    }
    (args.out_dir / "heal_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== HEALING COMPLETE ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)

    if args.publish_repo:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.create_repo(repo_id=args.publish_repo, repo_type="model", private=args.private, exist_ok=True)
        api.upload_folder(
            folder_path=str(ckpt_out),
            repo_id=args.publish_repo,
            repo_type="model",
            commit_message=f"Publish healed trainable BF16 Inkling-2-3.6B-Base ({args.mode}, PPL {pre_eval['mean_ppl']} -> {eval_history[-1]['mean_ppl']})",
        )
        info = api.model_info(args.publish_repo)
        print(f"PUBLISHED {args.publish_repo} @ {info.sha}", flush=True)


if __name__ == "__main__":
    main()
