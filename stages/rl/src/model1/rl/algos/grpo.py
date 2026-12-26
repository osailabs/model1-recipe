"""Frontier online RLVR policy optimization math: Dr. GRPO, DAPO Clip-Higher, RLOO & k3 KL.

Framework-light by design: pure NumPy reference math at module level (always passes CPU-only
`pytest`), with lazy PyTorch tensor operations for GPU training loops.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class GRPOHyperparams:
    """Hyperparameters for Dr. GRPO / DAPO online verifiable RL."""

    algo: str = "dr_grpo"  # dr_grpo | grpo | rloo
    clip_eps_low: float = 0.20
    clip_eps_high: float = 0.28  # DAPO Clip-Higher preserves exploration entropy
    kl_coef: float = 0.02
    entropy_coef: float = 0.001
    min_group_std: float = 1e-4  # Dynamic sampling threshold (zero-variance filter)
    min_reward_span: float = 0.40  # Require genuine correctness spread (ignore format-only noise)
    adv_clip: float = 5.0


@dataclass(frozen=True)
class GRPOBatchStats:
    """Diagnostic telemetry from one GRPO / DAPO policy update."""

    pg_loss: float
    kl_loss: float
    entropy: float
    clip_frac: float
    active_group_frac: float
    mean_reward: float
    pass_rate: float
    mean_response_len: float


def compute_group_advantages_np(
    rewards: np.ndarray,
    *,
    algo: str = "dr_grpo",
    eps: float = 1e-6,
    adv_clip: float = 5.0,
    min_reward_span: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute group-relative advantages for `[P, G]` rewards + `[P]` active-group mask.

    Supported estimators:
      - `dr_grpo`: Unbiased group-mean subtraction (`r - mean(r_g)`), normalized by a single
        batch-level scale across active groups (avoids per-group std-division difficulty bias).
      - `grpo`: Classic per-group z-score `(r - mean(r_g)) / (std(r_g) + eps)`.
      - `rloo`: Leave-one-out unbiased baseline `r_i - mean_{j != i}(r_j)`.

    When `min_reward_span > 0`, groups whose `max(r) - min(r) < min_reward_span` (e.g.
    all-wrong groups differing only by a small format bonus) are filtered out so policy
    gradients stay 100% focused on genuine correctness breakthroughs.
    """
    r = np.asarray(rewards, dtype=np.float64)
    if r.ndim != 2:
        raise ValueError(f"Expected 2D rewards [num_prompts, group_size], got shape {r.shape}")
    _, g = r.shape
    if g < 2:
        raise ValueError(f"Group size must be >= 2 for relative advantages, got {g}")

    group_mean = r.mean(axis=1, keepdims=True)
    group_std = r.std(axis=1, keepdims=True)
    group_span = r.max(axis=1) - r.min(axis=1)
    active_mask = (group_std[:, 0] > 1e-6) & (group_span >= float(min_reward_span))

    if algo == "dr_grpo":
        adv = r - group_mean
        if np.any(active_mask):
            batch_scale = float(np.std(adv[active_mask]))
            if batch_scale > eps:
                adv = adv / batch_scale
    elif algo == "grpo":
        adv = np.where(group_std > eps, (r - group_mean) / (group_std + eps), 0.0)
    elif algo == "rloo":
        loo_mean = (r.sum(axis=1, keepdims=True) - r) / float(g - 1)
        adv = r - loo_mean
        if np.any(active_mask):
            batch_scale = float(np.std(adv[active_mask]))
            if batch_scale > eps:
                adv = adv / batch_scale
    else:
        raise ValueError(f"Unknown GRPO advantage algo={algo!r}; expected dr_grpo|grpo|rloo")

    adv = np.where(active_mask[:, None], adv, 0.0)
    if adv_clip > 0.0:
        adv = np.clip(adv, -adv_clip, adv_clip)
    return adv.astype(np.float32), active_mask


def kl_penalty_k3_np(logp_policy: np.ndarray, logp_ref: np.ndarray) -> np.ndarray:
    """Schulman `k3` non-negative unbiased KL estimator: `exp(logp_ref - logp) - (logp_ref - logp) - 1`."""
    delta = np.clip(
        np.asarray(logp_ref, dtype=np.float64) - np.asarray(logp_policy, dtype=np.float64),
        -10.0,
        10.0,
    )
    return np.clip(np.exp(delta) - delta - 1.0, 0.0, 100.0).astype(np.float32)


def dapo_policy_loss_torch(
    logp_new: Any,
    logp_old: Any,
    advantages: Any,
    response_mask: Any,
    *,
    logp_ref: Any | None = None,
    hp: GRPOHyperparams | None = None,
    max_response_len: int | None = None,
) -> tuple[Any, dict[str, float]]:
    """Compute token-level Dr. GRPO + DAPO Clip-Higher + Schulman `k3` KL loss in PyTorch.

    Shapes:
      - `logp_new`, `logp_old`, `logp_ref`: `[N, T]` float32 per-token log-probabilities.
      - `advantages`: `[N]` float32 sequence advantages.
      - `response_mask`: `[N, T]` float32/bool (`1` on generated assistant tokens, `0` on prompt/pad).

    Uses Dr. GRPO's unbiased constant denominator (`N * max_response_len` when provided, else
    `response_mask.sum().clamp_min(1)`) so short wrong rollouts are not over-weighted relative
    to thorough step-by-step reasoning chains.
    """
    import torch

    cfg = hp or GRPOHyperparams()
    mask = response_mask.to(dtype=torch.float32)
    log_ratio = (logp_new.float() - logp_old.float()).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)

    adv = advantages.float().unsqueeze(-1)
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps_low, 1.0 + cfg.clip_eps_high) * adv
    pg_tok = -torch.minimum(surr1, surr2)

    denom = (
        float(max(1, logp_new.shape[0] * int(max_response_len)))
        if max_response_len is not None and cfg.algo == "dr_grpo"
        else mask.sum().clamp_min(1.0)
    )
    pg_loss = (pg_tok * mask).sum() / denom

    kl_loss = torch.zeros((), device=logp_new.device, dtype=torch.float32)
    if logp_ref is not None and cfg.kl_coef > 0.0:
        delta = (logp_ref.float() - logp_new.float()).clamp(-10.0, 10.0)
        kl_tok = (torch.exp(delta) - delta - 1.0).clamp(max=100.0)
        kl_loss = (kl_tok * mask).sum() / mask.sum().clamp_min(1.0)

    total_loss = pg_loss + cfg.kl_coef * kl_loss

    with torch.no_grad():
        clipped = (
            ((ratio < 1.0 - cfg.clip_eps_low) & (adv < 0.0))
            | ((ratio > 1.0 + cfg.clip_eps_high) & (adv > 0.0))
        ).float()
        clip_frac = float(((clipped * mask).sum() / mask.sum().clamp_min(1.0)).item())
        metrics = {
            "pg_loss": float(pg_loss.item()),
            "kl_loss": float(kl_loss.item()),
            "clip_frac": clip_frac,
            "approx_kl_old": float(
                (((logp_old.float() - logp_new.float()) * mask).sum() / mask.sum().clamp_min(1.0)).item()
            ),
        }
    return total_loss, metrics
