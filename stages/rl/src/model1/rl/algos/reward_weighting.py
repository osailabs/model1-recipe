"""Empirical Difficulty-Weighted & Exponentially-Decayed Cumulative Reward-Point (RP) Weighting.

Implements osu!-pp-style difficulty & cumulative-RP weighting for multi-domain RLVR:
  1. Empirical capability per domain/pool `p_i = S_i / N_i`, task difficulty `d_i = 1 - p_i`,
     refreshed from periodic capability probes and rolling rollout windows.
  2. Difficulty-weighted reward point `rp_i = clamp(r_i, 0, 1) * (1 - p_i)^gamma`.
  3. Exponentially-decayed cumulative RP (`decay = 0.95`):
       `total_rp_i = sum_{k=1..m} rp_sorted[k] * decay^(k-1)  <=  1 / (1 - decay) = 20.0`
     so mastered or farmed domains saturate their headroom and yield sampling budget to
     harder frontier domains.
  4. Post-normalization GRPO advantage scaling:
       `weighted_A[i, j] = A[i, j] * (1 - p_i)^gamma`
     applied strictly AFTER group advantage normalization so standard-deviation division
     never cancels out difficulty weighting.
  5. Dynamic sampling probability combining RP headroom, difficulty, and optional
     competency focus (`0.35 + 1.65 * min(1, p_i / 0.25)`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


class DifficultyRPTracker:
    """Empirical Difficulty & Exponentially-Decayed Cumulative RP Tracker for RLVR."""

    def __init__(
        self,
        domains: Sequence[str],
        *,
        gamma: float = 2.0,
        decay: float = 0.95,
        competency_focus: bool = True,
        min_diff_weight: float = 0.05,
    ) -> None:
        self.domains: list[str] = list(domains)
        self.gamma: float = float(gamma)
        self.decay: float = float(decay)
        self.max_rp: float = 1.0 / max(1e-9, 1.0 - self.decay)
        self.competency_focus: bool = bool(competency_focus)
        self.min_diff_weight: float = float(min_diff_weight)
        self.eval_n: dict[str, int] = {d: 0 for d in self.domains}
        self.eval_s: dict[str, int] = {d: 0 for d in self.domains}
        self.rp_scores: dict[str, list[float]] = {d: [] for d in self.domains}

    def update_eval(self, domain: str, n_attempts: int, n_successes: int) -> tuple[float, float]:
        """Set fresh empirical evaluation counts `(N_i, S_i)` and return `(p_i, d_i)`."""
        n = max(0, int(n_attempts))
        s = max(0, min(n, int(n_successes)))
        self.eval_n[domain] = n
        self.eval_s[domain] = s
        p = self.prob_success(domain)
        return p, 1.0 - p

    def update_ema(
        self, domain: str, batch_attempts: int, batch_successes: int, *, window_cap: int = 240
    ) -> tuple[float, float]:
        """Update rolling empirical `(N_i, S_i)` counts online with bounded recency window."""
        n_add = max(0, int(batch_attempts))
        s_add = max(0, min(n_add, int(batch_successes)))
        if n_add == 0:
            p = self.prob_success(domain)
            return p, 1.0 - p
        cur_n = self.eval_n.get(domain, 0) + n_add
        cur_s = self.eval_s.get(domain, 0) + s_add
        if cur_n > window_cap:
            scale = float(window_cap) / float(cur_n)
            cur_n = window_cap
            cur_s = round(cur_s * scale)
        self.eval_n[domain] = cur_n
        self.eval_s[domain] = max(0, min(cur_n, cur_s))
        p = self.prob_success(domain)
        return p, 1.0 - p

    def prob_success(self, domain: str) -> float:
        n = self.eval_n.get(domain, 0)
        if n <= 0:
            return 0.0
        return float(self.eval_s.get(domain, 0)) / float(n)

    def difficulty(self, domain: str) -> float:
        return max(0.0, min(1.0, 1.0 - self.prob_success(domain)))

    def difficulty_weight(self, domain: str) -> float:
        """Return `max(min_diff_weight, (1 - p_i)^gamma)`."""
        w = float(self.difficulty(domain) ** self.gamma)
        return max(self.min_diff_weight, w)

    def weighted_reward(self, raw_reward: float, domain: str) -> float:
        """Difficulty-adjusted reward `R_i = r_i * (1 - p_i)^gamma`."""
        return float(raw_reward) * self.difficulty_weight(domain)

    def weight_advantages_np(
        self, advantages: np.ndarray, prompt_domains: Sequence[str]
    ) -> np.ndarray:
        """Apply post-normalization difficulty scaling `weighted_A[i, j] = A[i, j] * d_i^gamma`."""
        adv = np.asarray(advantages, dtype=np.float32)
        weights = np.array(
            [self.difficulty_weight(dom) for dom in prompt_domains], dtype=np.float32
        )
        if adv.ndim == 2:
            return adv * weights[:, None]
        if adv.ndim == 1:
            return adv * weights
        raise ValueError(f"Expected 1D or 2D advantages, got shape {adv.shape}")

    def record_rp(self, domain: str, raw_reward: float) -> float:
        """Record a positive difficulty-adjusted RP score `rp = clamp(r, 0, 1) * d^gamma`."""
        r_pos = max(0.0, min(1.0, float(raw_reward)))
        if r_pos <= 0.0:
            return 0.0
        rp = r_pos * float(self.difficulty(domain) ** self.gamma)
        if rp > 0.0:
            self.rp_scores.setdefault(domain, []).append(rp)
        return rp

    @staticmethod
    def compute_cumulative_rp(scores: Sequence[float], *, decay: float = 0.95) -> float:
        """Sort positive RP scores descending and apply `decay^(k-1)` rank attenuation."""
        if not scores:
            return 0.0
        s_desc = sorted((float(x) for x in scores if float(x) > 0.0), reverse=True)
        total = 0.0
        mult = 1.0
        for val in s_desc:
            total += val * mult
            mult *= decay
            if mult < 1e-12:
                break
        return total

    def total_rp(self, domain: str) -> float:
        return self.compute_cumulative_rp(self.rp_scores.get(domain, ()), decay=self.decay)

    def domain_sampling_probs(
        self,
        *,
        base_weights: dict[str, float] | None = None,
        min_floor: float = 0.05,
    ) -> dict[str, float]:
        """Convert `p_i`, `d_i`, and `total_rp_i` headroom into normalized sampling probabilities."""
        raw: dict[str, float] = {}
        for dom in self.domains:
            p = self.prob_success(dom)
            d = 1.0 - p
            trp = self.total_rp(dom)
            headroom = max(0.05, (self.max_rp - trp) / self.max_rp)
            diff_term = max(0.02, d ** min(1.0, self.gamma))
            comp_mult = (0.35 + 1.65 * min(1.0, p / 0.25)) if self.competency_focus else 1.0
            prior = float(base_weights.get(dom, 1.0)) if base_weights is not None else 1.0
            raw[dom] = max(min_floor, prior * headroom * diff_term * comp_mult)
        z = sum(raw.values())
        return {k: (v / z if z > 0.0 else 1.0 / max(1, len(self.domains))) for k, v in raw.items()}

    def snapshot(self, *, base_weights: dict[str, float] | None = None) -> dict[str, Any]:
        probs = self.domain_sampling_probs(base_weights=base_weights)
        out: dict[str, Any] = {}
        for dom in self.domains:
            p = self.prob_success(dom)
            out[dom] = {
                "N": self.eval_n.get(dom, 0),
                "S": self.eval_s.get(dom, 0),
                "p": round(p, 4),
                "d": round(1.0 - p, 4),
                "diff_w": round(self.difficulty_weight(dom), 4),
                "n_rp": len(self.rp_scores.get(dom, ())),
                "total_rp": round(self.total_rp(dom), 4),
                "sample_prob": round(probs[dom], 4),
            }
        return out
