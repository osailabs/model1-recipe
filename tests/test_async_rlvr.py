"""CPU unit tests for the 3-node Async Off-Policy RLVR trainer (zero torch/GPU required)."""

from __future__ import annotations

import json
import math
from pathlib import Path

from experiments.osai_kernel1.train_async_rlvr import (
    compute_decoupled_dpo_rpo_grads,
    load_async_rlvr_bundle,
)


def test_decoupled_dpo_rpo_grads_match_finite_differences() -> None:
    """Verify exact chain-rule gradients for decoupled DPO + RPO backward passes."""
    eps = 1e-6
    for w_mean, l_mean, ref_w, ref_l, beta, rpo_alpha in [
        (-0.85, -1.42, -0.90, -1.20, 0.15, 0.35),
        (-2.10, -0.60, -1.80, -0.75, 0.25, 0.20),
        (-0.30, -0.30, -0.30, -0.30, 0.10, 0.50),
    ]:
        loss0, gw, gl, margin = compute_decoupled_dpo_rpo_grads(
            w_mean=w_mean,
            l_mean=l_mean,
            ref_w_mean=ref_w,
            ref_l_mean=ref_l,
            beta=beta,
            rpo_alpha=rpo_alpha,
        )
        loss_wp, _, _, _ = compute_decoupled_dpo_rpo_grads(
            w_mean=w_mean + eps,
            l_mean=l_mean,
            ref_w_mean=ref_w,
            ref_l_mean=ref_l,
            beta=beta,
            rpo_alpha=rpo_alpha,
        )
        loss_wm, _, _, _ = compute_decoupled_dpo_rpo_grads(
            w_mean=w_mean - eps,
            l_mean=l_mean,
            ref_w_mean=ref_w,
            ref_l_mean=ref_l,
            beta=beta,
            rpo_alpha=rpo_alpha,
        )
        loss_lp, _, _, _ = compute_decoupled_dpo_rpo_grads(
            w_mean=w_mean,
            l_mean=l_mean + eps,
            ref_w_mean=ref_w,
            ref_l_mean=ref_l,
            beta=beta,
            rpo_alpha=rpo_alpha,
        )
        loss_lm, _, _, _ = compute_decoupled_dpo_rpo_grads(
            w_mean=w_mean,
            l_mean=l_mean - eps,
            ref_w_mean=ref_w,
            ref_l_mean=ref_l,
            beta=beta,
            rpo_alpha=rpo_alpha,
        )
        fd_w = (loss_wp - loss_wm) / (2.0 * eps)
        fd_l = (loss_lp - loss_lm) / (2.0 * eps)
        assert math.isfinite(loss0)
        assert abs(gw - fd_w) < 1e-7
        assert abs(gl - fd_l) < 1e-7
        assert abs(margin - ((w_mean - ref_w) - (l_mean - ref_l))) < 1e-12


def test_load_async_rlvr_bundle_dedup_filter_and_anchor(tmp_path: Path) -> None:
    """Verify bundle loading, deduplication, margin filtering, and anchor sampling."""
    exam_dir = tmp_path / "exam_r1"
    exam_dir.mkdir()

    # Two identical winners -> deduplicated to 1
    win_rec = {
        "task_id": "t_swiglu",
        "weight": 1.25,
        "segments": [["prompt", False], ["winner_code", True]],
    }
    (exam_dir / "rft_winners.jsonl").write_text(
        json.dumps(win_rec) + "\n" + json.dumps(win_rec) + "\n",
        encoding="utf-8",
    )

    # One multi-turn comeback
    cb_rec = {
        "task_id": "t_rms",
        "weight": 1.5,
        "segments": [["prompt", False], ["bad_t1", False], ["feedback", False], ["good_t2", True]],
    }
    (exam_dir / "multiturn_comebacks.jsonl").write_text(json.dumps(cb_rec) + "\n", encoding="utf-8")

    # Two DPO pairs: one below margin (filtered), one valid (kept)
    dpo_low = {
        "task_id": "t_swiglu",
        "prompt": "p",
        "chosen": "good",
        "rejected": "slightly_worse",
        "reward_margin": 0.05,
    }
    dpo_ok = {
        "task_id": "t_swiglu",
        "prompt": "p",
        "chosen": "good",
        "rejected": "bad",
        "reward_margin": 0.45,
    }
    (exam_dir / "dpo_pairs.jsonl").write_text(
        json.dumps(dpo_low) + "\n" + json.dumps(dpo_ok) + "\n",
        encoding="utf-8",
    )

    # Anchor JSONL with 5 records, cap at anchor_count=2
    anchor_path = tmp_path / "anchor.jsonl"
    anchor_lines = [
        json.dumps({"segments": [[f"ap_{i}", False], [f"ac_{i}", True]]}) for i in range(5)
    ]
    anchor_path.write_text("\n".join(anchor_lines) + "\n", encoding="utf-8")

    bundle = load_async_rlvr_bundle(
        [exam_dir],
        anchor_jsonl=[anchor_path],
        anchor_count=2,
        min_dpo_margin=0.10,
        seed=7,
    )
    kinds = [s.kind for s in bundle]
    assert kinds.count("rft_winner") == 1
    assert kinds.count("multiturn_comeback") == 1
    assert kinds.count("dpo_pair") == 1
    assert kinds.count("sft_anchor") == 2
    assert len(bundle) == 5
