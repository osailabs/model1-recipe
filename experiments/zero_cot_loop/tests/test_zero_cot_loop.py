"""CPU unit tests for `experiments/zero_cot_loop` (`EXP-0009`)."""

from __future__ import annotations

import random

import torch

from experiments.seed_v0_cpt.model import SeedV0Config, SeedV0Model
from experiments.zero_cot_loop.run_bakeoff import (
    _configure_arm_model,
    compute_zero_cot_loss,
    encode_batch,
    evaluate_nocot_arm,
)
from experiments.zero_cot_loop.tasks import FAMILIES, build_eval_suite, prompt_hash


class _DummyTok:
    pad_id = 0
    eod_id = 1

    def encode_ordinary(self, text: str) -> list[int]:
        out: list[int] = []
        for ch in text:
            if "0" <= ch <= "9":
                out.append(10 + ord(ch) - ord("0"))
            else:
                out.append(20 + (ord(ch) % 200))
        return out


def test_task_suite_math_and_disjointness() -> None:
    id_set = build_eval_suite(ks=(2, 3, 4, 5), per_family_per_k=4, seed=42, split_tag="id")
    id_h = {prompt_hash(e) for e in id_set}
    ext_set = build_eval_suite(ks=(6, 8, 10), per_family_per_k=4, seed=43, split_tag="ex", exclude_hashes=id_h)
    ext_h = {prompt_hash(e) for e in ext_set}

    assert len(id_set) == 4 * len(FAMILIES) * 4
    assert len(ext_set) == 3 * len(FAMILIES) * 4
    assert id_h.isdisjoint(ext_h)

    for ex in id_set + ext_set:
        assert ex.prompt_nocot.endswith(" Answer=")
        assert len(ex.step_answers) == ex.n_steps
        assert len(ex.cot_steps) == ex.n_steps
        assert ex.step_answers[-1] == ex.final_answer
        assert ex.final_answer in {str(i) for i in range(10)}


def test_zero_cot_losses_forward_backward_cpu() -> None:
    rng = random.Random(7)
    examples = build_eval_suite(ks=(2, 3), per_family_per_k=1, seed=7, split_tag="t")
    rng.shuffle(examples)
    examples = examples[:4]

    tok = _DummyTok()
    digit_ids = {str(i): 10 + i for i in range(10)}
    batch = encode_batch(examples, tok, digit_ids, r_max=4, device=torch.device("cpu"))  # type: ignore[arg-type]

    cfg = SeedV0Config(
        vocab_size=256,
        n_vocab_rings=1,
        d_vocab=32,
        n_rings=1,
        d_ring=64,
        n_heads=2,
        n_kv_heads=1,
        n_head_groups=1,
        n_preamble=1,
        n_core=1,
        n_coda=1,
        n_loops=2,
        max_loop_adapters=4,
        n_experts=4,
        active_k=1,
        d_exp=64,
        k_hub=1,
        d_hub=32,
        max_seq_len=256,
        engram_sites=(),
        use_canon_conv=False,
        use_x0_residual=False,
        use_backout=False,
    )
    teacher = SeedV0Model(cfg).eval()
    for arm in ("Z0_explicit_cot", "Z1_nocot_naive", "Z2_nocot_step_latent", "Z3_nocot_cot_distill"):
        m = SeedV0Model(cfg)
        _configure_arm_model(m, arm)
        m.train()
        loss, stats = compute_zero_cot_loss(
            m,
            batch,
            arm=arm,
            r_max=4,
            teacher=teacher if arm == "Z3_nocot_cot_distill" else None,
            use_bf16=False,
        )
        assert torch.isfinite(loss), f"{arm} non-finite loss"
        loss.backward()
        assert 0.0 <= stats["ans_acc"] <= 1.0
        if arm == "Z2_nocot_step_latent":
            m.eval()
            with torch.no_grad():
                _, _, v10, h10 = m.run_trunk(batch.nocot_ids, n_loops=10, return_loop_vocabs=True, loop_vocab_min_r=1)
                assert v10.shape[0] == 10 and h10.shape[0] == 10
                assert torch.isfinite(v10).all() and torch.isfinite(h10).all()
            ev = evaluate_nocot_arm(
                m, examples, tok, digit_ids, device=torch.device("cpu"), eval_bs=2, max_auto_r=6, use_bf16=False  # type: ignore[arg-type]
            )
            assert ev["auto_halt_acc_pct"] is not None and 0.0 <= ev["overall_acc_pct"] <= 100.0
