"""CPU-only unit tests for Layer-3 RLVR verifiers and Dr. GRPO / DAPO policy math."""

from __future__ import annotations

import numpy as np

from model1.rl.algos import (
    DifficultyRPTracker,
    compute_group_advantages_np,
    kl_penalty_k3_np,
)
from model1.rl.envs import (
    CompositeVerifier,
    LogicVerifier,
    MathVerifier,
    MCQVerifier,
    PythonCodeVerifier,
    Trajectory,
    detect_repetition_loop,
    extract_boxed,
    math_answers_equivalent,
)


def _traj(response_text: str, **meta: object) -> Trajectory:
    return Trajectory(
        prompt_token_ids=(1, 2, 3),
        response_token_ids=(4, 5, 6),
        metadata={"response_text": response_text, **meta},
    )


def test_math_verifier_equivalence_format_and_antihack() -> None:
    assert extract_boxed(r"Step 1... \boxed{\frac{3}{4}} done") == r"\frac{3}{4}"
    assert math_answers_equivalent(r"\frac{3}{4}", "0.75")
    assert math_answers_equivalent("$1,250.00", "1250")
    assert math_answers_equivalent("x = -7", "-7")
    assert math_answers_equivalent("25%", "0.25")
    assert not math_answers_equivalent("42", "43")

    v = MathVerifier()
    good = v.score(_traj("<think>17 + 28 = 45</think>\n#### 45", answer="45"))
    assert good.passed and abs(good.reward - 1.02) < 1e-6

    no_fmt = v.score(_traj("The answer is 45.", answer="45"))
    assert no_fmt.passed and no_fmt.reward == 1.0

    wrong_fmt = v.score(_traj("<think>17 + 28 = 44</think>\n#### 44", answer="45"))
    assert not wrong_fmt.passed and abs(wrong_fmt.reward - 0.02) < 1e-6

    loop_text = " ".join(["17 + 28 = 45 therefore"] * 8)
    assert detect_repetition_loop(loop_text)
    penalized = v.score(_traj(loop_text, answer="45"))
    assert penalized.reward < 1.0


def test_math_verifier_preserves_decimals_in_final_answers() -> None:
    v = MathVerifier()
    assert v.score(_traj("Final Answer: 0.75", answer="0.75")).passed
    assert not v.score(_traj("Final Answer: 0.75", answer="0")).passed
    assert v.score(_traj("The answer is 2.5. Next question.", answer="2.5")).passed
    assert v.score(_traj("Answer: 12.5%", answer="0.125")).passed


def test_python_code_verifier_sandbox_and_partial_credit() -> None:
    v = PythonCodeVerifier(timeout_s=3.0)
    tests = [
        "assert add_even([1, 2, 3, 4]) == 6",
        "assert add_even([1, 3, 5]) == 0",
        "assert add_even([2, 10]) == 12",
    ]
    good_resp = (
        "<think>Sum numbers divisible by 2.</think>\n"
        "```python\ndef add_even(nums):\n    return sum(x for x in nums if x % 2 == 0)\n```"
    )
    res_good = v.score(_traj(good_resp, tests=tests))
    assert res_good.passed and res_good.reward >= 1.0

    partial_resp = (
        "<think>Try returning 6.</think>\n"
        "```python\ndef add_even(nums):\n    return 6\n```"
    )
    res_partial = v.score(_traj(partial_resp, tests=tests))
    assert not res_partial.passed
    assert 0.1 < res_partial.reward < 0.9

    blocked_resp = (
        "<think>Import os.</think>\n"
        "```python\nimport os\ndef add_even(nums):\n    return 0\n```"
    )
    res_blocked = v.score(_traj(blocked_resp, tests=tests))
    assert not res_blocked.passed and res_blocked.reward == 0.0
    assert "BlockedImport" in str(res_blocked.diagnostics.get("err", ""))


def test_mcq_logic_and_composite_verifiers() -> None:
    mcq = MCQVerifier()
    r1 = mcq.score(_traj("<think>Mars has iron oxide dust.</think>\n#### B", answer="B"))
    assert r1.passed and abs(r1.reward - 1.02) < 1e-6

    # Dumping all letters must NOT cheat matching
    r_dump = mcq.score(_traj("A B C D are all options", answer="B"))
    assert not r_dump.passed

    logic = LogicVerifier()
    r_bool = logic.score(_traj("<think>True and not False is True.</think>\n#### True", answer="true"))
    assert r_bool.passed and abs(r_bool.reward - 1.02) < 1e-6

    comp = CompositeVerifier(strict_eval=True)
    assert comp.score(_traj("<think>ok</think>\n#### 12", domain="math", answer="12")).reward == 1.0
    assert comp.score(_traj("<think>ok</think>\n#### C", domain="science", answer="C")).reward == 1.0
    assert comp.score(_traj("<think>ok</think>\n#### False", domain="logic", answer="false")).reward == 1.0


def test_dr_grpo_advantages_dynamic_filter_and_k3_kl() -> None:
    rewards = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],  # zero-variance all-fail -> filtered out
            [1.0, 1.0, 1.0, 1.0],  # zero-variance all-pass -> filtered out
            [0.0, 1.0, 0.0, 1.0],  # informative frontier group
            [0.1, 1.1, 0.0, 0.1],  # informative frontier group
        ],
        dtype=np.float32,
    )
    adv, active = compute_group_advantages_np(rewards, algo="dr_grpo")
    assert active.tolist() == [False, False, True, True]
    assert np.all(adv[0] == 0.0) and np.all(adv[1] == 0.0)
    assert abs(float(adv[2].mean())) < 1e-6
    assert abs(float(adv[3].mean())) < 1e-6
    assert adv[2, 1] > 0.0 and adv[2, 0] < 0.0

    # RLOO unbiased baseline check
    adv_rloo, active_rloo = compute_group_advantages_np(rewards, algo="rloo")
    assert active_rloo.tolist() == [False, False, True, True]
    assert adv_rloo[3, 1] > adv_rloo[3, 0] > adv_rloo[3, 2]

    # min_reward_span filters out format-only noise groups (e.g. 0.00 vs 0.02)
    noisy_rewards = np.array(
        [
            [0.0, 0.02, 0.02, 0.02],  # format-only noise -> filtered when min_reward_span=0.40
            [0.02, 1.02, 0.02, 0.02],  # genuine correctness breakthrough -> kept
        ],
        dtype=np.float32,
    )
    adv_span, active_span = compute_group_advantages_np(
        noisy_rewards, algo="dr_grpo", min_reward_span=0.40
    )
    assert active_span.tolist() == [False, True]
    assert np.all(adv_span[0] == 0.0) and adv_span[1, 1] > 0.0

    # Schulman k3 KL is strictly >= 0 and equals 0 when policy == ref
    lp = np.array([-1.2, -0.3, -2.5], dtype=np.float32)
    lp_ref = np.array([-1.0, -0.8, -2.5], dtype=np.float32)
    kl = kl_penalty_k3_np(lp, lp_ref)
    assert np.all(kl >= -1e-7)
    assert abs(float(kl[2])) < 1e-6


def test_difficulty_rp_reward_weighting() -> None:
    """Verify empirical difficulty `(1-p)^gamma`, cumulative RP decay `0.95^(k-1)`, & sampling."""
    tr = DifficultyRPTracker(
        ["easy_arith", "frontier_gsm8k", "hard_math"],
        gamma=2.0,
        decay=0.95,
        competency_focus=True,
        min_diff_weight=0.0,
    )
    tr.update_eval("easy_arith", 100, 90)  # p=0.90 -> d=0.10 -> w=0.01
    tr.update_eval("frontier_gsm8k", 100, 25)  # p=0.25 -> d=0.75 -> w=0.5625
    tr.update_eval("hard_math", 100, 0)  # p=0.00 -> d=1.00 -> w=1.00

    assert abs(tr.difficulty_weight("easy_arith") - 0.01) < 1e-6
    assert abs(tr.difficulty_weight("frontier_gsm8k") - 0.5625) < 1e-6
    assert abs(tr.difficulty_weight("hard_math") - 1.0) < 1e-6

    # Post-normalization advantage weighting preserves relative ratio (56.25x higher on frontier vs easy)
    adv = np.array([[1.0, -1.0], [1.0, -1.0]], dtype=np.float32)
    w_adv = tr.weight_advantages_np(adv, ["easy_arith", "frontier_gsm8k"])
    assert abs(float(w_adv[0, 0]) - 0.01) < 1e-6
    assert abs(float(w_adv[1, 0]) - 0.5625) < 1e-6

    # Cumulative RP strictly bounded by 1 / (1 - decay) = 20.0
    for _ in range(300):
        tr.record_rp("hard_math", 1.0)
    assert 19.9 < tr.total_rp("hard_math") <= 20.0 + 1e-6

    # Dynamic sampling shifts mass to high-headroom learnable frontier vs saturated/mastered domains
    probs = tr.domain_sampling_probs()
    assert abs(sum(probs.values()) - 1.0) < 1e-6
    assert probs["frontier_gsm8k"] > probs["easy_arith"]
    assert probs["frontier_gsm8k"] > probs["hard_math"]
