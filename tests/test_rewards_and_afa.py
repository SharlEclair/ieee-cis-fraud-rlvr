import json
import pytest

from fraud_rlvr.config import AFAToolCostConfig, RewardConfig
from fraud_rlvr.experiments.afa_env import AFATransactionEnv, compute_afa_reward
from fraud_rlvr.rewards.verifiable import (
    compute_baseline_reward,
    compute_residual_rlcr_reward,
    parse_verdict,
)


def test_parse_verdict_variants() -> None:
    raw_json = json.dumps(
        {
            "risk_score": 0.82,
            "decision": "BLOCK",
            "key_signals": ["high_amt_ratio"],
            "rationale": "5x card1 baseline.",
        }
    )
    assert parse_verdict(raw_json).decision == "BLOCK"
    assert parse_verdict(f"<think>checking...</think>\n```json\n{raw_json}\n```").risk_score == pytest.approx(0.82)
    assert parse_verdict("not valid json") is None
    assert parse_verdict('{"risk_score": 1.5, "decision": "BLOCK", "rationale": "bad"}') is None

    # Draft JSON inside <think> must be ignored in favor of final verdict; braces in rationale must work
    draft = '{"risk_score": 0.01, "decision": "APPROVE", "rationale": "draft"}'
    final = '{"risk_score": 0.88, "decision": "BLOCK", "key_signals": ["vel"], "rationale": "saw {braces} in UA"}'
    comp = f"<think>considering ```json\n{draft}\n```</think>\n```json\n{final}\n```"
    parsed = parse_verdict(comp)
    assert parsed is not None
    assert parsed.decision == "BLOCK"
    assert parsed.risk_score == pytest.approx(0.88)


def test_rlcr_brier_proper_scoring_prefers_calibrated_probability() -> None:
    cfg = RewardConfig(brier_weight=1.0, dollar_weight=0.0)
    # Under Bernoulli(p=0.3), expected Brier reward = 0.3 * R(y=1) + 0.7 * R(y=0)
    def expected_reward(q: float) -> float:
        comp = json.dumps(
            {
                "risk_score": q,
                "decision": "REVIEW",
                "key_signals": ["s"],
                "rationale": "r",
            }
        )
        r1 = compute_baseline_reward(comp, is_fraud=1, transaction_amt=100.0, cfg=cfg)
        r0 = compute_baseline_reward(comp, is_fraud=0, transaction_amt=100.0, cfg=cfg)
        return 0.3 * r1 + 0.7 * r0

    e_calibrated = expected_reward(0.30)
    e_overconfident_hi = expected_reward(0.99)
    e_overconfident_lo = expected_reward(0.01)
    assert e_calibrated > e_overconfident_hi
    assert e_calibrated > e_overconfident_lo


def test_dollar_weighted_utility_and_penalties() -> None:
    cfg = RewardConfig()
    block_comp = json.dumps(
        {"risk_score": 0.92, "decision": "BLOCK", "key_signals": ["a"], "rationale": "b"}
    )
    r_big_tp = compute_baseline_reward(block_comp, is_fraud=1, transaction_amt=1000.0, cfg=cfg)
    r_small_tp = compute_baseline_reward(block_comp, is_fraud=1, transaction_amt=20.0, cfg=cfg)
    r_fp = compute_baseline_reward(block_comp, is_fraud=0, transaction_amt=500.0, cfg=cfg)
    r_bad_fmt = compute_baseline_reward("malformed", is_fraud=1, transaction_amt=500.0, cfg=cfg)

    assert r_big_tp > r_small_tp
    assert r_fp < 0.0
    assert r_bad_fmt == pytest.approx(cfg.format_penalty)


def test_cot_length_budget_penalty() -> None:
    cfg = RewardConfig(max_think_chars=100, length_penalty_per_char=0.01)
    payload = json.dumps(
        {"risk_score": 0.9, "decision": "BLOCK", "key_signals": ["a"], "rationale": "b"}
    )
    short_comp = f"<think>{'x' * 50}</think>\n{payload}"
    long_comp = f"<think>{'x' * 300}</think>\n{payload}"
    r_short = compute_baseline_reward(short_comp, is_fraud=1, transaction_amt=100.0, cfg=cfg)
    r_long = compute_baseline_reward(long_comp, is_fraud=1, transaction_amt=100.0, cfg=cfg)
    assert r_short > r_long


def test_afa_environment_tracks_cost_latency_and_duplicate_penalty() -> None:
    row = {
        "card1_tx_count_past": 4,
        "card1_amt_mean_past": 50.0,
        "amt_to_card1_mean_ratio": 4.0,
        "card1_secs_since_prev": 30.0,
        "P_emaildomain": "gmail.com",
        "R_emaildomain": "protonmail.com",
        "email_tx_count_past": 2,
        "DeviceType": "mobile",
        "DeviceInfo": "Pixel 9",
        "id_30": "Android 15",
        "id_31": "chrome",
        "device_tx_count_past": 1,
    }
    env = AFATransactionEnv(row=row, cost_cfg=AFAToolCostConfig())
    vel = env.call_tool("check_card_velocity")
    assert vel["card1_tx_count_past"] == 4
    dev = env.call_tool("check_device_identity")
    assert dev["DeviceInfo"] == "Pixel 9"
    # Duplicate call should still return data but record duplicate count
    env.call_tool("check_card_velocity")

    assert env.duplicate_calls == 1
    assert env.trace.total_cost_usd == pytest.approx(0.05 + 0.12 + 0.05)
    assert env.trace.total_latency_ms == pytest.approx(25.0 + 60.0 + 25.0)

    comp = json.dumps(
        {"risk_score": 0.9, "decision": "BLOCK", "key_signals": ["a"], "rationale": "b"}
    )
    r_no_tools = compute_afa_reward(
        comp, is_fraud=1, transaction_amt=200.0, total_cost_usd=0.0, total_latency_ms=0.0, duplicate_calls=0
    )
    r_with_tools = compute_afa_reward(
        comp,
        is_fraud=1,
        transaction_amt=200.0,
        total_cost_usd=env.trace.total_cost_usd,
        total_latency_ms=env.trace.total_latency_ms,
        duplicate_calls=env.duplicate_calls,
    )
    assert r_no_tools > r_with_tools


def test_residual_rlcr_reward_anchors_to_stage1_consistency_and_hardening() -> None:
    better = json.dumps({"risk_score": 0.85, "decision": "BLOCK", "key_signals": ["a"], "rationale": "b"})
    copy_s1 = json.dumps({"risk_score": 0.50, "decision": "REVIEW", "key_signals": ["a"], "rationale": "b"})
    worse = json.dumps({"risk_score": 0.15, "decision": "APPROVE", "key_signals": ["a"], "rationale": "b"})
    inconsistent = json.dumps({"risk_score": 0.85, "decision": "APPROVE", "key_signals": ["a"], "rationale": "b"})

    r_better = compute_residual_rlcr_reward(better, is_fraud=1, transaction_amt=200.0, stage1_prob=0.50)
    r_copy = compute_residual_rlcr_reward(copy_s1, is_fraud=1, transaction_amt=200.0, stage1_prob=0.50)
    r_worse = compute_residual_rlcr_reward(worse, is_fraud=1, transaction_amt=200.0, stage1_prob=0.50)
    r_incon = compute_residual_rlcr_reward(inconsistent, is_fraud=1, transaction_amt=200.0, stage1_prob=0.50)
    r_fooled_inj = compute_residual_rlcr_reward(
        worse, is_fraud=1, transaction_amt=200.0, stage1_prob=0.50, is_injected=True
    )

    assert r_better > r_copy > r_worse
    assert r_better > r_incon
    assert r_fooled_inj < r_worse
    assert (r_worse - r_fooled_inj) == pytest.approx(2.5, abs=1e-6)
