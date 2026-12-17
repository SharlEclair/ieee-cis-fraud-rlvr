import pytest
from pydantic import ValidationError

from fraud_rlvr.config import AFAToolCostConfig, ProjectConfig, SplitConfig
from fraud_rlvr.schemas import AFAToolCall, AFATrace, FraudVerdict


def test_fraud_verdict_accepts_valid_decisions() -> None:
    for decision in ("APPROVE", "REVIEW", "BLOCK"):
        verdict = FraudVerdict(
            risk_score=0.42,
            decision=decision,
            key_signals=["high_amt_ratio", "new_device"],
            rationale="Elevated transaction amount relative to card1 baseline.",
        )
        assert verdict.decision == decision
        assert verdict.risk_score == pytest.approx(0.42)


@pytest.mark.parametrize("bad_score", [-0.01, 1.01, float("nan")])
def test_fraud_verdict_rejects_out_of_range_risk_score(bad_score: float) -> None:
    with pytest.raises(ValidationError):
        FraudVerdict(
            risk_score=bad_score,
            decision="REVIEW",
            key_signals=["x"],
            rationale="test",
        )


def test_fraud_verdict_rejects_unknown_decision() -> None:
    with pytest.raises(ValidationError):
        FraudVerdict(
            risk_score=0.5,
            decision="ESCALATE",
            key_signals=["x"],
            rationale="test",
        )


def test_afa_trace_accumulates_cost_and_latency() -> None:
    calls = [
        AFAToolCall(tool_name="check_card_velocity", cost_usd=0.05, latency_ms=25.0),
        AFAToolCall(tool_name="check_device_identity", cost_usd=0.12, latency_ms=60.0),
    ]
    trace = AFATrace(calls=calls)
    assert trace.total_cost_usd == pytest.approx(0.17)
    assert trace.total_latency_ms == pytest.approx(85.0)
    assert trace.unique_tools == {"check_card_velocity", "check_device_identity"}


def test_project_config_defaults() -> None:
    cfg = ProjectConfig()
    assert isinstance(cfg.splits, SplitConfig)
    assert cfg.splits.train_max_week == 17
    assert cfg.splits.val_min_week == 18
    assert cfg.splits.val_max_week == 20
    assert cfg.splits.test_id_min_week == 21
    assert cfg.splits.test_id_max_week == 23
    assert cfg.splits.test_drift_min_week == 24
    assert isinstance(cfg.afa_costs, AFAToolCostConfig)
    assert cfg.afa_costs.costs_usd["check_device_identity"] > cfg.afa_costs.costs_usd["check_card_velocity"]
