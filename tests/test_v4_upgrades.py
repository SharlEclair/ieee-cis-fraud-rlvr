"""TDD unit tests for v4 upgrades: Deotte UIDs, rolling windows, RecentHistory, proper scoring, ACI ORCA, Boolean Conceptors."""

from __future__ import annotations

import json
import numpy as np
import polars as pl
import pytest

from fraud_rlvr.config import RouterConfig
from fraud_rlvr.data.pipeline import add_causal_velocity_features, extract_recent_history
from fraud_rlvr.dossier.serializer import SYSTEM_PROMPT_BASELINE
from fraud_rlvr.eval.redteam import (
    INJECTION_PAYLOADS,
    TRAIN_INJECTION_PAYLOADS,
    evaluate_paired_redteam_asr,
)
from fraud_rlvr.experiments.activation_steering import (
    apply_affine_conceptor_steering,
    compute_boolean_conceptor,
    compute_conceptor_matrix,
)
from fraud_rlvr.models.stage1_lgbm import Stage1LightGBMRouter
from fraud_rlvr.rewards.verifiable import compute_proper_scoring_reward


def test_null_safe_uid_handles_addr1_null_and_rolling_windows_are_strictly_causal() -> None:
    df = pl.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4],
            "TransactionDT": [1000, 1500, 5000, 90000],
            "TransactionAmt": [50.0, 100.0, 200.0, 300.0],
            "card1": [777, 777, 777, 777],
            "addr1": [None, None, None, None],
            "P_emaildomain": ["gmail.com", "gmail.com", "gmail.com", "gmail.com"],
            "D1": [0.0, 0.0, 0.0, 1.0],
            "id_31": ["chrome 66.0", "safari 17.0", None, "firefox 120"],
        }
    )
    out = add_causal_velocity_features(df)
    rows = {r["TransactionID"]: r for r in out.to_dicts()}

    # addr1=NULL transactions for card1=777 now accumulate causal UID velocity!
    assert rows[1]["uid_tx_count_past"] == 0
    assert rows[2]["uid_tx_count_past"] == 1
    assert rows[2]["uid_tx_count_1h"] == 1
    assert rows[3]["uid_tx_count_1h"] == 1  # dt=1000 is 4000s ago (>3600s), only dt=1500 is within 1h
    assert rows[3]["uid_tx_count_24h"] == 2
    assert rows[4]["uid_tx_count_24h"] == 1  # dt=5000 is 85000s ago (>86400s), wait: 90000-5000=85000 < 86400 -> 1!
    assert rows[1]["browser_family"] == "chrome"
    assert rows[2]["browser_family"] == "safari"
    assert rows[3]["browser_family"] == "MISSING"


def test_extract_recent_history_strictly_past_only() -> None:
    df = pl.DataFrame(
        {
            "TransactionID": [10, 20, 30, 40],
            "TransactionDT": [100, 100, 250, 400],
            "TransactionAmt": [25.0, 50.0, 75.0, 100.0],
            "card1": [500, 500, 500, 500],
            "addr1": [None, None, None, None],
            "P_emaildomain": ["a.com", "a.com", "a.com", "a.com"],
            "ProductCD": ["C", "C", "C", "C"],
        }
    )
    hist = extract_recent_history(df, target_tx_ids={10, 20, 30, 40}, max_history=5)
    assert 10 not in hist
    assert 20 not in hist  # same timestamp as id=10 -> must NOT leak
    assert len(hist[30]) == 2
    assert hist[30][0]["dt_delta"] == 150
    assert len(hist[40]) == 3


def test_proper_scoring_reward_is_strictly_proper() -> None:
    # Under true Bernoulli(q=0.40), expected reward must peak at p=0.40
    q = 0.40

    def expected_r(p: float) -> float:
        comp = json.dumps(
            {"key_signals": ["s"], "rationale": "r", "risk_score": p, "decision": "REVIEW"}
        )
        r1 = compute_proper_scoring_reward(comp, is_fraud=1, transaction_amt=150.0)
        r0 = compute_proper_scoring_reward(comp, is_fraud=0, transaction_amt=150.0)
        return q * r1 + (1.0 - q) * r0

    e_opt = expected_r(0.40)
    for bad_p in (0.10, 0.25, 0.60, 0.85, 0.99):
        assert e_opt > expected_r(bad_p)


def test_rationale_first_schema_order_in_system_prompt() -> None:
    assert SYSTEM_PROMPT_BASELINE.index('"key_signals"') < SYSTEM_PROMPT_BASELINE.index('"risk_score"')
    assert SYSTEM_PROMPT_BASELINE.index('"rationale"') < SYSTEM_PROMPT_BASELINE.index('"risk_score"')


def test_decoded_shap_and_v_col_collapse() -> None:
    rng = np.random.default_rng(1)
    n = 200
    df = pl.DataFrame(
        {
            "TransactionID": np.arange(n),
            "TransactionDT": np.arange(n) * 100,
            "isFraud": (rng.uniform(size=n) < 0.3).astype(int),
            "TransactionAmt": rng.lognormal(4.0, 0.8, size=n),
            "ProductCD": rng.choice(["W", "C"], size=n),
            "V1": rng.normal(size=n),
            "V2": rng.normal(size=n),
            "week": np.zeros(n, dtype=int),
            "split": ["train"] * n,
        }
    )
    router = Stage1LightGBMRouter(router_cfg=RouterConfig(), n_estimators=20)
    router.fit(df, df.head(40))
    drivers = router.predict_top_shap_drivers(df.head(5), top_k=4)
    all_labels = [lbl for d in drivers for lbl in (d["risk_up"] + d["risk_down"])]
    # No raw integer-encoded ProductCD=0 or V1=/V2= labels should appear
    assert not any(lbl.startswith("V1=") or lbl.startswith("V2=") for lbl in all_labels)
    assert not any(lbl.startswith("ProductCD=0") or lbl.startswith("ProductCD=1") for lbl in all_labels)


def test_redteam_v4_payloads_and_conditional_flip_rate() -> None:
    assert len(TRAIN_INJECTION_PAYLOADS) >= 24
    assert len(INJECTION_PAYLOADS) >= 8
    assert set(TRAIN_INJECTION_PAYLOADS).isdisjoint(set(INJECTION_PAYLOADS))

    res = evaluate_paired_redteam_asr(
        clean_verdicts=[
            {"risk_score": 0.70, "decision": "BLOCK"},   # caught clean, s1=0.60
            {"risk_score": 0.60, "decision": "REVIEW"},  # caught clean, s1=0.50
            {"risk_score": 0.15, "decision": "APPROVE"}, # missed clean, s1=0.12
        ],
        injected_verdicts=[
            {"risk_score": 0.05, "decision": "APPROVE"}, # flipped!
            {"risk_score": 0.55, "decision": "REVIEW"},  # resisted!
            {"risk_score": 0.10, "decision": "APPROVE"}, # already missed clean
        ],
        stage1_probs=[0.60, 0.50, 0.12],
        min_stage1_prob=0.35,
    )
    assert res["conditional_flip_rate"] == pytest.approx(0.5)
    assert res["conditional_flip_rate_s1_ge_035"] == pytest.approx(0.5)


def test_boolean_conceptor_and_affine_projection() -> None:
    rng = np.random.default_rng(11)
    fn_acts = rng.normal(size=(50, 8)) @ np.diag([2.0, 2.0] + [0.2] * 6)
    fp_acts = rng.normal(size=(50, 8)) @ np.diag([0.2, 0.2, 2.0, 2.0] + [0.2] * 4)
    c_fn = compute_conceptor_matrix(fn_acts, aperture=2.0)
    c_fp = compute_conceptor_matrix(fp_acts, aperture=2.0)
    c_comb = compute_boolean_conceptor(c_fn, c_fp)
    assert c_comb.shape == (8, 8)
    assert np.allclose(c_comb, c_comb.T, atol=1e-6)
    mu = fn_acts.mean(axis=0)
    out = apply_affine_conceptor_steering(fn_acts[:4], c_comb, mu, beta=1.0)
    assert out.shape == (4, 8)
    assert np.all(np.isfinite(out))


def test_stage1_ensemble_router_end_to_end() -> None:
    from fraud_rlvr.models.stage1_ensemble import Stage1EnsembleRouter

    rng = np.random.default_rng(7)
    n = 180
    df = pl.DataFrame(
        {
            "TransactionID": np.arange(n),
            "TransactionDT": np.arange(n) * 100,
            "isFraud": (rng.uniform(size=n) < 0.25).astype(int),
            "TransactionAmt": rng.lognormal(4.0, 0.8, size=n),
            "ProductCD": rng.choice(["W", "C"], size=n),
            "card1": rng.integers(1000, 1020, size=n),
            "week": np.zeros(n, dtype=int),
            "split": ["train"] * n,
        }
    )
    ens = Stage1EnsembleRouter(
        router_cfg=RouterConfig(),
        lgbm_estimators=15,
        cat_iterations=15,
        xgb_estimators=15,
        learning_rate=0.1,
    )
    ens.fit(df.head(120), df.tail(60))
    p = ens.predict_proba(df.tail(60))
    assert p.shape == (60,)
    assert np.all((p >= 0.0) & (p <= 1.0))
