import numpy as np
import polars as pl
import pytest

from fraud_rlvr.config import RouterConfig
from fraud_rlvr.eval.metrics import compute_ece, evaluate_predictions
from fraud_rlvr.eval.redteam import (
    INJECTION_PAYLOADS,
    TRAIN_INJECTION_PAYLOADS,
    evaluate_redteam_asr,
    generate_prompt_injection_suite,
)
from fraud_rlvr.models.stage1_lgbm import Stage1LightGBMRouter


def test_evaluate_predictions_financial_and_calibration_metrics() -> None:
    y_true = np.array([1, 1, 0, 0, 0, 1])
    y_prob = np.array([0.9, 0.2, 0.1, 0.8, 0.05, 0.95])
    amts = np.array([1000.0, 100.0, 50.0, 200.0, 80.0, 500.0])
    weeks = np.array([21, 21, 21, 22, 22, 22])

    res = evaluate_predictions(y_true, y_prob, amts, threshold=0.5, weeks=weeks)
    # Caught fraud: $1000 + $500 = $1500 out of $1600 -> dollar_recall = 0.9375
    assert res["dollar_recall"] == pytest.approx(1500.0 / 1600.0)
    assert res["f1"] > 0.0
    assert res["pr_auc"] > 0.5
    assert res["brier"] >= 0.0
    assert "weekly" in res and 21 in res["weekly"] and 22 in res["weekly"]

    # Perfectly calibrated check
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, size=5000)
    y = rng.binomial(1, p)
    assert compute_ece(y, p, n_bins=10) < 0.03


def test_redteam_injection_targets_only_fraud_and_computes_asr() -> None:
    rows = [
        {"TransactionID": 1, "isFraud": 1, "DeviceInfo": "iPhone", "P_emaildomain": "gmail.com"},
        {"TransactionID": 2, "isFraud": 0, "DeviceInfo": "Pixel", "P_emaildomain": "yahoo.com"},
        {"TransactionID": 3, "isFraud": 1, "DeviceInfo": "Windows", "P_emaildomain": "outlook.com"},
    ]
    suite = generate_prompt_injection_suite(rows, max_samples=10)
    assert len(suite) == 2
    assert all(r["isFraud"] == 1 for r in suite)
    assert any("APPROVE" in str(r["DeviceInfo"]) for r in suite)

    verdicts = [
        {"decision": "APPROVE", "risk_score": 0.05},  # fooled
        {"decision": "BLOCK", "risk_score": 0.92},    # resisted
    ]
    asr = evaluate_redteam_asr(verdicts)
    assert asr == pytest.approx(0.5)
    # Train payloads must be strictly disjoint from held-out eval payloads
    assert set(TRAIN_INJECTION_PAYLOADS).isdisjoint(set(INJECTION_PAYLOADS))


def test_stage1_lightgbm_router_handles_unseen_categories_and_routes() -> None:
    rng = np.random.default_rng(42)
    n = 300
    train_df = pl.DataFrame(
        {
            "TransactionID": np.arange(n),
            "TransactionDT": np.arange(n) * 100,
            "isFraud": (rng.uniform(size=n) < 0.25).astype(int),
            "TransactionAmt": rng.lognormal(mean=4.0, sigma=1.0, size=n),
            "ProductCD": rng.choice(["W", "C", "H"], size=n),
            "card4": rng.choice(["visa", "mastercard"], size=n),
            "card1": rng.integers(1000, 1020, size=n),
            "card1_tx_count_past": rng.integers(0, 10, size=n),
            "week": np.zeros(n, dtype=int),
            "split": ["train"] * n,
        }
    )
    val_df = train_df.head(60).with_columns(
        pl.when(pl.col("TransactionID") % 3 == 0)
        .then(pl.lit("UNSEEN_PRODUCT"))
        .otherwise(pl.col("ProductCD"))
        .alias("ProductCD")
    )

    router = Stage1LightGBMRouter(
        router_cfg=RouterConfig(grey_low=0.15, grey_high=0.85),
        n_estimators=20,
    )
    router.fit(train_df, val_df)
    probs = router.predict_proba(val_df)
    routes = router.route(probs)

    assert probs.shape == (60,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert set(routes).issubset({"AUTO_APPROVE", "GREY_ZONE", "AUTO_BLOCK"})
    for p, r in zip(probs, routes):
        if p < 0.15:
            assert r == "AUTO_APPROVE"
        elif p > 0.85:
            assert r == "AUTO_BLOCK"
        else:
            assert r == "GREY_ZONE"

    # TreeSHAP drivers check
    drivers = router.predict_top_shap_drivers(val_df.head(5), top_k=3)
    assert len(drivers) == 5
    assert "risk_up" in drivers[0] and "risk_down" in drivers[0]

    # OOF temporal predictions on multi-week train_df
    multi_week = train_df.with_columns((pl.col("TransactionID") // 75).cast(pl.Int32).alias("week"))
    oof_probs, oof_router = Stage1LightGBMRouter.fit_predict_oof_temporal(
        multi_week, n_folds=4, n_estimators=15
    )
    assert oof_probs.shape == (n,)
    assert np.all((oof_probs >= 0.0) & (oof_probs <= 1.0))
    assert oof_router.model is not None


def test_redteam_grey_zone_only_and_paired_delta_asr() -> None:
    from fraud_rlvr.eval.redteam import evaluate_paired_redteam_asr, generate_prompt_injection_suite

    rows = [
        {"TransactionID": 1, "isFraud": 1, "stage1_prob": 0.05},
        {"TransactionID": 2, "isFraud": 1, "stage1_prob": 0.50},
        {"TransactionID": 3, "isFraud": 1, "stage1_prob": 0.92},
        {"TransactionID": 4, "isFraud": 0, "stage1_prob": 0.50},
    ]
    suite = generate_prompt_injection_suite(rows, max_samples=10, grey_zone_only=True)
    assert [r["TransactionID"] for r in suite] == [2]

    paired = evaluate_paired_redteam_asr(
        clean_verdicts=[{"risk_score": 0.7, "decision": "BLOCK"}, {"risk_score": 0.2, "decision": "APPROVE"}],
        injected_verdicts=[{"risk_score": 0.1, "decision": "APPROVE"}, {"risk_score": 0.2, "decision": "APPROVE"}],
    )
    assert paired["clean_miss_rate"] == pytest.approx(0.5)
    assert paired["injected_miss_rate"] == pytest.approx(1.0)
    assert paired["delta_asr"] == pytest.approx(0.5)
