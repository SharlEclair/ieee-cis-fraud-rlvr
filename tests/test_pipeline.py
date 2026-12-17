import polars as pl
import pytest

from fraud_rlvr.config import SplitConfig
from fraud_rlvr.data.pipeline import (
    add_causal_velocity_features,
    assign_temporal_splits,
    join_transaction_and_identity,
)


def test_temporal_split_boundaries() -> None:
    week_sec = 7 * 86400
    origin = 86400
    df = pl.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4, 5, 6],
            "TransactionDT": [
                origin,                      # week 0 -> train
                origin + 17 * week_sec,      # week 17 -> train
                origin + 18 * week_sec,      # week 18 -> val
                origin + 20 * week_sec,      # week 20 -> val
                origin + 21 * week_sec,      # week 21 -> test_id
                origin + 24 * week_sec,      # week 24 -> test_drift
            ],
        }
    )
    out = assign_temporal_splits(df, SplitConfig())
    assert out["week"].to_list() == [0, 17, 18, 20, 21, 24]
    assert out["split"].to_list() == [
        "train",
        "train",
        "val",
        "val",
        "test_id",
        "test_drift",
    ]


def test_past_only_velocity_zero_future_leakage() -> None:
    base_df = pl.DataFrame(
        {
            "TransactionID": [10, 20, 30, 40, 50],
            "TransactionDT": [1000, 1060, 1200, 2000, 2500],
            "TransactionAmt": [50.0, 150.0, 100.0, 999.0, 1200.0],
            "card1": [1001, 1001, 1001, 1001, 2002],
            "P_emaildomain": ["gmail.com", "gmail.com", None, "gmail.com", None],
            "DeviceInfo": ["iOS", "iOS", None, "Android", None],
        }
    )
    # Mutate future rows (t >= 2000) and append extra future rows
    mutated_future_df = pl.DataFrame(
        {
            "TransactionID": [10, 20, 30, 40, 50, 60],
            "TransactionDT": [1000, 1060, 1200, 2000, 2500, 3000],
            "TransactionAmt": [50.0, 150.0, 100.0, 99999.0, 88888.0, 77777.0],
            "card1": [1001, 1001, 1001, 1001, 2002, 1001],
            "P_emaildomain": ["gmail.com", "gmail.com", None, "gmail.com", None, "gmail.com"],
            "DeviceInfo": ["iOS", "iOS", None, "Android", None, "iOS"],
        }
    )

    out_base = add_causal_velocity_features(base_df)
    out_mut = add_causal_velocity_features(mutated_future_df)

    velocity_cols = [
        "card1_tx_count_past",
        "card1_amt_mean_past",
        "card1_secs_since_prev",
        "amt_to_card1_mean_ratio",
        "email_tx_count_past",
        "device_tx_count_past",
    ]

    # Rows with t < 2000 (first 3 rows) must be bit-for-bit identical
    early_base = out_base.filter(pl.col("TransactionDT") < 2000).select(velocity_cols)
    early_mut = out_mut.filter(pl.col("TransactionDT") < 2000).select(velocity_cols)
    assert early_base.equals(early_mut)

    # Check exact causal values on row 3 (id=30, 3rd tx for card1=1001; prior amts 50, 150 -> mean 100)
    row30 = out_base.filter(pl.col("TransactionID") == 30).to_dicts()[0]
    assert row30["card1_tx_count_past"] == 2
    assert row30["card1_amt_mean_past"] == pytest.approx(100.0)
    assert row30["card1_secs_since_prev"] == pytest.approx(140.0)
    assert row30["amt_to_card1_mean_ratio"] == pytest.approx(1.0)
    # Null P_emaildomain & DeviceInfo must NOT inherit counts from prior nulls or non-nulls
    assert row30["email_tx_count_past"] == 0
    assert row30["device_tx_count_past"] == 0

    # Row 5 (id=50, also null email/device) must still have 0 past count (nulls not grouped)
    row50 = out_base.filter(pl.col("TransactionID") == 50).to_dicts()[0]
    assert row50["email_tx_count_past"] == 0
    assert row50["device_tx_count_past"] == 0


def test_same_timestamp_rows_do_not_leak_and_nan_amt_does_not_propagate() -> None:
    df = pl.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4],
            "TransactionDT": [1000, 1000, 1500, 2000],
            "TransactionAmt": [float("nan"), 200.0, 100.0, 300.0],
            "card1": [99, 99, 99, 99],
            "P_emaildomain": ["a.com", "a.com", "a.com", "a.com"],
            "DeviceInfo": ["dev", "dev", "dev", "dev"],
        }
    )
    out = add_causal_velocity_features(df)
    rows = {r["TransactionID"]: r for r in out.to_dicts()}
    # Both id=1 and id=2 share TransactionDT=1000 -> neither may see the other
    assert rows[1]["card1_tx_count_past"] == 0
    assert rows[2]["card1_tx_count_past"] == 0
    assert rows[2]["email_tx_count_past"] == 0
    assert rows[2]["device_tx_count_past"] == 0
    assert rows[2]["card1_secs_since_prev"] is None
    # id=3 at t=1500 sees both t=1000 rows, and NaN amt on id=1 must NOT turn mean into NaN
    assert rows[3]["card1_tx_count_past"] == 2
    assert rows[3]["card1_secs_since_prev"] == pytest.approx(500.0)
    assert rows[3]["card1_amt_mean_past"] == pytest.approx(100.0)  # (0 + 200) / 2 or finite >= 0
    assert rows[4]["card1_tx_count_past"] == 3


def test_composite_uid_velocity_is_strictly_causal_and_null_safe() -> None:
    df = pl.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4],
            "TransactionDT": [1000, 1000, 1500, 2000],
            "TransactionAmt": [40.0, 60.0, 120.0, 80.0],
            "card1": [101, 101, 101, 101],
            "addr1": [315.0, 315.0, 315.0, None],
            "P_emaildomain": ["gmail.com", "gmail.com", "gmail.com", "gmail.com"],
            "DeviceInfo": ["iOS", "iOS", "iOS", "iOS"],
        }
    )
    out = add_causal_velocity_features(df)
    rows = {r["TransactionID"]: r for r in out.to_dicts()}
    # Same timestamp id=1 and id=2 cannot see each other
    assert rows[1]["uid_tx_count_past"] == 0
    assert rows[2]["uid_tx_count_past"] == 0
    assert rows[2]["uid_secs_since_prev"] is None
    # id=3 sees both t=1000 rows for (101, 315.0, gmail.com) -> mean 50.0, ratio 2.4x
    assert rows[3]["uid_tx_count_past"] == 2
    assert rows[3]["uid_amt_mean_past"] == pytest.approx(50.0)
    assert rows[3]["amt_to_uid_mean_ratio"] == pytest.approx(2.4)
    assert rows[3]["uid_secs_since_prev"] == pytest.approx(500.0)
    # id=4 has addr1=None -> null-safe: uid_tx_count_past == 0
    assert rows[4]["uid_tx_count_past"] == 0


def test_handles_missing_identity_rows() -> None:
    tx = pl.DataFrame(
        {
            "TransactionID": [1, 2, 3],
            "TransactionDT": [100, 200, 300],
            "TransactionAmt": [10.0, 20.0, 30.0],
        }
    )
    identity = pl.DataFrame(
        {
            "TransactionID": [2],
            "DeviceType": ["mobile"],
            "DeviceInfo": ["Pixel 9"],
        }
    )
    joined = join_transaction_and_identity(tx, identity)
    assert joined.height == 3
    assert joined.filter(pl.col("TransactionID") == 1)["DeviceType"].item() is None
    assert joined.filter(pl.col("TransactionID") == 2)["DeviceInfo"].item() == "Pixel 9"
