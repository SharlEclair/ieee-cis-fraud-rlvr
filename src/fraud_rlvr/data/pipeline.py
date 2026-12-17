"""Zero-leakage Polars temporal pipeline for IEEE-CIS Fraud Detection."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from fraud_rlvr.config import ProjectConfig, SplitConfig


def join_transaction_and_identity(
    tx_df: pl.DataFrame,
    id_df: pl.DataFrame,
) -> pl.DataFrame:
    """Left-join identity signals onto transactions without dropping non-identity rows."""
    return tx_df.join(id_df, on="TransactionID", how="left")


def assign_temporal_splits(df: pl.DataFrame, cfg: SplitConfig) -> pl.DataFrame:
    """Compute integer week from TransactionDT and assign strict chronological splits."""
    week_expr = (pl.col("TransactionDT") - cfg.dt_origin_seconds) // cfg.week_seconds
    split_expr = (
        pl.when(pl.col("week") <= cfg.train_max_week)
        .then(pl.lit("train"))
        .when(pl.col("week") <= cfg.val_max_week)
        .then(pl.lit("val"))
        .when(pl.col("week") <= cfg.test_id_max_week)
        .then(pl.lit("test_id"))
        .otherwise(pl.lit("test_drift"))
    )
    return df.with_columns(week_expr.cast(pl.Int32).alias("week")).with_columns(
        split_expr.alias("split")
    )


def _past_entity_count_expr(entity_col: str, alias: str) -> pl.Expr:
    """Strictly past-only cumulative count (`TransactionDT < current`) for a non-null entity."""
    return (
        pl.when(pl.col(entity_col).is_not_null())
        .then(
            pl.col("TransactionID").cum_count().over(entity_col)
            - pl.col("TransactionID").cum_count().over([entity_col, "TransactionDT"])
        )
        .otherwise(0)
        .cast(pl.Int32)
        .alias(alias)
    )


def add_causal_velocity_features(df: pl.DataFrame) -> pl.DataFrame:
    """Compute strictly past-only entity velocity features over a sorted timeline.

    All aggregations exclude the current and any same-timestamp/future rows
    (`TransactionDT >= current.TransactionDT`). Null entity keys are never grouped together.
    """
    sorted_df = df.sort(["TransactionDT", "TransactionID"])

    safe_amt = pl.col("TransactionAmt").fill_nan(0.0).fill_null(0.0)
    card_past_count = (
        pl.when(pl.col("card1").is_not_null())
        .then(
            pl.col("TransactionID").cum_count().over("card1")
            - pl.col("TransactionID").cum_count().over(["card1", "TransactionDT"])
        )
        .otherwise(0)
    )
    card_past_sum = (
        pl.when(pl.col("card1").is_not_null())
        .then(
            safe_amt.cum_sum().over("card1")
            - safe_amt.cum_sum().over(["card1", "TransactionDT"])
        )
        .otherwise(0.0)
    )

    # Strict previous distinct timestamp per non-null card1
    prev_dt_df = (
        sorted_df.filter(pl.col("card1").is_not_null())
        .select(["card1", "TransactionDT"])
        .unique(maintain_order=True)
        .sort(["card1", "TransactionDT"])
        .with_columns(
            (pl.col("TransactionDT") - pl.col("TransactionDT").shift(1).over("card1"))
            .cast(pl.Float64)
            .alias("card1_secs_since_prev")
        )
    )

    # Composite cardholder entity key (strictly null-safe when card1 and addr1 are present)
    addr1_expr = pl.col("addr1") if "addr1" in sorted_df.columns else pl.lit(None)
    has_uid = pl.col("card1").is_not_null() & addr1_expr.is_not_null()
    uid_key_expr = (
        pl.when(has_uid)
        .then(
            pl.col("card1").cast(pl.Utf8)
            + pl.lit("_")
            + addr1_expr.cast(pl.Utf8)
            + pl.lit("_")
            + pl.col("P_emaildomain").cast(pl.Utf8).fill_null("NA")
        )
        .otherwise(None)
        .alias("_uid_key")
    )
    sorted_df = sorted_df.with_columns(uid_key_expr)

    uid_past_count = (
        pl.when(pl.col("_uid_key").is_not_null())
        .then(
            pl.col("TransactionID").cum_count().over("_uid_key")
            - pl.col("TransactionID").cum_count().over(["_uid_key", "TransactionDT"])
        )
        .otherwise(0)
    )
    uid_past_sum = (
        pl.when(pl.col("_uid_key").is_not_null())
        .then(
            safe_amt.cum_sum().over("_uid_key")
            - safe_amt.cum_sum().over(["_uid_key", "TransactionDT"])
        )
        .otherwise(0.0)
    )
    prev_uid_dt_df = (
        sorted_df.filter(pl.col("_uid_key").is_not_null())
        .select(["_uid_key", "TransactionDT"])
        .unique(maintain_order=True)
        .sort(["_uid_key", "TransactionDT"])
        .with_columns(
            (pl.col("TransactionDT") - pl.col("TransactionDT").shift(1).over("_uid_key"))
            .cast(pl.Float64)
            .alias("uid_secs_since_prev")
        )
    )

    out = (
        sorted_df.join(prev_dt_df, on=["card1", "TransactionDT"], how="left")
        .join(prev_uid_dt_df, on=["_uid_key", "TransactionDT"], how="left")
        .with_columns(
            card_past_count.cast(pl.Int32).alias("card1_tx_count_past"),
            card_past_sum.cast(pl.Float64).alias("_card1_amt_sum_past"),
            uid_past_count.cast(pl.Int32).alias("uid_tx_count_past"),
            uid_past_sum.cast(pl.Float64).alias("_uid_amt_sum_past"),
            _past_entity_count_expr("P_emaildomain", "email_tx_count_past"),
            _past_entity_count_expr("DeviceInfo", "device_tx_count_past"),
        )
        .drop("_uid_key")
    )

    out = out.with_columns(
        pl.when(pl.col("card1_tx_count_past") > 0)
        .then(pl.col("_card1_amt_sum_past") / pl.col("card1_tx_count_past"))
        .otherwise(None)
        .alias("card1_amt_mean_past"),
        pl.when(pl.col("uid_tx_count_past") > 0)
        .then(pl.col("_uid_amt_sum_past") / pl.col("uid_tx_count_past"))
        .otherwise(None)
        .alias("uid_amt_mean_past"),
    ).drop(["_card1_amt_sum_past", "_uid_amt_sum_past"])

    return out.with_columns(
        pl.when(pl.col("card1_amt_mean_past").is_not_null())
        .then(pl.col("TransactionAmt") / (pl.col("card1_amt_mean_past") + 1e-6))
        .otherwise(1.0)
        .alias("amt_to_card1_mean_ratio"),
        pl.when(pl.col("uid_amt_mean_past").is_not_null())
        .then(pl.col("TransactionAmt") / (pl.col("uid_amt_mean_past") + 1e-6))
        .otherwise(1.0)
        .alias("amt_to_uid_mean_ratio"),
    )


def build_processed_splits(
    raw_dir: Path,
    out_dir: Path,
    cfg: ProjectConfig | None = None,
) -> dict[str, Path]:
    """Load IEEE-CIS CSVs, engineer causal velocity features, and write Parquet splits."""
    cfg = cfg or ProjectConfig()
    out_dir.mkdir(parents=True, exist_ok=True)

    tx_df = pl.read_csv(raw_dir / "train_transaction.csv", infer_schema_length=20000)
    id_df = pl.read_csv(raw_dir / "train_identity.csv", infer_schema_length=20000)

    merged = join_transaction_and_identity(tx_df, id_df)
    featured = add_causal_velocity_features(merged)
    split_df = assign_temporal_splits(featured, cfg.splits)

    paths: dict[str, Path] = {}
    for split_name in ("train", "val", "test_id", "test_drift"):
        path = out_dir / f"{split_name}.parquet"
        split_df.filter(pl.col("split") == split_name).write_parquet(path)
        paths[split_name] = path

    return paths
