"""Zero-leakage Polars temporal pipeline for IEEE-CIS Fraud Detection (v4)."""

from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import polars as pl

from fraud_rlvr.config import ProjectConfig, SplitConfig


_D_ORIGIN_COLS = ("D1", "D2", "D3", "D4", "D10", "D15")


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


def _rolling_past_count_expr(entity_col: str, window_size: str, alias: str) -> pl.Expr:
    """Strictly past-only rolling window count `[t - window, t)` for a non-null entity."""
    return (
        pl.when(pl.col(entity_col).is_not_null())
        .then(
            pl.col("_one")
            .rolling_sum_by("TransactionDT", window_size=window_size, closed="left")
            .over(entity_col)
        )
        .otherwise(0)
        .fill_null(0)
        .cast(pl.Int32)
        .alias(alias)
    )


def _rolling_past_amt_sum_expr(entity_col: str, window_size: str, alias: str) -> pl.Expr:
    """Strictly past-only rolling window amount sum `[t - window, t)` for a non-null entity."""
    return (
        pl.when(pl.col(entity_col).is_not_null())
        .then(
            pl.col("_safe_amt")
            .rolling_sum_by("TransactionDT", window_size=window_size, closed="left")
            .over(entity_col)
        )
        .otherwise(0.0)
        .fill_null(0.0)
        .cast(pl.Float64)
        .alias(alias)
    )


def _parse_browser_family(col_name: str) -> pl.Expr:
    low = pl.col(col_name).cast(pl.Utf8).str.to_lowercase()
    return (
        pl.when(pl.col(col_name).is_null())
        .then(pl.lit("MISSING"))
        .when(low.str.contains("chrome"))
        .then(pl.lit("chrome"))
        .when(low.str.contains("safari"))
        .then(pl.lit("safari"))
        .when(low.str.contains("firefox"))
        .then(pl.lit("firefox"))
        .when(low.str.contains("edge"))
        .then(pl.lit("edge"))
        .when(low.str.contains("samsung"))
        .then(pl.lit("samsung"))
        .when(low.str.contains("ie "))
        .then(pl.lit("ie"))
        .when(low.str.contains("opera"))
        .then(pl.lit("opera"))
        .otherwise(pl.lit("other"))
        .alias("browser_family")
    )


def _parse_os_family(col_name: str) -> pl.Expr:
    low = pl.col(col_name).cast(pl.Utf8).str.to_lowercase()
    return (
        pl.when(pl.col(col_name).is_null())
        .then(pl.lit("MISSING"))
        .when(low.str.contains("windows"))
        .then(pl.lit("windows"))
        .when(low.str.contains("ios"))
        .then(pl.lit("ios"))
        .when(low.str.contains("android"))
        .then(pl.lit("android"))
        .when(low.str.contains("mac"))
        .then(pl.lit("mac"))
        .when(low.str.contains("linux"))
        .then(pl.lit("linux"))
        .otherwise(pl.lit("other"))
        .alias("os_family")
    )


def _parse_device_brand(col_name: str) -> pl.Expr:
    low = pl.col(col_name).cast(pl.Utf8).str.to_lowercase()
    return (
        pl.when(pl.col(col_name).is_null())
        .then(pl.lit("MISSING"))
        .when(low.str.contains("windows") | low.str.contains("trident"))
        .then(pl.lit("windows"))
        .when(low.str.contains("ios") | low.str.contains("iphone") | low.str.contains("ipad"))
        .then(pl.lit("ios"))
        .when(low.str.contains("macos") | low.str.contains("mac"))
        .then(pl.lit("macos"))
        .when(low.str.contains("sm-") | low.str.contains("samsung") | low.str.contains("gt-"))
        .then(pl.lit("samsung"))
        .when(low.str.contains("huawei") | low.str.contains("ale-") | low.str.contains("pra-"))
        .then(pl.lit("huawei"))
        .when(low.str.contains("lg"))
        .then(pl.lit("lg"))
        .when(low.str.contains("moto"))
        .then(pl.lit("moto"))
        .when(low.str.contains("pixel"))
        .then(pl.lit("pixel"))
        .otherwise(pl.lit("other"))
        .alias("device_brand")
    )


def add_causal_velocity_features(df: pl.DataFrame) -> pl.DataFrame:
    """Compute strictly past-only entity velocity, stationary rolling windows, Deotte UIDs, and metadata.

    All aggregations exclude the current and any same-timestamp/future rows
    (`TransactionDT >= current.TransactionDT`). Null entity keys are never grouped together.
    """
    sorted_df = df.sort(["TransactionDT", "TransactionID"])

    safe_amt = pl.col("TransactionAmt").fill_nan(0.0).fill_null(0.0)
    sorted_df = sorted_df.with_columns(
        safe_amt.cast(pl.Float64).alias("_safe_amt"),
        pl.lit(1, dtype=pl.Int32).alias("_one"),
        ((pl.col("TransactionDT") // 3600) % 24).cast(pl.Int16).alias("hour_of_day"),
        ((pl.col("TransactionDT") // 86400) % 7).cast(pl.Int16).alias("day_of_week"),
        (safe_amt.clip(lower_bound=0.0) + 1.0).log().cast(pl.Float32).alias("log_amt"),
        ((safe_amt * 100.0).round(0).cast(pl.Int64) % 100).cast(pl.Int16).alias("amt_cents"),
    )

    # Stationary Deotte D_k_origin anchor features (account creation day proxy)
    d_origin_exprs: list[pl.Expr] = []
    for d_col in _D_ORIGIN_COLS:
        if d_col in sorted_df.columns:
            d_origin_exprs.append(
                pl.when(pl.col(d_col).is_not_null())
                .then(((pl.col("TransactionDT").cast(pl.Float64) / 86400.0) - pl.col(d_col).cast(pl.Float64)).round(0))
                .otherwise(None)
                .cast(pl.Float32)
                .alias(f"{d_col}_origin")
            )
    if d_origin_exprs:
        sorted_df = sorted_df.with_columns(d_origin_exprs)

    # Parsed semantic metadata features (eliminates OOV browser/OS/device drift)
    meta_exprs: list[pl.Expr] = []
    if "P_emaildomain" in sorted_df.columns and "R_emaildomain" in sorted_df.columns:
        meta_exprs.append(
            pl.when(pl.col("P_emaildomain").is_null() | pl.col("R_emaildomain").is_null())
            .then(pl.lit(-1))
            .when(pl.col("P_emaildomain") == pl.col("R_emaildomain"))
            .then(pl.lit(1))
            .otherwise(pl.lit(0))
            .cast(pl.Int8)
            .alias("p_r_email_match")
        )
    if "id_31" in sorted_df.columns:
        meta_exprs.append(_parse_browser_family("id_31"))
    if "id_30" in sorted_df.columns:
        meta_exprs.append(_parse_os_family("id_30"))
    if "DeviceInfo" in sorted_df.columns:
        meta_exprs.append(_parse_device_brand("DeviceInfo"))
    if meta_exprs:
        sorted_df = sorted_df.with_columns(meta_exprs)

    # Null-safe composite cardholder UID (fixes the 41% addr1=NULL ProductCD=='C' blind spot!)
    addr1_expr = pl.col("addr1") if "addr1" in sorted_df.columns else pl.lit(None)
    p_email_expr = (
        pl.col("P_emaildomain").cast(pl.Utf8).fill_null("NA")
        if "P_emaildomain" in sorted_df.columns
        else pl.lit("NA")
    )
    uid_key_expr = (
        pl.when(pl.col("card1").is_not_null())
        .then(
            pl.col("card1").cast(pl.Utf8)
            + pl.lit("_")
            + addr1_expr.cast(pl.Utf8).fill_null("NA")
            + pl.lit("_")
            + p_email_expr
        )
        .otherwise(None)
        .alias("_uid_key")
    )

    # Deotte UID using D1_origin (when available)
    d1_orig_expr = (
        pl.col("D1_origin").cast(pl.Utf8).fill_null("NA")
        if "D1_origin" in sorted_df.columns
        else pl.lit("NA")
    )
    uid_deotte_expr = (
        pl.when(pl.col("card1").is_not_null())
        .then(
            pl.col("card1").cast(pl.Utf8)
            + pl.lit("_")
            + addr1_expr.cast(pl.Utf8).fill_null("NA")
            + pl.lit("_")
            + d1_orig_expr
        )
        .otherwise(None)
        .alias("_uid_deotte")
    )
    sorted_df = sorted_df.with_columns([uid_key_expr, uid_deotte_expr])

    # Strictly causal cumulative stats for card1, uid, uid_deotte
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
            pl.col("_safe_amt").cum_sum().over("card1")
            - pl.col("_safe_amt").cum_sum().over(["card1", "TransactionDT"])
        )
        .otherwise(0.0)
    )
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
            pl.col("_safe_amt").cum_sum().over("_uid_key")
            - pl.col("_safe_amt").cum_sum().over(["_uid_key", "TransactionDT"])
        )
        .otherwise(0.0)
    )
    uid_deotte_past_count = (
        pl.when(pl.col("_uid_deotte").is_not_null())
        .then(
            pl.col("TransactionID").cum_count().over("_uid_deotte")
            - pl.col("TransactionID").cum_count().over(["_uid_deotte", "TransactionDT"])
        )
        .otherwise(0)
    )
    uid_deotte_past_sum = (
        pl.when(pl.col("_uid_deotte").is_not_null())
        .then(
            pl.col("_safe_amt").cum_sum().over("_uid_deotte")
            - pl.col("_safe_amt").cum_sum().over(["_uid_deotte", "TransactionDT"])
        )
        .otherwise(0.0)
    )

    # Strictly previous distinct timestamp per entity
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
    prev_deotte_dt_df = (
        sorted_df.filter(pl.col("_uid_deotte").is_not_null())
        .select(["_uid_deotte", "TransactionDT"])
        .unique(maintain_order=True)
        .sort(["_uid_deotte", "TransactionDT"])
        .with_columns(
            (pl.col("TransactionDT") - pl.col("TransactionDT").shift(1).over("_uid_deotte"))
            .cast(pl.Float64)
            .alias("uid_deotte_secs_since_prev")
        )
    )

    # Stationary strictly causal rolling windows (1h, 24h, 7d)
    rolling_exprs: list[pl.Expr] = [
        _rolling_past_count_expr("card1", "3600i", "card1_tx_count_1h"),
        _rolling_past_count_expr("card1", "86400i", "card1_tx_count_24h"),
        _rolling_past_count_expr("card1", "604800i", "card1_tx_count_7d"),
        _rolling_past_amt_sum_expr("card1", "86400i", "card1_amt_sum_24h"),
        _rolling_past_count_expr("_uid_key", "3600i", "uid_tx_count_1h"),
        _rolling_past_count_expr("_uid_key", "86400i", "uid_tx_count_24h"),
        _rolling_past_count_expr("_uid_key", "604800i", "uid_tx_count_7d"),
        _rolling_past_amt_sum_expr("_uid_key", "86400i", "uid_amt_sum_24h"),
        _rolling_past_count_expr("_uid_deotte", "86400i", "uid_deotte_tx_count_24h"),
        _rolling_past_count_expr("_uid_deotte", "604800i", "uid_deotte_tx_count_7d"),
    ]
    if "P_emaildomain" in sorted_df.columns:
        rolling_exprs.extend(
            [
                _rolling_past_count_expr("P_emaildomain", "86400i", "email_tx_count_24h"),
                _rolling_past_count_expr("P_emaildomain", "604800i", "email_tx_count_7d"),
            ]
        )
    if "DeviceInfo" in sorted_df.columns:
        rolling_exprs.extend(
            [
                _rolling_past_count_expr("DeviceInfo", "86400i", "device_tx_count_24h"),
                _rolling_past_count_expr("DeviceInfo", "604800i", "device_tx_count_7d"),
            ]
        )

    base_cum_exprs: list[pl.Expr] = [
        card_past_count.cast(pl.Int32).alias("card1_tx_count_past"),
        card_past_sum.cast(pl.Float64).alias("_card1_amt_sum_past"),
        uid_past_count.cast(pl.Int32).alias("uid_tx_count_past"),
        uid_past_sum.cast(pl.Float64).alias("_uid_amt_sum_past"),
        uid_deotte_past_count.cast(pl.Int32).alias("uid_deotte_tx_count_past"),
        uid_deotte_past_sum.cast(pl.Float64).alias("_uid_deotte_amt_sum_past"),
    ]
    if "P_emaildomain" in sorted_df.columns:
        base_cum_exprs.append(_past_entity_count_expr("P_emaildomain", "email_tx_count_past"))
    if "DeviceInfo" in sorted_df.columns:
        base_cum_exprs.append(_past_entity_count_expr("DeviceInfo", "device_tx_count_past"))

    out = (
        sorted_df.join(prev_dt_df, on=["card1", "TransactionDT"], how="left")
        .join(prev_uid_dt_df, on=["_uid_key", "TransactionDT"], how="left")
        .join(prev_deotte_dt_df, on=["_uid_deotte", "TransactionDT"], how="left")
        .with_columns(base_cum_exprs + rolling_exprs)
        .drop(["_uid_key", "_uid_deotte", "_safe_amt", "_one"])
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
        pl.when(pl.col("uid_deotte_tx_count_past") > 0)
        .then(pl.col("_uid_deotte_amt_sum_past") / pl.col("uid_deotte_tx_count_past"))
        .otherwise(None)
        .alias("uid_deotte_amt_mean_past"),
    ).drop(["_card1_amt_sum_past", "_uid_amt_sum_past", "_uid_deotte_amt_sum_past"])

    return out.with_columns(
        pl.when(pl.col("card1_amt_mean_past").is_not_null())
        .then(pl.col("TransactionAmt") / (pl.col("card1_amt_mean_past") + 1e-6))
        .otherwise(1.0)
        .alias("amt_to_card1_mean_ratio"),
        pl.when(pl.col("uid_amt_mean_past").is_not_null())
        .then(pl.col("TransactionAmt") / (pl.col("uid_amt_mean_past") + 1e-6))
        .otherwise(1.0)
        .alias("amt_to_uid_mean_ratio"),
        pl.when(pl.col("uid_deotte_amt_mean_past").is_not_null())
        .then(pl.col("TransactionAmt") / (pl.col("uid_deotte_amt_mean_past") + 1e-6))
        .otherwise(1.0)
        .alias("amt_to_uid_deotte_mean_ratio"),
    )


def extract_recent_history(
    full_df: pl.DataFrame,
    target_tx_ids: set[int],
    max_history: int = 5,
) -> dict[int, list[dict[str, Any]]]:
    """Extract strictly past (`TransactionDT < current`) transactions per null-safe UID for target IDs."""
    if not target_tx_ids or full_df.height == 0:
        return {}
    cols = ["TransactionID", "TransactionDT", "TransactionAmt", "card1"]
    for opt in ("addr1", "P_emaildomain", "ProductCD"):
        if opt in full_df.columns:
            cols.append(opt)

    ordered = full_df.select(cols).sort(["TransactionDT", "TransactionID"])
    history_by_uid: dict[str, deque[tuple[int, float, str]]] = defaultdict(
        lambda: deque(maxlen=max_history + 8)
    )
    out: dict[int, list[dict[str, Any]]] = {}

    for row in ordered.iter_rows(named=True):
        card1 = row["card1"]
        if card1 is None:
            continue
        addr1 = row.get("addr1")
        p_email = row.get("P_emaildomain")
        uid = f"{card1}_{'NA' if addr1 is None else addr1}_{'NA' if p_email is None else p_email}"
        tx_id = int(row["TransactionID"])
        dt = int(row["TransactionDT"])
        amt = float(row["TransactionAmt"]) if row["TransactionAmt"] is not None else 0.0
        prod = str(row.get("ProductCD") or "UNK")

        if tx_id in target_tx_ids:
            past = [
                {
                    "dt_delta": dt - prev_dt,
                    "TransactionAmt": prev_amt,
                    "ProductCD": prev_prod,
                }
                for (prev_dt, prev_amt, prev_prod) in reversed(history_by_uid[uid])
                if prev_dt < dt
            ][:max_history]
            if past:
                out[tx_id] = past

        history_by_uid[uid].append((dt, amt, prod))

    return out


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
