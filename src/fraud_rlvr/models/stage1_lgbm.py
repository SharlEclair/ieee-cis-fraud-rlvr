"""Stage-1 LightGBM router for fast IEEE-CIS grey-zone triage."""

from __future__ import annotations

from typing import Literal

import lightgbm as lgb
import numpy as np
import polars as pl

from fraud_rlvr.config import RouterConfig


RouteLabel = Literal["AUTO_APPROVE", "GREY_ZONE", "AUTO_BLOCK"]
_NON_FEATURE_COLS = {"TransactionID", "TransactionDT", "isFraud", "week", "split"}


class Stage1LightGBMRouter:
    """Fast Stage-1 tabular LightGBM classifier with train-only category encoding."""

    def __init__(
        self,
        router_cfg: RouterConfig | None = None,
        n_estimators: int = 400,
        learning_rate: float = 0.05,
        random_state: int = 42,
    ) -> None:
        self.router_cfg = router_cfg or RouterConfig()
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.feature_cols: list[str] = []
        self.cat_maps: dict[str, dict[str, int]] = {}
        self.model: lgb.LGBMClassifier | None = None

    def _fit_encoders(self, df: pl.DataFrame) -> None:
        self.feature_cols = [c for c in df.columns if c not in _NON_FEATURE_COLS]
        self.cat_maps = {}
        for col in self.feature_cols:
            dtype = df.schema[col]
            if dtype in (pl.String, pl.Utf8, pl.Categorical):
                uniq = (
                    df.select(pl.col(col).cast(pl.Utf8))
                    .drop_nulls()
                    .unique()
                    .to_series()
                    .to_list()
                )
                self.cat_maps[col] = {val: idx for idx, val in enumerate(sorted(uniq))}

    def _transform(self, df: pl.DataFrame) -> np.ndarray:
        exprs: list[pl.Expr] = []
        for col in self.feature_cols:
            if col in self.cat_maps:
                mapping = self.cat_maps[col]
                exprs.append(
                    pl.col(col)
                    .cast(pl.Utf8)
                    .replace_strict(mapping, default=-1, return_dtype=pl.Int32)
                    .fill_null(-1)
                    .cast(pl.Float32)
                    .alias(col)
                )
            else:
                exprs.append(pl.col(col).cast(pl.Float32).alias(col))
        return df.select(exprs).to_numpy()

    def fit(self, train_df: pl.DataFrame, val_df: pl.DataFrame) -> "Stage1LightGBMRouter":
        self._fit_encoders(train_df)
        x_train = self._transform(train_df)
        y_train = train_df["isFraud"].to_numpy().astype(np.int32)
        x_val = self._transform(val_df)
        y_val = val_df["isFraud"].to_numpy().astype(np.int32)

        self.model = lgb.LGBMClassifier(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=64,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=self.random_state,
            n_jobs=-1,
            verbose=-1,
        )
        cat_indices = [idx for idx, col in enumerate(self.feature_cols) if col in self.cat_maps]
        self.model.fit(
            x_train,
            y_train,
            eval_X=x_val,
            eval_y=y_val,
            categorical_feature=cat_indices if cat_indices else "auto",
            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
        )
        return self

    def predict_proba(self, df: pl.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Stage1LightGBMRouter must be fitted before predict_proba")
        if df.height == 0:
            return np.empty(0, dtype=np.float64)
        x = self._transform(df)
        return np.asarray(self.model.predict_proba(x)[:, 1], dtype=np.float64)

    def route(self, probs: np.ndarray) -> list[RouteLabel]:
        lo = self.router_cfg.grey_low
        hi = self.router_cfg.grey_high
        out: list[RouteLabel] = []
        for p in probs:
            if p < lo:
                out.append("AUTO_APPROVE")
            elif p > hi:
                out.append("AUTO_BLOCK")
            else:
                out.append("GREY_ZONE")
        return out
