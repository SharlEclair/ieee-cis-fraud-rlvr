"""Stage-1 LightGBM router for fast IEEE-CIS grey-zone triage (v4: NaN unseen cats + decoded SHAP)."""

from __future__ import annotations

import re
from typing import Literal

import lightgbm as lgb
import numpy as np
import polars as pl

from fraud_rlvr.config import RouterConfig


RouteLabel = Literal["AUTO_APPROVE", "GREY_ZONE", "AUTO_BLOCK"]
_NON_FEATURE_COLS = {"TransactionID", "TransactionDT", "isFraud", "week", "split"}
# Unbounded cumulative count features drift 11x-18x across 6 months; prefer stationary rolling windows
_DRIFT_CUM_COLS = {
    "card1_tx_count_past",
    "uid_tx_count_past",
    "uid_deotte_tx_count_past",
    "email_tx_count_past",
    "device_tx_count_past",
}
_V_COL_RE = re.compile(r"^V\d+$")
_DOLLAR_COLS = {
    "TransactionAmt",
    "card1_amt_mean_past",
    "uid_amt_mean_past",
    "uid_deotte_amt_mean_past",
    "card1_amt_sum_24h",
    "uid_amt_sum_24h",
}


class Stage1LightGBMRouter:
    """Fast Stage-1 tabular LightGBM classifier with train-only category encoding and decoded SHAP."""

    def __init__(
        self,
        router_cfg: RouterConfig | None = None,
        n_estimators: int = 800,
        learning_rate: float = 0.03,
        random_state: int = 42,
        drop_drifting_cum_counts: bool = True,
    ) -> None:
        self.router_cfg = router_cfg or RouterConfig()
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.drop_drifting_cum_counts = drop_drifting_cum_counts
        self.feature_cols: list[str] = []
        self.cat_maps: dict[str, dict[str, int]] = {}
        self.inv_cat_maps: dict[str, dict[int, str]] = {}
        self.model: lgb.LGBMClassifier | None = None

    def _fit_encoders(self, df: pl.DataFrame) -> None:
        has_rolling = "card1_tx_count_24h" in df.columns
        excluded = set(_NON_FEATURE_COLS)
        if self.drop_drifting_cum_counts and has_rolling:
            excluded |= _DRIFT_CUM_COLS

        self.feature_cols = [c for c in df.columns if c not in excluded]
        self.cat_maps = {}
        self.inv_cat_maps = {}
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
                fwd = {val: idx for idx, val in enumerate(sorted(uniq))}
                self.cat_maps[col] = fwd
                self.inv_cat_maps[col] = {idx: val for val, idx in fwd.items()}

    def _transform(self, df: pl.DataFrame) -> np.ndarray:
        exprs: list[pl.Expr] = []
        for col in self.feature_cols:
            if col in self.cat_maps:
                mapping = self.cat_maps[col]
                # Encode unseen/null categories as NaN (never -1) so LightGBM routes them as missing
                exprs.append(
                    pl.col(col)
                    .cast(pl.Utf8)
                    .replace_strict(mapping, default=None, return_dtype=pl.Int32)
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
            num_leaves=96,
            min_child_samples=40,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=1.0,
            reg_lambda=5.0,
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
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )
        return self

    def predict_proba(self, df: pl.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Stage1LightGBMRouter must be fitted before predict_proba")
        if df.height == 0:
            return np.empty(0, dtype=np.float64)
        x = self._transform(df)
        return np.asarray(self.model.predict_proba(x)[:, 1], dtype=np.float64)

    def predict_top_shap_drivers(
        self, df: pl.DataFrame, top_k: int = 4
    ) -> list[dict[str, list[str]]]:
        """Extract decoded top positive (risk-up) and negative (risk-down) TreeSHAP drivers per row.

        Decodes categorical integer codes back to human-readable strings, formats dollar features,
        and collapses anonymous Vesta V1..V339 columns into a single `Vesta_Internal_Risk` driver.
        """
        if self.model is None:
            raise RuntimeError("Stage1LightGBMRouter must be fitted before predict_top_shap_drivers")
        if df.height == 0:
            return []
        x = self._transform(df)
        contribs = np.asarray(self.model.booster_.predict(x, pred_contrib=True), dtype=np.float64)
        shap_vals = contribs[:, :-1]
        val_matrix = np.asarray(x)

        v_indices = [i for i, c in enumerate(self.feature_cols) if _V_COL_RE.match(c)]
        non_v_indices = [i for i, c in enumerate(self.feature_cols) if not _V_COL_RE.match(c)]

        out: list[dict[str, list[str]]] = []
        for row_idx, row_shap in enumerate(shap_vals):
            items: list[tuple[float, str]] = []
            for col_idx in non_v_indices:
                s = float(row_shap[col_idx])
                if abs(s) <= 0.01:
                    continue
                col_name = self.feature_cols[col_idx]
                raw_val = val_matrix[row_idx, col_idx]
                if col_name in self.inv_cat_maps:
                    if np.isnan(raw_val):
                        val_str = "MISSING_OR_UNSEEN"
                    else:
                        val_str = self.inv_cat_maps[col_name].get(int(raw_val), str(int(raw_val)))
                elif isinstance(raw_val, (float, np.floating)):
                    if np.isnan(raw_val):
                        val_str = "MISSING"
                    elif col_name in _DOLLAR_COLS:
                        val_str = f"${float(raw_val):.2f}"
                    else:
                        val_str = f"{float(raw_val):.3g}"
                elif raw_val is None:
                    val_str = "MISSING"
                else:
                    val_str = str(raw_val)
                items.append((s, f"{col_name}={val_str} ({s:+.2f})"))

            if v_indices:
                v_sum = float(np.sum(row_shap[v_indices]))
                if abs(v_sum) > 0.05:
                    items.append((v_sum, f"Vesta_Internal_Risk ({v_sum:+.2f})"))

            pos = [label for s, label in sorted(items, key=lambda t: -t[0]) if s > 0.01][:top_k]
            neg = [label for s, label in sorted(items, key=lambda t: t[0]) if s < -0.01][:top_k]
            out.append({"risk_up": pos, "risk_down": neg})
        return out

    @classmethod
    def fit_predict_oof_temporal(
        cls,
        train_df: pl.DataFrame,
        n_folds: int = 4,
        router_cfg: RouterConfig | None = None,
        n_estimators: int = 500,
        learning_rate: float = 0.04,
        random_state: int = 42,
    ) -> tuple[np.ndarray, "Stage1LightGBMRouter"]:
        """Compute strictly causal expanding-window out-of-fold Stage-1 probabilities over week folds."""
        oof_probs, last_router, _ = cls.fit_predict_oof_temporal_with_folds(
            train_df,
            n_folds=n_folds,
            router_cfg=router_cfg,
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            random_state=random_state,
        )
        return oof_probs, last_router

    @classmethod
    def fit_predict_oof_temporal_with_folds(
        cls,
        train_df: pl.DataFrame,
        n_folds: int = 4,
        router_cfg: RouterConfig | None = None,
        n_estimators: int = 500,
        learning_rate: float = 0.04,
        random_state: int = 42,
    ) -> tuple[np.ndarray, "Stage1LightGBMRouter", dict[int, tuple[np.ndarray, "Stage1LightGBMRouter"]]]:
        """Strictly causal expanding-window OOF returning per-fold routers so Fold 0 can be excluded cleanly."""
        if "week" not in train_df.columns:
            raise ValueError("train_df must contain 'week' column for temporal OOF splitting")
        weeks = sorted(int(w) for w in train_df["week"].unique().to_list())
        fold_groups = np.array_split(np.array(weeks), min(n_folds, max(1, len(weeks))))
        oof_probs = np.zeros(train_df.height, dtype=np.float64)
        week_arr = train_df["week"].to_numpy()
        last_router: Stage1LightGBMRouter | None = None
        fold_routers: dict[int, tuple[np.ndarray, Stage1LightGBMRouter]] = {}

        for fold_idx, val_weeks in enumerate(fold_groups):
            val_set = set(int(w) for w in val_weeks)
            is_val = np.array([int(w) in val_set for w in week_arr], dtype=bool)
            fold_val = train_df.filter(pl.Series(is_val))
            min_val_week = min(val_set)
            if fold_idx == 0:
                fold_train = fold_val
                es_val = fold_val
            else:
                past_mask = np.array([int(w) < min_val_week for w in week_arr], dtype=bool)
                past_df = train_df.filter(pl.Series(past_mask)).sort(["TransactionDT", "TransactionID"])
                split_pt = max(1, int(past_df.height * 0.85))
                fold_train = past_df.slice(0, split_pt)
                es_val = past_df.slice(split_pt) if split_pt < past_df.height else fold_train
            router = cls(
                router_cfg=router_cfg,
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                random_state=random_state,
            )
            router.fit(fold_train, es_val)
            oof_probs[is_val] = router.predict_proba(fold_val)
            fold_routers[fold_idx] = (is_val, router)
            last_router = router

        assert last_router is not None
        return oof_probs, last_router, fold_routers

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
