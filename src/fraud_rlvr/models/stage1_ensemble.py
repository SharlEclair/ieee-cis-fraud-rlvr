"""Stage-1 Multi-GBDT Ensemble (LightGBM + CatBoost + XGBoost) with val calibration (v4)."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from catboost import CatBoostClassifier
from sklearn.isotonic import IsotonicRegression
from xgboost import XGBClassifier

from fraud_rlvr.config import RouterConfig
from fraud_rlvr.models.stage1_lgbm import RouteLabel, Stage1LightGBMRouter


class Stage1EnsembleRouter:
    """Calibrated LightGBM + CatBoost + XGBoost Stage-1 ensemble with decoded LightGBM SHAP."""

    def __init__(
        self,
        router_cfg: RouterConfig | None = None,
        lgbm_estimators: int = 1000,
        cat_iterations: int = 1000,
        xgb_estimators: int = 800,
        learning_rate: float = 0.03,
        random_state: int = 42,
        weights: tuple[float, float, float] = (0.40, 0.35, 0.25),
    ) -> None:
        self.router_cfg = router_cfg or RouterConfig()
        self.lgbm_estimators = lgbm_estimators
        self.cat_iterations = cat_iterations
        self.xgb_estimators = xgb_estimators
        self.learning_rate = learning_rate
        self.random_state = random_state
        w_sum = sum(weights)
        self.weights = tuple(w / w_sum for w in weights)

        self.lgbm_router = Stage1LightGBMRouter(
            router_cfg=self.router_cfg,
            n_estimators=lgbm_estimators,
            learning_rate=learning_rate,
            random_state=random_state,
        )
        self.cat_model: CatBoostClassifier | None = None
        self.xgb_model: XGBClassifier | None = None
        self.calibrator: IsotonicRegression | None = None
        self.feature_cols: list[str] = []
        self.cat_cols: list[str] = []

    def _to_catboost_df(self, df: pl.DataFrame) -> Any:
        pdf = df.select(self.feature_cols).to_pandas()
        for col in self.cat_cols:
            pdf[col] = pdf[col].astype("object").where(pdf[col].notna(), "MISSING").astype(str)
        return pdf

    def fit(self, train_df: pl.DataFrame, val_df: pl.DataFrame) -> "Stage1EnsembleRouter":
        # 1. LightGBM
        self.lgbm_router.fit(train_df, val_df)
        print("    [Stage1Ensemble] LightGBM fitted.", flush=True)
        self.feature_cols = list(self.lgbm_router.feature_cols)
        self.cat_cols = list(self.lgbm_router.cat_maps.keys())

        x_tr_num = self.lgbm_router._transform(train_df)
        y_tr = train_df["isFraud"].to_numpy().astype(np.int32)
        x_va_num = self.lgbm_router._transform(val_df)
        y_va = val_df["isFraud"].to_numpy().astype(np.int32)

        # 2. XGBoost (hist, native NaN handling)
        self.xgb_model = XGBClassifier(
            n_estimators=self.xgb_estimators,
            learning_rate=self.learning_rate,
            max_depth=8,
            min_child_weight=20,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=1.0,
            reg_lambda=5.0,
            tree_method="hist",
            eval_metric="aucpr",
            early_stopping_rounds=50,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.xgb_model.fit(x_tr_num, y_tr, eval_set=[(x_va_num, y_va)], verbose=False)
        print("    [Stage1Ensemble] XGBoost fitted.", flush=True)

        # 3. CatBoost (numeric float32 matrix directly -> zero pyarrow/pandas overhead, fast on CPU)
        self.cat_model = CatBoostClassifier(
            iterations=min(self.cat_iterations, 700),
            learning_rate=max(self.learning_rate, 0.05),
            depth=6,
            l2_leaf_reg=5.0,
            eval_metric="Logloss",
            random_seed=self.random_state,
            thread_count=-1,
            verbose=False,
        )
        self.cat_model.fit(
            x_tr_num,
            y_tr,
            eval_set=(x_va_num, y_va),
            early_stopping_rounds=50,
            verbose=False,
        )
        print("    [Stage1Ensemble] CatBoost fitted.", flush=True)

        # 4. Calibrate blended raw probabilities on val via IsotonicRegression
        raw_val = self.predict_proba_raw(val_df)
        self.calibrator = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
        self.calibrator.fit(raw_val, y_va)
        return self

    def predict_component_probas(self, df: pl.DataFrame) -> dict[str, np.ndarray]:
        if self.lgbm_router.model is None or self.xgb_model is None or self.cat_model is None:
            raise RuntimeError("Stage1EnsembleRouter must be fitted before predict")
        if df.height == 0:
            empty = np.empty(0, dtype=np.float64)
            return {"lgbm": empty, "catboost": empty, "xgboost": empty}
        p_lgb = self.lgbm_router.predict_proba(df)
        x_num = self.lgbm_router._transform(df)
        p_xgb = np.asarray(self.xgb_model.predict_proba(x_num)[:, 1], dtype=np.float64)
        p_cat = np.asarray(self.cat_model.predict_proba(x_num)[:, 1], dtype=np.float64)
        return {"lgbm": p_lgb, "catboost": p_cat, "xgboost": p_xgb}

    def predict_proba_raw(self, df: pl.DataFrame) -> np.ndarray:
        comps = self.predict_component_probas(df)
        w_lgb, w_cat, w_xgb = self.weights
        return np.clip(
            w_lgb * comps["lgbm"] + w_cat * comps["catboost"] + w_xgb * comps["xgboost"],
            0.0,
            1.0,
        )

    def predict_proba(self, df: pl.DataFrame, calibrated: bool = True) -> np.ndarray:
        raw = self.predict_proba_raw(df)
        if calibrated and self.calibrator is not None and len(raw) > 0:
            return np.asarray(self.calibrator.predict(raw), dtype=np.float64)
        return raw

    def predict_top_shap_drivers(
        self, df: pl.DataFrame, top_k: int = 4
    ) -> list[dict[str, list[str]]]:
        return self.lgbm_router.predict_top_shap_drivers(df, top_k=top_k)

    def route(self, probs: np.ndarray) -> list[RouteLabel]:
        return self.lgbm_router.route(probs)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path) -> "Stage1EnsembleRouter":
        with path.open("rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected Stage1EnsembleRouter, got {type(obj)}")
        return obj
