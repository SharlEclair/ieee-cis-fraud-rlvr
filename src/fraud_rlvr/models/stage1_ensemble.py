"""Stage-1 Multi-GBDT Ensemble (LightGBM + CatBoost + XGBoost) with smooth non-negative logit stacking (v5)."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import expit
from xgboost import XGBClassifier

from fraud_rlvr.config import RouterConfig
from fraud_rlvr.models.stage1_lgbm import RouteLabel, Stage1LightGBMRouter


def _safe_logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    return np.log(pc / (1.0 - pc))


class Stage1EnsembleRouter:
    """Calibrated LightGBM + CatBoost + XGBoost Stage-1 ensemble with smooth non-negative logit stacking."""

    def __init__(
        self,
        router_cfg: RouterConfig | None = None,
        lgbm_estimators: int = 800,
        cat_iterations: int = 700,
        xgb_estimators: int = 600,
        learning_rate: float = 0.04,
        random_state: int = 42,
        weights: tuple[float, float, float] = (0.55, 0.15, 0.30),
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
        # Smooth non-negative logit stacker params: [w_lgb, w_cat, w_xgb, intercept]
        self.stacker_params: np.ndarray | None = None
        self.feature_cols: list[str] = []
        self.cat_cols: list[str] = []

    def _fit_logit_stacker(self, comps: dict[str, np.ndarray], y_cal: np.ndarray) -> np.ndarray:
        x = np.column_stack(
            [
                _safe_logit(comps["lgbm"]),
                _safe_logit(comps["catboost"]),
                _safe_logit(comps["xgboost"]),
            ]
        )
        y = np.asarray(y_cal, dtype=np.float64)

        def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            w = params[:3]
            b = params[3]
            z = x @ w + b
            p = expit(z)
            # Binary cross-entropy + mild L2 regularization
            eps = 1e-12
            loss = float(-np.mean(y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps)))
            loss += 1e-3 * float(np.sum(w ** 2))
            diff = (p - y) / len(y)
            grad_w = x.T @ diff + 2e-3 * w
            grad_b = float(np.sum(diff))
            return loss, np.append(grad_w, grad_b)

        init = np.array([0.6, 0.1, 0.3, 0.0], dtype=np.float64)
        bounds = [(0.0, 5.0), (0.0, 5.0), (0.0, 5.0), (-5.0, 5.0)]
        res = minimize(loss_and_grad, init, method="L-BFGS-B", jac=True, bounds=bounds)
        return np.asarray(res.x, dtype=np.float64)

    def fit(self, train_df: pl.DataFrame, val_df: pl.DataFrame) -> "Stage1EnsembleRouter":
        # Separate early-stopping slice from calibration/stacking slice when val has multiple weeks
        es_df = val_df
        cal_df = val_df
        if "week" in val_df.columns:
            uniq_weeks = sorted(int(w) for w in val_df["week"].unique().to_list())
            if len(uniq_weeks) >= 3:
                cal_week = uniq_weeks[-1]
                es_cand = val_df.filter(pl.col("week") < cal_week)
                cal_cand = val_df.filter(pl.col("week") == cal_week)
                if es_cand.height >= 100 and cal_cand.height >= 100:
                    es_df = es_cand
                    cal_df = cal_cand

        # 1. LightGBM
        self.lgbm_router.fit(train_df, es_df)
        print("    [Stage1Ensemble] LightGBM fitted.", flush=True)
        self.feature_cols = list(self.lgbm_router.feature_cols)
        self.cat_cols = list(self.lgbm_router.cat_maps.keys())

        x_tr_num = self.lgbm_router._transform(train_df)
        y_tr = train_df["isFraud"].to_numpy().astype(np.int32)
        x_es_num = self.lgbm_router._transform(es_df)
        y_es = es_df["isFraud"].to_numpy().astype(np.int32)

        # 2. XGBoost (hist, native NaN handling, ordinal float32)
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
        self.xgb_model.fit(x_tr_num, y_tr, eval_set=[(x_es_num, y_es)], verbose=False)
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
            eval_set=(x_es_num, y_es),
            early_stopping_rounds=50,
            verbose=False,
        )
        print("    [Stage1Ensemble] CatBoost fitted.", flush=True)

        # 4. Smooth non-negative Logit Stacking (eliminates Isotonic step-bucket quantization!)
        cal_comps = self.predict_component_probas(cal_df)
        y_cal = cal_df["isFraud"].to_numpy().astype(np.int32)
        self.stacker_params = self._fit_logit_stacker(cal_comps, y_cal)
        print(
            f"    [Stage1Ensemble] Smooth LogitStack params [lgb, cat, xgb, b]="
            f"{np.round(self.stacker_params, 4).tolist()}",
            flush=True,
        )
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
        if df.height == 0:
            return np.empty(0, dtype=np.float64)
        if calibrated and self.stacker_params is not None:
            comps = self.predict_component_probas(df)
            x = np.column_stack(
                [
                    _safe_logit(comps["lgbm"]),
                    _safe_logit(comps["catboost"]),
                    _safe_logit(comps["xgboost"]),
                ]
            )
            z = x @ self.stacker_params[:3] + self.stacker_params[3]
            return np.asarray(expit(z), dtype=np.float64)
        return self.predict_proba_raw(df)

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
