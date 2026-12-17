"""Financial, classification, and calibration evaluation metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error across equal-width probability bins."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    if len(y) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if np.any(mask):
            ece += (np.sum(mask) / len(y)) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(ece)


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    amounts: np.ndarray,
    threshold: float = 0.5,
    fp_friction_ratio: float = 0.35,
    tool_cost_usd: float = 0.0,
    weeks: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute F1, PR-AUC, dollar-weighted recall, net dollars saved, ECE, and Brier score."""
    y = np.asarray(y_true, dtype=np.int64)
    if len(y) == 0:
        return {
            "n": 0,
            "n_fraud": 0,
            "f1": 0.0,
            "pr_auc": 0.0,
            "fpr": 0.0,
            "dollar_recall": 0.0,
            "caught_fraud_usd": 0.0,
            "total_fraud_usd": 0.0,
            "net_dollars_saved": 0.0,
            "brier": 0.0,
            "ece": 0.0,
        }
    p = np.clip(np.nan_to_num(np.asarray(y_prob, dtype=np.float64), nan=0.5), 0.0, 1.0)
    amt = np.nan_to_num(np.asarray(amounts, dtype=np.float64), nan=0.0)
    pred = (p >= threshold).astype(np.int64)

    tp_mask = (y == 1) & (pred == 1)
    fp_mask = (y == 0) & (pred == 1)
    fraud_mask = y == 1

    total_fraud_usd = float(np.sum(amt[fraud_mask]))
    caught_fraud_usd = float(np.sum(amt[tp_mask]))
    fp_friction_usd = float(fp_friction_ratio * np.sum(amt[fp_mask]))

    dollar_recall = caught_fraud_usd / total_fraud_usd if total_fraud_usd > 0 else 0.0
    net_dollars_saved = caught_fraud_usd - fp_friction_usd - float(tool_cost_usd)
    fpr = float(np.mean(pred[y == 0])) if np.any(y == 0) else 0.0

    pr_auc = float(average_precision_score(y, p)) if len(np.unique(y)) > 1 else 0.0

    metrics: dict[str, Any] = {
        "n": int(len(y)),
        "n_fraud": int(np.sum(fraud_mask)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "pr_auc": pr_auc,
        "fpr": fpr,
        "dollar_recall": float(dollar_recall),
        "caught_fraud_usd": caught_fraud_usd,
        "total_fraud_usd": total_fraud_usd,
        "net_dollars_saved": float(net_dollars_saved),
        "brier": float(brier_score_loss(y, p)),
        "ece": compute_ece(y, p, n_bins=10),
    }

    if weeks is not None:
        w_arr = np.asarray(weeks)
        weekly: dict[int, dict[str, float]] = {}
        for w in np.unique(w_arr):
            m = w_arr == w
            sub = evaluate_predictions(
                y[m], p[m], amt[m], threshold=threshold, fp_friction_ratio=fp_friction_ratio, weeks=None
            )
            weekly[int(w)] = {
                "f1": sub["f1"],
                "fpr": sub["fpr"],
                "dollar_recall": sub["dollar_recall"],
                "net_dollars_saved": sub["net_dollars_saved"],
            }
        metrics["weekly"] = weekly

    return metrics
