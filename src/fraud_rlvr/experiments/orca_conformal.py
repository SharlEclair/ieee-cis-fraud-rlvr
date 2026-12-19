"""Exp 3: ORCA Online Conformal Risk Control for distribution-shift FPR guarantees."""

from __future__ import annotations

import numpy as np

from fraud_rlvr.schemas import DecisionLabel


class OnlineConformalController:
    """Adaptive online conformal controller for 3-way payment decisions.

    Warm-starts `tau_block` on a clean validation split to satisfy target `alpha_fp`,
    then updates `tau_block` online via conformal gradient descent across incoming
    batches so empirical false-positive rate remains controlled under temporal drift.
    """

    def __init__(
        self,
        alpha_fp: float = 0.02,
        lr: float = 0.05,
        tau_review: float = 0.25,
        min_tau_block: float = 0.05,
        max_tau_block: float = 0.995,
    ) -> None:
        if not 0.0 < alpha_fp < 1.0:
            raise ValueError("alpha_fp must be in (0, 1)")
        self.alpha_fp = float(alpha_fp)
        self.lr = float(lr)
        self.tau_review = float(tau_review)
        self.min_tau_block = float(min_tau_block)
        self.max_tau_block = float(max_tau_block)
        self.tau_block = 0.85

    def calibrate(self, scores: np.ndarray, y_true: np.ndarray) -> float:
        """Warm-start `tau_block` at the (1 - alpha_fp) finite-sample quantile of legit scores."""
        scores_arr = np.asarray(scores, dtype=np.float64)
        y_arr = np.asarray(y_true, dtype=np.int64)
        valid = np.isfinite(scores_arr)
        legit_scores = scores_arr[valid & (y_arr == 0)]
        if len(legit_scores) == 0:
            return self.tau_block

        n = len(legit_scores)
        q_level = min(1.0, np.ceil((n + 1) * (1.0 - self.alpha_fp)) / n)
        tau = float(np.quantile(legit_scores, q_level))
        self.tau_block = float(np.clip(tau, self.min_tau_block, self.max_tau_block))
        return self.tau_block

    def decide_one(self, score: float) -> DecisionLabel:
        if score >= self.tau_block:
            return "BLOCK"
        if score >= self.tau_review:
            return "REVIEW"
        return "APPROVE"

    def update_batch(self, batch_scores: np.ndarray, batch_y: np.ndarray) -> None:
        """Update `tau_block` using observed false-positive errors on legitimate txns."""
        scores_arr = np.asarray(batch_scores, dtype=np.float64)
        y_arr = np.asarray(batch_y, dtype=np.int64)
        valid = np.isfinite(scores_arr)
        legit_scores = scores_arr[valid & (y_arr == 0)]
        if len(legit_scores) == 0:
            return
        emp_fpr = float(np.mean(legit_scores >= self.tau_block))
        # Conformal online gradient step: raise threshold when empirical FPR > alpha_fp
        self.tau_block = float(
            np.clip(
                self.tau_block + self.lr * (emp_fpr - self.alpha_fp),
                self.min_tau_block,
                self.max_tau_block,
            )
        )

    def predict_and_update_stream(
        self,
        scores: np.ndarray,
        y_true: np.ndarray,
        batch_size: int = 100,
    ) -> list[DecisionLabel]:
        """Run online inference + batch-wise conformal updates over a chronological stream."""
        scores_arr = np.asarray(scores, dtype=np.float64)
        y_arr = np.asarray(y_true, dtype=np.int64)
        decisions: list[DecisionLabel] = []
        for start in range(0, len(scores_arr), batch_size):
            end = min(start + batch_size, len(scores_arr))
            b_scores = scores_arr[start:end]
            b_y = y_arr[start:end]
            decisions.extend(self.decide_one(float(s)) for s in b_scores)
            self.update_batch(b_scores, b_y)
        return decisions
