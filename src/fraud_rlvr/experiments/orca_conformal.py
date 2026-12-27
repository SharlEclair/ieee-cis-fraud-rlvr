"""Exp 3: ORCA Online Conformal Risk Control with ACI Quantile-Space Adaptation (v4)."""

from __future__ import annotations

from collections import deque

import numpy as np

from fraud_rlvr.schemas import DecisionLabel


class OnlineConformalController:
    """Adaptive online conformal controller (ACI) for 3-way payment decisions.

    Warm-starts `tau_block` on a clean validation split to satisfy target `alpha_fp`,
    then updates effective miscoverage level `alpha_t` in quantile space over a rolling
    window of legitimate scores so empirical FPR tracks `alpha_fp` tightly under drift.
    """

    def __init__(
        self,
        alpha_fp: float = 0.02,
        lr: float = 0.05,
        tau_review: float = 0.25,
        min_tau_block: float = 0.05,
        max_tau_block: float = 0.995,
        window_size: int = 2000,
    ) -> None:
        if not 0.0 < alpha_fp < 1.0:
            raise ValueError("alpha_fp must be in (0, 1)")
        self.alpha_fp = float(alpha_fp)
        self.alpha_t = float(alpha_fp)
        self.lr = float(lr)
        self.tau_review = float(tau_review)
        self.min_tau_block = float(min_tau_block)
        self.max_tau_block = float(max_tau_block)
        self.window_size = int(window_size)
        self.tau_block = 0.85
        self._legit_window: deque[float] = deque(maxlen=self.window_size)

    def _quantile_tau(self, legit_scores: np.ndarray, alpha: float) -> float:
        n = len(legit_scores)
        q_level = float(np.clip(np.ceil((n + 1) * (1.0 - alpha)) / n, 0.0, 1.0))
        # method="higher" guarantees conservative finite-sample coverage even with tied scores
        tau = float(np.quantile(legit_scores, q_level, method="higher"))
        return float(np.clip(tau, self.min_tau_block, self.max_tau_block))

    def calibrate(self, scores: np.ndarray, y_true: np.ndarray) -> float:
        """Warm-start `tau_block` and rolling legit window on clean validation scores."""
        scores_arr = np.asarray(scores, dtype=np.float64)
        y_arr = np.asarray(y_true, dtype=np.int64)
        valid = np.isfinite(scores_arr)
        legit_scores = scores_arr[valid & (y_arr == 0)]
        if len(legit_scores) == 0:
            return self.tau_block

        self.alpha_t = self.alpha_fp
        self._legit_window.clear()
        tail = legit_scores[-self.window_size :]
        self._legit_window.extend(float(s) for s in tail)
        self.tau_block = self._quantile_tau(legit_scores, self.alpha_t)
        return self.tau_block

    def decide_one(self, score: float) -> DecisionLabel:
        if score >= self.tau_block:
            return "BLOCK"
        if score >= self.tau_review:
            return "REVIEW"
        return "APPROVE"

    def update_batch(self, batch_scores: np.ndarray, batch_y: np.ndarray) -> None:
        """Update `alpha_t` and `tau_block` via ACI quantile tracking over rolling legit scores."""
        scores_arr = np.asarray(batch_scores, dtype=np.float64)
        y_arr = np.asarray(batch_y, dtype=np.int64)
        valid = np.isfinite(scores_arr)
        legit_scores = scores_arr[valid & (y_arr == 0)]
        if len(legit_scores) == 0:
            return

        emp_fpr = float(np.mean(legit_scores >= self.tau_block))
        # If controller was not calibrated with a window yet (e.g. cold API feedback), use direct step
        if len(self._legit_window) < 20:
            self._legit_window.extend(float(s) for s in legit_scores)
            self.tau_block = float(
                np.clip(
                    self.tau_block + self.lr * (emp_fpr - self.alpha_fp),
                    self.min_tau_block,
                    self.max_tau_block,
                )
            )
            return

        # Adaptive Conformal Inference (Gibbs & Candes): update effective alpha_t in quantile space
        self.alpha_t = float(
            np.clip(
                self.alpha_t + self.lr * (self.alpha_fp - emp_fpr),
                1e-4,
                0.5,
            )
        )
        self._legit_window.extend(float(s) for s in legit_scores)
        window_arr = np.fromiter(self._legit_window, dtype=np.float64)
        self.tau_block = self._quantile_tau(window_arr, self.alpha_t)

    def predict_and_update_stream(
        self,
        scores: np.ndarray,
        y_true: np.ndarray,
        batch_size: int = 100,
    ) -> list[DecisionLabel]:
        """Run online inference + batch-wise ACI conformal updates over a chronological stream."""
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
