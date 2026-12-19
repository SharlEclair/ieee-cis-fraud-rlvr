import numpy as np
import pytest

from fraud_rlvr.experiments.activation_steering import (
    apply_conceptor_steering,
    compute_conceptor_matrix,
    compute_contrastive_vector,
    steer_activations,
)
from fraud_rlvr.experiments.orca_conformal import OnlineConformalController


def test_orca_stationary_controls_fpr_and_outputs_valid_decisions() -> None:
    rng = np.random.default_rng(42)
    # Warm-start on clean validation legit & fraud scores
    val_y = rng.binomial(1, 0.05, size=1000)
    val_scores = np.where(val_y == 1, rng.beta(5, 2, size=1000), rng.beta(1.5, 6, size=1000))

    ctrl = OnlineConformalController(alpha_fp=0.02, lr=0.05)
    ctrl.calibrate(val_scores, val_y)

    test_y = rng.binomial(1, 0.05, size=1000)
    test_scores = np.where(test_y == 1, rng.beta(5, 2, size=1000), rng.beta(1.5, 6, size=1000))
    decisions = ctrl.predict_and_update_stream(test_scores, test_y, batch_size=50)

    assert len(decisions) == 1000
    assert set(decisions).issubset({"APPROVE", "REVIEW", "BLOCK"})
    legit_mask = test_y == 0
    fp_rate = np.mean([d == "BLOCK" for d, is_legit in zip(decisions, legit_mask) if is_legit])
    assert fp_rate <= 0.05


def test_orca_adapts_under_distribution_shift_while_static_fails() -> None:
    rng = np.random.default_rng(7)
    val_y = rng.binomial(1, 0.04, size=800)
    val_scores = np.where(val_y == 1, rng.beta(5, 2, size=800), rng.beta(1.5, 6, size=800))

    ctrl = OnlineConformalController(alpha_fp=0.02, lr=0.10)
    ctrl.calibrate(val_scores, val_y)
    static_tau = ctrl.tau_block

    # Sudden drift: all scores shift upward by +0.25
    drift_y = rng.binomial(1, 0.04, size=1000)
    drift_scores = np.clip(
        np.where(drift_y == 1, rng.beta(5, 2, size=1000), rng.beta(1.5, 6, size=1000)) + 0.25,
        0.0,
        1.0,
    )

    decisions = ctrl.predict_and_update_stream(drift_scores, drift_y, batch_size=50)
    legit_mask = drift_y == 0

    static_fpr = float(np.mean((drift_scores >= static_tau)[legit_mask]))
    # Check FPR in the second half after ORCA adapts
    second_half_fpr = float(
        np.mean(
            [
                d == "BLOCK"
                for d, is_legit in zip(decisions[500:], legit_mask[500:])
                if is_legit
            ]
        )
    )
    assert ctrl.tau_block > static_tau
    assert second_half_fpr < static_fpr * 0.6


def test_contrastive_steering_vector_and_apply() -> None:
    rng = np.random.default_rng(123)
    fp_acts = rng.normal(loc=-1.0, scale=0.2, size=(40, 16))
    fn_acts = rng.normal(loc=1.0, scale=0.2, size=(40, 16))

    vec = compute_contrastive_vector(fn_acts, fp_acts)
    assert vec.shape == (16,)
    assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-5)
    assert float(np.dot(vec, fn_acts.mean(axis=0) - fp_acts.mean(axis=0))) > 0.0

    h = np.zeros((4, 16))
    steered = steer_activations(h, vec, alpha=2.5)
    assert np.allclose(steered, 2.5 * vec)


def test_conceptor_matrix_properties_and_steering() -> None:
    rng = np.random.default_rng(99)
    pos_acts = rng.normal(size=(60, 12)) @ np.diag([2.0, 1.5] + [0.1] * 10)
    neg_acts = rng.normal(size=(60, 12)) @ np.diag([0.1, 0.1, 2.0] + [0.1] * 9)

    c_pos = compute_conceptor_matrix(pos_acts, aperture=2.0)
    c_neg = compute_conceptor_matrix(neg_acts, aperture=2.0)

    assert c_pos.shape == (12, 12)
    assert np.allclose(c_pos, c_pos.T, atol=1e-6)
    eigvals = np.linalg.eigvalsh(c_pos)
    assert np.all(eigvals >= -1e-7) and np.all(eigvals <= 1.0 + 1e-7)

    h = rng.normal(size=(8, 12))
    out = apply_conceptor_steering(h, c_pos=c_pos, c_neg=c_neg, alpha=0.5)
    assert out.shape == (8, 12)
    assert np.all(np.isfinite(out))


def test_orca_allows_calibration_below_0_30() -> None:
    orca = OnlineConformalController(alpha_fp=0.05)
    scores = np.array([0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.22, 0.25])
    y_true = np.zeros_like(scores, dtype=int)
    tau = orca.calibrate(scores, y_true)
    assert orca.min_tau_block == pytest.approx(0.05)
    assert tau < 0.30


def test_conceptor_mean_centering_ignores_shared_offset() -> None:
    rng = np.random.default_rng(7)
    base = rng.normal(size=(40, 8))
    offset = np.full((1, 8), 100.0)
    c_raw = compute_conceptor_matrix(base, aperture=2.0, center=True)
    c_shifted = compute_conceptor_matrix(base + offset, aperture=2.0, center=True)
    assert np.allclose(c_raw, c_shifted, atol=1e-8)
