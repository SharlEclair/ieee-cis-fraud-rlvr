"""Exp 4: Zero-retrain drift correction via Contrastive Steering & Affine Boolean Conceptors (v4)."""

from __future__ import annotations

import numpy as np


def compute_contrastive_vector(fn_acts: np.ndarray, fp_acts: np.ndarray) -> np.ndarray:
    """Compute unit-normalized contrastive steering vector (mu_FN - mu_FP)."""
    fn_arr = np.asarray(fn_acts, dtype=np.float64)
    fp_arr = np.asarray(fp_acts, dtype=np.float64)
    if fn_arr.ndim != 2 or fp_arr.ndim != 2:
        raise ValueError("Activation arrays must be 2D (n_samples, hidden_dim)")
    if fn_arr.shape[0] == 0 or fp_arr.shape[0] == 0:
        raise ValueError("Activation arrays must be non-empty")
    diff = fn_arr.mean(axis=0) - fp_arr.mean(axis=0)
    norm = float(np.linalg.norm(diff))
    if norm < 1e-12:
        return np.zeros_like(diff)
    return diff / norm


def steer_activations(h: np.ndarray, vector: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Add scaled contrastive steering vector to hidden activations."""
    h_arr = np.asarray(h, dtype=np.float64)
    v_arr = np.asarray(vector, dtype=np.float64)
    return h_arr + float(alpha) * v_arr


def compute_conceptor_matrix(
    acts: np.ndarray,
    aperture: float = 2.0,
    center: bool = True,
) -> np.ndarray:
    """Compute regularized Conceptor projection matrix C = R (R + alpha^-2 I)^-1."""
    if aperture <= 0.0:
        raise ValueError("aperture must be positive")
    x = np.asarray(acts, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError("acts must be non-empty 2D array")
    if center and x.shape[0] > 1:
        x = x - x.mean(axis=0, keepdims=True)
    r_mat = (x.T @ x) / float(x.shape[0])
    reg = (1.0 / (float(aperture) ** 2)) * np.eye(r_mat.shape[0], dtype=np.float64)
    c_mat = r_mat @ np.linalg.inv(r_mat + reg)
    return 0.5 * (c_mat + c_mat.T)


def compute_boolean_conceptor(
    c_pos: np.ndarray,
    c_neg: np.ndarray,
    eps: float = 1e-4,
) -> np.ndarray:
    """Compute Boolean conjunction C_pos AND (NOT C_neg) per Postmus & Abreu (arXiv:2410.16314)."""
    cp = np.asarray(c_pos, dtype=np.float64)
    cn = np.asarray(c_neg, dtype=np.float64)
    eye = np.eye(cp.shape[0], dtype=np.float64)
    not_cn = eye - cn
    inv_cp = np.linalg.inv(cp + eps * eye)
    inv_not_cn = np.linalg.inv(not_cn + eps * eye)
    c_comb = np.linalg.inv(inv_cp + inv_not_cn - eye + eps * eye)
    return 0.5 * (c_comb + c_comb.T)


def apply_conceptor_steering(
    h: np.ndarray,
    c_pos: np.ndarray,
    c_neg: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    """Additive differential Conceptor steering (preserved for ablation comparison)."""
    h_arr = np.asarray(h, dtype=np.float64)
    delta = (h_arr @ c_pos.T) - (h_arr @ c_neg.T)
    return h_arr + float(alpha) * delta


def apply_affine_conceptor_steering(
    h: np.ndarray,
    c_comb: np.ndarray,
    mu: np.ndarray,
    beta: float = 1.0,
) -> np.ndarray:
    """True affine multiplicative Conceptor projection: h' = beta * C_comb (h - mu) + mu."""
    h_arr = np.asarray(h, dtype=np.float64)
    mu_arr = np.asarray(mu, dtype=np.float64)
    return float(beta) * ((h_arr - mu_arr) @ c_comb.T) + mu_arr


class ResidualSteeringHook:
    """Lazy-PyTorch forward hook for zero-retrain steering on HuggingFace transformers (v4)."""

    def __init__(
        self,
        vector: np.ndarray | None = None,
        c_pos: np.ndarray | None = None,
        c_neg: np.ndarray | None = None,
        c_comb: np.ndarray | None = None,
        mu: np.ndarray | None = None,
        alpha: float = 0.1,
        beta: float = 1.0,
        last_token_only: bool = True,
        prefill_only: bool = True,
        norm_scaled: bool = True,
    ) -> None:
        self.vector = vector
        self.c_pos = c_pos
        self.c_neg = c_neg
        self.c_comb = c_comb
        self.mu = mu
        self.alpha = alpha
        self.beta = beta
        self.last_token_only = last_token_only
        self.prefill_only = prefill_only
        self.norm_scaled = norm_scaled
        self._handle = None

    def attach(self, module) -> "ResidualSteeringHook":
        import torch

        def _hook(_mod, _inp, output):
            hidden = output[0] if isinstance(output, tuple) else output
            # Prefill-only guard: skip single-token KV-cache decode steps to prevent corruption
            if self.prefill_only and hidden.ndim == 3 and hidden.shape[1] == 1:
                return output

            device, dtype = hidden.device, hidden.dtype
            target = hidden[:, -1:, :] if (self.last_token_only and hidden.ndim == 3) else hidden

            if self.c_comb is not None and self.mu is not None:
                cc = torch.as_tensor(self.c_comb, device=device, dtype=dtype)
                mu_t = torch.as_tensor(self.mu, device=device, dtype=dtype)
                new_target = self.beta * ((target - mu_t) @ cc.T) + mu_t
            elif self.c_pos is not None and self.c_neg is not None:
                cp = torch.as_tensor(self.c_pos, device=device, dtype=dtype)
                cn = torch.as_tensor(self.c_neg, device=device, dtype=dtype)
                new_target = target + self.alpha * ((target @ cp.T) - (target @ cn.T))
            elif self.vector is not None:
                vec = torch.as_tensor(self.vector, device=device, dtype=dtype)
                if self.norm_scaled:
                    scale = target.norm(dim=-1, keepdim=True) * self.alpha
                    new_target = target + scale * vec
                else:
                    new_target = target + self.alpha * vec
            else:
                return output

            if self.last_token_only and hidden.ndim == 3:
                steered = hidden.clone()
                steered[:, -1:, :] = new_target
            else:
                steered = new_target

            if isinstance(output, tuple):
                return (steered, *output[1:])
            return steered

        self._handle = module.register_forward_hook(_hook)
        return self

    def remove(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
