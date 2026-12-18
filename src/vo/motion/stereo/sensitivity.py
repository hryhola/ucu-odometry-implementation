"""How reliable is R for a given point geometry."""

import numpy as np
from scipy.spatial.transform import Rotation


def uniqueness_margin(S: np.ndarray, d: float) -> float:
    """s2 + d * s3 from the singular values of H and d = det(V U^T); the rotation is unique only if it is > 0."""
    return float(S[1] + d * S[2])


def predicted_rotation_cov(Q_centred: np.ndarray, tau3d: float) -> np.ndarray:
    """2 tau3d^2 (tr(C) I - C)^-1 with C = Q^T Q, for R_hat = exp([dtheta]x) R and small isotropic noise in P and Q."""
    Q = np.asarray(Q_centred, dtype=float)
    if Q.ndim != 2 or Q.shape[1] != 3:
        raise ValueError(f"Q_centred must be (N,3); got {Q.shape}")
    C = Q.T @ Q
    return 2 * tau3d**2 * np.linalg.inv(np.trace(C) * np.eye(3) - C)


def empirical_rotation_cov(R_hats: np.ndarray, R_true: np.ndarray) -> np.ndarray:
    """Covariance of dtheta = log(R_hat R_true^T) over Monte Carlo trials R_hats (T,3,3)."""
    dtheta = Rotation.from_matrix(np.asarray(R_hats) @ R_true.T).as_rotvec()
    return np.cov(dtheta, rowvar=False)
