"""First-order uncertainty of triangulated points."""

import numpy as np


def _projection_jacobian(X: np.ndarray) -> np.ndarray:
    """(N,3) points -> (N,2,3) derivative of (x/z, y/z) with respect to the point."""
    J = np.zeros((len(X), 2, 3))
    J[:, 0, 0] = J[:, 1, 1] = 1.0 / X[:, 2] 
    J[:, 0, 2] = -X[:, 0] / X[:, 2] ** 2
    J[:, 1, 2] = -X[:, 1] / X[:, 2] ** 2
    return J


def point_covariance(X: np.ndarray, R_s: np.ndarray, t_s: np.ndarray, tau: float) -> np.ndarray:
    """(N,3) points in the left frame -> (N,3,3) covariances tau^2 (J^T J)^-1, tau = pixel noise / focal length."""
    X = np.asarray(X, dtype=float)
    X_r = X @ R_s.T + np.ravel(t_s)
    J = np.concatenate([_projection_jacobian(X), _projection_jacobian(X_r) @ R_s], axis=1)  # (N,4,3)
    return tau**2 * np.linalg.inv(np.swapaxes(J, 1, 2) @ J)


def scalar_weights(cov_i: np.ndarray, cov_j: np.ndarray) -> np.ndarray:
    """(N,3,3) covariances of both point sets -> (N,) weights w = 1 / (tr cov_i + tr cov_j), summing to 1."""
    variance = np.trace(cov_i, axis1=1, axis2=2) + np.trace(cov_j, axis1=1, axis2=2)
    if not np.all(np.isfinite(variance)) or np.any(variance <= 0):
        raise ValueError("covariances must be finite with a positive trace")
    w = 1.0 / variance
    return w / w.sum()


def reprojection_covariance(R: np.ndarray, Y: np.ndarray, cov_X: np.ndarray | None, tau: float) -> np.ndarray:
    """(N,2,2) covariance tau^2 I + J R cov_X R^T J^T of the reprojection error of points Y = R X + t."""
    cov = np.broadcast_to(tau**2 * np.eye(2), (len(Y), 2, 2)).copy()
    if cov_X is not None:
        J = _projection_jacobian(Y)
        cov += J @ R @ cov_X @ R.T @ np.swapaxes(J, 1, 2)
    return cov
