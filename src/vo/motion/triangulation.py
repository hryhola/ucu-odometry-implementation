"""Linear (DLT) two-view triangulation."""

import numpy as np


def triangulate(
    x_l: np.ndarray, x_r: np.ndarray, R_s: np.ndarray, t_s: np.ndarray, max_depth: float = np.inf
) -> tuple[np.ndarray, np.ndarray]:
    """(N,2) calibrated pairs -> points (N,3) in the left camera (NaN if invalid), singular values of D (N,4)."""
    P_l = np.eye(3, 4)
    P_r = np.column_stack([R_s, np.ravel(t_s)])
    # D (N,4,4): rows u * p3 - p1 and v * p3 - p2 for both cameras
    D = np.concatenate([x[:, :, None] * P[2] - P[:2] for x, P in ((x_l, P_l), (x_r, P_r))], axis=1)
    _, S, Vt = np.linalg.svd(D)
    X_h = Vt[:, -1]
    with np.errstate(divide="ignore", invalid="ignore"):
        X = X_h[:, :3] / X_h[:, 3:]
        depth_l, depth_r = X[:, 2], X @ P_r[2, :3] + P_r[2, 3]
    valid = (np.abs(X_h[:, 3]) > 1e-12) & (depth_l > 0) & (depth_r > 0) & (depth_l <= max_depth)
    X[~valid] = np.nan
    return X, S


def reprojection_error(
    X: np.ndarray, x_l: np.ndarray, x_r: np.ndarray, R_s: np.ndarray, t_s: np.ndarray, focal: float = 1.0
) -> np.ndarray:
    """RMS distance (N,) of the projections of X in both cameras from the observed calibrated pairs, times focal (pixels)."""
    X_r = X @ R_s.T + np.ravel(t_s)
    err_l = np.linalg.norm(X[:, :2] / X[:, 2:] - x_l, axis=1)
    err_r = np.linalg.norm(X_r[:, :2] / X_r[:, 2:] - x_r, axis=1)
    return focal * np.sqrt((err_l**2 + err_r**2) / 2)
