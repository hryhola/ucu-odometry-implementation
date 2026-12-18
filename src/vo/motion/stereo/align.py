"""Closed-form weighted rigid alignment of two 3D point sets (Arun / Kabsch / Umeyama)."""

import numpy as np

DEGENERACY_EPS = 1e-12


def align(P: np.ndarray, Q: np.ndarray, w: np.ndarray | None = None):
    """Solve min sum_k w_k |q_k - R p_k - t|^2 with R in SO(3); returns R, t, singular values of H and d = det(V U^T)."""
    P = np.asarray(P, dtype=float)
    Q = np.asarray(Q, dtype=float)
    if P.shape != Q.shape or P.ndim != 2 or P.shape[1] != 3:
        raise ValueError(f"P and Q must both be (N,3); got {P.shape} and {Q.shape}")
    n = P.shape[0]
    if n < 3:
        raise ValueError(f"Need at least 3 points, got {n}")

    if w is None:
        w = np.full(n, 1.0 / n)
    else:
        w = np.asarray(w, dtype=float)
        if w.shape != (n,) or np.any(w < 0) or w.sum() <= 0:
            raise ValueError("w must be (N,), non-negative, with a positive sum")
        w = w / w.sum()

    p_c = w @ P
    q_c = w @ Q
    P0 = P - p_c
    Q0 = Q - q_c

    H = (P0 * w[:, None]).T @ Q0
    U, s, Vt = np.linalg.svd(H)
    V = Vt.T

    d = 1.0 if np.linalg.det(V @ U.T) >= 0 else -1.0
    R = V @ np.diag([1.0, 1.0, d]) @ U.T
    t = q_c - R @ p_c

    if s[1] + d * s[2] <= DEGENERACY_EPS * max(s[0], 1e-300):
        raise ValueError(f"Degenerate point geometry: s2 + d*s3 ~ 0 (s={s}, d={d})")

    return R, t, s, d
