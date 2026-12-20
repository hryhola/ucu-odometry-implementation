"""Pose uncertainty (6x6 covariance from the normal equations) and point-geometry reliability of an estimate."""

import numpy as np

from vo.datatypes import Correspondences3D, Correspondences3D2D
from vo.motion.stereo.uncertainty import _projection_jacobian, reprojection_covariance

KEYS = ("rot_std_deg", "rot_std_max_deg", "rot_aniso", "trans_std_m", "trans_std_max_m", "trans_aniso", "chi2_dof", "geom_l2_l1", "geom_l3_l1")


def skew(v: np.ndarray) -> np.ndarray:
    """(N,3) -> (N,3,3) matrices with skew(v) @ u = v x u."""
    S = np.zeros((len(v), 3, 3))
    S[:, 0, 1], S[:, 0, 2], S[:, 1, 0] = -v[:, 2], v[:, 1], v[:, 2]
    S[:, 1, 2], S[:, 2, 0], S[:, 2, 1] = -v[:, 0], -v[:, 1], v[:, 0]
    return S


def normal_equations(R, t, data, mask):
    """J^T W J (6,6), r^T W r and the degrees of freedom of the points in mask, for the update R <- exp(omega) R, t <- t + dt."""
    if isinstance(data, Correspondences3D):
        P, Q = data.P[mask], data.Q[mask]
        RP = P @ R.T
        r = Q - RP - t
        W = np.linalg.inv(data.cov_Q[mask] + R @ data.cov_P[mask] @ R.T)
        J = np.concatenate([skew(RP), -np.broadcast_to(np.eye(3), (len(P), 3, 3))], axis=2)
        dims = 3
    else:
        X, x = data.X[mask], data.x[mask]
        Y = X @ R.T + t
        if np.any(Y[:, 2] <= 0):
            raise ValueError("points behind the camera")
        r = Y[:, :2] / Y[:, 2:] - x
        W = np.linalg.inv(reprojection_covariance(R, Y, None if data.cov_X is None else data.cov_X[mask], data.tau))
        Jp = _projection_jacobian(Y)
        J = np.concatenate([-Jp @ skew(Y - t), Jp], axis=2)
        dims = 2
    H = np.einsum("nki,nkl,nlj->ij", J, W, J)
    return H, float(np.einsum("ni,nij,nj->", r, W, r)), dims * len(r) - 6


def axes(cov: np.ndarray, scale: float = 1.0):
    """sqrt(trace), sqrt of the largest eigenvalue and sqrt(largest / smallest eigenvalue) of a 3x3 covariance."""
    eig = np.clip(np.linalg.eigvalsh(cov), 1e-300, None)
    return scale * np.sqrt(eig.sum()), scale * np.sqrt(eig[-1]), np.sqrt(eig[-1] / eig[0])


def pose_uncertainty(R, t, data, inliers=None) -> dict[str, float]:
    """The covariance (H^-1, the Cramer-Rao bound under the covariance model of the points) of the pose over the inliers:
    rotation std (trace and worst axis, deg), its anisotropy, the same for translation (m), the chi^2 per degree of freedom of the
    residuals (about 1 if the noise model is right) and the eigenvalue ratios l2/l1, l3/l1 of the scatter of the points (flat or line-like = unreliable).
    NaN if there are fewer than 7 points or the equations are singular."""
    nan = dict.fromkeys(KEYS, float("nan"))
    mask = np.ones(len(data.P if isinstance(data, Correspondences3D) else data.X), bool) if inliers is None else inliers
    if mask.sum() < 7:
        return nan
    try:
        H, chi2, dof = normal_equations(R, t, data, mask)
        cov = np.linalg.inv(H)
        points = (data.P if isinstance(data, Correspondences3D) else data.X)[mask]
        lam = np.sort(np.linalg.eigvalsh(np.cov(points.T)))[::-1]
        rot, rot_max, rot_aniso = axes(cov[:3, :3], 180 / np.pi)
        trans, trans_max, trans_aniso = axes(cov[3:, 3:])
    except (ValueError, np.linalg.LinAlgError, TypeError):
        return nan
    return dict(rot_std_deg=rot, rot_std_max_deg=rot_max, rot_aniso=rot_aniso, trans_std_m=trans, trans_std_max_m=trans_max, trans_aniso=trans_aniso,
                chi2_dof=chi2 / dof, geom_l2_l1=lam[1] / lam[0], geom_l3_l1=lam[2] / lam[0])
