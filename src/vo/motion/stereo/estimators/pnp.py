"""PnP on calibrated coordinates (OpenCV), with equal weights or weighted by the reprojection covariance."""

import cv2
import numpy as np
from scipy.optimize import least_squares

from vo.datatypes import Correspondences3D2D, EstimationResult
from vo.motion.stereo.estimators.base import PnPEstimator, pnp_estimators
from vo.motion.stereo.uncertainty import reprojection_covariance

K = np.eye(3)


def reproject(rvec, tvec, X):
    """Calibrated projections (N,2) of X."""
    return cv2.projectPoints(X, rvec, tvec, K, None)[0][:, 0]


def make_pnp_result(data: Correspondences3D2D, rvec, tvec, **diagnostics) -> EstimationResult:
    """EstimationResult with the per-point reprojection residuals (calibrated units); extra diagnostics are added as given."""
    residuals = np.linalg.norm(reproject(rvec, tvec, data.X) - data.x, axis=1)
    return EstimationResult(R=cv2.Rodrigues(rvec)[0], t=tvec.ravel(), diagnostics={"residuals": residuals, **diagnostics})


def solve(data: Correspondences3D2D):
    """SQPnP start, then Levenberg-Marquardt on the reprojection error; returns rvec, tvec."""
    if len(data.X) < 4:
        raise ValueError(f"PnP needs at least 4 points, got {len(data.X)}")
    ok, rvec, tvec = cv2.solvePnP(data.X, data.x, K, None, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        raise ValueError("PnP failed")
    return cv2.solvePnPRefineLM(data.X, data.x, K, None, rvec, tvec)


class PnP(PnPEstimator):
    """Equal weights on all points; not registered, it is the refit of ransac_pnp."""

    def estimate(self, data: Correspondences3D2D) -> EstimationResult:
        return make_pnp_result(data, *solve(data))


@pnp_estimators.register("pnp_weighted")
class WeightedPnP(PnPEstimator):
    """Whitened least squares with the weight of each point from tau^2 I + J R cov_X R^T J^T, so far (noisy) points count less."""

    def __init__(self, reweights: int = 3):
        self.reweights = reweights

    def estimate(self, data: Correspondences3D2D) -> EstimationResult:
        if data.cov_X is None:
            raise ValueError("WeightedPnP needs cov_X in Correspondences3D2D")
        rvec, tvec = solve(data)
        for _ in range(self.reweights):
            R = cv2.Rodrigues(rvec)[0]
            cov = reprojection_covariance(R, data.X @ R.T + tvec.ravel(), data.cov_X, data.tau)
            L = np.linalg.cholesky(np.linalg.inv(cov))
            fit = least_squares(
                lambda p: np.einsum("nji,nj->ni", L, reproject(p[:3], p[3:], data.X) - data.x).ravel(), np.concatenate([rvec.ravel(), tvec.ravel()])
            )
            rvec, tvec = fit.x[:3].reshape(3, 1), fit.x[3:].reshape(3, 1)
        return make_pnp_result(data, rvec, tvec)
