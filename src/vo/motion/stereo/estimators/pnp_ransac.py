"""RANSAC for 3D-2D motion (OpenCV), optionally refit by `inner` on the inliers."""

from dataclasses import replace

import cv2
import numpy as np

from vo.datatypes import Correspondences3D2D, EstimationResult
from vo.motion.stereo.estimators.base import PnPEstimator, pnp_estimators
from vo.motion.stereo.estimators.pnp import K, PnP, WeightedPnP, make_pnp_result


def subset(data: Correspondences3D2D, mask: np.ndarray) -> Correspondences3D2D:
    """Correspondences selected by a boolean mask or index array."""
    return replace(data, X=data.X[mask], x=data.x[mask], cov_X=None if data.cov_X is None else data.cov_X[mask])


class PnPRANSAC(PnPEstimator):
    """cv2.solvePnPRansac with a reprojection threshold in calibrated units, then a refit by `inner`."""

    def __init__(self, inner: PnPEstimator | None, rng=None, threshold: float = 0.01, p: float = 0.99, max_iters: int = 500):
        self.inner = inner
        self.threshold = threshold
        self.p = p
        self.max_iters = max_iters

    def estimate(self, data: Correspondences3D2D) -> EstimationResult:
        if len(data.X) < 6:
            raise ValueError(f"PnPRANSAC needs at least 6 correspondences, got {len(data.X)}")
        ok, rvec, tvec, idx = cv2.solvePnPRansac(
            data.X, data.x, K, None, iterationsCount=self.max_iters, reprojectionError=self.threshold, confidence=self.p, flags=cv2.SOLVEPNP_EPNP
        )
        if not ok or idx is None or len(idx) < 6:
            raise ValueError("PnPRANSAC found no consensus set with at least 6 inliers")
        inliers = np.zeros(len(data.X), bool)
        inliers[idx.ravel()] = True
        result = make_pnp_result(data, rvec, tvec)
        if self.inner is not None:
            result = self.inner.estimate(subset(data, inliers))
            R, t = result.R, result.t
            result = make_pnp_result(data, cv2.Rodrigues(R)[0], t.reshape(3, 1))
            inliers = result.diagnostics["residuals"] < self.threshold
        return replace(result, inliers=inliers)


def factory(inner_cls):
    return lambda **kwargs: PnPRANSAC(inner_cls(), **kwargs)


pnp_estimators.register("ransac_pnp")(factory(PnP))
pnp_estimators.register("ransac_pnp_weighted")(factory(WeightedPnP))
