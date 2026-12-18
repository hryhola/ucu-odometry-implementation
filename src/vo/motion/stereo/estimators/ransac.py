"""RANSAC for 3D-3D motion."""

import math
from dataclasses import replace

import numpy as np

from vo.datatypes import Correspondences3D, EstimationResult
from vo.motion.stereo.align import align
from vo.motion.stereo.estimators.arun import Arun
from vo.motion.stereo.estimators.base import StereoEstimator, make_result, stereo_estimators
from vo.motion.stereo.estimators.weighted import WeightedArun

SAMPLE_SIZE = 3
COLLINEAR_EPS = 1e-3
REFIT_ITERS = 3


def is_degenerate(sample: np.ndarray) -> bool:
    """True if the sample points are nearly collinear."""
    s = np.linalg.svd(sample - sample.mean(axis=0), compute_uv=False)
    return s[0] <= 0 or s[1] / s[0] < COLLINEAR_EPS


def mahalanobis_sq(R, t, data: Correspondences3D) -> np.ndarray:
    """Squared Mahalanobis distance of Q - (R P + t) with covariance cov_Q + R cov_P R^T, which grows with the depth of the point."""
    residual = data.Q - (data.P @ R.T + t)
    cov = data.cov_Q + R @ data.cov_P @ R.T
    return np.einsum("ni,ni->n", residual, np.linalg.solve(cov, residual[..., None])[..., 0])


def num_iterations(w: float, p: float, max_iters: int) -> int:
    """K = ln(1-p) / ln(1-w^s), capped at max_iters."""
    good = w**SAMPLE_SIZE
    if good <= 0:
        return max_iters
    if good >= 1:
        return 1
    return min(max_iters, max(1, math.ceil(math.log(1 - p) / math.log(1 - good))))


def subset(data: Correspondences3D, mask: np.ndarray) -> Correspondences3D:
    """Correspondences selected by a boolean mask or index array."""
    cov_P = None if data.cov_P is None else data.cov_P[mask]
    cov_Q = None if data.cov_Q is None else data.cov_Q[mask]
    return Correspondences3D(data.P[mask], data.Q[mask], cov_P, cov_Q)


class RANSAC(StereoEstimator):
    """Unweighted 3-point hypotheses scored by Mahalanobis distance, optionally refit by `inner`."""

    def __init__(self, inner: StereoEstimator | None, rng: np.random.Generator, threshold: float = 150.0, p: float = 0.99, max_iters: int = 500):
        self.inner = inner
        self.rng = rng
        self.threshold = threshold
        self.p = p
        self.max_iters = max_iters

    def estimate(self, data: Correspondences3D) -> EstimationResult:
        if data.cov_P is None or data.cov_Q is None:
            raise ValueError("RANSAC needs cov_P and cov_Q in Correspondences3D")
        n = len(data.P)
        if n < SAMPLE_SIZE:
            raise ValueError(f"RANSAC needs at least {SAMPLE_SIZE} correspondences, got {n}")

        best, best_count, best_cost = None, 0, np.inf
        K, k = self.max_iters, 0
        while k < K:
            k += 1
            sample = subset(data, self.rng.choice(n, SAMPLE_SIZE, replace=False))
            if is_degenerate(sample.P) or is_degenerate(sample.Q):
                continue
            try:
                R, t, s, d = align(sample.P, sample.Q)
            except ValueError:
                continue
            distance = mahalanobis_sq(R, t, data)
            inliers = distance < self.threshold
            count, cost = int(inliers.sum()), distance[inliers].sum()
            if count > best_count or (count == best_count and count > 0 and cost < best_cost):
                best, best_count, best_cost = inliers, count, cost
                fit = make_result(sample, R, t, s, d)
                K = num_iterations(count / n, self.p, self.max_iters)

        if best_count < SAMPLE_SIZE:
            raise ValueError("RANSAC found no consensus set with at least 3 inliers")

        # A least-squares refit can lose consensus. Keep the pose and mask together.
        refits = 0
        while self.inner is not None and refits < REFIT_ITERS:
            try:
                candidate = self.inner.estimate(subset(data, best))
            except (ValueError, np.linalg.LinAlgError):
                break
            distance = mahalanobis_sq(candidate.R, candidate.t, data)
            refined = distance < self.threshold
            count, cost = int(refined.sum()), distance[refined].sum()
            if count < best_count or (count == best_count and cost >= best_cost):
                break
            fit, best, best_count, best_cost = candidate, refined, count, cost
            refits += 1

        residuals = np.linalg.norm(data.Q - (data.P @ fit.R.T + fit.t), axis=1)
        return replace(fit, inliers=best, diagnostics={
            **fit.diagnostics, "residuals": residuals, "iterations": np.array(k), "refits": np.array(refits),
        })


def factory(inner_cls):
    return lambda *, rng, **kwargs: RANSAC(inner_cls(), rng, **kwargs)


stereo_estimators.register("ransac")(factory(Arun))
stereo_estimators.register("ransac_weighted")(factory(WeightedArun))
stereo_estimators.register("ransac_raw")(lambda *, rng, **kwargs: RANSAC(None, rng, **kwargs))
