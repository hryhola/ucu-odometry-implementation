"""Base class and result helper for 3D-3D motion estimators."""

from abc import ABC, abstractmethod

import numpy as np

from vo.registry import Registry
from vo.datatypes import Correspondences3D, Correspondences3D2D, EstimationResult

stereo_estimators = Registry("stereo estimator")
pnp_estimators = Registry("PnP estimator")


class StereoEstimator(ABC):

    @abstractmethod
    def estimate(self, data: Correspondences3D) -> EstimationResult:
        pass


def make_result(data: Correspondences3D, R, t, s, d, **diagnostics) -> EstimationResult:
    """EstimationResult with the singular values, d and the per-point residuals; extra diagnostics are added as given."""
    residuals = np.linalg.norm(data.Q - (data.P @ R.T + t), axis=1)
    return EstimationResult(
        R=R, t=t, diagnostics={"singular_values": s, "d": np.array(d), "residuals": residuals, **diagnostics}
    )


class PnPEstimator(ABC):
    """3D-2D motion: x_j ~ project(R X_i + t)."""

    @abstractmethod
    def estimate(self, data: Correspondences3D2D) -> EstimationResult:
        pass
