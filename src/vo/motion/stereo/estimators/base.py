"""Base class and result helper for 3D-3D motion estimators."""

from abc import ABC, abstractmethod

import numpy as np

from vo.registry import Registry
from vo.datatypes import Correspondences3D, EstimationResult

stereo_estimators = Registry("stereo estimator")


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
