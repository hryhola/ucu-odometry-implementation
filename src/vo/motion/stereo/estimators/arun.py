"""Unweighted rigid alignment of two 3D point sets (Arun et al. 1987, with the Kabsch/Umeyama determinant correction)."""

from vo.datatypes import Correspondences3D, EstimationResult
from vo.motion.stereo.align import align
from vo.motion.stereo.estimators.base import StereoEstimator, make_result, stereo_estimators


@stereo_estimators.register("arun")
class Arun(StereoEstimator):
    """Alignment with equal weights on all points."""

    def estimate(self, data: Correspondences3D) -> EstimationResult:
        R, t, s, d = align(data.P, data.Q)
        return make_result(data, R, t, s, d)
