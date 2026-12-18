"""Arun with one scalar weight per point."""

from vo.datatypes import Correspondences3D, EstimationResult
from vo.motion.stereo.align import align
from vo.motion.stereo.estimators.base import StereoEstimator, make_result, stereo_estimators
from vo.motion.stereo.uncertainty import scalar_weights

@stereo_estimators.register("weighted")
class WeightedArun(StereoEstimator):
    """Alignment with the weight of each point 1 / (tr cov_P + tr cov_Q), so far (noisy) points count less."""

    def estimate(self, data: Correspondences3D) -> EstimationResult:
        if data.cov_P is None or data.cov_Q is None:
            raise ValueError("WeightedArun needs cov_P and cov_Q in Correspondences3D")
        w = scalar_weights(data.cov_P, data.cov_Q)
        R, t, s, d = align(data.P, data.Q, w)
        return make_result(data, R, t, s, d, weights=w)
