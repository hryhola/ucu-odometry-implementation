"""Base class for 3D-3D motion estimators."""

from vo.registry import Registry

stereo_estimators = Registry("stereo estimator")


# TODO: use Correspondences3D and EstimationResult from vo.datatypes
# TODO: StereoEstimator ABC: estimate(data: Correspondences3D) -> EstimationResult
