"""Shared data structures passed between modules (no logic, only containers)."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from vo.data.camera import FisheyeCamera


@dataclass(frozen=True, slots=True)
class StereoCalibration:
    left: "FisheyeCamera"
    right: "FisheyeCamera"
    R_s: np.ndarray  # (3,3), X_r = R_s X_l + t_s
    t_s: np.ndarray  # (3,), meters


@dataclass(frozen=True, slots=True)
class Features:
    keypoints: np.ndarray  # (M,2), raw pixels
    descriptors: np.ndarray | None  # (M,D)
    image_size: tuple[int, int]  # (width, height)


# TODO: use @dataclass(frozen=True, slots=True); numpy arrays inside, shapes in comments
# TODO: StereoMatches: i, j (frame ids), left_i, right_i, left_j, right_j, each (N,2) pixels; row k is one 3D point
# TODO: Correspondences3D: P, Q (N,3) meters in left frames i and j, cov_P, cov_Q (N,3,3), obs_j (N,2) calibrated left coords, focal
# TODO: EstimationResult: R, t (meters), inliers mask, diagnostics (singular values of H, d)
# TODO: SyntheticScene: StereoMatches or Correspondences3D, true R, t, true points
# TODO: PairRecord: one evaluation row (i, j, e_R, e_t, n_matches, n_triangulated, n_inliers, median_depth, singular values of H, d, time)
