"""Shared data structures passed between modules (no logic, only containers)."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from vo.data.camera import FisheyeCamera
    from vo.data.synthetic import PinholeCamera


@dataclass(frozen=True, slots=True)
class StereoCalibration:
    left: "FisheyeCamera | PinholeCamera"
    right: "FisheyeCamera | PinholeCamera"
    R_s: np.ndarray  # (3,3), X_r = R_s X_l + t_s
    t_s: np.ndarray  # (3,), meters


@dataclass(frozen=True, slots=True)
class Features:
    keypoints: np.ndarray  # (M,2), raw pixels
    descriptors: np.ndarray | None  # (M,D)
    image_size: tuple[int, int]  # (width, height)


@dataclass(frozen=True, slots=True)
class StereoMatches:
    i: int
    j: int
    left_i: np.ndarray   # (N,2) pixels of frame i
    right_i: np.ndarray  # (N,2) pixels of frame i
    left_j: np.ndarray   # (N,2) pixels of frame j
    right_j: np.ndarray  # (N,2) pixels of frame j

@dataclass(frozen=True, slots=True)
class SyntheticScene:
    """Known motion and corresponding 3D points in the two left-camera frames.

    P_true and Q_true are ground truth in meters. In iso3d mode, P and Q are
    the 3D observations after adding noise. In pixel mode, P and Q equal
    P_true and Q_true. The simulated measurements are the pixels in matches,
    and recovering measured 3D positions requires triangulation.
    """

    P: np.ndarray
    Q: np.ndarray
    R_true: np.ndarray # Known rotation
    t_true: np.ndarray # Known translation
    P_true: np.ndarray  # Original points, without noise
    Q_true: np.ndarray
    matches: StereoMatches | None = None
    calibration: StereoCalibration | None = None

# TODO: use @dataclass(frozen=True, slots=True); numpy arrays inside, shapes in comments
# TODO: Correspondences3D: P, Q (N,3) meters in left frames i and j, cov_P, cov_Q (N,3,3), obs_j (N,2) calibrated left coords, focal
# TODO: EstimationResult: R, t (meters), inliers mask, diagnostics (singular values of H, d)
# TODO: PairRecord: one evaluation row (i, j, e_R, e_t, n_matches, n_triangulated, n_inliers, median_depth, singular values of H, d, time)
