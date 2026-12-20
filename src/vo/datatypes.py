"""Shared data structures passed between modules (no logic, only containers)."""

from dataclasses import dataclass, field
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
class StereoFrame:
    """One triangulated stereo frame: a 3D point (NaN where there is no depth) for every left keypoint, in the left camera frame."""

    sequence: str
    index: int
    features: Features  # left image, raw pixels
    X: np.ndarray  # (M,3) meters
    cov: np.ndarray  # (M,3,3)
    image_u: np.ndarray  # undistorted left image
    pixels_u: np.ndarray  # (M,2) keypoints in the undistorted image
    intensity: np.ndarray  # (M,) gray level of every keypoint
    gt: tuple[np.ndarray, np.ndarray] | None  # IMU pose (R, t) in the world
    stats: dict[str, float]  # counts along the way, reprojection error, time


@dataclass(frozen=True, slots=True)
class SyntheticScene:
    """Known motion and corresponding 3D points in the two left-camera frames (P_true, Q_true: ground truth in meters)."""

    P: np.ndarray
    Q: np.ndarray
    R_true: np.ndarray # Known rotation
    t_true: np.ndarray # Known translation
    P_true: np.ndarray  # Original points, without noise
    Q_true: np.ndarray
    matches: StereoMatches | None = None
    calibration: StereoCalibration | None = None

@dataclass(frozen=True, slots=True)
class Correspondences3D:
    """3D-3D correspondences between left-camera frames i and j (meters)."""

    P: np.ndarray  # (N,3) points in left frame i
    Q: np.ndarray  # (N,3) points in left frame j
    cov_P: np.ndarray | None = None  # (N,3,3) covariances of P
    cov_Q: np.ndarray | None = None  # (N,3,3) covariances of Q


@dataclass(frozen=True, slots=True)
class Correspondences3D2D:
    """3D points of frame i matched to their 2D observations in frame j (the PnP input)."""

    X: np.ndarray  # (N,3) points in left frame i, meters
    x: np.ndarray  # (N,2) calibrated (normalized) coordinates in frame j
    cov_X: np.ndarray | None = None  # (N,3,3) covariances of X
    tau: float = 1e-3  # std of the 2D observation in calibrated units (pixel sigma / focal length)


@dataclass(frozen=True, slots=True)
class EstimationResult:
    """Rigid motion Q ~ R P + t, with optional inlier mask and diagnostics."""

    R: np.ndarray  # (3,3)
    t: np.ndarray  # (3,), meters
    inliers: np.ndarray | None = None  # (N,) bool mask
    diagnostics: dict[str, np.ndarray] = field(default_factory=dict)
    # e.g. {"H_singular_values": (3,), "d": (3,)} for the Kabsch/SVD estimator


@dataclass(frozen=True, slots=True)
class PairRecord:
    """One evaluation row: the estimate of one estimator for frames i -> j and everything needed to analyse it (NaN without ground truth)."""

    sequence: str
    i: int
    j: int
    estimator: str
    R: np.ndarray  # (3,3)
    t: np.ndarray  # (3,), meters
    e_R: float  # degrees
    e_t: float  # meters
    e_t_rel: float  # |t - t_gt| / |t_gt|
    e_t_angle: float  # degrees between t and t_gt, NaN if the true translation is tiny
    angle: float  # degrees, rotation angle of R
    angle_gt: float
    t_norm: float  # meters
    t_norm_gt: float
    n_matches: int  # left i - left j matches
    n_triangulated: int  # matches with depth in both frames
    n_inliers: int  # equals n_triangulated without outlier rejection
    median_depth: float  # meters, of the points in frame i
    singular_values: np.ndarray  # (3,) of H
    d: float  # det(V U^T)
    margin: float  # s2 + d * s3, small means R is not unique
    residual_median: float  # meters, over all triangulated points
    residual_max: float
    time: float  # seconds
    fallback: str = "none"  # none = estimated directly; previous = the previous pair's motion; split = composed from two shorter pairs
    rot_std_deg: float = float("nan")  # predicted rotation std, sqrt of the trace of the 3x3 block of (J^T W J)^-1 over the inliers
    rot_std_max_deg: float = float("nan")  # std along the worst rotation axis
    rot_aniso: float = float("nan")  # sqrt(largest / smallest eigenvalue) of the rotation covariance
    trans_std_m: float = float("nan")  # the same for the translation
    trans_std_max_m: float = float("nan")
    trans_aniso: float = float("nan")
    chi2_dof: float = float("nan")  # r^T W r per degree of freedom, about 1 if the noise model is right
    geom_l2_l1: float = float("nan")  # eigenvalue ratios of the scatter of the points: small = flat or line-like geometry
    geom_l3_l1: float = float("nan")
    z_R: float = float("nan")  # e_R / rot_std_deg, about 1 (RMS) if the predicted uncertainty is right, much more = overconfident
    z_t: float = float("nan")  # e_t / trans_std_m
