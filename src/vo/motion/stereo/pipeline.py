"""Relative motion with metric scale from two stereo frames; convention: X_j = R X_i + t (camera motion is the inverse)."""

import numpy as np

from vo.datatypes import Correspondences3D, Correspondences3D2D, StereoFrame
from vo.evaluation.metrics import Timer
from vo.features.base import FeatureExtractor, FeatureMatcher
from vo.motion.epipolar import epipolar_filter
from vo.motion.stereo.uncertainty import point_covariance
from vo.motion.triangulation import reprojection_error, triangulate


class StereoPipeline:
    """Stereo frame -> 3D points of the left keypoints, two frames -> 3D-3D correspondences."""

    def __init__(self, extractor: FeatureExtractor, matcher: FeatureMatcher, pixel_sigma=1.0, max_error_px=4.0, max_depth=100.0, undistort=False):
        self.extractor = extractor
        self.matcher = matcher
        self.pixel_sigma = pixel_sigma
        self.max_error_px = max_error_px
        self.max_depth = max_depth
        self.undistort = undistort

    @property
    def params(self) -> dict:
        return dict(pixel_sigma=self.pixel_sigma, max_error_px=self.max_error_px, max_depth=self.max_depth, undistort=self.undistort)

    def frame(self, seq, index) -> StereoFrame:
        """Detect, match left-right, epipolar filter and triangulate frame `index` of a sequence; with undistort, features are found on the undistorted images (their keypoints are then undistorted pixels)."""
        calib = seq.calib
        with Timer() as timer:
            _, left, right, gt = seq.frame(index, undistort=self.undistort)
            f_left, f_right = self.extractor.extract(left), self.extractor.extract(right)
            idx = self.matcher.match(f_left, f_right)

            if self.undistort:
                x_l = (f_left.keypoints[idx[:, 0]] - calib.left.K[:2, 2]) / np.diag(calib.left.K)[:2]
                x_r = (f_right.keypoints[idx[:, 1]] - calib.right.K[:2, 2]) / np.diag(calib.right.K)[:2]
            else:
                x_l = calib.left.undistort_points(f_left.keypoints[idx[:, 0]])
                x_r = calib.right.undistort_points(f_right.keypoints[idx[:, 1]])
            f = calib.left.K[0, 0]
            good = epipolar_filter(x_l, x_r, calib.R_s, calib.t_s, max_error=self.max_error_px / f)
            X, _ = triangulate(x_l[good], x_r[good], calib.R_s, calib.t_s, max_depth=self.max_depth)
            reproj = reprojection_error(X, x_l[good], x_r[good], calib.R_s, calib.t_s, f)
            cov = point_covariance(X, calib.R_s, calib.t_s, tau=self.pixel_sigma / f)

            keypoints = f_left.keypoints
            X_left = np.full((len(keypoints), 3), np.nan)
            cov_left = np.full((len(keypoints), 3, 3), np.nan)
            X_left[idx[good, 0]] = X
            cov_left[idx[good, 0]] = cov
            pixels_u = keypoints if self.undistort else calib.left.undistort_points(keypoints) @ calib.left.K[:2, :2].T + calib.left.K[:2, 2]
            column, row = np.clip(keypoints.round().astype(int), 0, np.array(left.shape[::-1]) - 1).T

        valid = np.isfinite(X[:, 0])
        stats = dict(
            sequence=seq.name, frame=index, keypoints=len(keypoints), lr_matches=len(idx), epipolar_inliers=int(good.sum()),
            triangulated=int(valid.sum()), median_depth=float(np.median(X[valid, 2])) if valid.any() else np.nan,
            reproj_median_px=float(np.median(reproj[valid])) if valid.any() else np.nan,
            reproj_max_px=float(reproj[valid].max()) if valid.any() else np.nan, time=timer.elapsed,
        )
        return StereoFrame(seq.name, index, f_left, X_left, cov_left, left if self.undistort else calib.left.undistort_image(left), pixels_u, left[row, column], gt, stats)

    def match(self, a: StereoFrame, b: StereoFrame) -> np.ndarray:
        """(M,2) indices of the keypoints of the left images of two frames that match."""
        return self.matcher.match(a.features, b.features)

    def correspondences(self, a: StereoFrame, b: StereoFrame, idx=None) -> tuple[Correspondences3D, int]:
        """Left-image matches of two frames that have depth in both; also returns the match count."""
        idx = self.match(a, b) if idx is None else idx
        P, Q = a.X[idx[:, 0]], b.X[idx[:, 1]]
        ok = np.isfinite(P[:, 0]) & np.isfinite(Q[:, 0])
        return Correspondences3D(P[ok], Q[ok], a.cov[idx[:, 0]][ok], b.cov[idx[:, 1]][ok]), len(idx)

    def correspondences_2d(self, a: StereoFrame, b: StereoFrame, K: np.ndarray, idx=None) -> tuple[Correspondences3D2D, int]:
        """Matches with depth in frame a (frame b needs none) as 3D points and calibrated pixels of b; also returns the match count."""
        idx = self.match(a, b) if idx is None else idx
        X = a.X[idx[:, 0]]
        ok = np.isfinite(X[:, 0])
        x = (b.pixels_u[idx[:, 1]] - K[:2, 2]) / np.diag(K)[:2]
        return Correspondences3D2D(X[ok], x[ok], a.cov[idx[:, 0]][ok], self.pixel_sigma / K[0, 0]), len(idx)
