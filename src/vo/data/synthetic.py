"""Synthetic stereo scenes with known (R, t)."""

from dataclasses import dataclass, replace

import cv2
import numpy as np

from vo.data.camera import FisheyeCamera
from vo.datatypes import StereoCalibration, StereoMatches, SyntheticScene


def normalized_to_pixels(points, K):
    """Convert normalized image coordinates to pixels"""

    return points @ K[:2, :2].T + K[:2, 2]


def pixels_to_normalized(points, K):
    """Convert pinhole pixel coordinates to normalized coordinates."""
    return (points - K[:2, 2]) @ np.linalg.inv(K[:2, :2]).T


def normalize_stereo_matches(matches, K_left, K_right):
    """Normalize ideal pinhole matches given two intrinsic matrices.

    For generated scenes, use triangulation_inputs(scene) with the stored calibration.
    """
    return (
        pixels_to_normalized(matches.left_i, K_left),
        pixels_to_normalized(matches.right_i, K_right),
        pixels_to_normalized(matches.left_j, K_left),
        pixels_to_normalized(matches.right_j, K_right),
    )


@dataclass(frozen=True, eq=False)
class PinholeCamera:
    """Ideal synthetic camera with no lens distortion."""

    K: np.ndarray
    resolution: tuple[int, int]

    def undistort_points(self, points):
        return pixels_to_normalized(points, self.K)


def _validate_noise(noise):
    if not np.isfinite(noise) or noise < 0:
        raise ValueError("noise must be finite and nonnegative")


def generate_iso3d(
    n_points, noise, rng, geometry="volume", depth_range=(4, 8),
    thickness=0.01, rotation_deg=10.0, translation=(0.5, 0.0, 0.0),
):
    _validate_noise(noise)
    if isinstance(n_points, bool) or not isinstance(n_points, (int, np.integer)) or n_points < 0:
        raise ValueError("n_points must be a nonnegative integer")

    # Generate 3D points in front of the camera
    z_min, z_max = depth_range
    if not 0 < z_min <= z_max or not np.isfinite(z_max):
        raise ValueError("depth_range must be finite, positive and ordered")
    z_middle = (z_min + z_max) / 2

    P_true = rng.uniform(
        low=[-2, -2, z_min],
        high=[2, 2, z_max],
        size=(n_points, 3),
    )

    if geometry == "plane":
        P_true[:, 2] = z_middle

    elif geometry == "line":
        P_true[:, 1] = rng.normal(0, thickness, n_points)
        P_true[:, 2] = z_middle + rng.normal(
            0, thickness, n_points
        )

    elif geometry != "volume":
        raise ValueError(f"Unknown geometry: {geometry}")

    # Rotate about the left camera z-axis.
    angle = np.deg2rad(rotation_deg)
    c, s = np.cos(angle), np.sin(angle)

    R_true = np.array([
        [c, -s, 0],
        [s, c, 0],
        [0, 0, 1]
    ])

    # Known translation in meters
    t_true = np.asarray(translation, dtype=float)
    if t_true.shape != (3,) or not np.isfinite(t_true).all():
        raise ValueError("translation must contain three finite coordinates")

    # Transform original points
    Q_true = P_true @ R_true.T + t_true

    # Add independent Gaussian noise to both point sets
    P = P_true + rng.normal(0, noise, P_true.shape)
    Q = Q_true + rng.normal(0, noise, Q_true.shape)

    return SyntheticScene(
        P=P,
        Q=Q,
        R_true=R_true,
        t_true=t_true,
        P_true=P_true,
        Q_true=Q_true,
    )


def project_normalized(points):
    """Project 3D camera-frame points to normalized 2D coordinates"""
    points = np.asarray(points, dtype=float)

    if not np.isfinite(points).all() or np.any(points[:, 2] <= 0):
        raise ValueError("Points must be finite and have positive depth")

    return points[:, :2] / points[:, 2:3]


def project_stereo_normalized(points_left, R_s, t_s):
    """Project 3D points into two calibrated stereo cameras"""
    points_left = np.asarray(points_left, dtype=float)

    # Convert points from the left camera frame to the right
    points_right = points_left @ R_s.T + t_s

    # Project into both images
    left = project_normalized(points_left)
    right = project_normalized(points_right)

    return left, right


def generate_four_views(scene, R_s, t_s):
    """Generate four noise-free, normalized stereo observations"""

    left_i, right_i = project_stereo_normalized(scene.P_true, R_s, t_s)
    left_j, right_j = project_stereo_normalized(scene.Q_true, R_s, t_s)

    return left_i, right_i, left_j, right_j


def _project_pixels(rays, camera):
    """Project normalized rays through one lens. A bare K denotes an ideal pinhole."""
    if len(rays) == 0:
        return rays.copy()
    if isinstance(camera, FisheyeCamera):
        return cv2.fisheye.distortPoints(
            rays.reshape(-1, 1, 2), camera.K, camera.D
        ).reshape(-1, 2)
    K = camera.K if isinstance(camera, PinholeCamera) else camera
    return normalized_to_pixels(rays, K)


def generate_four_views_pixels(scene, R_s, t_s, K_left, K_right, noise, rng):
    """Project to raw pixels and add independent noise in all four views.

    Each camera argument can be a pinhole intrinsic matrix or a camera from
    StereoCalibration. An equidistant lens still distorts rays when D is zero.
    """
    views = generate_four_views(scene, R_s, t_s)
    observations = []
    for rays, camera in zip(views, (K_left, K_right, K_left, K_right)):
        pixels = _project_pixels(rays, camera)
        observations.append(pixels + rng.normal(0, noise, pixels.shape))
    return tuple(observations)


def generate_stereo_matches(scene, R_s, t_s, K_left, K_right, noise, rng):
    left_i, right_i, left_j, right_j = generate_four_views_pixels(
        scene, R_s, t_s, K_left, K_right, noise, rng
    )

    return StereoMatches(
        i=0,
        j=1,
        left_i=left_i,
        right_i=right_i,
        left_j=left_j,
        right_j=right_j,
    )


def add_outliers(matches, outlier_ratio, image_size, rng, *, right_image_size=None):
    """Corrupt one random view in each of floor(N * outlier_ratio) distinct matches."""
    if not 0 <= outlier_ratio <= 1:
        raise ValueError("outlier_ratio must be between 0 and 1")

    right_image_size = image_size if right_image_size is None else right_image_size
    names = ("left_i", "right_i", "left_j", "right_j")

    views = {
        name: getattr(matches, name).copy()
        for name in names
    }

    n_points = len(matches.left_i)
    n_outliers = int(n_points * outlier_ratio)

    indices = rng.choice(n_points, n_outliers, replace=False)

    for idx in indices:
        name = names[rng.integers(4)]
        size = image_size if name.startswith("left") else right_image_size
        views[name][idx] = rng.uniform([0, 0], size)

    return StereoMatches(
        i=matches.i,
        j=matches.j,
        **views,
    )


def generate_scene(
    n_points,
    noise,
    rng,
    noise_model="pixel",
    depth_range=(4, 8),
    baseline=None,
    geometry="volume",
    outlier_ratio=0.0,
    *,
    rotation_deg=10.0,
    translation=(0.5, 0.0, 0.0),
    thickness=0.01,
    calibration=None,
):
    """Simulate a rigid motion between two left-camera frames (lengths in meters).

    Pixel mode stores raw observations in matches and ground truth in P and Q.
    Use triangulation_inputs(scene) to prepare each frame for reconstruction.
    Noise is a per-coordinate Gaussian standard deviation in pixels (pixel)
    or meters (iso3d).
    Supply a dataset stereo calibration for fisheye pixels, or use the ideal
    aligned pinhole rig (default baseline 0.2 m). Line thickness can perturb
    depth outside depth_range. Motion and stereo extrinsics can also move
    points behind a camera. Any nonpositive depth in any of the four views
    raises ValueError for the whole scene. Off-image projections are retained.
    """
    if noise_model == "pixel":
        _validate_noise(noise)
    if not 0 <= outlier_ratio <= 1:
        raise ValueError("outlier_ratio must be between 0 and 1")
    if calibration is not None and (baseline is not None or noise_model == "iso3d"):
        raise ValueError("calibration requires pixel mode and specifies its own baseline")
    if noise_model not in ("pixel", "iso3d"):
        raise ValueError(f"Unknown noise model: {noise_model}")

    if noise_model == "iso3d" and baseline is not None:
        raise ValueError("baseline requires pixel mode")
    if noise_model == "iso3d" and outlier_ratio:
        raise ValueError("Outliers require pixel noise model")

    # Pixel noise starts from noise-free 3D points.
    noise_3d = noise if noise_model == "iso3d" else 0

    scene = generate_iso3d(
        n_points, noise_3d, rng,
        geometry=geometry,
        depth_range=depth_range, thickness=thickness,
        rotation_deg=rotation_deg, translation=translation,
    )

    if noise_model == "iso3d":
        return scene

    if calibration is None:
        baseline = 0.2 if baseline is None else baseline
        if not np.isfinite(baseline) or baseline <= 0:
            raise ValueError("baseline must be finite and positive")
        K = np.array([[300., 0., 320.], [0., 300., 240.], [0., 0., 1.]])
        camera = PinholeCamera(K, (640, 480))
        calibration = StereoCalibration(
            camera, camera, np.eye(3), np.array([-baseline, 0., 0.])
        )

    left, right = calibration.left, calibration.right
    matches = generate_stereo_matches(
        scene, calibration.R_s, calibration.t_s, left, right, noise, rng
    )
    if outlier_ratio:
        matches = add_outliers(
            matches, outlier_ratio, left.resolution, rng, right_image_size=right.resolution
        )
    return replace(scene, matches=matches, calibration=calibration)


def triangulation_inputs(scene):
    """Return (x_l, x_r, R_s, t_s) for each frame, preserving every match row."""
    calib, matches = scene.calibration, scene.matches
    if calib is None or matches is None:
        raise ValueError("Triangulation requires a pixel scene with calibration")
    return tuple(
        (calib.left.undistort_points(left), calib.right.undistort_points(right),
         calib.R_s, calib.t_s)
        for left, right in ((matches.left_i, matches.right_i),
                            (matches.left_j, matches.right_j))
    )
