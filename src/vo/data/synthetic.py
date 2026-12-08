"""Synthetic stereo scenes with known (R, t)."""

import numpy as np
from dataclasses import replace
from vo.datatypes import SyntheticScene, StereoMatches

def generate_iso3d(n_points, noise, rng, geometry="volume", depth_range=(4,8), thickness=0.01, rotation_deg=10.0, translation=(0.5, 0.0, 0.0),):
    # Generate 3D points in front of the camera
    z_min, z_max = depth_range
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


    # Known rotation: 10 degrees around z-axis
    angle = np.deg2rad(rotation_deg)
    c, s = np.cos(angle), np.sin(angle)

    R_true = np.array([
        [c, -s, 0],
        [s, c, 0],
        [0, 0, 1]
    ])

    # Known translation in meters
    t_true = np.array(translation)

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

    if (np.any(points[:, 2] <= 0)):
        raise ValueError("Points must have positive depth")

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

def normalized_to_pixels(points, K):
    """Convert normalized image coordinates to pixels"""
    
    return points @ K[:2, :2].T + K[:2, 2]

def generate_four_views_pixels(scene, R_s, t_s, K_left, K_right, noise, rng):
    """Generate four pinhole-camera pixel observations"""

    views = generate_four_views(scene, R_s, t_s)
    cameras = (K_left, K_right, K_left, K_right)

    return tuple(
        normalized_to_pixels(points, K)
        + rng.normal(0, noise, points.shape) # add an independent Gaussian error for every measured coordinate
        for points, K in zip(views, cameras)
    )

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


def add_outliers(matches, outlier_ratio, image_size, rng):
    """Corrupt one randomly chosen image observation per outlier."""
    if not 0 <= outlier_ratio <= 1:
        raise ValueError("outlier_ratio must be between 0 and 1")

    width, height = image_size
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
        views[name][idx] = rng.uniform([0, 0], [width, height])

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
    baseline=0.2,
    geometry="volume",
    outlier_ratio=0.0,
):
    if noise_model not in ("pixel", "iso3d"):
        raise ValueError(f"Unknown noise model: {noise_model}")

    if noise_model == "iso3d" and outlier_ratio:
        raise ValueError("Outliers require pixel noise model")

    # Pixel noise starts from noise-free 3D points.
    noise_3d = noise if noise_model == "iso3d" else 0

    scene = generate_iso3d(
        n_points, noise_3d, rng,
        geometry=geometry,
        depth_range=depth_range,
    )

    if noise_model == "iso3d":
        return scene

    # Simple aligned stereo cameras.
    R_s = np.eye(3)
    t_s = np.array([-baseline, 0, 0])

    K = np.array([
        [300, 0, 320],
        [0, 300, 240],
        [0, 0, 1],
    ])

    matches = generate_stereo_matches(
        scene, R_s, t_s, K, K, noise, rng
    )

    if outlier_ratio > 0:
        matches = add_outliers(
            matches, outlier_ratio, (640, 480), rng
        )

    return replace(scene, matches=matches)


# TODO: return SyntheticScene from vo.datatypes; rng from config.make_rng
# TODO: geometry: 'volume' | 'plane' | 'line' (nearly collinear, with adjustable thickness)
# TODO: noise_model 'pixel': independent pixel noise in all four images, then triangulate (realistic stereo experiments)
# TODO: outliers: replace observations in one randomly chosen image with random pixels, then triangulate