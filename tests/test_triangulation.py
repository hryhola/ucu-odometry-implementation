import cv2
import numpy as np

from vo.motion.epipolar import epipolar_filter
from vo.motion.triangulation import triangulate

R_S = cv2.Rodrigues(np.array([0.01, -0.02, 0.015]))[0]
T_S = np.array([-0.08, 0.0, 0.001])


def project(points):
    """Calibrated coordinates of (N,3) left-frame points in both cameras."""
    right = points @ R_S.T + T_S
    return points[:, :2] / points[:, 2:], right[:, :2] / right[:, 2:]


def make_points(n=200):
    rng = np.random.default_rng(0)
    return np.c_[rng.uniform(-3, 3, n), rng.uniform(-2, 2, n), rng.uniform(1, 10, n)]


def test_exact_points_are_recovered():
    points = make_points()
    X, S = triangulate(*project(points), R_S, T_S)
    assert S.shape == (len(points), 4)
    np.testing.assert_allclose(X, points, atol=1e-8)
    assert (S[:, 3] < 1e-9).all()  # the rays intersect


def test_point_behind_the_cameras_is_nan():
    points = np.array([[0.5, 0.2, 3.0], [0.5, 0.2, -3.0]])
    X, _ = triangulate(*project(points), R_S, T_S)
    np.testing.assert_allclose(X[0], points[0], atol=1e-8)
    assert np.isnan(X[1]).all()


def test_point_beyond_max_depth_is_nan():
    points = np.array([[0.0, 0.0, 5.0], [0.0, 0.0, 50.0]])
    X, _ = triangulate(*project(points), R_S, T_S, max_depth=30)
    assert np.isfinite(X[0]).all() and np.isnan(X[1]).all()


def test_empty_input():
    X, S = triangulate(np.empty((0, 2)), np.empty((0, 2)), R_S, T_S)
    assert X.shape == (0, 3) and S.shape == (0, 4)


def test_half_pixel_noise_gives_small_depth_error():
    points = make_points()
    rng = np.random.default_rng(1)
    x_l, x_r = (x + rng.normal(0, 0.5 / 275, x.shape) for x in project(points))
    X, _ = triangulate(x_l, x_r, R_S, T_S)
    near = points[:, 2] < 4  # with an 8 cm baseline only near points are accurate
    error = np.abs(X[near, 2] - points[near, 2]) / points[near, 2]
    assert np.median(error) < 0.1


def test_filter_rejects_pairs_off_the_epipolar_line():
    x_l, x_r = project(make_points())
    assert epipolar_filter(x_l, x_r, R_S, T_S).all()
    assert not epipolar_filter(x_l, x_r + [0, 0.1], R_S, T_S).any()
