import cv2
import numpy as np
import pytest

from vo.data.camera import FisheyeCamera
from vo.data.synthetic import (
    add_outliers, generate_four_views, generate_iso3d, generate_scene,
    generate_stereo_matches, normalize_stereo_matches, normalized_to_pixels,
    pixels_to_normalized, project_normalized, project_stereo_normalized,
    triangulation_inputs,
)
from vo.datatypes import StereoCalibration
from vo.motion import triangulation


@pytest.mark.parametrize(("n_points", "noise", "error"), [
    (-1, 0, "n_points"), (2.5, 0, "n_points"),
    (4, -1, "noise"), (4, np.nan, "noise"),
])
def test_generate_iso3d_rejects_invalid_inputs(n_points, noise, error):
    with pytest.raises(ValueError, match=error):
        generate_iso3d(n_points, noise, np.random.default_rng(42))


def test_iso3d_rejects_explicit_baseline():
    with pytest.raises(ValueError, match="baseline"):
        generate_scene(4, 0, np.random.default_rng(42), "iso3d", baseline=0.5)


def test_generate_iso3d_without_noise():
    rng = np.random.default_rng(42)

    scene = generate_iso3d(
        n_points=100,
        noise=0,
        rng=rng,
    )

    assert scene.P.shape == (100, 3)
    assert scene.Q.shape == (100, 3)

    np.testing.assert_allclose(
        scene.Q,
        scene.P @ scene.R_true.T + scene.t_true,
        atol=1e-12,
    )

def test_generate_iso3d_with_noise():
    rng = np.random.default_rng(42)

    scene = generate_iso3d(
        n_points=100,
        noise=0.1,
        rng=rng,
    )

    # Noise should disturb the exact transformation.
    assert not np.allclose(scene.Q, scene.P @ scene.R_true.T + scene.t_true)


def test_generate_iso3d_reproducibility():
    rng1 = np.random.default_rng(42)
    rng2 = np.random.default_rng(42)

    scene1 = generate_iso3d(100, 0.1, rng1)
    scene2 = generate_iso3d(100, 0.1, rng2)

    for name in ("P", "Q", "R_true", "t_true", "P_true", "Q_true"):
        np.testing.assert_array_equal(
            getattr(scene1, name),
            getattr(scene2, name),
        )

def test_plane_geometry():
    rng = np.random.default_rng(42)
    scene = generate_iso3d(100, 0, rng, geometry="plane")

    assert np.allclose(scene.P_true[:, 2], 6.0)


def test_line_geometry():
    rng = np.random.default_rng(42)
    scene = generate_iso3d(
        100, 0, rng, geometry="line", thickness=0
    )

    assert np.allclose(scene.P_true[:, 1], 0.0)
    assert np.allclose(scene.P_true[:, 2], 6.0)


def test_generate_iso3d_no_motion():
    scene = generate_iso3d(
        n_points=100,
        noise=0,
        rng=np.random.default_rng(42),
        rotation_deg=0,
        translation=(0, 0, 0),
    )

    np.testing.assert_allclose(
        scene.P,
        scene.Q,
        atol=1e-12,
    )


def test_project_normalized():
    points = np.array([
        [2, 4, 8],
        [4, 8, 16],
    ])

    result = project_normalized(points)

    expected = np.array([
        [0.25, 0.5],
        [0.25, 0.5],
    ])

    np.testing.assert_allclose(result, expected)


def test_project_stereo_normalized():
    points = np.array([[2, 0, 4]])

    R_s = np.eye(3)
    t_s = np.array([-0.2, 0, 0])

    left, right = project_stereo_normalized(
        points, R_s, t_s
    )

    np.testing.assert_allclose(left, [[0.5, 0]])
    np.testing.assert_allclose(right, [[0.45, 0]])


def test_generate_four_views():
    scene = generate_iso3d(
        n_points=10,
        noise=0,
        rng=np.random.default_rng(42),
        rotation_deg=0,
        translation=(0.5, 0, 0),
    )

    left_i, right_i, left_j, right_j = generate_four_views(
        scene,
        R_s=np.eye(3),
        t_s=np.array([-0.2, 0, 0]),
    )

    for points in (left_i, right_i, left_j, right_j):
        assert points.shape == (10, 2)

    # Stereo disparity equals baseline divided by depth.
    np.testing.assert_allclose(
        left_i[:, 0] - right_i[:, 0],
        0.2 / scene.P_true[:, 2],
    )

    # The simulated motion shifts the normalized x coordinate.
    np.testing.assert_allclose(
        left_j[:, 0] - left_i[:, 0],
        0.5 / scene.P_true[:, 2],
    )

def test_normalized_to_pixels():
    points = np.array([[0.5, 0.25]])
    K = np.array([
        [300, 0, 320],
        [0, 300, 240],
        [0, 0, 1],
    ])

    pixels = normalized_to_pixels(points, K)

    np.testing.assert_allclose(pixels, [[470, 315]])


def test_generate_stereo_matches():
    rng = np.random.default_rng(42)
    scene = generate_iso3d(10, 0, rng)

    K = np.array([
        [300, 0, 320],
        [0, 300, 240],
        [0, 0, 1],
    ])

    matches = generate_stereo_matches(
        scene, np.eye(3), np.array([-0.2, 0, 0]),
        K, K, noise=0, rng=rng,
    )

    assert matches.i == 0
    assert matches.j == 1

    for points in (
        matches.left_i, matches.right_i,
        matches.left_j, matches.right_j,
    ):
        assert points.shape == (10, 2)

def test_add_outliers():
    rng = np.random.default_rng(42)
    scene = generate_iso3d(10, 0, rng)

    K = np.array([
        [300, 0, 320],
        [0, 300, 240],
        [0, 0, 1],
    ])

    clean = generate_stereo_matches(
        scene, np.eye(3), np.array([-0.2, 0, 0]),
        K, K, noise=0, rng=rng,
    )

    noisy = add_outliers(
        clean, outlier_ratio=0.29,
        image_size=(640, 480), rng=rng,
    )

    names = ("left_i", "right_i", "left_j", "right_j")

    changed = sum(
        np.any(getattr(clean, name) != getattr(noisy, name), axis=1)
        for name in names
    )

    # Exactly two of the ten correspondences were corrupted.
    assert np.count_nonzero(changed) == 2

    # No correspondence was corrupted in more than one image.
    assert np.all(changed <= 1)


def test_generate_scene_pixel():
    scene = generate_scene(
        n_points=100,
        noise=1.0,
        rng=np.random.default_rng(42),
        noise_model="pixel",
        outlier_ratio=0.1,
    )

    assert scene.matches is not None
    assert scene.matches.left_i.shape == (100, 2)
    assert scene.matches.right_i.shape == (100, 2)
    assert scene.matches.left_j.shape == (100, 2)
    assert scene.matches.right_j.shape == (100, 2)

    # Pixel noise must not modify the true 3D points.
    np.testing.assert_array_equal(
        scene.P, scene.P_true
    )


def test_stereo_with_rotation():
    points = np.array([[2, 0, 4]])

    R_s = np.array([
        [0, -1, 0],
        [1,  0, 0],
        [0,  0, 1],
    ])

    left, right = project_stereo_normalized(
        points, R_s, np.zeros(3)
    )

    np.testing.assert_allclose(left, [[0.5, 0]])
    np.testing.assert_allclose(right, [[0, 0.5]])


def test_pixel_normalized_roundtrip():
    points = np.array([
        [0.5, 0.25],
        [-0.2, 0.1],
    ])

    K = np.array([
        [300, 0, 320],
        [0, 300, 240],
        [0, 0, 1],
    ])

    pixels = normalized_to_pixels(points, K)
    recovered = pixels_to_normalized(pixels, K)

    np.testing.assert_allclose(recovered, points)


def test_normalize_stereo_matches():
    rng = np.random.default_rng(42)

    scene = generate_iso3d(10, 0, rng)

    K = np.array([
        [300, 0, 320],
        [0, 300, 240],
        [0, 0, 1],
    ])

    matches = generate_stereo_matches(
        scene, np.eye(3), np.array([-0.2, 0, 0]),
        K, K, noise=0, rng=rng,
    )

    normalized = normalize_stereo_matches(matches, K, K)

    expected = generate_four_views(
        scene, np.eye(3), np.array([-0.2, 0, 0])
    )

    for actual, truth in zip(normalized, expected):
        np.testing.assert_allclose(actual, truth)


@pytest.fixture
def fisheye_rig():
    K = np.array([[300., 0., 320.], [0., 290., 240.], [0., 0., 1.]])
    left = FisheyeCamera(K, np.array([0.02, -0.01, 0., 0.]), (640, 480))
    K_right = np.array([[240., 0., 160.], [0., 250., 120.], [0., 0., 1.]])
    right = FisheyeCamera(K_right, np.array([-0.04, 0.01, 0., 0.]), (320, 240))
    R_s, _ = cv2.Rodrigues(np.array([0.04, -0.1, 0.02]))
    return StereoCalibration(left, right, R_s, np.array([-0.23, 0.01, 0.02]))


@pytest.mark.parametrize("fisheye", [False, True])
def test_calibrated_reconstruction(fisheye, fisheye_rig):
    options = {"calibration": fisheye_rig} if fisheye else {"baseline": 0.35}
    scene = generate_scene(50, 0, np.random.default_rng(2), **options)
    if fisheye:
        assert scene.calibration is fisheye_rig
        ideal = normalized_to_pixels(project_normalized(scene.P_true), fisheye_rig.left.K)
        assert not np.allclose(scene.matches.left_i, ideal)
    else:
        np.testing.assert_array_equal(scene.calibration.t_s, [-0.35, 0., 0.])
        expected = project_normalized(scene.P_true) * 300 + [320, 240]
        np.testing.assert_allclose(scene.matches.left_i, expected)

    for inputs, truth in zip(triangulation_inputs(scene), (scene.P_true, scene.Q_true), strict=True):
        left, right, R_s, t_s = inputs
        # Apply the left-to-right transform to column vectors independently.
        right_xyz = R_s @ truth.T + t_s[:, None]
        np.testing.assert_allclose(right, (right_xyz[:2] / right_xyz[2]).T, atol=1e-10)
        h = cv2.triangulatePoints(
            np.eye(3, 4), np.column_stack((R_s, t_s)), left.T, right.T
        )
        np.testing.assert_allclose((h[:3] / h[3]).T, truth, atol=1e-8, rtol=0)


def test_empty_fisheye_scene(fisheye_rig):
    scene = generate_scene(0, 1, np.random.default_rng(7), calibration=fisheye_rig)
    for left, right, _, _ in triangulation_inputs(scene):
        assert left.shape == right.shape == (0, 2)


def test_fisheye_noise_and_outliers(fisheye_rig):
    def sample(noise, ratio):
        return generate_scene(100, noise, np.random.default_rng(7),
                              calibration=fisheye_rig, outlier_ratio=ratio).matches

    clean, noisy = sample(0, 0), sample(1, 0)
    corrupted, repeated = sample(1, 0.25), sample(1, 0.25)
    counts = np.zeros(100, dtype=int)
    residuals = []
    for name in ("left_i", "right_i", "left_j", "right_j"):
        pixels = getattr(corrupted, name)
        np.testing.assert_array_equal(pixels, getattr(repeated, name))
        residuals.append(getattr(noisy, name) - getattr(clean, name))
        changed = np.any(pixels != getattr(noisy, name), axis=1)
        camera = fisheye_rig.left if name.startswith("left") else fisheye_rig.right
        assert np.all((pixels[changed] >= 0) & (pixels[changed] < camera.resolution))
        counts += changed
    assert counts.sum() == 25 and counts.max() == 1
    for i, residual in enumerate(residuals):
        assert 0.8 < residual.std() < 1.2
        for other in residuals[:i]:
            assert not np.array_equal(residual, other)


def test_iso3d_entry_point():
    scene = generate_scene(20, 0.1, np.random.default_rng(3), "iso3d",
                           depth_range=(7, 9), geometry="line", thickness=0,
                           rotation_deg=90, translation=(1, 2, 3))
    np.testing.assert_allclose(scene.P_true[:, 1:], np.tile([0, 8], (20, 1)))
    np.testing.assert_allclose(scene.Q_true[:, 1], scene.P_true[:, 0] + 2)
    assert not np.array_equal(scene.P, scene.P_true)
    with pytest.raises(ValueError, match="pixel scene"):
        triangulation_inputs(scene)


def test_unprojectable_points_are_reported():
    with pytest.raises(ValueError, match="positive depth"):
        generate_scene(10, 0, np.random.default_rng(3), translation=(0, 0, -10))


def test_project_triangulator_when_available(fisheye_rig):
    if not hasattr(triangulation, "triangulate"):
        pytest.skip("Team triangulate(x_l, x_r, R_s, t_s) is pending")
    scene = generate_scene(30, 0, np.random.default_rng(5), calibration=fisheye_rig)
    for inputs, truth in zip(triangulation_inputs(scene), (scene.P_true, scene.Q_true), strict=True):
        points, singular_values = triangulation.triangulate(*inputs)
        assert singular_values.shape == (len(truth), 4)
        np.testing.assert_allclose(points, truth, atol=1e-8, rtol=0)
