
import numpy as np

from vo.data.synthetic import generate_iso3d, project_normalized, project_stereo_normalized, generate_four_views, normalized_to_pixels, generate_stereo_matches, add_outliers, generate_scene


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
        clean, outlier_ratio=0.2,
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

