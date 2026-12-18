import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from vo.datatypes import Correspondences3D
from vo.motion.stereo.estimators.base import stereo_estimators
from vo.motion.stereo.estimators.base import StereoEstimator
from vo.motion.stereo.estimators.ransac import RANSAC, mahalanobis_sq

R_TRUE = Rotation.from_rotvec([0.05, -0.1, 0.2]).as_matrix()
T_TRUE = np.array([0.3, -0.1, 0.5])


def make_data(n=200, outliers=60, tau=0.02, seed=0):
    rng = np.random.default_rng(seed)
    P = rng.uniform(-3, 3, (n, 3)) + [0, 0, 8]
    Q = P @ R_TRUE.T + T_TRUE + rng.normal(0, tau, P.shape)
    Q[:outliers] += rng.uniform(-2, 2, (outliers, 3))
    cov = np.broadcast_to(np.eye(3) * tau**2, (n, 3, 3)).copy()
    return Correspondences3D(P, Q, cov, cov)


def test_ransac_recovers_the_motion_with_outliers():
    data = make_data()
    for name in ("ransac", "ransac_weighted"):
        result = stereo_estimators.create(name, rng=np.random.default_rng(1)).estimate(data)
        np.testing.assert_allclose(result.R, R_TRUE, atol=1e-2)
        np.testing.assert_allclose(result.t, T_TRUE, atol=5e-2)
        assert not result.inliers[:60].any() or result.inliers[:60].sum() < 5
        assert result.inliers[60:].sum() > 120


def test_ransac_is_reproducible_with_the_same_seed():
    data = make_data()
    a, b = (stereo_estimators.create("ransac", rng=np.random.default_rng(3)).estimate(data) for _ in range(2))
    np.testing.assert_array_equal(a.inliers, b.inliers)


def test_ransac_needs_covariances():
    data = make_data()
    bare = Correspondences3D(data.P, data.Q)
    try:
        stereo_estimators.create("ransac", rng=np.random.default_rng(0)).estimate(bare)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_losing_refit_preserves_pose_and_its_support():
    """A very uncertain fourth match passes the gate but pulls the equal-weight fit away."""
    P = np.array([[0., 0., 2.], [1., 0., 2.], [0., 1., 2.], [1., 1., 2.]])
    Q = P.copy()
    Q[-1, 2] += 30.
    cov = np.array([np.eye(3) * v for v in [1e-4, 1e-4, 1e-4, 100.]])
    data = Correspondences3D(P, Q, cov, cov)

    # Seed 5 draws the three precise points first.
    result = stereo_estimators.create("ransac", rng=np.random.default_rng(5), threshold=20).estimate(data)
    mask = mahalanobis_sq(result.R, result.t, data) < 20
    np.testing.assert_array_equal(result.inliers, mask)
    assert mask.all()
    np.testing.assert_allclose(result.R, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(result.t, 0., atol=1e-12)
    assert result.diagnostics["refits"] == 0


@pytest.mark.parametrize("threshold", [2., 20., 150.])
@pytest.mark.parametrize("seed", [0, 1, 42])
def test_refit_improves_consensus_on_noisy_data(threshold, seed):
    data = make_data(n=100, outliers=20)

    def score(name):
        result = stereo_estimators.create(name, rng=np.random.default_rng(seed), threshold=threshold).estimate(data)
        distance = mahalanobis_sq(result.R, result.t, data)
        mask = distance < threshold
        np.testing.assert_array_equal(result.inliers, mask)
        return mask.sum(), -distance[mask].sum()

    raw = score("ransac_raw")
    assert score("ransac") > raw
    assert score("ransac_weighted") > raw


@pytest.mark.parametrize("name", ["ransac", "ransac_weighted"])
def test_accepted_refit_is_counted(name):
    data = make_data(n=100, outliers=20)
    result = stereo_estimators.create(name, rng=np.random.default_rng(0), threshold=20).estimate(data)
    raw = stereo_estimators.create("ransac_raw", rng=np.random.default_rng(0), threshold=20).estimate(data)
    assert result.diagnostics["refits"] >= 1
    assert raw.inliers.sum() <= result.inliers.sum()
    assert "refits" in raw.diagnostics and raw.diagnostics["refits"] == 0


@pytest.mark.parametrize("error", [ValueError, np.linalg.LinAlgError])
def test_failing_refit_keeps_the_ransac_hypothesis(error):
    class Failing(StereoEstimator):
        def estimate(self, data):
            raise error("singular")

    data = make_data(n=100, outliers=20)
    raw = stereo_estimators.create("ransac_raw", rng=np.random.default_rng(0), threshold=20).estimate(data)
    result = RANSAC(Failing(), np.random.default_rng(0), threshold=20).estimate(data)
    np.testing.assert_array_equal(result.inliers, raw.inliers)
    np.testing.assert_allclose(result.R, raw.R)
    np.testing.assert_allclose(result.t, raw.t)
    assert result.diagnostics["refits"] == 0
