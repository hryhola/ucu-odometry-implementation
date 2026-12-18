import numpy as np
from scipy.spatial.transform import Rotation

from vo.datatypes import Correspondences3D
from vo.motion.stereo.estimators.base import stereo_estimators
import vo.motion.stereo.estimators  # noqa: F401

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
