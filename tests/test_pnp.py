import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from vo.datatypes import Correspondences3D2D
from vo.motion.stereo.estimators.base import pnp_estimators
from vo.motion.stereo.estimators.pnp import PnP

R_TRUE = Rotation.from_rotvec([0.05, -0.1, 0.2]).as_matrix()
T_TRUE = np.array([0.3, -0.1, 0.5])
TAU = 1e-3


def make_data(n=200, outliers=0, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-3, 3, (n, 3)) + [0, 0, 8]
    Y = X @ R_TRUE.T + T_TRUE
    x = Y[:, :2] / Y[:, 2:] + rng.normal(0, TAU, (n, 2))
    x[:outliers] += rng.uniform(-0.2, 0.2, (outliers, 2))
    cov = np.broadcast_to(np.eye(3) * 1e-4, (n, 3, 3)).copy()
    return Correspondences3D2D(X, x, cov, TAU)


def create(name):
    return pnp_estimators.create(name, rng=np.random.default_rng(1)) if "ransac" in name else pnp_estimators.create(name)


def test_weighted_pnp_recovers_the_motion():
    result = create("pnp_weighted").estimate(make_data())
    np.testing.assert_allclose(result.R, R_TRUE, atol=2e-3)
    np.testing.assert_allclose(result.t, T_TRUE, atol=2e-2)


@pytest.mark.parametrize("name", ["ransac_pnp", "ransac_pnp_weighted"])
def test_ransac_pnp_recovers_the_motion_with_outliers(name):
    result = create(name).estimate(make_data(outliers=60))
    np.testing.assert_allclose(result.R, R_TRUE, atol=1e-2)
    np.testing.assert_allclose(result.t, T_TRUE, atol=5e-2)
    assert result.inliers[:60].sum() < 5
    assert result.inliers[60:].sum() > 120


def test_ransac_pnp_is_reproducible_with_the_same_seed():
    data = make_data(outliers=60)
    a, b = (create("ransac_pnp").estimate(data) for _ in range(2))
    np.testing.assert_array_equal(a.inliers, b.inliers)


def test_weighted_pnp_needs_covariances():
    data = make_data()
    with pytest.raises(ValueError):
        create("pnp_weighted").estimate(Correspondences3D2D(data.X, data.x, None, TAU))


def test_weighting_helps_when_a_far_point_is_noisy():
    data = make_data(n=60)
    cov = data.cov_X.copy()
    cov[:5] *= 1e4
    x = data.x.copy()
    x[:5] += np.random.default_rng(2).normal(0, 0.05, (5, 2))
    noisy = Correspondences3D2D(data.X, x, cov, TAU)
    plain, weighted = PnP().estimate(noisy), create("pnp_weighted").estimate(noisy)
    assert np.linalg.norm(weighted.t - T_TRUE) < np.linalg.norm(plain.t - T_TRUE)


def test_pnp_pair_record_and_summary_have_nan_for_the_svd_columns():
    from vo.evaluation.metrics import pair_record, record_row, summarize

    data = make_data(outliers=30)
    result = create("ransac_pnp").estimate(data)
    record = pair_record("seq", 0, 1, "ransac_pnp", data, result, 250, (R_TRUE, T_TRUE), 0.01)
    assert record.e_R < 1 and record.e_t < 0.1
    assert record.n_triangulated == 200 and 150 < record.n_inliers < 200
    assert np.isnan(record.margin) and np.isnan(record.d)
    row = record_row(record)
    assert np.isnan(row["s1"])
    assert summarize([row], [])[0]["e_R_median"] == record.e_R


def test_pipeline_builds_3d_2d_correspondences_without_depth_in_the_second_frame():
    from vo.datatypes import StereoFrame
    from vo.motion.stereo.pipeline import StereoPipeline

    K = np.array([[400.0, 0, 320], [0, 410.0, 240], [0, 0, 1]])
    X = np.array([[0, 0, 5.0], [1, 1, 4.0], [np.nan] * 3])
    cov = np.broadcast_to(np.eye(3), (3, 3, 3))
    a = StereoFrame("s", 0, None, X, cov, None, np.zeros((3, 2)), None, None, {})
    b = StereoFrame("s", 1, None, np.full((3, 3), np.nan), cov, None, np.array([[320.0, 240], [720, 650], [0, 0]]), None, None, {})
    data, n = StereoPipeline(None, None, pixel_sigma=2.0).correspondences_2d(a, b, K, np.array([[0, 0], [1, 1], [2, 2]]))
    assert n == 3 and len(data.X) == 2
    np.testing.assert_allclose(data.x, [[0, 0], [1, 1]])
    assert data.tau == 2.0 / 400.0
