import numpy as np
from scipy.spatial.transform import Rotation

from vo.datatypes import Correspondences3D, Correspondences3D2D
from vo.evaluation.metrics import pair_record
from vo.motion.stereo.estimators.base import pnp_estimators, stereo_estimators
from vo.motion.stereo.estimators.pnp import PnP
from vo.motion.stereo.pose_uncertainty import KEYS, pose_uncertainty

R_TRUE = Rotation.from_rotvec([0.05, -0.1, 0.2]).as_matrix()
T_TRUE = np.array([0.3, -0.1, 0.5])


def points(n=150, seed=0):
    return np.random.default_rng(seed).uniform(-2, 2, (n, 3)) + [0, 0, 6]


def pnp_data(X, rng, tau=2e-3):
    Y = X @ R_TRUE.T + T_TRUE
    return Correspondences3D2D(X, Y[:, :2] / Y[:, 2:] + rng.normal(0, tau, (len(X), 2)), np.broadcast_to(np.eye(3) * 1e-4, (len(X), 3, 3)).copy(), tau)


def rotation_vector_error(R_hat):
    return Rotation.from_matrix(R_hat @ R_TRUE.T).as_rotvec()


def test_predicted_pnp_covariance_matches_monte_carlo():
    X = points()
    rng = np.random.default_rng(1)
    errors = []
    for _ in range(300):
        data = pnp_data(X, rng)
        data = Correspondences3D2D(X, data.x, None, data.tau)
        r = PnP().estimate(data)
        errors.append(np.r_[rotation_vector_error(r.R), r.t - T_TRUE])
    predicted = pose_uncertainty(R_TRUE, T_TRUE, data)
    empirical = np.cov(np.array(errors).T)
    rot_std = np.degrees(np.sqrt(np.trace(empirical[:3, :3])))
    trans_std = np.sqrt(np.trace(empirical[3:, 3:]))
    assert 0.8 < rot_std / predicted["rot_std_deg"] < 1.25
    assert 0.8 < trans_std / predicted["trans_std_m"] < 1.25
    assert 0.8 < predicted["chi2_dof"] < 1.25


def test_predicted_3d_covariance_matches_monte_carlo():
    P = points()
    rng = np.random.default_rng(2)
    sigma = 0.02
    cov = np.broadcast_to(np.eye(3) * sigma**2 / 2, (len(P), 3, 3)).copy()
    errors = []
    for _ in range(300):
        Q = P @ R_TRUE.T + T_TRUE
        data = Correspondences3D(P + rng.normal(0, sigma / np.sqrt(2), P.shape), Q + rng.normal(0, sigma / np.sqrt(2), Q.shape), cov, cov)
        r = stereo_estimators.create("arun").estimate(data)
        errors.append(np.r_[rotation_vector_error(r.R), r.t - T_TRUE])
    predicted = pose_uncertainty(R_TRUE, T_TRUE, data)
    empirical = np.cov(np.array(errors).T)
    assert 0.8 < np.degrees(np.sqrt(np.trace(empirical[:3, :3]))) / predicted["rot_std_deg"] < 1.25
    assert 0.8 < np.sqrt(np.trace(empirical[3:, 3:])) / predicted["trans_std_m"] < 1.25


def test_geometry_ratios_flag_flat_points():
    rng = np.random.default_rng(3)
    X = points()
    flat = X.copy()
    flat[:, 1] = rng.normal(0, 0.01, len(X))
    volume, plane = pose_uncertainty(R_TRUE, T_TRUE, pnp_data(X, rng)), pose_uncertainty(R_TRUE, T_TRUE, pnp_data(flat, rng))
    assert volume["geom_l3_l1"] > 0.5 and plane["geom_l3_l1"] < 0.01


def test_rotation_about_a_line_of_points_is_poorly_determined_in_3d():
    rng = np.random.default_rng(5)
    cov = np.broadcast_to(np.eye(3) * 4e-4, (150, 3, 3)).copy()

    def rotation_std(P):
        return pose_uncertainty(R_TRUE, T_TRUE, Correspondences3D(P, P @ R_TRUE.T + T_TRUE, cov, cov))

    line = np.c_[rng.normal(0, 0.02, 150), rng.normal(0, 0.02, 150), rng.uniform(-2, 2, 150) + 6]
    volume, thin = rotation_std(points()), rotation_std(line)
    assert thin["geom_l2_l1"] < 0.01 and thin["rot_std_max_deg"] > 10 * volume["rot_std_max_deg"] and thin["rot_aniso"] > 10 * volume["rot_aniso"]


def test_too_few_points_give_nan():
    out = pose_uncertainty(R_TRUE, T_TRUE, pnp_data(points(6), np.random.default_rng(0)))
    assert set(out) == set(KEYS) and all(np.isnan(v) for v in out.values())


def test_pair_record_carries_the_uncertainty_unless_it_is_a_fallback():
    rng = np.random.default_rng(4)
    data = pnp_data(points(), rng)
    result = pnp_estimators.create("pnp_weighted").estimate(data)
    gt = (R_TRUE, T_TRUE)
    record = pair_record("s", 0, 1, "pnp_weighted", data, result, 200, gt, 0.01)
    assert np.isfinite([record.rot_std_deg, record.trans_std_m, record.chi2_dof, record.geom_l3_l1, record.z_R, record.z_t]).all()
    assert record.z_R < 5 and record.z_t < 5
    fallback = pair_record("s", 0, 1, "pnp_weighted", data, result, 200, gt, 0.01, "previous")
    assert np.isnan([fallback.rot_std_deg, fallback.z_R, fallback.z_t]).all()
