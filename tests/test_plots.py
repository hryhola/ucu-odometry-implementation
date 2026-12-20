import matplotlib

matplotlib.use("Agg")

import numpy as np

from vo.evaluation.plots import plot_trajectories


def make_series():
    t = np.linspace(0, 2 * np.pi, 50)
    path = np.c_[np.cos(t), np.sin(t), np.zeros_like(t)]
    return {"arun": dict(pred=path * 1.1, gt=path), "weighted": dict(pred=path * 0.9, gt=path)}


def test_art_without_ground_truth_has_only_the_paths():
    fig = plot_trajectories("x", make_series(), art=True, show_gt=False)
    axes = [a for a in fig.axes if a.lines]
    assert len(axes) == 2
    for ax in axes:
        assert not ax.axison and len(ax.lines) == 1 and not ax.get_title() and ax.get_box_aspect() == 1
    assert not fig.legends and not fig._suptitle and not fig.texts


def test_art_with_ground_truth_adds_one_line_per_panel():
    fig = plot_trajectories("x", make_series(), art=True, show_gt=True)
    assert all(len(ax.lines) == 2 for ax in fig.axes if ax.lines)


def test_regular_figure_keeps_grid_and_legend():
    fig = plot_trajectories("x", make_series())
    assert fig.legends and fig.axes[0].axison


def fake_frame(n_points):
    from types import SimpleNamespace

    rng = np.random.default_rng(0)
    X = np.c_[rng.uniform(-2, 2, (n_points, 2)), rng.uniform(1, 8, n_points)]
    X[:3] = np.nan if n_points else X[:3]
    return SimpleNamespace(image_u=np.zeros((480, 640), np.uint8), X=X, pixels_u=rng.uniform(0, 400, (n_points, 2)), intensity=np.zeros(n_points))


def test_failure_sampler_keeps_n_per_estimator_and_draws_two_rows(tmp_path):
    from vo.evaluation.failures import FailureSampler

    sampler = FailureSampler(2, seed=1)
    for i in range(10):
        sampler.add("ransac_pnp", "seq", i, i + 2, fake_frame(20), fake_frame(0 if i == 0 else 20), "no consensus", 50, 17)
    sampler.add("arun", "seq", 4, 6, fake_frame(20), fake_frame(20), "too few points", 5, 1)
    assert len(sampler.kept["ransac_pnp"]) == 2 and sampler.seen["ransac_pnp"] == 10 and len(sampler.kept["arun"]) == 1
    assert sampler.save(tmp_path / "failures") == 3
    assert len(list((tmp_path / "failures" / "ransac_pnp").glob("*.png"))) == 2
    assert len(list((tmp_path / "failures" / "arun").glob("*.png"))) == 1


def test_failure_sampler_off_keeps_nothing(tmp_path):
    from vo.evaluation.failures import FailureSampler

    sampler = FailureSampler(0, seed=1)
    sampler.add("arun", "seq", 0, 2, fake_frame(5), fake_frame(5), "x", 1, 1)
    assert sampler.save(tmp_path / "failures") == 0 and not (tmp_path / "failures").exists()



def test_fit_plot_overlays_the_clouds_moved_by_the_ground_truth():
    from scipy.spatial.transform import Rotation

    from vo.evaluation.plots import plot_fit

    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, (200, 3)) + [0, 0, 6]
    R, t = Rotation.from_rotvec([0.0, 0.1, 0.0]).as_matrix(), np.array([0.3, 0.0, -0.5])
    fig = plot_fit(X, X @ R.T + t, (R, t), ["i", "j"], keep_fraction=1.0)
    assert len(fig.axes) == 2
    red, blue = fig.axes[0].collections
    np.testing.assert_allclose(red.get_offsets(), np.c_[X[:, 0], X[:, 2]], atol=1e-9)
    np.testing.assert_allclose(blue.get_offsets(), np.c_[X[:, 0], X[:, 2]], atol=1e-9)


def test_fit_plot_scale_ignores_far_outliers():
    from vo.evaluation.plots import plot_fit

    rng = np.random.default_rng(1)
    X = rng.uniform(-2, 2, (1000, 3)) + [0, 0, 6]
    X[:3] = [0, 0, 500]
    fig = plot_fit(X, X, (np.eye(3), np.zeros(3)), ["i", "j"])
    assert max(fig.axes[0].get_ylim()) < 50


def test_pair_plot_can_start_with_a_plain_image_column():
    from vo.evaluation.plots import plot_pair_points

    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, (50, 3)) + [0, 0, 6]
    frame = dict(image_u=np.zeros((480, 640), np.uint8), pixels_u=rng.uniform(0, 400, (50, 2)), X=X, intensity=np.zeros(50))
    plain = plot_pair_points([frame, frame], ["i", "j"], plain_image=True)
    assert len(plain.axes) == 2 * 5  # plain image, image + colorbar, top, 3D per row
    assert len(plot_pair_points([frame, frame], ["i", "j"]).axes) == 2 * 4
