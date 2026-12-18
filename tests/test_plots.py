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
