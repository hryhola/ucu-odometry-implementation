"""Matplotlib figures."""

import math

import matplotlib.pyplot as plt
import numpy as np

SURFACE, INK, INK_SECONDARY, GRID = "#ffffff", "#191919", "#666666", "#e8e8e8"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]  # categorical slots in fixed order
ESTIMATOR_SLOT = {"arun": 0, "weighted": 1, "ransac": 2, "ransac_weighted": 3}  # a color follows its estimator

MARGIN = (450, 300)  # empty space (x, y) around a frame when points outside it are shown


def show_image(ax, image, show_outside=False):
    """Draw the image; with show_outside leave a margin around it and outline the frame."""
    h, w = image.shape[:2]
    mx, my = MARGIN if show_outside else (0, 0)
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    if show_outside:
        ax.add_patch(plt.Rectangle((0, 0), w, h, fill=False, ls="--", ec="red"))
    ax.set(xlim=(-mx, w + mx), ylim=(h + my, -my))
    ax.axis("off")


def point_colors(X, intensity, color_by):
    """Scatter arguments: color_by="depth" (distance) or "image" (gray level of the keypoint in the image)."""
    if color_by == "depth":
        return dict(c=X[:, 2], cmap="viridis", norm="log", s=5)
    if color_by == "image":
        return dict(c=intensity, cmap="gray", vmin=0, vmax=255, s=5)
    raise ValueError(f"color_by must be 'depth' or 'image', not {color_by!r}")


def cube_limits(X, min_side=10.0):
    """Equal limits for the plot axes (x, z, up): a cube with the camera and all points, at least min_side meters."""
    pts = np.vstack((np.c_[X[:, 0], X[:, 2], -X[:, 1]], np.zeros(3)))
    low, high = pts.min(axis=0), pts.max(axis=0)
    half = max((high - low).max(), min_side) / 2
    center = (low + high) / 2
    return [(c - half, c + half) for c in center]


def plot_points(image_u, pixels_u, X, intensity, show_outside=True, color_by="depth", title=None):
    """Triangulated points on the undistorted left image, from the top and in 3D; returns the figure."""
    fig = plt.figure(figsize=(17, 5.5), layout="constrained")
    ax = fig.add_subplot(1, 3, 1)
    show_image(ax, image_u, show_outside)
    depth = ax.scatter(*pixels_u.T, **point_colors(X, intensity, "depth"))
    ax.set_title("left undistorted, colored by depth")
    fig.colorbar(depth, ax=ax, label="depth, m", shrink=0.6)

    style = point_colors(X, intensity, color_by)
    background = "#3b4a6b" if color_by == "image" else "white"
    top = fig.add_subplot(1, 3, 2, facecolor=background)
    top.scatter(X[:, 0], X[:, 2], **style)
    top.plot(0, 0, "r^", ms=10)
    xlim, zlim, uplim = cube_limits(X)
    top.set(title=f"top view, color: {color_by}", xlabel="x, m (right)", ylabel="z, m (forward)",
            xlim=xlim, ylim=zlim, aspect="equal")
    top.grid(alpha=0.3)

    ax3 = fig.add_subplot(1, 3, 3, projection="3d", facecolor=background)
    ax3.scatter(X[:, 0], X[:, 2], -X[:, 1], **style)
    ax3.scatter(0, 0, 0, c="red", marker="^", s=60)
    ax3.set(title="3D", xlabel="x, m", ylabel="z, m", zlabel="up, m", xlim=xlim, ylim=zlim, zlim=uplim)
    ax3.set_box_aspect((1, 1, 1))
    ax3.view_init(elev=20, azim=-60)
    if title:
        fig.suptitle(title)
    return fig


def save_figure(fig, path, dpi=110):
    """Save the figure and release it."""
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


# TODO: plot_trajectory(est, gt)
# TODO: figures are saved to data/results/<run-id>/figs, metrics tables to data/results/<run-id>/metrics (run-id = UTC timestamp like 20261122T141600Z)
# TODO: plot_error_distributions(results_by_estimator)
# TODO: plot_error_vs_parameter(synthetic_results): noise, depth, baseline, outlier ratio
# TODO: plot_predicted_vs_measured(sensitivity_results): rotation covariance, volume / plane / line geometry
# TODO: plot_error_vs_margin(records): error against s2 + d*s3


def estimator_color(name):
    """Fixed color of an estimator; unknown names take the next free slot."""
    ESTIMATOR_SLOT.setdefault(name, len(ESTIMATOR_SLOT))
    return SERIES[ESTIMATOR_SLOT[name] % len(SERIES)]


def style_axes(ax, title=None, xlabel=None, ylabel=None):
    """Recessive hairline grid, no top and right spine, text in the ink colors."""
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID, lw=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9)
    if title:
        ax.set_title(title, color=INK, fontsize=10)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK_SECONDARY, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK_SECONDARY, fontsize=9)


def end_marker(ax, x, y, color):
    """Filled end dot (8 px) with a 2 px ring in the surface color."""
    ax.plot(x, y, "o", ms=8, mfc=color, mec=SURFACE, mew=2, zorder=5)


def plot_trajectories(title, series, art=False, show_gt=True):
    """Top view (x, y) of the ground truth (dark) and the estimated camera path, one panel per estimator, each filling its panel.

    art=True: square panels with only the paths, no text, grid, ticks, markers or legend; show_gt=False leaves the ground truth out.
    """
    cols = math.ceil(math.sqrt(len(series)))
    rows = math.ceil(len(series) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 6 * rows) if art else (6.8 * cols, 5.8 * rows), layout="constrained", squeeze=False)
    for ax, (name, s) in zip(axes.flat, series.items()):
        color = estimator_color(name)
        if not art:
            style_axes(ax, name, "x, m", "y, m")
        if show_gt:
            ax.plot(*s["gt"][:, :2].T, color=INK, lw=2.5 if art else 2)
        ax.plot(*s["pred"][:, :2].T, color=color, lw=2.5 if art else 2)
        if not art:
            if show_gt:
                ax.plot(*s["gt"][0, :2], "s", ms=8, mfc=INK, mec=SURFACE, mew=2, zorder=5)
            end_marker(ax, *s["pred"][-1, :2], color)
        ax.set_aspect("equal", adjustable="datalim")
        ax.margins(0.05)
        if art:
            ax.set_box_aspect(1)
            ax.axis("off")
    for ax in axes.flat[len(series):]:
        ax.axis("off")
    if not art:
        handles = [plt.Line2D([], [], color=INK, lw=2, label="ground truth (square: start)")] if show_gt else []
        handles += [plt.Line2D([], [], color=estimator_color(n), lw=2, label=f"{n} (dot: end)") for n in series]
        fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, labelcolor=INK)
        fig.suptitle(f"{title}; every panel has its own scale", color=INK, fontsize=11)
    return fig


def plot_errors_over_time(title, series):
    """Rotation error, translation error and the angle between the estimated and true translation of every pair against time."""
    panels = [("e_R", "rotation error e_R, deg", True), ("e_t", "translation error e_t, m", True),
              ("e_t_angle", "angle between estimated and true t, deg", False)]
    fig, axes = plt.subplots(len(panels), 1, figsize=(14, 9), layout="constrained", sharex=True)
    for ax, (key, label, log_scale) in zip(axes, panels):
        style_axes(ax, None, "time, s" if key == panels[-1][0] else None, label)
        for name, s in series.items():
            y = np.maximum(s[key], 1e-3) if log_scale else s[key]
            ax.plot(s["pair_time"], y, color=estimator_color(name), lw=1.2, label=name)
        if log_scale:
            ax.set_yscale("log")
    axes[-1].set_ylim(0, 180)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=len(labels), frameon=False, labelcolor=INK)
    fig.suptitle(title, color=INK, fontsize=11, y=1.04)
    return fig
