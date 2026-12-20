"""Matplotlib figures."""

import matplotlib.pyplot as plt
import numpy as np

SURFACE, INK, INK_SECONDARY, GRID = "#ffffff", "#191919", "#666666", "#e8e8e8"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]  # categorical slots in fixed order
ESTIMATOR_SLOT = {"arun": 0, "weighted": 1, "ransac": 2, "ransac_weighted": 3, "ransac_pnp": 4, "ransac_pnp_weighted": 5}  # a color follows its estimator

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


def points_row(fig, row, rows, image_u, pixels_u, X, intensity, show_outside=True, color_by="depth", label="", cols=3):
    """One row of three panels (image colored by depth, top view, 3D) of the triangulated points of a frame, in the last three of cols columns."""
    first = cols * row + cols - 3
    ax = fig.add_subplot(rows, cols, first + 1)
    show_image(ax, image_u, show_outside)
    ax.set_title(f"{label}left undistorted, colored by depth")
    if len(X) == 0:
        ax.text(0.5, 0.5, "no triangulated points", transform=ax.transAxes, ha="center", va="center", color="red", fontsize=14)
        return
    depth = ax.scatter(*pixels_u.T, **point_colors(X, intensity, "depth"))
    fig.colorbar(depth, ax=ax, label="depth, m", shrink=0.6)

    style = point_colors(X, intensity, color_by)
    background = "#3b4a6b" if color_by == "image" else "white"
    top = fig.add_subplot(rows, cols, first + 2, facecolor=background)
    top.scatter(X[:, 0], X[:, 2], **style)
    top.plot(0, 0, "r^", ms=10)
    xlim, zlim, uplim = cube_limits(X)
    top.set(title=f"top view, color: {color_by}", xlabel="x, m (right)", ylabel="z, m (forward)",
            xlim=xlim, ylim=zlim, aspect="equal")
    top.grid(alpha=0.3)

    ax3 = fig.add_subplot(rows, cols, first + 3, projection="3d", facecolor=background)
    ax3.scatter(X[:, 0], X[:, 2], -X[:, 1], **style)
    ax3.scatter(0, 0, 0, c="red", marker="^", s=60)
    ax3.set(title="3D", xlabel="x, m", ylabel="z, m", zlabel="up, m", xlim=xlim, ylim=zlim, zlim=uplim)
    ax3.set_box_aspect((1, 1, 1))
    ax3.view_init(elev=20, azim=-60)


def plot_points(image_u, pixels_u, X, intensity, show_outside=True, color_by="depth", title=None):
    """Triangulated points on the undistorted left image, from the top and in 3D; returns the figure."""
    fig = plt.figure(figsize=(17, 5.5), layout="constrained")
    points_row(fig, 0, 1, image_u, pixels_u, X, intensity, show_outside, color_by)
    if title:
        fig.suptitle(title)
    return fig


FRAME_I, FRAME_J = "#e03c31", "#257de0"


def plot_fit(X_i, X_j, gt, labels, title=None, keep_fraction=0.99):
    """Both clouds in the frame of the first camera, the second moved by the ground truth (gt = (R, t), X_j = R X_i + t): top view and 3D.
    The axes fit the nearest keep_fraction of the points (and both cameras); farther points fall outside the axes."""
    R, t = gt
    moved, center_j = (X_j - t) @ R, -(t @ R)
    fig = plt.figure(figsize=(12, 5.5), layout="constrained")
    top, ax3 = fig.add_subplot(1, 2, 1), fig.add_subplot(1, 2, 2, projection="3d")
    if len(X_i) == 0 or len(X_j) == 0:
        top.text(0.5, 0.5, "no points to overlay", transform=top.transAxes, ha="center", va="center", color="red", fontsize=14)
        return fig
    both = np.vstack([X_i, moved])
    distance = np.linalg.norm(both, axis=1)
    keep = distance <= np.quantile(distance, keep_fraction)
    xlim, zlim, uplim = cube_limits(np.vstack([both[keep], center_j]), min_side=2.0)
    inside = lambda P: ((P[:, 0] >= xlim[0]) & (P[:, 0] <= xlim[1]) & (P[:, 2] >= zlim[0]) & (P[:, 2] <= zlim[1]) & (-P[:, 1] >= uplim[0]) & (-P[:, 1] <= uplim[1]))
    A, B = X_i[inside(X_i)], moved[inside(moved)]
    top.scatter(A[:, 0], A[:, 2], s=6, c=FRAME_I, alpha=0.6, label=labels[0])
    top.scatter(B[:, 0], B[:, 2], s=6, c=FRAME_J, alpha=0.6, label=labels[1] + " moved by ground truth")
    top.plot(0, 0, "^", color=FRAME_I, ms=11, mec="black")
    top.plot(center_j[0], center_j[2], "^", color=FRAME_J, ms=11, mec="black")
    top.set(title="top view", xlabel="x, m (right)", ylabel="z, m (forward)", xlim=xlim, ylim=zlim, aspect="equal")
    top.grid(alpha=0.3)
    top.legend(loc="upper right", fontsize=8)
    ax3.scatter(A[:, 0], A[:, 2], -A[:, 1], s=4, c=FRAME_I, alpha=0.6)
    ax3.scatter(B[:, 0], B[:, 2], -B[:, 1], s=4, c=FRAME_J, alpha=0.6)
    ax3.scatter(0, 0, 0, c=FRAME_I, marker="^", s=60, edgecolors="black")
    ax3.scatter(center_j[0], center_j[2], -center_j[1], c=FRAME_J, marker="^", s=60, edgecolors="black")
    ax3.set(title="3D", xlabel="x, m", ylabel="z, m", zlabel="up, m", xlim=xlim, ylim=zlim, zlim=uplim)
    ax3.set_box_aspect((1, 1, 1))
    ax3.view_init(elev=20, azim=-60)
    if title:
        fig.suptitle(title)
    return fig


def plot_pair_points(frames, labels, title=None, show_outside=True, color_by="depth", plain_image=False):
    """frames: dicts with image_u, pixels_u, X, intensity of valid points; one row of panels per frame (frame i on top, frame j below).
    With plain_image the first column is the image without keypoints."""
    cols = 4 if plain_image else 3
    fig = plt.figure(figsize=(17 * cols / 3, 5.5 * len(frames)), layout="constrained")
    for row, (frame, label) in enumerate(zip(frames, labels)):
        if plain_image:
            ax = fig.add_subplot(len(frames), cols, cols * row + 1)
            show_image(ax, frame["image_u"])
            ax.set_title(f"{label}: left undistorted, no keypoints")
        points_row(fig, row, len(frames), frame["image_u"], frame["pixels_u"], frame["X"], frame["intensity"], show_outside, color_by, f"{label}: ", cols)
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


def grid_cell(name):
    """(row, family) of an estimator: row 0 plain, row 1 weighted; a weighted estimator shares the family of its plain one."""
    if not name.endswith("weighted"):
        return 0, name
    return 1, "arun" if name == "weighted" else name.removesuffix("_weighted")


def plot_trajectories(title, series, art=False, show_gt=True):
    """Top view (x, y) of the ground truth (dark) and the estimated camera path, one panel per estimator, each filling its panel.

    One column per family (arun, ransac, ransac_pnp, ...): the plain estimator on top, the weighted one below it.

    art=True: square panels with only the paths, no text, grid, ticks, markers or legend; show_gt=False leaves the ground truth out.
    """
    families = list(dict.fromkeys(grid_cell(name)[1] for name in series))
    cols = len(families)
    rows = 1 + any(grid_cell(name)[0] for name in series)
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 6 * rows) if art else (6.8 * cols, 5.8 * rows), layout="constrained", squeeze=False)
    used = set()
    for name, s in series.items():
        row, family = grid_cell(name)
        ax = axes[row, families.index(family)]
        used.add(id(ax))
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
    for ax in axes.flat:
        if id(ax) not in used:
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


def plot_motion_over_time(title, series):
    """Rotation angle, translation length and the angle between the translations of consecutive pairs of every estimator against time, ground truth in black."""
    panels = [("rot_angle", "rotation angle, deg"), ("t_norm", "translation length |t|, m"), ("t_turn", "angle between t of consecutive pairs, deg")]
    fig, axes = plt.subplots(len(panels), 1, figsize=(14, 9), layout="constrained", sharex=True)
    for ax, (key, label) in zip(axes, panels):
        style_axes(ax, None, "time, s" if key == panels[-1][0] else None, label)
        reference = next(iter(series.values()))
        ax.plot(reference["pair_time"], reference[key + "_gt"], color=INK, lw=2, label="ground truth", zorder=1)
        for name, s in series.items():
            ax.plot(s["pair_time"], s[key], color=estimator_color(name), lw=1.0, alpha=0.85, label=name)
    axes[-1].set_ylim(0, 180)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=len(labels), frameon=False, labelcolor=INK)
    fig.suptitle(title, color=INK, fontsize=11, y=1.04)
    return fig
