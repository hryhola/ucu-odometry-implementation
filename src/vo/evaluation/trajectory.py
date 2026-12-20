"""Chain relative poses into a trajectory and the per-sequence figures built from the records."""

import logging

import numpy as np

from vo.evaluation.metrics import translation_angle
from vo.evaluation.plots import plot_errors_over_time, plot_motion_over_time, plot_trajectories, save_figure

log = logging.getLogger("vo")


def chain(pairs, start_pose):
    """pairs: (i, j, R, t) sorted by i with X_j = R X_i + t; camera poses T_wj = T_wi inv(T). Stops at the first gap."""
    poses, frames = [np.asarray(start_pose, dtype=float)], [pairs[0][0]]
    for i, j, R, t in pairs:
        if i != frames[-1]:
            log.warning("trajectory stops at frame %d: the next pair starts at frame %d", frames[-1], i)
            break
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, t
        poses.append(poses[-1] @ np.linalg.inv(T))
        frames.append(j)
    return np.array(frames), np.array(poses)


def row_motion(row):
    """R (3,3) and t (3,) of a flat record row."""
    return np.array([[row[f"R{a}{b}"] for b in range(3)] for a in range(3)]), np.array([row[f"t{axis}"] for axis in "xyz"])


def sequence_series(seq, rows) -> dict[str, dict]:
    """Per estimator: the chained trajectory, the ground-truth positions of the same frames and the errors of every pair over time."""
    series = {}
    for estimator in dict.fromkeys(r["estimator"] for r in rows):
        mine = sorted((r for r in rows if r["estimator"] == estimator), key=lambda r: r["i"])
        pairs = [(int(r["i"]), int(r["j"]), *row_motion(r)) for r in mine]
        frames, poses = chain(pairs, seq.camera_pose(pairs[0][0]))
        used = mine[: len(frames) - 1]
        angle, t_true = [], []
        for r in used:
            R_gt, t_gt = seq.camera_motion(seq.gt(int(r["i"])), seq.gt(int(r["j"])))
            angle.append(translation_angle(row_motion(r)[1], t_gt))
            t_true.append(t_gt)
        t_est = [row_motion(r)[1] for r in used]
        turn = lambda ts: np.array([np.nan] + [translation_angle(a, b) for a, b in zip(ts[:-1], ts[1:])])
        series[estimator] = dict(
            pred=poses[:, :3, 3], gt=np.array([seq.camera_pose(f)[:3, 3] for f in frames]),
            pair_time=seq.times[[int(r["j"]) for r in used]] - seq.times[0],
            e_R=np.array([r["e_R"] for r in used]), e_t=np.array([r["e_t"] for r in used]), e_t_angle=np.array(angle),
            rot_angle=np.array([r["angle"] for r in used]), rot_angle_gt=np.array([r["angle_gt"] for r in used]),
            t_norm=np.array([r["t_norm"] for r in used]), t_norm_gt=np.array([r["t_norm_gt"] for r in used]),
            t_turn=turn(t_est), t_turn_gt=turn(t_true),
        )
    return series


def save_sequence_figures(seq, rows, out_dir):
    """trajectories.png, errors_over_time.png and motion_over_time.png of one sequence."""
    if not rows:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    series = sequence_series(seq, rows)
    step = int(rows[0]["j"] - rows[0]["i"])
    save_figure(plot_trajectories(f"{seq.name}: trajectory, ground truth vs estimate (pairs {step} frames apart, chained)", series), out_dir / "trajectories.png")
    save_figure(plot_errors_over_time(f"{seq.name}: error of every pair over time", series), out_dir / "errors_over_time.png")
    save_figure(plot_motion_over_time(f"{seq.name}: motion of every pair over time, estimate vs ground truth", series), out_dir / "motion_over_time.png")


def save_art(seq, rows, out_dir, gt=False):
    """art.png (art_gt.png with the ground truth): the estimated paths only, no grid, numbers or legend."""
    if not rows:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    figure = plot_trajectories(seq.name, sequence_series(seq, rows), art=True, show_gt=gt)
    save_figure(figure, out_dir / ("art_gt.png" if gt else "art.png"), dpi=200)
