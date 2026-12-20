"""Random sample of the pairs an estimator failed on, drawn as two rows of depth plots (frame i, frame j)."""

import numpy as np

from vo.evaluation.plots import plot_fit, plot_pair_points, save_figure


def frame_points(frame) -> dict:
    """The triangulated keypoints of a StereoFrame."""
    valid = np.isfinite(frame.X[:, 0])
    return dict(image_u=frame.image_u, pixels_u=frame.pixels_u[valid], X=frame.X[valid], intensity=frame.intensity[valid])


class FailureSampler:
    """Keeps n random failures per estimator (reservoir sampling, so every failure has the same chance whatever the run length)."""

    def __init__(self, n: int, seed: int):
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.seen: dict[str, int] = {}
        self.kept: dict[str, list] = {}

    def add(self, estimator, sequence, i, j, previous, current, reason, n_matches, n_points, gt=None):
        if self.n <= 0:
            return
        self.seen[estimator] = seen = self.seen.get(estimator, 0) + 1
        kept = self.kept.setdefault(estimator, [])
        item = (sequence, i, j, previous, current, str(reason), n_matches, n_points, gt)
        if len(kept) < self.n:
            kept.append(item)
        elif (k := self.rng.integers(seen)) < self.n:
            kept[k] = item

    def save(self, out_dir) -> int:
        """<out_dir>/<estimator>/<sequence>_pair_<i>_<j>.png (and _fit.png with the ground-truth fit) for every kept failure; returns how many were written."""
        count = 0
        for estimator, items in self.kept.items():
            folder = out_dir / estimator
            folder.mkdir(parents=True, exist_ok=True)
            for sequence, i, j, previous, current, reason, n_matches, n_points, gt in items:
                title = (f"{sequence}, {estimator}: pair {i}->{j} failed ({self.seen[estimator]} failures of this estimator in the run)\n{reason}\n"
                         f"{n_matches} matches between the frames, {n_points} with depth in the first frame")
                figure = plot_pair_points([frame_points(previous), frame_points(current)], [f"frame {i}", f"frame {j}"], title=title, plain_image=True)
                save_figure(figure, folder / f"{sequence}_pair_{i:05d}_{j:05d}.png")
                if gt is not None:
                    fit = plot_fit(frame_points(previous)["X"], frame_points(current)["X"], gt, [f"frame {i}", f"frame {j}"], title=f"{sequence}, pair {i}->{j}: ground-truth fit")
                    save_figure(fit, folder / f"{sequence}_pair_{i:05d}_{j:05d}_fit.png")
                count += 1
        return count
