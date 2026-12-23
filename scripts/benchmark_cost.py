"""Measure how equal-weight 3D alignment scales with the number of matched pairs."""

import tracemalloc
from pathlib import Path
from timeit import repeat

import numpy as np
from matplotlib.figure import Figure
from scipy.spatial.transform import Rotation

from vo.config import DEFAULT_SEED
from vo.data.synthetic import generate_iso3d
from vo.evaluation.metrics import save_rows
from vo.motion.stereo.align import align


def scipy_fit(P, Q):
    """Include centering and translation so both fits solve the same problem."""
    p, q = P.mean(axis=0), Q.mean(axis=0)
    R = Rotation.align_vectors(Q - q, P - p)[0].as_matrix()
    return R, q - R @ p


def measure(fit, scene):
    P, Q = scene.P, scene.Q
    R, t = fit(P, Q)[:2]  # warm up and check the known motion before timing
    np.testing.assert_allclose(R, scene.R_true, atol=1e-10)
    np.testing.assert_allclose(t, scene.t_true, atol=1e-10)
    seconds = repeat(lambda: fit(P, Q), number=1, repeat=31)
    low, median, high = np.percentile(seconds, [25, 50, 75]) * 1e6

    # Trace a separate call so the profiler stays out of the timings.
    tracemalloc.start()
    try:
        fit(P, Q)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return dict(p25_us=low, median_us=median, p75_us=high, peak_bytes=peak)


def plot(rows, path):
    def column(key):
        return np.array([row[key] for row in rows])

    fig = Figure(figsize=(8, 3.4), layout="constrained")
    runtime, memory = fig.subplots(1, 2)
    n = column("points")
    for method, label, color, marker in (("arun", "Arun", "#145575", "o"), ("scipy", "SciPy", "#b04a19", "s")):
        runtime.plot(n, column(method + "_median_us"), marker=marker, color=color, label=label)
        runtime.fill_between(n, column(method + "_p25_us"), column(method + "_p75_us"), color=color, alpha=0.2)
        memory.plot(n, column(method + "_peak_bytes") / 1024, marker=marker, color=color, label=label)

    flops = column("arun_flops_through_H")
    scale = column("arun_median_us")[-1] / flops[-1]
    runtime.plot(n, flops * scale, "--", color="#525b61", label="Scaled FLOPs")
    memory.plot(n, column("arun_work_bytes") / 1024, "--", color="#525b61", label="Arun array estimate")
    runtime.set_ylabel("Median fit time (µs)")
    memory.set_ylabel("Peak extra memory (KiB)")
    for ax in (runtime, memory):
        ax.set(xscale="log", yscale="log", xlabel="Matched 3D pairs (N)")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
    fig.savefig(path, dpi=200)


def main():
    rng = np.random.default_rng(DEFAULT_SEED)
    rows = []
    for n in (10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000):
        scene = generate_iso3d(n, noise=0, rng=rng)
        # Six centroid and nine H dot products, plus centering and row weighting.
        flops = 15 * (2 * n - 1) + 6 * n + 3 * n
        # w, P0, Q0 and the temporary weighted P0 coexist when forming H.
        work_bytes = (n + 3 * n + 3 * n + 3 * n) * scene.P.itemsize
        row = dict(points=n, arun_flops_through_H=flops, arun_work_bytes=work_bytes,
                   input_bytes=scene.P.nbytes + scene.Q.nbytes)
        for method, fit in (("arun", align), ("scipy", scipy_fit)):
            for metric, value in measure(fit, scene).items():
                row[f"{method}_{metric}"] = value
        rows.append(row)

    out = Path("data/results/cost")
    out.mkdir(parents=True, exist_ok=True)
    save_rows(rows, out / "alignment.csv")
    plot(rows, out / "alignment.png")
    print(out / "alignment.csv", out / "alignment.png", sep="\n")


if __name__ == "__main__":
    main()
