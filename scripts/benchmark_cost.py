"""Measure rigid alignment, including the full equal-weight and weighted estimators."""

import argparse
import tracemalloc
from functools import partial
from timeit import repeat

import numpy as np
from matplotlib.figure import Figure
from scipy.optimize import nnls

from vo.config import DEFAULT_SEED
from vo.data.synthetic import generate_iso3d
from vo.datatypes import Correspondences3D, EstimationResult
from vo.evaluation.benchmark import start_run
from vo.evaluation.metrics import load_rows, save_rows
from vo.evaluation.synthetic import scipy_fit
from vo.motion.stereo.align import align
from vo.motion.stereo.estimators.arun import Arun
from vo.motion.stereo.estimators.weighted import WeightedArun
from vo.motion.stereo.uncertainty import point_covariance

SIZES = (3, 10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000)
REPEATS = 31


def measure(fit, scene):
    """Check the warm-up result, then measure time and peak allocations independently."""
    result = fit()
    R, t = (result.R, result.t) if isinstance(result, EstimationResult) else result[:2]
    np.testing.assert_allclose(R, scene.R_true, atol=1e-10, rtol=0)
    np.testing.assert_allclose(t, scene.t_true, atol=1e-10, rtol=0)
    seconds = repeat(fit, number=1, repeat=REPEATS)
    low, median, high = np.percentile(seconds, [25, 50, 75]) * 1e6

    tracemalloc.start()
    try:
        fit()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return dict(p25_us=low, median_us=median, p75_us=high, peak_bytes=peak)


def benchmark(scene):
    """Construct inputs outside the timer, including the two stereo covariance arrays."""
    P, Q = scene.P, scene.Q
    n = len(P)
    stereo = (np.eye(3), np.array([-0.2, 0., 0.]), 1 / 300)
    data = Correspondences3D(P, Q, point_covariance(P, *stereo), point_covariance(Q, *stereo))
    # Six centroid and nine H dot products, plus centering and row weighting.
    flops = 15 * (2 * n - 1) + 6 * n + 3 * n
    # w, P0, Q0 and the temporary weighted P0 coexist when forming H.
    work_bytes = (n + 3 * n + 3 * n + 3 * n) * P.itemsize
    row = dict(points=n, align_flops_through_H=flops, align_work_bytes=work_bytes,
               input_bytes=P.nbytes + Q.nbytes, covariance_bytes=data.cov_P.nbytes + data.cov_Q.nbytes)
    fits = {
        "align": partial(align, P, Q),
        "arun": partial(Arun().estimate, data),
        "weighted": partial(WeightedArun().estimate, data),
        "scipy": partial(scipy_fit, P, Q),
    }
    for method, fit in fits.items():
        for metric, value in measure(fit, scene).items():
            row[f"{method}_{metric}"] = value
    return row


def fit_cost(rows):
    """Fit overhead and cost per FLOP, minimizing relative error across sizes."""
    flops = np.array([r["align_flops_through_H"] for r in rows])
    times = np.array([r["align_median_us"] for r in rows])
    design = np.column_stack((np.ones(len(rows)), flops))
    # An equal percentage miss has the same weight at 3 and 100,000 pairs.
    (fixed, rate), _ = nnls(design / times[:, None], np.ones(len(rows)))
    for row, fitted in zip(rows, fixed + rate * flops):
        row.update(align_fitted_us=fitted, align_fixed_us=fixed, align_ns_per_flop=1000 * rate)
    return fixed, rate


def plot(rows, path, info, observed, fixed, rate):
    """Show the time model and the array count alongside the four measured calls."""
    def column(key):
        return np.array([row[key] for row in rows])

    fig = Figure(figsize=(10, 5))
    runtime, memory = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.84, bottom=0.30, wspace=0.26)
    n = column("points")
    methods = (
        ("align", "Bare align", "#145575", "o"),
        ("arun", "Arun estimator", "#237e61", "^"),
        ("weighted", "Weighted estimator", "#854da1", "D"),
        ("scipy", "SciPy", "#ba4f12", "s"),
    )
    for method, label, color, marker in methods:
        runtime.plot(n, column(method + "_median_us"), marker=marker, color=color, label=label)
        runtime.fill_between(n, column(method + "_p25_us"), column(method + "_p75_us"),
                             color=color, alpha=0.20)
        # The two unweighted peaks often coincide. Keep the outer circle visible.
        memory.plot(n, column(method + "_peak_bytes") / 1024, marker=marker, color=color,
                    markersize=10 if method == "align" else 6, markerfacecolor="none")
    handles, labels = runtime.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
    runtime.plot(n, column("align_fitted_us"), "--", color="#222222", label="Fitted overhead + FLOP cost")
    memory.plot(n, column("align_work_bytes") / 1024, "--", color="#222222", label="Bare arrays (80N bytes)")
    runtime.set_ylabel("Median time per call (µs)")
    memory.set_ylabel("Peak extra memory (KiB)")
    for ax in (runtime, memory):
        ax.axvspan(*observed, color="#e3e9ef", zorder=0)
        ax.set(xscale="log", yscale="log", xlabel="Matched 3D pairs (N)")
        ax.grid(alpha=0.23)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(handles=[ax.lines[-1]], frameon=False, fontsize=9, loc="upper left")
    text = f"Bare align model   {fixed:.1f} µs overhead + {rate * 1000:.3f} ns per FLOP"
    if rate > 0 and fixed > 0:
        text += f"    ·    Equal contributions at N ≈ {(fixed / rate + 15) / 39:,.0f}"
    fig.text(0.08, 0.16, text, fontsize=10, weight="bold")
    fig.text(0.08, 0.11, f"Shading marks {observed[0]}–{observed[1]} observed 3D pairs. "
             "Both estimators return per-point residuals. SciPy computes their root sum of squares.", fontsize=9)
    fig.text(0.08, 0.06, f'{info["cpu"]}  ·  {info["blas"]} BLAS  ·  NumPy {info["numpy"]}  ·  '
             f'SciPy {info["scipy"]}  ·  {REPEATS} calls per size, bands show the middle 50%.', fontsize=9)
    fig.savefig(path, dpi=200, bbox_inches="tight")


def main():
    """Sweep from a three-point RANSAC sample up to 100,000 points."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", help="feature benchmark pairs.csv for the shaded range")
    args = parser.parse_args()
    # Reference range from the two indoor flights in the 1024-keypoint benchmark.
    observed = (18, 324)
    if args.pairs:
        counts = [int(row["pairs_3d"]) for row in load_rows(args.pairs)]
        observed = min(counts), max(counts)
    out, info = start_run("cost", seed=DEFAULT_SEED, repeats=REPEATS, observed_pairs=observed,
                          numpy_buffer=np.getbufsize())
    rng = np.random.default_rng(DEFAULT_SEED)
    rows = [benchmark(generate_iso3d(n, noise=0, rng=rng)) for n in SIZES]
    fixed, rate = fit_cost(rows)
    save_rows([dict(**row, **info) for row in rows], out / "alignment.csv")
    plot(rows, out / "alignment_cost.png", info, observed, fixed, rate)
    print(f"Bare align fit: {fixed:.3f} µs + {rate * 1000:.4f} ns per FLOP")
    print(out)


if __name__ == "__main__":
    main()
