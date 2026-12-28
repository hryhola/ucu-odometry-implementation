"""Synthetic alignment check: our Arun fit against SciPy on scenes with known motion (interim report 2, Figure 1)."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from scipy.spatial.transform import Rotation

from vo.data.synthetic import generate_scene, triangulation_inputs
from vo.motion.stereo.align import align
from vo.motion.triangulation import triangulate


def errors(R, t, target_R, target_t):
    angle = Rotation.from_matrix(R @ target_R.T).magnitude()
    return np.degrees(angle), np.linalg.norm(t - target_t)


def scipy_fit(P, Q):
    """Center both clouds for SciPy's rotation fit and recover the translation."""
    p, q = P.mean(axis=0), Q.mean(axis=0)
    R = Rotation.align_vectors(Q - q, P - p)[0].as_matrix()
    return R, q - R @ p


def trial(noise, seed):
    # Reusing a seed across noise levels keeps the scene and motion fixed.
    scene = generate_scene(128, noise, np.random.default_rng(seed))
    P, Q = (triangulate(*args)[0] for args in triangulation_inputs(scene))
    assert np.isfinite([P, Q]).all()
    R, t, s, _ = align(P, Q)

    ref_R, ref_t = scipy_fit(P, Q)
    truth = scene.R_true, scene.t_true
    return (errors(R, t, *truth), errors(ref_R, ref_t, *truth),
            errors(R, t, ref_R, ref_t), s[0] / s[-1])


def run(noise, trials, seed, out):
    trials = [trial(sigma, s) for sigma in noise for s in range(seed, seed + trials)]
    ours, scipy, differences, conditions = map(np.asarray, zip(*trials))
    ours = ours.reshape(len(noise), -1, 2)
    scipy = scipy.reshape(ours.shape)
    print("Errors in degrees and metres")
    print("No noise, maximum vs truth", ours[0].max(axis=0))
    print("1 px, median vs truth", np.median(ours[-1], axis=0))
    print("Maximum difference from SciPy", differences.max(axis=0))
    print("Maximum condition number of H", conditions.max())

    fig = Figure(figsize=(7.1, 2.05), layout="constrained")
    axes = fig.subplots(1, 2)
    for k, ax in enumerate(axes):
        low, median, high = np.percentile(ours[:, :, k], [25, 50, 75], axis=1)
        ax.fill_between(noise, low, high, color="#d5e8f1")
        ax.plot(noise, median, color="#145575", lw=2, label="Our fit")
        ax.plot(noise, np.median(scipy[:, :, k], axis=1), "o", color="#b04a19",
                markerfacecolor="white", markeredgewidth=1.5, label="SciPy")
        ax.set(xlabel="Image noise σ (px)", xticks=noise,
               ylabel=["Rotation error (°)", "Translation error (m)"][k])
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="upper left", frameon=False, fontsize=9)
    output = Path(out) / "alignment.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    print(output)

