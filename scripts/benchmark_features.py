"""Compare three feature pipelines on the same UZH-FPV pairs and RANSAC seeds."""

import argparse

import cv2
import numpy as np
import torch

from vo.cli import create_estimator
from vo.config import DEFAULT_SEED, make_rng
from vo.data.uzh_fpv import UZHSequence
from vo.evaluation.benchmark import start_run
from vo.evaluation.metrics import Timer, rotation_error, save_rows, translation_error
from vo.features.base import extractors, matchers
from vo.motion.stereo.estimators.base import stereo_estimators
from vo.motion.stereo.fallback import ESTIMATION_ERRORS
from vo.motion.stereo.pipeline import StereoPipeline

METHODS = (("orb", "hamming"), ("xfeat", "xfeat"), ("xfeat", "lighterglue"))
SEEDS = (*range(10), DEFAULT_SEED)
PNP = "ransac_pnp_weighted"
TOP_K = 1024
STEP = 4
PAIRS = 20


class TimedFeatures:
    """Time just the calls the pipeline makes to the extractor and matcher."""

    def __init__(self, extractor, matcher):
        self.extractor = extractors.create(extractor, top_k=TOP_K, device="cpu")
        self.matcher = matchers.create(matcher, device="cpu")
        self.reset()

    def reset(self):
        self.extract_ms = self.match_ms = 0.0
        self.counts = []
        self.match_calls = 0

    def extract(self, image):
        with Timer() as timer:
            features = self.extractor.extract(image)
        self.extract_ms += timer.elapsed * 1000
        self.counts.append(len(features.keypoints))
        return features

    def match(self, a, b):
        with Timer() as timer:
            pairs = self.matcher.match(a, b)
        self.match_ms += timer.elapsed * 1000
        self.match_calls += 1
        return pairs


def score(pair, name, data, truth, focal):
    """Reuse the CLI thresholds. Only 3D RANSAC samples from our NumPy RNG."""
    seeds = SEEDS if name.startswith("ransac") and name != PNP else (DEFAULT_SEED,)
    for seed in seeds:
        args = argparse.Namespace(seed=seed, ransac_threshold=150.0, pnp_threshold=4.0)
        estimator = create_estimator(name, args, focal)
        row = dict(**pair, estimator=name, seed=seed, failure="")
        try:
            fit = estimator.estimate(data)
            row.update(rotation_deg=rotation_error(fit.R, truth[0]),
                       translation_m=translation_error(fit.t, truth[1]))
        except ESTIMATION_ERRORS as error:
            row["failure"] = str(error) or type(error).__name__
        yield row


def benchmark(seq, extractor, matcher, estimator):
    """Match each pair once, then reuse its indices for both motion estimates."""
    features = TimedFeatures(extractor, matcher)
    pipeline = StereoPipeline(features, features, max_depth=20)
    pipeline.frame(seq, 0)  # warm up extraction and stereo matching
    K = seq.calib.left.K
    timings, estimates = [], []
    for i in np.linspace(0, len(seq) - 1 - STEP, PAIRS, dtype=int):
        j = i + STEP
        features.reset()
        a, b = pipeline.frame(seq, i), pipeline.frame(seq, j)
        idx = pipeline.match(a, b)
        if len(features.counts) != 4 or features.match_calls != 3:
            raise RuntimeError("Feature call counts changed. Check the timing boundaries.")
        data, _ = pipeline.correspondences(a, b, idx)
        pnp, _ = pipeline.correspondences_2d(a, b, K, idx)
        pair = dict(sequence=seq.name, i=i, j=j, extractor=extractor, matcher=matcher)
        timings.append(dict(
            **pair, extract_ms=features.extract_ms, match_ms=features.match_ms,
            feature_ms=features.extract_ms + features.match_ms,
            frames_ms=1000 * (a.stats["time"] + b.stats["time"]),
            keypoints_mean=np.mean(features.counts), matches=len(idx),
            pairs_3d=len(data.P), pairs_pnp=len(pnp.X),
        ))
        truth = seq.camera_motion(a.gt, b.gt)
        estimates.extend(score(pair, estimator, data, truth, K[0, 0]))
        estimates.extend(score(pair, PNP, pnp, truth, K[0, 0]))
    return timings, estimates


def summarize(estimates, timings):
    """For one flight and estimator, compare the same pairs across methods and seeds."""
    failed = {r["i"] for r in estimates if r["failure"]}
    shared = {r["i"] for r in estimates} - failed
    seeds = sorted({r["seed"] for r in estimates})
    for extractor, matcher in METHODS:
        rows = [r for r in estimates if (r["extractor"], r["matcher"]) == (extractor, matcher)]
        times = [r for r in timings if (r["extractor"], r["matcher"]) == (extractor, matcher)]
        summary = dict(sequence=rows[0]["sequence"], estimator=rows[0]["estimator"],
                       extractor=extractor, matcher=matcher, seeds=len(seeds),
                       failed_trials=sum(bool(r["failure"]) for r in rows), shared_pairs=len(shared))
        for metric in ("feature_ms", "frames_ms"):
            summary[metric] = np.median([r[metric] for r in times])
        by_seed = [[r for r in rows if r["i"] in shared and r["seed"] == s] for s in seeds]
        for metric in ("rotation_deg", "translation_m"):
            medians = [np.median([r[metric] for r in group]) for group in by_seed if group]
            if not medians:
                medians = [np.nan]
            summary[metric] = np.median(medians)
            summary[metric + "_min"] = min(medians)
            summary[metric + "_max"] = max(medians)
        yield summary


def main():
    """Run the same pairs with each feature method on CPU."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--estimator", choices=stereo_estimators.names(), default="ransac_weighted")
    args = parser.parse_args()
    make_rng()
    cv2.setNumThreads(0)  # disable parallel regions, including on macOS GCD
    torch.set_num_threads(1)
    out, info = start_run("features", device="cpu", top_k=TOP_K, step=STEP, pairs=PAIRS,
                          estimator=args.estimator, seeds=SEEDS)
    timings, estimates, summaries = [], [], []
    for name in ("indoor_forward_3", "indoor_forward_7"):
        seq = UZHSequence("data/The UZH FPV Dataset", name)
        flight_times, flight_scores = [], []
        for extractor, matcher in METHODS:
            times, scores = benchmark(seq, extractor, matcher, args.estimator)
            flight_times.extend(times)
            flight_scores.extend(scores)
        timings.extend(flight_times)
        estimates.extend(flight_scores)
        for method in (args.estimator, PNP):
            print(f"{name} {method}")
            trials = [r for r in flight_scores if r["estimator"] == method]
            for row in summarize(trials, flight_times):
                summaries.append(row)
                print(f'  {row["extractor"]}/{row["matcher"]} on {row["shared_pairs"]} pairs, '
                      f'{row["failed_trials"]} failures, {row["seeds"]} seed(s), '
                      f'feature {row["feature_ms"]:.2f} ms, frames {row["frames_ms"]:.2f} ms')
                for metric in ("rotation_deg", "translation_m"):
                    print(f'    {metric} {row[metric]:.4f} '
                          f'[{row[metric + "_min"]:.4f}, {row[metric + "_max"]:.4f}]')
    save_rows([dict(**r, **info, device="cpu", top_k=TOP_K) for r in timings], out / "pairs.csv")
    save_rows(estimates, out / "estimates.csv")
    save_rows(summaries, out / "summary.csv")
    print(out)


if __name__ == "__main__":
    main()
