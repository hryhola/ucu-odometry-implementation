"""Compare ORB and XFeat on the same UZH-FPV pairs with a fixed motion estimator."""

from pathlib import Path

import numpy as np

from vo.config import DEFAULT_SEED, make_rng
from vo.data.uzh_fpv import UZHSequence
from vo.evaluation.metrics import Timer, rotation_error, save_rows, translation_error
from vo.features.base import extractors, matchers
from vo.motion.stereo.estimators.base import stereo_estimators
from vo.motion.stereo.fallback import ESTIMATION_ERRORS
from vo.motion.stereo.pipeline import StereoPipeline


class TimedFeatures:
    """Time just the calls the pipeline makes to the extractor and matcher."""

    def __init__(self, extractor, matcher):
        self.extractor = extractors.create(extractor, top_k=1024, device="cpu")
        self.matcher = matchers.create(matcher, device="cpu")
        self.extract_ms = self.match_ms = 0.0

    def extract(self, image):
        with Timer() as timer:
            features = self.extractor.extract(image)
        self.extract_ms += timer.elapsed * 1000
        return features

    def match(self, a, b):
        with Timer() as timer:
            pairs = self.matcher.match(a, b)
        self.match_ms += timer.elapsed * 1000
        return pairs


def benchmark(seq, extractor, matcher):
    features = TimedFeatures(extractor, matcher)
    pipeline = StereoPipeline(features, features, max_depth=20)
    pipeline.frame(seq, 0)  # warm up extraction and matching
    rows = []
    step = 4
    for i in np.linspace(0, len(seq) - 1 - step, 20, dtype=int):
        j = i + step
        features.extract_ms = features.match_ms = 0.0
        a, b = pipeline.frame(seq, i), pipeline.frame(seq, j)
        data, matches = pipeline.correspondences(a, b)
        row = dict(sequence=seq.name, i=i, j=j, extractor=extractor, matcher=matcher,
                   extract_ms=features.extract_ms, match_ms=features.match_ms,
                   feature_ms=features.extract_ms + features.match_ms,
                   matches=matches, pairs_3d=len(data.P), failure="")
        estimator = stereo_estimators.create("ransac_weighted", rng=np.random.default_rng(DEFAULT_SEED))
        R, t = seq.camera_motion(a.gt, b.gt)
        try:
            fit = estimator.estimate(data)
            row.update(rotation_deg=rotation_error(fit.R, R), translation_m=translation_error(fit.t, t))
        except ESTIMATION_ERRORS as error:
            row["failure"] = str(error)
        rows.append(row)
    return rows


def main():
    make_rng()
    rows = []
    for name in ("indoor_forward_3", "indoor_forward_7"):
        seq = UZHSequence("data/The UZH FPV Dataset", name)
        orb = benchmark(seq, "orb", "hamming")
        xfeat = benchmark(seq, "xfeat", "lighterglue")
        rows.extend(orb + xfeat)
        # Compare accuracy only where both methods returned an estimate.
        shared = [k for k, (a, b) in enumerate(zip(orb, xfeat, strict=True)) if not a["failure"] and not b["failure"]]
        print(f"{name}: {len(shared)} shared pairs")
        for run in (orb, xfeat):
            failures = sum(bool(row["failure"]) for row in run)
            ms = np.median([row["feature_ms"] for row in run])
            print(f'  {run[0]["extractor"]}: {failures} failures, median {ms:.2f} ms')
            if shared:
                angle = np.median([run[k]["rotation_deg"] for k in shared])
                shift = np.median([run[k]["translation_m"] for k in shared])
                print(f"    median errors: {angle:.3f}°, {shift:.4f} m")
    output = Path("data/results/features/pairs.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    save_rows(rows, output)
    print(output)


if __name__ == "__main__":
    main()
