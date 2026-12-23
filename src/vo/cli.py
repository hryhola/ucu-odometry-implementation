"""argparse entry point: `vo estimate | synthetic | plot | art | list`."""

import argparse
import json
import logging
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import cv2
import numpy as np
from tqdm import tqdm

import vo.features  # noqa: F401  (fills the extractor and matcher registries)
import vo.motion.stereo.estimators  # noqa: F401  (fills the estimator registry)
from vo.config import DEFAULT_SEED, get_device, make_rng
from vo.data.uzh_fpv import UZHSequence
from vo.evaluation.failures import FailureSampler, frame_points
from vo.evaluation.metrics import Timer, load_rows, pair_record, record_row, save_records, save_rows, summarize
from vo.evaluation.plots import plot_fit, plot_pair_points, save_figure
from vo.evaluation.trajectory import save_art, save_sequence_figures
from vo.features.base import extractors, matchers
from vo.motion.stereo.estimators.base import pnp_estimators, stereo_estimators
from vo.motion.stereo.fallback import ESTIMATION_ERRORS, estimate_split, repeat
from vo.motion.stereo.pipeline import StereoPipeline

log = logging.getLogger("vo")


class TqdmHandler(logging.StreamHandler):
    """Console logging that does not break the progress bars."""

    def emit(self, record):
        tqdm.write(self.format(record))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vo", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="print the registered extractors, matchers and estimators")

    plot = commands.add_parser("plot", help="trajectories and errors over time of a finished run, from its records.csv")
    plot.add_argument("--run", default=None, help="run folder, default: the newest in --out")
    plot.add_argument("--out", default="data/results")
    plot.add_argument("--data-root", default=None, help="default: the one stored in the run's config.json")

    art = commands.add_parser("art", help="the estimated paths of a finished run without grid, numbers and legend")
    art.add_argument("--run", default=None, help="run folder, default: the newest in --out")
    art.add_argument("--out", default="data/results")
    art.add_argument("--data-root", default=None, help="default: the one stored in the run's config.json")
    art.add_argument("--gt", action="store_true", help="also draw the ground truth")

    syn = commands.add_parser("synthetic", help="alignment error against image noise on synthetic scenes, no dataset needed")
    syn.add_argument("--noise", type=float, nargs="+", default=[0, 0.25, 0.5, 0.75, 1], help="pixel noise levels")
    syn.add_argument("--trials", type=int, default=20, help="scenes per noise level (seeds seed .. seed + trials - 1)")
    syn.add_argument("--seed", type=int, default=DEFAULT_SEED)
    syn.add_argument("--out", default="data/results/synthetic")

    est = commands.add_parser("estimate", help="stereo motion between frames i and i + step of the given sequences")
    est.add_argument("--sequence", nargs="+", required=True)
    est.add_argument("--data-root", default="data/The UZH FPV Dataset")
    est.add_argument("--estimator", nargs="+", default=["arun"], choices=stereo_estimators.names() + pnp_estimators.names())
    est.add_argument("--extractor", default="xfeat", choices=extractors.names())
    est.add_argument("--matcher", default="lighterglue", choices=matchers.names())
    est.add_argument("--top-k", type=int, default=2048, help="keypoints per image")
    est.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"], help="device of XFeat and LighterGlue; auto: cuda, mps, cpu")
    est.add_argument("--step", type=int, default=15, help="distance between frames i and j")
    est.add_argument("--max-pairs", type=int, default=None, help="default: the whole sequence")
    est.add_argument("--max-error-px", type=float, default=4.0, help="epipolar threshold of the left-right matches")
    est.add_argument("--max-depth", type=float, default=100.0, help="points farther than this (m) are dropped")
    est.add_argument("--pixel-sigma", type=float, default=1.0, help="pixel noise of the point covariances (weighted estimators)")
    est.add_argument("--ransac-threshold", type=float, default=150.0, help="inlier threshold of the RANSAC estimators: squared Mahalanobis distance")
    est.add_argument("--undistort", action="store_true", help="find and match features on the undistorted images instead of the raw fisheye ones (experimental: fewer failures in fast motion, but stereo can fail on very close scenes)")
    est.add_argument("--pnp-threshold", type=float, default=4.0, help="inlier threshold of the RANSAC PnP estimators: reprojection error in pixels")
    est.add_argument("--fallback", default="previous", choices=["previous", "split", "none"],
                     help="a pair without an estimate: previous = reuse the previous pair's motion, split = compose it from its two halves, none = leave a gap in the trajectory")
    est.add_argument("--failure-plots", type=int, default=5, help="random failed pairs per estimator that are plotted into <run>/failures/, 0 = none")
    est.add_argument("--plots", type=int, default=3, help="triangulated frames are plotted for this many first and last pairs, 0 = none")
    est.add_argument("--seed", type=int, default=DEFAULT_SEED)
    est.add_argument("--out", default="data/results")
    return parser


def git_state() -> dict:
    """Commit, whether the working tree has changes, and the diff to HEAD of the code including untracked files."""
    paths = ["src", "tests", "scripts", "Makefile", "pyproject.toml"]

    def git(*args, check=True):
        return subprocess.run(["git", *args], capture_output=True, text=True, check=check).stdout

    try:
        diff = git("diff", "HEAD", "--", *paths)
        for path in git("ls-files", "--others", "--exclude-standard", "--", *paths).split():
            diff += git("diff", "--no-index", "--", "/dev/null", path, check=False)
        return dict(commit=git("rev-parse", "HEAD").strip(), dirty=bool(git("status", "--porcelain").strip()), diff=diff)
    except (OSError, subprocess.CalledProcessError):
        return dict(commit=None, dirty=None, diff="")


def environment() -> dict:
    import cv2
    import scipy
    import torch

    return dict(python=sys.version, platform=platform.platform(), numpy=np.__version__, scipy=scipy.__version__,
                cv2=cv2.__version__, torch=torch.__version__)


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, default=str) + "\n")


def estimator_kwargs(name, args, focal):
    """RANSAC estimators need an rng (same stream for every one of them) and the threshold; the PnP ones in calibrated units."""
    if not name.startswith("ransac"):
        return {}
    if name in pnp_estimators.names():
        return dict(rng=make_rng(args.seed), threshold=args.pnp_threshold / focal)
    return dict(rng=make_rng(args.seed), threshold=args.ransac_threshold)


def create_estimator(name, args, focal):
    registry = pnp_estimators if name in pnp_estimators.names() else stereo_estimators
    return registry.create(name, **estimator_kwargs(name, args, focal))


def pair_estimator(name, args, pipeline, seq, cache):
    """estimate(i, j) of one estimator on any two frames of a sequence; frames are computed once and kept in cache."""
    K = seq.calib.left.K
    pnp = name in pnp_estimators.names()

    def estimate(i, j):
        for k in (i, j):
            if k not in cache:
                cache[k] = pipeline.frame(seq, k)
        a, b = cache[i], cache[j]
        data = pipeline.correspondences_2d(a, b, K)[0] if pnp else pipeline.correspondences(a, b)[0]
        return create_estimator(name, args, K[0, 0]).estimate(data)

    return estimate


def estimate(args):
    if args.extractor == "orb":
        args.device = "cpu"  # OpenCV ORB runs on CPU even when the Makefile requests MPS.
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(args.out) / run_id
    (run_dir / "metrics").mkdir(parents=True)
    (run_dir / "figs").mkdir()
    console, file = TqdmHandler(), logging.FileHandler(run_dir / "run.log")
    console.setLevel(logging.INFO)
    logging.basicConfig(level=logging.DEBUG, format="%(asctime)s %(message)s", handlers=[console, file])

    git = git_state()
    (run_dir / "code.diff").write_text(git.pop("diff"))
    config = dict(run_id=run_id, command=sys.argv, args=vars(args), git=git, environment=environment(), started=datetime.now(timezone.utc))
    save_json(run_dir / "config.json", config)
    log.info("run %s -> %s", run_id, run_dir)

    make_rng(args.seed)
    device = get_device(args.device)
    log.info("device: %s", device)
    pipeline = StereoPipeline(extractors.create(args.extractor, top_k=args.top_k, device=device.type), matchers.create(args.matcher, device=device.type),
                              pixel_sigma=args.pixel_sigma, max_error_px=args.max_error_px, max_depth=args.max_depth, undistort=args.undistort)
    params = dict(extractor=args.extractor, matcher=args.matcher, top_k=args.top_k, device=device.type, step=args.step, seed=args.seed,
                  ransac_threshold=args.ransac_threshold, pnp_threshold=args.pnp_threshold, **pipeline.params)
    records, failures, frames, sequences = [], [], [], {}
    sampler = FailureSampler(args.failure_plots, args.seed)

    for name in args.sequence:
        seq = UZHSequence(args.data_root, name)
        n_pairs = (len(seq) - 1) // args.step
        if args.max_pairs is not None:
            n_pairs = min(n_pairs, args.max_pairs)
        sequences[name] = dict(frames=len(seq), pairs=n_pairs)
        log.info("%s: %d frames, %d pairs", name, len(seq), n_pairs)
        plotted = set(range(n_pairs)[: args.plots]) | set(range(n_pairs)[max(n_pairs - args.plots, 0):]) if args.plots else set()
        if n_pairs < 1:
            continue
        previous = pipeline.frame(seq, 0)
        last = {}
        frames.append(previous.stats)
        bar = tqdm(range(n_pairs), desc=name, unit="pair")
        for k in bar:
            i, j = k * args.step, (k + 1) * args.step
            current = pipeline.frame(seq, j)
            frames.append(current.stats)
            idx = pipeline.match(previous, current)
            K = seq.calib.left.K
            data_3d, n_matches = pipeline.correspondences(previous, current, idx)
            data_2d, _ = pipeline.correspondences_2d(previous, current, K, idx)
            gt = seq.camera_motion(previous.gt, current.gt) if previous.gt is not None and current.gt is not None else None
            for estimator in args.estimator:
                data = data_2d if estimator in pnp_estimators.names() else data_3d
                n_points = len(data.X) if estimator in pnp_estimators.names() else len(data.P)
                fallback = "none"
                try:
                    with Timer() as timer:
                        try:
                            result = create_estimator(estimator, args, K[0, 0]).estimate(data)
                        except ESTIMATION_ERRORS as error:
                            sampler.add(estimator, name, i, j, previous, current, error, n_matches, n_points, gt)
                            if args.fallback == "none" or (args.fallback == "split" and j - i < 2):
                                raise
                            if args.fallback == "split":
                                result, parts = estimate_split(pair_estimator(estimator, args, pipeline, seq, {i: previous, j: current}), i, j)
                            else:
                                result, parts = repeat(last.get(estimator)), 0
                            fallback = args.fallback
                            log.info("%s %d->%d %s failed (%s): fallback %s (%d sub-pairs)", name, i, j, estimator, error, fallback, parts)
                    last[estimator] = result
                    records.append(pair_record(name, i, j, estimator, data, result, n_matches, gt, timer.elapsed, fallback))
                    r = records[-1]
                    log.debug("%s %d->%d %-16s e_R %.3f deg, e_t %.3f m, %d/%d inliers, %.1f ms", name, i, j, estimator, r.e_R, r.e_t, r.n_inliers, r.n_triangulated, r.time * 1000)
                except ESTIMATION_ERRORS as error:
                    failures.append(dict(sequence=name, i=i, j=j, estimator=estimator, n_matches=n_matches, n_triangulated=n_points, error=str(error)))
                    log.warning("%s %d->%d %s failed: %s", name, i, j, estimator, error)
            bar.set_postfix({e: f"{np.nanmedian([r.e_R for r in records if r.estimator == e and r.sequence == name]):.1f}°" for e in args.estimator if any(r.estimator == e and r.sequence == name for r in records)})
            if k in plotted:
                figure = plot_pair_points([frame_points(previous), frame_points(current)], [f"frame {i}", f"frame {j}"], title=f"{name}, pair {i}->{j}", plain_image=True)
                (run_dir / "figs" / name).mkdir(parents=True, exist_ok=True)
                save_figure(figure, run_dir / "figs" / name / f"pair_{i:05d}_{j:05d}.png")
                if gt is not None:
                    fit = plot_fit(frame_points(previous)["X"], frame_points(current)["X"], gt, [f"frame {i}", f"frame {j}"], title=f"{name}, pair {i}->{j}: ground-truth fit")
                    save_figure(fit, run_dir / "figs" / name / f"pair_{i:05d}_{j:05d}_fit.png")
            previous = current
        save_sequence_figures(seq, [record_row(r) for r in records if r.sequence == name], run_dir / "figs" / name)
        save_records(records, run_dir / "metrics" / "records.csv", params)
        save_rows(frames, run_dir / "metrics" / "frames.csv")
        save_rows(failures, run_dir / "metrics" / "failures.csv")

    if sampler.save(run_dir / "failures"):
        log.info("failed pairs plotted -> %s", run_dir / "failures")
    summary = summarize([record_row(r) for r in records], failures)
    save_rows(summary, run_dir / "metrics" / "summary.csv")
    for row in summary:
        log.info("%-18s %-16s %s", row["sequence"], row["estimator"], {key: round(float(value), 3) for key, value in row.items() if isinstance(value, (float, np.floating))})
    save_json(run_dir / "config.json", {**config, "params": params, "sequences": sequences, "summary": summary, "finished": datetime.now(timezone.utc)})
    log.info("done: %d records, %d failures -> %s", len(records), len(failures), run_dir)


def finished_run(args):
    """Run folder, data root and the records of a finished run."""
    run_dir = Path(args.run) if args.run else max((p for p in Path(args.out).iterdir() if (p / "metrics" / "records.csv").exists()), key=lambda p: p.name)
    config = json.loads((run_dir / "config.json").read_text())
    return run_dir, args.data_root or config["args"]["data_root"], load_rows(run_dir / "metrics" / "records.csv")


def plot(args):
    run_dir, data_root, rows = finished_run(args)
    for name in dict.fromkeys(r["sequence"] for r in rows):
        print(f"{name}: figures -> {run_dir / 'figs' / name}")
        save_sequence_figures(UZHSequence(data_root, name), [r for r in rows if r["sequence"] == name], run_dir / "figs" / name)


def art(args):
    run_dir, data_root, rows = finished_run(args)
    for name in dict.fromkeys(r["sequence"] for r in rows):
        print(f"{name}: art -> {run_dir / 'figs' / name}")
        save_art(UZHSequence(data_root, name), [r for r in rows if r["sequence"] == name], run_dir / "figs" / name, gt=args.gt)


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "list":
        for kind, registry in (("extractors", extractors), ("matchers", matchers), ("estimators", stereo_estimators), ("pnp estimators", pnp_estimators)):
            print(f"{kind}: {', '.join(registry.names())}")
    elif args.command == "plot":
        plot(args)
    elif args.command == "art":
        art(args)
    elif args.command == "synthetic":
        from vo.evaluation.synthetic import run
        run(args.noise, args.trials, args.seed, args.out)
    else:
        if (args.extractor == "orb") != (args.matcher == "hamming"):
            parser.error("use --extractor orb and --matcher hamming together")
        estimate(args)
