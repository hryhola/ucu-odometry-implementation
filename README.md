# UCU odometry implementation

Stereo visual odometry for drone footage (UZH-FPV dataset). For each pair of stereo frames we match points
in all four images, triangulate them in both frames, and use SVD to find the rotation R and the metric
translation t that align the two 3D point sets.

**Central question:** what do the singular values tell us about the reliability of stereo motion estimates?
We compare 3D-3D alignment (Arun, weighted Arun, and both inside RANSAC), and track for every pair the singular values, the predicted uncertainty of the pose and the real error.
As a bonus, 3D-2D PnP (plain and weighted, inside RANSAC) is run on the same pairs as a baseline. It is not implemented from scratch (we use OpenCV), but it is worth mentioning because of the performance it showed compared to our solutions.

The `vo estimate` command runs the stereo pipeline on UZH-FPV. `vo synthetic` (`make synthetic`) runs the alignment on
synthetic scenes ([`vo.data.synthetic`](src/vo/data/synthetic.py)), compares our Arun fit with SciPy and writes `data/results/synthetic/alignment.png`; it needs no dataset or GPU.

## Setup

Run from the implementation repository with Python 3.14 and `uv`. Only real sequences need the [dataset](#data).

```
uv sync          # create .venv and install dependencies
```

`make init` also creates `data/results/` and `notebooks/`.

XFeat and LighterGlue are pulled with `torch.hub` on first use (needs internet), then cached.

## Estimate motion on sequences

```
make estimate                                   # all defaults, see the variables at the top of the Makefile
make estimate SEQS="indoor_forward_3 indoor_forward_7" DEVICE=auto  # Easy and Hard
make estimate DIFFICULTY="easy medium" DEVICE=auto  # every sequence the dataset page rates Easy or Medium (see SEQS_* in the Makefile)
make estimate SEQS="indoor_forward_3" STEP=5 MAX_DEPTH=20 ESTIMATORS="arun ransac"
make estimate PNP_THRESHOLD=2 FALLBACK=split UNDISTORT=1 FAILURE_PLOTS=10 MAX_PAIRS=50 OUT=data/tmp  # PnP threshold (px), failsafe mode, undistorted features, failure plots, pair limit, results folder
make plot RUN=<run-id>; make art RUN=<run-id> GT=1; make synthetic NOISE="0 1 2" TRIALS=10; make list; make test; make lint
uv run vo estimate -h                           # the same options as flags
```

`make estimate` defaults to Apple MPS. Use `DEVICE=auto` for automatic device selection.
To compare no refit, Arun refit and weighted refit on the same pairs, run
`make estimate ESTIMATORS="arun weighted ransac_raw ransac ransac_weighted" STEP=4 TOP_K=4096 MAX_DEPTH=100 RANSAC_THRESHOLD=20 SEED=42`.
The [earlier results](ransac_failure.md) predate the check that a refit improves the consensus score.
The Makefile defaults to a 20 m depth limit and a RANSAC threshold of 150.

Each run writes `data/results/<run-id>/`: `metrics/records.csv` (one row per pair and estimator, with the run
parameters), `metrics/frames.csv` (per-frame counts, depth, reprojection error), `metrics/summary.csv`, `metrics/failures.csv` (if any),
`figs/<sequence>/` (triangulated points of the first and last `PLOTS` pairs, `trajectories.png`: ground truth against the chained estimate of every estimator, `errors_over_time.png`: e_R, e_t and the angle between the estimated and true t against time, `motion_over_time.png`: rotation angle, |t| and the angle between t of consecutive pairs against time, estimates over the ground truth in black), `config.json` (arguments, git commit,
versions, per-estimator summary), `code.diff` (uncommitted changes) and `run.log`.

- **Pair figures.** `figs/<sequence>/pair_<i>_<j>.png`: both frames, one row each (image without keypoints, image coloured by depth, top view, 3D), and `pair_<i>_<j>_fit.png` with both clouds in one frame, the second moved by the ground truth (top view and 3D). `failures/` uses the same layout.
- **Failures.** A pair an estimator could not solve is replaced by `FALLBACK` (`previous`: the previous pair's motion, the default; `split`: composed from two shorter pairs; `none`: a gap, the chained trajectory stops there) and counted in `failures` and `fallbacks`.
  `failures/<estimator>/` holds `FAILURE_PLOTS` random failed pairs per estimator (the reason in the title) to show why they fail.
- **Difficulty.** Every row carries the environment, camera (`forward`, `45_down`) and difficulty (easy, medium, hard from the dataset page, `unknown` otherwise) of its sequence, and `summary.csv` also pools the medians per `difficulty=`, `camera=` and `environment=`.
- **Bonus: PnP.** We also tested it, using OpenCV rather than our own code: `ransac_pnp` and `ransac_pnp_weighted` use 3D points of frame i and pixels of frame j, with `PNP_THRESHOLD` in pixels; `UNDISTORT=1` extracts features on undistorted images (experimental, it breaks stereo matching on some indoor frames).

`make plot` (or `uv run vo plot --run data/results/<run-id>`) draws the trajectory and time figures again from `records.csv` of a finished run. `make art` (`GT=1` to add the ground truth, `RUN=<run-id>` for another run) draws only the estimated paths, without grid, numbers and legend, into `figs/<sequence>/art.png`.

## Cost of 3D alignment

Run `uv run python scripts/benchmark_cost.py` for `alignment.csv`, `alignment_cost.png`, the
configuration and code diff in a new `data/results/cost/<timestamp>/`. Each method first recovers
the known motion of noise-free synthetic points (seed 42, absolute tolerance 1e-10). The script
then measures 31 calls at each size, starting at the three pairs in a RANSAC sample.

All four calls start with the same 3D points. Bare `align` returns the motion and SVD diagnostics.
`Arun.estimate` also computes a residual for every point. `WeightedArun.estimate` additionally
forms weights from precomputed stereo covariances (0.2 m baseline, 300 px focal length, 1 px
assumed noise). SciPy's `align_vectors` computes the root sum of squared residuals. Its timed
wrapper includes centering and translation. These timings include different diagnostics.

For equal weights, [align](src/vo/motion/stereo/align.py) uses six length-N dot products for the
centroids and nine for H. Centering costs 6N subtractions and weighting costs 3N multiplies.
Counting each multiplication and addition separately gives **15(2N − 1) + 9N = 39N − 15 FLOPs**
plus fixed work (including the 3×3 SVD). The dashed time curve fits overhead + rate × FLOPs
to the bare medians by nonnegative least squares on relative errors, giving small and large
sizes equal weight for equal percentage errors. The figure reports where the two terms match.
The shaded reference range (18–324 pairs) comes from the 1024-keypoint feature benchmark on
`indoor_forward_3` and `indoor_forward_7`. Pass `--pairs path/to/pairs.csv` to use another sample.
RANSAC repeats a fixed-size fit and scores N points per hypothesis. For K iterations this costs
approximately K × (fixed work + per-point cost × N), plus any final refits.

The point arrays take 48N bytes and the two covariance arrays add 144N bytes for the weighted
fit. The 80N-byte line counts the weights, centered arrays and weighted temporary in bare
`align`. On the tested NumPy build, broadcasting adds roughly min(24N bytes, 64 KiB) with
the default 8192-element buffer, plus fixed overhead. A separate `tracemalloc` call measures
peak extra allocations including traced temporaries. Native library workspace can fall outside
this measurement.

## Tests

```
uv run pytest          # or: make test
```

## Usage

With the `.venv` kernel, use [dataset.ipynb](notebooks/dataset.ipynb) for raw and undistorted stereo pairs,
[matches.ipynb](notebooks/matches.ipynb) for keypoints and triangulation, and
[motion.ipynb](notebooks/motion.ipynb) for motion estimates against ground truth.

The same from code, run from the repository root with `uv run python`:

```python
from vo.data.uzh_fpv import UZHSequence
from vo.features.base import extractors, matchers

seq = UZHSequence("data/The UZH FPV Dataset", "indoor_forward_3")
i, left, right, gt = next(seq.frames())                # gt = (R, t) or None

extractor = extractors.create("xfeat", top_k=4096)
matcher = matchers.create("lighterglue")

f_left, f_right = extractor.extract(left), extractor.extract(right)
idx = matcher.match(f_left, f_right)                   # (K,2) index pairs

# detect on raw images, then undistort the points
pts_left = seq.calib.left.undistort_points(f_left.keypoints[idx[:, 0]])
pts_right = seq.calib.right.undistort_points(f_right.keypoints[idx[:, 1]])
```

| Kind | Name | Parameters |
|---|---|---|
| extractor | `xfeat` | `top_k=4096` |
| extractor | `orb` | OpenCV ORB on CPU, `top_k=4096`; `make estimate EXTRACTOR=orb` |
| matcher | `hamming` | mutual nearest neighbours for ORB descriptors |
| matcher | `xfeat` | mutual nearest neighbour, `min_cossim=-1` (off) |
| matcher | `lighterglue` | for XFeat features, `min_conf=0.1` |

The snippet stops at undistortion. The full pipeline filters left–right matches by epipolar distance
and positive depth before triangulation. RANSAC optionally filters 3D correspondences across time.

`seq.frames(undistort=True)` returns undistorted images, only for checking the calibration visually.

## Linear algebra in the project

| Where | Tool | What it does and what we track |
|---|---|---|
| [`epipolar.py`](src/vo/motion/epipolar.py) | essential matrix `E = [t]ₓ R`, skew-symmetric matrices | distance of a right point to the epipolar line of its left point rejects wrong left-right matches |
| [`triangulation.py`](src/vo/motion/triangulation.py) | homogeneous least squares, SVD of the 4×4 matrix `D` | the point is the last right singular vector; singular values of `D` are kept per point |
| [`align.py`](src/vo/motion/stereo/align.py) | Arun / Kabsch: SVD of `H = Σ wᵢ pᵢqᵢᵀ`, orthogonal Procrustes | `R = V diag(1,1,det(VUᵀ)) Uᵀ`, `t = q̄ − R p̄`; weighted version uses scalar weights `1/(tr Σᵢ + tr Σⱼ)` |
| [`sensitivity.py`](src/vo/motion/stereo/sensitivity.py) | singular values of `H`, perturbation theory on SO(3) | uniqueness margin `s₂ + d·s₃`, condition number `s₁/s₃`, predicted rotation covariance `2τ²(tr(C)I − C)⁻¹` against Monte Carlo |
| [`uncertainty.py`](src/vo/motion/stereo/uncertainty.py) | Jacobians, covariance propagation | point covariance `τ²(JᵀJ)⁻¹` (long along the viewing ray, σ_z ∝ z²), reprojection covariance for PnP |
| [`ransac.py`](src/vo/motion/stereo/estimators/ransac.py) | Mahalanobis distance `rᵀΣ⁻¹r`, whitening | covariance-aware inlier test with no pixel threshold |
| [`pnp.py`](src/vo/motion/stereo/estimators/pnp.py), [`pnp_ransac.py`](src/vo/motion/stereo/estimators/pnp_ransac.py) | PnP (OpenCV: SQPnP, EPnP, Levenberg–Marquardt), weighted nonlinear least squares | bonus, also tested (OpenCV, not written from scratch): 3D-2D alternative; the weighted version whitens the reprojection residuals |
| [`pose_uncertainty.py`](src/vo/motion/stereo/pose_uncertainty.py) | normal equations `JᵀWJ`, eigendecomposition | per pair and estimator, in `records.csv` (medians in `summary.csv`, NaN for failsafe pairs): 6×6 pose covariance `(JᵀWJ)⁻¹` as `rot_std_deg`, `trans_std_m`, worst-axis std `rot_std_max_deg`, `trans_std_max_m` and anisotropy `rot_aniso`, `trans_aniso`; `chi2_dof`, the residuals against the noise model (about 1 if it is right); `geom_l2_l1`, `geom_l3_l1`, eigenvalue ratios of the point scatter (small = flat or line-like geometry); `z_R`, `z_t`, true error divided by predicted std (about 1 if honest) |
| [`trajectory.py`](src/vo/evaluation/trajectory.py), [`metrics.py`](src/vo/evaluation/metrics.py) | SE(3) composition, matrix logarithm | chaining relative poses, rotation error `‖log(R R_gtᵀ)‖`, translation error |
| [`fallback.py`](src/vo/motion/stereo/fallback.py) | SE(3) composition | a failed pair is replaced by the previous motion, or composed from two shorter pairs |

The central question (what the singular values say about reliability) is answered by tracking, for every pair and estimator,
the singular values of `H`, the uncertainty of the pose and how well the predicted uncertainty matches the real error;
these columns are in `records.csv` and `summary.csv`.

## Layout

```
src/vo/
  data/         camera model, UZH-FPV loader, synthetic scenes, sequence difficulty table
  features/     base classes + extractors/ and matchers/ + matches cache (TODO)
  motion/       epipolar filtering, triangulation
    stereo/     point uncertainty, sensitivity, pose uncertainty, failsafe, pipeline
      estimators/  arun, weighted, ransac / ransac_weighted, pnp_weighted, ransac_pnp / ransac_pnp_weighted
  evaluation/   metrics, trajectory, plots, failure plots, synthetic check
  cli.py        vo estimate | plot | art | synthetic | list
data/           dataset, matches and results
notebooks/      experiments
tests/          pytest tests
```

## Adding a new method

Subclass the base class (`FeatureExtractor` or `FeatureMatcher`) in a new file in the matching folder and
register it with `@extractors.register("name")` or `@matchers.register("name")`. Import the new module in
that folder's `__init__.py`. It can then be created with `extractors.create("name")` or
`matchers.create("name")`.
Motion estimators work the same way: `stereo_estimators` (3D-3D), `pnp_estimators` (3D-2D), see `motion/stereo/estimators/base.py`. A registered name appears in `--estimator` and `vo list` automatically.

## Data

Download the sequences and calibrations from the [UZH-FPV dataset page](https://fpv.ifi.uzh.ch/datasets/) (the Snapdragon `*_with_gt` sequences and the `*_calib_snapdragon` folders)
and unpack them next to each other, for example `data/The UZH FPV Dataset/indoor_forward_3_snapdragon_with_gt/` and `data/The UZH FPV Dataset/indoor_forward_calib_snapdragon/`.
Sequences without ground truth can be loaded, but their errors are NaN. The CLI and notebooks use `data/The UZH FPV Dataset/` by default. For `make estimate`, set `DATA_ROOT`
to use a different location. The [team Drive](https://drive.google.com/drive/folders/1387Y6vx0V5gaX76389Se8x_WXD4yq8U5?usp=drive_link)
also hosts dataset files. The loader reads both camera and camera–IMU YAML files.

Left and right frames are paired by timestamp: `indoor_45_2` has one wrong left timestamp and the files of
`indoor_forward_10` are shifted by one row.
