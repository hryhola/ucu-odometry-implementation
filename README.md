# UCU odometry implementation

Stereo visual odometry for drone footage (UZH-FPV dataset). For each pair of stereo frames we match points
in all four images, triangulate them in both frames, and use SVD to find the rotation R and the metric
translation t that align the two 3D point sets.

**Central question:** what do the singular values tell us about the reliability of stereo motion estimates?
We compare Arun, weighted Arun, and both inside RANSAC.

> Status: in progress. Data loading, camera calibration and feature matching work. Triangulation, motion
> estimation, evaluation and the `vo` command line (and the `make` targets that call it) are still TODOs.

## Setup

Put the dataset in `data/The UZH FPV Dataset/` (it is not tracked by git), then:

```
uv sync          # create .venv and install dependencies
```

`make init` does the same and also creates data/matches, data/results, notebooks.

XFeat and LighterGlue are pulled with `torch.hub` on first use (needs internet), then cached.

## Tests

```
uv run pytest          # or: make test
```

## Usage

Open `notebooks/dataset.ipynb` with the `.venv` kernel: raw and undistorted stereo pairs, XFeat keypoints
and matches.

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
| matcher | `xfeat` | mutual nearest neighbour, `min_cossim=-1` (off) |
| matcher | `lighterglue` | for XFeat features, `min_conf=0.1` |

Matches are not filtered geometrically yet (no epipolar filter, no RANSAC).

`seq.frames(undistort=True)` returns undistorted images, only for checking the calibration visually.

## Layout

```
src/vo/
  data/         camera model, UZH-FPV loader, synthetic scenes (TODO)
  features/     base classes + extractors/ and matchers/ + matches cache (TODO)
  motion/       (TODO) shared: triangulation
    stereo/     point uncertainty, sensitivity analysis, pipeline
      estimators/  arun, weighted, ransac / ransac_weighted
  evaluation/   (TODO) metrics, trajectory, plots
data/           dataset, matches and results
notebooks/      experiments
tests/          pytest tests
```

## Adding a new method

Subclass the base class (`FeatureExtractor` or `FeatureMatcher`) in a new file in the matching folder and
register it with `@extractors.register("name")` or `@matchers.register("name")`. Import the new module in
that folder's `__init__.py`. It can then be created with `extractors.create("name")` or
`matchers.create("name")`.

## Data

Link to Google Drive with data: https://drive.google.com/drive/folders/1387Y6vx0V5gaX76389Se8x_WXD4yq8U5?usp=drive_link

Left and right frames are paired by timestamp: `indoor_45_2` has one wrong left timestamp and the files of
`indoor_forward_10` are shifted by one row.
