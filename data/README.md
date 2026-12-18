# UZH-FPV stereo data

The CLI and all three notebooks use `data/The UZH FPV Dataset/` by default. Paths below are relative to the implementation repository. Git tracks this README and ignores the downloaded data and generated results.

## Folder layout

```text
data/
├── README.md
├── The UZH FPV Dataset/
│   ├── indoor_forward_3_snapdragon_with_gt/
│   ├── indoor_forward_7_snapdragon_with_gt/
│   ├── indoor_forward_calib_snapdragon/
│   ├── outdoor_forward_1_snapdragon_with_gt/
│   ├── outdoor_forward_3_snapdragon_with_gt/
│   └── outdoor_forward_calib_snapdragon/
└── results/                       # created by make estimate
```

## Downloads

The four [UZH-FPV](https://fpv.ifi.uzh.ch/datasets/) Snapdragon sequences include ground truth. Each indoor sequence uses the same indoor calibration, and both outdoor sequences share the outdoor calibration.

| Sequence ZIP | PNGs (both cameras) | Stereo frames with ground truth | Motion pairs at step 4 |
|---|---:|---:|---:|
| [indoor_forward_3](https://download.ifi.uzh.ch/rpg/web/datasets/uzh-fpv-newer-versions/v3/indoor_forward_3_snapdragon_with_gt.zip) | 5,104 | 1,333 | 333 |
| [indoor_forward_7](https://download.ifi.uzh.ch/rpg/web/datasets/uzh-fpv-newer-versions/v3/indoor_forward_7_snapdragon_with_gt.zip) | 6,354 | 1,734 | 433 |
| [outdoor_forward_1](https://download.ifi.uzh.ch/rpg/web/datasets/uzh-fpv-newer-versions/v3/outdoor_forward_1_snapdragon_with_gt.zip) | 4,780 | 1,165 | 291 |
| [outdoor_forward_3](https://download.ifi.uzh.ch/rpg/web/datasets/uzh-fpv-newer-versions/v3/outdoor_forward_3_snapdragon_with_gt.zip) | 6,974 | 2,224 | 555 |
| **Total** | **23,212** | **6,456** | **1,612** |

Under `data/The UZH FPV Dataset/`, extract each sequence into a directory named after its ZIP without the extension, such as `indoor_forward_3_snapdragon_with_gt/`. Each directory should contain `img/`, `left_images.txt`, `right_images.txt` and `groundtruth.txt`.

Extract the [indoor calibration](https://download.ifi.uzh.ch/rpg/web/datasets/uzh-fpv/calib/indoor_forward_calib_snapdragon.zip) and [outdoor calibration](https://download.ifi.uzh.ch/rpg/web/datasets/uzh-fpv/calib/outdoor_forward_calib_snapdragon.zip) ZIPs directly into the dataset root. They already contain `indoor_forward_calib_snapdragon/` and `outdoor_forward_calib_snapdragon/`. Keep all six directories side by side.

## Repeating the stereo experiments

Run from the implementation repository root after [setup](../README.md#setup). These commands use Apple MPS. Add `DEVICE=auto` for automatic device selection.

```sh
# Section 4.1, 77 motion pairs
make estimate SEQS=outdoor_forward_1 STEP=15 TOP_K=4096 MAX_DEPTH=100 RANSAC_THRESHOLD=20 SEED=42 PLOTS=0

# Section 4.2, all four sequences
make estimate STEP=4 TOP_K=4096 MAX_DEPTH=100 RANSAC_THRESHOLD=20 SEED=42
```

The Makefile defaults to a 50 m depth limit and a RANSAC threshold of 150. The commands above use 100 m and 20 for comparison with [the recorded experiments](../ransac_failure.md). Each run saves its settings in `config.json`, measurements in `metrics/` and plots in `figs/` under `data/results/<run-id>/`.

## Verification on 18 December 2026

All six archives passed checksum checks during extraction. All three notebooks ran with plots offscreen. On Apple MPS at implementation commit `7b3d9e8`, both experiments completed with zero failures across four estimators.

- **Step 15** produced 308 estimates. A second run with the same seed repeated all estimates exactly. Five of the eight medians matched §4.1 at the reported precision.
- **Step 4** produced 6,448 estimates. At the precision of §4.2, 57 of 80 values matched at 100 m, compared with 29 at 50 m. At 100 m, all medians were within 0.07° and 0.01 m of the reported values. The largest discrepancy was the 90th-percentile RANSAC rotation error on `indoor_forward_3` (68.07° in the rerun, 83.08° in §4.2).

The original run configuration is missing from the repository. The 100 m limit is the closer of the two settings tested. The original depth limit remains unconfirmed.
