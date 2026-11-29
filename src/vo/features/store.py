"""Cache matches so all estimators run on identical input."""

# TODO: file layout: data/matches/<run-id>/<sequence>/<extractor>_<matcher>_step<k>.npz, run-id = UTC timestamp like 20261122T141600Z
# TODO: use StereoMatches from vo.datatypes (four pixel positions per point)
# TODO: store RAW pixel coordinates (not undistorted): the cache stays independent of the camera calibration,
#       undistortion is done later in `estimate`
# TODO: save_matches(path, sequence, matches, meta); meta includes seed and extractor/matcher params
# TODO: load_matches(path) -> sequence, matches, meta
