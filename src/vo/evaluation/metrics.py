"""Error measures and timing."""

# TODO: rotation_error(R, R_gt) = arccos((trace(R^T R_gt) - 1) / 2), degrees, clip argument
# TODO: translation_error(t, t_gt): norm of the difference in meters
# TODO: relative_translation_error: divided by |t_gt|, undefined (NaN) when the motion is close to zero
# TODO: summaries: median, 90th percentile, failure count
# TODO: Timer context manager
