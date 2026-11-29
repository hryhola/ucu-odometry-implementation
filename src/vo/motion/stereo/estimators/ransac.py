"""RANSAC for 3D-3D motion."""

# TODO: Ransac(StereoEstimator) wrapping an inner estimator used for the final re-estimation from inliers
# TODO: register 'ransac' (final fit: arun) and 'ransac_weighted' (final fit: weighted), so the effects
#       of weighting and outlier removal can be separated; minimal samples always use unweighted arun
# TODO: take rng (from config.make_rng) in __init__, never use the global numpy RNG
# TODO: sample size 3, adaptive K = ln(1-p)/ln(1-w^3) with a maximum; reject nearly collinear samples
# TODO: inlier test: reprojection error in the left image of frame j (calibrated coords * focal length -> pixels), positive depth
