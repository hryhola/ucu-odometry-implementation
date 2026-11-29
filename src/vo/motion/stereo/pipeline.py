"""Relative motion with metric scale from two stereo frames."""

# TODO: estimate_motion(StereoMatches (undistorted), StereoCalibration, estimator) -> EstimationResult
# TODO: triangulate frame i and frame j (motion.triangulation), keep points valid in both, report how many were dropped
# TODO: attach point covariances (motion.stereo.uncertainty) and left-camera observations of frame j -> Correspondences3D
# TODO: convention: X_j = R X_i + t (maps points from frame i to frame j; camera motion is the inverse)
