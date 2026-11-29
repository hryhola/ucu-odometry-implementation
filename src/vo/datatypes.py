"""Shared data structures passed between modules (no logic, only containers)."""

# TODO: use @dataclass(frozen=True, slots=True); numpy arrays inside, shapes in comments
# TODO: Features: keypoints (M,2) pixels, descriptors (M,D) or None
# TODO: StereoMatches: i, j (frame ids), left_i, right_i, left_j, right_j, each (N,2) pixels; row k is one 3D point
# TODO: StereoCalibration: left and right cameras, R_s (3,3), t_s (3,) with X_r = R_s X_l + t_s
# TODO: Correspondences3D: P, Q (N,3) meters in left frames i and j, cov_P, cov_Q (N,3,3), obs_j (N,2) calibrated left coords, focal
# TODO: EstimationResult: R, t (meters), inliers mask, diagnostics (singular values of H, d)
# TODO: SyntheticScene: StereoMatches or Correspondences3D, true R, t, true points
# TODO: PairRecord: one evaluation row (i, j, e_R, e_t, n_matches, n_triangulated, n_inliers, median_depth, singular values of H, d, time)
