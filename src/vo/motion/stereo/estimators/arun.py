"""Rigid alignment of two 3D point sets via SVD (Arun et al. 1987, determinant correction as in Kabsch/Umeyama)."""

# TODO: align(P, Q, w) -> R, t, singular values, d: shared solver, min sum w |q - R p - t|^2, R in SO(3)
# TODO:   weighted centroids p_c, q_c; H = sum w (p - p_c)(q - q_c)^T = U S V^T
# TODO:   d = det(V U^T); R = V diag(1, 1, d) U^T; t = q_c - R p_c
# TODO:   fail clearly on fewer than 3 points or when s2 + d*s3 is numerically zero (motion.stereo.sensitivity)
# TODO: @STEREO_ESTIMATORS.register('arun') Arun(StereoEstimator): align with equal weights on all points
