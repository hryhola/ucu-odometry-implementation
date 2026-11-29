"""First-order uncertainty of triangulated points."""

# TODO: point_covariance(X, R_s, t_s, tau) -> (N,3,3): tau^2 (J^T J)^-1, J (4x3) = d(projections in both cameras)/dX
#       tau = pixel noise / focal length (calibrated units)
# TODO: scalar_weights(cov_i, cov_j) -> (N,): w = 1 / (trace(cov_i) + trace(cov_j)), normalized to sum 1
# NOTE: weights come from noisy triangulated points, so they are noisy too and may introduce bias; test this
