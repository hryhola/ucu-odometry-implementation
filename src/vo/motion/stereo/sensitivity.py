"""How reliable is R for a given point geometry."""

# TODO: uniqueness_margin(S, d) -> s2 + d * s3 from the singular values of H and d = det(V U^T)
# TODO: predicted_rotation_cov(Q_centred, tau3d) -> (3,3): 2 tau3d^2 (tr(C) I - C)^-1, C = Q^T Q (SUM, not mean)
#       Q: TRUE centred points in frame j, (N,3); error convention R_hat = exp([dtheta]x) R
#       valid only for small, independent, isotropic noise with equal tau3d in both point sets, equal weights
# TODO: empirical_rotation_cov(R_hats, R_true) -> (3,3) from Monte Carlo trials, for the prediction vs measurement test
