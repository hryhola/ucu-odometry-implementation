"""Linear (DLT) two-view triangulation."""

# TODO: triangulate(x_l, x_r, R_s, t_s) -> points (N,3) in the left camera frame, meters, and singular values (N,4)
#       calibrated coordinates; X_r = R_s X_l + t_s comes from calibration and is never estimated
# TODO: per point build the 4x4 D (rows u*p3 - p1, v*p3 - p2 for both cameras), solution = last right singular vector
# TODO: flag invalid points: homogeneous coordinate close to 0, negative depth in either camera, depth above max_depth
# TODO: D X = 0 minimizes an algebraic error, not pixel error; keep row scaling explicit so it can be tested
