"""Epipolar geometry of the calibrated stereo rig: filters left-right matches before triangulation."""


import numpy as np

def essential_matrix(R_s: np.ndarray, t_s: np.ndarray) -> np.ndarray:
    "Building essential matrix from rotation and translation in calibration files of UZH-FPV"
    tx, ty, tz = t_s.ravel()

    t_skew = np.array([
        [  0, -tz,  ty],
        [ tz,   0, -tx],
        [-ty,  tx,   0]
    ]) 

    return t_skew @ R_s

def epipolar_error(x_l: np.ndarray, x_r: np.ndarray, R_s: np.ndarray, t_s: np.ndarray) -> np.ndarray:
    """(N,2), (N,2) matched points -> (N,) distance from each right point to the epipolar line of its left point."""
    E = essential_matrix(R_s, t_s)
    ones = np.ones((len(x_l), 1))
    p_l = np.hstack([x_l, ones])
    p_r = np.hstack([x_r, ones])

    lines = p_l @ E.T  # one line (a, b, c) per point: a*x + b*y + c = 0
    return np.abs(np.sum(p_r * lines, axis=1)) / np.hypot(lines[:, 0], lines[:, 1])

def pair_depths(
    x_l: np.ndarray, x_r: np.ndarray, R_s: np.ndarray, t_s: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Depths (N,), (N,) of matched points in the left and right cameras."""
    ones = np.ones((len(x_l), 1))
    ray_l = np.hstack([x_l, ones]) @ R_s.T  # left rays rotated into the right camera
    p_r = np.hstack([x_r, ones])

    # Z_r * p_r = Z_l * ray_l + t_s, the cross product with p_r removes Z_r
    a = np.cross(p_r, ray_l)
    b = np.cross(p_r, np.ravel(t_s))
    z_l = -np.sum(a * b, axis=1) / np.maximum(np.sum(a * a, axis=1), 1e-18)  # parallel rays give 0
    z_r = z_l * ray_l[:, 2] + np.ravel(t_s)[2]
    return z_l, z_r


def epipolar_filter(
    x_l: np.ndarray, x_r: np.ndarray, R_s: np.ndarray, t_s: np.ndarray, max_error: float = 2 / 275,
    return_error: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Mask (N,) of pairs within max_error of the epipolar line and in front of both cameras, optionally with errors."""
    z_l, z_r = pair_depths(x_l, x_r, R_s, t_s)
    error = epipolar_error(x_l, x_r, R_s, t_s)
    mask = (error <= max_error) & (z_l > 0) & (z_r > 0)
    return (mask, error) if return_error else mask
