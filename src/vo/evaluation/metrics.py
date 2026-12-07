"""Error measures and timing."""

import numpy as np
import time

def rotation_error(R_estimated, R_true):
    R_estimated = np.asanyarray(R_estimated)
    R_true = np.asanyarray(R_true)

    relative_R = R_estimated.T @ R_true

    cos_angle = (np.trace(relative_R) - 1) / 2
    cos_angle = np.clip(cos_angle, -1.0, 1.0)

    return float(np.degrees(np.arccos(cos_angle)))


def translation_error(t_estimated, t_true):
    t_estimated = np.asarray(t_estimated, dtype=float)
    t_true = np.asarray(t_true, dtype=float)

    return float(np.linalg.norm(t_estimated - t_true))


def relative_translation_error(t_estimated, t_true):
    t_true = np.asanyarray(t_true, dtype=float)

    magnitude = np.linalg.norm(t_true)

    if magnitude < 1e-12:
        return float("nan")

    return translation_error(t_estimated, t_true) / magnitude

# TODO: summaries: median, 90th percentile, failure count

class Timer:
    def __init__(self):
        self.elapsed = None

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.elapsed = time.perf_counter() - self.start
