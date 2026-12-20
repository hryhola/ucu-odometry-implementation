"""Failsafe for a pair without an estimate: repeat the previous motion, or compose the motions of its two halves."""

import cv2
import numpy as np

from vo.datatypes import EstimationResult

ESTIMATION_ERRORS = (ValueError, np.linalg.LinAlgError, cv2.error)


def repeat(previous: EstimationResult | None) -> EstimationResult:
    """The previous pair's motion again (no motion if there is none yet)."""
    R, t = (np.eye(3), np.zeros(3)) if previous is None else (previous.R, previous.t)
    return EstimationResult(R=R, t=t, diagnostics={"residuals": np.full(1, np.nan)})


def compose(first: EstimationResult, second: EstimationResult) -> EstimationResult:
    """Motion i -> k from i -> j (first) and j -> k (second), X_k = R2 (R1 X_i + t1) + t2."""
    return EstimationResult(
        R=second.R @ first.R, t=second.R @ first.t + second.t, diagnostics={"residuals": np.full(1, np.nan)}
    )


def estimate_split(estimate, i: int, j: int) -> tuple[EstimationResult, int]:
    """Motion i -> j from the halves i -> m and m -> j (each halved again if it fails); returns it and the number of sub-pairs used."""
    m = (i + j) // 2
    parts = []
    for a, b in ((i, m), (m, j)):
        try:
            parts.append((estimate(a, b), 1))
        except ESTIMATION_ERRORS:
            if b - a < 2:
                raise
            parts.append(estimate_split(estimate, a, b))
    return compose(parts[0][0], parts[1][0]), parts[0][1] + parts[1][1]
