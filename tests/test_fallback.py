import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from vo.datatypes import EstimationResult
from vo.motion.stereo.fallback import compose, estimate_split, repeat


def motion(i, j):
    """Known motion X_j = R X_i + t of a camera that turns and moves a little every frame."""
    R = Rotation.from_rotvec([0.0, 0.02 * (j - i), 0.0]).as_matrix()
    return EstimationResult(R=R, t=np.array([0.1 * (j - i), 0.01 * (j - i), -0.05 * (j - i)]))


def test_compose_chains_two_motions():
    a, b = motion(0, 1), motion(1, 3)
    c = compose(a, b)
    X = np.array([1.0, 2.0, 5.0])
    np.testing.assert_allclose(c.R @ X + c.t, b.R @ (a.R @ X + a.t) + b.t)


def test_pair_is_split_until_the_parts_work():
    calls = []

    def estimate(i, j):
        calls.append((i, j))
        if j - i > 1:
            raise ValueError("no consensus")
        return motion(i, j)

    result, parts = estimate_split(estimate, 0, 4)
    assert parts == 4 and calls == [(0, 2), (0, 1), (1, 2), (2, 4), (2, 3), (3, 4)]
    np.testing.assert_allclose(result.t, compose(compose(motion(0, 1), motion(1, 2)), compose(motion(2, 3), motion(3, 4))).t)


def test_a_working_half_is_not_split():
    def estimate(i, j):
        if (i, j) == (2, 4):
            raise ValueError("no consensus")
        return motion(i, j)

    _, parts = estimate_split(estimate, 0, 4)
    assert parts == 3


def test_step_one_failure_is_raised():
    def estimate(i, j):
        raise ValueError("no consensus")

    with pytest.raises(ValueError):
        estimate_split(estimate, 0, 2)


def test_repeat_reuses_the_previous_motion_or_stays_put():
    a = motion(0, 1)
    again = repeat(a)
    np.testing.assert_array_equal(again.R, a.R)
    np.testing.assert_array_equal(again.t, a.t)
    first = repeat(None)
    np.testing.assert_array_equal(first.R, np.eye(3))
    np.testing.assert_array_equal(first.t, np.zeros(3))
