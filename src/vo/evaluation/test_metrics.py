import numpy as np
from vo.evaluation.metrics import (
    translation_error,
    relative_translation_error,
    rotation_error,
)


def test_zero_translation_error():
    t = np.array([1, 2, 3])
    assert np.isclose(translation_error(t, t), 0.0)

def test_zero_ground_truth_translation():
    result = relative_translation_error(
        np.array([1, 0, 0]),
        np.array([0, 0, 0]),
    )

    assert np.isnan(result)

def test_relative_translation_error():
    assert np.isclose(
        relative_translation_error(
            np.array([3, 0, 0]),
            np.array([2, 0, 0]),
        ),
        0.5,
    )


def test_rotation_error():
    identity = np.eye(3)
    rotation_90 = np.array([
        [0, -1, 0],
        [1,  0, 0],
        [0,  0, 1],
    ])

    assert np.isclose(rotation_error(identity, identity), 0.0)
    assert np.isclose(rotation_error(rotation_90, identity), 90.0)
