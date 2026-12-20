import numpy as np

from vo.evaluation.metrics import translation_angle
from vo.evaluation.trajectory import chain


def test_forward_motion_is_chained_into_a_straight_path():
    R, t = np.eye(3), np.array([0.0, 0.0, -1.0])  # the camera moves 1 m forward, the points shift the other way
    frames, poses = chain([(0, 4, R, t), (4, 8, R, t), (8, 12, R, t)], np.eye(4))
    np.testing.assert_array_equal(frames, [0, 4, 8, 12])
    np.testing.assert_allclose(poses[:, :3, 3], [[0, 0, 0], [0, 0, 1], [0, 0, 2], [0, 0, 3]], atol=1e-12)


def test_chain_stops_at_a_gap():
    R, t = np.eye(3), np.array([0.0, 0.0, -1.0])
    frames, poses = chain([(0, 4, R, t), (8, 12, R, t)], np.eye(4))
    np.testing.assert_array_equal(frames, [0, 4])
    assert len(poses) == 2


def test_translation_angle():
    assert np.isclose(translation_angle([1, 0, 0], [0, 2, 0]), 90.0)
    assert np.isclose(translation_angle([1, 0, 0], [3, 0, 0]), 0.0)
    assert np.isclose(translation_angle([1, 0, 0], [0, 0.001, 0]), 90.0)
    assert np.isnan(translation_angle([1, 0, 0], [0, 0, 0]))
