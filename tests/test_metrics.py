import numpy as np
from vo.evaluation.metrics import (
    translation_error,
    relative_translation_error,
    rotation_error,
    Timer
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



def test_timer():
    with Timer() as timer:
        sum(range(1000))

    assert timer.elapsed is not None
    assert timer.elapsed >= 0


def test_timer_exception():
    try:
        with Timer() as timer:
            raise ValueError("test")
    except ValueError:
        pass

    assert timer.elapsed is not None
    assert timer.elapsed >= 0


def test_sequence_info_follows_the_dataset_page():
    from vo.data.sequences import sequence_info

    assert sequence_info("indoor_forward_7") == dict(environment="indoor", camera="forward", difficulty="hard")
    assert sequence_info("outdoor_45_1") == dict(environment="outdoor", camera="45_down", difficulty="medium")
    assert sequence_info("indoor_45_8")["difficulty"] == "unknown"
    assert sequence_info("something")["camera"] == "unknown"


def test_summary_has_groups_by_difficulty_camera_and_environment():
    from vo.evaluation.metrics import summarize

    def row(sequence, e_R):
        return dict(sequence=sequence, estimator="arun", e_R=e_R, e_t=0.1, e_t_rel=0.1, n_inliers=8, n_triangulated=10, margin=1.0, time=0.01, substeps=1)

    rows = [row("indoor_forward_3", 1.0), row("indoor_forward_9", 3.0), row("indoor_forward_7", 10.0), row("outdoor_45_1", 5.0)]
    summary = {r["sequence"]: r for r in summarize(rows, [])}
    assert summary["indoor_forward_3"]["difficulty"] == "easy" and summary["indoor_forward_3"]["camera"] == "forward"
    assert summary["difficulty=easy"]["pairs"] == 2 and summary["difficulty=easy"]["e_R_median"] == 2.0
    assert summary["difficulty=easy"]["camera"] == "any"
    assert summary["camera=45_down"]["pairs"] == 1 and summary["environment=indoor"]["pairs"] == 3
    assert summary["all"]["pairs"] == 4 and summary["all"]["difficulty"] == "any"


def test_makefile_presets_match_the_difficulty_table():
    import re
    from pathlib import Path

    from vo.data.sequences import DIFFICULTY

    makefile = Path(__file__).parent.parent / "Makefile"
    presets = {level: set(names.split()) for level, names in re.findall(r"^SEQS_(\w+)\s*\?=\s*(.*)$", makefile.read_text(), re.M)}
    assert presets == {level: {n for n, d in DIFFICULTY.items() if d == level} for level in ("easy", "medium", "hard")}
