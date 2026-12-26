import numpy as np
import pytest

from m8_convlstm.pscs import pscs_frame_levels, pscs_step_levels

ENTRY = {"classes": [["Normal", 1, 10], ["Abnormal", 11, 14], ["Normal", 15, 20]]}


def test_levels_are_one_based_and_inclusive():
    levels = pscs_frame_levels(ENTRY)
    assert len(levels) == 20
    assert levels[9] == 0 and levels[10] == 2      # frame 10 normal, frame 11 abnormal
    assert levels[13] == 2 and levels[14] == 0     # frame 14 abnormal, frame 15 normal
    assert (levels == 2).sum() == 4


def test_gap_is_ignored():
    levels = pscs_frame_levels({"classes": [["Normal", 1, 3], ["Abnormal", 6, 8]]})
    assert list(levels[3:5]) == [-1, -1]


def test_overlap_and_unknown_class_are_rejected():
    with pytest.raises(ValueError):
        pscs_frame_levels({"classes": [["Normal", 1, 5], ["Abnormal", 5, 8]]})
    with pytest.raises(ValueError):
        pscs_frame_levels({"classes": [["Walking", 1, 5]]})
    with pytest.raises(ValueError):
        pscs_frame_levels({"classes": [["Normal", 0, 5]]})


def test_step_levels_use_the_source_frame():
    # 0-based source frames 0, 6, 12, 18, 99 (past the end: last label)
    steps = pscs_step_levels(ENTRY, [0, 6, 12, 18, 99])
    assert list(steps) == [0, 0, 2, 0, 0]
