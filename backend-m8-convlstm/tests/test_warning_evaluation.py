"""Synthetic event boundaries for measuring warning time."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from test_warning_time import episodes


def test_warn_once_before_onset_and_count_unmatched_alarms():
    truth = np.zeros(60, bool)
    truth[30:36] = True
    scores = np.zeros(55)
    scores[[0, 1, 15, 16, 18, 25, 36]] = .8
    # At t=5 and 41 false, t=20 warns 5 seconds ahead. t=23 duplicates, t=30 is late.
    assert episodes(truth, scores, 5) == (1, [5.], 2, 22.5)


def test_late_calls_and_incomplete_end_do_not_create_early_warning():
    truth = np.zeros(40, bool)
    truth[15:20] = True
    scores = np.zeros(40)
    scores[[15, 39]] = 1
    assert episodes(truth, scores, 0) == (1, [], 0, 15.)
