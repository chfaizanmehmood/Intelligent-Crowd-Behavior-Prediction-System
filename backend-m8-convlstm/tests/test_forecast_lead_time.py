"""Rules used to count early warnings and false alarms."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import forecast_lead_time as lt  # noqa: E402


def run(danger_at, alarm_from=None, alarm_to=None, seconds=260):
    truth = np.zeros(seconds); e = np.arange(29, seconds, 2)
    if danger_at is not None: truth[danger_at:] = 5
    a = np.zeros(len(e))
    if alarm_from is not None: a[(e >= alarm_from) & (e < alarm_to)] = 9
    return dict(truth=truth, e=e, m=a)


def test_onset_needs_three_seconds():
    t = np.zeros(50); t[10:12] = 5; assert lt.onset(t) is None
    t[20:30] = 5; assert lt.onset(t) == 20


def test_lead_is_time_from_second_alarm_step_to_danger():
    leads, false, _ = lt.judge([run(150, 109, 260)], "m", 4)
    assert leads.tolist() == [39] and false == 0        # above the level at 109, confirmed at 111


def test_alarm_after_the_danger_does_not_count():
    leads, false, _ = lt.judge([run(150, 151, 260)], "m", 4)
    assert np.isnan(leads[0]) and false == 0


def test_false_alarms_are_counted_in_safe_and_in_dangerous_runs():
    assert lt.judge([run(None, 60, 80)], "m", 4)[1] == 1
    assert lt.judge([run(200, 60, 80)], "m", 4)[1] == 1  # 140 s before the danger: too early to be right


def test_run_that_is_dangerous_before_the_memory_is_full_is_left_out():
    leads, _, minutes = lt.judge([run(35, 31, 60)], "m", 4)
    assert len(leads) == 0 and minutes == pytest.approx(0)
