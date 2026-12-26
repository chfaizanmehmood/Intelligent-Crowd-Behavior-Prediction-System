import numpy as np
import pytest

from m10_alerts.alerts import AlertConfig, generate_alerts

H = [0, 1, 3, 5]


def lv(rows):
    return np.array(rows)


def kinds(alerts):
    return [(a["kind"], a["level"]) for a in alerts]


def test_current_alert_when_level_rises_and_cleared_when_back_to_safe():
    levels = lv([[0, 0, 0, 0], [1, 1, 1, 1], [1, 1, 1, 1], [0, 0, 0, 0]])
    a = generate_alerts([0, 1, 2, 3], levels, H, AlertConfig(min_predicted_level=2))
    assert kinds(a) == [("current", 1), ("cleared", 0)]
    assert a[0]["time_s"] == 1 and a[1]["time_s"] == 3


def test_no_alert_when_everything_is_safe():
    assert generate_alerts(np.arange(5), np.zeros((5, 4), int), H) == []


def test_predicted_alert_comes_before_the_current_one():
    levels = lv([[0, 0, 0, 0], [0, 0, 2, 2], [0, 2, 2, 2], [2, 2, 2, 2]])
    a = generate_alerts([0, 1, 2, 3], levels, H)
    assert kinds(a) == [("predicted", 2), ("current", 2)]
    assert a[0]["horizon_s"] == 3 and a[0]["time_s"] == 1 and a[1]["time_s"] == 3


def test_predicted_alert_is_not_repeated_while_the_warning_stays_open():
    levels = lv([[0, 0, 2, 2]] * 6)
    assert len(generate_alerts(np.arange(6) * 5.0, levels, H, AlertConfig(cooldown_s=0))) == 1


def test_cooldown_blocks_repeat_but_escalation_passes():
    levels = lv([[0] * 4, [1] * 4, [0] * 4, [1] * 4, [2] * 4])
    a = generate_alerts([0, 1, 2, 3, 4], levels, H, AlertConfig(cooldown_s=10))
    current = [(x["time_s"], x["level"]) for x in a if x["kind"] == "current"]
    assert current == [(1, 1), (4, 2)]       # the second Warning at t=3 is suppressed, Dangerous at t=4 is not


def test_alert_after_cooldown_has_passed():
    levels = lv([[0] * 4, [1] * 4, [0] * 4, [1] * 4])
    a = generate_alerts([0, 1, 2, 30], levels, H, AlertConfig(cooldown_s=10))
    assert [x["time_s"] for x in a if x["kind"] == "current"] == [1, 30]


def test_bad_inputs():
    with pytest.raises(ValueError):
        generate_alerts([0, 1], np.zeros((3, 4), int), H)
    with pytest.raises(ValueError):
        generate_alerts([0, 1], np.zeros((2, 4), int), [1, 2, 3, 4])
    with pytest.raises(ValueError):
        generate_alerts([1, 0], np.zeros((2, 4), int), H)
    with pytest.raises(ValueError):
        AlertConfig(cooldown_s=-1)


def test_a_held_level_gives_only_one_current_alert():
    levels = lv([[0] * 4] + [[1] * 4] * 5)
    a = generate_alerts(np.arange(6), levels, H, AlertConfig(cooldown_s=0))
    assert kinds(a) == [("current", 1)]
