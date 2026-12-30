"""Checks of the real-people forecast test, with SYNTHETIC numbers."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import forecast_real as fr  # noqa: E402


def test_one_walking_person_stays_one_person_and_moves_right():
    rows = np.array([[0, 480 + 38.4 * k, 540, 20 * k] for k in range(20)], float)   # 48 px per second
    m = fr.paths_to_maps(rows, 15)
    assert m[1:14, 0].sum((1, 2)) == pytest.approx(1, abs=.01)
    cell = np.unravel_index(m[5, 0].argmax(), (9, 16))
    assert m[5, 1][cell] == pytest.approx(48 / 1920 / 5, rel=.2) and abs(m[5, 2][cell]) < 1e-6


def test_movement_uses_the_past_only():
    a = np.array([[0, 100 + (300 if k > 8 else 0) * (k - 8), 500, 20 * k] for k in range(14)], float); b = a.copy(); b[9:, 1] = 100
    assert np.array_equal(fr.paths_to_maps(a, 10)[:6], fr.paths_to_maps(b, 10)[:6])


def test_busiest_block():
    m = np.zeros((9, 16)); m[4, 4] = 3; m[5, 5] = 2; m[0, 15] = 4
    assert fr.busiest(m) == 5


@pytest.mark.parametrize("fold", range(4))
def test_no_test_second_is_seen_in_training(fold):
    p = fr.parts(4000, fold); used = {}
    for k, spans in p.items():
        e = fr.ends(spans); used[k] = {s for i in e for s in (i - 29, i, i + 60 + fr.AFTER)}
        assert all(any(a <= s < z for a, z in spans) for s in used[k])
    assert not used["test"] & used["train"] and not used["test"] & used["stop"] and not used["train"] & used["stop"]
    assert not any(a < z2 and a2 < z for a, z in p["test"] for a2, z2 in p["train"] + p["stop"])


def test_every_block_is_tested_once():
    assert sorted(fr.parts(4000, f)["test"][0] for f in range(4)) == [(0, 1000), (1000, 2000), (2000, 3000), (3000, 4000)]


def test_warning_time_and_false_alarm():
    truth = np.zeros(300); truth[200:220] = 10; e = np.arange(29, 238); score = np.zeros(len(e))
    score[(e >= 170) & (e < 210)] = 10; score[(e >= 60) & (e < 65)] = 10
    lead, false, quiet = fr.lead_times(e, score, 5, truth, 5)
    assert lead.tolist() == [29] and false == 4            # one second is lost each time: two in a row are needed
    assert quiet == len(range(29, 140)) + len(range(220, 238))


def test_an_alarm_that_stopped_before_the_start_does_not_count():
    truth = np.zeros(300); truth[200:220] = 10; e = np.arange(29, 238); score = np.where((e >= 170) & (e < 190), 10, 0)
    assert fr.lead_times(e, score, 5, truth, 5)[0].tolist() == [0]


def test_an_alarm_that_never_stops_is_wrong_all_the_quiet_time():
    truth = np.zeros(300); truth[200:220] = 10; e = np.arange(29, 238)
    lead, false, quiet = fr.lead_times(e, np.full(len(e), 10.0), 5, truth, 5)
    assert lead.tolist() == [60] and false == quiet - 1
