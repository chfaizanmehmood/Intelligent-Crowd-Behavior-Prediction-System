"""Checks of the counting measurement with made-up numbers (no YOLO, no dataset)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mall_counting import count_errors, matched  # noqa: E402


def test_errors_do_not_cancel_out():
    e = count_errors([10, 10], [8, 12])
    assert e["mae"] == 2 and e["rmse"] == 2 and e["bias"] == 0 and e["found_share"] == 1


def test_undercounting_has_a_negative_bias():
    e = count_errors([10, 20], [5, 10])
    assert e["bias"] == -7.5 and e["found_share"] == 0.5 and e["correlation"] == pytest.approx(1)


def test_one_box_counts_for_one_person_only():
    assert matched([(5, 1), (6, 1)], [(0, 0, 10, 20)]) == 1


def test_box_elsewhere_is_not_a_match():
    assert matched([(50, 50)], [(0, 0, 10, 20)]) == 0 and matched([(5, 5)], []) == 0


def test_each_person_gets_the_own_box():
    assert matched([(5, 0), (15, 0)], [(0, 0, 14, 20), (8, 0, 22, 20)]) == 2
