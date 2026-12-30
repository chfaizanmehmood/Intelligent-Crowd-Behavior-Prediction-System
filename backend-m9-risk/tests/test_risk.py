import numpy as np
import pytest

from m9_risk.risk import RiskConfig, assess, raw_levels, risk_score, stabilise


def probs(*rows):
    return np.array([[list(r) for r in row] for row in rows], dtype=float)


def test_score_formula():
    p = probs([(0.2, 0.4, 0.4)])
    assert risk_score(p)[0, 0] == pytest.approx(0.4 + 0.5 * 0.4)


def test_raw_level_boundaries_are_inclusive():
    c = RiskConfig(0.3, 0.6)
    assert list(raw_levels(np.array([0.299, 0.3, 0.599, 0.6]), c)) == [0, 1, 1, 2]


def test_bad_probabilities_rejected():
    for bad in (np.zeros((2, 3)), np.full((1, 1, 3), 0.5), np.array([[[np.nan, 0.5, 0.5]]]), np.array([[[1.2, -0.2, 0.0]]])):
        with pytest.raises(ValueError):
            risk_score(bad)


def test_bad_config_rejected():
    with pytest.raises(ValueError):
        RiskConfig(0.7, 0.6)
    with pytest.raises(ValueError):
        RiskConfig(rise_steps=0)


def test_single_spike_is_removed_and_sustained_rise_is_kept():
    c = RiskConfig(rise_steps=3, fall_steps=3)
    assert list(stabilise(np.array([0, 0, 2, 0, 0, 0]), c)) == [0] * 6
    assert list(stabilise(np.array([0, 2, 2, 2, 2]), c)) == [0, 0, 0, 2, 2]


def test_fall_needs_to_hold_and_goes_to_the_highest_recent_level():
    c = RiskConfig(rise_steps=1, fall_steps=3)
    out = stabilise(np.array([2, 2, 0, 0, 2, 0, 0, 0]), c)
    assert list(out) == [2, 2, 2, 2, 2, 2, 2, 0]
    assert list(stabilise(np.array([2, 1, 0, 0]), c)) == [2, 2, 2, 1]  # drops step by step, not straight to Safe


def test_assess_shapes_and_future_horizons_independent():
    p = np.zeros((10, 2, 3)); p[:, :, 0] = 1
    p[4:, 1] = (0.0, 0.0, 1.0)              # only the future head sees danger
    r = assess(p, RiskConfig(rise_steps=2, fall_steps=2))
    assert r["level"].shape == (10, 2) and r["score"].shape == (10, 2)
    assert r["level"][:, 0].max() == 0 and r["level"][-1, 1] == 2 and r["level"][4, 1] == 0


def test_rise_goes_to_the_lowest_level_that_held():
    c = RiskConfig(rise_steps=3, fall_steps=3)
    assert list(stabilise(np.array([0, 1, 2, 2]), c)) == [0, 0, 0, 1]   # Dangerous has only held 2 steps
