"""opposing_flow rule version 2. Every series here is SYNTHETIC. fps = 5."""
import pytest

from m6_abnormal.config import BehaviourConfig
from m6_abnormal.services import rules

C = BehaviourConfig()
BASE, HISTORY, MIN_STEPS = 15, 10, 5  # 3 s window, 2 s history, 1 s minimum duration


def trace_for(counts, scores=None, groups=(6, 6), speeds=(0.05, 0.05), crowd=20, cells=12):
    """One region whose count series is realistic (smoothed = raw), with two strong streams."""
    n = len(counts)
    return rules.opposing_flow(
        scores or [0.9] * n, [cells] * n, [crowd] * n, [list(groups)] * n, [list(speeds)] * n,
        counts, counts, BASE, HISTORY, C.opposing_score_threshold, C.opposing_min_moving_cells,
        C.opposing_min_group_share, C.opposing_min_group_speed, C.opposing_density_ratio,
        C.opposing_min_people)


def events(trace):
    n = len(trace.score)
    return rules.build_events("opposing_flow", {"r1c1": trace}, MIN_STEPS,
                              list(range(n)), list(range(n)))[3]


RISING = [4] * 15 + [12] * 12   # quiet, then 3 x as crowded


def test_the_pre_registered_values():
    assert (C.opposing_score_threshold, C.opposing_min_moving_cells) == (0.5, 6)
    assert (C.opposing_min_group_share, C.opposing_min_group_speed) == (0.25, 0.02)
    assert (C.opposing_density_ratio, C.opposing_min_people) == (1.5, 5.0)
    assert C.opposing_min_duration_s == 1.0


@pytest.mark.parametrize("counts", [
    [3] * 40,                    # steady and sparse
    [2] * 15 + [4] * 15,         # doubled, but only 4 people
    [12] * 40,                   # many people, but not above this region's own baseline
])
def test_two_opposing_streams_without_density_rise_give_no_event(counts):
    trace = trace_for(counts)
    assert events(trace) == [] and not any(trace.met)


def test_two_strong_streams_in_a_rising_dense_region_give_an_event():
    found = events(trace_for(RISING))
    assert len(found) == 1 and found[0]["start_frame_index"] == 15
    evidence = found[0]["evidence_at_peak"]
    assert evidence["passes_density"] and evidence["passes_both_groups"] and evidence["passes_score"]


@pytest.mark.parametrize("kwargs", [
    dict(speeds=(0.05, 0.01)),      # one stream too slow
    dict(groups=(9, 3)),            # one stream holds only 3 of 20 crowd cells (15 %)
    dict(groups=(6, 6), crowd=40),  # both only 15 % of a larger crowd
    dict(speeds=(0.05, None), groups=(6, 0)),
])
def test_one_weak_stream_gives_no_event(kwargs):
    assert events(trace_for(RISING, **kwargs)) == []


def test_exactly_at_the_limits_counts():
    trace = trace_for([8] * 15 + [12] * 8, groups=(5, 5), speeds=(0.02, 0.02), crowd=20)
    assert trace.met[15] is True  # 12 = 1.5 x 8, shares 25 %, speeds at the minimum


def test_short_blip_gives_no_event():
    scores = [0.1] * 15 + [0.9] * 4 + [0.1] * 8
    assert events(trace_for(RISING, scores=scores)) == []


def test_gate_closes_once_the_crowd_becomes_its_own_baseline():
    """Documented limitation: a region that STAYS crowded stops meeting condition (c)."""
    found = events(trace_for([4] * 15 + [12] * 60))
    assert len(found) == 1 and found[0]["end_frame_index"] < 15 + BASE


def test_no_history_means_no_event():
    assert events(trace_for([12] * 9)) == []


def test_continuous_score_is_the_v1_formula_whatever_the_gates_say():
    scores = [0.9, 0.3, None, 0.6]
    trace = trace_for([3] * 4, scores=scores, speeds=(0.0, 0.0), cells=12)
    assert trace.score == pytest.approx([0.9, 0.3, 0.0, 0.6])
    assert trace.evaluable == [True, True, False, True]
