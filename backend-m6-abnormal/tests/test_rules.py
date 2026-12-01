"""Rules checked on SYNTHETIC series written by hand. fps = 5, so 1 second = 5 steps.

These show that each rule does what its definition says. They do NOT show that the rules
detect real abnormal behaviour.
"""
import numpy as np
import pytest

from m6_abnormal.config import BehaviourConfig
from m6_abnormal.services import rules

C = BehaviourConfig()
FPS = 5.0
S = lambda seconds: rules.seconds_to_steps(seconds, FPS)


def events(name, trace, duration_s, source="frame"):
    n = len(trace.score)
    return rules.build_events(name, {source: trace}, 1 if duration_s is None else S(duration_s),
                              [(i + 1) * 5 for i in range(n)], [(i + 1) * 0.2 for i in range(n)])


def buildup(counts):
    return rules.density_buildup(counts, counts, S(C.baseline_window_s), S(C.baseline_min_history_s),
                                 C.buildup_total_rel_rise, C.buildup_total_min_people)


def accel(speeds):
    return rules.sudden_acceleration(speeds, S(C.accel_window_s), C.accel_ratio, C.accel_min_jump)


def stopgo(speeds):
    return rules.stop_and_go(speeds, S(C.stopgo_window_s), C.stopgo_min_amplitude,
                             C.stopgo_still_ratio, C.stopgo_still_floor, C.stopgo_move_ratio,
                             C.stopgo_min_transitions)


def opposing(scores, cells=10, crowd=20, groups=(6, 6), speeds=(0.05, 0.05), quiet=4, busy=12):
    """SYNTHETIC region. 10 earlier steps give the baseline its history. The raw counts stay at
    `quiet` (so the baseline stays fixed) while the smoothed count is `busy`: this holds the
    density condition steady so a test can change one other condition at a time."""
    lead, n = S(C.baseline_min_history_s), len(scores)
    trace = rules.opposing_flow(
        [None] * lead + list(scores), [0] * lead + [cells] * n, [0] * lead + [crowd] * n,
        [[0, 0]] * lead + [list(groups)] * n, [[None, None]] * lead + [list(speeds)] * n,
        [quiet] * (lead + n), [quiet] * lead + [busy] * n,
        S(C.baseline_window_s), lead, C.opposing_score_threshold, C.opposing_min_moving_cells,
        C.opposing_min_group_share, C.opposing_min_group_speed, C.opposing_density_ratio,
        C.opposing_min_people)
    return rules.Trace(trace.score[lead:], trace.met[lead:], trace.evaluable[lead:],
                       trace.evidence[lead:])


def test_seconds_to_steps():
    assert [S(0.4), S(1.0), S(2.0), S(3.0), S(4.0), S(0.01)] == [2, 5, 10, 15, 20, 1]
    assert rules.seconds_to_steps(1.0, 4.8) == 5


def test_scores_are_half_exactly_at_the_threshold():
    assert rules.score_at_least(0.5, 0.5) == 0.5 and rules.score_at_least(9, 0.5) == 1.0
    assert rules.score_at_most(2, 2) == 0.5 and rules.score_at_most(0, 2) == 1.0
    assert rules.score_at_most(5, 2) == 0.0


def test_baseline_uses_only_the_past():
    assert rules.rolling_baseline([1, 2, 3, 100], 3, 2) == [None, None, 1.5, 2]
    assert rules.rolling_baseline([1, None, 3, 5], 3, 2) == [None, None, None, 2]


@pytest.mark.parametrize("trace, duration", [
    (buildup([30] * 60), C.buildup_min_duration_s),
    (accel([0.05] * 60), C.accel_min_duration_s),
    (stopgo([0.05] * 60), None),
    (opposing([0.1] * 60), C.opposing_min_duration_s),
])
def test_flat_series_gives_no_events(trace, duration):
    _, active, _, found = events("x", trace, duration)
    assert found == [] and not any(active)


def test_steady_rise_gives_density_buildup():
    counts = [20] * 15 + [20 + 2 * i for i in range(1, 21)]  # +2 people per step
    score, active, evaluable, found = events("density_buildup", buildup(counts),
                                             C.buildup_min_duration_s)
    assert len(found) == 1
    assert found[0]["start_frame_index"] > 15 * 5 and found[0]["evidence_at_peak"]["rise"] >= 5
    assert evaluable[:10] == [False] * 10 and evaluable[10] is True


def test_rise_below_the_threshold_is_ignored():
    assert events("d", buildup([20] * 15 + [24] * 20), C.buildup_min_duration_s)[3] == []


def test_rise_exactly_at_the_threshold_counts():
    trace = buildup([20] * 15 + [25])  # 25 % and 5 people above 20: exactly at both limits
    assert trace.met[-1] is True and trace.score[-1] == pytest.approx(0.5)


def test_speed_jump_gives_sudden_acceleration():
    speeds = [0.04] * 15 + [0.12] * 10
    _, _, _, found = events("sudden_acceleration", accel(speeds), C.accel_min_duration_s)
    assert len(found) == 1
    assert found[0]["start_frame_index"] == 16 * 5 and found[0]["end_frame_index"] == 18 * 5
    assert found[0]["evidence_at_peak"]["jump_per_s"] == pytest.approx(0.08)


@pytest.mark.parametrize("speeds", [
    [0.04] * 15 + [0.12] + [0.04] * 9,          # one-step spike: too short
    [0.01] * 15 + [0.025] * 10,                 # ratio met, absolute jump too small
    [0.20] * 15 + [0.25] * 10,                  # absolute jump met, ratio too small
    [0.04 + 0.002 * i for i in range(30)],      # gradual speed-up
])
def test_no_sudden_acceleration(speeds):
    assert events("a", accel(speeds), C.accel_min_duration_s)[3] == []


def test_oscillating_speed_gives_stop_and_go():
    speeds = ([0.08] * 5 + [0.005] * 5) * 4
    _, _, evaluable, found = events("stop_and_go", stopgo(speeds), None)
    assert found and found[0]["evidence_at_peak"]["transitions"] >= 3
    assert evaluable[:19] == [False] * 19 and evaluable[19] is True


@pytest.mark.parametrize("speeds", [
    [0.08] * 20 + [0.005] * 20,                 # stops once and stays stopped
    ([0.018] * 5 + [0.004] * 5) * 4,            # alternates, but amplitude too small
    ([0.08] * 5 + [0.05] * 5) * 4,              # slows down but never nearly still
])
def test_no_stop_and_go(speeds):
    assert events("s", stopgo(speeds), None)[3] == []


def test_transitions_ignore_in_between_values():
    assert rules.count_transitions([1, .5, 1, 0, .5, 0, 1, 0], 0.2, 0.8) == 3


def test_long_opposing_flow_is_an_event_but_a_blip_is_not():
    long = events("opposing_flow", opposing([0.1] * 5 + [0.9] * 8 + [0.1] * 5),
                  C.opposing_min_duration_s, "r1c1")[3]
    assert len(long) == 1 and long[0]["regions"] == ["r1c1"] and long[0]["steps"] == 8
    assert (long[0]["start_frame_index"], long[0]["end_frame_index"]) == (30, 65)
    assert events("o", opposing([0.1] * 5 + [0.9] * 4 + [0.1] * 5), C.opposing_min_duration_s)[3] == []


def test_opposing_needs_enough_moving_cells():
    assert events("o", opposing([0.9] * 20, cells=5), C.opposing_min_duration_s)[3] == []
    assert opposing([None]).evaluable == [False]


def test_short_blips_in_different_regions_are_not_glued_together():
    a = opposing([0.9] * 3 + [0.1] * 7)
    b = opposing([0.1] * 3 + [0.9] * 3 + [0.1] * 4)
    found = rules.build_events("o", {"r0c0": a, "r0c1": b}, 5, list(range(10)), list(range(10)))[3]
    assert found == []


def test_overlapping_regions_merge_into_one_event():
    a = opposing([0.9] * 6 + [0.1] * 6)
    b = opposing([0.1] * 4 + [0.9] * 8)
    found = rules.build_events("o", {"r0c0": a, "r0c1": b}, 5, list(range(12)), list(range(12)))[3]
    assert [(e["start_frame_index"], e["end_frame_index"], e["regions"]) for e in found] == [
        (0, 11, ["r0c0", "r0c1"])]


def test_runs_need_the_minimum_length():
    assert rules.runs_at_least([1, 1, 0, 1, 1, 1, 0, 1, 1, 1], 3) == [(3, 5), (7, 9)]


def panic(speeds, region_speeds, moving=5, accelerating=True):
    acceleration = accel(speeds) if accelerating else rules.Trace(
        [0.0] * len(speeds), [False] * len(speeds), [True] * len(speeds), [{}] * len(speeds))
    return rules.panic_like(speeds, acceleration, region_speeds,
                            {r: [moving] * len(speeds) for r in region_speeds},
                            S(C.baseline_window_s), S(C.baseline_min_history_s),
                            S(C.panic_accel_memory_s), C.panic_speed_ratio, C.panic_min_jump,
                            C.panic_min_regions, C.panic_region_min_moving_cells)


JUMP = [0.04] * 20 + [0.14] * 8
FLAT = [0.04] * 28


def test_panic_like_fires_only_with_all_parts():
    spread = {r: JUMP for r in ("r0c0", "r1c1", "r2c2")}
    found = events("panic_like_movement", panic(JUMP, spread), C.panic_min_duration_s)[3]
    assert len(found) == 1 and found[0]["regions"] == ["r0c0", "r1c1", "r2c2"]


@pytest.mark.parametrize("kwargs", [
    dict(speeds=FLAT, region_speeds={r: JUMP for r in "abc"}),           # no high speed
    dict(speeds=JUMP, region_speeds={r: JUMP for r in "abc"}, accelerating=False),
    dict(speeds=JUMP, region_speeds={"a": JUMP, "b": JUMP, "c": FLAT}),  # only 2 regions
    dict(speeds=JUMP, region_speeds={r: JUMP for r in "abc"}, moving=1),  # too few cells
    # fast and spread, but reached gradually, so never a sudden acceleration
    dict(speeds=[0.04] * 15 + [0.04 + 0.006 * i for i in range(13)],
         region_speeds={r: JUMP for r in "abc"}),
])
def test_panic_like_needs_every_part(kwargs):
    assert events("p", panic(**kwargs), C.panic_min_duration_s)[3] == []


REGION = {"region_id": "r1c1", "grid_columns": [11, 22], "grid_rows": [6, 12]}


def field(left=0.0, right=0.0):
    """SYNTHETIC cell flow: horizontal motion in the strips left and right of the middle region."""
    dx, dy, moving = np.zeros((18, 32)), np.zeros((18, 32)), np.zeros((18, 32), dtype=bool)
    for value, cols in ((left, slice(9, 11)), (right, slice(22, 24))):
        if value:
            dx[6:12, cols], moving[6:12, cols] = value, True
    return dx, dy, moving


def inflow(**kwargs):
    return rules.side_inflow(*field(**kwargs), REGION, 2, 2)[0]


def test_side_inflow_signs():
    assert inflow(left=3, right=-3) == pytest.approx(1.0)   # both sides point in
    assert inflow(left=3, right=3) == pytest.approx(-1.0)   # one stream passing through
    assert inflow(left=-3, right=3) == pytest.approx(-1.0)  # spreading out
    assert inflow(left=3) is None                           # only one side has motion


def congested(count=8, relative=2.0, speed=0.005, base=0.04, into=1.0, n=15):
    return rules.congestion([count] * n, [relative] * n, [speed] * n, [base] * n, [into] * n,
                            C.congestion_min_people, C.congestion_density_ratio,
                            C.congestion_slow_ratio, C.congestion_inflow_threshold)


def test_congested_region_gives_bottleneck_like_event():
    found = events("congestion_bottleneck_like", congested(), C.congestion_min_duration_s, "r1c1")[3]
    assert len(found) == 1 and found[0]["regions"] == ["r1c1"]


@pytest.mark.parametrize("kwargs", [
    dict(count=4), dict(relative=1.2), dict(speed=0.03), dict(into=0.2), dict(into=None),
    dict(n=9),  # shorter than 2 seconds
])
def test_congestion_needs_every_part_and_duration(kwargs):
    assert events("c", congested(**kwargs), C.congestion_min_duration_s)[3] == []


@pytest.mark.parametrize("bad", [
    {"accel_ratio": 1.0}, {"baseline_window_s": 0}, {"stopgo_still_ratio": 0.8},
    {"baseline_min_history_s": 5.0},
])
def test_impossible_config_is_refused(bad):
    with pytest.raises(ValueError):
        BehaviourConfig(**bad)
