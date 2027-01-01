"""Hand-made numbers for one block: does every measured label switch on when it should, and stay off when it should not?"""
import numpy as np
import pytest

from m8_convlstm import behaviour as bh

GROW, WAVE, JUMP, RUN = range(4)


def block(people, speed):
    people, speed = (np.array(a, np.float32)[:, None, None] for a in (people, speed))
    return bh.more_labels(dict(people=people, speed=speed))[:, :, 0, 0]


def test_build_up_needs_growth_and_enough_people():
    assert block([6] * 12 + [12] * 8, [1.] * 20)[12:16, GROW].all()
    assert not block([12] * 20, [1.] * 20)[:, GROW].any()                 # crowded but not growing
    assert not block([2] * 12 + [5] * 8, [1.] * 20)[:, GROW].any()        # growing but few people
    assert not block([9] * 12 + [11] * 8, [1.] * 20)[:, GROW].any()       # only a little more


def test_stop_and_go_needs_three_changes_in_eight_seconds():
    wave = [1.] * 3 + [0.] * 3
    assert block([5] * 24, wave * 4)[12:, WAVE].all()
    assert not block([5] * 24, [1.] * 12 + [0.] * 12)[:, WAVE].any()      # one stop is no wave
    assert not block([5] * 60, ([1.] * 10 + [0.] * 10) * 3)[:, WAVE].any()    # changes too far apart
    assert not block([2] * 24, wave * 4)[:, WAVE].any()                   # too few people


def test_half_speed_is_neither_standing_nor_walking():
    assert not block([5] * 24, [1., .3, 1., .3] * 6)[:, WAVE].any()


def test_acceleration_is_a_jump_not_a_fast_crowd():
    on = block([5] * 20, [1.] * 10 + [2.2] * 10)[:, JUMP]
    assert on[10:12].all() and not on[:10].any() and not on[17:].any()
    assert not block([5] * 20, [2.] * 20)[:, JUMP].any()
    assert not block([5] * 20, [.1] * 10 + [.4] * 10)[:, JUMP].any()      # four times faster, but still slow


def test_people_who_walk_into_an_empty_area_are_no_acceleration():
    assert not block([0] * 10 + [5] * 10, [0.] * 10 + [1.3] * 10)[:, JUMP].any()


def test_running_needs_running_speed_and_people():
    assert block([5] * 10, [2.5] * 10)[:, RUN].all()
    assert not block([5] * 10, [1.6] * 10)[:, RUN].any()
    assert not block([2] * 10, [2.5] * 10)[:, RUN].any()


def test_one_odd_step_does_not_count():
    assert not block([5] * 20, [1.] * 10 + [2.5] + [1.] * 9).any()


def test_order_of_all_labels():
    num = {k: np.zeros((4, 7, 14), np.float32) for k in ("people", "speed", "moving", "share")}
    assert bh.all_labels(num).shape == (4, len(bh.ALL), 7, 14) and bh.ALL[:3] == bh.BEHAVIOURS
