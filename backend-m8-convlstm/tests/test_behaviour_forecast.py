"""Hand-made SYNTHETIC crowds: do the labels, windows and scores of the behaviour forecast mean what they say?"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import behaviour_forecast as bf  # noqa: E402
from m8_convlstm import behaviour as bh  # noqa: E402


def crowd(n, speed, box=(6, 3, 3, 3), vy=0.0):
    """n people evenly in a box (x, y, width, height); speed is one number or one per person."""
    k = np.arange(n); return np.stack([box[0] + (k % 5 + .5) * box[2] / 5, box[1] + (k // 5 + .5) * box[3] / 5, np.broadcast_to(speed, n), np.full(n, vy)], 1).astype(float)


def happening(frame, behaviour, steps=4):
    """In the block that holds the whole group (edge blocks see only a part of it)."""
    return bh.labels(bh.block_numbers([frame] * steps))[:, behaviour, 3, 6].all()


@pytest.fixture(autouse=True)
def three_behaviours(monkeypatch):
    """simulated_training.py uses the same code with 7 behaviours; these tests are about the version with 3."""
    monkeypatch.setattr(bf, "KINDS", 3)


def test_congestion_needs_many_people_and_slow_walking():
    assert happening(crowd(20, .2), 0)
    assert not happening(crowd(20, 1.3), 0)      # many but walking freely
    assert not happening(crowd(6, .2), 0)        # slow but few


def test_standstill_needs_a_stopped_group():
    assert happening(crowd(5, .05), 2) and not happening(crowd(5, .5), 2) and not happening(crowd(2, .0), 2)


def test_opposing_flow_needs_two_real_directions():
    both = np.where(np.arange(20) % 2, 1., -1.)
    assert happening(crowd(20, both), 1)
    assert not happening(crowd(20, 1.), 1)
    assert not happening(crowd(20, np.where(np.arange(20) < 2, -1., 1.)), 1)   # two people against eighteen
    assert not happening(crowd(20, both * .05), 1)                            # swaying on the spot
    assert happening(np.c_[crowd(20, 0.)[:, :2], np.zeros(20), both], 1)       # up/down works like left/right


def test_one_odd_moment_is_not_an_event():
    on = np.zeros((6, 1), bool); on[2] = True; assert not bh.held(on).any()
    on[3] = True; assert bh.held(on)[:, 0].tolist() == [False, False, True, True, False, False]


def test_input_never_uses_the_future():
    t = np.arange(0, 6, .04); x = np.where(t < 3, 5., 5 + 2 * (t - 3)); rows = np.stack([np.ones_like(t), t, x, np.full_like(t, 4)], 1)
    past, label = bh.moments(rows); assert past[6][0, 2] == pytest.approx(0) and label[6][0, 2] > .5      # starts walking at 3 s
    later = rows.copy(); later[t > 3.01, 2] += 1; assert np.allclose(bh.make_maps(past)[:7], bh.make_maps(bh.moments(later)[0])[:7])


def test_maps_keep_people_and_direction():
    m = bh.make_maps([crowd(20, 1.)]); assert m[0, 0].sum() == pytest.approx(20, rel=.01)
    assert m[0, 1, 4, 7] == pytest.approx(1 / 16 / 5, rel=.1) and abs(m[0, 2]).max() < 1e-6


def test_target_is_exactly_h_seconds_later():
    y = np.zeros((80, 2, 7, 14), bool); y[45, 0] = True; e = bf.ends(80); _, t = bf.cut(np.zeros((80, 3, 9, 16), np.float32), y, e)
    for j, h in enumerate(bf.HORIZONS): assert e[t[:, j, 0, 0, 0] > 0].tolist() == [45 - 2 * h]


def test_no_run_is_in_training_and_test():
    names = [f"bi_{i}" for i in range(15)] + [f"ao-{i}" for i in range(5)]; f = bf.fold_of(names)
    assert np.bincount(f).tolist() == [4] * 5 and sorted(f[15:]) == [0, 1, 2, 3, 4]


def test_auc_and_precision():
    t = np.array([0, 0, 1, 1], bool); assert bf.auc(np.array([1, 2, 3, 4.]), t) == 1 and bf.auc(np.zeros(4), t) == .5 and bf.auc(np.array([4, 3, 2, 1.]), t) == 0
    assert bf.average_precision(np.array([4, 3, 2, 1.]), t) == pytest.approx((1 / 3 + 2 / 4) / 2)


def test_first_start():
    y = np.zeros((100, 7, 14), bool); assert bf.first_start(y) is None
    y[50:] = True; assert bf.first_start(y) == 50
    y[2] = True; assert bf.first_start(y) == -1


def test_warning_time_and_wrong_alarms():
    e = np.arange(100); s = np.zeros(100); s[70:] = 1; assert bf.warning(s, e, 80, .5) == (4.5, 0, 20)   # second alarm step counts, 2 steps/s
    s[75] = 0; assert bf.warning(s, e, 80, .5)[0] == 1.5                                                 # a gap restarts the clock
    assert bf.warning(np.ones(100), e, None, .5) == (None, 49.5, 50)                                      # always on in a quiet run looks bad
    assert bf.warning(np.zeros(100), e, 80, .5)[0] == 0


def test_network_gives_one_answer_per_block():
    import torch
    assert bf.make_net()(torch.zeros(2, bf.MEMORY, 3, 9, 16), 0).shape == (2, 3, 3, 7, 14)


def test_untrained_network_repeats_the_simple_method():
    import torch
    simple = torch.randn(2, 3, 3, 7, 14); assert torch.allclose(bf.make_net().eval()(torch.rand(2, bf.MEMORY, 3, 9, 16), simple), simple)
