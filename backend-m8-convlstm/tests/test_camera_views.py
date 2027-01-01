import numpy as np

from m8_convlstm import behaviour as bh


def walkers(n=12, speed=1.2, seconds=20):
    rng = np.random.default_rng(1); rows = []
    for i in range(n):
        t = np.arange(0, seconds, .2); rows.append(np.c_[np.full(len(t), i), t, rng.uniform(2, 6) + speed * t / 3, np.full(len(t), rng.uniform(2, 7))])
    return np.concatenate(rows)


def test_straight_down_is_the_same_as_before():
    r = walkers(); a, b = bh.views(r), bh.moments(r)
    for p, q in zip(a[0] + a[1], b[0] + b[1]): assert np.allclose(p, q)


def test_near_people_are_lower_and_bigger_apart_than_far_people():
    for seed in range(20):
        rng = np.random.default_rng(seed); see = bh.tilted_camera(rng); g = np.stack(np.meshgrid(np.linspace(4, 12, 9), np.linspace(1, 8, 9)), -1).reshape(-1, 2); uv = see(g)
        step = np.hypot(*(see(g + [.1, 0]) - uv).T) + np.hypot(*(see(g + [0, .1]) - uv).T)
        assert np.corrcoef(uv[:, 1], step)[0, 1] > .8                     # one step looks larger low in the picture


def test_middle_of_the_picture_and_width_are_as_asked():
    class Fixed:                                                          # always the middle of the allowed range
        def uniform(self, a, b): return (a + b) / 2
    see = bh.tilted_camera(Fixed()); assert np.allclose(see(np.array([[8, 4.5]])), [[8, 4.5]])
    turn = np.pi; d = np.array([np.sin(turn), -np.cos(turn)]) * 13.5 / 2   # half the floor width, sideways
    edge = see(np.array([[8, 4.5]]) + [d, -d]); assert np.allclose(sorted(edge[:, 0]), [0, 16]) and np.allclose(edge[:, 1], 4.5)


def test_label_speed_stays_in_metres_per_second():
    r = walkers(speed=3.0); picture = []
    for seed in range(6):                                                 # 3.0 / 3 = 1 metre per second, whatever the camera shows
        past, label = bh.views(r, bh.tilted_camera(np.random.default_rng(seed))); v, w = (np.concatenate([q[:, 2:] for q in a[2:-2] if len(q)]) for a in (label, past))
        assert np.allclose(np.median(np.hypot(*v.T)), 1.0, atol=.02); picture.append(np.median(np.hypot(*w.T)))
    assert np.ptp(picture) > .2                                           # while in the picture it really does differ between cameras


def test_coming_back_into_the_picture_gives_no_false_jump():
    t = np.arange(0, 10, .2); x = np.where(t < 4, 15, np.where(t < 7, 30, 1.)); past, label = bh.views(np.c_[np.zeros(len(t)), t, x, np.full(len(t), 4.)])
    assert max(np.hypot(*q[:, 2:].T).max() for q in past + label if len(q)) < 1e-6
