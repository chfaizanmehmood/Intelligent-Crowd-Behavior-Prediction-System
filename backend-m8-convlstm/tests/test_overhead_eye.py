"""SYNTHETIC checks of the overhead head finder: geometry, head picking, strict counting, movement, no peeking."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import behaviour_forecast as bf  # noqa: E402
import overhead_eye as oe  # noqa: E402


def test_floor_to_picture_and_back():
    p = np.random.default_rng(0).uniform([-5, 0], [4.5, 4.4], (200, 2)); assert np.allclose(oe.to_floor(oe.to_picture(p)), p, atol=1e-6)


def test_picture_is_mirrored_and_curved():
    a = oe.to_picture(np.array([[0, 2.04], [1, 2.04], [4, 2.04], [0, 3.04]])); assert a[0] == pytest.approx([640, 513.5])
    assert a[3, 1] < a[0, 1]                                                   # more metres up = higher in the picture
    assert (a[2, 0] - a[0, 0]) < 4 * (a[1, 0] - a[0, 0])                       # the lens squeezes the edges


def test_heads_come_back_from_their_heat_map():
    p = np.array([[41., 31.], [60.6, 30.8], [101., 81.]]); found = oe.peaks(oe.heat(p, 60, 80)); assert len(found) == 3
    assert np.abs(found[np.argsort(found[:, 0])] - p).max() <= 1.5 and len(oe.peaks(np.zeros((60, 80), np.float32))) == 0


def test_one_detection_cannot_count_for_two_heads():
    real = np.array([[0, 0], [.2, 0]]); assert oe.pairs(real, np.array([[.1, 0]])) == 1
    assert oe.pairs(real, real) == 2 and oe.pairs(real, np.array([[1., 1.]])) == 0 and oe.pairs(real, np.zeros((0, 2))) == 0


def test_movement_has_the_right_direction_and_size():
    """A spotted SYNTHETIC picture moves 6 half-pixels to the right in 0.2 s, close to the middle of the view."""
    import cv2, torch
    rng = np.random.default_rng(0); big = cv2.GaussianBlur(rng.integers(0, 255, (192, 560), dtype=np.uint8), (0, 0), 3); big = cv2.normalize(big, None, 0, 255, cv2.NORM_MINMAX); before, now = big[:, 6:556].copy(), big[:, :550].copy()

    class OneHead(torch.nn.Module):
        def forward(self, x): z = torch.full((1, 1, 96, 275), -9.); z[0, 0, 48, 137] = 9; return z
    q = oe.look(OneHead(), now, before, .2, np.ones((192, 550), bool)); assert len(q) == 1
    assert q[0, 2] == pytest.approx(6 * 2 / 94.5 / .2, rel=.15) and abs(q[0, 3]) < .1


def test_eye_never_trains_on_its_test_runs(monkeypatch):
    names = [f"bi_{i}" for i in range(15)]; monkeypatch.setattr(oe, "matched", lambda: [dict(run=n) for n in names]); monkeypatch.setattr(oe.bf, "load", lambda: (names, None, None))
    for k in range(bf.FOLDS):
        a, b = ({r["run"] for r in oe.fold_runs(k, t)} for t in (False, True)); assert len(b) == 3 and not a & b and a | b == set(names)


def test_luck_check_knows_a_tie_from_a_win():
    rng = np.random.default_rng(0); t = [rng.random(200) < .3 for _ in range(8)]; good = [q + rng.normal(0, .3, 200) for q in t]; bad = [rng.random(200) for _ in t]
    r, w = bf.draw_again(good, bad, t, rng, 50); assert .2 < r[0] < r[1] and w == 1      # a range, so the runs really were drawn again
    r, w = bf.draw_again(bad, bad, t, rng, 50); assert r[0] == r[1] == 0 and w == 0
