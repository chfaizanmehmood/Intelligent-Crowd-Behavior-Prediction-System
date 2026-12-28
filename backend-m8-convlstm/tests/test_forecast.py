"""Crowding forecast: geometry, imitation of the detector, model and simple guesses. All data here is synthetic."""
import json

import numpy as np
import pytest
import torch

from m8_convlstm import forecast as fc


def fake_run(path, people=40, seconds=100, length=20.0, width=10.0):
    rng = np.random.default_rng(1)
    start = np.stack([rng.uniform(1, 8, people), rng.uniform(1, width - 1, people)], 1)
    rows = [(f, i, start[i, 0] + .02 * f, start[i, 1]) for f in range(seconds * 5) for i in range(people)]
    np.savez_compressed(path, rows=np.array(rows, np.float32), info=json.dumps(dict(length=length, width=width, seconds=seconds, kind="calm")))
    return path


def test_splat_keeps_the_number_of_people():
    uv = np.array([[.5, .5], [.01, .02], [.99, .97]])
    assert fc.splat(uv).sum() == pytest.approx(3, abs=1e-3)
    assert fc.splat(np.zeros((0, 2))).sum() == 0


def test_every_camera_keeps_people_inside_the_picture_and_the_floor_area():
    rng = np.random.default_rng(0)
    p = np.stack([rng.uniform(0, 20, 500), rng.uniform(0, 10, 500)], 1)
    for _ in range(20):
        cam = fc.camera(rng); uv = fc.project(p, 20, 10, cam)
        assert uv.min() >= -1e-6 and uv.max() <= 1 + 1e-6
        assert fc.cell_areas(20, 10, cam).sum() == pytest.approx(200, rel=1e-3)


def test_tilted_camera_makes_far_people_smaller():
    cam = dict(k=1.5, turn=0, mirror=False)
    near = fc.project(np.array([[5., 0.], [6., 0.]]), 20, 10, cam); far = fc.project(np.array([[5., 10.], [6., 10.]]), 20, 10, cam)
    assert np.ptp(near[:, 0]) == pytest.approx(2.5 * np.ptp(far[:, 0]))
    assert near[0, 1] > far[0, 1]


def test_crowding_is_people_per_square_metre():
    area = np.full((9, 16), 1.0, np.float32); density = np.zeros((9, 16), np.float32); density[3:6, 5:8] = 5
    assert fc.crowding(density, area) == pytest.approx(5)
    assert fc.crowding(density, area * 2) == pytest.approx(2.5)
    assert fc.crowding(density, np.zeros_like(area)) == 0          # no floor seen: no division by zero


def test_render_clean_counts_and_direction(tmp_path):
    seen, true, area = fc.render(fake_run(tmp_path / "a.npz"), np.random.default_rng(0), noisy=False)
    assert seen.shape == (100, 3, 9, 16) and true.shape == (100, 9, 16)
    assert true[10].sum() == pytest.approx(40, abs=.1) and seen[10, 0].sum() == pytest.approx(40, abs=.1)
    assert 5e-4 < np.abs(seen[10, 1:]).max() < 1.1e-3 and np.isfinite(seen).all()


def test_flow_points_to_the_right_for_people_walking_right(tmp_path, monkeypatch):
    monkeypatch.setattr(fc, "camera", lambda rng: dict(k=0.0, turn=0, mirror=False))
    seen, _, _ = fc.render(fake_run(tmp_path / "a.npz"), np.random.default_rng(0), noisy=False)
    busy = seen[10, 0] > .5
    assert seen[10, 1][busy].mean() == pytest.approx(.02 / 20, rel=.1)   # 0.02 m per step in a 20 m wide view
    assert abs(seen[10, 2][busy].mean()) < 1e-5


def test_noisy_render_misses_people_but_never_the_truth(tmp_path):
    seen, true, _ = fc.render(fake_run(tmp_path / "a.npz"), np.random.default_rng(0))
    assert true[10].sum() == pytest.approx(40, abs=.1)
    assert seen[:80, 0].sum(axis=(1, 2)).mean() < 38


def test_per_second_matches_the_pipeline_features():
    x = np.zeros((52, 3, 18, 32), np.float32); x[:, 0, 4, 4] = 2; x[:, 1] = .01
    y = fc.per_second(x)
    assert y.shape == (10, 3, 9, 16) and y[0, 0].sum() == pytest.approx(2) and y[0, 1].mean() == pytest.approx(.01)


def test_model_shape_not_negative_and_gradient_reaches_first_second():
    net = fc.CrowdForecaster((8, 8)); x = torch.rand(2, 30, 3, 9, 16, requires_grad=True)
    y = net(x); assert y.shape == (2, 6, 9, 16) and (y >= 0).all()
    y.sum().backward(); assert x.grad[:, 0].abs().sum() > 0


def test_model_can_learn_a_small_example():
    torch.manual_seed(0); net = fc.CrowdForecaster((8,)); x = torch.rand(8, 30, 3, 9, 16) * .2
    y = x[:, -1:, 0].repeat(1, 6, 1, 1) * 2 + .1; opt = torch.optim.Adam(net.parameters(), 1e-2)
    first = float(fc.forecast_loss(net(x), y).detach())
    for _ in range(60): opt.zero_grad(); loss = fc.forecast_loss(net(x), y); loss.backward(); opt.step()
    assert float(loss) < first / 3


def test_simple_guesses():
    t = np.arange(30, dtype=np.float32); x = np.zeros((1, 30, 3, 9, 16), np.float32); x[0, :, 0] = t[:, None, None]
    assert fc.no_change(x)[0, 5, 0, 0] == pytest.approx(27)
    assert fc.straight_line(x)[0, 0, 0, 0] == pytest.approx(39) and fc.straight_line(x)[0, 5, 0, 0] == pytest.approx(89)


def test_windows_never_reach_outside_the_run():
    e = fc.windows(260)
    assert e[0] == 29 and e[-1] + 60 == 259
    assert len(fc.windows(80)) == 0
