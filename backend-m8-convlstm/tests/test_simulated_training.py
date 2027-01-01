"""No training here: who may learn from what, and is the scoring right?"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import simulated_training as st


@pytest.fixture
def stores(tmp_path, monkeypatch):
    n, L = 12, 60
    for what in ("real", "simulated"):
        place = np.array([st.PLACES[k % 5] for k in range(n)]) if what == "real" else np.array(["simulated"] * n)
        name = np.array([f"r{k}" for k in range(n)]) if what == "real" else np.array([f"calm_{k * 8:04d}" for k in range(n)])
        maps = np.repeat(np.arange(n), L)[:, None, None, None] * np.ones((1, 3, 9, 16)) ; y = np.zeros((n * L, 7, 7, 14), bool); y[30::60, 2] = True
        np.savez(tmp_path / f"{what}.npz", place=place, name=name, tilt=np.arange(n) % 2 == 1, length=np.full(n, L), maps=maps.astype(np.float16), labels=y)
    monkeypatch.setattr(st, "STORE", {w: tmp_path / f"{w}.npz" for w in ("real", "simulated")})


@pytest.mark.parametrize("fold", range(5))
@pytest.mark.parametrize("mode", ["real", "mixed"])
def test_the_tested_place_is_never_learned_from(stores, fold, mode):
    d, runs = st.sources(mode, fold)[0]; assert len(runs) and st.PLACES[fold] not in d.place[runs]


def test_simulated_mode_sees_no_real_person_and_keeps_scenes_for_testing(stores):
    src = st.sources("simulated", 0); assert len(src) == 1; d, runs = src[0]; assert set(d.place) == {"simulated"} and not d.test[runs].any() and d.test.any()


def test_a_window_never_mixes_two_runs(stores):
    d = st.Data("real")
    for i in range(len(d.length)):
        x, _, _ = d.cut(d.ends(i)); assert (x == i).all() and d.ends(i)[-1] + 20 < d.start[i] + d.length[i]


def test_answers_are_taken_the_right_number_of_seconds_later(stores):
    d = st.Data("real"); x, t, w = d.cut(np.array([20, 24, 30])); assert t[:, :, 2, 0, 0].tolist() == [[0, 1, 0]][:0] + [[0, 1, 0], [1, 0, 0], [0, 0, 0]]
    assert w[2, 2, 0, 0] == pytest.approx(.2) and w[0, 2, 0, 0] == 1


def test_every_place_is_drawn_equally_often(stores):
    d = st.Data("real"); d.place = np.array(["a"] * 10 + ["b"] * 2); e = st.sampler(d, np.arange(12), np.random.default_rng(0))(2000); share = np.mean(d.place[e // 60] == "b"); assert .45 < share < .55


def test_judge_ignores_areas_where_it_is_already_on():
    truth = np.zeros((6, 3, 7, 7, 14), bool); calm = np.ones((6, 7, 7, 14), bool); v = np.zeros((6, 3, 7, 7, 14)); truth[[0, 2, 4], 1, 0, 0, 0] = True; v[[0, 2, 4], 1, 0, 0, 0] = 1; run = np.array([0, 0, 1, 1, 2, 2])
    q, n, _ = st.judge({"m": v}, truth, calm, run, 0, 1); assert n == 3 and q["m"][0] == 1
    calm[4, 0, 0, 0] = False; q, n, _ = st.judge({"m": v}, truth, calm, run, 0, 1); assert n == 2 and q is None


def test_read_plain_turns_centimetres_into_metres(tmp_path):
    rows = np.array([[1, 0, -100, 0], [1, 25, 100, 0], [2, 0, 0, 200]]); a, b = tmp_path / "cm.txt", tmp_path / "m.txt"; np.savetxt(a, rows); np.savetxt(b, rows * [1, 1, .01, .01])
    assert np.allclose(st.read_plain(a, 25), st.read_plain(b, 25)) and st.read_plain(a, 25)[1, 1] == 1


def test_check_runs_are_kept_out_of_learning_with_both_their_cameras(stores):
    import gpu_training as gt
    d = st.Data("real"); d.place = np.array(["a"] * 12); d.name = np.array([f"r{k // 2}" for k in range(12)])      # two camera views per recording
    learn, check = gt.split(d, np.arange(12)); assert len(check) == 2 and not set(d.name[learn]) & set(d.name[check]) and len(learn) + len(check) == 12


def test_cutting_on_the_card_is_the_same_as_in_numpy(stores):
    import gpu_training as gt
    d = st.Data("real"); e = np.array([20, 95, 400]); a, b = d.cut(e), gt.Card(d, "cpu").cut(e)
    for x, y in zip(a, b): assert np.allclose(x, y.numpy())
