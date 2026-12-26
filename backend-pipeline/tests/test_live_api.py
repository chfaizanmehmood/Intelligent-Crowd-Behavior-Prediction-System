"""Live (frame by frame) analysis. SYNTHETIC video, FAKE detector, tiny RANDOM ConvLSTM: these tests check the
wiring and that the live feature array equals the batch pipeline's, NOT accuracy."""
import threading
import time

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.services.video_storage import find_video
from icbps_pipeline.live import LIVE_NAME, LiveAnalysis, live_dir
from icbps_pipeline.live_api import create_live_router, sampled_steps
from icbps_pipeline.risk_api import RISK_NAME, risk_dir
from m7_features.api import features_dir
from m8_convlstm.train import load_model, predict_probabilities

from tests.test_pipeline_api import analyze, client, detector, settings, video_id  # noqa: F401
from tests.test_risk_api import model_file  # noqa: F401


@pytest.fixture
def live_client(settings, detector, model_file):
    app = FastAPI()
    app.include_router(create_live_router(settings, detector, model_file))
    return TestClient(app)


def wait_done(c, video_id, seconds=60):
    end = time.time() + seconds
    while time.time() < end:
        data = c.get(f"/api/live/{video_id}").json()
        if data["status"] in ("done", "error"):
            return data
        time.sleep(0.1)
    raise AssertionError("analysis did not finish")


def test_unknown_video_and_not_started(live_client, video_id):
    assert live_client.post("/api/live/" + "0" * 32 + "/start").status_code == 404
    assert live_client.get("/api/live/" + "0" * 32).status_code == 404
    r = live_client.get(f"/api/live/{video_id}")
    assert r.status_code == 404 and r.json()["detail"]["error"] == "not_started"


def test_live_features_are_identical_to_the_batch_pipeline(client, settings, detector, video_id, model_file):
    analyze(client, video_id)
    batch = np.load(features_dir(find_video(video_id, settings)) / "features.npy")
    job = LiveAnalysis(video_id, find_video(video_id, settings), len(batch), detector, load_model(model_file), "tiny")
    job.run()
    assert job.status == "done", job.error
    live = np.stack(job.features)
    assert live.shape == batch.shape
    np.testing.assert_allclose(live, batch, atol=1e-5)
    # the ConvLSTM probabilities of every window equal what the batch route gives for the same features
    net, mean, std = load_model(model_file)
    _, expected = predict_probabilities(net, batch, mean, std, 8)
    np.testing.assert_allclose(np.stack(job.probs), expected, atol=1e-5)
    # the fake detector's person box is (0.3, 0.3, 0.4, 0.7) of the frame: boxes are sent as fractions
    np.testing.assert_allclose(job.steps[0]["boxes"][0], [0.3, 0.3, 0.4, 0.7], atol=0.01)


def test_whole_flow_through_the_api_and_the_files_it_saves(live_client, settings, video_id):
    assert live_client.post(f"/api/live/{video_id}/start").json()["status"] in ("starting", "running", "done")
    data = wait_done(live_client, video_id)
    assert data["status"] == "done" and data["processedSteps"] == data["totalSteps"] == len(data["steps"]) == 14
    first = data["steps"][0]
    assert set(first) == {"frameIndex", "timeS", "count", "boxes", "speed", "density"} and len(first["density"]) == 32 * 18
    assert all(len(b) == 4 and 0 <= min(b) and max(b) <= 1 for s in data["steps"] for b in s["boxes"])   # boxes, no IDs
    assert len(data["risk"]["level"]) == 14 - 8 + 1 and data["risk"]["horizonsS"][0] == 0
    tail = live_client.get(f"/api/live/{video_id}", params={"since": 10}).json()
    assert [s["frameIndex"] for s in tail["steps"]] == [s["frameIndex"] for s in data["steps"][10:]] and tail["from"] == 10
    path = find_video(video_id, settings)
    assert (live_dir(path) / LIVE_NAME).exists() and (risk_dir(path) / RISK_NAME).exists()


def test_starting_again_does_not_recompute_unless_forced(live_client, detector, video_id):
    live_client.post(f"/api/live/{video_id}/start"); wait_done(live_client, video_id)
    calls = detector.calls
    assert live_client.post(f"/api/live/{video_id}/start").json()["status"] == "done"
    assert detector.calls == calls
    live_client.post(f"/api/live/{video_id}/start", params={"force": True}); wait_done(live_client, video_id)
    assert detector.calls > calls


def test_a_second_video_cannot_start_while_one_is_running(settings, detector, model_file, video_id):
    gate = threading.Event()
    real = detector.detect
    detector.detect = lambda image: (gate.wait(10), real(image))[1]
    app = FastAPI(); app.include_router(create_live_router(settings, detector, model_file))
    c = TestClient(app)
    c.post(f"/api/live/{video_id}/start")
    time.sleep(0.3)
    snap = c.get(f"/api/live/{video_id}").json()
    assert snap["status"] in ("starting", "running") and snap["processedSteps"] < snap["totalSteps"]    # not finished: partial
    assert c.post(f"/api/live/{video_id}/start").json()["status"] in ("starting", "running")             # same video: just reports
    gate.set(); wait_done(c, video_id)


def test_a_detector_failure_is_reported_not_lost(live_client, detector, video_id):
    detector.fail = True
    live_client.post(f"/api/live/{video_id}/start")
    data = wait_done(live_client, video_id)
    assert data["status"] == "error" and "no model" in data["error"] and data["processedSteps"] == 0


def test_step_count_helper_matches_the_video(settings, video_id):
    assert sampled_steps(find_video(video_id, settings)) == 14


def test_the_model_always_sees_the_newest_window(client, settings, detector, video_id, model_file, monkeypatch):
    import icbps_pipeline.live as live_module
    seen = []
    real = live_module.predict_probabilities

    def recorder(net, x, mean, std, window, *a, **k):
        seen.append((x.copy(), len(job.features)))
        return real(net, x, mean, std, window, *a, **k)

    monkeypatch.setattr(live_module, "predict_probabilities", recorder)
    job = LiveAnalysis(video_id, find_video(video_id, settings), 14, detector, load_model(model_file), "tiny")
    job.run()
    assert len(seen) == 14 - 8 + 1
    for x, n_features in seen:
        assert x.shape[0] == 8 and np.array_equal(x[-1], job.features[n_features - 1])   # ends at the newest step
        assert np.array_equal(x[0], job.features[n_features - 8])
