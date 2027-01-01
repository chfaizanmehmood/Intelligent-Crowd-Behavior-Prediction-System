"""Synthetic video and deterministic test predictor. Checks integration, not accuracy."""
import numpy as np

from app.services.video_storage import find_video
from icbps_pipeline import forecast_api as fc
from icbps_pipeline.live import LiveAnalysis, saved_result
from m8_convlstm.train import load_model
from tests.test_pipeline_api import analyze, client, detector, settings, video_id
from tests.test_risk_api import model_file


class Probe:
    name, memory = "synthetic", 4

    def predict(self, x):
        scores = np.zeros((1, 3, 7, 7, 14))
        scores[0, :, 0, 1, 2] = [.1, .4, .2]
        return scores, np.full((1, 7, 14), 5)


def test_requires_previous_analysis(client, video_id):
    assert client.post("/api/forecast/unknown").status_code == 404
    assert client.post("/api/forecast/" + video_id).status_code == 409


def test_live_and_batch_forecast_match(monkeypatch, client, video_id, detector, settings, model_file):
    monkeypatch.setattr(fc, "load_forecast", Probe)
    path = find_video(video_id, settings)
    job = LiveAnalysis(video_id, path, 14, detector, load_model(model_file), "test")
    job.run()
    assert job.status == "done", job.error
    saved = saved_result(path)
    result = saved["forecast"]
    assert result["experimental"] and result["horizonsS"] == [3, 5, 10]
    assert [r["timeS"] for r in result["rows"]] == [2., 2.6]
    assert result["rows"][0]["peaks"][0][1] == {"score": .4, "x": 2, "y": 1}
    r = client.post("/api/forecast/" + video_id)
    assert r.status_code == 200, r.text
    assert r.json() == {"videoId": video_id, **result}
    assert saved_result(path) == saved


def test_missing_bundle_does_not_hide_risk(monkeypatch, client, video_id, detector, settings, model_file):
    def missing():
        raise FileNotFoundError("synthetic missing bundle")
    monkeypatch.setattr(fc, "load_forecast", missing)
    path = find_video(video_id, settings)
    job = LiveAnalysis(video_id, path, 14, detector, load_model(model_file), "test")
    job.run()
    assert job.status == "done" and job.snapshot()["risk"]
    assert job.snapshot()["forecast"]["error"]
    assert client.post("/api/forecast/" + video_id).status_code == 503


def test_short_video_has_no_invented_predictions(monkeypatch, client, video_id):
    monkeypatch.setattr(Probe, "memory", 16)
    monkeypatch.setattr(fc, "load_forecast", Probe)
    assert analyze(client, video_id).status_code == 200
    body = client.post("/api/forecast/" + video_id).json()
    assert body["historyS"] == 8 and body["rows"] == [] and body["error"] is None
