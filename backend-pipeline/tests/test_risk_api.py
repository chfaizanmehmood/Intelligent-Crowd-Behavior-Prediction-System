"""Risk endpoints. The video is SYNTHETIC, the detector is a fake, and the ConvLSTM is a tiny
RANDOMLY initialised model: these tests check the wiring and the file/JSON contract, NOT accuracy."""
import json

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from icbps_pipeline.risk_api import create_risk_router
from m8_convlstm.model import CrowdConvLSTM
from m8_convlstm.train import save_model
import torch

from tests.test_pipeline_api import analyze, client, detector, settings, video_id  # noqa: F401


@pytest.fixture
def model_file(tmp_path):
    torch.manual_seed(0)
    net = CrowdConvLSTM(hidden=(4,), n_heads=4)
    path = tmp_path / "tiny.pt"
    save_model(net, np.zeros(3, np.float32), np.ones(3, np.float32), (4,), path)
    return path


@pytest.fixture
def risk_client(settings, model_file):
    app = FastAPI()
    app.include_router(create_risk_router(settings, model_file))
    return TestClient(app)


def test_unknown_video_is_404(risk_client):
    for call in (risk_client.post, risk_client.get):
        r = call("/api/predict-risk/" + "0" * 32) if call == risk_client.post else call("/api/risk/" + "0" * 32)
        assert r.status_code == 404 and r.json()["detail"]["error"] == "video_not_found"


def test_features_must_exist_first(risk_client, video_id):
    r = risk_client.post(f"/api/predict-risk/{video_id}")
    assert r.status_code == 409 and r.json()["detail"]["error"] == "features_missing"


def test_get_before_predict_is_404(risk_client, video_id):
    r = risk_client.get(f"/api/risk/{video_id}")
    assert r.status_code == 404 and r.json()["detail"]["error"] == "risk_not_computed"


def test_missing_model_file_gives_503(settings, video_id, client, tmp_path):
    analyze(client, video_id)
    app = FastAPI()
    app.include_router(create_risk_router(settings, tmp_path / "nope.pt"))
    r = TestClient(app).post(f"/api/predict-risk/{video_id}")
    assert r.status_code == 503 and r.json()["detail"]["error"] == "model_not_available"


def test_full_contract_and_saved_result(client, risk_client, video_id, settings):
    analyze(client, video_id)
    r = risk_client.post(f"/api/predict-risk/{video_id}")
    assert r.status_code == 200, r.text
    body = r.json()
    n = body["summary"]["windows"]
    steps = client.get(f"/api/results/{video_id}").json()["features"]["steps"]
    assert n == steps - 8 + 1 and steps > 8                  # one prediction per full window of 8 steps
    assert body["horizonsS"] == [0.0, 1.0, 3.0, 5.0]
    manifest_file = settings.storage_dir / "videos" / video_id / "features" / "features_manifest.json"
    step_times = json.loads(manifest_file.read_text())["steps"]["time_s"]
    assert body["timeS"] == [round(t, 3) for t in step_times[7:]]   # time of each window's LAST step
    assert len(body["timeS"]) == len(body["score"]) == len(body["level"]) == n
    assert all(len(row) == 4 for row in body["level"]) and set(np.ravel(body["level"])) <= {0, 1, 2}
    assert all(0.0 <= v <= 1.0 for row in body["score"] for v in row)
    assert abs(sum(body["summary"]["shareOfWindowsNow"].values()) - 1.0) < 1e-3
    assert body["summary"]["alertCount"] == len(body["alerts"])
    assert any("panic" in note for note in body["notes"])
    assert risk_client.get(f"/api/risk/{video_id}").json() == body   # saved copy equals the answer


def test_main_app_serves_the_risk_routes(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert "/api/predict-risk/{video_id}" in paths and "/api/risk/{video_id}" in paths
