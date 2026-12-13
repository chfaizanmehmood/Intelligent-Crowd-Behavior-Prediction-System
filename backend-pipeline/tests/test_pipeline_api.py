"""The real stages through the existing app, with a SYNTHETIC video and a FAKE (counting)
person detector in place of YOLO."""
import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from m3_yolo.detector import Detection, DetectorUnavailableError
from icbps_pipeline.services.stages import STAGE_NAMES


class FakeDetector:
    def __init__(self):
        self.calls, self.fail = 0, False

    def describe(self):
        return {"model": "fake"}

    def detect(self, image):
        if self.fail:
            raise DetectorUnavailableError("no model in this test")
        self.calls += 1
        h, w = image.shape[:2]
        return [Detection(w * 0.3, h * 0.3, w * 0.4, h * 0.7, 0.9)]


@pytest.fixture
def detector():
    return FakeDetector()


@pytest.fixture
def settings(tmp_path):
    return Settings(storage_dir=tmp_path / "storage")


@pytest.fixture
def client(settings, detector):
    return TestClient(create_app(settings, detector=detector))


@pytest.fixture
def video_id(client, tmp_path):
    noise = np.random.default_rng(0).integers(0, 256, (180, 320 + 100)).astype(np.float32)
    canvas = cv2.normalize(cv2.GaussianBlur(noise, (0, 0), 2.0), None, 0, 255,
                           cv2.NORM_MINMAX).astype(np.uint8)
    path = tmp_path / "synthetic.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (320, 180))
    for k in range(75):  # 15 sampled frames
        writer.write(cv2.cvtColor(canvas[:, 100 - k:420 - k], cv2.COLOR_GRAY2BGR))
    writer.release()
    return client.post("/api/upload-video", files={
        "file": ("s.avi", path.read_bytes(), "application/octet-stream")}).json()["videoId"]


def analyze(client, video_id, query=""):
    return client.post(f"/api/analyze-video/{video_id}{query}")


def statuses(response):
    assert response.status_code == 200, response.text
    return {s["stage"]: s["status"] for s in response.json()["stages"]}


@pytest.mark.parametrize("method, url", [("post", "/api/analyze-video/"), ("get", "/api/results/")])
@pytest.mark.parametrize("bad_id", ["0" * 32, "not-an-id"])
def test_unknown_video(client, method, url, bad_id):
    response = getattr(client, method)(url + bad_id)
    assert response.status_code == 404
    assert response.json()["detail"]["error"] == "video_not_found"


def test_results_shape_before_anything_has_run(client, video_id):
    body = client.get(f"/api/results/{video_id}").json()
    assert body["stages"]["upload"]["exists"] is True
    assert {n: body["stages"][n]["state"] for n in STAGE_NAMES} == dict.fromkeys(STAGE_NAMES, "missing")
    assert body["video"]["frameCount"] == 75
    assert all(body[k] is None for k in ("detection", "personCounts", "behaviour", "features"))


def test_full_run_then_skip_then_force(client, video_id, detector):
    first = analyze(client, video_id)
    # The REAL stages must run in this exact order.
    assert [s["stage"] for s in first.json()["stages"]] == list(STAGE_NAMES)
    assert statuses(first) == dict.fromkeys(STAGE_NAMES, "done")
    assert detector.calls == 15
    assert statuses(analyze(client, video_id)) == dict.fromkeys(STAGE_NAMES, "skipped_existing")
    assert detector.calls == 15, "YOLO must not run again when the report exists"
    assert statuses(analyze(client, video_id, "?force=true")) == dict.fromkeys(STAGE_NAMES, "done")
    assert detector.calls == 30


def test_combined_results_shape(client, video_id):
    analyze(client, video_id)
    body = client.get(f"/api/results/{video_id}").json()
    assert set(body) == {"videoId", "processing", "stages", "video", "detection", "personCounts",
                         "personCountNote", "behaviour", "features", "notYetImplemented"}
    assert body["processing"] is False
    assert all(body["stages"][n] == {"exists": True, "state": "current"} for n in STAGE_NAMES)
    assert len(body["personCounts"]) == 15
    assert set(body["personCounts"][0]) == {"frameIndex", "timestampS", "personCount"}
    assert body["detection"]["sampling"]["step"] == 5
    assert body["behaviour"]["summary"]["flow_steps"] == 14
    assert body["features"]["shapes"]["features"] == [14, 3, 18, 32]
    assert body["features"]["windows"] == 7
    assert set(body["notYetImplemented"]) == {"prediction", "risk_classification", "alerts"}
    assert all("not yet implemented" in v for v in body["notYetImplemented"].values())
    # No risk level or prediction is reported anywhere else.
    rest = json.dumps({k: v for k, v in body.items() if k != "notYetImplemented"}).lower()
    for word in ("warning", "dangerous", '"safe"', "predict", "risk_level"):
        assert word not in rest


def test_missing_later_stage_is_recomputed_without_yolo(client, settings, video_id, detector):
    analyze(client, video_id)
    (settings.storage_dir / "videos" / video_id / "flow" / "flow.json").unlink()
    result = statuses(analyze(client, video_id))
    assert result == {"m3_detection": "skipped_existing", "m4_density": "skipped_existing",
                      "m5_flow": "done", "m6_behaviour": "done", "m7_features": "done"}
    assert detector.calls == 15


def test_stale_results_are_detected_and_rebuilt(client, video_id):
    analyze(client, video_id)
    assert client.post(f"/api/analyze-flow/{video_id}").status_code == 200  # M5 run on its own
    state = client.get(f"/api/results/{video_id}").json()["stages"]
    assert state["m5_flow"]["state"] == "current" and state["m6_behaviour"]["state"] == "stale"
    result = statuses(analyze(client, video_id))
    assert result["m5_flow"] == "skipped_existing"
    assert result["m6_behaviour"] == result["m7_features"] == "done"


def test_new_detection_report_makes_everything_after_it_stale(client, video_id):
    analyze(client, video_id)
    client.post(f"/api/videos/{video_id}/detect")
    result = statuses(analyze(client, video_id))
    assert result["m3_detection"] == "skipped_existing"
    assert [result[n] for n in STAGE_NAMES[1:]] == ["done"] * 4


def test_detector_failure_names_m3(client, video_id, detector):
    detector.fail = True
    response = analyze(client, video_id)
    assert response.status_code == 503
    assert response.json()["detail"]["failedStage"] == "m3_detection"


def test_damaged_report_names_the_stage_and_is_not_overwritten(client, settings, video_id):
    folder = settings.storage_dir / "videos" / video_id / "detection"
    folder.mkdir()
    (folder / "report.json").write_text("{broken")
    response = analyze(client, video_id)
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert (detail["failedStage"], detail["causeCode"]) == ("m3_detection", "invalid_detection_report")
    assert (folder / "report.json").read_text() == "{broken"
