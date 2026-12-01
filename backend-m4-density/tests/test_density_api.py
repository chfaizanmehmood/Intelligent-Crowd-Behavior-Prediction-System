"""M4 endpoints through the existing FastAPI app.

The video is SYNTHETIC (moving circles) and the detector is a fake that returns fixed boxes.
"""
import json

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from m3_yolo.detector import Detection, DetectorUnavailableError
from scripts.make_sample_video import make_synthetic_video


class FakeDetector:
    def __init__(self, fail=False):
        self.calls, self.fail = 0, fail

    def describe(self):
        return {"model": "fake"}

    def detect(self, image):
        if self.fail:
            raise DetectorUnavailableError("no model in this test")
        self.calls += 1
        h, w = image.shape[:2]
        return [Detection(10, 20, 40, 90, 0.9), Detection(w - 40, h - 80, w - 10, h - 5, 0.6)]


@pytest.fixture
def settings(tmp_path):
    return Settings(storage_dir=tmp_path / "storage")


@pytest.fixture
def detector():
    return FakeDetector()


@pytest.fixture
def client(settings, detector):
    return TestClient(create_app(settings, detector=detector))


@pytest.fixture
def video_id(client, tmp_path):
    # 16:9 like the 32x18 grid; 25 frames at 25 fps -> frames 0, 5, 10, 15, 20.
    video = make_synthetic_video(tmp_path / "s.avi", n_frames=25, fps=25.0, size=(320, 180))
    response = client.post("/api/upload-video",
                           files={"file": ("s.avi", video.read_bytes(), "application/octet-stream")})
    assert response.status_code == 201
    return response.json()["videoId"]


def check_error(response, status, code):
    assert response.status_code == status, response.text
    assert response.json()["detail"]["error"] == code
    assert response.json()["detail"]["message"]


@pytest.mark.parametrize("bad_id", ["0" * 32, "not-an-id", "A" * 32])
@pytest.mark.parametrize("method, url", [("post", "/api/analyze-density/"), ("get", "/api/density/")])
def test_unknown_or_invalid_video_id(client, method, url, bad_id):
    check_error(getattr(client, method)(url + bad_id), 404, "video_not_found")


def test_get_before_analysis_is_not_computed(client, video_id):
    check_error(client.get(f"/api/density/{video_id}"), 404, "not_computed")


def test_missing_report_without_running_m3(client, video_id, detector):
    response = client.post(f"/api/analyze-density/{video_id}?run_detection_if_missing=false")
    check_error(response, 404, "detection_report_missing")
    assert detector.calls == 0


def test_missing_report_runs_m3_once_then_reuses_it(client, video_id, detector):
    first = client.post(f"/api/analyze-density/{video_id}")
    assert first.status_code == 200
    assert first.json()["detectionRanNow"] is True
    assert detector.calls == 5
    second = client.post(f"/api/analyze-density/{video_id}")
    assert second.json()["detectionRanNow"] is False
    assert detector.calls == 5  # not run again

    saved = client.get(second.json()["resultUrl"])
    assert saved.status_code == 200
    assert saved.json()["summary"]["total_detections"] == 10
    assert saved.json()["density_maps"]["shape"] == [5, 18, 32]


def test_detector_unavailable_is_a_clear_503(settings, video_id):
    broken = TestClient(create_app(settings, detector=FakeDetector(fail=True)))
    check_error(broken.post(f"/api/analyze-density/{video_id}"), 503, "detector_unavailable")


@pytest.mark.parametrize("content, code", [
    ("{broken", "invalid_detection_report"),
    (json.dumps({"frames": []}), "invalid_detection_report"),
])
def test_bad_report_is_a_clear_422(client, settings, video_id, content, code):
    folder = settings.storage_dir / "videos" / video_id / "detection"
    folder.mkdir()
    (folder / "report.json").write_text(content)
    check_error(client.post(f"/api/analyze-density/{video_id}"), 422, code)
    assert not (settings.storage_dir / "videos" / video_id / "density" / "density.json").exists()


def test_config_mismatch_is_a_clear_422(client, settings, video_id):
    client.post(f"/api/analyze-density/{video_id}")
    path = settings.storage_dir / "videos" / video_id / "detection" / "report.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    report["sampling"]["max_side"] = 960
    path.write_text(json.dumps(report), encoding="utf-8")
    check_error(client.post(f"/api/analyze-density/{video_id}"), 422, "config_mismatch")


def test_swagger_documents_both_endpoints_and_their_limits(client):
    paths = client.get("/openapi.json").json()["paths"]
    for path, method in (("/api/analyze-density/{video_id}", "post"), ("/api/density/{video_id}", "get")):
        text = paths[path][method]["description"]
        assert "no speed and no direction" in text
        assert "image-space" in text
