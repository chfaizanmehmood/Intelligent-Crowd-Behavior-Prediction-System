"""M3 endpoint, exercised through the existing M1/M2 FastAPI app."""
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from m3_yolo.detector import DetectorUnavailableError


@pytest.fixture
def settings(tmp_path):
    return Settings(storage_dir=tmp_path / "storage")


@pytest.fixture
def client(settings, fake_detector):
    return TestClient(create_app(settings, detector=fake_detector))


def _upload(client, video) -> str:
    r = client.post("/api/upload-video",
                    files={"file": ("crowd.avi", video.read_bytes(), "application/octet-stream")})
    assert r.status_code == 201
    return r.json()["videoId"]


def test_upload_then_detect_then_fetch_report(client, settings, sample_video):
    video_id = _upload(client, sample_video)

    r = client.post(f"/api/videos/{video_id}/detect")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "detected"
    assert body["framesProcessed"] == 15
    assert body["maxPersonCount"] == 2
    assert body["personCounts"][1] == {"frameIndex": 2, "timestampS": pytest.approx(0.2), "count": 2}

    det_dir = settings.storage_dir / "videos" / video_id / "detection"
    assert (det_dir / "report.json").exists()
    assert len(list((det_dir / "annotated").glob("*.jpg"))) == 15

    r = client.get(body["reportUrl"])
    assert r.status_code == 200
    assert r.json()["video_id"] == video_id
    assert len(r.json()["frames"]) == 15


def test_report_before_detection_is_404(client, sample_video):
    video_id = _upload(client, sample_video)
    r = client.get(f"/api/videos/{video_id}/detections")
    assert r.status_code == 404
    assert r.json()["detail"]["error"] == "not_detected"


@pytest.mark.parametrize("video_id", ["0" * 32, "not-a-valid-id"])
def test_unknown_or_malformed_id_is_404(client, video_id):
    for r in (client.post(f"/api/videos/{video_id}/detect"),
              client.get(f"/api/videos/{video_id}/detections")):
        assert r.status_code == 404
        assert r.json()["detail"]["error"] == "video_not_found"


def test_model_unavailable_is_503(settings, sample_video):
    class Broken:
        def describe(self):
            return {}

        def detect(self, image):
            raise DetectorUnavailableError("no weights")

    client = TestClient(create_app(settings, detector=Broken()))
    video_id = _upload(client, sample_video)
    r = client.post(f"/api/videos/{video_id}/detect")
    assert r.status_code == 503
    assert r.json()["detail"]["error"] == "detector_unavailable"
