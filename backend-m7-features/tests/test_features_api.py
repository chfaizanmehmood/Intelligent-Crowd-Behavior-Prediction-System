"""M7 endpoints through the existing app. SYNTHETIC video (sliding texture) and fake detector."""
import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from m3_yolo.detector import Detection


class FakeDetector:
    def describe(self):
        return {"model": "fake"}

    def detect(self, image):
        h, w = image.shape[:2]
        return [Detection(w * 0.3, h * 0.3, w * 0.4, h * 0.7, 0.9)]


@pytest.fixture
def settings(tmp_path):
    return Settings(storage_dir=tmp_path / "storage")


@pytest.fixture
def client(settings):
    return TestClient(create_app(settings, detector=FakeDetector()))


def upload(client, tmp_path, n_frames):
    noise = np.random.default_rng(0).integers(0, 256, (180, 320 + 200)).astype(np.float32)
    canvas = cv2.normalize(cv2.GaussianBlur(noise, (0, 0), 2.0), None, 0, 255,
                           cv2.NORM_MINMAX).astype(np.uint8)
    path = tmp_path / "synthetic.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (320, 180))
    for k in range(n_frames):
        writer.write(cv2.cvtColor(canvas[:, 200 - k:520 - k], cv2.COLOR_GRAY2BGR))
    writer.release()
    return client.post("/api/upload-video", files={
        "file": ("s.avi", path.read_bytes(), "application/octet-stream")}).json()["videoId"]


def check_error(response, status, code):
    assert response.status_code == status, response.text
    assert response.json()["detail"]["error"] == code
    assert response.json()["detail"]["message"]


@pytest.mark.parametrize("bad_id", ["0" * 32, "not-an-id"])
@pytest.mark.parametrize("method, url", [("post", "/api/build-features/"), ("get", "/api/features/")])
def test_unknown_video(client, method, url, bad_id):
    check_error(getattr(client, method)(url + bad_id), 404, "video_not_found")


def test_missing_inputs_name_the_module_to_run(client, tmp_path):
    video_id = upload(client, tmp_path, 75)
    url = f"/api/build-features/{video_id}"
    check_error(client.get(f"/api/features/{video_id}"), 404, "not_computed")
    for code, endpoint in (("density_not_computed", "analyze-density"),
                           ("flow_not_computed", "analyze-flow"),
                           ("behaviour_not_computed", "analyze-behaviour")):
        response = client.post(url)
        check_error(response, 404, code)
        assert endpoint in response.json()["detail"]["message"]
        assert client.post(f"/api/{endpoint}/{video_id}").status_code == 200
    assert client.post(url).status_code == 200


def run_modules(client, video_id):
    for endpoint in ("analyze-density", "analyze-flow", "analyze-behaviour"):
        assert client.post(f"/api/{endpoint}/{video_id}").status_code == 200


@pytest.mark.parametrize("n_frames, steps, windows", [(75, 14, 7), (30, 5, 0)])
def test_build_and_get_manifest(client, settings, tmp_path, n_frames, steps, windows):
    video_id = upload(client, tmp_path, n_frames)
    run_modules(client, video_id)
    response = client.post(f"/api/build-features/{video_id}")
    assert response.status_code == 200, response.text
    assert response.json()["shapes"]["features"] == [steps, 3, 18, 32]
    assert response.json()["windows"] == windows
    manifest = client.get(response.json()["manifestUrl"]).json()
    assert manifest["windows"]["count"] == windows and manifest["scaled"] is False
    assert {s["file"] for s in manifest["sources"]} == {
        "density.json", "density_maps.npy", "flow.json", "flow_maps.npy", "behaviour.json"}
    folder = settings.storage_dir / "videos" / video_id / "features"
    assert np.load(folder / "features.npy").shape == (steps, 3, 18, 32)
    assert not list(folder.glob("*.tmp"))


def test_rerunning_m5_without_m6_is_stale(client, tmp_path):
    video_id = upload(client, tmp_path, 75)
    run_modules(client, video_id)
    assert client.post(f"/api/analyze-flow/{video_id}").status_code == 200
    check_error(client.post(f"/api/build-features/{video_id}"), 422, "stale_input")


@pytest.mark.parametrize("name, content, code", [
    ("flow/flow.json", "{broken", "invalid_input"),
    ("flow/flow_maps.npy", "junk", "invalid_input"),
])
def test_unreadable_source_is_422(client, settings, tmp_path, name, content, code):
    video_id = upload(client, tmp_path, 75)
    run_modules(client, video_id)
    (settings.storage_dir / "videos" / video_id / name).write_text(content)
    check_error(client.post(f"/api/build-features/{video_id}"), 422, code)


def test_inconsistent_frames_are_422(client, settings, tmp_path):
    video_id = upload(client, tmp_path, 75)
    run_modules(client, video_id)
    path = settings.storage_dir / "videos" / video_id / "behaviour" / "behaviour.json"
    behaviour = json.loads(path.read_text(encoding="utf-8"))
    behaviour["frames"].pop()
    path.write_text(json.dumps(behaviour), encoding="utf-8")
    check_error(client.post(f"/api/build-features/{video_id}"), 422, "frame_mismatch")
