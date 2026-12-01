"""M6 endpoints through the existing app. SYNTHETIC video (sliding texture) and fake detector."""
import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from m3_yolo.detector import Detection
from m6_abnormal.services.analysis import INDICATORS


class FakeDetector:
    def describe(self):
        return {"model": "fake"}

    def detect(self, image):
        h, w = image.shape[:2]
        return [Detection(w * x - 15, h * 0.3, w * x + 15, h * 0.7, 0.9) for x in (0.3, 0.7)]


@pytest.fixture
def settings(tmp_path):
    return Settings(storage_dir=tmp_path / "storage")


@pytest.fixture
def client(settings):
    return TestClient(create_app(settings, detector=FakeDetector()))


@pytest.fixture
def video_id(client, tmp_path):
    """SYNTHETIC 25 fps, 6 s, texture sliding 1 px per frame at a steady speed."""
    noise = np.random.default_rng(0).integers(0, 256, (180, 320 + 160)).astype(np.float32)
    canvas = cv2.normalize(cv2.GaussianBlur(noise, (0, 0), 2.0), None, 0, 255,
                           cv2.NORM_MINMAX).astype(np.uint8)
    path = tmp_path / "synthetic.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (320, 180))
    for k in range(150):
        writer.write(cv2.cvtColor(canvas[:, 160 - k:480 - k], cv2.COLOR_GRAY2BGR))
    writer.release()
    response = client.post("/api/upload-video",
                           files={"file": ("s.avi", path.read_bytes(), "application/octet-stream")})
    return response.json()["videoId"]


def check_error(response, status, code):
    assert response.status_code == status, response.text
    assert response.json()["detail"]["error"] == code
    assert response.json()["detail"]["message"]


def folder(settings, video_id, name):
    return settings.storage_dir / "videos" / video_id / name


@pytest.mark.parametrize("bad_id", ["0" * 32, "not-an-id"])
@pytest.mark.parametrize("method, url", [("post", "/api/analyze-behaviour/"), ("get", "/api/behaviour/")])
def test_unknown_video(client, method, url, bad_id):
    check_error(getattr(client, method)(url + bad_id), 404, "video_not_found")


def test_missing_inputs_say_which_to_run_first(client, video_id):
    url = f"/api/analyze-behaviour/{video_id}"
    check_error(client.get(f"/api/behaviour/{video_id}"), 404, "not_computed")
    response = client.post(url)
    check_error(response, 404, "density_not_computed")
    assert "analyze-density" in response.json()["detail"]["message"]
    client.post(f"/api/analyze-density/{video_id}")
    response = client.post(url)
    check_error(response, 404, "flow_not_computed")
    assert "analyze-flow" in response.json()["detail"]["message"]


def run_all(client, video_id):
    client.post(f"/api/analyze-density/{video_id}")
    assert client.post(f"/api/analyze-flow/{video_id}").status_code == 200
    return client.post(f"/api/analyze-behaviour/{video_id}")


def test_full_pipeline_steady_video(client, video_id):
    response = run_all(client, video_id)
    assert response.status_code == 200, response.text
    saved = client.get(response.json()["resultUrl"]).json()
    assert saved["summary"]["flow_steps"] == 29 == len(saved["frames"])
    assert [r["frame_index"] for r in saved["frames"]] == list(range(5, 150, 5))
    assert set(saved["summary"]["indicators"]) == set(INDICATORS)
    for row in saved["frames"]:
        assert set(row) == {"frame_index", "timestamp_s", *saved["feature_columns"]}
        assert all(isinstance(v, (int, float)) for v in row.values())  # plain numbers only
        assert all(0 <= row[f"{n}_score"] <= 1 for n in INDICATORS)
    for event in saved["events"]:
        assert event["start_frame_index"] <= event["end_frame_index"]
        assert event["start_time_s"] <= event["end_time_s"]
    # Steady motion at one speed: nothing speeds up, stops or builds up.
    for name in ("density_buildup", "sudden_acceleration", "stop_and_go", "panic_like_movement"):
        assert saved["summary"]["indicators"][name]["events"] == 0
    assert any("not ground truth" in text.lower() for text in saved["limitations"])
    values = json.dumps({k: saved[k] for k in ("summary", "events", "frames")}).lower()
    assert not any(word in values for word in ("safe", "warning", "dangerous"))


@pytest.mark.parametrize("change, code", [
    (lambda f: f["frame_index_list"].pop(), "frame_mismatch"),
    (lambda f: f["frames"][3].update(frame_index=999), "frame_mismatch"),
    (lambda f: f["input"].update(density_fingerprint="old"), "stale_flow"),
    (lambda f: f.update(video_id="b" * 32), "invalid_input"),
    (lambda f: f.pop("frame_index_list"), "invalid_input"),
    (lambda f: f["frames"][0].pop("crowd_only"), "invalid_input"),
])
def test_bad_flow_result_is_a_clear_422(client, settings, video_id, change, code):
    run_all(client, video_id)
    path = folder(settings, video_id, "flow") / "flow.json"
    flow = json.loads(path.read_text(encoding="utf-8"))
    change(flow)
    path.write_text(json.dumps(flow), encoding="utf-8")
    check_error(client.post(f"/api/analyze-behaviour/{video_id}"), 422, code)


@pytest.mark.parametrize("name, content, code", [
    ("flow/flow.json", "{broken", "invalid_input"),
    ("density/density.json", "{broken", "invalid_density_result"),
])
def test_unreadable_file_is_a_clear_422(client, settings, video_id, name, content, code):
    run_all(client, video_id)
    (settings.storage_dir / "videos" / video_id / name).write_text(content)
    check_error(client.post(f"/api/analyze-behaviour/{video_id}"), 422, code)


def test_swagger_says_rules_are_not_ground_truth(client):
    paths = client.get("/openapi.json").json()["paths"]
    for path, method in (("/api/analyze-behaviour/{video_id}", "post"),
                         ("/api/behaviour/{video_id}", "get")):
        assert "not ground truth" in paths[path][method]["description"]
