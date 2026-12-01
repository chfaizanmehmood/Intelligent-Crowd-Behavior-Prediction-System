"""M5 endpoints through the existing app. SYNTHETIC video (sliding texture) and fake detector."""
import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from m3_yolo.detector import Detection

from conftest import moving_frames


class FakeDetector:
    def describe(self):
        return {"model": "fake"}

    def detect(self, image):
        h, w = image.shape[:2]
        return [Detection(w / 2 - 20, 20, w / 2 + 20, h / 2, 0.9)]


@pytest.fixture
def settings(tmp_path):
    return Settings(storage_dir=tmp_path / "storage")


@pytest.fixture
def client(settings):
    return TestClient(create_app(settings, detector=FakeDetector()))


def upload(client, tmp_path, width, height, n_frames=25):
    """SYNTHETIC 25 fps video whose content moves 1 px right per frame (5 px per sampled step)."""
    path = tmp_path / "synthetic.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (width, height))
    for image in moving_frames(width, height, n_frames, 1, 0):
        writer.write(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
    writer.release()
    response = client.post("/api/upload-video",
                           files={"file": ("s.avi", path.read_bytes(), "application/octet-stream")})
    assert response.status_code == 201, response.text
    return response.json()["videoId"]


def check_error(response, status, code):
    assert response.status_code == status, response.text
    assert response.json()["detail"]["error"] == code
    assert response.json()["detail"]["message"]


@pytest.mark.parametrize("size", [(320, 180), (320, 240), (180, 320)])
def test_full_path_for_each_shape(client, settings, tmp_path, size):
    video_id = upload(client, tmp_path, *size)
    assert client.post(f"/api/analyze-density/{video_id}").status_code == 200
    response = client.post(f"/api/analyze-flow/{video_id}")
    assert response.status_code == 200, response.text
    assert response.json()["flowSteps"] == 4
    assert response.json()["flowMapsShape"] == [4, 2, 18, 32]
    saved = client.get(response.json()["resultUrl"]).json()
    assert saved["frame_index_list"] == [5, 10, 15, 20]
    assert saved["pairing_rule"] and saved["limitations"]
    assert saved["frames"][0]["crowd_only"]["mean_vector"]["dx_px_step"] == pytest.approx(5, abs=0.8)
    folder = settings.storage_dir / "videos" / video_id / "flow"
    assert np.load(folder / "flow_maps.npy").shape == (4, 2, 18, 32)
    assert np.load(folder / "flow_cells.npz")["speed_px_s"].shape == (4, 18, 32)
    assert not list(folder.glob("*.tmp"))


@pytest.mark.parametrize("bad_id", ["0" * 32, "not-an-id"])
@pytest.mark.parametrize("method, url", [("post", "/api/analyze-flow/"), ("get", "/api/flow/")])
def test_unknown_video(client, method, url, bad_id):
    check_error(getattr(client, method)(url + bad_id), 404, "video_not_found")


def test_missing_m4_result_says_run_m4_first(client, tmp_path):
    video_id = upload(client, tmp_path, 320, 180)
    response = client.post(f"/api/analyze-flow/{video_id}")
    check_error(response, 404, "density_not_computed")
    assert f"/api/analyze-density/{video_id}" in response.json()["detail"]["message"]
    check_error(client.get(f"/api/flow/{video_id}"), 404, "not_computed")


def test_config_or_shape_mismatch_is_422(client, settings, tmp_path):
    video_id = upload(client, tmp_path, 320, 180)
    client.post(f"/api/analyze-density/{video_id}")
    folder = settings.storage_dir / "videos" / video_id / "density"
    np.save(folder / "density_maps.npy", np.zeros((5, 9, 16), dtype=np.float32))
    check_error(client.post(f"/api/analyze-flow/{video_id}"), 422, "config_mismatch")
    density = json.loads((folder / "density.json").read_text(encoding="utf-8"))
    (folder / "density.json").write_text("{broken")
    check_error(client.post(f"/api/analyze-flow/{video_id}"), 422, "invalid_density_result")
    assert density["video_id"] == video_id


def test_single_sampled_frame_is_422(client, tmp_path):
    video_id = upload(client, tmp_path, 320, 180, n_frames=3)
    client.post(f"/api/analyze-density/{video_id}")
    check_error(client.post(f"/api/analyze-flow/{video_id}"), 422, "not_enough_frames")


def test_swagger_documents_pairing_rule(client):
    paths = client.get("/openapi.json").json()["paths"]
    text = paths["/api/analyze-flow/{video_id}"]["post"]["description"]
    assert "later frame" in text and "metres per second" in text
    assert "/api/flow/{video_id}" in paths
