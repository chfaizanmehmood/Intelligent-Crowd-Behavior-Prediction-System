import json
import os
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


@pytest.fixture
def settings(tmp_path):
    return Settings(storage_dir=tmp_path / "storage")


@pytest.fixture
def client(settings):
    return TestClient(create_app(settings))


def _stored_video_dirs(settings):
    root = settings.storage_dir / "videos"
    return list(root.iterdir()) if root.exists() else []


def _post(client, name, data):
    return client.post("/api/upload-video", files={"file": (name, data, "application/octet-stream")})


def test_health(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_valid_video_is_accepted_and_stored(client, settings, sample_video):
    response = _post(client, "crowd.avi", sample_video.read_bytes())
    assert response.status_code == 201
    body = response.json()
    assert body["status"] == "uploaded"
    assert body["frameCount"] == 30
    assert (body["width"], body["height"]) == (320, 240)
    assert body["fps"] == pytest.approx(10.0)

    dirs = _stored_video_dirs(settings)
    assert len(dirs) == 1
    assert dirs[0].name == body["videoId"]
    assert (dirs[0] / "original.avi").exists()
    meta = json.loads((dirs[0] / "meta.json").read_text(encoding="utf-8"))
    assert meta["original_filename"] == "crowd.avi"


def test_unsupported_format_is_rejected_and_nothing_is_stored(client, settings):
    response = _post(client, "notes.txt", b"hello")
    assert response.status_code == 415
    assert response.json()["detail"]["error"] == "unsupported_format"
    assert _stored_video_dirs(settings) == []


def test_corrupted_video_is_rejected_and_cleaned_up(client, settings):
    response = _post(client, "broken.mp4", os.urandom(4096))
    assert response.status_code == 422
    assert response.json()["detail"]["error"] == "video_unreadable"
    assert _stored_video_dirs(settings) == []


def test_empty_file_is_rejected(client, settings):
    response = _post(client, "empty.mp4", b"")
    assert response.status_code == 422
    assert response.json()["detail"]["error"] == "empty_file"
    assert _stored_video_dirs(settings) == []


def test_oversized_file_is_rejected(settings, sample_video):
    tiny = replace(settings, max_upload_bytes=1000)
    client = TestClient(create_app(tiny))
    response = _post(client, "big.avi", sample_video.read_bytes())
    assert response.status_code == 413
    assert response.json()["detail"]["error"] == "file_too_large"
    assert _stored_video_dirs(tiny) == []


def test_path_traversal_filename_cannot_escape_storage(client, settings, sample_video, tmp_path):
    response = _post(client, "../../evil.avi", sample_video.read_bytes())
    assert response.status_code == 201
    assert not (tmp_path / "evil.avi").exists()
    dirs = _stored_video_dirs(settings)
    meta = json.loads((dirs[0] / "meta.json").read_text(encoding="utf-8"))
    assert meta["original_filename"] == "evil.avi"
