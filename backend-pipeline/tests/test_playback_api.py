"""Playback endpoints with a SYNTHETIC video and a FAKE detector (one box per frame)."""
import numpy as np

from tests.test_pipeline_api import analyze, client, detector, settings, video_id  # noqa: F401


def test_unknown_video_is_404(client):
    for url in ("/api/playback/" + "0" * 32, f"/api/videos/{'0' * 32}/frame/0"):
        assert client.get(url).status_code == 404


def test_playback_needs_analysis_first(client, video_id):
    r = client.get(f"/api/playback/{video_id}")
    assert r.status_code == 409 and r.json()["detail"]["error"] == "analysis_missing"


def test_playback_contract(client, video_id):
    analyze(client, video_id)
    body = client.get(f"/api/playback/{video_id}").json()
    n = len(body["steps"])
    assert n == 15 and body["fps"] == 5.0
    assert body["frameSize"] == {"width": 320, "height": 180}
    assert body["grid"] == {"width": 32, "height": 18}
    assert len(body["density"]) == n and all(len(row) == 32 * 18 for row in body["density"])
    assert 0 <= min(map(min, body["density"])) and max(map(max, body["density"])) <= 99
    assert max(map(max, body["density"])) == 99                  # the video's own maximum maps to 99
    for step in body["steps"]:
        assert step["count"] == len(step["boxes"]) == 1          # the fake detector sees one person
        x1, y1, x2, y2 = step["boxes"][0]
        assert 0 <= x1 <= 1 and 0 <= y1 <= 1 and 0 <= x2 <= 1 and 0 <= y2 <= 1
    assert [s["frameIndex"] for s in body["steps"]] == [i * 5 for i in range(15)]
    assert all("id" not in s["boxes"] and not isinstance(s["boxes"][0], dict) for s in body["steps"])


def test_boxes_are_scaled_by_frame_size(client, video_id):
    analyze(client, video_id)
    box = client.get(f"/api/playback/{video_id}").json()["steps"][0]["boxes"][0]
    assert box == [0.3, 0.3, 0.4, 0.7]       # fake detector: (0.3w, 0.3h, 0.4w, 0.7h) divided by frame size


def test_frame_is_a_jpeg_of_the_right_size(client, video_id):
    r = client.get(f"/api/videos/{video_id}/frame/10")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert r.content[:2] == b"\xff\xd8"
    import cv2
    image = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
    assert image.shape[:2] == (180, 320)


def test_bad_frame_requests(client, video_id):
    assert client.get(f"/api/videos/{video_id}/frame/-1").status_code == 422
    assert client.get(f"/api/videos/{video_id}/frame/99999").status_code == 404
