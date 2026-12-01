import json

import cv2
import pytest

from app.services.video_validation import VideoUnreadableError
from m3_yolo.config import DetectionSettings
from m3_yolo.detector import YoloPersonDetector
from m3_yolo.pipeline import run_detection

SETTINGS = DetectionSettings(target_fps=5.0, max_side=160)


def test_report_has_counts_boxes_confidences_timestamps(sample_video, fake_detector, tmp_path):
    out = tmp_path / "det"
    report = run_detection(sample_video, fake_detector, out, SETTINGS, video_id="v1")

    saved = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert saved == report
    assert report["video_id"] == "v1"
    assert report["sampling"]["step"] == 2
    assert report["frame_size"] == {"width": 160, "height": 120}
    assert report["source_size"] == {"width": 320, "height": 240}
    assert report["summary"]["frames_processed"] == 15
    assert report["summary"]["total_detections"] == 30
    assert report["summary"]["max_person_count"] == 2

    frames = report["frames"]
    assert [f["frame_index"] for f in frames] == list(range(0, 30, 2))
    assert frames[1]["timestamp_s"] == pytest.approx(0.2)
    assert frames[0]["person_count"] == 2
    assert frames[0]["detections"][0] == {"bbox": [10, 20, 40, 90], "confidence": 0.91}
    assert not (out / "report.json.tmp").exists()


def test_detector_gets_m1m2_sampled_resized_frames(sample_video, fake_detector, tmp_path):
    run_detection(sample_video, fake_detector, tmp_path / "det", SETTINGS)
    assert len(fake_detector.seen_shapes) == 15
    assert set(fake_detector.seen_shapes) == {(120, 160, 3)}


def test_annotated_frames_are_saved_with_boxes(sample_video, fake_detector, tmp_path):
    out = tmp_path / "det"
    report = run_detection(sample_video, fake_detector, out, SETTINGS)
    files = sorted((out / "annotated").glob("*.jpg"))
    assert len(files) == 15
    assert report["frames"][0]["annotated_frame"] == "annotated/frame_000000.jpg"
    img = cv2.imread(str(files[0]))
    assert img.shape == (120, 160, 3)
    # box edge at x=10 drawn in green (BGR 0,200,0)
    b, g, r = img[50, 10].astype(int)
    assert g > 150 and b < 80 and r < 80


def test_rerun_replaces_old_annotated_frames(sample_video, fake_detector, tmp_path):
    out = tmp_path / "det"
    run_detection(sample_video, fake_detector, out, SETTINGS)
    (out / "annotated" / "stale.jpg").write_bytes(b"x")
    run_detection(sample_video, fake_detector, out, DetectionSettings(target_fps=2.5, max_side=160))
    names = {p.name for p in (out / "annotated").iterdir()}
    assert "stale.jpg" not in names
    assert len(names) == 8  # step 4 over 30 frames


def test_annotation_can_be_disabled(sample_video, fake_detector, tmp_path):
    out = tmp_path / "det"
    report = run_detection(sample_video, fake_detector, out,
                           DetectionSettings(max_side=160, save_annotated=False))
    assert not (out / "annotated").exists()
    assert "annotated_frame" not in report["frames"][0]


def test_end_to_end_with_mocked_yolo(sample_video, mock_ultralytics, tmp_path):
    ds = DetectionSettings(weights=tmp_path / "yolov8n.pt", max_side=160)
    report = run_detection(sample_video, YoloPersonDetector.from_settings(ds), tmp_path / "det", ds)
    assert report["detector"]["weights"] == "yolov8n.pt"
    assert report["detector"]["device"] == "cpu"
    assert all(f["person_count"] == 1 for f in report["frames"])  # car + low-conf filtered
    assert len(mock_ultralytics["predict"]) == 15


def test_unreadable_video_raises_and_writes_no_report(fake_detector, tmp_path):
    bad = tmp_path / "bad.avi"
    bad.write_bytes(b"not a video")
    with pytest.raises(VideoUnreadableError):
        run_detection(bad, fake_detector, tmp_path / "det", SETTINGS)
    assert not (tmp_path / "det" / "report.json").exists()
