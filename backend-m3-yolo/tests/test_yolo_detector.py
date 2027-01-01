import sys

import numpy as np
import pytest

from m3_yolo.config import DetectionSettings
from m3_yolo.detector import DetectorUnavailableError, YoloPersonDetector, boxes_to_detections


def test_defaults_are_yolov8n_on_cpu_at_015():
    s = DetectionSettings()
    assert s.weights.name == "yolov8n.pt"
    assert s.device == "cpu"
    assert s.confidence == 0.15


def test_boxes_to_detections_keeps_only_confident_people():
    dets = boxes_to_detections([[0, 0, 10, 20], [5, 5, 15, 25], [1, 1, 9, 9]],
                               [0.9, 0.8, 0.1], [0, 2, 0], width=100, height=100, min_confidence=0.25)
    assert len(dets) == 1
    assert dets[0].to_dict() == {"bbox": [0, 0, 10, 20], "confidence": 0.9}


def test_boxes_are_clipped_and_empty_boxes_dropped():
    dets = boxes_to_detections([[-5, -5, 50, 120], [200, 10, 220, 30]], [0.9, 0.9], [0, 0], 100, 100)
    assert [d.to_dict()["bbox"] for d in dets] == [[0, 0, 50, 100]]


def test_yolo_wrapper_with_mocked_inference(mock_ultralytics, tmp_path):
    weights = tmp_path / "models" / "yolov8n.pt"
    detector = YoloPersonDetector.from_settings(DetectionSettings(weights=weights))
    image = np.zeros((120, 160, 3), dtype=np.uint8)

    dets = detector.detect(image)
    detector.detect(image)

    assert [d.to_dict() for d in dets] == [{"bbox": [5, 5, 50, 100], "confidence": 0.9}]
    assert mock_ultralytics["init"] == [str(weights)]  # model loaded once, lazily
    kwargs = mock_ultralytics["predict"][0]
    assert kwargs["classes"] == [0]
    assert kwargs["conf"] == 0.15
    assert kwargs["device"] == "cpu"
    assert kwargs["source"] is image
    assert not weights.exists()  # nothing downloaded


def test_model_is_not_loaded_until_first_detect(mock_ultralytics, tmp_path):
    YoloPersonDetector(tmp_path / "w.pt")
    assert mock_ultralytics["init"] == []


def test_missing_ultralytics_raises_clear_error(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "ultralytics", None)
    with pytest.raises(DetectorUnavailableError):
        YoloPersonDetector(tmp_path / "w.pt").detect(np.zeros((8, 8, 3), dtype=np.uint8))


@pytest.mark.parametrize("kwargs", [{"confidence": 1.5}, {"iou": -0.1}])
def test_invalid_thresholds_rejected(kwargs, tmp_path):
    with pytest.raises(ValueError):
        YoloPersonDetector(tmp_path / "w.pt", **kwargs)

def test_new_threshold_and_explicit_override(tmp_path):
    weights = tmp_path / 'weights.pt'
    assert YoloPersonDetector(weights).confidence == DetectionSettings().confidence
    assert YoloPersonDetector(weights, confidence=.25).confidence == .25
    boxes = [[1, 1, 8, 8]] * 3
    result = boxes_to_detections(boxes, [.14, .15, .16], [0, 0, 0], 10, 10, DetectionSettings().confidence)
    assert [d.confidence for d in result] == [.15, .16]
