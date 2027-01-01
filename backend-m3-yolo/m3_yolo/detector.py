"""YOLOv8 person detector (COCO class 0 only)."""
from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .config import DetectionSettings

PERSON_CLASS_ID = 0


class DetectorUnavailableError(RuntimeError):
    code = "detector_unavailable"


@dataclass(frozen=True)
class Detection:
    """One person box in pixel coordinates of the analysed frame."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float

    def to_dict(self) -> dict:
        return {
            "bbox": [round(self.x1, 1), round(self.y1, 1), round(self.x2, 1), round(self.y2, 1)],
            "confidence": round(self.confidence, 4),
        }


class PersonDetector(Protocol):
    def describe(self) -> dict: ...

    def detect(self, image: np.ndarray) -> list[Detection]: ...


def boxes_to_detections(xyxy, confidences, class_ids, width: int, height: int,
                        min_confidence: float = 0.0) -> list[Detection]:
    """Keep person boxes >= min_confidence, clipped to the frame; drop empty boxes."""
    xyxy = np.asarray(xyxy, dtype=float).reshape(-1, 4)
    confidences = np.asarray(confidences, dtype=float).reshape(-1)
    class_ids = np.asarray(class_ids).reshape(-1)
    out = []
    for (x1, y1, x2, y2), conf, cls in zip(xyxy, confidences, class_ids):
        if int(cls) != PERSON_CLASS_ID or conf < min_confidence:
            continue
        x1, x2 = float(np.clip(x1, 0, width)), float(np.clip(x2, 0, width))
        y1, y2 = float(np.clip(y1, 0, height)), float(np.clip(y2, 0, height))
        if x2 > x1 and y2 > y1:
            out.append(Detection(x1, y1, x2, y2, float(conf)))
    return out


class YoloPersonDetector:
    """Ultralytics YOLOv8 wrapper. The model loads lazily on the first detect() call."""

    def __init__(self, weights: Path | str, confidence: float = DetectionSettings.confidence, iou: float = 0.45,
                 imgsz: int = 640, device: str = "cpu", max_detections: int = 1000) -> None:
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        if not 0.0 <= iou <= 1.0:
            raise ValueError("iou must be between 0 and 1")
        self.weights = Path(weights)
        self.confidence = confidence
        self.iou = iou
        self.imgsz = imgsz
        self.device = device
        self.max_detections = max_detections
        self._model = None
        self._lock = threading.Lock()  # FastAPI runs sync endpoints in threads

    @classmethod
    def from_settings(cls, s) -> "YoloPersonDetector":
        return cls(s.weights, s.confidence, s.iou, s.imgsz, s.device, s.max_detections)

    def _load(self):
        if self._model is None:
            try:
                from ultralytics import YOLO
            except ImportError as err:
                raise DetectorUnavailableError(
                    "The 'ultralytics' package is not installed (pip install -r requirements.txt)."
                ) from err
            try:
                self.weights.parent.mkdir(parents=True, exist_ok=True)
                self._model = YOLO(str(self.weights))
            except Exception as err:  # noqa: BLE001
                raise DetectorUnavailableError(f"Could not load '{self.weights}': {err}") from err
        return self._model

    def describe(self) -> dict:
        return {
            "model": "YOLOv8",
            "weights": self.weights.name,
            "confidence_threshold": self.confidence,
            "iou_threshold": self.iou,
            "imgsz": self.imgsz,
            "device": self.device,
            "classes": {str(PERSON_CLASS_ID): "person"},
        }

    def detect(self, image: np.ndarray) -> list[Detection]:
        with self._lock:
            result = self._load().predict(
                source=image,  # BGR numpy array, as produced by OpenCV
                conf=self.confidence,
                iou=self.iou,
                imgsz=self.imgsz,
                device=self.device,
                classes=[PERSON_CLASS_ID],
                max_det=self.max_detections,
                verbose=False,
            )[0]
        boxes = result.boxes
        h, w = image.shape[:2]
        return boxes_to_detections(
            boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy(),
            width=w, height=h, min_confidence=self.confidence,
        )
