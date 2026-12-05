"""Settings for M3 person detection."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

M3_ROOT = Path(__file__).resolve().parent.parent  # backend-m3-yolo/


@dataclass(frozen=True)
class DetectionSettings:
    # YOLOv8 nano weights. Downloaded here by Ultralytics on first real use only.
    weights: Path = M3_ROOT / "models" / "yolov8n.pt"
    confidence: float = 0.25
    iou: float = 0.45
    imgsz: int = 640
    device: str = "cpu"
    # Dense crowds can exceed Ultralytics' default of 300 boxes per frame.
    max_detections: int = 1000
    # Frame sampling, passed to M1/M2 frame_extraction.iter_frames().
    target_fps: float = 5.0
    max_side: int | None = 640
    save_annotated: bool = True
    jpeg_quality: int = 90
