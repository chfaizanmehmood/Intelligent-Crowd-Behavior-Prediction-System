"""Run person detection over a video: annotated frames + JSON report.

Frames come from the M1/M2 frame extractor, so detection sees the same sampled,
resized frames as the later analysis stages.

Output folder layout:
    <out_dir>/report.json
    <out_dir>/annotated/frame_<source index>.jpg
"""
from __future__ import annotations

import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np

from app.services.frame_extraction import iter_frames
from app.services.video_validation import VideoUnreadableError, read_video_info

from m3_yolo.config import DetectionSettings
from m3_yolo.detector import Detection, PersonDetector

REPORT_NAME = "report.json"
ANNOTATED_DIR = "annotated"


def draw_detections(image: np.ndarray, detections: Sequence[Detection], label: str) -> np.ndarray:
    """Copy of `image` with green person boxes, confidences and a label banner."""
    out = image.copy()
    for d in detections:
        p1, p2 = (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2))
        cv2.rectangle(out, p1, p2, (0, 200, 0), 2)
        cv2.putText(out, f"{d.confidence:.2f}", (p1[0], max(10, p1[1] - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 0), 1, cv2.LINE_AA)
    cv2.rectangle(out, (0, 0), (12 + 10 * len(label), 28), (0, 0, 0), -1)
    cv2.putText(out, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def run_detection(
    video_path: Path,
    detector: PersonDetector,
    out_dir: Path,
    settings: DetectionSettings = DetectionSettings(),
    video_id: str | None = None,
    on_frame: Callable[[dict], None] | None = None,
) -> dict:
    """Detect people in every sampled frame. Returns the report (also saved as JSON)."""
    info = read_video_info(video_path)  # M1/M2: raises VideoUnreadableError if corrupt
    step = max(1, round(info.fps / settings.target_fps))  # same rule as frame_extraction

    annotated_dir = out_dir / ANNOTATED_DIR
    if annotated_dir.exists():
        shutil.rmtree(annotated_dir)  # drop frames from a previous run
    if settings.save_annotated:
        annotated_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    frames: list[dict] = []
    frame_size = None
    started = time.perf_counter()
    for sample in iter_frames(video_path, target_fps=settings.target_fps, max_side=settings.max_side):
        h, w = sample.image.shape[:2]
        frame_size = {"width": w, "height": h}
        detections = detector.detect(sample.image)
        entry = {
            "frame_index": sample.index,
            "timestamp_s": round(sample.time_s, 4),
            "person_count": len(detections),
            "detections": [d.to_dict() for d in detections],
        }
        if settings.save_annotated:
            name = f"frame_{sample.index:06d}.jpg"
            label = f"t={sample.time_s:.1f}s  people={len(detections)}"
            cv2.imwrite(str(annotated_dir / name), draw_detections(sample.image, detections, label),
                        [cv2.IMWRITE_JPEG_QUALITY, settings.jpeg_quality])
            entry["annotated_frame"] = f"{ANNOTATED_DIR}/{name}"
        frames.append(entry)
        if on_frame is not None:
            on_frame(entry)
    elapsed = time.perf_counter() - started

    if not frames:
        raise VideoUnreadableError("No frames could be read from the video.")

    counts = [f["person_count"] for f in frames]
    peak = max(range(len(counts)), key=counts.__getitem__)
    report = {
        "video_id": video_id,
        "source_video": video_path.name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "detector": detector.describe(),
        "sampling": {
            "source_fps": info.fps,
            "step": step,
            "effective_fps": info.fps / step,
            "max_side": settings.max_side,
        },
        "source_size": {"width": info.width, "height": info.height},
        "frame_size": frame_size,
        "bbox_format": "xyxy pixels in frame_size",
        "summary": {
            "frames_processed": len(frames),
            "total_detections": sum(counts),
            "mean_person_count": round(sum(counts) / len(counts), 3),
            "max_person_count": counts[peak],
            "max_person_count_frame_index": frames[peak]["frame_index"],
            "processing_seconds": round(elapsed, 3),
        },
        "frames": frames,
    }

    report_path = out_dir / REPORT_NAME
    tmp = report_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=1), encoding="utf-8")
    os.replace(tmp, report_path)  # readers never see a half-written report
    return report
