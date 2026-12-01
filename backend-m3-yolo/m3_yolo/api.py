"""FastAPI routes for M3, mounted by the M1/M2 app (app/main.py)."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException

from app.config import Settings
from app.services.video_storage import find_video
from app.services.video_validation import VideoUnreadableError

from m3_yolo.config import DetectionSettings
from m3_yolo.detector import DetectorUnavailableError, PersonDetector, YoloPersonDetector
from m3_yolo.pipeline import REPORT_NAME, run_detection


def detection_dir(video_path: Path) -> Path:
    """storage/videos/<video_id>/detection/ (next to the stored upload)."""
    return video_path.parent / "detection"


def create_detection_router(
    settings: Settings,
    detector: PersonDetector | None = None,
    detection_settings: DetectionSettings | None = None,
) -> APIRouter:
    ds = detection_settings or DetectionSettings()
    detector = detector or YoloPersonDetector.from_settings(ds)
    router = APIRouter(prefix="/api/videos", tags=["M3 person detection"])

    def _video_or_404(video_id: str) -> Path:
        try:
            return find_video(video_id, settings)
        except VideoUnreadableError as err:
            raise HTTPException(404, detail={"error": "video_not_found", "message": str(err)})

    @router.post("/{video_id}/detect")
    def detect_people(video_id: str) -> dict:
        """Run YOLOv8 person detection on an uploaded video (synchronous)."""
        video_path = _video_or_404(video_id)
        out_dir = detection_dir(video_path)
        try:
            report = run_detection(video_path, detector, out_dir, ds, video_id=video_id)
        except DetectorUnavailableError as err:
            raise HTTPException(503, detail={"error": err.code, "message": str(err)})
        except VideoUnreadableError as err:
            raise HTTPException(422, detail={"error": err.code, "message": str(err)})
        s = report["summary"]
        return {
            "videoId": video_id,
            "status": "detected",
            "framesProcessed": s["frames_processed"],
            "totalDetections": s["total_detections"],
            "meanPersonCount": s["mean_person_count"],
            "maxPersonCount": s["max_person_count"],
            "processingSeconds": s["processing_seconds"],
            "personCounts": [
                {"frameIndex": f["frame_index"], "timestampS": f["timestamp_s"], "count": f["person_count"]}
                for f in report["frames"]
            ],
            "reportUrl": f"/api/videos/{video_id}/detections",
        }

    @router.get("/{video_id}/detections")
    def get_detection_report(video_id: str) -> dict:
        """Return the saved JSON report (all boxes and confidences)."""
        path = detection_dir(_video_or_404(video_id)) / REPORT_NAME
        if not path.exists():
            raise HTTPException(404, detail={"error": "not_detected",
                                             "message": "Detection has not been run for this video."})
        return json.loads(path.read_text(encoding="utf-8"))

    return router
