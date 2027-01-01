"""Read-only data for the results screen.

GET /api/playback/{video_id}                  per sampled step: time, people count, boxes (0..1) and the density grid
GET /api/videos/{video_id}/frame/{frame_index} one frame of the video as a JPEG (works for any codec)

Boxes are the person detections of that single frame. They carry no IDs and nobody is followed over time.
"""
from __future__ import annotations

import json
from pathlib import Path

from threading import Lock

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, Response

from app.config import Settings
from app.services.video_storage import find_video
from app.services.video_validation import VideoUnreadableError
from m3_yolo.api import detection_dir
from m3_yolo.pipeline import REPORT_NAME
from m4_density.api import density_dir

DENSITY_LEVELS = 99   # density cells are sent as whole numbers 0..99 (relative to this video's maximum)


def create_playback_router(settings: Settings) -> APIRouter:
    router = APIRouter(prefix="/api", tags=["Playback"])

    def video_or_404(video_id: str) -> Path:
        try:
            return find_video(video_id, settings)
        except VideoUnreadableError as err:
            raise HTTPException(404, detail={"error": "video_not_found", "message": str(err)})

    @router.get("/playback/{video_id}", summary="Counts, boxes and density grid for every sampled step")
    def playback(video_id: str) -> dict:
        video_path = video_or_404(video_id)
        try:
            report = json.loads((detection_dir(video_path) / REPORT_NAME).read_text(encoding="utf-8"))
            maps = np.load(density_dir(video_path) / "density_maps.npy")
        except (OSError, ValueError):
            raise HTTPException(409, detail={"error": "analysis_missing",
                                             "message": "run POST /api/analyze-video/{video_id} first"})
        width, height = report["frame_size"]["width"], report["frame_size"]["height"]
        steps = [{
            "frameIndex": f["frame_index"], "timeS": f["timestamp_s"], "count": f["person_count"],
            "boxes": [[round(min(max(v, 0.0), 1.0), 4) for v in
                       (d["bbox"][0] / width, d["bbox"][1] / height, d["bbox"][2] / width, d["bbox"][3] / height)]
                      for d in f.get("detections", [])],
        } for f in report["frames"]]
        peak = float(maps.max()) if maps.size else 0.0
        scaled = np.zeros(maps.shape, dtype=int) if peak <= 0 else np.rint(maps / peak * DENSITY_LEVELS).astype(int)
        return {"videoId": video_id, "fps": report["sampling"]["effective_fps"],
                "frameSize": {"width": width, "height": height},
                "grid": {"width": int(maps.shape[2]), "height": int(maps.shape[1])},
                "densityScale": "relative to the maximum cell value of this video (0 to 99); image space, not people per m2",
                "steps": steps, "density": scaled.reshape(len(scaled), -1).tolist()}

    decoder = Lock()  # Serialise concurrent browser frame prefetches.

    @router.get("/videos/{video_id}/frame/{frame_index}", summary="One frame as a JPEG")
    def frame(video_id: str, frame_index: int) -> Response:
        video_path = video_or_404(video_id)
        if frame_index < 0:
            raise HTTPException(422, detail={"error": "bad_frame_index", "message": "frame_index must be >= 0"})
        with decoder:
            capture = cv2.VideoCapture(str(video_path))
            try:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, image = capture.read()
            finally:
                capture.release()
        if not ok:
            raise HTTPException(404, detail={"error": "frame_not_found", "message": "no such frame in this video"})
        longest = max(image.shape[:2])
        if longest > 640:
            scale = 640 / longest
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        _, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 82])
        return Response(content=jpeg.tobytes(), media_type="image/jpeg")

    return router
