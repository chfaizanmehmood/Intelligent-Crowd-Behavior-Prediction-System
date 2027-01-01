"""POST /api/live/{video_id}/start and GET /api/live/{video_id}?since=N  (live analysis of a recorded video).

DELETE /api/videos/{video_id}  (administrators) is here too, because it must not remove a video that is being analysed.
"""
from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path

import cv2
from fastapi import APIRouter, HTTPException, Request

from app.config import Settings
from app.services.video_storage import find_video
from app.services.video_validation import VideoUnreadableError
from icbps_pipeline import db as dbm
from icbps_pipeline.live import LiveAnalysis, saved_result
from icbps_pipeline.risk_api import DEFAULT_MODEL
from m3_yolo.config import DetectionSettings
from m3_yolo.detector import YoloPersonDetector
from m8_convlstm.data import WINDOW
from m8_convlstm.train import load_model


def sampled_steps(video_path: Path) -> int:
    """How many analysis steps the video will give: sampled frames minus the first (it has no movement yet)."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        fps, frames = float(cap.get(cv2.CAP_PROP_FPS)), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    if not fps > 0 or frames < 1:
        return 0
    step = max(1, round(fps / DetectionSettings().target_fps))
    return max(0, len(range(0, frames, step)) - 1)


def original_filename(video_path: Path) -> str:
    try:
        return json.loads((video_path.parent / "meta.json").read_text(encoding="utf-8"))["original_filename"]
    except (OSError, ValueError, KeyError):
        return video_path.name


def create_live_router(settings: Settings, detector=None, model_path: Path | None = None,
                       config_provider=None, window: int = WINDOW, session_factory=None,
                       jobs: dict[str, LiveAnalysis] | None = None) -> APIRouter:
    router = APIRouter(prefix="/api", tags=["Live analysis"])
    path = Path(model_path) if model_path else DEFAULT_MODEL
    jobs = {} if jobs is None else jobs                       # shared with the phone alerts
    guard = threading.Lock()
    cache: dict = {}

    def video_path_or_404(video_id: str) -> Path:
        try:
            return find_video(video_id, settings)
        except VideoUnreadableError as err:
            raise HTTPException(404, detail={"error": "video_not_found", "message": str(err)})

    def parts():
        if not path.exists():
            raise HTTPException(503, detail={"error": "model_not_available", "message": f"no trained model file at {path.name}"})
        if "model" not in cache:
            cache["model"] = load_model(path)
        if "detector" not in cache:
            cache["detector"] = detector or YoloPersonDetector.from_settings(DetectionSettings())
        return cache["detector"], cache["model"]

    def store(video_id: str, video_path: Path, result: dict, only_if_missing: bool = False) -> None:
        """Keep the finished numbers in the database too (dashboard, reports)."""
        if session_factory:
            with session_factory() as db:
                dbm.save_analysis(db, video_id, original_filename(video_path), result, only_if_missing)

    @router.post("/live/{video_id}/start", summary="Start analysing a video frame by frame")
    def start(video_id: str, request: Request, force: bool = False) -> dict:
        video_path = video_path_or_404(video_id)
        with guard:
            running = [j for j in jobs.values() if j.status in ("starting", "running")]
            if video_id in jobs and jobs[video_id] in running:
                return {"videoId": video_id, "status": jobs[video_id].status}
            if running:
                raise HTTPException(409, detail={"error": "busy", "message": "another video is being analysed; wait until it finishes"})
            saved = None if force else saved_result(video_path)
            if saved:
                store(video_id, video_path, saved, only_if_missing=True)
                return {"videoId": video_id, "status": "done"}
            total = sampled_steps(video_path)
            if total < window:
                raise HTTPException(422, detail={"error": "video_too_short", "message": f"the video must give at least {window} analysis steps"})
            det, model = parts()
            job = LiveAnalysis(video_id, video_path, total, det, model, path.name, config_provider, window,
                               on_done=lambda result: store(video_id, video_path, result))
            user = getattr(request.state, "user", None)
            if session_factory and user:
                with session_factory() as db:
                    dbm.ensure_video(db, video_id, original_filename(video_path), user["sub"])
            jobs[video_id] = job
            threading.Thread(target=job.run, daemon=True, name=f"live-{video_id[:8]}").start()
        return {"videoId": video_id, "status": "starting"}

    @router.get("/live/{video_id}", summary="Analysis so far (steps from `since`, risk, status)")
    def get_live(video_id: str, since: int = 0) -> dict:
        video_path = video_path_or_404(video_id)
        since = max(0, since)
        job = jobs.get(video_id)
        if job is not None:
            return job.snapshot(since)
        data = saved_result(video_path)
        if data is None:
            raise HTTPException(404, detail={"error": "not_started", "message": "start the analysis first"})
        forecast = data.get("forecast") or {}
        if session_factory and (not forecast.get("rows") or 0 not in forecast.get("horizonsS", [])):
            with session_factory() as db:
                saved = db.get(dbm.BehaviourForecast, video_id)
                if saved:
                    stored = json.loads(saved.payload)
                    if not forecast.get("rows") or 0 in stored.get("horizonsS", []):
                        data["forecast"] = stored
        data["steps"], data["from"] = data["steps"][since:], since
        return data

    @router.delete("/videos/{video_id}", summary="Delete a video, its results and its alerts for good (administrators)")
    def delete_video(video_id: str, request: Request) -> dict:
        user = getattr(request.state, "user", None)
        if session_factory is None or not user:                       # without accounts nobody is known to be an administrator
            raise HTTPException(403, detail={"error": "admin_only", "message": "this needs an administrator"})
        with guard, session_factory() as db:                          # `guard`: no analysis can start while this runs
            row = db.get(dbm.Video, video_id)
            try:
                path_ = find_video(video_id, settings)
            except VideoUnreadableError as err:
                if row is None:
                    raise HTTPException(404, detail={"error": "video_not_found", "message": str(err)})
                path_ = None                                          # the files are already gone; remove what is still listed
            if video_id in jobs and jobs[video_id].status in ("starting", "running"):
                raise HTTPException(409, detail={"error": "busy", "message": "this video is being analysed; wait until it finishes"})
            name = original_filename(path_) if path_ else row.filename
            folder = path_.parent if path_ else None
            aside = folder.with_name(folder.name + ".deleted") if folder else None
            if folder:
                try:
                    folder.rename(aside)                              # all or nothing: fails when a file is still open
                except OSError:
                    raise HTTPException(409, detail={"error": "busy", "message": "a file of this video is in use; try again in a moment"})
            try:
                dbm.delete_video_rows(db, video_id, name)
                db.commit()
            except Exception:
                db.rollback()
                if aside:
                    aside.rename(folder)                              # the database still has the video, so its files come back
                raise
            jobs.pop(video_id, None)
            if aside:
                shutil.rmtree(aside, ignore_errors=True)
            dbm.log_activity(db, user["sub"], "delete-video", name)
        return {"deleted": video_id, "filename": name}

    return router
