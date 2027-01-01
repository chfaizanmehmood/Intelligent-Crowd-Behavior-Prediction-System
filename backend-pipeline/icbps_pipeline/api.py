"""POST /api/analyze-video/{video_id} and GET /api/results/{video_id}."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

from fastapi import APIRouter, HTTPException, Query

from app.config import Settings
from app.services.video_storage import find_video
from app.services.video_validation import VideoUnreadableError
from m3_yolo.config import DetectionSettings
from m3_yolo.detector import PersonDetector, YoloPersonDetector
from m4_density.shared_config import AnalysisConfig, FeatureConfig, FlowConfig
from m6_abnormal.config import BehaviourConfig
from icbps_pipeline.services.orchestrator import (AlreadyRunningError, Stage, StageFailedError,
                                                  is_running, run_stages, video_lock)
from icbps_pipeline.services.results import build_results
from icbps_pipeline.services.stages import build_stages


def create_pipeline_router(
    settings: Settings,
    detector: PersonDetector | None = None,
    stage_factory: Callable[[Path, str], list[Stage]] | None = None,
) -> APIRouter:
    """`stage_factory` lets tests replace the heavy stages with fakes."""
    router = APIRouter(prefix="/api", tags=["Pipeline"])

    def get_detector() -> PersonDetector:
        nonlocal detector
        detector = detector or YoloPersonDetector.from_settings(DetectionSettings())
        return detector

    def default_factory(video_path: Path, video_id: str) -> list[Stage]:
        return build_stages(video_path, video_id, get_detector, AnalysisConfig(), FlowConfig(),
                            BehaviourConfig(), FeatureConfig())

    factory = stage_factory or default_factory

    def _video_or_404(video_id: str) -> Path:
        try:
            return find_video(video_id, settings)
        except VideoUnreadableError as err:
            raise HTTPException(404, detail={"error": "video_not_found", "message": str(err)})

    @router.post("/analyze-video/{video_id}", summary="Run the whole pipeline (M3 to M7)",
                 description="Runs `m3_detection -> m4_density -> m5_flow -> m6_behaviour -> "
                             "m7_features`. A stage is **skipped** when its saved result is "
                             "current. YOLO runs only if there is no detection report. Once a "
                             "stage is recomputed, all later ones are too. `force=true` "
                             "recomputes everything, including YOLO. The request waits until it "
                             "finishes.\n\nErrors: `404 video_not_found`, `409 already_running`, "
                             "`422`/`503`/`500 stage_failed` (the body has `failedStage`, "
                             "`causeCode` and the step list; earlier results stay saved).\n\n"
                             "Use POST /api/predict-risk/{video_id} or /api/forecast/{video_id} next.")
    def analyze_video(video_id: str,
                      force: bool = Query(False, description="Recompute every stage")) -> dict:
        video_path = _video_or_404(video_id)
        started = time.perf_counter()
        try:
            with video_lock(video_id):
                steps = run_stages(factory(video_path, video_id), force)
        except AlreadyRunningError as err:
            raise HTTPException(409, detail={"error": err.code, "message": str(err)})
        except StageFailedError as err:
            status = {"detector_unavailable": 503, "unexpected_error": 500}.get(err.cause_code, 422)
            raise HTTPException(status, detail={
                "error": err.code, "message": str(err), "failedStage": err.stage,
                "causeCode": err.cause_code, "stages": err.steps})
        return {"videoId": video_id, "status": "completed", "force": force,
                "totalSeconds": round(time.perf_counter() - started, 3), "stages": steps,
                "resultsUrl": f"/api/results/{video_id}", "notYetImplemented": {}}

    @router.get("/results/{video_id}", summary="All saved results for a video, combined",
                description="Reads the saved outputs only. Sections that do not exist are `null`; "
                            "`stages` says which exist and whether each is current or stale. "
                            "Risk and alerts are available at /api/risk/{video_id}. "
                            "Use POST /api/forecast/{video_id} for behaviour forecasts.\n\nErrors: `404 video_not_found`.")
    def get_results(video_id: str) -> dict:
        video_path = _video_or_404(video_id)
        return build_results(video_path, video_id, factory(video_path, video_id),
                             is_running(video_id))

    return router
