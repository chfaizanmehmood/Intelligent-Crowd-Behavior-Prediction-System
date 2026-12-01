"""FastAPI routes for M4, mounted by the M1/M2 app (app/main.py)."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query

from app.config import Settings
from app.services.video_storage import find_video
from app.services.video_validation import VideoUnreadableError
from m3_yolo.api import detection_dir
from m3_yolo.config import DetectionSettings
from m3_yolo.detector import DetectorUnavailableError, PersonDetector, YoloPersonDetector
from m3_yolo.pipeline import REPORT_NAME, run_detection

from m4_density.services.analysis import MAPS_NAME, RESULT_NAME, run_density
from m4_density.services.report_input import DensityError, ReportMissingError
from m4_density.shared_config import AnalysisConfig

_LIMITS = """
**What the numbers mean**

* `person_count` is the number of YOLOv8 detections. Its accuracy has **not** been measured.
* Density is **image-space only**: people per 10,000 image pixels. `physical_density_per_m2`
  is always `null` because the camera is not calibrated. Perspective makes regions near the top
  and bottom of the frame unfair to compare.
* Movement output is only the crowd centre of mass and the change of each region's share,
  taken from detections. There is **no speed and no direction**: nobody is tracked.
  Motion comes later from M5 optical flow.
* Results are saved as files. PostgreSQL storage is planned, not implemented.
"""


def density_dir(video_path: Path) -> Path:
    """storage/videos/<video_id>/density/ (next to the stored upload)."""
    return video_path.parent / "density"


def _error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status, detail={"error": code, "message": message})


def create_density_router(
    settings: Settings,
    detector: PersonDetector | None = None,
    config: AnalysisConfig | None = None,
) -> APIRouter:
    config = config or AnalysisConfig()
    router = APIRouter(prefix="/api", tags=["M4 density and movement"])

    def _video_or_404(video_id: str) -> Path:
        try:
            return find_video(video_id, settings)
        except VideoUnreadableError as err:
            raise _error(404, "video_not_found", str(err))

    def _run_m3_once(video_id: str, video_path: Path) -> None:
        """Call the existing M3 service; only used when no report exists yet."""
        nonlocal detector
        ds = DetectionSettings()
        detector = detector or YoloPersonDetector.from_settings(ds)
        try:
            run_detection(video_path, detector, detection_dir(video_path), ds, video_id=video_id)
        except DetectorUnavailableError as err:
            raise _error(503, err.code, str(err))
        except VideoUnreadableError as err:
            raise _error(422, err.code, str(err))

    @router.post("/analyze-density/{video_id}", summary="Run M4 density analysis and save it",
                 description="Reads the saved M3 detection report and writes `density.json` and "
                             "`density_maps.npy` into the video's storage folder. YOLO is **not** "
                             "re-run when a report exists.\n\nErrors: `404 video_not_found`, "
                             "`404 detection_report_missing`, `422 invalid_detection_report`, "
                             "`422 config_mismatch`, `422 video_unreadable`, "
                             "`503 detector_unavailable`.\n" + _LIMITS)
    def analyze_density(
        video_id: str,
        run_detection_if_missing: bool = Query(
            True, description="If there is no M3 report, run M3 detection once first. "
                              "Set false to get an error instead."),
    ) -> dict:
        video_path = _video_or_404(video_id)
        report_path = detection_dir(video_path) / REPORT_NAME
        detection_ran = False
        if not report_path.is_file() and run_detection_if_missing:
            _run_m3_once(video_id, video_path)
            detection_ran = True
        try:
            result = run_density(report_path, density_dir(video_path), config, video_id)
        except ReportMissingError as err:
            raise _error(404, err.code, f"{err} Run POST /api/videos/{video_id}/detect first.")
        except DensityError as err:
            raise _error(422, err.code, str(err))
        return {
            "videoId": video_id,
            "status": "density_analyzed",
            "detectionRanNow": detection_ran,
            "grid": {"width": config.grid_width, "height": config.grid_height},
            "mapsShape": result["density_maps"]["shape"],
            "summary": result["summary"],
            "resultUrl": f"/api/density/{video_id}",
        }

    @router.get("/density/{video_id}", summary="Get the saved M4 density result",
                description="Returns the saved `density.json` (per frame and per region). The "
                            f"maps stay in `{MAPS_NAME}` on the server.\n\nErrors: "
                            "`404 video_not_found`, `404 not_computed`.\n" + _LIMITS)
    def get_density(video_id: str) -> dict:
        path = density_dir(_video_or_404(video_id)) / RESULT_NAME
        if not path.is_file():
            raise _error(404, "not_computed",
                         f"Density has not been computed. Run POST /api/analyze-density/{video_id}.")
        return json.loads(path.read_text(encoding="utf-8"))

    return router
