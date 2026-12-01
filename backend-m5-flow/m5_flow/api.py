"""FastAPI routes for M5, mounted by the M1/M2 app (app/main.py)."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException

from app.config import Settings
from app.services.video_storage import find_video
from app.services.video_validation import VideoUnreadableError
from m4_density.api import density_dir
from m4_density.shared_config import AnalysisConfig, FlowConfig
from m5_flow.services.analysis import (
    MAPS_NAME,
    RESULT_NAME,
    DensityMissingError,
    FlowError,
    ReportNeededError,
    run_flow,
)

_NOTES = """
**Pairing rule:** flow *k* is between sampled frames *k-1* and *k* and carries the `frame_index`
of the later frame. T sampled frames give T-1 flows.

**Units:** pixels per sampled step, pixels per second, and normalised (fraction of frame width or
height per step). There are **no metres per second**: the camera is not calibrated.
Direction: 0 right, 90 down, 180 left, 270 up.

**Whole-frame vs crowd-only:** `whole_frame` / `whole_region` use every cell. `crowd_only` and
`opposing_score` use only crowd cells: by default, cells covered by a detected person's box
(from M3's saved report).

M5 measures motion only and labels nothing as abnormal. Optical flow also picks up shadows,
reflections and noise; its accuracy has not been measured.
"""


def flow_dir(video_path: Path) -> Path:
    """storage/videos/<video_id>/flow/ (next to the stored upload)."""
    return video_path.parent / "flow"


def _error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status, detail={"error": code, "message": message})


def create_flow_router(settings: Settings, config: AnalysisConfig | None = None,
                       flow_config: FlowConfig | None = None) -> APIRouter:
    config = config or AnalysisConfig()
    flow_config = flow_config or FlowConfig()
    router = APIRouter(prefix="/api", tags=["M5 optical flow"])

    def _video_or_404(video_id: str) -> Path:
        try:
            return find_video(video_id, settings)
        except VideoUnreadableError as err:
            raise _error(404, "video_not_found", str(err))

    @router.post("/analyze-flow/{video_id}", summary="Run M5 optical flow and save it",
                 description="Computes Farneback flow on the clean sampled frames. **Run M4 first**; "
                             "M5 does not run it for you.\n\nErrors: `404 video_not_found`, "
                             "`404 density_not_computed`, `404 detection_report_missing`, "
                             "`422 invalid_detection_report`, `422 invalid_density_result`, "
                             "`422 config_mismatch`, `422 frame_mismatch`, `422 not_enough_frames`, "
                             "`422 video_unreadable`.\n" + _NOTES)
    def analyze_flow_endpoint(video_id: str) -> dict:
        video_path = _video_or_404(video_id)
        try:
            result = run_flow(video_path, density_dir(video_path), flow_dir(video_path),
                              config, flow_config, video_id)
        except DensityMissingError as err:
            raise _error(404, err.code, f"{err} Run POST /api/analyze-density/{video_id} first.")
        except ReportNeededError as err:
            raise _error(404, err.code, f"{err} Run POST /api/videos/{video_id}/detect, then "
                                        f"POST /api/analyze-density/{video_id}.")
        except FlowError as err:
            raise _error(422, err.code, str(err))
        except VideoUnreadableError as err:
            raise _error(422, err.code, str(err))
        return {
            "videoId": video_id,
            "status": "flow_analyzed",
            "flowSteps": result["summary"]["flow_steps"],
            "flowMapsShape": result["flow_maps"]["shape"],
            "summary": result["summary"],
            "resultUrl": f"/api/flow/{video_id}",
        }

    @router.get("/flow/{video_id}", summary="Get the saved M5 flow result",
                description=f"Returns the saved `flow.json`. Arrays stay on the server (`{MAPS_NAME}`)."
                            "\n\nErrors: `404 video_not_found`, `404 not_computed`.\n" + _NOTES)
    def get_flow(video_id: str) -> dict:
        path = flow_dir(_video_or_404(video_id)) / RESULT_NAME
        if not path.is_file():
            raise _error(404, "not_computed",
                         f"Flow has not been computed. Run POST /api/analyze-flow/{video_id}.")
        return json.loads(path.read_text(encoding="utf-8"))

    return router
