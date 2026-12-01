"""FastAPI routes for M6, mounted by the M1/M2 app (app/main.py)."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException

from app.config import Settings
from app.services.video_storage import find_video
from app.services.video_validation import VideoUnreadableError
from m4_density.api import density_dir
from m5_flow.api import flow_dir
from m6_abnormal.config import BehaviourConfig
from m6_abnormal.services.analysis import (
    DEFINITIONS,
    RESULT_NAME,
    BehaviourError,
    DensityMissingError,
    FlowMissingError,
    InvalidDensityError,
    run_behaviour,
)

_NOTES = ("\n\n**These rules are operational definitions, not ground truth, and are not validated "
          "against labelled abnormal footage.** M6 does not output Safe/Warning/Dangerous (M9) "
          "and does not replace ConvLSTM.\n\n"
          + "\n".join(f"* `{name}`: {text}" for name, text in DEFINITIONS.items()))


def behaviour_dir(video_path: Path) -> Path:
    """storage/videos/<video_id>/behaviour/ (next to the stored upload)."""
    return video_path.parent / "behaviour"


def _error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status, detail={"error": code, "message": message})


def create_behaviour_router(settings: Settings,
                            config: BehaviourConfig | None = None) -> APIRouter:
    config = config or BehaviourConfig()
    router = APIRouter(prefix="/api", tags=["M6 behaviour rules"])

    def _video_or_404(video_id: str) -> Path:
        try:
            return find_video(video_id, settings)
        except VideoUnreadableError as err:
            raise _error(404, "video_not_found", str(err))

    @router.post("/analyze-behaviour/{video_id}", summary="Run M6 behaviour rules and save them",
                 description="Reads the saved M4 and M5 results. **Run M4, then M5, first.**\n\n"
                             "Errors: `404 video_not_found`, `404 density_not_computed`, "
                             "`404 flow_not_computed`, `422 invalid_density_result`, "
                             "`422 invalid_input`, `422 frame_mismatch`, `422 stale_flow`." + _NOTES)
    def analyze_behaviour_endpoint(video_id: str) -> dict:
        video_path = _video_or_404(video_id)
        try:
            result = run_behaviour(density_dir(video_path), flow_dir(video_path),
                                   behaviour_dir(video_path), config, video_id)
        except DensityMissingError as err:
            raise _error(404, err.code, f"{err} Run POST /api/analyze-density/{video_id} first, "
                                        f"then POST /api/analyze-flow/{video_id}.")
        except FlowMissingError as err:
            raise _error(404, err.code, f"{err} Run POST /api/analyze-flow/{video_id} first.")
        except (InvalidDensityError, BehaviourError) as err:
            raise _error(422, err.code, str(err))
        return {
            "videoId": video_id,
            "status": "behaviour_analyzed",
            "note": "Rule-based indicators; not ground truth and not a risk classification.",
            "summary": result["summary"],
            "events": result["events"],
            "resultUrl": f"/api/behaviour/{video_id}",
        }

    @router.get("/behaviour/{video_id}", summary="Get the saved M6 behaviour result",
                description="Returns the saved `behaviour.json`.\n\nErrors: "
                            "`404 video_not_found`, `404 not_computed`." + _NOTES)
    def get_behaviour(video_id: str) -> dict:
        path = behaviour_dir(_video_or_404(video_id)) / RESULT_NAME
        if not path.is_file():
            raise _error(404, "not_computed", "Behaviour has not been computed. Run "
                                              f"POST /api/analyze-behaviour/{video_id}.")
        return json.loads(path.read_text(encoding="utf-8"))

    return router
