"""FastAPI routes for M7, mounted by the M1/M2 app (app/main.py)."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException

from app.config import Settings
from app.services.video_storage import find_video
from app.services.video_validation import VideoUnreadableError
from m4_density.api import density_dir
from m4_density.shared_config import AnalysisConfig, FeatureConfig
from m5_flow.api import flow_dir
from m6_abnormal.api import behaviour_dir
from m7_features.services.builder import (
    MANIFEST_NAME,
    BehaviourMissingError,
    DensityMissingError,
    FeatureError,
    FlowMissingError,
    run_build,
)

_NOTES = """
**Stack:** `features.npy` float32 `(T, 3, H, W)`: density, normalised flow-x, normalised flow-y.
T = sampled frames - 1; step k holds the density of sampled frame k+1 and the flow ending there.
Values are **not scaled**. Missing scalar values are NaN with `scalars_mask` False, never 0.

M7 runs **no model**: no training, prediction or classification. The prediction horizon and
labels are not decided here.
"""


def features_dir(video_path: Path) -> Path:
    """storage/videos/<video_id>/features/ (next to the stored upload)."""
    return video_path.parent / "features"


def _error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status, detail={"error": code, "message": message})


def create_features_router(settings: Settings, config: AnalysisConfig | None = None,
                           feature_config: FeatureConfig | None = None) -> APIRouter:
    router = APIRouter(prefix="/api", tags=["M7 spatiotemporal features"])

    def _video_or_404(video_id: str) -> Path:
        try:
            return find_video(video_id, settings)
        except VideoUnreadableError as err:
            raise _error(404, "video_not_found", str(err))

    @router.post("/build-features/{video_id}", summary="Build the M7 feature arrays",
                 description="Reads the saved M4, M5 and M6 results. **Run M4, M5, M6 first.**\n\n"
                             "Errors: `404 video_not_found`, `404 density_not_computed`, "
                             "`404 flow_not_computed`, `404 behaviour_not_computed`, "
                             "`422 invalid_input`, `422 config_mismatch`, `422 frame_mismatch`, "
                             "`422 stale_input`.\n" + _NOTES)
    def build_endpoint(video_id: str) -> dict:
        video_path = _video_or_404(video_id)
        try:
            manifest = run_build(density_dir(video_path), flow_dir(video_path),
                                 behaviour_dir(video_path), features_dir(video_path),
                                 config, feature_config, video_id)
        except DensityMissingError as err:
            raise _error(404, err.code, f"{err} Run POST /api/analyze-density/{video_id} first.")
        except FlowMissingError as err:
            raise _error(404, err.code, f"{err} Run POST /api/analyze-flow/{video_id} first.")
        except BehaviourMissingError as err:
            raise _error(404, err.code, f"{err} Run POST /api/analyze-behaviour/{video_id} first.")
        except FeatureError as err:
            raise _error(422, err.code, str(err))
        return {
            "videoId": video_id,
            "status": "features_built",
            "shapes": manifest["shapes"],
            "windows": manifest["windows"]["count"],
            "windowSteps": manifest["windows"]["window_steps"],
            "windowStride": manifest["windows"]["window_stride"],
            "message": manifest["windows"]["message"],
            "manifestUrl": f"/api/features/{video_id}",
        }

    @router.get("/features/{video_id}", summary="Get the M7 manifest (not the arrays)",
                description="Returns `features_manifest.json`. The arrays stay on the server.\n\n"
                            "Errors: `404 video_not_found`, `404 not_computed`.\n" + _NOTES)
    def get_manifest(video_id: str) -> dict:
        path = features_dir(_video_or_404(video_id)) / MANIFEST_NAME
        if not path.is_file():
            raise _error(404, "not_computed",
                         f"Features have not been built. Run POST /api/build-features/{video_id}.")
        return json.loads(path.read_text(encoding="utf-8"))

    return router
