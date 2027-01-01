"""FastAPI application: the API layer from the Phase 2 SDS.

Run (from the backend folder):   uvicorn app.main:app --reload
Interactive docs:                http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import sys

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.config import BACKEND_ROOT, Settings

# M3 (YOLOv8 person detection) lives in the sibling folder backend-m3-yolo.
_M3_DIR = BACKEND_ROOT.parent / "backend-m3-yolo"
if str(_M3_DIR) not in sys.path:
    sys.path.append(str(_M3_DIR))
from m3_yolo.api import create_detection_router  # noqa: E402

# M4 (density and movement analysis) lives in the sibling folder backend-m4-density.
_M4_DIR = BACKEND_ROOT.parent / "backend-m4-density"
if str(_M4_DIR) not in sys.path:
    sys.path.append(str(_M4_DIR))
from m4_density.api import create_density_router  # noqa: E402

# M5 (optical flow) lives in the sibling folder backend-m5-flow.
_M5_DIR = BACKEND_ROOT.parent / "backend-m5-flow"
if str(_M5_DIR) not in sys.path:
    sys.path.append(str(_M5_DIR))
from m5_flow.api import create_flow_router  # noqa: E402

# M6 (abnormal behaviour rules) lives in the sibling folder backend-m6-abnormal.
_M6_DIR = BACKEND_ROOT.parent / "backend-m6-abnormal"
if str(_M6_DIR) not in sys.path:
    sys.path.append(str(_M6_DIR))
from m6_abnormal.api import create_behaviour_router  # noqa: E402

# M7 (spatiotemporal features) lives in the sibling folder backend-m7-features.
_M7_DIR = BACKEND_ROOT.parent / "backend-m7-features"
if str(_M7_DIR) not in sys.path:
    sys.path.append(str(_M7_DIR))
from m7_features.api import create_features_router  # noqa: E402

# The integrated pipeline lives in the sibling folder backend-pipeline.
_PIPELINE_DIR = BACKEND_ROOT.parent / "backend-pipeline"
if str(_PIPELINE_DIR) not in sys.path:
    sys.path.append(str(_PIPELINE_DIR))
from icbps_pipeline.api import create_pipeline_router  # noqa: E402

# M8 (ConvLSTM), M9 (risk levels) and M10 (alerts) feed the risk endpoints of the pipeline folder.
for _name in ("backend-m8-convlstm", "backend-m9-risk", "backend-m10-alerts"):
    _dir = BACKEND_ROOT.parent / _name
    if str(_dir) not in sys.path:
        sys.path.append(str(_dir))
from icbps_pipeline.risk_api import create_risk_router  # noqa: E402
from icbps_pipeline.playback_api import create_playback_router  # noqa: E402
from icbps_pipeline.live_api import create_live_router  # noqa: E402
from icbps_pipeline.forecast_api import create_forecast_router  # noqa: E402
from app.services.video_storage import store_video
from app.services.video_validation import (
    EmptyFileError,
    FileTooLargeError,
    UnsupportedFormatError,
    VideoValidationError,
)

# Which HTTP status each validation failure maps to.
_STATUS_BY_ERROR = {
    UnsupportedFormatError: 415,
    FileTooLargeError: 413,
    EmptyFileError: 422,
}


def create_app(settings: Settings | None = None, detector=None, accounts=None) -> FastAPI:
    """Build the app. Tests pass their own Settings (temporary storage, tiny limits)
    and, for M3, a mocked person detector.

    accounts = (session_factory, secret) switches on login, access control, the activity log and the stored
    alerts/settings (database). Without it the API is open, as in the module tests."""
    settings = settings or Settings()
    app = FastAPI(title="ICBPS Backend", version="0.1.0")
    app.state.settings = settings

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/api/upload-video", status_code=201)
    def upload_video(file: UploadFile) -> dict:
        """Validate and store a recorded video (Phase 2 API table, US-01)."""
        try:
            stored = store_video(file.file, file.filename or "", settings)
        except VideoValidationError as err:
            status = _STATUS_BY_ERROR.get(type(err), 422)
            raise HTTPException(
                status_code=status,
                detail={"error": err.code, "message": str(err)},
            )
        return {
            "videoId": stored.video_id,
            # "uploaded" = saved and validated; no analysis has been run yet.
            "status": "uploaded",
            "filename": stored.original_filename,
            "sizeBytes": stored.size_bytes,
            "fps": stored.info.fps,
            "frameCount": stored.info.frame_count,
            "width": stored.info.width,
            "height": stored.info.height,
            "durationSeconds": round(stored.info.duration_s, 2),
        }

    # M3: POST /api/videos/{video_id}/detect, GET /api/videos/{video_id}/detections
    app.include_router(create_detection_router(settings, detector))

    # M4: POST /api/analyze-density/{video_id}, GET /api/density/{video_id}
    app.include_router(create_density_router(settings, detector))

    # M5: POST /api/analyze-flow/{video_id}, GET /api/flow/{video_id}
    app.include_router(create_flow_router(settings))

    # M6: POST /api/analyze-behaviour/{video_id}, GET /api/behaviour/{video_id}
    app.include_router(create_behaviour_router(settings))

    # M7: POST /api/build-features/{video_id}, GET /api/features/{video_id}
    app.include_router(create_features_router(settings))

    # Pipeline: POST /api/analyze-video/{video_id}, GET /api/results/{video_id}
    app.include_router(create_pipeline_router(settings, detector))
    provider, live_jobs = None, {}
    if accounts:
        from icbps_pipeline import db as dbm
        from icbps_pipeline.accounts_api import create_accounts_router, install_access_control
        from m9_risk.risk import RiskConfig
        from m10_alerts.alerts import AlertConfig
        session_factory, secret = accounts

        def provider():
            with session_factory() as db:
                s = dbm.get_settings(db)
            return (RiskConfig(warning_threshold=s["warning_threshold"], danger_threshold=s["danger_threshold"]),
                    AlertConfig(cooldown_s=s["cooldown_s"], min_predicted_level=int(s["min_predicted_level"])))

        install_access_control(app, session_factory, secret)
        app.include_router(create_accounts_router(settings, session_factory, secret))
        from icbps_pipeline.reports_api import create_reports_router
        app.include_router(create_reports_router(settings, session_factory))
        from icbps_pipeline.phone_api import create_phone_router
        app.include_router(create_phone_router(settings, session_factory, live_jobs))
    app.include_router(create_risk_router(settings, config_provider=provider))
    app.include_router(create_playback_router(settings))
    app.include_router(create_forecast_router(settings, accounts[0] if accounts else None))
    app.include_router(create_live_router(settings, detector, config_provider=provider,
                                          session_factory=accounts[0] if accounts else None, jobs=live_jobs))

    # Lets the React dev server (Vite, port 5173) call this API from the browser.
    # Added last = outermost, so refusals (401, 403) also carry the headers the browser needs to read them.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    return app



def _accounts_from_environment():
    """Login and database are on when ICBPS_DATABASE_URL is configured (see scripts/setup_database.py)."""
    from icbps_pipeline import db as dbm
    try:
        url = dbm.database_url()
    except RuntimeError:
        print("WARNING: no database configured: the API runs WITHOUT login. Run scripts/setup_database.py.")
        return None
    import os
    secret = os.environ.get("ICBPS_JWT_SECRET") or dbm.jwt_secret()
    return dbm.make_session_factory(url), secret


app = create_app(accounts=_accounts_from_environment())
