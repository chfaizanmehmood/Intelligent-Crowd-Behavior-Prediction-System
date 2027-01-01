"""Behaviour forecasts for recorded video. The original M9/M10 alert stream stays independent."""
import logging
import json
from icbps_pipeline import db as dbm
from threading import Lock

from fastapi import APIRouter, HTTPException

from app.services.video_storage import find_video
from app.services.video_validation import VideoUnreadableError
from m4_density.api import density_dir
from m4_density.shared_config import AnalysisConfig
from m5_flow.api import flow_dir
from m6_abnormal.api import behaviour_dir
from m7_features.services import builder
from m8_convlstm.operational_forecast import Stream, load_forecast

log = logging.getLogger(__name__)


class ForecastSession:
    """One stream per recording. A missing recovery bundle must never hide the legacy risk result."""

    def __init__(self):
        self.rows = []
        self.error = None
        self.stream = None
        try:
            self.stream = Stream(load_forecast())
        except Exception:
            log.exception("Could not load the behaviour forecast")
            self.error = "Forecast unavailable. Check the recovered model bundle on the server."

    def push(self, seconds, step):
        if not self.error:
            try:
                return self.stream.push(seconds, step)
            except Exception:
                log.exception("Forecast input or inference failed")
                self.error = "Forecast stopped. Check the recording timestamps and feature maps."
        return None

    def result(self):
        info = self.stream.describe() if self.stream else {}
        return {**info, "error": self.error, "rows": self.rows.copy()}


def create_forecast_router(settings, session_factory=None):
    """Recompute from validated saved M4-M6 inputs without modifying prior analysis files."""
    router = APIRouter(prefix="/api", tags=["Behaviour forecast"])
    busy = Lock()

    @router.post("/forecast/{video_id}")
    def forecast(video_id: str):
        try:
            video = find_video(video_id, settings)
        except VideoUnreadableError as err:
            raise HTTPException(404, detail={"error": err.code, "message": str(err)})
        if not busy.acquire(blocking=False):
            raise HTTPException(409, detail={"error": "busy", "message": "Another forecast is running."})
        try:
            inputs = builder.load_inputs(density_dir(video), flow_dir(video), behaviour_dir(video))
            builder.check_inputs(**inputs, config=AnalysisConfig(), video_id=video_id)
            features = builder.build_stack(inputs["density_maps"], inputs["flow_maps"])
            session = ForecastSession()
            for step, frame in zip(features, inputs["flow"]["frames"], strict=True):
                row = session.push(frame["timestamp_s"], step)
                if session.error:
                    raise HTTPException(503, detail={"error": "forecast_unavailable", "message": session.error})
                if row:
                    session.rows.append(row)
            result = session.result()
            if session_factory and result["rows"]:
                with session_factory() as db:
                    if db.get(dbm.Video, video_id):
                        db.merge(dbm.BehaviourForecast(video_id=video_id, payload=json.dumps(result, allow_nan=False)))
                        db.commit()
            return {"videoId": video_id, **result}
        except (builder.FeatureError, KeyError, TypeError, ValueError) as err:
            raise HTTPException(409, detail={"error": "analysis_required",
                                             "message": "Run video analysis before forecasting."}) from err
        finally:
            busy.release()

    return router
