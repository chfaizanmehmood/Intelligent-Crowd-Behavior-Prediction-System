"""POST /api/predict-risk/{video_id} and GET /api/risk/{video_id}.

Reads the M7 feature arrays of an analysed video, runs the saved ConvLSTM (M8), turns its
probabilities into Safe / Warning / Dangerous for now, +1 s, +3 s and +5 s (M9) and generates alert
events (M10). The result is saved in <video folder>/risk/risk.json.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from fastapi import APIRouter, HTTPException

from app.config import Settings
from app.services.video_storage import find_video
from app.services.video_validation import VideoUnreadableError
from m10_alerts.alerts import AlertConfig, generate_alerts
from m7_features.api import features_dir
from m7_features.services.builder import MANIFEST_NAME
from m8_convlstm.data import FPS, HORIZONS, WINDOW
from m8_convlstm.train import load_model, predict_probabilities
from m9_risk.risk import LEVEL_NAMES, RiskConfig, assess

RISK_NAME = "risk.json"
DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "data" / "models" / "convlstm_h32-32_s0.pt"
NOTES = [
    "The ConvLSTM was trained on the MED dataset (acted videos, panic labels only). It detects panic-like "
    "movement; early prediction was NOT shown to work on other footage (see evidence/M8_*).",
    "Warning is not a learned class: it is the score range between the Warning and Dangerous thresholds "
    "(operational definition, thresholds not tuned).",
    "Group-level analysis only. People are detected in each frame just to count them and build the density "
    "map; no one is identified, given an ID or followed from frame to frame.",
]


def risk_dir(video_path: Path) -> Path:
    return features_dir(video_path).parent / "risk"


def create_risk_router(settings: Settings, model_path: Path | None = None, config_provider=None) -> APIRouter:
    """config_provider() -> (RiskConfig, AlertConfig) lets the saved System Settings change the thresholds."""
    router = APIRouter(prefix="/api", tags=["Risk"])
    path = Path(model_path) if model_path else DEFAULT_MODEL
    loaded: dict = {}

    def model():
        if not path.exists():
            raise HTTPException(503, detail={"error": "model_not_available",
                                             "message": f"no trained model file at {path.name}"})
        if "m" not in loaded:
            loaded["m"] = load_model(path)
        return loaded["m"]

    def video_path_or_404(video_id: str) -> Path:
        try:
            return find_video(video_id, settings)
        except VideoUnreadableError as err:
            raise HTTPException(404, detail={"error": "video_not_found", "message": str(err)})

    @router.post("/predict-risk/{video_id}", summary="ConvLSTM prediction, risk levels and alerts (M8 to M10)")
    def predict_risk(video_id: str) -> dict:
        video_path = video_path_or_404(video_id)
        folder = features_dir(video_path)
        try:
            manifest = json.loads((folder / MANIFEST_NAME).read_text(encoding="utf-8"))
            x = np.load(folder / "features.npy")
        except (OSError, ValueError):
            raise HTTPException(409, detail={"error": "features_missing",
                                             "message": "run POST /api/analyze-video/{video_id} first"})
        net, mean, std = model()
        ends, probs = predict_probabilities(net, x, mean, std, WINDOW)
        if len(ends) == 0:
            raise HTTPException(422, detail={"error": "video_too_short",
                                             "message": f"need at least {WINDOW} analysed steps"})
        risk_config, alert_config = config_provider() if config_provider else (RiskConfig(), AlertConfig())
        result = assess(probs, risk_config)
        horizons_s = [h / FPS for h in HORIZONS]
        times = np.asarray(manifest["steps"]["time_s"], dtype=float)[ends]
        alerts = generate_alerts(times, result["level"], horizons_s, alert_config)
        now = result["level"][:, 0]
        out = {
            "videoId": video_id, "model": path.name, "horizonsS": horizons_s,
            "levelNames": list(LEVEL_NAMES), "riskConfig": asdict(risk_config),
            "alertConfig": asdict(alert_config),
            "timeS": [round(float(t), 3) for t in times],
            "score": np.round(result["score"], 4).tolist(), "level": result["level"].tolist(),
            "summary": {"windows": int(len(ends)),
                        "shareOfWindowsNow": {n: round(float((now == i).mean()), 4) for i, n in enumerate(LEVEL_NAMES)},
                        "highestLevelNow": LEVEL_NAMES[int(now.max())],
                        "highestLevelAnyHorizon": LEVEL_NAMES[int(result["level"].max())],
                        "alertCount": len(alerts)},
            "alerts": alerts, "notes": NOTES,
        }
        target = risk_dir(video_path)
        target.mkdir(parents=True, exist_ok=True)
        (target / RISK_NAME).write_text(json.dumps(out), encoding="utf-8")
        return out

    @router.get("/risk/{video_id}", summary="The saved risk result of a video")
    def get_risk(video_id: str) -> dict:
        file = risk_dir(video_path_or_404(video_id)) / RISK_NAME
        if not file.exists():
            raise HTTPException(404, detail={"error": "risk_not_computed",
                                             "message": "run POST /api/predict-risk/{video_id} first"})
        return json.loads(file.read_text(encoding="utf-8"))

    return router
