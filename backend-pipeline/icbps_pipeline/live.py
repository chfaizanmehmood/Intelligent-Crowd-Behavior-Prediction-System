"""Live analysis of a RECORDED video: frame by frame, results available as soon as they exist.

The user can watch the video while it is still being analysed, but cannot move past the part that is analysed
(the screen limits the slider to `processedSteps`). One background thread per video does, for every sampled frame
(5 per second):  person detection (M3) -> density map (M4) -> optical flow to the previous frame (M5) -> one
feature step (M7 layout: density, flow-x, flow-y) -> ConvLSTM probabilities for the last WINDOW steps (M8) ->
risk levels (M9) -> alerts (M10).

It reuses the same functions as the batch pipeline, so the feature array is identical to the one the batch
pipeline builds (a test compares them). Saved at the end: <video folder>/live/live.json and risk/risk.json.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from app.services.frame_extraction import iter_frames
from icbps_pipeline.risk_api import NOTES, RISK_NAME, risk_dir
from m10_alerts.alerts import AlertConfig, generate_alerts
from m3_yolo.config import DetectionSettings
from m4_density.services.density import density_map, feet_points
from m4_density.shared_config import AnalysisConfig, FlowConfig
from m5_flow.services.flow_maths import dense_flow, grid_flow, pixel_cell_index
from m8_convlstm.data import FPS, HORIZONS, WINDOW
from m8_convlstm.train import predict_probabilities
from m9_risk.risk import LEVEL_NAMES, RiskConfig, assess

LIVE_NAME = "live.json"


def live_dir(video_path: Path) -> Path:
    return video_path.parent / "live"


class LiveAnalysis:
    """State of one running or finished analysis. All reads go through snapshot()."""

    def __init__(self, video_id: str, video_path: Path, total_steps: int, detector, model, model_name: str,
                 config_provider=None, window: int = WINDOW):
        self.video_id, self.video_path, self.total_steps = video_id, video_path, total_steps
        self.detector, self.model, self.model_name, self.window = detector, model, model_name, window
        self.provider = config_provider
        self.lock = threading.Lock()
        self.status, self.error = "starting", None
        self.steps: list[dict] = []          # per step: frameIndex, timeS, count, boxes, density
        self.features: list[np.ndarray] = []
        self.probs: list[np.ndarray] = []
        self.started = time.perf_counter()
        self.finished_after_s: float | None = None
        self.frame_size = None

    # ---- the work ------------------------------------------------------------------------------------------
    def run(self) -> None:
        try:
            self._run()
        except Exception as err:  # shown on the screen, never silently lost
            with self.lock:
                self.status, self.error = "error", str(err) or err.__class__.__name__

    def _run(self) -> None:
        analysis, flow_cfg = AnalysisConfig(), FlowConfig()
        gw, gh, sigma = analysis.grid_width, analysis.grid_height, analysis.gaussian_sigma_cells
        net, mean, std = self.model
        previous, cell_index = None, None
        for sample in iter_frames(self.video_path, DetectionSettings().target_fps, DetectionSettings().max_side):
            h, w = sample.image.shape[:2]
            detections = [d.to_dict() for d in self.detector.detect(sample.image)]
            gray = cv2.cvtColor(sample.image, cv2.COLOR_BGR2GRAY)
            if previous is not None:
                if cell_index is None:
                    cell_index = pixel_cell_index(w, h, gw, gh)
                dens = density_map(feet_points(detections), w, h, gw, gh, sigma)
                moved = grid_flow(dense_flow(previous, gray, flow_cfg), cell_index, gw, gh)
                step = np.concatenate([dens[None], (moved[0] / w)[None], (moved[1] / h)[None]]).astype(np.float32)
                row = {"frameIndex": int(sample.index), "timeS": round(float(sample.time_s), 3), "count": len(detections),
                       "boxes": [[round(min(max(v, 0.0), 1.0), 4) for v in
                                  (d["bbox"][0] / w, d["bbox"][1] / h, d["bbox"][2] / w, d["bbox"][3] / h)] for d in detections],
                       "speed": round(float(np.hypot(step[1], step[2]).mean()), 5),
                       "density": np.round(dens, 2).reshape(-1).tolist()}
                self.features.append(step)
                if len(self.features) >= self.window:
                    _, p = predict_probabilities(net, np.stack(self.features[-self.window:]), mean, std, self.window)
                    self.probs.append(p[0])
                with self.lock:
                    self.frame_size = {"width": int(w), "height": int(h)}
                    self.steps.append(row)
                    self.status = "running"
            previous = gray
        with self.lock:
            self.status = "done"
            self.finished_after_s = round(time.perf_counter() - self.started, 2)
        self._save()

    # ---- risk from what exists so far ----------------------------------------------------------------------
    def _configs(self):
        return self.provider() if self.provider else (RiskConfig(), AlertConfig())

    def risk_so_far(self) -> dict | None:
        with self.lock:
            probs, steps = list(self.probs), list(self.steps)
        if not probs:
            return None
        risk_cfg, alert_cfg = self._configs()
        result = assess(np.stack(probs), risk_cfg)
        horizons_s = [h / FPS for h in HORIZONS]
        times = np.array([s["timeS"] for s in steps][self.window - 1: self.window - 1 + len(probs)], dtype=float)
        alerts = generate_alerts(times, result["level"], horizons_s, alert_cfg)
        now = result["level"][:, 0]
        return {"videoId": self.video_id, "model": self.model_name, "horizonsS": horizons_s, "levelNames": list(LEVEL_NAMES),
                "riskConfig": asdict(risk_cfg), "alertConfig": asdict(alert_cfg),
                "timeS": [round(float(t), 3) for t in times], "score": np.round(result["score"], 4).tolist(),
                "level": result["level"].tolist(),
                "summary": {"windows": int(len(probs)),
                            "shareOfWindowsNow": {n: round(float((now == i).mean()), 4) for i, n in enumerate(LEVEL_NAMES)},
                            "highestLevelNow": LEVEL_NAMES[int(now.max())],
                            "highestLevelAnyHorizon": LEVEL_NAMES[int(result["level"].max())], "alertCount": len(alerts)},
                "alerts": alerts, "notes": NOTES}

    def snapshot(self, since: int = 0) -> dict:
        risk = self.risk_so_far()
        with self.lock:
            return {"videoId": self.video_id, "status": self.status, "error": self.error,
                    "processedSteps": len(self.steps), "totalSteps": self.total_steps, "from": since,
                    "frameSize": self.frame_size, "grid": {"width": 32, "height": 18},
                    "processingSeconds": self.finished_after_s, "steps": self.steps[since:], "risk": risk}

    def _save(self) -> None:
        folder = live_dir(self.video_path); folder.mkdir(parents=True, exist_ok=True)
        full = self.snapshot(0)
        (folder / LIVE_NAME).write_text(json.dumps(full), encoding="utf-8")
        if full["risk"]:
            target = risk_dir(self.video_path); target.mkdir(parents=True, exist_ok=True)
            (target / RISK_NAME).write_text(json.dumps(full["risk"]), encoding="utf-8")
