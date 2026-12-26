"""The five real stages. `run` calls the module's existing service; `state` only checks
whether the saved result still belongs to the current inputs and settings."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from m3_yolo.api import detection_dir
from m3_yolo.config import DetectionSettings
from m3_yolo.pipeline import REPORT_NAME, run_detection
from m4_density.api import density_dir
from m4_density.services.analysis import MAPS_NAME as DENSITY_MAPS
from m4_density.services.analysis import RESULT_NAME as DENSITY_JSON
from m4_density.services.analysis import run_density
from m4_density.services.report_input import load_report
from m4_density.shared_config import AnalysisConfig, FeatureConfig, FlowConfig
from m5_flow.api import flow_dir
from m5_flow.services.analysis import CELLS_NAME, density_fingerprint, run_flow
from m5_flow.services.analysis import MAPS_NAME as FLOW_MAPS
from m5_flow.services.analysis import RESULT_NAME as FLOW_JSON
from m6_abnormal.api import behaviour_dir
from m6_abnormal.config import BehaviourConfig
from m6_abnormal.services.analysis import RESULT_NAME as BEHAVIOUR_JSON
from m6_abnormal.services.analysis import run_behaviour
from m7_features.api import features_dir
from m7_features.services.builder import (FEATURES_NAME, MANIFEST_NAME, MASK_NAME, SCALARS_NAME,
                                          describe_sources, run_build, source_files)
from icbps_pipeline.services.orchestrator import CURRENT, MISSING, STALE, Stage

STAGE_NAMES = ("m3_detection", "m4_density", "m5_flow", "m6_behaviour", "m7_features")
_SHARED_KEYS = ("grid_width", "grid_height", "region_columns", "region_rows", "sampling_fps",
                "max_side")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _state(files: list[Path], is_current) -> str:
    """MISSING if a file is absent; STALE if outdated or unreadable; otherwise CURRENT."""
    if not all(path.is_file() for path in files):
        return MISSING
    try:
        return CURRENT if is_current() else STALE
    except (OSError, ValueError, KeyError, TypeError):
        return STALE


def _matches(saved: dict, expected: dict) -> bool:
    return all(saved.get(key) == value for key, value in expected.items())


def build_stages(video_path: Path, video_id: str, get_detector, config: AnalysisConfig,
                 flow_config: FlowConfig, behaviour_config: BehaviourConfig,
                 feature_config: FeatureConfig, grid_flows: list | None = None) -> list[Stage]:
    det, den = detection_dir(video_path), density_dir(video_path)
    flo, beh, fea = flow_dir(video_path), behaviour_dir(video_path), features_dir(video_path)
    report_path = det / REPORT_NAME
    analysis_keys = {key: getattr(config, key) for key in _SHARED_KEYS}

    # M3: only ever re-run when its report is missing (or force=true).
    def run_m3():
        settings = DetectionSettings()
        run_detection(video_path, get_detector(), det, settings, video_id=video_id)

    def numbers_m3():
        report = load_report(report_path)  # a damaged report gives invalid_detection_report
        counts = [f["person_count"] for f in report["frames"]]
        return {"frames": len(counts), "totalDetections": sum(counts),
                "meanPersonCount": round(sum(counts) / len(counts), 3), "maxPersonCount": max(counts)}

    def m4_current():
        saved = read_json(den / DENSITY_JSON)
        return (saved["schema_version"] == 2 and _matches(saved["config"], asdict(config))
                and saved["input"]["report_created_at"] == read_json(report_path)["created_at"])

    def numbers_m4():
        s = read_json(den / DENSITY_JSON)["summary"]
        return {"frames": s["frames"], "totalDetections": s["total_detections"],
                "meanPersonCount": s["mean_person_count"], "maxPersonCount": s["max_person_count"],
                "peakFrameIndex": s["peak_frame_index"]}

    def m5_current():
        saved, density = read_json(flo / FLOW_JSON), read_json(den / DENSITY_JSON)
        return (saved["schema_version"] == 2
                and _matches(saved["config"], {**analysis_keys, **asdict(flow_config)})
                and saved["input"]["density_fingerprint"]
                == density_fingerprint(density, np.load(den / DENSITY_MAPS, allow_pickle=False))
                and (flow_config.crowd_mask_source != "boxes"
                     or saved["input"]["detection_report_created_at"]
                     == read_json(report_path)["created_at"]))

    def numbers_m5():
        result = read_json(flo / FLOW_JSON)
        s = result["summary"]
        return {"flowSteps": s["flow_steps"], "flowMapsShape": result["flow_maps"]["shape"],
                "meanCrowdSpeedNormStep": s["crowd_only"]["mean_speed_norm_step"]}

    def m6_current():
        saved, flow = read_json(beh / BEHAVIOUR_JSON), read_json(flo / FLOW_JSON)
        return (saved["schema_version"] == 2
                and _matches(saved["config"], asdict(behaviour_config))
                and saved["input"]["flow_created_at"] == flow["created_at"]
                and saved["input"]["density_fingerprint"] == flow["input"]["density_fingerprint"])

    def numbers_m6():
        s = read_json(beh / BEHAVIOUR_JSON)["summary"]
        return {"rows": s["flow_steps"], "totalEvents": s["total_events"],
                "eventsPerIndicator": {n: i["events"] for n, i in s["indicators"].items()}}

    def m7_current():
        manifest = read_json(fea / MANIFEST_NAME)
        now = describe_sources(source_files(den, flo, beh))
        return (manifest["sources"] == now and _matches(manifest["windows"], asdict(feature_config))
                and _matches(manifest["grid"], {"width": config.grid_width,
                                                "height": config.grid_height}))

    def numbers_m7():
        manifest = read_json(fea / MANIFEST_NAME)
        return {"featuresShape": manifest["shapes"]["features"],
                "scalarsShape": manifest["shapes"]["scalars"],
                "windows": manifest["windows"]["count"]}

    return [
        Stage("m3_detection", lambda: CURRENT if report_path.is_file() else MISSING,
              run_m3, numbers_m3),
        Stage("m4_density",
              lambda: _state([den / DENSITY_JSON, den / DENSITY_MAPS], m4_current),
              lambda: run_density(report_path, den, config, video_id), numbers_m4),
        Stage("m5_flow",
              lambda: _state([flo / FLOW_JSON, flo / FLOW_MAPS, flo / CELLS_NAME], m5_current),
              lambda: run_flow(video_path, den, flo, config, flow_config, video_id, report_path,
                               grid_flows=grid_flows),
              numbers_m5),
        Stage("m6_behaviour", lambda: _state([beh / BEHAVIOUR_JSON], m6_current),
              lambda: run_behaviour(den, flo, beh, behaviour_config, video_id), numbers_m6),
        Stage("m7_features",
              lambda: _state([fea / n for n in (MANIFEST_NAME, FEATURES_NAME, SCALARS_NAME,
                                                MASK_NAME)], m7_current),
              lambda: run_build(den, flo, beh, fea, config, feature_config, video_id), numbers_m7),
    ]
