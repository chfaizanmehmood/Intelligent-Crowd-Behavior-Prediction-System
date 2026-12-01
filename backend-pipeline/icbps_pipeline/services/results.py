"""One combined, numeric view of whatever has been saved for a video (for the dashboard later).

It only reads files. It computes no new analysis and contains no risk level or prediction.
"""
from __future__ import annotations

from pathlib import Path

from m3_yolo.api import detection_dir
from m3_yolo.pipeline import REPORT_NAME
from m6_abnormal.api import behaviour_dir
from m6_abnormal.services.analysis import RESULT_NAME as BEHAVIOUR_JSON
from m7_features.api import features_dir
from m7_features.services.builder import MANIFEST_NAME
from icbps_pipeline.services.orchestrator import MISSING, Stage
from icbps_pipeline.services.stages import read_json

NOT_YET_IMPLEMENTED = {
    "prediction": "not yet implemented (M8, ConvLSTM)",
    "risk_classification": "not yet implemented (M9)",
    "alerts": "not yet implemented (M10)",
}


def _try(path: Path, extract):
    """The section built by `extract`, or None if the file is missing or unreadable."""
    try:
        return extract(read_json(path))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def build_results(video_path: Path, video_id: str, stages: list[Stage], processing: bool) -> dict:
    video = _try(video_path.parent / "meta.json", lambda m: {
        "originalFilename": m["original_filename"], "sizeBytes": m["size_bytes"],
        "uploadedAt": m["uploaded_at"], "fps": m["info"]["fps"],
        "frameCount": m["info"]["frame_count"], "width": m["info"]["width"],
        "height": m["info"]["height"], "durationSeconds": m["info"]["duration_s"]})

    status = {}
    for stage in stages:
        state = stage.state()
        status[stage.name] = {"exists": state != MISSING, "state": state}  # current/missing/stale

    report_path = detection_dir(video_path) / REPORT_NAME
    detection = _try(report_path, lambda r: {"detector": r["detector"], "sampling": r["sampling"],
                                             "frameSize": r["frame_size"]})
    per_frame = _try(report_path, lambda r: [
        {"frameIndex": f["frame_index"], "timestampS": f["timestamp_s"],
         "personCount": f["person_count"]} for f in r["frames"]])
    behaviour = _try(behaviour_dir(video_path) / BEHAVIOUR_JSON, lambda b: {
        "note": "Rule-based indicators; not ground truth and not a risk level.",
        "ruleVersions": b["rule_versions"], "summary": b["summary"], "events": b["events"]})
    features = _try(features_dir(video_path) / MANIFEST_NAME, lambda m: {
        "shapes": m["shapes"], "channels": [c["name"] for c in m["channels"]],
        "scalarColumnCount": len(m["scalar_columns"]), "scaled": m["scaled"],
        "steps": m["steps"]["count"], "windowSteps": m["windows"]["window_steps"],
        "windowStride": m["windows"]["window_stride"], "windows": m["windows"]["count"],
        "channelStatistics": m["channel_statistics"]})

    return {
        "videoId": video_id,
        "processing": processing,
        "stages": {"upload": {"exists": True, "state": "current"}, **status},
        "video": video,
        "detection": detection,
        "personCounts": per_frame,
        "personCountNote": "YOLOv8 detection counts; accuracy not measured.",
        "behaviour": behaviour,
        "features": features,
        "notYetImplemented": NOT_YET_IMPLEMENTED,
    }
