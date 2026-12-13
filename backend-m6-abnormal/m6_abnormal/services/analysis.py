"""Read M4 and M5 results, run the rules, save behaviour.json.

Output: storage/videos/<video_id>/behaviour/behaviour.json
Nothing is recomputed from video: no detection and no optical flow happens here.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from m4_density.services.density import trailing_average
from m5_flow.services.analysis import CELLS_NAME, density_fingerprint, load_density
from m5_flow.services.analysis import RESULT_NAME as FLOW_RESULT_NAME
from m5_flow.services.analysis import DensityMissingError, InvalidDensityError
from m6_abnormal.config import BehaviourConfig
from m6_abnormal.services import rules

RESULT_NAME = "behaviour.json"
INDICATORS = ("density_buildup", "opposing_flow", "sudden_acceleration", "stop_and_go",
              "panic_like_movement", "congestion_bottleneck_like")
DEFINITIONS = {
    "density_buildup": "Smoothed total or region count above its recent median by a relative "
                       "and a minimum number of people, for a minimum time.",
    "opposing_flow": "Version 2. An event needs ALL of: a region's M5 opposing score above the "
                     "threshold with enough moving cells; BOTH opposite groups holding a minimum "
                     "share of the region's crowd cells at a minimum speed; the region crowded "
                     "compared with its own recent baseline; and a minimum time. The "
                     "opposing_flow_score column is the two-way motion strength only (as in v1), "
                     "so it can be high without an event.",
    "sudden_acceleration": "Crowd speed both a ratio and an absolute amount above the median of "
                           "the previous second, for a minimum time.",
    "stop_and_go": "Crowd speed switches between moving and nearly still at least N times inside "
                   "the window, with a minimum amplitude.",
    "panic_like_movement": "Panic-LIKE motion: high crowd speed versus baseline AND a recent "
                           "sudden acceleration AND several regions speeding up together. It "
                           "does not detect panic or emotion.",
    "congestion_bottleneck_like": "Bottleneck-LIKE congestion: a region that is dense, slow and "
                                  "has motion flowing into it from two sides. No exit or wall is "
                                  "known; scene and exit information is needed to confirm a "
                                  "bottleneck.",
}
LIMITATIONS = [
    "These rules are operational definitions chosen by the project. They are NOT ground truth "
    "and have NOT been validated against labelled abnormal footage. No accuracy is claimed.",
    "An event means the numbers met a rule. It does not mean something dangerous or abnormal "
    "happened. No event does not mean the scene is safe.",
    "Scores are not probabilities: 0.5 means exactly at the threshold.",
    "A score of 0 with evaluable = 0 means 'not enough data', not 'normal'.",
    "Inputs inherit M4 and M5 limits: YOLO misses people, density is image-space only, the crowd "
    "mask sits at the feet, and optical flow reacts to shadows and noise.",
    "Baselines come from the same video's last few seconds. A video that is unusual from the "
    "start, or that changes slowly, can pass unnoticed. The first seconds cannot be judged.",
    "Thresholds use image units, so camera height, angle and zoom change what they mean.",
    "opposing_flow v2 compares a region with its own last few seconds. A region that STAYS "
    "crowded becomes its own baseline within about 2 s, so a long-lasting dense counter-flow "
    "stops meeting the density condition; it mainly catches counter-flow while crowding is "
    "rising. It was redesigned after seeing v1 fail on the one real video, so that video is not "
    "an independent test of it.",
    "panic_like_movement is a movement pattern only. congestion_bottleneck_like needs scene and "
    "exit information to be confirmed.",
    "M6 does not output Safe/Warning/Dangerous (that is M9) and does not replace ConvLSTM (M8).",
    "PostgreSQL storage is planned and not implemented; results are saved as files.",
]


class BehaviourError(Exception):
    code = "behaviour_error"


class FlowMissingError(BehaviourError):
    code = "flow_not_computed"


class InvalidInputError(BehaviourError):
    code = "invalid_input"


class InputMismatchError(BehaviourError):
    code = "frame_mismatch"


class StaleFlowError(BehaviourError):
    code = "stale_flow"


def load_flow(folder: Path) -> tuple[dict, dict]:
    """Read M5's flow.json and the per-cell arrays."""
    json_path, cells_path = folder / FLOW_RESULT_NAME, folder / CELLS_NAME
    if not (json_path.is_file() and cells_path.is_file()):
        raise FlowMissingError("The M5 flow result does not exist for this video.")
    try:
        flow = json.loads(json_path.read_text(encoding="utf-8"))
        with np.load(cells_path, allow_pickle=False) as saved:
            cells = {key: saved[key] for key in saved.files}
    except (OSError, ValueError) as err:
        raise InvalidInputError(f"The M5 files cannot be read: {err}") from err
    return flow, cells


def check_inputs(density: dict, density_maps: np.ndarray, flow: dict, cells: dict,
                 video_id: str | None) -> None:
    """M4 and M5 must describe the same video and obey M5's pairing rule."""
    try:
        later = [f["frame_index"] for f in density["frames"]][1:]
        listed = flow["frame_index_list"]
        rows = [f["frame_index"] for f in flow["frames"]]
        in_arrays = cells["frame_index"].tolist()
        flow["config"]["still_speed_norm_per_step"]
        flow["input"]["density_fingerprint"]
        [(r["opposing_group_cells"], r["opposing_group_speed_norm_step"])  # M5 schema 2
         for f in flow["frames"] for r in f["regions"]]
        cells["dx_px_step"], cells["dy_px_step"], cells["speed_norm_step"], cells["crowd_mask"]
        ids = {density["video_id"], flow["video_id"]}
    except (KeyError, TypeError) as err:
        raise InvalidInputError(f"An M4 or M5 file is missing a field: {err}") from err
    if len(ids) != 1 or (video_id is not None and ids != {video_id}):
        raise InvalidInputError("The M4 and M5 results belong to different videos.")
    if not (listed == rows == in_arrays == later):
        raise InputMismatchError(
            "M5's frame_index list does not match M4's frames from the second one on "
            f"(M5 pairing rule): M4 expects {len(later)} steps, M5 lists {len(listed)}. Re-run M5.")
    if not later:
        raise InputMismatchError("There are no flow steps.")
    expected = (len(later), len(density_maps[0]), len(density_maps[0][0]))
    if any(cells[k].shape != expected for k in ("dx_px_step", "dy_px_step", "speed_norm_step",
                                                "crowd_mask")):
        raise InputMismatchError(f"M5 cell arrays do not have shape {expected}. Re-run M5.")
    if flow["input"]["density_fingerprint"] != density_fingerprint(density, density_maps):
        raise StaleFlowError("M4 changed after M5 was run. Run M5 again.")


def analyze_behaviour(density: dict, density_maps: np.ndarray, flow: dict, cells: dict,
                      config: BehaviourConfig | None = None,
                      video_id: str | None = None) -> dict:
    """Run all six indicators. One output row per M5 flow step."""
    config = config or BehaviourConfig()
    check_inputs(density, density_maps, flow, cells, video_id)
    c = config
    fps = float(flow["summary"]["effective_fps"])
    steps = lambda seconds: rules.seconds_to_steps(seconds, fps)
    base_window, base_history = steps(c.baseline_window_s), steps(c.baseline_min_history_s)

    density_frames = density["frames"][1:]  # aligned with the flow steps
    flow_frames = flow["frames"]
    frame_indices = [f["frame_index"] for f in flow_frames]
    times = [f["timestamp_s"] for f in flow_frames]
    regions = flow["regions"]
    region_ids = [r["region_id"] for r in regions]
    smoothing = density["config"]["smoothing_window"]

    def per_second(value):
        return None if value is None else value * fps

    speeds = [per_second(f["crowd_only"]["speed_norm_step"]) for f in flow_frames]
    region_speeds = {rid: [per_second(f["regions"][i]["crowd_only"]["speed_norm_step"])
                           for f in flow_frames] for i, rid in enumerate(region_ids)}
    region_moving = {rid: [f["regions"][i]["crowd_only"]["moving_cells"] for f in flow_frames]
                     for i, rid in enumerate(region_ids)}
    counts = [f["person_count"] for f in density_frames]
    smoothed = [f["count_smoothed"] for f in density_frames]
    region_counts = {rid: [f["regions"][i]["count"] for f in density_frames]
                     for i, rid in enumerate(region_ids)}

    # density_buildup: the total plus each region
    buildup = {"frame": rules.density_buildup(counts, smoothed, base_window, base_history,
                                              c.buildup_total_rel_rise, c.buildup_total_min_people)}
    for i, rid in enumerate(region_ids):
        full = [f["regions"][i]["count"] for f in density["frames"]]
        buildup[rid] = rules.density_buildup(
            region_counts[rid], trailing_average(full, smoothing)[1:], base_window, base_history,
            c.buildup_region_rel_rise, c.buildup_region_min_people)

    opposing = {}
    for i, rid in enumerate(region_ids):
        rows_i = [f["regions"][i] for f in flow_frames]
        full = [f["regions"][i]["count"] for f in density["frames"]]
        opposing[rid] = rules.opposing_flow(
            [r["opposing_score"] for r in rows_i], region_moving[rid],
            [r["crowd_only"]["cells"] for r in rows_i],
            [r["opposing_group_cells"] for r in rows_i],
            [[per_second(v) for v in r["opposing_group_speed_norm_step"]] for r in rows_i],
            region_counts[rid], trailing_average(full, smoothing)[1:], base_window, base_history,
            c.opposing_score_threshold, c.opposing_min_moving_cells, c.opposing_min_group_share,
            c.opposing_min_group_speed, c.opposing_density_ratio, c.opposing_min_people)

    acceleration = rules.sudden_acceleration(speeds, steps(c.accel_window_s), c.accel_ratio,
                                             c.accel_min_jump)
    stopgo = rules.stop_and_go(speeds, steps(c.stopgo_window_s), c.stopgo_min_amplitude,
                               c.stopgo_still_ratio, c.stopgo_still_floor, c.stopgo_move_ratio,
                               c.stopgo_min_transitions)
    panic = rules.panic_like(speeds, acceleration, region_speeds, region_moving, base_window,
                             base_history, steps(c.panic_accel_memory_s), c.panic_speed_ratio,
                             c.panic_min_jump, c.panic_min_regions, c.panic_region_min_moving_cells)

    # congestion: needs the per-cell flow to look for motion converging into each region
    moving = cells["crowd_mask"] & (cells["speed_norm_step"]
                                    >= flow["config"]["still_speed_norm_per_step"])
    speed_baseline = rules.rolling_baseline(speeds, base_window, base_history)
    frame_area = sum(r["area_px"] for r in regions)
    congested = {}
    for rid, region in zip(region_ids, regions):
        inflows = [rules.side_inflow(cells["dx_px_step"][k], cells["dy_px_step"][k], moving[k],
                                     region, c.congestion_ring_cells, c.congestion_min_side_cells)[0]
                   for k in range(len(flow_frames))]
        relative = [None if total == 0 else (count / region["area_px"]) / (total / frame_area)
                    for count, total in zip(region_counts[rid], counts)]
        congested[rid] = rules.congestion(
            region_counts[rid], relative, region_speeds[rid], speed_baseline, inflows,
            c.congestion_min_people, c.congestion_density_ratio, c.congestion_slow_ratio,
            c.congestion_inflow_threshold)

    plan = {
        "density_buildup": (buildup, c.buildup_min_duration_s),
        "opposing_flow": (opposing, c.opposing_min_duration_s),
        "sudden_acceleration": ({"frame": acceleration}, c.accel_min_duration_s),
        "stop_and_go": ({"frame": stopgo}, None),  # its window already is the duration
        "panic_like_movement": ({"frame": panic}, c.panic_min_duration_s),
        "congestion_bottleneck_like": (congested, c.congestion_min_duration_s),
    }
    rows = [{"frame_index": i, "timestamp_s": t} for i, t in zip(frame_indices, times)]
    events, summary, durations = [], {}, {}
    for name in INDICATORS:
        traces, duration = plan[name]
        min_steps = 1 if duration is None else steps(duration)
        durations[name] = min_steps
        score, active, evaluable, found = rules.build_events(name, traces, min_steps,
                                                             frame_indices, times)
        for i, row in enumerate(rows):
            row[f"{name}_score"] = round(score[i], 4)
            row[f"{name}_active"] = int(active[i])
            row[f"{name}_evaluable"] = int(evaluable[i])
        events += found
        summary[name] = {"events": len(found), "active_steps": sum(active),
                         "evaluable_steps": sum(evaluable),
                         "max_score": round(max(score), 4)}
    events.sort(key=lambda e: (e["start_frame_index"], INDICATORS.index(e["indicator"])))

    return {
        "video_id": video_id or flow["video_id"],
        "module": "M6",
        "schema_version": 2,
        "rule_versions": {name: 2 if name == "opposing_flow" else 1 for name in INDICATORS},
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input": {"density_created_at": density.get("created_at"),
                  "flow_created_at": flow.get("created_at"),
                  "density_fingerprint": flow["input"]["density_fingerprint"],
                  "effective_fps": fps},
        "config": {**asdict(config),
                   "window_steps": {"baseline": base_window, "baseline_min_history": base_history,
                                    "acceleration": steps(c.accel_window_s),
                                    "stop_and_go": steps(c.stopgo_window_s),
                                    "panic_accel_memory": steps(c.panic_accel_memory_s)},
                   "min_event_steps": durations},
        "score_meaning": "0..1; 0.5 = exactly at the threshold; the weakest requirement sets it. "
                         "'active' = 1 inside an event; 'evaluable' = 0 means not enough data.",
        "operational_definitions": DEFINITIONS,
        "feature_columns": [f"{n}_{kind}" for n in INDICATORS
                            for kind in ("score", "active", "evaluable")],
        "summary": {"flow_steps": len(rows), "total_events": len(events), "indicators": summary},
        "events": events,
        "limitations": LIMITATIONS,
        "frames": rows,
    }


def run_behaviour(density_dir: Path, flow_dir: Path, out_dir: Path,
                  config: BehaviourConfig | None = None, video_id: str | None = None) -> dict:
    """Load M4 and M5 outputs, apply the rules, save behaviour.json and return it."""
    density, density_maps = load_density(density_dir)
    flow, cells = load_flow(flow_dir)
    try:
        result = analyze_behaviour(density, density_maps, flow, cells, config, video_id)
    except (KeyError, TypeError, IndexError) as err:
        raise InvalidInputError(f"An M4 or M5 file has an unexpected structure: {err}") from err
    out_dir.mkdir(parents=True, exist_ok=True)
    temporary = out_dir / (RESULT_NAME + ".tmp")
    temporary.write_text(json.dumps(result, indent=1, allow_nan=False), encoding="utf-8")
    os.replace(temporary, out_dir / RESULT_NAME)
    return result


__all__ = ["run_behaviour", "analyze_behaviour", "check_inputs", "load_flow", "INDICATORS",
           "DensityMissingError", "InvalidDensityError"]
