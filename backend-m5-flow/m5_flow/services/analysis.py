"""Turn a video's clean sampled frames plus M4's density into flow.json and flow arrays.

Output folder storage/videos/<video_id>/flow/:
    flow.json       numbers per flow step and per region
    flow_maps.npy   float32 (T-1, 2, H, W): channel 0 = dx / frame width,
                    channel 1 = dy / frame height, per sampled step   (M7 / ConvLSTM input)
    flow_cells.npz  per-cell pixel values, speed, direction and the crowd mask

PAIRING RULE: flow k (k = 1..T-1) is measured between sampled frames k-1 and k and carries the
frame_index of the LATER frame, so it lines up with the M4 density map of that same frame.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from app.services.frame_extraction import iter_frames
from m4_density.services.analysis import MAPS_NAME as DENSITY_MAPS_NAME
from m4_density.services.analysis import RESULT_NAME as DENSITY_RESULT_NAME
from m3_yolo.pipeline import REPORT_NAME
from m4_density.services.density import build_regions
from m4_density.services.report_input import DensityError, load_report, validate_report
from m4_density.shared_config import AnalysisConfig, FlowConfig
from m5_flow.services.flow_maths import (
    box_mask,
    coherence,
    dense_flow,
    direction_deg,
    grid_flow,
    normalised_speed,
    opposing_groups,
    pixel_cell_index,
)

RESULT_NAME = "flow.json"
MAPS_NAME = "flow_maps.npy"
CELLS_NAME = "flow_cells.npz"

PAIRING_RULE = ("Flow k is between sampled frames k-1 and k and is keyed by the frame_index of the "
                "LATER frame, so it matches the M4 density map of that frame. T sampled frames give "
                "T-1 flows; M7 starts its stacks at the second sampled frame.")
UNITS = {
    "px_step": "analysed-frame pixels moved per sampled step",
    "px_s": "pixels per second (px_step x effective fps)",
    "norm_step": "fraction of frame width (dx) / height (dy) moved per sampled step; "
                 "speed = length of (dx_norm, dy_norm)",
    "direction_deg": "degrees in image pixels: 0 right, 90 down, 180 left, 270 up",
    "flow_maps": "float32 (T-1, 2, H, W); channel 0 = dx_norm, channel 1 = dy_norm, per sampled step",
}
LIMITATIONS = [
    "Optical flow measures how image brightness patterns move. It is not tracking and does not "
    "know what is a person: moving shadows, reflections, compression noise, lighting changes and "
    "camera shake also create flow.",
    "No physical speed: there is no camera calibration, so nothing is in metres per second. "
    "Perspective makes the same walking speed look smaller far from the camera.",
    "Flow is measured between sampled frames (about 0.2 s apart at 5 fps). Large or fast "
    "movements, occlusion and flat untextured areas can be underestimated or wrong.",
    "A cell holds the AVERAGE vector of its pixels. Background pixels in the cell lower the "
    "speed, and two opposite movements inside one cell cancel out.",
    "Crowd-only numbers use crowd cells. With crowd_mask_source = boxes these are cells covered "
    "by a detected person's box, so they include some floor and background inside the box and "
    "miss everyone YOLO did not detect.",
    "Normalised speed divides dx by frame width and dy by frame height, so on non-square frames "
    "the same pixel speed has a different value horizontally and vertically.",
    "A scene cut or camera movement would appear as large flow everywhere.",
    "M5 only measures motion. It does not decide that anything is abnormal.",
    "Flow accuracy on real footage has not been measured (no ground-truth motion).",
    "PostgreSQL storage is planned and not implemented; results are saved as files.",
]


class FlowError(Exception):
    code = "flow_error"


class DensityMissingError(FlowError):
    code = "density_not_computed"


class InvalidDensityError(FlowError):
    code = "invalid_density_result"


class FlowConfigMismatchError(FlowError):
    code = "config_mismatch"


class FrameMismatchError(FlowError):
    code = "frame_mismatch"


class NotEnoughFramesError(FlowError):
    code = "not_enough_frames"


class ReportNeededError(FlowError):
    code = "detection_report_missing"


class InvalidDetectionReportError(FlowError):
    code = "invalid_detection_report"


def load_density(density_dir: Path) -> tuple[dict, np.ndarray]:
    """Read M4's saved density.json and density_maps.npy."""
    json_path, maps_path = density_dir / DENSITY_RESULT_NAME, density_dir / DENSITY_MAPS_NAME
    if not (json_path.is_file() and maps_path.is_file()):
        raise DensityMissingError("The M4 density result does not exist for this video.")
    try:
        density = json.loads(json_path.read_text(encoding="utf-8"))
        maps = np.load(maps_path, allow_pickle=False)
    except (OSError, ValueError) as err:
        raise InvalidDensityError(f"The M4 files cannot be read: {err}") from err
    return density, maps


def check_density(density: dict, maps: np.ndarray, config: AnalysisConfig,
                  video_id: str | None) -> None:
    """M4's output must have been made with the same shared config, with matching shapes."""
    try:
        saved = density["config"]
        frames = density["frames"]
        density["input"]["sampling"]["effective_fps"]
        density["input"]["frame_size"]["width"], density["input"]["frame_size"]["height"]
        [(f["frame_index"], f["timestamp_s"], f["person_count"]) for f in frames]
    except (KeyError, TypeError) as err:
        raise InvalidDensityError(f"density.json is missing a field: {err}") from err
    if video_id is not None and density.get("video_id") != video_id:
        raise InvalidDensityError("density.json belongs to a different video.")
    wrong = [f"{key}: M4 used {saved.get(key)}, config says {getattr(config, key)}"
             for key in ("grid_width", "grid_height", "region_columns", "region_rows",
                         "sampling_fps", "max_side")
             if saved.get(key) != getattr(config, key)]
    expected = (len(frames), config.grid_height, config.grid_width)
    if maps.shape != expected:
        wrong.append(f"density_maps shape is {maps.shape}, expected {expected}")
    if wrong:
        raise FlowConfigMismatchError("M4's output does not fit the shared config (re-run M4): "
                                      + "; ".join(wrong))


def check_report(report: dict | None, density: dict, video_id: str | None) -> None:
    """The M3 boxes must be the very ones M4 counted: same frames, counts, size and report."""
    if report is None:
        raise ReportNeededError("The M3 detection report is needed for the box crowd mask.")
    try:
        validate_report(report, video_id)
    except DensityError as err:
        raise InvalidDetectionReportError(str(err)) from err
    ours = [(f["frame_index"], f["person_count"]) for f in density["frames"]]
    theirs = [(f["frame_index"], f["person_count"]) for f in report["frames"]]
    if ours != theirs:
        raise FrameMismatchError("The M3 report's frames or counts differ from M4's. Re-run M4.")
    if report["frame_size"] != density["input"]["frame_size"]:
        raise FrameMismatchError("The M3 report's frame_size differs from M4's. Re-run M4.")
    used = density["input"].get("report_created_at")
    if used is not None and report.get("created_at") != used:
        raise FrameMismatchError("The M3 report changed after M4 was run. Re-run M4.")


def density_fingerprint(density: dict, maps: np.ndarray) -> str:
    """Changes only if M4's frames, counts or maps change. M6 uses it to spot stale flow."""
    digest = hashlib.sha256(np.ascontiguousarray(maps, dtype=np.float32).tobytes())
    digest.update(json.dumps([[f["frame_index"], f["person_count"]]
                              for f in density["frames"]]).encode())
    return digest.hexdigest()


def _r(value, digits: int = 6):
    return None if value is None else round(float(value), digits)


def _vector(dx_px: float, dy_px: float, width: int, height: int) -> dict:
    return {"dx_px_step": _r(dx_px, 4), "dy_px_step": _r(dy_px, 4),
            "dx_norm_step": _r(dx_px / width), "dy_norm_step": _r(dy_px / height)}


def _speeds(speed_px: np.ndarray, speed_norm: np.ndarray, fps: float) -> dict:
    """Mean speed of a set of cells in all three units. None for an empty set."""
    if speed_px.size == 0:
        return {"speed_px_step": None, "speed_px_s": None, "speed_norm_step": None}
    return {"speed_px_step": _r(speed_px.mean(), 4), "speed_px_s": _r(speed_px.mean() * fps, 4),
            "speed_norm_step": _r(speed_norm.mean())}


def _crowd_stats(dx, dy, speed_px, speed_norm, mask, still_norm_step, fps, width, height) -> dict:
    """Statistics using only the cells in `mask` (crowd cells)."""
    n = int(mask.sum())
    x, y, px, nm = dx[mask], dy[mask], speed_px[mask], speed_norm[mask]
    moving = nm >= still_norm_step
    stats = {"cells": n, "moving_cells": int(moving.sum()), **_speeds(px, nm, fps),
             "speed_std_px_step": _r(px.std(), 4) if n else None,
             "speed_std_norm_step": _r(nm.std()) if n else None,
             "still_fraction": _r((~moving).sum() / n) if n else None,
             "mean_vector": _vector(x.mean(), y.mean(), width, height) if n else None,
             "dominant_direction_deg": None, "direction_coherence": None}
    if moving.any():
        # Only moving cells: the direction of a nearly still cell is noise.
        stats["direction_coherence"] = _r(coherence(x[moving], y[moving]))
        sum_x, sum_y = x[moving].sum(), y[moving].sum()
        if np.hypot(sum_x, sum_y) > 1e-9:
            stats["dominant_direction_deg"] = _r(direction_deg(sum_x, sum_y), 2)
    return stats


def analyze_flow(samples: Iterable, density: dict, density_maps: np.ndarray,
                 config: AnalysisConfig | None = None, flow_config: FlowConfig | None = None,
                 video_id: str | None = None,
                 report: dict | None = None,
                 grid_flows: list | None = None) -> tuple[dict, np.ndarray, dict]:
    """`samples` are M2 FrameSample objects and `report` is M3's saved report (for the box
    crowd mask). `grid_flows`: the cell-averaged flow of every step, if the caller has already
    computed it (live analysis), so Farneback is not run twice. Returns (result, flow_maps,
    per-cell arrays)."""
    config, flow_config = config or AnalysisConfig(), flow_config or FlowConfig()
    check_density(density, density_maps, config, video_id)
    video_id = video_id or density.get("video_id")
    expected = density["frames"]
    use_boxes = flow_config.crowd_mask_source == "boxes"
    if use_boxes:
        check_report(report, density, video_id)
    if len(expected) < 2:
        raise NotEnoughFramesError("Optical flow needs at least 2 sampled frames.")
    width = density["input"]["frame_size"]["width"]
    height = density["input"]["frame_size"]["height"]
    fps = float(density["input"]["sampling"]["effective_fps"])
    grid_w, grid_h = config.grid_width, config.grid_height
    try:
        cell_index = pixel_cell_index(width, height, grid_w, grid_h)
    except ValueError as err:
        raise FlowConfigMismatchError(str(err)) from err
    regions = build_regions(width, height, config)
    still_norm_step = flow_config.still_speed_norm_per_s / fps

    steps = len(expected) - 1
    if grid_flows is not None and len(grid_flows) != steps:
        raise FrameMismatchError(f"Got {len(grid_flows)} ready flow steps, expected {steps}.")
    maps = np.zeros((steps, 2, grid_h, grid_w), dtype=np.float32)
    names = ("dx_px_step", "dy_px_step", "dx_px_s", "dy_px_s", "speed_px_step", "speed_px_s",
             "speed_norm_step", "direction_deg")
    cells = {name: np.zeros((steps, grid_h, grid_w), dtype=np.float32) for name in names}
    cells["crowd_mask"] = np.zeros((steps, grid_h, grid_w), dtype=bool)

    frames: list[dict] = []
    previous_gray = None
    seen = 0
    for sample in samples:
        if seen >= len(expected) or sample.index != expected[seen]["frame_index"]:
            raise FrameMismatchError(
                f"Sampled video frame {sample.index} does not match M4's frame list. Re-run M4.")
        if sample.image.shape[:2] != (height, width):
            raise FrameMismatchError(
                f"Video frame is {sample.image.shape[1]}x{sample.image.shape[0]}, but M4 used "
                f"{width}x{height}.")
        gray = cv2.cvtColor(sample.image, cv2.COLOR_BGR2GRAY)
        if previous_gray is not None:
            k = seen - 1  # position in the flow arrays; `seen` is the later frame
            averaged = (grid_flows[k] if grid_flows is not None else
                        grid_flow(dense_flow(previous_gray, gray, flow_config),
                                  cell_index, grid_w, grid_h))
            dx, dy = averaged[0], averaged[1]
            speed_px = np.hypot(dx, dy)
            speed_norm = normalised_speed(dx, dy, width, height)
            if use_boxes:  # boxes of the LATER frame, the same frame this flow is keyed by
                crowd = box_mask(report["frames"][seen]["detections"], width, height, grid_w,
                                 grid_h, flow_config.crowd_box_min_cell_fraction)
            else:
                crowd = density_maps[seen] > flow_config.crowd_density_threshold

            maps[k, 0], maps[k, 1] = dx / width, dy / height
            for name, value in (("dx_px_step", dx), ("dy_px_step", dy), ("dx_px_s", dx * fps),
                                ("dy_px_s", dy * fps), ("speed_px_step", speed_px),
                                ("speed_px_s", speed_px * fps), ("speed_norm_step", speed_norm)):
                cells[name][k] = value
            angle = np.degrees(np.arctan2(dy, dx)) % 360
            cells["direction_deg"][k] = np.where(speed_norm >= still_norm_step, angle, -1)  # -1: still
            cells["crowd_mask"][k] = crowd

            region_rows = []
            for region in regions:
                (c0, c1), (r0, r1) = region["grid_columns"], region["grid_rows"]
                area = (slice(r0, r1), slice(c0, c1))
                moving = crowd[area] & (speed_norm[area] >= still_norm_step)
                score, groups, group_speeds = opposing_groups(
                    dx[area][moving], dy[area][moving], flow_config, speed_norm[area][moving])
                region_rows.append({
                    "region_id": region["region_id"],
                    "whole_region": {
                        "mean_vector": _vector(dx[area].mean(), dy[area].mean(), width, height),
                        **_speeds(speed_px[area], speed_norm[area], fps)},
                    "crowd_only": _crowd_stats(dx[area], dy[area], speed_px[area], speed_norm[area],
                                               crowd[area], still_norm_step, fps, width, height),
                    "opposing_score": _r(score),
                    "opposing_group_cells": groups,
                    "opposing_group_speed_norm_step": [_r(v) for v in group_speeds],
                })

            crowd_stats = _crowd_stats(dx, dy, speed_px, speed_norm, crowd, still_norm_step,
                                       fps, width, height)
            before = frames[-1]["crowd_only"] if frames else None
            for key in ("speed_px_step", "speed_norm_step"):
                change = None
                if before and before[key] is not None and crowd_stats[key] is not None:
                    change = _r(crowd_stats[key] - before[key])
                crowd_stats[key.replace("speed_", "speed_change_")] = change
            frames.append({
                "video_id": video_id,
                "frame_index": sample.index,
                "previous_frame_index": expected[seen - 1]["frame_index"],
                "timestamp_s": expected[seen]["timestamp_s"],
                "flow_index": k,
                "whole_frame": {"mean_vector": _vector(dx.mean(), dy.mean(), width, height),
                                **_speeds(speed_px, speed_norm, fps),
                                "speed_std_norm_step": _r(speed_norm.std())},
                "crowd_only": crowd_stats,
                "regions": region_rows,
            })
        previous_gray = gray
        seen += 1
    if seen != len(expected):
        raise FrameMismatchError(f"The video gave {seen} sampled frames, M4 has {len(expected)}.")

    result = {
        "video_id": video_id,
        "module": "M5",
        "schema_version": 2,  # 2: box crowd mask, opposing group speeds
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input": {"frames": "clean sampled frames from M2 iter_frames",
                  "crowd_mask": flow_config.crowd_mask_source,
                  "detection_report_created_at": report.get("created_at") if use_boxes else None,
                  "density_created_at": density.get("created_at"),
                  "density_fingerprint": density_fingerprint(density, density_maps),
                  "sampling": density["input"]["sampling"],
                  "frame_size": {"width": width, "height": height}},
        "config": {**{k: v for k, v in asdict(config).items()
                      if k in ("grid_width", "grid_height", "region_columns", "region_rows",
                               "sampling_fps", "max_side")},
                   **asdict(flow_config), "still_speed_norm_per_step": _r(still_norm_step)},
        "pairing_rule": PAIRING_RULE,
        "units": UNITS,
        "grid": {"width": grid_w, "height": grid_h},
        "regions": [{**r, "area_px": _r(r["area_px"], 2)} for r in regions],
        "flow_maps": {"file": MAPS_NAME, "dtype": "float32", "shape": list(maps.shape),
                      "channels": ["dx_norm_step", "dy_norm_step"]},
        "cell_arrays": {"file": CELLS_NAME, "keys": sorted(cells) + ["frame_index"]},
        "frame_index_list": [f["frame_index"] for f in frames],
        "summary": _summary(frames, fps),
        "limitations": LIMITATIONS,
        "frames": frames,
    }
    cells["frame_index"] = np.array(result["frame_index_list"], dtype=np.int64)
    return result, maps, cells


def _summary(frames: list[dict], fps: float) -> dict:
    def mean(values: list) -> float | None:
        values = [v for v in values if v is not None]
        return _r(sum(values) / len(values)) if values else None

    with_crowd = [f for f in frames if f["crowd_only"]["speed_norm_step"] is not None]
    fastest = max(with_crowd, key=lambda f: f["crowd_only"]["speed_norm_step"], default=None)
    changes = [f for f in frames if f["crowd_only"]["speed_change_norm_step"] is not None]
    biggest = max(changes, key=lambda f: abs(f["crowd_only"]["speed_change_norm_step"]), default=None)

    def crowd(key: str):
        return mean([f["crowd_only"][key] for f in frames])

    return {
        "flow_steps": len(frames),
        "steps_without_crowd_cells": len(frames) - len(with_crowd),
        "effective_fps": fps,
        "crowd_only": {
            "mean_speed_norm_step": crowd("speed_norm_step"),
            "mean_speed_px_step": crowd("speed_px_step"),
            "mean_speed_px_s": crowd("speed_px_s"),
            "mean_direction_coherence": crowd("direction_coherence"),
            "mean_still_fraction": crowd("still_fraction"),
            "mean_crowd_cells": crowd("cells"),
            "max_speed": None if fastest is None else {
                "frame_index": fastest["frame_index"], "timestamp_s": fastest["timestamp_s"],
                **{k: fastest["crowd_only"][k]
                   for k in ("speed_norm_step", "speed_px_step", "speed_px_s")}},
            "largest_speed_change": None if biggest is None else {
                "from_frame_index": biggest["previous_frame_index"],
                "to_frame_index": biggest["frame_index"],
                "change_norm_step": biggest["crowd_only"]["speed_change_norm_step"],
                "change_px_step": biggest["crowd_only"]["speed_change_px_step"]},
        },
        "whole_frame": {"mean_speed_norm_step": mean([f["whole_frame"]["speed_norm_step"] for f in frames]),
                        "mean_speed_px_step": mean([f["whole_frame"]["speed_px_step"] for f in frames])},
    }


def save_result(result: dict, maps: np.ndarray, cells: dict, out_dir: Path) -> None:
    """Write through temporary files; flow.json last, so it means "finished"."""
    out_dir.mkdir(parents=True, exist_ok=True)
    temporary = {name: out_dir / (name + ".tmp") for name in (MAPS_NAME, CELLS_NAME, RESULT_NAME)}
    with open(temporary[MAPS_NAME], "wb") as handle:
        np.save(handle, maps)
    with open(temporary[CELLS_NAME], "wb") as handle:
        np.savez_compressed(handle, **cells)
    temporary[RESULT_NAME].write_text(json.dumps(result, indent=1, allow_nan=False), encoding="utf-8")
    for name, path in temporary.items():
        os.replace(path, out_dir / name)


def run_flow(video_path: Path, density_dir: Path, out_dir: Path,
             config: AnalysisConfig | None = None, flow_config: FlowConfig | None = None,
             video_id: str | None = None, report_path: Path | None = None,
             grid_flows: list | None = None) -> dict:
    """Load M4's result (and M3's boxes), read the clean frames, compute flow, save, return."""
    config, flow_config = config or AnalysisConfig(), flow_config or FlowConfig()
    density, density_maps = load_density(density_dir)
    report = None
    if flow_config.crowd_mask_source == "boxes":
        # M3 saves its report next to the upload, in detection/.
        report_path = report_path or video_path.parent / "detection" / REPORT_NAME
        try:
            report = load_report(report_path)
        except DensityError as err:
            error = ReportNeededError if not report_path.is_file() else InvalidDetectionReportError
            raise error(str(err)) from err
    samples = iter_frames(video_path, target_fps=config.sampling_fps, max_side=config.max_side)
    result, maps, cells = analyze_flow(samples, density, density_maps, config, flow_config,
                                       video_id, report, grid_flows)
    save_result(result, maps, cells, out_dir)
    return result
