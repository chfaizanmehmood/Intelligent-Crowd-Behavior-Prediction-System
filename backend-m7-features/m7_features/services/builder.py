"""Check the M4, M5 and M6 results agree, then build the feature arrays and their manifest.

Output folder storage/videos/<video_id>/features/:
    features.npy           float32 (T, 3, H, W): density, flow-x, flow-y. NOT scaled.
    scalars.npy            float32 (T, F); a missing value is NaN (never 0)
    scalars_mask.npy       bool    (T, F); True = the value is present
    features_manifest.json everything needed to read the arrays

ALIGNMENT: T = N - 1 for N sampled frames. Step k (0-based) belongs to sampled frame k+1:
it holds M4's density map of that frame and M5's flow from frame k to frame k+1.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from m4_density.services.analysis import MAPS_NAME as DENSITY_MAPS_NAME
from m4_density.services.analysis import RESULT_NAME as DENSITY_NAME
from m4_density.shared_config import AnalysisConfig, FeatureConfig
from m5_flow.services.analysis import MAPS_NAME as FLOW_MAPS_NAME
from m5_flow.services.analysis import RESULT_NAME as FLOW_NAME
from m5_flow.services.analysis import PAIRING_RULE, density_fingerprint
from m6_abnormal.services.analysis import INDICATORS
from m6_abnormal.services.analysis import RESULT_NAME as BEHAVIOUR_NAME
from m7_features.services.windows import window_bounds

FEATURES_NAME = "features.npy"
SCALARS_NAME = "scalars.npy"
MASK_NAME = "scalars_mask.npy"
MANIFEST_NAME = "features_manifest.json"

CHANNELS = [
    {"index": 0, "name": "density",
     "units": "people per grid cell (each detected person adds a total of 1 over the map)",
     "source": "M4 density_maps.npy, map of the step's frame"},
    {"index": 1, "name": "flow_x_norm",
     "units": "fraction of frame WIDTH moved per sampled step, positive = right",
     "source": "M5 flow_maps.npy channel 0, flow ending at the step's frame"},
    {"index": 2, "name": "flow_y_norm",
     "units": "fraction of frame HEIGHT moved per sampled step, positive = down",
     "source": "M5 flow_maps.npy channel 1, flow ending at the step's frame"},
]
LIMITATIONS = [
    "No labels: nothing here says whether any step or window is normal, abnormal or risky.",
    "Values are NOT scaled or normalised. Scaling must be computed from the training set only, "
    "to avoid leaking information from validation or test videos.",
    "The prediction horizon is not decided in M7; it belongs to M8.",
    "So far built from one real video of 13.7 s; this is far too little to train a model.",
    "Neighbouring windows overlap heavily (stride 1), so they are not independent samples. "
    "Split training and test data by VIDEO, never by window.",
    "Inherits earlier limits: YOLO misses people, density is image-space only, optical flow "
    "picks up shadows and noise, accuracy of all three is unmeasured.",
    "Flow channels cover the whole frame (not masked to the crowd).",
    "M6 columns are rule outputs, not ground truth. Where a rule was not evaluable its score "
    "is NaN. They must NOT be used as training labels.",
    "The same grid cell means the same relative picture position, not the same ground area; "
    "different camera views and frame shapes are not equivalent.",
    "PostgreSQL storage is planned and not implemented; results are saved as files.",
]


class FeatureError(Exception):
    code = "feature_error"


class DensityMissingError(FeatureError):
    code = "density_not_computed"


class FlowMissingError(FeatureError):
    code = "flow_not_computed"


class BehaviourMissingError(FeatureError):
    code = "behaviour_not_computed"


class InvalidInputError(FeatureError):
    code = "invalid_input"


class ConfigMismatchError(FeatureError):
    code = "config_mismatch"


class FrameMismatchError(FeatureError):
    code = "frame_mismatch"


class StaleInputError(FeatureError):
    code = "stale_input"


def _read(path: Path):
    try:
        if path.suffix == ".npy":
            return np.load(path, allow_pickle=False)
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, EOFError) as err:
        raise InvalidInputError(f"{path.name} cannot be read: {err}") from err


def source_files(density_dir: Path, flow_dir: Path, behaviour_dir: Path) -> list:
    return [("M4", density_dir / DENSITY_NAME), ("M4", density_dir / DENSITY_MAPS_NAME),
            ("M5", flow_dir / FLOW_NAME), ("M5", flow_dir / FLOW_MAPS_NAME),
            ("M6", behaviour_dir / BEHAVIOUR_NAME)]


def describe_sources(files: list) -> list[dict]:
    return [{"module": module, "file": path.name, "size_bytes": path.stat().st_size,
             "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for module, path in files]


def load_inputs(density_dir: Path, flow_dir: Path, behaviour_dir: Path) -> dict:
    """Read the five source files; say which module to run when one is missing."""
    needed = ((DensityMissingError, "M4", density_dir, (DENSITY_NAME, DENSITY_MAPS_NAME)),
              (FlowMissingError, "M5", flow_dir, (FLOW_NAME, FLOW_MAPS_NAME)),
              (BehaviourMissingError, "M6", behaviour_dir, (BEHAVIOUR_NAME,)))
    for error, module, folder, names in needed:
        if not all((folder / name).is_file() for name in names):
            raise error(f"The {module} result does not exist for this video.")
    return {"density": _read(density_dir / DENSITY_NAME),
            "density_maps": _read(density_dir / DENSITY_MAPS_NAME),
            "flow": _read(flow_dir / FLOW_NAME),
            "flow_maps": _read(flow_dir / FLOW_MAPS_NAME),
            "behaviour": _read(behaviour_dir / BEHAVIOUR_NAME)}


def check_inputs(density: dict, density_maps: np.ndarray, flow: dict, flow_maps: np.ndarray,
                 behaviour: dict, config: AnalysisConfig, video_id: str | None = None) -> None:
    """Same video, same grid, same frames after the pairing rule, and nothing out of date."""
    try:
        ids = {density["video_id"], flow["video_id"], behaviour["video_id"]}
        if len(ids) != 1 or (video_id is not None and ids != {video_id}):
            raise InvalidInputError("The M4, M5 and M6 results belong to different videos.")

        wrong = [f"{name} {key}={saved.get(key)} (config {getattr(config, key)})"
                 for name, saved in (("M4", density["config"]), ("M5", flow["config"]))
                 for key in ("grid_width", "grid_height", "region_columns", "region_rows",
                             "sampling_fps", "max_side")
                 if saved.get(key) != getattr(config, key)]
        frames = density["frames"]
        grid = (config.grid_height, config.grid_width)
        if density_maps.shape != (len(frames), *grid):
            wrong.append(f"density_maps shape {density_maps.shape}, expected {(len(frames), *grid)}")
        if flow_maps.shape != (len(frames) - 1, 2, *grid):
            wrong.append(f"flow_maps shape {flow_maps.shape}, expected {(len(frames) - 1, 2, *grid)}")
        if flow["flow_maps"]["channels"] != ["dx_norm_step", "dy_norm_step"]:
            wrong.append("flow_maps channels are not (dx_norm_step, dy_norm_step)")
        if density["input"]["frame_size"] != flow["input"]["frame_size"]:
            wrong.append("M4 and M5 frame_size differ")
        fps = {float(density["input"]["sampling"]["effective_fps"]),
               float(flow["summary"]["effective_fps"]), float(behaviour["input"]["effective_fps"])}
        if len(fps) != 1:
            wrong.append(f"effective fps differs between results: {sorted(fps)}")
        if wrong:
            raise ConfigMismatchError("The results do not fit together: " + "; ".join(wrong))
        if len(frames) < 2:
            raise FrameMismatchError("At least 2 sampled frames are needed.")

        index = [f["frame_index"] for f in frames]
        times = [f["timestamp_s"] for f in frames]
        pairs = (
            ("M4 map_index", [f["map_index"] for f in frames], list(range(len(frames)))),
            ("M5 frame_index_list", flow["frame_index_list"], index[1:]),
            ("M5 frames", [f["frame_index"] for f in flow["frames"]], index[1:]),
            ("M5 previous frames", [f["previous_frame_index"] for f in flow["frames"]], index[:-1]),
            ("M5 flow_index", [f["flow_index"] for f in flow["frames"]], list(range(len(index) - 1))),
            ("M5 times", [f["timestamp_s"] for f in flow["frames"]], times[1:]),
            ("M6 frames", [f["frame_index"] for f in behaviour["frames"]], index[1:]),
            ("M6 times", [f["timestamp_s"] for f in behaviour["frames"]], times[1:]),
        )
        for name, found, expected in pairs:
            if found != expected:
                raise FrameMismatchError(
                    f"{name} does not match M4's frames under the pairing rule "
                    f"(expected {len(expected)} entries, found {len(found)}). Re-run the later modules.")

        fingerprint = density_fingerprint(density, density_maps)
        if flow["input"]["density_fingerprint"] != fingerprint:
            raise StaleInputError("M4 changed after M5 was run. Run M5, then M6.")
        if (behaviour["input"]["density_fingerprint"] != fingerprint
                or behaviour["input"]["flow_created_at"] != flow["created_at"]):
            raise StaleInputError("M4 or M5 changed after M6 was run. Run M6 again.")
    except (KeyError, TypeError) as err:
        raise InvalidInputError(f"A source file is missing a field: {err}") from err
    if not (np.isfinite(density_maps).all() and np.isfinite(flow_maps).all()):
        raise InvalidInputError("A map array contains NaN or infinite values.")


def build_stack(density_maps: np.ndarray, flow_maps: np.ndarray) -> np.ndarray:
    """float32 (T, 3, H, W). Flow j ends at sampled frame j+1, so density starts at map 1."""
    return np.concatenate([density_maps[1:][:, None], flow_maps], axis=1).astype(np.float32)


def scalar_table(density: dict, flow: dict, behaviour: dict) -> tuple[list, list]:
    """Returns (columns, rows). Each column is (name, units); rows hold numbers or None."""
    region_ids = [r["region_id"] for r in flow["regions"]]
    columns: list[tuple[str, str]] = []
    values: list[list] = []

    def add(name: str, units: str, series: list):
        columns.append((name, units))
        values.append(series)

    d = density["frames"][1:]  # M4 rows aligned with the steps
    f = flow["frames"]
    b = behaviour["frames"]
    add("m4_person_count", "detected people", [x["person_count"] for x in d])
    add("m4_count_change", "people since previous sampled frame", [x["count_change"] for x in d])
    add("m4_count_smoothed", "people (trailing average)", [x["count_smoothed"] for x in d])
    for axis in ("x", "y"):
        add(f"m4_centre_{axis}_norm", "fraction of frame width/height",
            [None if x["centre_of_mass"] is None else x["centre_of_mass"][f"{axis}_norm"] for x in d])
    for key, units in (("count", "detected people"), ("count_change", "people since previous frame")):
        for i, rid in enumerate(region_ids):
            add(f"m4_{rid}_{key}", units, [x["regions"][i][key] for x in d])

    for name, key, units in (
            ("m5_crowd_cells", "cells", "grid cells in the crowd mask"),
            ("m5_crowd_speed_mean", "speed_norm_step", "normalised per step"),
            ("m5_crowd_speed_std", "speed_std_norm_step", "normalised per step"),
            ("m5_crowd_coherence", "direction_coherence", "0..1"),
            ("m5_crowd_still_fraction", "still_fraction", "0..1"),
            ("m5_crowd_speed_change", "speed_change_norm_step", "normalised per step")):
        add(name, units, [x["crowd_only"][key] for x in f])
    for i, rid in enumerate(region_ids):
        add(f"m5_{rid}_opposing_score", "0..1", [x["regions"][i]["opposing_score"] for x in f])

    # M6 stores 0 when a rule could not be judged. That means "unknown", so it becomes missing.
    for name in INDICATORS:
        add(f"m6_{name}_score", "0..1; missing when not evaluable",
            [x[f"{name}_score"] if x[f"{name}_evaluable"] else None for x in b])
    for name in INDICATORS:
        add(f"m6_{name}_evaluable", "1 = the rule had enough data",
            [x[f"{name}_evaluable"] for x in b])

    rows = [[series[step] for series in values] for step in range(len(f))]
    return columns, rows


def to_arrays(rows: list) -> tuple[np.ndarray, np.ndarray]:
    """None -> NaN in the values and False in the mask. Nothing is ever filled with 0."""
    values = np.array([[np.nan if v is None else v for v in row] for row in rows], dtype=np.float32)
    mask = np.array([[v is not None for v in row] for row in rows], dtype=bool)
    return values, mask


def channel_statistics(features: np.ndarray) -> list[dict]:
    """min, max, mean and std of each channel over all steps and cells of THIS video."""
    out = []
    for channel in CHANNELS:
        data = features[:, channel["index"]].astype(np.float64)
        out.append({"channel": channel["name"], "min": float(data.min()), "max": float(data.max()),
                    "mean": float(data.mean()), "std": float(data.std())})
    return out


def build_features(density: dict, density_maps: np.ndarray, flow: dict, flow_maps: np.ndarray,
                   behaviour: dict, config: AnalysisConfig | None = None,
                   feature_config: FeatureConfig | None = None,
                   video_id: str | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Validate and build in memory: (features, scalars, scalars_mask, manifest)."""
    config, fc = config or AnalysisConfig(), feature_config or FeatureConfig()
    check_inputs(density, density_maps, flow, flow_maps, behaviour, config, video_id)
    features = build_stack(density_maps, flow_maps)
    try:
        columns, rows = scalar_table(density, flow, behaviour)
    except (KeyError, TypeError, IndexError) as err:
        raise InvalidInputError(f"A source file has an unexpected structure: {err}") from err
    scalars, mask = to_arrays(rows)

    steps = len(features)
    frame_indices = list(flow["frame_index_list"])
    times = [f["timestamp_s"] for f in flow["frames"]]
    fps = float(flow["summary"]["effective_fps"])
    bounds = window_bounds(steps, fc.window_steps, fc.window_stride)
    message = None if bounds else (f"The video has {steps} steps, fewer than one window of "
                                   f"{fc.window_steps}, so there are 0 windows.")
    manifest = {
        "video_id": video_id or flow["video_id"],
        "module": "M7",
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "shapes": {"features": list(features.shape), "scalars": list(scalars.shape),
                   "scalars_mask": list(mask.shape)},
        "dtypes": {"features": "float32", "scalars": "float32", "scalars_mask": "bool"},
        "files": {"features": FEATURES_NAME, "scalars": SCALARS_NAME, "scalars_mask": MASK_NAME},
        "layout": {"features": "(T, C, H, W)", "scalars": "(T, F)"},
        "channels": CHANNELS,
        "scaled": False,
        "scalar_columns": [name for name, _ in columns],
        "scalar_units": {name: units for name, units in columns},
        "missing_values": "NaN in scalars.npy and False in scalars_mask.npy; never filled with 0",
        "missing_per_column": {name: int((~mask[:, i]).sum()) for i, (name, _) in enumerate(columns)},
        "grid": {"width": config.grid_width, "height": config.grid_height},
        "frame_size": density["input"]["frame_size"],
        "sampling": density["input"]["sampling"],
        "pairing_rule": PAIRING_RULE,
        "alignment": "step k = sampled frame k+1: density of that frame + flow from frame k to k+1",
        "steps": {"count": steps, "frame_index": frame_indices, "time_s": times,
                  "first_sampled_frame_not_used_as_a_step": density["frames"][0]["frame_index"]},
        "channel_statistics": channel_statistics(features),
        "windows": {
            **asdict(fc),
            "window_duration_s": round(fc.window_steps / fps, 4),
            "count": len(bounds),
            "formula": "floor((T - window_steps) / window_stride) + 1, or 0 if T < window_steps",
            "message": message,
            "list": [{"window": i, "start_step": a, "end_step": b,
                      "start_frame_index": frame_indices[a], "end_frame_index": frame_indices[b]}
                     for i, (a, b) in enumerate(bounds)],  # end_step is INCLUDED
        },
        "not_decided_here": {"scaling": "fit on the training set only (M8)",
                             "prediction_horizon": "part of M8",
                             "labels": "none exist; needed for M8"},
        "limitations": LIMITATIONS,
    }
    return features, scalars, mask, manifest


def run_build(density_dir: Path, flow_dir: Path, behaviour_dir: Path, out_dir: Path,
              config: AnalysisConfig | None = None, feature_config: FeatureConfig | None = None,
              video_id: str | None = None) -> dict:
    """Load, check, build and save. The manifest is written last, so it means "finished"."""
    inputs = load_inputs(density_dir, flow_dir, behaviour_dir)
    sources = describe_sources(source_files(density_dir, flow_dir, behaviour_dir))
    features, scalars, mask, manifest = build_features(
        **inputs, config=config, feature_config=feature_config, video_id=video_id)
    manifest["sources"] = sources

    out_dir.mkdir(parents=True, exist_ok=True)
    temporary = []
    for name, array in ((FEATURES_NAME, features), (SCALARS_NAME, scalars), (MASK_NAME, mask)):
        temporary.append((out_dir / (name + ".tmp"), out_dir / name))
        with open(temporary[-1][0], "wb") as handle:
            np.save(handle, array)
    temporary.append((out_dir / (MANIFEST_NAME + ".tmp"), out_dir / MANIFEST_NAME))
    temporary[-1][0].write_text(json.dumps(manifest, indent=1, allow_nan=False), encoding="utf-8")
    (out_dir / MANIFEST_NAME).unlink(missing_ok=True)  # never pair an old manifest with new arrays
    for source, target in temporary:
        os.replace(source, target)
    return manifest
