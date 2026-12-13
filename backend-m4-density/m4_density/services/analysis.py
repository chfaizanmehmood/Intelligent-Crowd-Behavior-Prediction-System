"""Turn an M3 report into density.json and density_maps.npy.

Output folder (next to the upload, like M3's detection/ folder):
    storage/videos/<video_id>/density/density.json
    storage/videos/<video_id>/density/density_maps.npy   float32 (T, grid_h, grid_w)
Frame i in density.json "frames" is maps[i].
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from m4_density.services.density import (
    build_regions,
    cell_size_px,
    centre_of_mass,
    density_map,
    feet_points,
    grid_cells,
    image_density,
    region_counts,
    trailing_average,
)
from m4_density.services.report_input import check_config_matches, load_report, validate_report
from m4_density.shared_config import AnalysisConfig

RESULT_NAME = "density.json"
MAPS_NAME = "density_maps.npy"

LIMITATIONS = [
    "The person count is the number of YOLOv8 detections. Its accuracy has not been measured "
    "on this footage; YOLO misses people in dense or occluded crowds.",
    "Density is in image space only (people per 10,000 image pixels). It is not people per "
    "square metre: there is no camera calibration, so physical_density_per_m2 is null.",
    "Because of perspective, people near the top of the frame are usually farther away and "
    "smaller, so image-space density is not reliably comparable between regions.",
    "The density map spreads each detected person (mass 1) around the feet point (bottom-centre "
    "of the box). It cannot add people YOLO missed, and an occluded box may put the feet point "
    "too high.",
    "The grid has the same shape (columns x rows) for every video, so cells are square only "
    "for frames shaped like the grid (16:9 for 32x18). The Gaussian width is set in cells, so "
    "in pixels it is stretched on other shapes (see cell_size_px).",
    "Region counts use the grid cell holding the feet point. The smoothed map spreads mass over "
    "neighbouring cells, so summing map cells over a region can differ from its count.",
    "Centre of mass and region share changes come from detections only. They are not speed or "
    "direction of movement: nobody is tracked. Motion is measured later by M5 optical flow.",
    "Changes between frames also include detection flicker (a person missed in one frame and "
    "found in the next).",
    "PostgreSQL storage is planned and not implemented; results are saved as files.",
]


def _round(value: float, digits: int = 4) -> float:
    return round(float(value), digits)


def analyze_report(report: dict, config: AnalysisConfig | None = None,
                   video_id: str | None = None) -> tuple[dict, np.ndarray]:
    """Validate the report and compute everything in memory. Returns (result, maps)."""
    config = config or AnalysisConfig()
    validate_report(report, video_id)
    check_config_matches(report, config)

    video_id = video_id or report.get("video_id")
    width, height = report["frame_size"]["width"], report["frame_size"]["height"]
    grid_w, grid_h = config.grid_width, config.grid_height
    regions = build_regions(width, height, config)
    cell_w, cell_h = cell_size_px(width, height, grid_w, grid_h)
    source = report["frames"]
    counts = [f["person_count"] for f in source]
    smoothed = trailing_average(counts, config.smoothing_window)

    maps = np.zeros((len(source), grid_h, grid_w), dtype=np.float32)
    frames: list[dict] = []
    for i, frame in enumerate(source):
        points = feet_points(frame["detections"])
        maps[i] = density_map(points, width, height, grid_w, grid_h, config.gaussian_sigma_cells)
        per_region = region_counts(grid_cells(points, width, height, grid_w, grid_h), regions)
        total = frame["person_count"]
        previous = frames[-1] if frames else None

        region_rows = []
        for r, (region, count) in enumerate(zip(regions, per_region)):
            share = count / total if total else 0.0
            before = previous["regions"][r] if previous else None
            region_rows.append({
                "region_id": region["region_id"],
                "count": count,
                "share": _round(share, 6),
                "image_density_per_10k_px": _round(image_density(count, region["area_px"]), 6),
                "count_change": None if before is None else count - before["count"],
                "share_change": None if before is None else _round(share - before["share"], 6),
            })

        com = centre_of_mass(points)
        frames.append({
            "video_id": video_id,
            "frame_index": frame["frame_index"],
            "timestamp_s": frame["timestamp_s"],
            "map_index": i,
            "person_count": total,
            "count_change": None if previous is None else total - previous["person_count"],
            "count_smoothed": _round(smoothed[i]),
            "image_density_per_10k_px": _round(image_density(total, width * height), 6),
            "physical_density_per_m2": None,
            "density_map_sum": _round(maps[i].sum(dtype=np.float64), 6),
            "centre_of_mass": None if com is None else {
                "x_px": _round(com[0], 2), "y_px": _round(com[1], 2),
                "x_norm": _round(com[0] / width), "y_norm": _round(com[1] / height),
            },
            "regions": region_rows,
        })

    result = {
        "video_id": video_id,
        "module": "M4",
        "schema_version": 2,  # 2 added frame_size, grid and cell_size_px
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input": {
            "source": "M3 detection report",
            "report_created_at": report.get("created_at"),
            "detector": report["detector"],
            "sampling": report["sampling"],
            "source_size": report.get("source_size"),
            "frame_size": report["frame_size"],
        },
        "config": asdict(config),
        "frame_size": {"width": width, "height": height},
        "grid": {"width": grid_w, "height": grid_h},
        # Real size of one grid cell in this video's analysed pixels.
        "cell_size_px": {"width": _round(cell_w, 6), "height": _round(cell_h, 6),
                         "area_px": _round(cell_w * cell_h, 6)},
        "person_position": "bottom-centre of the bounding box (feet point)",
        "density_units": "people per 10,000 image pixels",
        "regions": [{**r, "area_px": _round(r["area_px"], 2)} for r in regions],
        "density_maps": {"file": MAPS_NAME, "dtype": "float32",
                         "shape": list(maps.shape), "order": "(T, H, W); T follows frames[].map_index"},
        "summary": _summary(frames, regions),
        "limitations": LIMITATIONS,
        "frames": frames,
    }
    return result, maps


def _summary(frames: list[dict], regions: list[dict]) -> dict:
    counts = [f["person_count"] for f in frames]
    peak = max(range(len(counts)), key=counts.__getitem__)  # first frame with the maximum
    changed = frames[1:]
    largest = max(changed, key=lambda f: abs(f["count_change"])) if changed else None
    with_com = [f for f in frames if f["centre_of_mass"] is not None]

    def com_entry(frame: dict) -> dict:
        return {"frame_index": frame["frame_index"], **frame["centre_of_mass"]}

    first, last = frames[0], frames[-1]
    return {
        "frames": len(frames),
        "total_detections": sum(counts),
        "mean_person_count": _round(sum(counts) / len(counts), 3),
        "min_person_count": min(counts),
        "max_person_count": counts[peak],
        "peak_frame_index": frames[peak]["frame_index"],
        "peak_timestamp_s": frames[peak]["timestamp_s"],
        "largest_count_change": None if largest is None else {
            "from_frame_index": frames[largest["map_index"] - 1]["frame_index"],
            "to_frame_index": largest["frame_index"],
            "change": largest["count_change"],
        },
        "first_centre_of_mass": com_entry(with_com[0]) if with_com else None,
        "last_centre_of_mass": com_entry(with_com[-1]) if with_com else None,
        # Net change of each region between the first and last sampled frame.
        "region_shift_first_to_last": [{
            "region_id": region["region_id"],
            "count_change": last["regions"][r]["count"] - first["regions"][r]["count"],
            "share_change": _round(last["regions"][r]["share"] - first["regions"][r]["share"], 6),
        } for r, region in enumerate(regions)],
        "mean_region_count": {
            region["region_id"]: _round(sum(f["regions"][r]["count"] for f in frames) / len(frames), 3)
            for r, region in enumerate(regions)
        },
    }


def save_result(result: dict, maps: np.ndarray, out_dir: Path) -> None:
    """Write both files through temporary files so a half-written file is never read."""
    out_dir.mkdir(parents=True, exist_ok=True)
    maps_tmp = out_dir / (MAPS_NAME + ".tmp")
    with open(maps_tmp, "wb") as handle:  # a file object stops numpy adding ".npy"
        np.save(handle, maps)
    json_tmp = out_dir / (RESULT_NAME + ".tmp")
    json_tmp.write_text(json.dumps(result, indent=1, allow_nan=False), encoding="utf-8")
    os.replace(maps_tmp, out_dir / MAPS_NAME)
    os.replace(json_tmp, out_dir / RESULT_NAME)  # last: its presence means "finished"


def run_density(report_path: Path, out_dir: Path, config: AnalysisConfig | None = None,
                video_id: str | None = None) -> dict:
    """Load M3's report, analyse it, save the two output files and return the result."""
    result, maps = analyze_report(load_report(report_path), config, video_id)
    save_result(result, maps, out_dir)
    return result
