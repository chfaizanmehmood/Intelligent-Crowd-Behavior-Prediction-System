"""Read and check the M3 detection report before M4 trusts any number in it."""
from __future__ import annotations

import json
import math
from pathlib import Path


class DensityError(Exception):
    """Base class. `code` goes into the API error body."""

    code = "density_error"


class ReportMissingError(DensityError):
    code = "detection_report_missing"


class InvalidReportError(DensityError):
    code = "invalid_detection_report"


class ConfigMismatchError(DensityError):
    code = "config_mismatch"


def load_report(path: Path) -> dict:
    """Load M3's report.json. Raises ReportMissingError or InvalidReportError."""
    if not path.is_file():
        raise ReportMissingError("No M3 detection report exists for this video.")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as err:
        raise InvalidReportError(f"report.json cannot be read as JSON: {err}") from err


def _is_number(value) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_report(report: dict, video_id: str | None = None) -> None:
    """Raise InvalidReportError with a message that says exactly what is wrong."""

    def fail(message: str):
        raise InvalidReportError(message)

    if not isinstance(report, dict):
        fail("The report must be a JSON object.")
    for key in ("detector", "sampling", "frame_size", "frames"):
        if key not in report:
            fail(f"The report has no '{key}' field.")
    if video_id is not None and report.get("video_id") not in (None, video_id):
        fail(f"The report belongs to video '{report.get('video_id')}', not '{video_id}'.")

    size = report["frame_size"]
    if not (isinstance(size, dict) and all(_is_int(size.get(k)) and size[k] > 0
                                           for k in ("width", "height"))):
        fail("frame_size must contain a positive integer width and height.")
    width, height = size["width"], size["height"]

    sampling = report["sampling"]
    if not (isinstance(sampling, dict)
            and all(_is_number(sampling.get(k)) and sampling[k] > 0
                    for k in ("source_fps", "effective_fps"))
            and _is_int(sampling.get("step")) and sampling["step"] > 0
            and "max_side" in sampling):
        fail("sampling must contain source_fps, step, effective_fps and max_side.")

    frames = report["frames"]
    if not isinstance(frames, list) or not frames:
        fail("frames must be a non-empty list.")

    previous = None
    for position, frame in enumerate(frames):
        where = f"frames[{position}]"
        if not isinstance(frame, dict):
            fail(f"{where} must be an object.")
        index, time_s = frame.get("frame_index"), frame.get("timestamp_s")
        if not (_is_int(index) and index >= 0):
            fail(f"{where}: frame_index must be a non-negative integer.")
        if not (_is_number(time_s) and time_s >= 0):
            fail(f"{where}: timestamp_s must be a non-negative number.")
        if previous is not None:
            if index <= previous[0] or time_s <= previous[1]:
                fail(f"{where}: frames are not in increasing order "
                     f"(frame_index {index} after {previous[0]}).")
            # A gap would make "change between consecutive frames" wrong.
            if index - previous[0] != sampling["step"]:
                fail(f"{where}: expected frame_index {previous[0] + sampling['step']} "
                     f"(sampling step {sampling['step']}), found {index}.")
        previous = (index, time_s)

        detections = frame.get("detections")
        if not isinstance(detections, list):
            fail(f"{where}: detections must be a list.")
        count = frame.get("person_count")
        if not _is_int(count) or count != len(detections):
            fail(f"{where}: person_count ({count}) does not equal the number of "
                 f"detections ({len(detections)}).")
        for number, detection in enumerate(detections):
            box = detection.get("bbox") if isinstance(detection, dict) else None
            if not (isinstance(box, list) and len(box) == 4 and all(map(_is_number, box))):
                fail(f"{where} detection {number}: bbox must be 4 numbers [x1, y1, x2, y2].")
            x1, y1, x2, y2 = box
            if not (x2 > x1 and y2 > y1):
                fail(f"{where} detection {number}: bbox {box} is degenerate.")
            if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
                fail(f"{where} detection {number}: bbox {box} is outside the "
                     f"{width}x{height} frame.")


def check_config_matches(report: dict, config) -> None:
    """Raise ConfigMismatchError if the shared config disagrees with how M3 sampled."""
    sampling, size = report["sampling"], report["frame_size"]
    problems = []

    if sampling["max_side"] != config.max_side:
        problems.append(f"max_side: report {sampling['max_side']}, config {config.max_side}")
    if config.max_side is not None and max(size["width"], size["height"]) > config.max_side:
        problems.append(f"frame_size {size['width']}x{size['height']} is larger than "
                        f"max_side {config.max_side}")

    # Same rule as M1/M2 iter_frames(): keep every `step`-th source frame.
    expected_step = max(1, round(sampling["source_fps"] / config.sampling_fps))
    if sampling["step"] != expected_step:
        problems.append(f"sampling step: report {sampling['step']}, but {config.sampling_fps} fps "
                        f"from a {sampling['source_fps']} fps video needs {expected_step}")
    if not math.isclose(sampling["effective_fps"], sampling["source_fps"] / sampling["step"],
                        rel_tol=1e-3):
        problems.append(f"effective_fps {sampling['effective_fps']} does not equal "
                        "source_fps / step")

    cell_w = size["width"] / config.grid_width
    cell_h = size["height"] / config.grid_height
    if abs(cell_w / cell_h - 1) > config.aspect_tolerance:
        problems.append(f"grid {config.grid_width}x{config.grid_height} does not match the shape of "
                        f"the {size['width']}x{size['height']} frame (cells would be "
                        f"{cell_w:.1f}x{cell_h:.1f} px)")

    if problems:
        raise ConfigMismatchError("The M4 config disagrees with the M3 report: "
                                  + "; ".join(problems))
