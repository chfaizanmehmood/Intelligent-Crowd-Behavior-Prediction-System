"""Bad reports and config disagreements must be refused. All reports here are SYNTHETIC."""
import pytest

from m4_density.services.analysis import analyze_report
from m4_density.services.report_input import (
    ConfigMismatchError,
    InvalidReportError,
    ReportMissingError,
    load_report,
)
from m4_density.shared_config import AnalysisConfig

from conftest import box, make_report


def good():
    return make_report([[box(100, 100)], [box(200, 200)]])


def test_good_report_is_accepted():
    analyze_report(good())


def _set(path, value):
    def change(report):
        node = report
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
    return change


BBOX = ("frames", 0, "detections", 0, "bbox")


@pytest.mark.parametrize("change, message", [
    (_set(("frames", 0, "person_count"), 2), "does not equal"),
    (_set(BBOX, [600, 100, 641, 200]), "outside"),
    (_set(BBOX, [-1, 100, 50, 200]), "outside"),
    (_set(BBOX, [10, 300, 50, 361]), "outside"),
    (_set(BBOX, [50, 100, 50, 200]), "degenerate"),
    (_set(BBOX, [50, 200, 90, 100]), "degenerate"),
    (_set(BBOX, [1, 2, 3]), "4 numbers"),
    (_set(BBOX, [1, 2, float("nan"), 40]), "4 numbers"),
    (_set(("frames", 1, "frame_index"), 0), "order"),
    (_set(("frames", 1, "timestamp_s"), 0.0), "order"),
    (_set(("frames", 1, "frame_index"), 15), "expected frame_index 5"),
    (_set(("frames",), []), "non-empty"),
    (_set(("frame_size",), {"width": 0, "height": 360}), "frame_size"),
    (_set(("sampling",), {"source_fps": 25.0}), "sampling"),
    (lambda r: r.pop("detector"), "detector"),
])
def test_invalid_report_is_rejected(change, message):
    report = good()
    change(report)
    with pytest.raises(InvalidReportError, match=message):
        analyze_report(report)


def test_report_for_another_video_is_rejected():
    with pytest.raises(InvalidReportError, match="belongs to video"):
        analyze_report(good(), video_id="b" * 32)


@pytest.mark.parametrize("config, message", [
    (AnalysisConfig(sampling_fps=10.0), "sampling step"),
    (AnalysisConfig(max_side=960), "max_side"),
    (AnalysisConfig(grid_width=32, grid_height=24), "shape"),
])
def test_config_that_disagrees_with_report_raises(config, message):
    with pytest.raises(ConfigMismatchError, match=message):
        analyze_report(good(), config)


@pytest.mark.parametrize("change, message", [
    (_set(("sampling", "effective_fps"), 12.0), "effective_fps"),
    (_set(("frame_size",), {"width": 640, "height": 480}), "shape"),
])
def test_report_that_disagrees_with_config_raises(change, message):
    report = good()
    change(report)
    with pytest.raises(ConfigMismatchError, match=message):
        analyze_report(report)


@pytest.mark.parametrize("bad", [
    {"grid_width": 0}, {"region_columns": 40}, {"sampling_fps": 0},
    {"gaussian_sigma_cells": 0}, {"smoothing_window": 0},
])
def test_impossible_config_is_refused(bad):
    with pytest.raises(ValueError):
        AnalysisConfig(**bad)


def test_missing_and_corrupt_report_files(tmp_path):
    with pytest.raises(ReportMissingError):
        load_report(tmp_path / "report.json")
    (tmp_path / "report.json").write_text("{not json")
    with pytest.raises(InvalidReportError):
        load_report(tmp_path / "report.json")
