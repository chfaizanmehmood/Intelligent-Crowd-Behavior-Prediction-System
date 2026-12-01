"""Per-frame maths, checked on SYNTHETIC boxes with answers worked out by hand."""
import json

import numpy as np
import pytest

from m4_density.services.analysis import analyze_report, run_density
from m4_density.services.density import build_regions, density_map, feet_points, split_edges
from m4_density.shared_config import AnalysisConfig

from conftest import box, make_report


def counts_by_region(frame):
    return {r["region_id"]: r["count"] for r in frame["regions"]}


def test_shared_config_defaults_and_m3_sampling(config):
    from m3_yolo.config import DetectionSettings

    assert (config.grid_width, config.grid_height) == (32, 18)
    assert (config.region_columns, config.region_rows) == (3, 3)
    assert config.sampling_fps == DetectionSettings().target_fps
    assert config.max_side == DetectionSettings().max_side


def test_feet_point_is_bottom_centre():
    np.testing.assert_allclose(feet_points([{"bbox": [10, 20, 30, 100]}]), [[20, 100]])


def test_regions_cover_the_frame_exactly(config):
    assert split_edges(32, 3) == [0, 11, 22, 32]
    assert split_edges(18, 3) == [0, 6, 12, 18]
    regions = build_regions(640, 360, config)
    assert len(regions) == 9
    assert sum(r["area_px"] for r in regions) == pytest.approx(640 * 360)


@pytest.mark.parametrize("feet, region_id", [
    ((100, 50), "r0c0"), ((320, 180), "r1c1"), ((600, 350), "r2c2"),
    ((600, 50), "r0c2"), ((100, 350), "r2c0"),
    ((219.9, 119.9), "r0c0"), ((220, 120), "r1c1"),   # exactly on the dividing lines
    ((635, 360), "r2c2"),                             # feet on the bottom edge
])
def test_synthetic_box_lands_in_expected_region(feet, region_id):
    result, _ = analyze_report(make_report([[box(*feet)]]))
    assert counts_by_region(result["frames"][0]) == {
        f"r{r}c{c}": int(f"r{r}c{c}" == region_id) for r in range(3) for c in range(3)}


def test_region_uses_feet_not_box_centre():
    # Box centre is in the top row (y=100) but the feet (y=160) are in the middle row.
    result, _ = analyze_report(make_report([[box(100, 160, h=120)]]))
    assert counts_by_region(result["frames"][0])["r1c0"] == 1


def test_region_counts_shares_and_density_add_up():
    people = [box(50, 40), box(60, 45), box(320, 200), box(630, 355), box(5, 30, w=10)]
    result, _ = analyze_report(make_report([people]))
    frame = result["frames"][0]
    assert sum(r["count"] for r in frame["regions"]) == frame["person_count"] == 5
    assert sum(r["share"] for r in frame["regions"]) == pytest.approx(1.0, abs=1e-5)
    assert frame["image_density_per_10k_px"] == pytest.approx(5 * 10_000 / (640 * 360), abs=1e-6)
    # r0c0 is 11x6 cells of 20x20 px = 220x120 px and holds 3 people.
    assert frame["regions"][0]["image_density_per_10k_px"] == pytest.approx(
        3 * 10_000 / (220 * 120), abs=1e-6)
    assert frame["physical_density_per_m2"] is None


@pytest.mark.parametrize("feet", [(320, 180), (5, 30), (635, 360), (0.5, 31), (639.5, 31), (320, 360)])
def test_map_sum_is_one_per_person_even_at_borders(feet):
    result = density_map(np.array([feet], dtype=float), 640, 360, 32, 18, 1.0)
    assert result.dtype == np.float32 and result.shape == (18, 32)
    assert result.sum(dtype=np.float64) == pytest.approx(1.0, abs=1e-5)
    assert result.min() >= 0


def test_map_sum_equals_count_and_peak_is_at_the_feet():
    people = [box(5, 30), box(635, 360), box(320, 180), box(321, 181)]
    _, maps = analyze_report(make_report([people]))
    assert maps[0].sum(dtype=np.float64) == pytest.approx(4.0, abs=1e-5)
    single = density_map(np.array([[210.0, 110.0]]), 640, 360, 32, 18, 1.0)
    assert np.unravel_index(single.argmax(), single.shape) == (5, 10)  # row 110/20, col 210/20


def test_empty_frame_gives_zeros():
    result, maps = analyze_report(make_report([[], []]))
    assert maps.shape == (2, 18, 32) and not maps.any()
    for frame in result["frames"]:
        assert frame["person_count"] == 0 and frame["density_map_sum"] == 0
        assert frame["image_density_per_10k_px"] == 0
        assert frame["centre_of_mass"] is None
        assert all(r["count"] == 0 and r["share"] == 0 for r in frame["regions"])
    assert result["summary"]["first_centre_of_mass"] is None


def test_single_frame_has_no_changes():
    result, _ = analyze_report(make_report([[box(100, 100)]]))
    assert result["frames"][0]["count_change"] is None
    assert result["summary"]["largest_count_change"] is None


def test_count_and_region_changes_peak_and_moving_average():
    left, right = box(50, 100), box(600, 300)
    report = make_report([[left], [left, left, right], [right], [right, right, right]])
    result, _ = analyze_report(report, AnalysisConfig(smoothing_window=2))
    frames = result["frames"]
    assert [f["count_change"] for f in frames] == [None, 2, -2, 2]
    assert [f["count_smoothed"] for f in frames] == [1.0, 2.0, 2.0, 2.0]
    assert [f["regions"][0]["count_change"] for f in frames] == [None, 1, -2, 0]
    assert [f["regions"][8]["count_change"] for f in frames] == [None, 1, 0, 2]
    assert frames[1]["regions"][0]["share_change"] == pytest.approx(2 / 3 - 1, abs=1e-5)
    summary = result["summary"]
    assert (summary["peak_frame_index"], summary["max_person_count"]) == (5, 3)  # first of two 3s
    assert summary["largest_count_change"] == {"from_frame_index": 0, "to_frame_index": 5, "change": 2}
    shift = {r["region_id"]: r for r in summary["region_shift_first_to_last"]}
    assert shift["r0c0"]["count_change"] == -1 and shift["r2c2"]["count_change"] == 3
    assert shift["r2c2"]["share_change"] == 1.0


def test_centre_of_mass_for_known_layout():
    result, _ = analyze_report(make_report([[box(100, 100), box(300, 200), box(200, 330)]]))
    com = result["frames"][0]["centre_of_mass"]
    assert (com["x_px"], com["y_px"]) == (200.0, 210.0)
    assert com["x_norm"] == pytest.approx(200 / 640, abs=1e-4)
    assert com["y_norm"] == pytest.approx(210 / 360, abs=1e-4)


def test_no_speed_or_direction_and_no_per_m2_values():
    result, _ = analyze_report(make_report([[box(100, 100)], [box(300, 100)]]))

    def keys(node):
        if isinstance(node, dict):
            for key, value in node.items():
                yield key, value
                yield from keys(value)
        elif isinstance(node, list):
            for item in node:
                yield from keys(item)

    for key, value in keys(result):
        assert not any(word in key.lower() for word in ("speed", "velocity", "direction"))
        if "per_m2" in key:
            assert value is None
    assert result["limitations"]


def test_saved_files_match_each_other(tmp_path):
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(make_report([[box(100, 100)], [], [box(5, 30)] * 3])))
    result = run_density(report_path, tmp_path / "density", video_id="a" * 32)
    saved = json.loads((tmp_path / "density" / "density.json").read_text(encoding="utf-8"))
    maps = np.load(tmp_path / "density" / "density_maps.npy")
    assert saved == result
    assert maps.dtype == np.float32 and list(maps.shape) == saved["density_maps"]["shape"] == [3, 18, 32]
    for frame in saved["frames"]:
        assert frame["video_id"] == "a" * 32
        assert maps[frame["map_index"]].sum() == pytest.approx(frame["person_count"], abs=1e-4)
    assert not list((tmp_path / "density").glob("*.tmp"))
