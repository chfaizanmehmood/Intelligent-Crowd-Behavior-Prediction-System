"""The box-based crowd mask. Every box here is SYNTHETIC. 320x180 frame: cells are 10x10 px."""
import numpy as np
import pytest

from m4_density.shared_config import FlowConfig
from m5_flow.services.analysis import (
    FrameMismatchError,
    InvalidDetectionReportError,
    ReportNeededError,
    analyze_flow,
)
from m5_flow.services.flow_maths import box_mask, opposing_groups

from conftest import fake_density, fake_report, moving_frames, samples


def mask_of(boxes, width=320, height=180, fraction=0.2):
    return box_mask([{"bbox": b} for b in boxes], width, height, 32, 18, fraction)


def cells(rows, cols):
    expected = np.zeros((18, 32), dtype=bool)
    expected[rows[0]:rows[1], cols[0]:cols[1]] = True
    return expected


def test_a_person_box_marks_all_cells_it_covers():
    # x 50..80 = columns 5,6,7; y 20..90 = rows 2..8
    np.testing.assert_array_equal(mask_of([[50, 20, 80, 90]]), cells((2, 9), (5, 8)))


def test_outside_the_boxes_stays_empty_and_two_boxes_add_up():
    mask = mask_of([[0, 0, 20, 20], [300, 160, 320, 180]])
    np.testing.assert_array_equal(mask, cells((0, 2), (0, 2)) | cells((16, 18), (30, 32)))
    assert not mask_of([]).any()


def test_slivers_below_the_fraction_are_not_marked():
    # Covers cell column 5 fully and only 1 px (10 %) of column 6.
    np.testing.assert_array_equal(mask_of([[50, 20, 61, 30]]), cells((2, 3), (5, 6)))
    # 3 px of column 6 is 30 %, above 20 %.
    np.testing.assert_array_equal(mask_of([[50, 20, 63, 30]]), cells((2, 3), (5, 7)))
    # Exactly the fraction is not "beyond" it.
    np.testing.assert_array_equal(mask_of([[50, 20, 62, 30]]), cells((2, 3), (5, 6)))


@pytest.mark.parametrize("width, height", [(640, 360), (640, 480), (360, 640)])
def test_same_relative_box_gives_same_cells_on_any_shape(width, height):
    box = [width * 8 / 32, height * 3 / 18, width * 12 / 32, height * 10 / 18]
    np.testing.assert_array_equal(mask_of([box], width, height), cells((3, 10), (8, 12)))


def test_flow_uses_the_box_mask_and_keeps_shapes():
    density, maps = fake_density(320, 180, 4)
    report = fake_report(density, [[50, 20, 80, 90]])
    result, flow_maps, arrays = analyze_flow(
        samples(moving_frames(320, 180, 4, 3, 0)), density, maps, report=report)
    assert flow_maps.shape == (3, 2, 18, 32)
    assert result["frame_index_list"] == [5, 10, 15]
    for k in range(3):
        np.testing.assert_array_equal(arrays["crowd_mask"][k], cells((2, 9), (5, 8)))
        assert result["frames"][k]["crowd_only"]["cells"] == 21


def test_mask_follows_the_later_frame_of_each_pair():
    density, maps = fake_density(320, 180, 3)
    report = fake_report(density, [[0, 0, 10, 10]])
    report["frames"][2]["detections"] = [{"bbox": [100, 100, 110, 110], "confidence": 0.9}]
    arrays = analyze_flow(samples(moving_frames(320, 180, 3, 1, 0)), density, maps, report=report)[2]
    np.testing.assert_array_equal(arrays["crowd_mask"][0], cells((0, 1), (0, 1)))
    np.testing.assert_array_equal(arrays["crowd_mask"][1], cells((10, 11), (10, 11)))


@pytest.mark.parametrize("change, error", [
    (lambda r: None, ReportNeededError),
    (lambda r: r["frames"].pop() and r, FrameMismatchError),
    (lambda r: r.update(frame_size={"width": 640, "height": 360}) or r, FrameMismatchError),
    (lambda r: r["frames"][0].update(person_count=5) or r, InvalidDetectionReportError),
])
def test_report_problems_are_refused(change, error):
    density, maps = fake_density(320, 180, 3)
    report = change(fake_report(density))
    with pytest.raises(error):
        analyze_flow(samples(moving_frames(320, 180, 3, 1, 0)), density, maps, report=report)


def test_report_newer_than_m4_is_refused():
    density, maps = fake_density(320, 180, 3)
    report = fake_report(density)
    density["input"]["report_created_at"] = "an earlier run"
    with pytest.raises(FrameMismatchError, match="changed after M4"):
        analyze_flow(samples(moving_frames(320, 180, 3, 1, 0)), density, maps, report=report)


def test_opposing_groups_report_each_groups_speed():
    dx = np.array([3.0, 3.0, 3.0, -1.0, -1.0])
    score, sizes, means = opposing_groups(dx, np.zeros(5), FlowConfig(),
                                          np.array([0.3, 0.3, 0.3, 0.1, 0.1]))
    assert sorted(zip(sizes, means)) == [(2, pytest.approx(0.1)), (3, pytest.approx(0.3))]
    assert score == pytest.approx(2 * 2 / 11)
    assert opposing_groups(np.ones(5), np.zeros(5), FlowConfig())[1:] == ([0, 0], [None, None])


@pytest.mark.parametrize("bad", [{"crowd_mask_source": "feet"}, {"crowd_box_min_cell_fraction": 1.0}])
def test_bad_mask_config_is_refused(bad):
    with pytest.raises(ValueError):
        FlowConfig(**bad)
