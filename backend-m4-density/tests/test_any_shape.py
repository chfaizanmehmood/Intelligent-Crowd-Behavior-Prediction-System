"""Any video shape. Every report and box here is SYNTHETIC.

Expected cells were worked out by hand: column = floor(x / width * 32), row = floor(y / height * 18).
"""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from m3_yolo.detector import Detection
from m4_density.services.analysis import analyze_report
from m4_density.services.report_input import InvalidReportError
from m4_density.shared_config import AnalysisConfig
from scripts.make_sample_video import make_synthetic_video

from conftest import box, make_report


def shaped_report(width, height, frames_boxes, max_side=640):
    report = make_report(frames_boxes)
    report["frame_size"] = {"width": width, "height": height}
    report["sampling"]["max_side"] = max_side
    return report


# (width, height, max_side, feet point, expected (row, column), expected region)
CASES = [
    # 4:3, cells 20 x 26.667 px
    (640, 480, 640, (610, 450), (16, 30), "r2c2"),
    (640, 480, 640, (330, 250), (9, 16), "r1c1"),
    (640, 480, 640, (30, 130), (4, 1), "r0c0"),
    # portrait, cells 11.25 x 35.556 px
    (360, 640, 640, (100, 600), (16, 8), "r2c0"),
    (360, 640, 640, (300, 100), (2, 26), "r0c2"),
    (360, 640, 640, (186, 338), (9, 16), "r1c1"),
    # 1280x720 needs max_side=None (no resize); with max_side 640 M2 never makes this size
    (1280, 720, None, (1210, 690), (17, 30), "r2c2"),
    (1280, 720, None, (500, 90), (2, 12), "r0c1"),
]


@pytest.mark.parametrize("width, height, max_side, feet, cell, region", CASES)
def test_box_lands_in_expected_cell_and_region(width, height, max_side, feet, cell, region):
    report = shaped_report(width, height, [[box(*feet)]], max_side)
    result, maps = analyze_report(report, AnalysisConfig(max_side=max_side))
    assert maps.shape == (1, 18, 32)
    assert np.unravel_index(maps[0].argmax(), maps[0].shape) == cell
    counts = {r["region_id"]: r["count"] for r in result["frames"][0]["regions"]}
    assert counts[region] == 1 and sum(counts.values()) == 1


@pytest.mark.parametrize("width, height, max_side", [(640, 480, 640), (360, 640, 640), (1280, 720, None)])
def test_sums_density_and_cell_size_for_every_shape(width, height, max_side):
    # Boxes in three corners and the centre, then an empty frame.
    people = [box(6, 31), box(width - 6, height), box(width - 6, 31), box(width / 2, height / 2)]
    result, maps = analyze_report(shaped_report(width, height, [people, []], max_side),
                                  AnalysisConfig(max_side=max_side))
    assert maps.dtype == np.float32 and maps.shape == (2, 18, 32)
    np.testing.assert_allclose(maps.sum(axis=(1, 2), dtype=np.float64), [4, 0], atol=1e-5)
    frame = result["frames"][0]
    assert sum(r["count"] for r in frame["regions"]) == frame["person_count"] == 4

    assert result["frame_size"] == {"width": width, "height": height}
    assert result["grid"] == {"width": 32, "height": 18}
    cell = result["cell_size_px"]
    assert cell["width"] == pytest.approx(width / 32) and cell["height"] == pytest.approx(height / 18)
    assert cell["area_px"] == pytest.approx(width * height / 576, rel=1e-6)

    assert frame["image_density_per_10k_px"] == pytest.approx(4 * 10_000 / (width * height), abs=1e-6)
    for region, row in zip(result["regions"], frame["regions"]):
        columns = region["grid_columns"][1] - region["grid_columns"][0]
        rows = region["grid_rows"][1] - region["grid_rows"][0]
        area = columns * (width / 32) * rows * (height / 18)  # real cell area x number of cells
        assert region["area_px"] == pytest.approx(area, abs=0.01)
        assert row["image_density_per_10k_px"] == pytest.approx(row["count"] * 10_000 / area, abs=1e-6)
    assert sum(r["area_px"] for r in result["regions"]) == pytest.approx(width * height, abs=0.1)
    assert frame["physical_density_per_m2"] is None


def test_same_relative_position_gives_same_map_on_every_shape():
    """A person at 70 % across and 40 % down lands identically whatever the frame shape."""
    maps = []
    for width, height in [(640, 360), (640, 480), (360, 640)]:
        report = shaped_report(width, height, [[box(0.7 * width, 0.4 * height)]])
        maps.append(analyze_report(report)[1][0])
    np.testing.assert_allclose(maps[1], maps[0], atol=1e-6)
    np.testing.assert_allclose(maps[2], maps[0], atol=1e-6)


@pytest.mark.parametrize("bbox", [[10, 10, 361, 100], [10, 10, 50, 641]])
def test_box_outside_a_portrait_frame_is_still_rejected(bbox):
    report = shaped_report(360, 640, [[{"bbox": bbox, "confidence": 0.9}]])
    with pytest.raises(InvalidReportError, match="outside"):
        analyze_report(report)


@pytest.mark.parametrize("size", [(320, 240), (180, 320)])
def test_api_accepts_4_by_3_and_portrait_videos(tmp_path, size):
    """Whole API path with a SYNTHETIC video and a fake detector."""

    class FakeDetector:
        def describe(self):
            return {"model": "fake"}

        def detect(self, image):
            h, w = image.shape[:2]
            return [Detection(w - 30, h - 60, w - 10, h - 5, 0.9)]

    client = TestClient(create_app(Settings(storage_dir=tmp_path / "storage"), detector=FakeDetector()))
    video = make_synthetic_video(tmp_path / "s.avi", n_frames=25, fps=25.0, size=size)
    video_id = client.post("/api/upload-video", files={
        "file": ("s.avi", video.read_bytes(), "application/octet-stream")}).json()["videoId"]
    response = client.post(f"/api/analyze-density/{video_id}")
    assert response.status_code == 200, response.text
    assert response.json()["mapsShape"] == [5, 18, 32]
    saved = client.get(f"/api/density/{video_id}").json()
    assert saved["frame_size"] == {"width": size[0], "height": size[1]}
    assert saved["frames"][0]["regions"][8]["count"] == 1  # bottom-right region
