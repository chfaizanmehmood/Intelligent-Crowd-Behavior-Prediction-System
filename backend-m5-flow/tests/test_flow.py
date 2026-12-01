"""Flow results checked on SYNTHETIC textures whose true movement is known."""
import numpy as np
import pytest

from m4_density.shared_config import FlowConfig
from m5_flow.services.analysis import (
    FlowConfigMismatchError,
    FrameMismatchError,
    InvalidDensityError,
    NotEnoughFramesError,
    analyze_flow,
)
from m5_flow.services.flow_maths import (
    coherence,
    direction_deg,
    grid_flow,
    opposing_score,
    pixel_cell_index,
)

from conftest import fake_density, fake_report, moving_frames, samples, two_band_frames

SHAPES = [(320, 180), (320, 240), (180, 320)]  # 16:9, 4:3, portrait
INNER = (slice(2, 16), slice(2, 30))           # ignore edge cells, where content enters/leaves


def run(images, boxes=None, **kwargs):
    height, width = images[0].shape
    density, maps = fake_density(width, height, len(images))
    report = fake_report(density, boxes)
    return analyze_flow(samples(images), density, maps, report=report, **kwargs)


@pytest.mark.parametrize("width, height", SHAPES)
@pytest.mark.parametrize("dx, dy, angle", [(3, 0, 0), (0, 3, 90), (-3, 0, 180), (0, -3, 270)])
def test_known_shift_gives_right_sign_size_and_direction(width, height, dx, dy, angle):
    result, maps, cells = run(moving_frames(width, height, 4, dx, dy))
    assert maps.dtype == np.float32 and maps.shape == (3, 2, 18, 32)
    for k in range(3):
        assert cells["dx_px_step"][k][INNER].mean() == pytest.approx(dx, abs=0.35)
        assert cells["dy_px_step"][k][INNER].mean() == pytest.approx(dy, abs=0.35)
        assert maps[k, 0][INNER].mean() == pytest.approx(dx / width, abs=0.35 / width)
        assert maps[k, 1][INNER].mean() == pytest.approx(dy / height, abs=0.35 / height)
        crowd = result["frames"][k]["crowd_only"]
        off = (crowd["dominant_direction_deg"] - angle + 180) % 360 - 180
        assert abs(off) < 6
        assert crowd["direction_coherence"] > 0.95
    np.testing.assert_allclose(cells["dx_px_s"], cells["dx_px_step"] * 5, rtol=1e-5)
    np.testing.assert_allclose(maps[:, 0] * width, cells["dx_px_step"], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("width, height", SHAPES)
def test_static_video_is_still(width, height):
    result, maps, _ = run(moving_frames(width, height, 3, 0, 0))
    assert np.abs(maps).max() < 1e-3
    for frame in result["frames"]:
        crowd = frame["crowd_only"]
        assert crowd["speed_px_step"] < 0.05
        assert crowd["still_fraction"] == 1.0 and crowd["moving_cells"] == 0
        assert crowd["direction_coherence"] is None and crowd["dominant_direction_deg"] is None
        assert all(r["opposing_score"] is None for r in frame["regions"])


@pytest.mark.parametrize("width, height", SHAPES)
def test_opposite_halves_score_high_same_direction_low(width, height):
    # The seam is at half height, in the middle of the middle row of regions (r1c*).
    opposite = run(two_band_frames(width, height, 3, 3, -3))[0]["frames"][1]
    same = run(two_band_frames(width, height, 3, 3, 3))[0]["frames"][1]
    middle = lambda frame: {r["region_id"]: r for r in frame["regions"]}["r1c1"]
    assert middle(opposite)["opposing_score"] > 0.7
    assert middle(same)["opposing_score"] < 0.1
    assert same["crowd_only"]["direction_coherence"] > 0.95
    assert opposite["crowd_only"]["direction_coherence"] < 0.3


def test_crowd_only_ignores_motion_outside_the_density_mask():
    # Lower half moves, upper half is still. The "crowd" is only in the upper half.
    images = two_band_frames(320, 180, 3, 0, 4)
    frame = run(images, boxes=[[0, 0, 320, 70]])[0]["frames"][0]  # rows 0-6 (10 px cells)
    assert frame["crowd_only"]["cells"] == 7 * 32
    assert frame["crowd_only"]["speed_px_step"] < 0.3
    assert frame["whole_frame"]["speed_px_step"] > 1.5
    lower = run(images, boxes=[[0, 110, 320, 180]])[0]["frames"][0]  # rows 11-17
    assert lower["crowd_only"]["speed_px_step"] > 3.0


def test_old_density_mask_is_still_available_and_strictly_above():
    density, maps = fake_density(320, 180, 2)
    maps[:] = FlowConfig().crowd_density_threshold
    old = FlowConfig(crowd_mask_source="density")
    result = analyze_flow(samples(moving_frames(320, 180, 2, 3, 0)), density, maps,
                          flow_config=old)[0]  # needs no M3 report
    assert result["input"]["crowd_mask"] == "density"
    crowd = result["frames"][0]["crowd_only"]
    assert crowd["cells"] == 0 and crowd["speed_px_step"] is None and crowd["still_fraction"] is None
    assert result["summary"]["steps_without_crowd_cells"] == 1
    assert result["summary"]["crowd_only"]["max_speed"] is None


def test_n_frames_give_n_minus_1_flows_keyed_by_the_later_frame():
    result, maps, cells = run(moving_frames(320, 180, 6, 2, 0))
    assert len(result["frames"]) == len(maps) == 5
    assert result["frame_index_list"] == [5, 10, 15, 20, 25] == cells["frame_index"].tolist()
    assert [f["previous_frame_index"] for f in result["frames"]] == [0, 5, 10, 15, 20]
    assert [f["timestamp_s"] for f in result["frames"]] == [0.2, 0.4, 0.6, 0.8, 1.0]
    assert result["frames"][0]["crowd_only"]["speed_change_norm_step"] is None
    assert result["frames"][1]["crowd_only"]["speed_change_norm_step"] is not None


def test_speed_change_when_movement_speeds_up():
    canvas_frames = moving_frames(320, 180, 12, 1, 0)
    images = [canvas_frames[i] for i in (0, 1, 2, 6)]  # steps of 1, 1 and then 4 px
    frames = run(images)[0]["frames"]
    assert abs(frames[1]["crowd_only"]["speed_change_px_step"]) < 0.3
    assert frames[2]["crowd_only"]["speed_change_px_step"] > 1.8


@pytest.mark.parametrize("width, height", [(640, 360), (640, 480), (360, 640), (333, 187)])
def test_grid_average_uses_normalised_cells(width, height):
    """A flow field that equals each pixel's own cell column / row must average back to it."""
    xs, ys = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    flow = np.stack([np.floor(xs / width * 32), np.floor(ys / height * 18)], axis=-1)
    result = grid_flow(flow, pixel_cell_index(width, height, 32, 18), 32, 18)
    np.testing.assert_allclose(result[0], np.tile(np.arange(32), (18, 1)))
    np.testing.assert_allclose(result[1], np.tile(np.arange(18)[:, None], (1, 32)))


def test_frame_smaller_than_grid_is_refused():
    with pytest.raises(ValueError):
        pixel_cell_index(20, 10, 32, 18)


def test_direction_convention_and_coherence():
    assert [direction_deg(*v) for v in [(1, 0), (0, 1), (-1, 0), (0, -1)]] == [0, 90, 180, 270]
    assert coherence(np.array([1.0, 1.0]), np.array([0.0, 0.0])) == 1.0
    assert coherence(np.array([1.0, -1.0]), np.array([0.0, 0.0])) == 0.0
    assert coherence(np.array([0.0]), np.array([0.0])) is None


@pytest.mark.parametrize("dx, dy, expected", [
    ([1, 1, -1, -1], [0, 0, 0, 0], 1.0),          # two equal opposite groups
    ([0, 0, 0, 0], [2, 2, -2, -2], 1.0),          # same, vertical
    ([3, 3, -1, -1], [0, 0, 0, 0], 0.5),          # unequal: 2 * 2 / 8
    ([1, 1, 1, 1], [0, 0, 0, 0], 0.0),            # one direction
    ([1, 1, 0, 0], [0, 0, 1, 1], 0.0),            # right angle is not opposing
    ([1, 1, 1, -1], [0, 0, 0, 0], 0.0),           # a single opposite cell is not a group
])
def test_opposing_score_definition(dx, dy, expected, flow_config):
    assert opposing_score(np.array(dx), np.array(dy), flow_config)[0] == pytest.approx(expected)


def test_opposing_score_needs_enough_moving_cells(flow_config):
    assert opposing_score(np.array([1, -1, 1]), np.zeros(3), flow_config) == (None, [0, 0])


def test_no_abnormal_labels_and_no_physical_units():
    result = run(two_band_frames(320, 180, 3, 3, -3))[0]
    text = str({k: v for k, v in result.items() if k not in ("limitations", "pairing_rule")}).lower()
    for word in ("panic", "abnormal", "stop_and_go", "dangerous", "m/s", "km/h"):
        assert word not in text


def _bad(change):
    density, maps = fake_density(320, 180, 3)
    maps = change(density, maps)
    report = fake_report(fake_density(320, 180, 3)[0])
    return analyze_flow(samples(moving_frames(320, 180, 3, 1, 0)), density,
                        maps if maps is not None else fake_density(320, 180, 3)[1], report=report)


@pytest.mark.parametrize("change, error", [
    (lambda d, m: d["config"].update(grid_width=16), FlowConfigMismatchError),
    (lambda d, m: d["config"].update(sampling_fps=10.0), FlowConfigMismatchError),
    (lambda d, m: m[:2], FlowConfigMismatchError),
    (lambda d, m: m[:, :9], FlowConfigMismatchError),
    (lambda d, m: d["frames"][1].update(frame_index=7), FrameMismatchError),
    (lambda d, m: d["input"]["frame_size"].update(width=640, height=360), FrameMismatchError),
    (lambda d, m: d.pop("config") and None, InvalidDensityError),
])
def test_mismatched_density_is_refused(change, error):
    def wrapped(density, maps):
        out = change(density, maps)
        return out if isinstance(out, np.ndarray) else None
    with pytest.raises(error):
        _bad(wrapped)


@pytest.mark.parametrize("count", [2, 4])
def test_video_with_wrong_number_of_frames_is_refused(count):
    density, maps = fake_density(320, 180, 3)
    report = fake_report(density)
    with pytest.raises(FrameMismatchError):
        analyze_flow(samples(moving_frames(320, 180, count, 1, 0)), density, maps, report=report)


def test_one_frame_is_not_enough():
    density, maps = fake_density(320, 180, 1)
    report = fake_report(density)
    with pytest.raises(NotEnoughFramesError):
        analyze_flow(samples(moving_frames(320, 180, 1, 0, 0)), density, maps, report=report)
