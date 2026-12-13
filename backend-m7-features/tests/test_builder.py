"""M7 arrays checked on SYNTHETIC inputs (see conftest.py)."""
import json

import numpy as np
import pytest

from m4_density.shared_config import FeatureConfig
from m7_features.scripts.build_dataset_index import build_index
from m7_features.services.builder import (
    ConfigMismatchError,
    FrameMismatchError,
    InvalidInputError,
    StaleInputError,
    build_features,
    channel_statistics,
)
from m7_features.services.windows import get_window, window_bounds

from conftest import make_inputs


def column(manifest, scalars, mask, name):
    i = manifest["scalar_columns"].index(name)
    return scalars[:, i], mask[:, i]


@pytest.mark.parametrize("n", [2, 9, 12])
def test_shapes_are_n_minus_1(n):
    features, scalars, mask, manifest = build_features(**make_inputs(n))
    assert features.shape == (n - 1, 3, 18, 32) and features.dtype == np.float32
    columns = len(manifest["scalar_columns"])
    assert scalars.shape == mask.shape == (n - 1, columns)
    assert scalars.dtype == np.float32 and mask.dtype == bool
    assert manifest["shapes"]["features"] == list(features.shape)
    assert len(set(manifest["scalar_columns"])) == columns == 50


def test_alignment_step_k_holds_frame_k_plus_1(inputs):
    features, scalars, mask, manifest = build_features(**inputs)
    sampled = [f["frame_index"] for f in inputs["density"]["frames"]]
    for k in range(len(features)):
        later = sampled[k + 1]
        assert np.all(features[k, 0] == later), "density must be the LATER frame's map"
        np.testing.assert_allclose(features[k, 1], later / 1000, rtol=1e-6)
        np.testing.assert_allclose(features[k, 2], -later / 1000, rtol=1e-6)
        assert manifest["steps"]["frame_index"][k] == later
        assert manifest["steps"]["time_s"][k] == inputs["density"]["frames"][k + 1]["timestamp_s"]
    # The scalar rows are aligned the same way: M4 row k+1, M5 flow k.
    np.testing.assert_array_equal(column(manifest, scalars, mask, "m4_person_count")[0],
                                  [10 + k + 1 for k in range(len(features))])
    np.testing.assert_allclose(column(manifest, scalars, mask, "m5_crowd_speed_mean")[0],
                               [0.01 * (k + 1) for k in range(len(features))], rtol=1e-6)


def test_null_becomes_nan_and_mask_false_never_zero(inputs):
    inputs["flow"]["frames"][3]["crowd_only"]["direction_coherence"] = None
    inputs["flow"]["frames"][4]["regions"][8]["opposing_score"] = None
    inputs["density"]["frames"][6]["centre_of_mass"] = None  # step 5
    features, scalars, mask, manifest = build_features(**inputs)
    for name, step in [("m5_crowd_coherence", 3), ("m5_r2c2_opposing_score", 4),
                       ("m4_centre_x_norm", 5), ("m4_centre_y_norm", 5), ("m5_crowd_speed_change", 0)]:
        values, present = column(manifest, scalars, mask, name)
        assert np.isnan(values[step]) and not present[step], name
        assert present.sum() == len(values) - 1
        assert manifest["missing_per_column"][name] == 1
    assert np.array_equal(np.isnan(scalars), ~mask)  # the two always agree


def test_a_real_zero_stays_zero_and_present(inputs):
    inputs["flow"]["frames"][2]["crowd_only"]["still_fraction"] = 0.0
    _, scalars, mask, manifest = build_features(**inputs)
    values, present = column(manifest, scalars, mask, "m5_crowd_still_fraction")
    assert values[2] == 0.0 and present[2]


def test_m6_score_that_was_not_evaluable_is_missing_not_zero(inputs):
    row = inputs["behaviour"]["frames"][1]
    row["stop_and_go_score"], row["stop_and_go_evaluable"] = 0.0, 0
    inputs["behaviour"]["frames"][2]["stop_and_go_score"] = 0.0  # evaluable: a real zero
    _, scalars, mask, manifest = build_features(**inputs)
    score, present = column(manifest, scalars, mask, "m6_stop_and_go_score")
    assert np.isnan(score[1]) and not present[1]
    assert score[2] == 0.0 and present[2]
    flag, flag_present = column(manifest, scalars, mask, "m6_stop_and_go_evaluable")
    assert flag[1] == 0.0 and flag[2] == 1.0 and flag_present.all()


def test_values_are_not_scaled_and_statistics_are_right():
    stack = np.zeros((2, 3, 2, 2), dtype=np.float32)
    stack[0, 0] = [[0, 1], [2, 3]]
    stack[1, 0] = [[4, 5], [6, 7]]
    stack[:, 1] = -0.5
    stats = {s["channel"]: s for s in channel_statistics(stack)}
    assert (stats["density"]["min"], stats["density"]["max"], stats["density"]["mean"]) == (0, 7, 3.5)
    assert stats["density"]["std"] == pytest.approx(np.sqrt(5.25))
    assert stats["flow_x_norm"] == {"channel": "flow_x_norm", "min": -0.5, "max": -0.5,
                                    "mean": -0.5, "std": 0.0}
    inputs = make_inputs()
    features, _, _, manifest = build_features(**inputs)
    assert manifest["scaled"] is False
    assert features[:, 0].max() == inputs["density_maps"].max()


@pytest.mark.parametrize("steps, length, stride, count", [
    (68, 8, 1, 61), (8, 8, 1, 1), (7, 8, 1, 0), (0, 8, 1, 0), (20, 8, 4, 4), (21, 8, 5, 3),
])
def test_window_count_formula(steps, length, stride, count):
    bounds = window_bounds(steps, length, stride)
    assert len(bounds) == count == max(0, (steps - length) // stride + 1 if steps >= length else 0)
    assert all(end - start + 1 == length and end < steps for start, end in bounds)


def test_get_window_returns_the_right_slice(inputs):
    features, scalars, _, manifest = build_features(**inputs, feature_config=FeatureConfig(4, 2))
    assert manifest["windows"]["count"] == 4  # 11 steps
    window = get_window(features, manifest, 2)
    np.testing.assert_array_equal(window, features[4:8])
    assert get_window(scalars, manifest, 2).shape == (4, 50)
    entry = manifest["windows"]["list"][2]
    assert (entry["start_step"], entry["end_step"], entry["start_frame_index"],
            entry["end_frame_index"]) == (4, 7, 25, 40)
    for bad in (-1, 4):
        with pytest.raises(IndexError):
            get_window(features, manifest, bad)
    with pytest.raises(ValueError):
        get_window(features[:5], manifest, 0)


def test_short_video_gives_zero_windows_not_an_error():
    features, _, _, manifest = build_features(**make_inputs(5))
    assert len(features) == 4 and manifest["windows"]["count"] == 0
    assert manifest["windows"]["list"] == [] and "0 windows" in manifest["windows"]["message"]


def _extra_frame_in_m6(i):
    i["behaviour"]["frames"].pop()


@pytest.mark.parametrize("change, error", [
    (lambda i: i["flow"].update(frame_index_list=i["flow"]["frame_index_list"][:-1]), FrameMismatchError),
    (lambda i: i["flow"]["frames"][0].update(previous_frame_index=5), FrameMismatchError),
    (lambda i: i["flow"].update(frame_index_list=[f - 5 for f in i["flow"]["frame_index_list"]]),
     FrameMismatchError),
    (_extra_frame_in_m6, FrameMismatchError),
    (lambda i: i["behaviour"]["frames"][2].update(timestamp_s=99.0), FrameMismatchError),
    (lambda i: i["flow"]["config"].update(grid_width=16), ConfigMismatchError),
    (lambda i: i.update(flow_maps=i["flow_maps"][:-1]), ConfigMismatchError),
    (lambda i: i["flow"]["input"].update(frame_size={"width": 640, "height": 480}), ConfigMismatchError),
    (lambda i: i["behaviour"]["input"].update(effective_fps=4.8), ConfigMismatchError),
    (lambda i: i["behaviour"].update(video_id="b" * 32), InvalidInputError),
    (lambda i: i["flow"].pop("frames") and None, InvalidInputError),
    (lambda i: i["flow_maps"].__setitem__((0, 0, 0, 0), np.nan), InvalidInputError),
    (lambda i: i["density_maps"].__setitem__((1, 0, 0), 999.0), StaleInputError),
    (lambda i: i["behaviour"]["input"].update(flow_created_at="older"), StaleInputError),
])
def test_input_mismatch_raises(inputs, change, error):
    change(inputs)
    with pytest.raises(error):
        build_features(**inputs)


def _write_manifest(tmp_path, name, video_id, **kwargs):
    manifest = build_features(**make_inputs(video_id=video_id), **kwargs)[3]
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def test_dataset_index_labels_synthetic_entries_and_checks_compatibility(tmp_path):
    one = _write_manifest(tmp_path, "one", "a" * 32)
    two = _write_manifest(tmp_path, "two", "synthetic-second-video")
    index = build_index([(one, False), (two, True)])
    assert [v["synthetic"] for v in index["videos"]] == [False, True]
    assert index["totals"] == {"real_videos": 1, "synthetic_videos": 1,
                               "real_windows": 4, "synthetic_windows": 4}
    other = _write_manifest(tmp_path, "other", "c" * 32, feature_config=FeatureConfig(4, 1))
    with pytest.raises(ValueError, match="window settings"):
        build_index([(one, False), (other, False)])
    with pytest.raises(ValueError, match="twice"):
        build_index([(one, False), (one, False)])
    with pytest.raises(ValueError, match="not found"):
        build_index([(tmp_path / "none.json", False)])
    with pytest.raises(ValueError):
        build_index([])
