"""Builds from the REAL video's saved M4/M5/M6 results. Skipped if they are not here."""
import numpy as np
import pytest

from app.config import Settings
from app.services.video_storage import find_video
from m4_density.api import density_dir
from m5_flow.api import flow_dir
from m6_abnormal.api import behaviour_dir
from m7_features.services.builder import run_build

VIDEO_ID = "7c8017c46d0743888e9cd732a6701518"
FOLDER = Settings().storage_dir / "videos" / VIDEO_ID

pytestmark = pytest.mark.skipif(not (FOLDER / "behaviour" / "behaviour.json").is_file(),
                                reason="real video's results not on this machine")


def test_real_stack_and_manifest_are_consistent(tmp_path):
    video = find_video(VIDEO_ID, Settings())
    manifest = run_build(density_dir(video), flow_dir(video), behaviour_dir(video), tmp_path,
                         video_id=VIDEO_ID)
    features = np.load(tmp_path / "features.npy")
    scalars, mask = np.load(tmp_path / "scalars.npy"), np.load(tmp_path / "scalars_mask.npy")
    density = np.load(density_dir(video) / "density_maps.npy")
    flow = np.load(flow_dir(video) / "flow_maps.npy")
    assert features.shape == (68, 3, 18, 32)
    np.testing.assert_array_equal(features[:, 0], density[1:])
    np.testing.assert_array_equal(features[:, 1:], flow)
    assert manifest["shapes"]["scalars"] == list(scalars.shape) == [68, 50]
    assert np.array_equal(np.isnan(scalars), ~mask)
    assert manifest["steps"]["count"] == len(manifest["steps"]["frame_index"]) == 68
    assert manifest["windows"]["count"] == 61
