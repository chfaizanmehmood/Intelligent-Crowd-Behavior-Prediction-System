"""Runs on the REAL stored video and its M4 result. Skipped if they are not on this machine.

Checks bookkeeping (steps, keys, shapes). It does not measure flow accuracy.
"""
import json

import numpy as np
import pytest

from app.config import Settings
from app.services.video_storage import find_video
from m4_density.api import density_dir
from m5_flow.services.analysis import run_flow

VIDEO_ID = "7c8017c46d0743888e9cd732a6701518"
FOLDER = Settings().storage_dir / "videos" / VIDEO_ID

pytestmark = pytest.mark.skipif(not (FOLDER / "density" / "density.json").is_file(),
                                reason="real video or its M4 result not on this machine")


def test_real_video_has_68_flow_steps(tmp_path):
    video = find_video(VIDEO_ID, Settings())
    result = run_flow(video, density_dir(video), tmp_path / "flow", video_id=VIDEO_ID)
    density = json.loads((density_dir(video) / "density.json").read_text(encoding="utf-8"))
    assert result["summary"]["flow_steps"] == 68 == len(result["frames"])
    assert result["frame_index_list"] == [f["frame_index"] for f in density["frames"]][1:]
    maps = np.load(tmp_path / "flow" / "flow_maps.npy")
    assert maps.shape == (68, 2, 18, 32) and maps.dtype == np.float32 and np.isfinite(maps).all()
