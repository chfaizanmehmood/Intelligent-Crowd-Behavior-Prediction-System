"""Runs on the REAL video's saved M4 and M5 results. Skipped if they are not on this machine.

Checks that the run completes and the bookkeeping is right. It deliberately does NOT assert
which events fire, because there are no labels to say what is correct.
"""
import json

import pytest

from app.config import Settings
from app.services.video_storage import find_video
from m4_density.api import density_dir
from m5_flow.api import flow_dir
from m6_abnormal.services.analysis import INDICATORS, run_behaviour

VIDEO_ID = "7c8017c46d0743888e9cd732a6701518"
FOLDER = Settings().storage_dir / "videos" / VIDEO_ID

pytestmark = pytest.mark.skipif(not (FOLDER / "flow" / "flow.json").is_file(),
                                reason="real video's M5 result not on this machine")


def test_real_video_has_one_row_per_flow_step(tmp_path):
    video = find_video(VIDEO_ID, Settings())
    result = run_behaviour(density_dir(video), flow_dir(video), tmp_path, video_id=VIDEO_ID)
    flow = json.loads((flow_dir(video) / "flow.json").read_text(encoding="utf-8"))
    assert len(result["frames"]) == flow["summary"]["flow_steps"] == 68
    assert [r["frame_index"] for r in result["frames"]] == flow["frame_index_list"]
    for event in result["events"]:
        assert event["indicator"] in INDICATORS
        assert event["start_frame_index"] <= event["end_frame_index"]
        assert {event["start_frame_index"], event["end_frame_index"]} <= set(flow["frame_index_list"])
