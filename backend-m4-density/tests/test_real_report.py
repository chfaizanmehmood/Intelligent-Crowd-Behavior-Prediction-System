"""Uses the REAL M3 report for one stored video. Skipped if that file is not on this machine.

This checks that M4 agrees with M3's own numbers. It does not measure detection accuracy.
"""
import json

import numpy as np
import pytest

from app.config import BACKEND_ROOT
from m4_density.services.analysis import analyze_report

VIDEO_ID = "7c8017c46d0743888e9cd732a6701518"
REPORT = BACKEND_ROOT / "storage" / "videos" / VIDEO_ID / "detection" / "report.json"

pytestmark = pytest.mark.skipif(not REPORT.is_file(), reason="real M3 report not on this machine")


def test_real_report_matches_m3_summary():
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    result, maps = analyze_report(report, video_id=VIDEO_ID)

    assert len(result["frames"]) == 69
    assert maps.shape == (69, 18, 32)
    assert result["summary"]["total_detections"] == 2107 == report["summary"]["total_detections"]
    assert result["summary"]["max_person_count"] == report["summary"]["max_person_count"]
    assert result["summary"]["mean_person_count"] == report["summary"]["mean_person_count"]
    assert result["summary"]["peak_frame_index"] == report["summary"]["max_person_count_frame_index"]
    counts = np.array([f["person_count"] for f in result["frames"]])
    np.testing.assert_allclose(maps.sum(axis=(1, 2), dtype=np.float64), counts, atol=1e-4)
    for frame in result["frames"]:
        assert sum(r["count"] for r in frame["regions"]) == frame["person_count"]
