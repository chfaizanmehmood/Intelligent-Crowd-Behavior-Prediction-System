"""Test helpers. Every box made here is SYNTHETIC (typed by hand, not detected)."""
import pytest

from m4_density.shared_config import AnalysisConfig


def box(feet_x, feet_y, w=10, h=30):
    """SYNTHETIC detection whose feet point (bottom-centre) is (feet_x, feet_y)."""
    return {"bbox": [feet_x - w / 2, feet_y - h, feet_x + w / 2, feet_y], "confidence": 0.9}


def make_report(frames_boxes, video_id="a" * 32):
    """SYNTHETIC report in M3's format: 640x360, 25 fps source, every 5th frame."""
    return {
        "video_id": video_id,
        "created_at": "synthetic",
        "detector": {"model": "synthetic"},
        "sampling": {"source_fps": 25.0, "step": 5, "effective_fps": 5.0, "max_side": 640},
        "source_size": {"width": 1280, "height": 720},
        "frame_size": {"width": 640, "height": 360},
        "frames": [{"frame_index": i * 5, "timestamp_s": round(i * 0.2, 4),
                    "person_count": len(boxes), "detections": list(boxes)}
                   for i, boxes in enumerate(frames_boxes)],
    }


@pytest.fixture
def config():
    return AnalysisConfig()
