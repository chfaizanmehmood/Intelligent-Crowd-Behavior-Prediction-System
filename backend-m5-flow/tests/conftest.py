"""Everything made here is SYNTHETIC: a random texture shifted by a known number of pixels."""
from dataclasses import asdict

import cv2
import numpy as np
import pytest

from app.services.frame_extraction import FrameSample
from m4_density.shared_config import AnalysisConfig, FlowConfig

MARGIN = 80


def texture(width, height, seed=0):
    """SYNTHETIC smooth random texture, larger than the frame so it can slide."""
    noise = np.random.default_rng(seed).integers(0, 256, (height + 2 * MARGIN, width + 2 * MARGIN))
    smooth = cv2.GaussianBlur(noise.astype(np.float32), (0, 0), 2.0)
    return cv2.normalize(smooth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def window(canvas, width, height, shift_x, shift_y):
    """The picture after its content has moved right by shift_x and down by shift_y pixels."""
    y, x = MARGIN - shift_y, MARGIN - shift_x
    return canvas[y:y + height, x:x + width]


def moving_frames(width, height, n, dx, dy, seed=0):
    canvas = texture(width, height, seed)
    return [window(canvas, width, height, k * dx, k * dy) for k in range(n)]


def two_band_frames(width, height, n, top_dx, bottom_dx):
    """SYNTHETIC: the upper half slides by top_dx per step, the lower half by bottom_dx."""
    top, bottom = texture(width, height, 1), texture(width, height, 2)
    half = height // 2
    return [np.vstack([window(top, width, height, k * top_dx, 0)[:half],
                       window(bottom, width, height, k * bottom_dx, 0)[half:]]) for k in range(n)]


def samples(images):
    """Wrap gray images as M2 FrameSamples: every 5th frame of a 25 fps source."""
    return [FrameSample(i * 5, i * 0.2, cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
            for i, img in enumerate(images)]


def fake_density(width, height, n, mask=None, video_id="a" * 32):
    """SYNTHETIC M4 output. `mask` (18, 32) marks the crowd cells; default: every cell."""
    config = AnalysisConfig()
    mask = np.ones((18, 32), dtype=bool) if mask is None else mask
    maps = np.repeat(mask[None].astype(np.float32), n, axis=0)
    density = {
        "video_id": video_id, "created_at": "synthetic", "config": asdict(config),
        "input": {"sampling": {"effective_fps": 5.0},
                  "frame_size": {"width": width, "height": height}},
        "frames": [{"frame_index": i * 5, "timestamp_s": round(i * 0.2, 4), "person_count": 1}
                   for i in range(n)],
    }
    return density, maps


@pytest.fixture
def flow_config():
    return FlowConfig()
