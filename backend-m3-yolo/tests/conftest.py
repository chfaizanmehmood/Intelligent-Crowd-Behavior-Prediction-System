import sys
import types

import numpy as np
import pytest

from m3_yolo.detector import Detection
from scripts.make_sample_video import make_synthetic_video  # M1/M2 synthetic video helper


@pytest.fixture
def sample_video(tmp_path):
    """30 frames, 10 fps, 320x240 synthetic .avi (moving circles, not crowd footage)."""
    return make_synthetic_video(tmp_path / "sample.avi", n_frames=30, fps=10.0, size=(320, 240))


class FakeDetector:
    """Replaces YOLO in pipeline/API tests: two fixed boxes per frame."""

    def __init__(self):
        self.seen_shapes = []

    def describe(self):
        return {"model": "fake"}

    def detect(self, image):
        self.seen_shapes.append(image.shape)
        return [Detection(10, 20, 40, 90, 0.91), Detection(60, 20, 90, 90, 0.55)]


@pytest.fixture
def fake_detector():
    return FakeDetector()


class _Arr:
    """Mimics a torch tensor just enough: .cpu().numpy()."""

    def __init__(self, values):
        self._a = np.asarray(values, dtype=float)

    def cpu(self):
        return self

    def numpy(self):
        return self._a


@pytest.fixture
def mock_ultralytics(monkeypatch):
    """Installs a fake `ultralytics` module. Records constructor and predict() calls.

    The fake model returns a person (0.9), a car (class 2) and a low-confidence
    person (0.1) so filtering can be checked. No weights are ever downloaded.
    """
    calls = {"init": [], "predict": []}

    class FakeYOLO:
        def __init__(self, weights):
            calls["init"].append(weights)

        def predict(self, **kwargs):
            calls["predict"].append(kwargs)
            boxes = types.SimpleNamespace(
                xyxy=_Arr([[5, 5, 50, 100], [10, 10, 60, 60], [0, 0, 20, 20]]),
                conf=_Arr([0.9, 0.95, 0.1]),
                cls=_Arr([0, 2, 0]),
            )
            return [types.SimpleNamespace(boxes=boxes)]

    module = types.ModuleType("ultralytics")
    module.YOLO = FakeYOLO
    monkeypatch.setitem(sys.modules, "ultralytics", module)
    return calls
