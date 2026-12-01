import pytest

from scripts.make_sample_video import make_synthetic_video


@pytest.fixture
def sample_video(tmp_path):
    """A 30-frame, 10 fps, 320x240 synthetic .avi video."""
    return make_synthetic_video(tmp_path / "sample.avi", n_frames=30, fps=10.0, size=(320, 240))
