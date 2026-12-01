import json

import numpy as np
import pytest

from app.services.frame_extraction import iter_frames, resize_keep_aspect, save_frames
from app.services.video_validation import VideoUnreadableError
from scripts.make_sample_video import patch_value


def test_sampling_5fps_from_10fps_keeps_every_second_frame(sample_video):
    frames = list(iter_frames(sample_video, target_fps=5.0, max_side=None))
    assert len(frames) == 15
    assert [f.index for f in frames] == list(range(0, 30, 2))
    assert frames[1].time_s == pytest.approx(0.2)


def test_target_fps_above_source_keeps_all_frames(sample_video):
    frames = list(iter_frames(sample_video, target_fps=60.0, max_side=None))
    assert len(frames) == 30


def test_kept_frames_are_the_right_source_frames(sample_video):
    # The marker square's brightness encodes the source frame number (see make_sample_video).
    for f in iter_frames(sample_video, target_fps=5.0, max_side=None):
        measured = int(f.image[10:30, 10:30].mean())
        assert abs(measured - patch_value(f.index)) <= 8  # AVI/MJPG is slightly lossy


def test_resize_keeps_aspect_ratio(sample_video):
    first = next(iter_frames(sample_video, target_fps=5.0, max_side=160))
    assert first.image.shape == (120, 160, 3)  # 320x240 -> 160x120


def test_resize_never_enlarges():
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    assert resize_keep_aspect(img, 640).shape == (100, 200, 3)
    assert resize_keep_aspect(img, None).shape == (100, 200, 3)


@pytest.mark.parametrize("fps,side", [(0, 640), (-1, 640), (5, 0)])
def test_invalid_arguments_raise(sample_video, fps, side):
    with pytest.raises(ValueError):
        list(iter_frames(sample_video, target_fps=fps, max_side=side))


def test_save_frames_writes_jpegs_and_matching_manifest(sample_video, tmp_path):
    out = tmp_path / "frames"
    result = save_frames(sample_video, out, target_fps=5.0, max_side=160)
    jpgs = sorted(out.glob("*.jpg"))
    assert result.frame_count == len(jpgs) == 15
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["frame_count"] == 15
    assert manifest["step"] == 2
    assert manifest["frames"][0]["file"] == "frame_000000.jpg"


def test_unreadable_video_raises(tmp_path):
    fake = tmp_path / "fake.avi"
    fake.write_bytes(b"not a video")
    with pytest.raises(VideoUnreadableError):
        list(iter_frames(fake))
