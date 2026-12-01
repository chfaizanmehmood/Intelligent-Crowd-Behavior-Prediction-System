import os

import pytest

from app.services.video_validation import (
    UnsupportedFormatError,
    VideoUnreadableError,
    check_extension,
    read_video_info,
)

ALLOWED = (".mp4", ".avi", ".mov", ".mkv")


def test_extension_check_is_case_insensitive():
    assert check_extension("Crowd.MP4", ALLOWED) == ".mp4"


@pytest.mark.parametrize("name", ["notes.txt", "photo.jpg", "noextension", ""])
def test_unsupported_extension_is_rejected(name):
    with pytest.raises(UnsupportedFormatError):
        check_extension(name, ALLOWED)


def test_read_video_info_reports_correct_properties(sample_video):
    info = read_video_info(sample_video)
    assert info.fps == pytest.approx(10.0)
    assert info.frame_count == 30
    assert (info.width, info.height) == (320, 240)
    assert info.duration_s == pytest.approx(3.0)


def test_corrupted_file_is_unreadable(tmp_path):
    fake = tmp_path / "fake.avi"
    fake.write_bytes(os.urandom(2048))  # random bytes, not a video
    with pytest.raises(VideoUnreadableError):
        read_video_info(fake)


def test_missing_file_is_unreadable(tmp_path):
    with pytest.raises(VideoUnreadableError):
        read_video_info(tmp_path / "does_not_exist.avi")
