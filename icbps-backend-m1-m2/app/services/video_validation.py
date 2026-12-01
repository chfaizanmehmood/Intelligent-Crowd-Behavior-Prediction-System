"""Video validation: is this file a video we can really process?

Two checks:
1. The file extension is on the allowed list (cheap, done first).
2. OpenCV can open the file, decode a frame and report fps / size / length
   (this catches corrupted files and non-video files renamed to .mp4).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2


class VideoValidationError(Exception):
    """Base class. `code` is a short machine-readable reason for the API."""

    code = "invalid_video"


class UnsupportedFormatError(VideoValidationError):
    code = "unsupported_format"


class EmptyFileError(VideoValidationError):
    code = "empty_file"


class FileTooLargeError(VideoValidationError):
    code = "file_too_large"


class VideoUnreadableError(VideoValidationError):
    code = "video_unreadable"


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    frame_count: int
    width: int
    height: int
    duration_s: float


def check_extension(filename: str, allowed: tuple[str, ...]) -> str:
    """Return the lower-case extension (e.g. '.mp4') or raise UnsupportedFormatError."""
    ext = Path(filename or "").suffix.lower()
    if ext not in allowed:
        raise UnsupportedFormatError(
            f"Unsupported file type '{ext or 'none'}'. Allowed: {', '.join(allowed)}"
        )
    return ext


def read_video_info(path: Path) -> VideoInfo:
    """Open the video with OpenCV and read its basic properties.

    Raises VideoUnreadableError if the file cannot be opened or decoded.
    """
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise VideoUnreadableError("OpenCV could not open the file as a video.")

        ok, first_frame = cap.read()
        if not ok or first_frame is None:
            raise VideoUnreadableError("The video opened but no frame could be decoded.")

        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            raise VideoUnreadableError("The video does not report a valid frame rate.")

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count <= 0:
            # Some containers do not store a frame count: count by reading (fast grab).
            frame_count = 1
            while cap.grab():
                frame_count += 1

        height, width = first_frame.shape[:2]
        return VideoInfo(
            fps=fps,
            frame_count=frame_count,
            width=int(width),
            height=int(height),
            duration_s=frame_count / fps,
        )
    finally:
        cap.release()
