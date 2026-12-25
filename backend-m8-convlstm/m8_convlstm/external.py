"""Labels for the UMN unusual-crowd-activity video.

The UMN video shows 11 short events one after another. While the crowd runs away, the video itself
prints red alarm text in its top-left corner. We find those frames by looking for strongly red pixels
there, and use "red text visible" as the Dangerous label. Everything else is Safe. These labels are
derived from that overlay, not from a separate annotation file.
"""
from __future__ import annotations

import cv2
import numpy as np

from m8_convlstm.labels import DANGEROUS, SAFE


def overlay_runs(video_path: str, min_pixels: int = 30, min_length: int = 15) -> tuple[list[tuple[int, int]], int]:
    """(runs of frames with red alarm text as (first, last) pairs, number of frames)."""
    capture = cv2.VideoCapture(str(video_path))
    flags = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        flags.append(is_red_text(frame, min_pixels))
    capture.release()
    return runs_from_flags(flags, min_length), len(flags)


def is_red_text(frame: np.ndarray, min_pixels: int = 30) -> bool:
    """True when the top 60 rows contain at least `min_pixels` strongly red pixels."""
    top = frame[:60].astype(int)
    red = (top[:, :, 2] > 180) & (top[:, :, 1] < 90) & (top[:, :, 0] < 90)
    return int(red.sum()) >= min_pixels


def runs_from_flags(flags: list[bool], min_length: int = 15) -> list[tuple[int, int]]:
    """Runs of consecutive True values that last at least `min_length` frames (end included)."""
    runs, start = [], None
    for i, flag in enumerate(list(flags) + [False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if i - start >= min_length:
                runs.append((start, i - 1))
            start = None
    return runs


def levels_from_runs(runs: list[tuple[int, int]], frame_index: list[int]) -> np.ndarray:
    """Safe (0) or Dangerous (2) for each M7 step, from the abnormal frame runs."""
    levels = np.full(len(frame_index), SAFE, dtype=np.int64)
    for first, last in runs:
        for k, f in enumerate(frame_index):
            if first <= f <= last:
                levels[k] = DANGEROUS
    return levels
