"""Create a small SYNTHETIC test video (moving circles). It is NOT crowd footage.

Used by the automated tests and to try the pipeline before real datasets are
downloaded. The top-left square's brightness encodes the frame number, which
lets the tests verify that the right frames were kept.

Run (from the backend folder):
    python -m scripts.make_sample_video storage\\sample.avi
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def patch_value(frame_index: int) -> int:
    """Brightness of the marker square for a given frame number."""
    return min(255, 10 + 5 * frame_index)


def make_synthetic_video(
    path: Path,
    n_frames: int = 30,
    fps: float = 10.0,
    size: tuple[int, int] = (320, 240),  # (width, height)
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = size
    fourcc = cv2.VideoWriter_fourcc(*("MJPG" if path.suffix.lower() == ".avi" else "mp4v"))
    writer = cv2.VideoWriter(str(path), fourcc, fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"Could not open a video writer for {path}")
    for i in range(n_frames):
        frame = np.full((height, width, 3), 40, dtype=np.uint8)
        # a few circles drifting to the right, like very simple "people"
        for k in range(5):
            cx = (30 + 50 * k + 4 * i) % width
            cy = 80 + 25 * k
            cv2.circle(frame, (cx, cy), 8, (200, 200, 200), -1)
        # marker square: its brightness encodes the frame number
        frame[0:40, 0:40] = patch_value(i)
        writer.write(frame)
    writer.release()
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create a synthetic test video.")
    parser.add_argument("out", type=Path, help="output path, e.g. storage/sample.avi")
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--fps", type=float, default=10.0)
    args = parser.parse_args()
    out = make_synthetic_video(args.out, args.frames, args.fps)
    print(f"Created synthetic video: {out}")
