"""Frame extraction and preprocessing (Phase 1 PB-03 / PB-04, Phase 2 Video Processing Module).

A video is a long stream of frames (e.g. 25-30 per second). The later stages
(YOLO, density, optical flow) do not need every frame, so we:
  1. sample frames at a target rate (e.g. 5 frames per second),
  2. resize them so the longest side is at most `max_side` pixels.

iter_frames() hands frames out one by one (low memory) for the pipeline.
save_frames() writes them to disk as JPEG plus a manifest.json (for checking/evidence).

Normalising pixel values to 0-1 is NOT done here; each model stage does that
itself because the models expect different input formats.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from app.services.video_validation import VideoUnreadableError


@dataclass(frozen=True)
class FrameSample:
    index: int          # frame number in the ORIGINAL video (0-based)
    time_s: float       # position in the video in seconds
    image: np.ndarray   # BGR image, uint8, shape (height, width, 3)


@dataclass(frozen=True)
class ExtractionResult:
    out_dir: Path
    source_fps: float
    step: int            # keep every `step`-th source frame
    effective_fps: float
    frame_count: int
    manifest_path: Path


def resize_keep_aspect(image: np.ndarray, max_side: int | None) -> np.ndarray:
    """Shrink so the longest side is `max_side`. Never enlarges. None = no resize."""
    if max_side is None:
        return image
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return image
    scale = max_side / longest
    new_size = (max(1, round(w * scale)), max(1, round(h * scale)))  # cv2 wants (w, h)
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)


def _check_args(target_fps: float, max_side: int | None) -> None:
    if target_fps <= 0:
        raise ValueError("target_fps must be greater than 0")
    if max_side is not None and max_side <= 0:
        raise ValueError("max_side must be greater than 0 (or None)")


def iter_frames(
    video_path: Path,
    target_fps: float = 5.0,
    max_side: int | None = 640,
) -> Iterator[FrameSample]:
    """Yield sampled, resized frames from a video, one at a time."""
    _check_args(target_fps, max_side)

    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise VideoUnreadableError("OpenCV could not open the video.")
        src_fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not src_fps > 0:
            raise VideoUnreadableError("The video does not report a valid frame rate.")

        step = max(1, round(src_fps / target_fps))
        index = 0
        while True:
            # grab() moves to the next frame without converting it (fast);
            # retrieve() converts only the frames we keep.
            if not cap.grab():
                break
            if index % step == 0:
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    break
                yield FrameSample(index, index / src_fps, resize_keep_aspect(frame, max_side))
            index += 1
    finally:
        cap.release()


def save_frames(
    video_path: Path,
    out_dir: Path,
    target_fps: float = 5.0,
    max_side: int | None = 640,
    jpeg_quality: int = 90,
) -> ExtractionResult:
    """Write sampled frames as JPEGs and a manifest.json describing them."""
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    src_fps = float(cap.get(cv2.CAP_PROP_FPS)) if cap.isOpened() else 0.0
    cap.release()
    if not src_fps > 0:
        raise VideoUnreadableError("Cannot read the video or its frame rate.")
    step = max(1, round(src_fps / target_fps))

    entries = []
    for sample in iter_frames(video_path, target_fps, max_side):
        name = f"frame_{sample.index:06d}.jpg"
        cv2.imwrite(str(out_dir / name), sample.image, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        entries.append({"file": name, "index": sample.index, "time_s": round(sample.time_s, 4)})

    manifest = {
        "source_video": str(video_path),
        "source_fps": src_fps,
        "step": step,
        "effective_fps": src_fps / step,
        "max_side": max_side,
        "frame_count": len(entries),
        "frames": entries,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return ExtractionResult(out_dir, src_fps, step, src_fps / step, len(entries), manifest_path)
