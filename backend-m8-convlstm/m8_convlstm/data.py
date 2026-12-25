"""Load M7 arrays + labels and cut them into windows.

A window is WINDOW consecutive steps (8 steps = 1.6 s at 5 fps). For a window ending at step e:
    now      = level at step e
    +H steps = level at step e + H      (the future; only exists if e + H is inside the video)
The model sees ONLY steps up to e. Nothing after e is ever an input.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from m8_convlstm.labels import IGNORE, step_levels

WINDOW = 8
FPS = 5.0
HORIZONS = (0, 5, 15, 25)  # steps ahead: now, 1 s, 3 s, 5 s
HORIZON_NAMES = ("now", "+1 s", "+3 s", "+5 s")


@dataclass
class VideoData:
    number: int
    video_id: str
    x: np.ndarray            # (T, 3, H, W) float32: density, flow-x, flow-y (unscaled)
    y: np.ndarray            # (T,) level per step, -1 = ignored
    frame_index: list[int]


def load_video(number: int, video_id: str, storage_root: Path, behaviour: np.ndarray,
               scheme: str = "three_level") -> VideoData:
    folder = storage_root / "videos" / video_id / "features"
    manifest = json.loads((folder / "features_manifest.json").read_text(encoding="utf-8"))
    x = np.load(folder / "features.npy")
    frame_index = manifest["steps"]["frame_index"]
    return VideoData(number, video_id, x, step_levels(behaviour, frame_index, scheme), frame_index)


def window_targets(y: np.ndarray, window: int = WINDOW, horizons=HORIZONS) -> tuple[np.ndarray, np.ndarray]:
    """For every window end e (window-1 .. T-1): its end step and the targets at each horizon.

    targets[i, j] = y[e + horizons[j]], or -1 when that step does not exist or is ignored.
    """
    steps = len(y)
    ends = np.arange(window - 1, steps)
    targets = np.full((len(ends), len(horizons)), IGNORE, dtype=np.int64)
    for j, h in enumerate(horizons):
        ahead = ends + h
        ok = ahead < steps
        targets[ok, j] = y[ahead[ok]]
    return ends, targets


class WindowSet:
    """All windows of a list of videos. Windows are cut on demand, not stored."""

    def __init__(self, videos: list[VideoData], window: int = WINDOW, horizons=HORIZONS):
        self.videos, self.window, self.horizons = videos, window, horizons
        owners, ends, targets = [], [], []
        for k, video in enumerate(videos):
            e, t = window_targets(video.y, window, horizons)
            owners.append(np.full(len(e), k))
            ends.append(e)
            targets.append(t)
        self.owner = np.concatenate(owners)
        self.end = np.concatenate(ends)
        self.target = np.concatenate(targets)

    def __len__(self) -> int:
        return len(self.end)

    def inputs(self, indices: np.ndarray) -> np.ndarray:
        """(B, window, 3, H, W) windows for the given window numbers."""
        batch = [self.videos[self.owner[i]].x[self.end[i] - self.window + 1: self.end[i] + 1] for i in indices]
        return np.stack(batch)


def channel_statistics(videos: list[VideoData]) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and std over the TRAINING videos only (to avoid leaking test information)."""
    data = np.concatenate([v.x for v in videos])  # (steps, 3, H, W)
    mean = data.mean(axis=(0, 2, 3))
    std = data.std(axis=(0, 2, 3))
    return mean.astype(np.float32), np.maximum(std, 1e-8).astype(np.float32)


def standardise(batch: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((batch - mean[None, None, :, None, None]) / std[None, None, :, None, None]).astype(np.float32)
