"""Windows are only INDEX RANGES over the saved arrays; no window is copied to disk."""
from __future__ import annotations

import numpy as np


def window_bounds(steps: int, length: int, stride: int) -> list[tuple[int, int]]:
    """(start_step, end_step) of every full window, end INCLUDED.

    Count = floor((steps - length) / stride) + 1, or 0 when steps < length.
    """
    return [(start, start + length - 1) for start in range(0, steps - length + 1, stride)]


def get_window(array: np.ndarray, manifest: dict, i: int) -> np.ndarray:
    """Window `i` of any per-step array (features, scalars or scalars_mask).

    Returns array[start:end + 1], so features give shape (T_in, C, H, W). With a
    memory-mapped array (np.load(..., mmap_mode="r")) nothing else is read into memory.
    """
    windows = manifest["windows"]["list"]
    if len(array) != manifest["steps"]["count"]:
        raise ValueError("this array does not have one row per step of the manifest")
    if not 0 <= i < len(windows):
        raise IndexError(f"window {i} does not exist; the video has {len(windows)} windows")
    return array[windows[i]["start_step"]: windows[i]["end_step"] + 1]
