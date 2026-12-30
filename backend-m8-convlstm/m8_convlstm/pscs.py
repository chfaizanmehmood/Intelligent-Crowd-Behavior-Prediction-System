"""PSCS-I labels (simulated indoor videos, fixed camera) -> Safe / Dangerous per M7 step.

The annotation file gives, per video, segments such as ["Abnormal", 7893, 8583] with 1-based,
inclusive frame numbers. PSCS-I has only Normal and Abnormal, so there is NO Warning level here:
Normal = Safe (0), Abnormal = Dangerous (2). Frames that no segment covers are ignored (-1).
"""
from __future__ import annotations

import numpy as np

from m8_convlstm.labels import DANGEROUS, IGNORE, SAFE

CLASS_TO_LEVEL = {"Normal": SAFE, "Abnormal": DANGEROUS}


def pscs_frame_levels(entry: dict) -> np.ndarray:
    """One level per source frame (0-based array index = frame number - 1)."""
    segments = entry["classes"]
    total = max(end for _, _, end in segments)
    levels = np.full(total, IGNORE, dtype=np.int64)
    for name, start, end in segments:
        if name not in CLASS_TO_LEVEL:
            raise ValueError(f"unknown class {name!r}")
        if start < 1 or end < start:
            raise ValueError(f"bad segment {name} {start}-{end}")
        if (levels[start - 1:end] != IGNORE).any():
            raise ValueError(f"segment {name} {start}-{end} overlaps an earlier one")
        levels[start - 1:end] = CLASS_TO_LEVEL[name]
    return levels


def pscs_step_levels(entry: dict, frame_index: list[int]) -> np.ndarray:
    """Level of each M7 step = level of its source frame (frame_index is 0-based)."""
    levels = pscs_frame_levels(entry)
    return levels[np.minimum(np.asarray(frame_index), len(levels) - 1)]
