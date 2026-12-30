"""Read the MED frame labels and turn them into the project's three levels.

MED labels each source frame with one behaviour:
    0 nothing, 1 panic, 2 fight, 3 congestion, 4 obstacle / abnormal object, 5 neutral.

Our levels (a project decision, NOT something the dataset says):
    Safe      (0)  neutral
    Warning   (1)  congestion, obstacle / abnormal object
    Dangerous (2)  panic, fight
Frames labelled 0 ("nothing") get -1 and are ignored in training and testing.
"""
from __future__ import annotations

import re

import numpy as np

SAFE, WARNING, DANGEROUS, IGNORE = 0, 1, 2, -1
LEVEL_NAMES = {SAFE: "Safe", WARNING: "Warning", DANGEROUS: "Dangerous"}
BEHAVIOUR_NAMES = {0: "nothing", 1: "panic", 2: "fight", 3: "congestion", 4: "obstacle", 5: "neutral"}
BEHAVIOUR_TO_LEVEL = {5: SAFE, 3: WARNING, 4: WARNING, 1: DANGEROUS, 2: DANGEROUS}

# Two ways to turn MED behaviours into levels. A behaviour that is not listed is ignored (-1).
#   three_level: the project's Safe / Warning / Dangerous idea (the first experiment).
#   panic_only : Dangerous = panic only; neutral, congestion and obstacle = Safe; fights are ignored.
#                Used because a feature check showed that only panic differs visibly from neutral.
SCHEMES = {
    "three_level": BEHAVIOUR_TO_LEVEL,
    "panic_only": {5: SAFE, 3: SAFE, 4: SAFE, 1: DANGEROUS},
}


def parse_label_file(text: str) -> dict[int, np.ndarray]:
    """Parse dataset_frames_abnormal_labeling.m into {video number: behaviour code per frame}.

    The file is MATLAB code such as  video01(1,1:829)=5;  (frames are numbered from 1) and
    video01(1,1601:end)=0;  Later lines overwrite earlier ones, exactly as in MATLAB.
    """
    videos: dict[int, np.ndarray] = {}
    for raw in text.splitlines():
        line = raw.split("%")[0].strip()
        header = re.match(r"video(\d+)\s*=\s*zeros\(1,\s*(\d+)\)", line)
        if header:
            videos[int(header[1])] = np.zeros(int(header[2]), dtype=np.int64)
            continue
        assign = re.match(r"video(\d+)\(1,\s*(\d+):(end|\d+)\)\s*=\s*(\d+)", line)
        if assign:
            array = videos[int(assign[1])]
            first = int(assign[2])
            last = len(array) if assign[3] == "end" else int(assign[3])
            if not (1 <= first <= last <= len(array)):
                raise ValueError(f"label range {first}:{last} is outside video {assign[1]}")
            array[first - 1:last] = int(assign[4])
    return videos


def behaviour_to_level(behaviour: np.ndarray, scheme: str = "three_level") -> np.ndarray:
    """Map behaviour codes to levels (-1 for codes that are ignored)."""
    table = np.full(6, IGNORE, dtype=np.int64)
    for code, level in SCHEMES[scheme].items():
        table[code] = level
    return table[behaviour]


def step_levels(behaviour: np.ndarray, frame_index: list[int], scheme: str = "three_level") -> np.ndarray:
    """One level per M7 step: the label of that step's source frame.

    The label files are 0-2 frames longer than the decoded videos, so an index past the end uses
    the last label.
    """
    levels = behaviour_to_level(behaviour, scheme)
    positions = np.minimum(np.asarray(frame_index), len(levels) - 1)
    return levels[positions]
