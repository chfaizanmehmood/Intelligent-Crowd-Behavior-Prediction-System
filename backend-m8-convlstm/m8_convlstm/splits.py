"""Cross-validation folds made of WHOLE videos (a video is never in both train and test).

Videos are grouped by what they show, then dealt out round-robin so every fold has some of each kind.
All MED videos were filmed in what looks like one courtyard, so even this split cannot show how the
model behaves in a new place.
"""
from __future__ import annotations

GROUPS = {
    "panic": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    "fight": [12, 13, 14, 15, 16, 17, 31],
    "congestion": [18, 19, 20, 25, 26],
    "neutral_only": [21, 22, 23, 24],
    "obstacle": [27, 28, 29, 30],
}


def make_folds(n_folds: int = 5) -> list[list[int]]:
    """Return n_folds lists of video numbers (the TEST videos of each fold)."""
    if n_folds < 2:
        raise ValueError("need at least 2 folds")
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    position = 0
    for videos in GROUPS.values():
        for video in videos:
            folds[position % n_folds].append(video)
            position += 1
    return [sorted(f) for f in folds]
