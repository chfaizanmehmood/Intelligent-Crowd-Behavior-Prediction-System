"""Scores: accuracy per class, and early-warning measures (how early, how many false alarms)."""
from __future__ import annotations

import numpy as np

CLASSES = (0, 1, 2)


def confusion(true: np.ndarray, pred: np.ndarray, n_classes: int = 3) -> np.ndarray:
    """matrix[true, predicted] over entries whose true label is not -1."""
    keep = true >= 0
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(matrix, (true[keep], pred[keep]), 1)
    return matrix


def scores(matrix: np.ndarray) -> dict:
    """Per-class precision / recall / F1 and macro-F1 (classes with no true examples are skipped)."""
    out = {"per_class": {}, "n": int(matrix.sum())}
    f1s = []
    for c in range(len(matrix)):
        support = matrix[c].sum()
        tp = matrix[c, c]
        recall = tp / support if support else None
        predicted = matrix[:, c].sum()
        precision = tp / predicted if predicted else None
        f1 = (2 * precision * recall / (precision + recall)
              if precision and recall else (0.0 if support else None))
        out["per_class"][c] = {"support": int(support), "precision": precision, "recall": recall, "f1": f1}
        if f1 is not None:
            f1s.append(f1)
    out["macro_f1"] = float(np.mean(f1s)) if f1s else None
    out["accuracy"] = float(np.trace(matrix) / matrix.sum()) if matrix.sum() else None
    return out


def onsets(y: np.ndarray, level: int, quiet_steps: int = 15) -> list[int]:
    """Steps where the true level first reaches >= `level` after at least `quiet_steps` valid steps below it."""
    found, below = [], 0
    for s, value in enumerate(y):
        if value < 0:
            below = 0  # unknown stretch: do not count it as quiet
        elif value < level:
            below += 1
        else:
            if below >= quiet_steps:
                found.append(s)
            below = 0
    return found


def early_warning(y: np.ndarray, ends: np.ndarray, alarm: np.ndarray, horizon: int, level: int,
                  fps: float = 5.0, lookback: int = 50, quiet_steps: int = 15) -> dict:
    """How early the model warned about each onset, and how many alarms had no event behind them.

    y        true level per step of one video
    ends     step at which each window ends (the model sees only steps <= end)
    alarm    True where the model predicted level >= `level` for step end + horizon
    An onset is "caught" if there was an alarm at some window end within `lookback` steps before it;
    the lead time is measured from the EARLIEST such alarm (so it can include flickering alarms).
    An alarm is "false" if the true level is below `level` for every step from its end up to
    `lookback` steps later. False alarm episodes are runs of consecutive false alarm windows.
    """
    ends = np.asarray(ends)
    alarm = np.asarray(alarm, dtype=bool)
    leads, missed, delays = [], 0, []
    for s in onsets(y, level, quiet_steps):
        after = (ends >= s) & (ends <= s + lookback) & alarm  # first alarm raised once the event has begun
        delays.append(float((ends[after].min() - s) / fps) if after.any() else None)
        window = (ends >= s - lookback) & (ends < s) & alarm
        if window.any():
            leads.append((s - ends[window].min()) / fps)
        else:
            missed += 1
    false_flags = np.zeros(len(ends), dtype=bool)
    for i, e in enumerate(ends):
        if alarm[i]:
            upcoming = y[e: e + lookback + 1]
            false_flags[i] = bool(np.all((upcoming < level) & (upcoming >= 0)) and len(upcoming) > 0)
    episodes = int(np.sum(false_flags & ~np.concatenate([[False], false_flags[:-1]])))
    return {"onsets": len(leads) + missed, "caught": len(leads), "missed": missed, "lead_times_s": leads, "delays_after_onset_s": delays,
            "false_alarm_episodes": episodes, "minutes": len(ends) / fps / 60}
