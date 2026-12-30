"""M10: turn the shown risk levels (M9) into alert events.

Three kinds of event, all about the crowd as a group (no individuals):
  current   - the level NOW rose to Warning or Dangerous
  predicted - the level now is lower, but a future horizon (e.g. +3 s) already shows Dangerous
  cleared   - the level returned to Safe
A cooldown stops the same kind of alert repeating; a higher level always gets through.
The rules are operational definitions, not ground truth.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

LEVEL_NAMES = ("Safe", "Warning", "Dangerous")


@dataclass(frozen=True)
class AlertConfig:
    cooldown_s: float = 10.0          # same kind of alert is not repeated within this time (unless worse)
    min_predicted_level: int = 2      # predicted alerts only for this level or higher

    def __post_init__(self):
        if self.cooldown_s < 0 or self.min_predicted_level not in (1, 2):
            raise ValueError("cooldown_s must be >= 0 and min_predicted_level 1 or 2")


@dataclass
class Alert:
    time_s: float
    kind: str                 # current | predicted | cleared
    level: int
    horizon_s: float          # 0 for current / cleared
    message: str


def generate_alerts(times_s, levels, horizons_s, config: AlertConfig = AlertConfig()) -> list[dict]:
    """levels: (n, n_horizons) shown levels from M9; horizons_s[0] must be 0 (the level now)."""
    levels = np.asarray(levels)
    times = np.asarray(times_s, dtype=float)
    if levels.ndim != 2 or len(levels) != len(times) or levels.shape[1] != len(horizons_s) or horizons_s[0] != 0:
        raise ValueError("levels must be (n, n_horizons), match times, and horizons_s must start at 0")
    if len(times) > 1 and (np.diff(times) < 0).any():
        raise ValueError("times must not go backwards")
    out: list[Alert] = []
    last: dict[str, tuple[float, int]] = {}
    previous_now = 0
    predicted_open = False

    def emit(kind: str, t: float, level: int, horizon: float, text: str) -> None:
        if kind != "cleared" and kind in last:
            when, old = last[kind]
            if t - when < config.cooldown_s and level <= old:
                return
        last[kind] = (t, level)
        out.append(Alert(float(t), kind, int(level), float(horizon), text))

    for i, t in enumerate(times):
        now = int(levels[i, 0])
        if now > previous_now:
            emit("current", t, now, 0.0, f"Crowd level is now {LEVEL_NAMES[now]}.")
        elif now == 0 and previous_now > 0:
            out.append(Alert(float(t), "cleared", 0, 0.0, "Crowd level returned to Safe."))
        future = [(h, int(levels[i, j])) for j, h in enumerate(horizons_s) if j > 0 and levels[i, j] >= config.min_predicted_level]
        if future and now < min(l for _, l in future) and not predicted_open:
            h, level = min(future, key=lambda x: x[0])
            emit("predicted", t, level, h, f"Crowd level expected to reach {LEVEL_NAMES[level]} within {h:g} s.")
            predicted_open = True
        elif not future or now >= max(l for _, l in future):
            predicted_open = False
        previous_now = now
    return [asdict(a) for a in out]
