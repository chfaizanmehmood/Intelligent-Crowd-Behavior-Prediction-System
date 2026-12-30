"""M9: turn ConvLSTM class probabilities into Safe / Warning / Dangerous, now and in the future.

Input : probabilities (n_windows, n_horizons, 3) = P(Safe), P(Warning), P(Dangerous) from M8.
Output: a risk score in [0, 1] and a level 0/1/2 per window and horizon.

The thresholds and the smoothing are OPERATIONAL DEFINITIONS, not ground truth, and their default
values are untuned starting points: they must be chosen on validation videos before any claim.
The model decides the probabilities (ConvLSTM stays the core); M9 only sets how they become a level.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LEVEL_NAMES = ("Safe", "Warning", "Dangerous")


@dataclass(frozen=True)
class RiskConfig:
    warning_threshold: float = 0.30   # score >= this -> at least Warning
    danger_threshold: float = 0.60    # score >= this -> Dangerous
    rise_steps: int = 3               # a higher level must last this many steps before it is shown
    fall_steps: int = 5               # a lower level must last this many steps before it is shown

    def __post_init__(self):
        if not 0.0 < self.warning_threshold < self.danger_threshold <= 1.0:
            raise ValueError("need 0 < warning_threshold < danger_threshold <= 1")
        if self.rise_steps < 1 or self.fall_steps < 1:
            raise ValueError("rise_steps and fall_steps must be >= 1")


def risk_score(probabilities: np.ndarray) -> np.ndarray:
    """P(Dangerous) + 0.5 * P(Warning); shape (n_windows, n_horizons)."""
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 3 or p.shape[2] != 3:
        raise ValueError("probabilities must have shape (n_windows, n_horizons, 3)")
    if not np.isfinite(p).all() or (p < -1e-6).any() or not np.allclose(p.sum(axis=2), 1.0, atol=1e-3):
        raise ValueError("probabilities must be finite, non-negative and sum to 1")
    return p[:, :, 2] + 0.5 * p[:, :, 1]


def raw_levels(score: np.ndarray, config: RiskConfig = RiskConfig()) -> np.ndarray:
    """Level of each score with no smoothing."""
    return np.where(score >= config.danger_threshold, 2, np.where(score >= config.warning_threshold, 1, 0))


def stabilise(levels: np.ndarray, config: RiskConfig = RiskConfig()) -> np.ndarray:
    """Remove flicker: the shown level changes only after the new level has held for rise/fall steps.

    levels: 1-D sequence of raw levels. A rise goes to the LOWEST level seen in the waiting steps
    (so a spike that does not hold does nothing); a fall goes to the HIGHEST.
    """
    levels = np.asarray(levels)
    shown = np.zeros_like(levels)
    current = 0
    for i, level in enumerate(levels):
        if level > current:
            need = config.rise_steps
            recent = levels[max(0, i - need + 1): i + 1]
            if len(recent) == need and recent.min() > current:
                current = int(recent.min())
        elif level < current:
            need = config.fall_steps
            recent = levels[max(0, i - need + 1): i + 1]
            if len(recent) == need and recent.max() < current:
                current = int(recent.max())
        shown[i] = current
    return shown


def assess(probabilities: np.ndarray, config: RiskConfig = RiskConfig()) -> dict:
    """Score and stabilised level for every window and horizon (one video, windows in time order)."""
    score = risk_score(probabilities)
    levels = np.stack([stabilise(raw_levels(score[:, j], config), config) for j in range(score.shape[1])], axis=1)
    return {"score": score, "level": levels}
