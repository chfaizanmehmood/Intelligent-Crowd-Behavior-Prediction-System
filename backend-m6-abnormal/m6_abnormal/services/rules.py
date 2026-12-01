"""The rules. Each takes PLAIN LISTS (one value per flow step) so it can be tested by hand.

A value of None means "could not be measured". Every rule returns one `Trace` per source:
    score      0..1 per step. 0.5 = exactly at the threshold, 1 = twice as far as needed.
               With several requirements, the WEAKEST one sets the score.
    met        True where ALL requirements hold at that step
    evaluable  False where there is not enough data (score is then 0 and means "unknown")
    evidence   the numbers used at that step
Minimum durations are applied afterwards by `build_events`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import median

import numpy as np

_TINY = 1e-12


@dataclass
class Trace:
    score: list = field(default_factory=list)
    met: list = field(default_factory=list)
    evaluable: list = field(default_factory=list)
    evidence: list = field(default_factory=list)

    def add(self, score=0.0, met=False, evaluable=True, evidence=None):
        self.score.append(float(score))
        self.met.append(bool(met))
        self.evaluable.append(bool(evaluable))
        self.evidence.append(evidence or {})

    def unknown(self):
        self.add(evaluable=False)


def seconds_to_steps(seconds: float, fps: float) -> int:
    """Whole flow steps covering `seconds` (at least 1)."""
    return max(1, math.ceil(seconds * fps - 1e-9))


def score_at_least(value: float, threshold: float) -> float:
    """0 at zero, 0.5 at the threshold, 1 at twice the threshold or more."""
    return min(1.0, max(0.0, value / (2 * threshold)))


def score_at_most(value: float, limit: float) -> float:
    """For "lower is worse": 1 at zero, 0.5 at the limit, 0 at twice the limit or more."""
    if limit <= _TINY:
        return 1.0 if value <= _TINY else 0.0
    return min(1.0, max(0.0, 1 - value / (2 * limit)))


def rolling_baseline(values: list, window: int, min_history: int) -> list:
    """Median of the PREVIOUS `window` values (never the current or later ones)."""
    out = []
    for i in range(len(values)):
        history = [v for v in values[max(0, i - window):i] if v is not None]
        out.append(median(history) if len(history) >= min_history else None)
    return out


def density_buildup(counts: list, smoothed: list, baseline_window: int, min_history: int,
                    rel_rise: float, min_people: float) -> Trace:
    """Smoothed count well above the median of the recent raw counts."""
    trace = Trace()
    for now, base in zip(smoothed, rolling_baseline(counts, baseline_window, min_history)):
        if base is None:
            trace.unknown()
            continue
        required = max(rel_rise * base, min_people)
        rise = now - base
        trace.add(score_at_least(rise, required), rise >= required, evidence={
            "smoothed_count": round(now, 3), "baseline_count": round(base, 3),
            "rise": round(rise, 3), "required_rise": round(required, 3)})
    return trace


def _speed_jump(speed: float, base: float, ratio: float, min_jump: float) -> tuple[float, bool]:
    """Is `speed` both `ratio` times `base` and at least `min_jump` above it?"""
    jump = speed - base
    if base <= _TINY:  # from a standstill the ratio is unlimited; only the jump can be judged
        return score_at_least(jump, min_jump), jump >= min_jump
    score = min(score_at_least(speed / base - 1, ratio - 1), score_at_least(jump, min_jump))
    return score, speed >= ratio * base and jump >= min_jump


def sudden_acceleration(speeds: list, window: int, ratio: float, min_jump: float) -> Trace:
    """Crowd speed jumps compared with the median of the previous `window` steps."""
    trace = Trace()
    for speed, base in zip(speeds, rolling_baseline(speeds, window, window)):
        if speed is None or base is None:
            trace.unknown()
            continue
        score, met = _speed_jump(speed, base, ratio, min_jump)
        trace.add(score, met, evidence={"speed_per_s": round(speed, 6),
                                        "previous_median_per_s": round(base, 6),
                                        "jump_per_s": round(speed - base, 6)})
    return trace


def count_transitions(values: list, still_level: float, move_level: float) -> int:
    """Switches between "moving" and "nearly still". Values in between keep the last state."""
    state, switches = None, 0
    for value in values:
        new = "still" if value <= still_level else "moving" if value >= move_level else state
        if state is not None and new != state:
            switches += 1
        state = new
    return switches


def stop_and_go(speeds: list, window: int, min_amplitude: float, still_ratio: float,
                still_floor: float, move_ratio: float, min_transitions: int) -> Trace:
    """Repeated moving <-> nearly-still alternation inside the window ending at each step."""
    trace = Trace()
    for i in range(len(speeds)):
        chunk = speeds[max(0, i - window + 1): i + 1]
        if len(chunk) < window or any(v is None for v in chunk):
            trace.unknown()
            continue
        peak, trough = max(chunk), min(chunk)
        amplitude = peak - trough
        still_level, move_level = max(still_floor, still_ratio * peak), move_ratio * peak
        switches = 0
        if amplitude >= min_amplitude and still_level < move_level:
            switches = count_transitions(chunk, still_level, move_level)
        score = 0.0 if switches == 0 else min(score_at_least(switches, min_transitions),
                                               score_at_least(amplitude, min_amplitude))
        trace.add(score, switches >= min_transitions, evidence={
            "transitions": switches, "amplitude_per_s": round(amplitude, 6),
            "window_peak_per_s": round(peak, 6), "window_min_per_s": round(trough, 6),
            "window_steps": window})
    return trace


def opposing_flow(scores: list, moving_cells: list, crowd_cells: list, group_cells: list,
                  group_speeds: list, counts: list, smoothed: list, baseline_window: int,
                  min_history: int, threshold: float, min_cells: int, min_group_share: float,
                  min_group_speed: float, density_ratio: float, min_people: float) -> Trace:
    """One region, rule version 2.

    score / evaluable: unchanged from v1 (how clear the two-way motion is). It stays a
    continuous feature for M7, so a score of 0.5 or more does NOT by itself mean "met".
    met (what makes events) needs ALL of:
      (a) opposing score >= threshold with enough moving cells,
      (b) BOTH groups hold >= min_group_share of the region's crowd cells AND move at
          >= min_group_speed,
      (c) the region is dense: smoothed count >= density_ratio x its rolling baseline and
          >= min_people. Without enough history this is unknown, so no event.
    """
    trace = Trace()
    baseline = rolling_baseline(counts, baseline_window, min_history)
    for score, moving, crowd, sizes, speeds, now, base in zip(
            scores, moving_cells, crowd_cells, group_cells, group_speeds, smoothed, baseline):
        if score is None:
            trace.unknown()
            continue
        strong_score = score >= threshold and moving >= min_cells
        shares = [size / crowd if crowd else 0.0 for size in sizes]
        both_groups = (min(shares) >= min_group_share
                       and all(v is not None and v >= min_group_speed for v in speeds))
        dense = base is not None and now >= density_ratio * base and now >= min_people
        trace.add(min(score_at_least(score, threshold), score_at_least(moving, min_cells)),
                  strong_score and both_groups and dense,
                  evidence={
                      "opposing_score": round(score, 4), "moving_crowd_cells": moving,
                      "group_shares_of_crowd_cells": [round(v, 3) for v in shares],
                      "group_speeds_per_s": [None if v is None else round(v, 6) for v in speeds],
                      "smoothed_count": round(now, 3),
                      "baseline_count": None if base is None else round(base, 3),
                      "passes_score": strong_score, "passes_both_groups": both_groups,
                      "passes_density": dense})
    return trace


def panic_like(speeds: list, acceleration: Trace, region_speeds: dict, region_moving: dict,
               baseline_window: int, min_history: int, accel_memory: int, ratio: float,
               min_jump: float, min_regions: int, region_min_cells: int) -> Trace:
    """ALL of: (1) crowd speed high versus baseline, (2) a recent sudden acceleration,
    (3) several regions sped up at the same time. This is "panic-LIKE" motion only."""
    base = rolling_baseline(speeds, baseline_window, min_history)
    region_base = {r: rolling_baseline(v, baseline_window, min_history)
                   for r, v in region_speeds.items()}
    trace = Trace()
    for i, speed in enumerate(speeds):
        if speed is None or base[i] is None:
            trace.unknown()
            continue
        fast_score, fast = _speed_jump(speed, base[i], ratio, min_jump)
        first = max(0, i - accel_memory + 1)
        recent = any(acceleration.met[first:i + 1])
        recent_score = max(acceleration.score[first:i + 1])
        spread = [r for r in region_speeds
                  if region_speeds[r][i] is not None and region_base[r][i] is not None
                  and region_moving[r][i] >= region_min_cells
                  and _speed_jump(region_speeds[r][i], region_base[r][i], ratio, min_jump)[1]]
        score = min(fast_score, recent_score, score_at_least(len(spread), min_regions))
        trace.add(score, fast and recent and len(spread) >= min_regions, evidence={
            "speed_per_s": round(speed, 6), "baseline_per_s": round(base[i], 6),
            "high_speed": fast, "recent_sudden_acceleration": recent,
            "regions_sped_up": spread})
    return trace


def side_inflow(dx: np.ndarray, dy: np.ndarray, moving: np.ndarray, region: dict,
                ring: int, min_cells: int) -> tuple[float | None, dict]:
    """Does motion just OUTSIDE a region point INTO it from at least two sides?

    dx, dy: one step's pixel flow per cell (18, 32). moving: moving crowd cells.
    For each side, the speed-weighted mean of the inward part of the unit direction
    (+1 straight in, -1 straight out). The returned value is the SECOND highest side, so it
    is high only if two sides flow in. One stream passing through gives one + and one -.
    Returns (None, sides) when fewer than two sides have enough moving cells.
    This works in image pixels and knows nothing about walls or exits.
    """
    (c0, c1), (r0, r1) = region["grid_columns"], region["grid_rows"]
    strips = {  # side: (rows, columns, flow component pointing inward)
        "left": (slice(r0, r1), slice(max(0, c0 - ring), c0), dx),
        "right": (slice(r0, r1), slice(c1, c1 + ring), -dx),
        "top": (slice(max(0, r0 - ring), r0), slice(c0, c1), dy),
        "bottom": (slice(r1, r1 + ring), slice(c0, c1), -dy),
    }
    sides = {}
    for name, (rows, cols, inward) in strips.items():
        use = moving[rows, cols]
        speed = np.hypot(dx[rows, cols][use], dy[rows, cols][use])
        if use.sum() >= min_cells and speed.sum() > _TINY:
            # speed-weighted mean of (inward / speed) = sum(inward) / sum(speed)
            sides[name] = float(inward[rows, cols][use].sum() / speed.sum())
    if len(sides) < 2:
        return None, sides
    return sorted(sides.values(), reverse=True)[1], sides


def congestion(counts: list, density_ratios: list, speeds: list, speed_baseline: list,
               inflows: list, min_people: float, density_ratio: float, slow_ratio: float,
               inflow_threshold: float) -> Trace:
    """One region: dense AND slow AND motion converging into it ("bottleneck-like")."""
    trace = Trace()
    for count, relative, speed, base, inflow in zip(counts, density_ratios, speeds,
                                                    speed_baseline, inflows):
        if speed is None or base is None or relative is None or inflow is None:
            trace.unknown()
            continue
        limit = slow_ratio * base
        score = min(score_at_least(count, min_people), score_at_least(relative, density_ratio),
                    score_at_most(speed, limit), score_at_least(inflow, inflow_threshold))
        met = (count >= min_people and relative >= density_ratio and speed <= limit
               and inflow >= inflow_threshold)
        trace.add(score, met, evidence={
            "people": count, "density_vs_frame": round(relative, 3),
            "region_speed_per_s": round(speed, 6), "slow_limit_per_s": round(limit, 6),
            "second_side_inflow": round(inflow, 4)})
    return trace


def runs_at_least(flags: list, min_length: int) -> list[tuple[int, int]]:
    """(start, end) positions, end included, of True runs lasting at least `min_length`."""
    runs, start = [], None
    for i, flag in enumerate(list(flags) + [False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if i - start >= min_length:
                runs.append((start, i - 1))
            start = None
    return runs


def build_events(indicator: str, traces: dict, min_length: int, frame_indices: list,
                 times: list) -> tuple[list, list, list, list]:
    """Combine the sources ("frame" or region ids) of one indicator.

    The minimum duration is applied to EACH source first, so short blips in different
    regions are never glued into one long event. Qualified runs that overlap or touch are
    then merged. Returns (score per step, active per step, evaluable per step, events).
    """
    steps = len(frame_indices)
    score = [max((t.score[i] for t in traces.values()), default=0.0) for i in range(steps)]
    evaluable = [any(t.evaluable[i] for t in traces.values()) for i in range(steps)]
    qualified = sorted((start, end, source) for source, t in traces.items()
                       for start, end in runs_at_least(t.met, min_length))
    merged: list = []
    for start, end, source in qualified:
        if merged and start <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], end)
            merged[-1][2].append((start, end, source))
        else:
            merged.append([start, end, [(start, end, source)]])

    active, events = [False] * steps, []
    for start, end, parts in merged:
        active[start:end + 1] = [True] * (end - start + 1)
        peak_score, peak_step, peak_source = max(
            (traces[source].score[i], -i, source)
            for a, b, source in parts for i in range(a, b + 1))
        peak_step = -peak_step  # ties: the earliest step
        sources = sorted({source for _, _, source in parts})
        regions = set(s for s in sources if s != "frame")
        for a, b, source in parts:  # panic-like lists its spreading regions in the evidence
            for i in range(a, b + 1):
                regions.update(traces[source].evidence[i].get("regions_sped_up", []))
        events.append({
            "indicator": indicator,
            "start_frame_index": frame_indices[start], "end_frame_index": frame_indices[end],
            "start_time_s": times[start], "end_time_s": times[end],
            "steps": end - start + 1,
            "peak_score": round(peak_score, 4),
            "peak_frame_index": frame_indices[peak_step],
            "includes_whole_frame": "frame" in sources,
            "regions": sorted(regions),
            "evidence_at_peak": {"source": peak_source, **traces[peak_source].evidence[peak_step]},
        })
    return score, active, evaluable, events
