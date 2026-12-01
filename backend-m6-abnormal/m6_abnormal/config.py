"""Every M6 threshold and window, in ONE place.

Windows are in SECONDS and converted to flow steps with the video's effective fps.
Speeds are normalised crowd speed PER SECOND (fraction of the frame per second).
These values are design choices. They were NOT fitted to labelled abnormal footage.
Grid, regions, sampling and flow settings come from M4/M5's shared config via their outputs.
"""
from __future__ import annotations

from dataclasses import dataclass, fields


@dataclass(frozen=True)
class BehaviourConfig:
    # -- baseline ("what was normal just before") --
    baseline_window_s: float = 3.0      # baseline = median of the previous this-many seconds
    baseline_min_history_s: float = 2.0  # no judgement until this much history exists
    # -- density_buildup --
    buildup_total_rel_rise: float = 0.25  # total count must be 25 % above its baseline ...
    buildup_total_min_people: float = 5.0  # ... and at least 5 people above it
    buildup_region_rel_rise: float = 0.50  # one region: 50 % above its baseline ...
    buildup_region_min_people: float = 3.0  # ... and at least 3 people above it
    buildup_min_duration_s: float = 1.0   # must last this long to become an event
    # -- opposing_flow, version 2 (an EVENT needs ALL of a, b, c and the duration) --
    # v1 had only (a) and the duration. On one ordinary two-way walking clip it was active in
    # 53 of 68 steps, so it could not tell normal two-way traffic from a risky counter-flow.
    # (a) the two opposite groups carry a large part of the region's motion
    opposing_score_threshold: float = 0.5  # M5 opposing score: half-way to two equal opposite groups
    opposing_min_moving_cells: int = 6    # too few moving cells is not a flow
    # (b) BOTH streams are real: a few cells or a drift on one side is not a counter-flow
    opposing_min_group_share: float = 0.25  # each group holds a quarter of the region's crowd cells
    opposing_min_group_speed: float = 0.02  # each group's mean speed: twice M5's "almost still"
    # (c) counter-flow matters when it is CROWDED, compared with this region's own recent past
    opposing_density_ratio: float = 1.5   # smoothed region count 1.5 x its rolling baseline
    opposing_min_people: float = 5.0      # and at least 5 people (1 -> 2 is not "crowded")
    # (d) shorter blips are ignored
    opposing_min_duration_s: float = 1.0
    # -- sudden_acceleration --
    accel_window_s: float = 1.0           # compare with the median of the previous second
    accel_ratio: float = 1.5              # speed must be 1.5 x that median ...
    accel_min_jump: float = 0.02          # ... and higher by 2 % of the frame per second
    accel_min_duration_s: float = 0.4     # 2 steps at 5 fps, so one noisy step cannot fire
    # -- stop_and_go --
    stopgo_window_s: float = 4.0          # look for alternation inside this window
    stopgo_min_amplitude: float = 0.02    # window max - min speed must be at least this
    stopgo_still_ratio: float = 0.35      # "nearly still" = at or below 35 % of the window's peak
    stopgo_still_floor: float = 0.01      # ... or at or below this absolute speed
    stopgo_move_ratio: float = 0.70       # "moving" = at or above 70 % of the window's peak
    stopgo_min_transitions: int = 3       # moving/still switches (go-stop-go-stop = 3)
    # -- panic_like_movement (ALL three parts must hold) --
    panic_speed_ratio: float = 1.5        # crowd speed 1.5 x its 3 s baseline
    panic_min_jump: float = 0.02          # ... and higher by this much (also used per region)
    panic_accel_memory_s: float = 1.0     # a sudden_acceleration happened within this time
    panic_min_regions: int = 3            # at least this many regions sped up together
    panic_region_min_moving_cells: int = 2  # a region counts only with this many moving cells
    panic_min_duration_s: float = 0.4
    # -- congestion_bottleneck_like (per region; ALL parts must hold) --
    congestion_min_people: float = 5.0    # at least this many detected people in the region
    congestion_density_ratio: float = 1.5  # region image density 1.5 x the whole frame's
    congestion_slow_ratio: float = 0.5    # region speed at most half the crowd speed baseline
    congestion_inflow_threshold: float = 0.5  # mean inward component (cos) of a side's motion
    congestion_ring_cells: int = 2        # how far outside the region inflow is measured
    congestion_min_side_cells: int = 2    # moving crowd cells needed to judge a side
    congestion_min_duration_s: float = 2.0

    def __post_init__(self) -> None:
        for item in fields(self):
            if not getattr(self, item.name) > 0:
                raise ValueError(f"{item.name} must be greater than 0")
        if self.accel_ratio <= 1 or self.panic_speed_ratio <= 1:
            raise ValueError("speed ratios must be above 1")
        if not self.stopgo_still_ratio < self.stopgo_move_ratio <= 1:
            raise ValueError("need still ratio < move ratio <= 1")
        if self.baseline_min_history_s > self.baseline_window_s:
            raise ValueError("baseline_min_history_s cannot exceed baseline_window_s")
