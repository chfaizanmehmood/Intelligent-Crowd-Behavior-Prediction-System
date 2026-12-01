"""THE one place for grid size, region split and sampling rate (M4, later M5 and M7).

M5 and M7 must import AnalysisConfig from here instead of typing these numbers again.
Sampling fps and max_side are read from M3's DetectionSettings, because M3 is what
actually samples the frames. So each value is written down only once.
"""
from __future__ import annotations

from dataclasses import dataclass

from m3_yolo.config import DetectionSettings

_M3 = DetectionSettings()


@dataclass(frozen=True)
class AnalysisConfig:
    # Fixed grid (columns x rows), the SAME for every video whatever its shape, because
    # the model needs one input shape. On a 640x360 frame each cell is 20x20 px; on other
    # shapes the cells are rectangles.
    grid_width: int = 32
    grid_height: int = 18
    # Region split of that grid (3 x 3).
    region_columns: int = 3
    region_rows: int = 3
    # Frame sampling (defined by M3, repeated nowhere else).
    sampling_fps: float = _M3.target_fps
    max_side: int | None = _M3.max_side
    # Width of the Gaussian placed at each person's feet, in grid cells.
    gaussian_sigma_cells: float = 1.0
    # Trailing moving average of the person count, in sampled frames (5 = 1 s at 5 fps).
    smoothing_window: int = 5

    def __post_init__(self) -> None:
        if self.grid_width < 1 or self.grid_height < 1:
            raise ValueError("grid size must be at least 1x1")
        if not (1 <= self.region_columns <= self.grid_width
                and 1 <= self.region_rows <= self.grid_height):
            raise ValueError("region split must be between 1 and the grid size")
        if not self.sampling_fps > 0:
            raise ValueError("sampling_fps must be greater than 0")
        if not self.gaussian_sigma_cells > 0:
            raise ValueError("gaussian_sigma_cells must be greater than 0")
        if self.smoothing_window < 1:
            raise ValueError("smoothing_window must be at least 1")


@dataclass(frozen=True)
class FlowConfig:
    """M5 settings. Grid, regions and sampling come from AnalysisConfig above."""

    # OpenCV Farneback dense optical flow (common defaults, not tuned on our footage):
    pyr_scale: float = 0.5   # each pyramid level is half the size of the one below
    levels: int = 3          # pyramid levels; more levels can follow larger movements
    winsize: int = 15        # averaging window in px; bigger = smoother, less detail
    iterations: int = 3      # refinement passes at each pyramid level
    poly_n: int = 5          # pixel neighbourhood used to fit each local polynomial
    poly_sigma: float = 1.2  # Gaussian smoothing for that fit (1.2 suits poly_n 5)
    flags: int = 0           # no optional OpenCV flags
    # Which cells count as "crowd":
    #   "boxes"   (default) cells covered by a detected person's WHOLE box (M3 report)
    #   "density" the old way: M4 density (placed at the feet) above the threshold below
    crowd_mask_source: str = "boxes"
    # "boxes": a cell counts when one box covers MORE than this fraction of the cell.
    crowd_box_min_cell_fraction: float = 0.2
    # "density" only: crowd cell when M4's density is above this (people per cell).
    crowd_density_threshold: float = 0.05
    # Slower than this (fraction of the frame per SECOND) counts as "almost still".
    still_speed_norm_per_s: float = 0.01
    # Opposing flow: half-width of each direction group, in degrees.
    opposing_cone_deg: float = 45.0
    # Each of the two opposite groups needs at least this many cells.
    opposing_min_group_cells: int = 2
    # A region needs at least this many moving crowd cells to get an opposing score.
    opposing_min_moving_cells: int = 4

    def __post_init__(self) -> None:
        if self.crowd_mask_source not in ("boxes", "density"):
            raise ValueError('crowd_mask_source must be "boxes" or "density"')
        if not 0 <= self.crowd_box_min_cell_fraction < 1:
            raise ValueError("crowd_box_min_cell_fraction must be in [0, 1)")
        if not 0 < self.pyr_scale < 1 or self.levels < 1 or self.winsize < 3 or self.iterations < 1:
            raise ValueError("invalid Farneback pyramid or window settings")
        if self.crowd_density_threshold < 0 or self.still_speed_norm_per_s <= 0:
            raise ValueError("crowd threshold must be >= 0 and still speed > 0")
        if not 0 < self.opposing_cone_deg <= 90:
            raise ValueError("opposing_cone_deg must be in (0, 90]")
        if self.opposing_min_group_cells < 1 or self.opposing_min_moving_cells < 2:
            raise ValueError("opposing flow needs at least 1 cell per group and 2 moving cells")


@dataclass(frozen=True)
class FeatureConfig:
    """M7 settings: how the time steps are cut into windows for later ConvLSTM training."""

    window_steps: int = 8   # T_in: steps in one input window (8 steps = 1.6 s at 5 fps)
    window_stride: int = 1  # steps between the starts of neighbouring windows

    def __post_init__(self) -> None:
        if self.window_steps < 1 or self.window_stride < 1:
            raise ValueError("window_steps and window_stride must be at least 1")
