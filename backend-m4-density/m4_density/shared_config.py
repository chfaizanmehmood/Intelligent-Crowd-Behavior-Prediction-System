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
    # Fixed grid (columns x rows). 32x18 has the same 16:9 shape as a 640x360 frame,
    # so each cell is a 20x20 pixel square.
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
    # How far grid cells may be from square before the frame is rejected (0.02 = 2 %).
    aspect_tolerance: float = 0.02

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
