"""Density maths on person boxes (no files, no API), so it is easy to test.

Interface for a future density-regression model: M7 only needs `maps` with shape
(T, grid_height, grid_width), where each map's sum is the number of people.
Another estimator can produce the same array without using boxes.
"""
from __future__ import annotations

import numpy as np


def feet_points(detections: list[dict]) -> np.ndarray:
    """Bottom-centre (x, y) of every box, shape (N, 2).

    Used instead of the box centre because the feet are where the person stands.
    """
    return np.array([[(d["bbox"][0] + d["bbox"][2]) / 2, d["bbox"][3]] for d in detections],
                    dtype=float).reshape(-1, 2)


def to_grid_coords(points: np.ndarray, frame_w: int, frame_h: int,
                   grid_w: int, grid_h: int) -> np.ndarray:
    """Pixel (x, y) -> position in grid cells, for a frame of ANY shape.

    grid_x = x / frame_w * grid_w and grid_y = y / frame_h * grid_h (the normalised
    position times the grid size). Multiplying before dividing keeps cell borders exact.
    """
    return np.asarray(points, dtype=float).reshape(-1, 2) * (grid_w, grid_h) / (frame_w, frame_h)


def cell_size_px(frame_w: int, frame_h: int, grid_w: int, grid_h: int) -> tuple[float, float]:
    """(width, height) of one grid cell in image pixels. Square only when shapes match."""
    return frame_w / grid_w, frame_h / grid_h


def grid_cells(points: np.ndarray, frame_w: int, frame_h: int,
               grid_w: int, grid_h: int) -> np.ndarray:
    """(column, row) of the grid cell holding each point, shape (N, 2).

    A point on the right or bottom frame edge belongs to the last cell.
    """
    position = to_grid_coords(points, frame_w, frame_h, grid_w, grid_h)
    cols = np.clip(position[:, 0].astype(int), 0, grid_w - 1)
    rows = np.clip(position[:, 1].astype(int), 0, grid_h - 1)
    return np.stack([cols, rows], axis=1)


def density_map(points: np.ndarray, frame_w: int, frame_h: int,
                grid_w: int, grid_h: int, sigma_cells: float) -> np.ndarray:
    """float32 (grid_h, grid_w) map. Each person adds a total mass of exactly 1."""
    result = np.zeros((grid_h, grid_w), dtype=np.float64)
    col_centres = np.arange(grid_w) + 0.5
    row_centres = np.arange(grid_h) + 0.5
    positions = to_grid_coords(points, frame_w, frame_h, grid_w, grid_h)
    for (x, y), (gx, gy) in zip(points, positions):  # gx, gy: feet position in grid cells
        weight_x = np.exp(-((col_centres - gx) ** 2) / (2 * sigma_cells ** 2))
        weight_y = np.exp(-((row_centres - gy) ** 2) / (2 * sigma_cells ** 2))
        weight_x[np.abs(col_centres - gx) > 3 * sigma_cells + 0.5] = 0  # cut far tails
        weight_y[np.abs(row_centres - gy) > 3 * sigma_cells + 0.5] = 0
        kernel = np.outer(weight_y, weight_x)  # only cells inside the grid exist (clipping)
        total = kernel.sum()
        if total <= 0:  # only possible with a tiny sigma: put all mass in one cell
            col, row = grid_cells(np.array([[x, y]]), frame_w, frame_h, grid_w, grid_h)[0]
            result[row, col] += 1.0
            continue
        result += kernel / total  # renormalise, so mass clipped at a border is not lost
    return result.astype(np.float32)


def split_edges(cells: int, parts: int) -> list[int]:
    """Cut `cells` grid cells into `parts` nearly equal runs. 32 into 3 -> [0, 11, 22, 32]."""
    sizes = [len(chunk) for chunk in np.array_split(np.arange(cells), parts)]
    return [0] + [int(v) for v in np.cumsum(sizes)]


def build_regions(frame_w: int, frame_h: int, config) -> list[dict]:
    """The fixed regions, row by row from the top-left, with their pixel areas."""
    col_edges = split_edges(config.grid_width, config.region_columns)
    row_edges = split_edges(config.grid_height, config.region_rows)
    cell_w, cell_h = cell_size_px(frame_w, frame_h, config.grid_width, config.grid_height)
    regions = []
    for r in range(config.region_rows):
        for c in range(config.region_columns):
            x1, x2 = col_edges[c] * cell_w, col_edges[c + 1] * cell_w
            y1, y2 = row_edges[r] * cell_h, row_edges[r + 1] * cell_h
            regions.append({
                "region_id": f"r{r}c{c}",
                "row": r,
                "column": c,
                "grid_columns": [col_edges[c], col_edges[c + 1]],  # end not included
                "grid_rows": [row_edges[r], row_edges[r + 1]],
                "bbox_px": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                "area_px": (x2 - x1) * (y2 - y1),
            })
    return regions


def region_counts(cells: np.ndarray, regions: list[dict]) -> list[int]:
    """Whole people per region, decided by the grid cell that holds their feet."""
    counts = []
    for region in regions:
        c0, c1 = region["grid_columns"]
        r0, r1 = region["grid_rows"]
        inside = ((cells[:, 0] >= c0) & (cells[:, 0] < c1)
                  & (cells[:, 1] >= r0) & (cells[:, 1] < r1))
        counts.append(int(inside.sum()))
    return counts


def image_density(count: float, area_px: float) -> float:
    """People per 10,000 image pixels. This is NOT people per square metre."""
    return count * 10_000 / area_px


def centre_of_mass(points: np.ndarray) -> tuple[float, float] | None:
    """Average feet position in pixels, or None when nobody was detected."""
    if len(points) == 0:
        return None
    x, y = points.mean(axis=0)
    return float(x), float(y)


def trailing_average(values: list[int], window: int) -> list[float]:
    """Average of the current value and up to window-1 earlier ones (never future ones)."""
    out = []
    for i in range(len(values)):
        chunk = values[max(0, i - window + 1): i + 1]
        out.append(sum(chunk) / len(chunk))
    return out
