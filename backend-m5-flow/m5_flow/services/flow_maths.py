"""Optical-flow maths (no files, no API), so it is easy to test.

Directions: image coordinates, x to the right and y DOWN. The angle is in degrees in [0, 360):
0 = right, 90 = down, 180 = left, 270 = up (clockwise as seen on screen).
"""
from __future__ import annotations

import cv2
import numpy as np

from m4_density.services.density import to_grid_coords

_TINY = 1e-9


def dense_flow(previous_gray: np.ndarray, current_gray: np.ndarray, flow_config) -> np.ndarray:
    """Farneback flow, shape (h, w, 2): how many pixels each point moved (dx, dy)."""
    c = flow_config
    return cv2.calcOpticalFlowFarneback(previous_gray, current_gray, None, c.pyr_scale, c.levels,
                                        c.winsize, c.iterations, c.poly_n, c.poly_sigma, c.flags)


def pixel_cell_index(frame_w: int, frame_h: int, grid_w: int, grid_h: int) -> np.ndarray:
    """For every pixel, the flat grid cell number (row * grid_w + column) it belongs to.

    Uses the pixel CENTRE and the same normalised mapping as M4, so any shape works.
    """
    if frame_w < grid_w or frame_h < grid_h:
        raise ValueError(f"frame {frame_w}x{frame_h} is smaller than the {grid_w}x{grid_h} grid")
    xs, ys = np.meshgrid(np.arange(frame_w) + 0.5, np.arange(frame_h) + 0.5)
    position = to_grid_coords(np.stack([xs.ravel(), ys.ravel()], axis=1),
                              frame_w, frame_h, grid_w, grid_h)
    cols = np.clip(position[:, 0].astype(int), 0, grid_w - 1)
    rows = np.clip(position[:, 1].astype(int), 0, grid_h - 1)
    return rows * grid_w + cols


def grid_flow(flow: np.ndarray, cell_index: np.ndarray, grid_w: int, grid_h: int) -> np.ndarray:
    """Average pixel flow inside each cell. Returns (2, grid_h, grid_w): dx then dy, in px."""
    cells = grid_w * grid_h
    pixels = np.bincount(cell_index, minlength=cells)
    out = [np.bincount(cell_index, weights=flow[..., channel].ravel(), minlength=cells) / pixels
           for channel in (0, 1)]
    return np.stack(out).reshape(2, grid_h, grid_w)


def box_mask(detections: list, frame_w: int, frame_h: int, grid_w: int, grid_h: int,
             min_fraction: float) -> np.ndarray:
    """Crowd cells: True where ONE person box covers more than `min_fraction` of the cell.

    The whole box (head to feet) is used. Same normalised mapping as M4, so any shape works.
    """
    mask = np.zeros((grid_h, grid_w), dtype=bool)
    columns, rows = np.arange(grid_w), np.arange(grid_h)
    for detection in detections:
        x1, y1, x2, y2 = detection["bbox"]
        (gx1, gy1), (gx2, gy2) = to_grid_coords([[x1, y1], [x2, y2]], frame_w, frame_h,
                                                grid_w, grid_h)
        # Covered length of every column and row, as a fraction of one cell.
        covered_x = np.clip(np.minimum(columns + 1, gx2) - np.maximum(columns, gx1), 0, 1)
        covered_y = np.clip(np.minimum(rows + 1, gy2) - np.maximum(rows, gy1), 0, 1)
        # the tiny margin stops rounding noise counting "exactly the limit" as beyond it
        mask |= np.outer(covered_y, covered_x) > min_fraction + 1e-9
    return mask


def normalised_speed(dx_px, dy_px, frame_w: int, frame_h: int):
    """Length of (dx / frame width, dy / frame height): resolution-independent speed."""
    return np.hypot(np.asarray(dx_px) / frame_w, np.asarray(dy_px) / frame_h)


def direction_deg(dx: float, dy: float) -> float:
    """Angle of an image-pixel vector in [0, 360). See the module note for the convention."""
    return float(np.degrees(np.arctan2(dy, dx)) % 360.0)


def coherence(dx: np.ndarray, dy: np.ndarray) -> float | None:
    """Length of the summed vector / sum of lengths. 1 = all one way, 0 = fully cancelling."""
    total = float(np.hypot(dx, dy).sum())
    if total <= _TINY:
        return None
    return float(min(1.0, np.hypot(dx.sum(), dy.sum()) / total))


def opposing_score(dx: np.ndarray, dy: np.ndarray, flow_config) -> tuple[float | None, list[int]]:
    """(score, [cells in group A, cells in group B]); see `opposing_groups` for the definition."""
    score, sizes, _ = opposing_groups(dx, dy, flow_config)
    return score, sizes


def opposing_groups(dx: np.ndarray, dy: np.ndarray, flow_config, speeds=None):
    """How much of a region's motion forms two OPPOSITE groups.

    dx, dy are the MOVING crowd cells of one region (image pixels). For each cell's direction
    t, group A = cells within the cone around t, group B = cells within the cone around t+180.
        score = 2 * min(speed sum A, speed sum B) / speed sum of all moving cells
    and the best t wins. 0 = no opposite group (e.g. everyone going one way),
    1 = two equally strong, opposite groups holding all the motion.
    Both groups need `opposing_min_group_cells` cells, so one noisy cell cannot count.
    Returns (score, [cells A, cells B], [mean A, mean B]) for the winning pair. The means
    are taken from `speeds` (any per-cell speed unit; default: pixel length). They are None
    when no opposite pair exists. The score is None when too few cells move to judge.
    """
    dx, dy = np.asarray(dx, dtype=float), np.asarray(dy, dtype=float)
    nothing = [None, None]
    if len(dx) < flow_config.opposing_min_moving_cells:
        return None, [0, 0], nothing
    speed = np.hypot(dx, dy)
    reported = speed if speeds is None else np.asarray(speeds, dtype=float)
    total = speed.sum()
    if total <= _TINY:
        return None, [0, 0], nothing
    angle = np.arctan2(dy, dx)
    limit = np.cos(np.radians(flow_config.opposing_cone_deg)) - 1e-9
    best, sizes, means = 0.0, [0, 0], nothing
    for reference in angle:
        alignment = np.cos(angle - reference)
        a, b = alignment >= limit, alignment <= -limit
        if min(a.sum(), b.sum()) < flow_config.opposing_min_group_cells:
            continue
        score = 2 * min(speed[a].sum(), speed[b].sum()) / total
        if score > best:
            best, sizes = float(min(1.0, score)), [int(a.sum()), int(b.sum())]
            means = [float(reported[a].mean()), float(reported[b].mean())]
    return best, sizes, means
