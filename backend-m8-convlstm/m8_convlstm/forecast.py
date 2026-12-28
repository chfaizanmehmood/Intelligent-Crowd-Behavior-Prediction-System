"""Crowding forecast: an encoder-forecaster ConvLSTM draws the density map 10, 20 ... 60 s ahead.

Input: 30 steps, one per second, of the M7 channels (density, flow-x, flow-y), pooled from 18x32 to 9x16.
Danger here means CROWDING (people per m2 in a small area), not panic. It needs the ground area seen by each cell.
"""
from __future__ import annotations

import json

import numpy as np
import torch
from torch import nn

from m8_convlstm.model import ConvLSTMCell

GRID = (18, 32)                      # same grid as M4, M5 and M7
POOL = 2
MEMORY = 30                          # seconds seen
HORIZONS = (10, 20, 30, 40, 50, 60)  # seconds ahead
STEPS_PER_SECOND = 5                 # sampling of the pipeline
WARNING, DANGER = 2.0, 4.0           # people per m2: operational values, to be agreed with the site
FLOW_SCALE = 100.0                   # flow is a tiny fraction of the frame; this brings it near 1


def pool_sum(a: np.ndarray) -> np.ndarray:
    """18x32 -> 9x16 by adding 2x2 cells (people stay people)."""
    h, w = a.shape[-2:]
    return a.reshape(*a.shape[:-2], h // POOL, POOL, w // POOL, POOL).sum(axis=(-3, -1))


def per_second(x: np.ndarray) -> np.ndarray:
    """M7 features (T, 3, 18, 32) at 5 steps/s -> (seconds, 3, 9, 16): density is averaged and pooled, flow is averaged."""
    n = len(x) // STEPS_PER_SECOND
    y = x[: n * STEPS_PER_SECOND].reshape(n, STEPS_PER_SECOND, *x.shape[1:]).mean(axis=1)
    y = pool_sum(y)
    y[:, 1:] /= POOL * POOL
    return y.astype(np.float32)


# ------------------------------------------------------------------ simulated positions -> what the pipeline would see
def camera(rng: np.random.Generator) -> dict:
    """Random view: from above (k = 0) to strongly tilted (k = 1.5: far people look 2.5 times smaller)."""
    return dict(k=float(rng.uniform(0, 1.5)), turn=int(rng.integers(4)), mirror=bool(rng.integers(2)))


def project(p: np.ndarray, length: float, width: float, cam: dict) -> np.ndarray:
    """Ground metres -> picture coordinates 0..1 (u right, v down)."""
    a, b = p[:, 0] / length, p[:, 1] / width
    for _ in range(cam["turn"]): a, b = b, 1 - a
    if cam["mirror"]: a = 1 - a
    w = 1 / (1 + cam["k"] * b)       # b = 0 is close to the camera
    return np.stack([.5 + (a - .5) * w, 1 - b * (1 + cam["k"]) * w], axis=1)


def cell_areas(length: float, width: float, cam: dict, n: int = 400) -> np.ndarray:
    """Ground m2 seen by each pooled cell (0 where the camera sees no floor)."""
    g = (np.arange(n) + .5) / n
    p = np.stack(np.meshgrid(g * length, g * width), -1).reshape(-1, 2)
    uv = project(p, length, width, cam)
    h, w = GRID[0] // POOL, GRID[1] // POOL
    area, _, _ = np.histogram2d(uv[:, 1], uv[:, 0], bins=(h, w), range=((0, 1), (0, 1)))
    return (area * length * width / n ** 2).astype(np.float32)


def splat(uv: np.ndarray, values: np.ndarray | None = None, sigma: float = .7) -> np.ndarray:
    """Every person adds a small round blob with total 1 (or `values`) to the 18x32 grid."""
    h, w = GRID
    if not len(uv): return np.zeros(GRID, np.float32)
    gy = np.exp(-.5 * ((np.arange(h)[None] + .5 - uv[:, 1:2] * h) / sigma) ** 2)
    gx = np.exp(-.5 * ((np.arange(w)[None] + .5 - uv[:, :1] * w) / sigma) ** 2)
    gy /= gy.sum(1, keepdims=True) + 1e-9; gx /= gx.sum(1, keepdims=True) + 1e-9
    if values is not None: gy = gy * values[:, None]
    return np.einsum("ny,nx->yx", gy, gx).astype(np.float32)


def render(path, rng: np.random.Generator, noisy: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One simulated run -> (seen (S,3,9,16), true density (S,9,16), ground area (9,16)).

    'seen' imitates our detector: it misses people, and misses many more in dense places.
    """
    with np.load(path) as z: rows, info = z["rows"], json.loads(str(z["info"]))
    L, W, cam = info["length"], info["width"], camera(rng)
    seconds = int(info["seconds"]); true = np.zeros((seconds, *GRID), np.float32); seen = np.zeros((seconds, 3, *GRID), np.float32)
    rows = rows[(rows[:, 2] < L) & (rows[:, 2] >= 0)]
    frame = rows[:, 0].astype(int); start = np.searchsorted(frame, np.arange(seconds * STEPS_PER_SECOND + 1))
    base_miss, crowd_miss = rng.uniform(.05, .2), rng.uniform(.2, .5)
    for s in range(seconds):
        f = s * STEPS_PER_SECOND
        r = rows[start[f]:start[f + 1]]; uv = project(r[:, 2:], L, W, cam); true[s] = splat(uv)
        parts = []
        for q in (f, f + 2):         # two looks per second are enough here
            r = rows[start[q]:start[q + 1]]
            if noisy and len(r):
                near = (((r[:, None, 2:] - r[None, :, 2:]) ** 2).sum(-1) < 1).sum(1) / np.pi
                r = r[rng.random(len(r)) > np.clip(base_miss + crowd_miss * near / 5, 0, .8)]
            parts.append(splat(project(r[:, 2:], L, W, cam)))
        seen[s, 0] = np.mean(parts, axis=0)
        r, r2 = rows[start[f]:start[f + 1]], rows[start[f + 4]:start[f + 5]] if f + 5 < len(start) else rows[:0]
        common, i, j = np.intersect1d(r[:, 1], r2[:, 1], return_indices=True)
        if len(common):
            a, b = project(r[i, 2:], L, W, cam), project(r2[j, 2:], L, W, cam); weight = splat(a) + 1e-3
            for c in (0, 1): seen[s, 1 + c] = splat(a, (b - a)[:, c] / 4) / weight
    if noisy: seen[:, 1:] += rng.normal(0, .0007, seen[:, 1:].shape)
    seen = pool_sum(seen); seen[:, 1:] /= POOL * POOL
    return seen.astype(np.float32), pool_sum(true), cell_areas(L, W, cam)


def crowding(density: np.ndarray, area: np.ndarray) -> np.ndarray:
    """Highest people per m2 over 3x3 cell neighbourhoods. density (..., 9, 16) -> (...)."""
    def box(a):
        p = np.pad(a, [(0, 0)] * (a.ndim - 2) + [(1, 1), (1, 1)])
        return sum(p[..., 1 + dy: p.shape[-2] - 1 + dy, 1 + dx: p.shape[-1] - 1 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1))
    ground = box(area)
    enough = ground >= 4.0           # ignore spots smaller than 4 m2: one or two people would look like a crush
    return np.where(enough, box(density) / np.maximum(ground, 1e-6), 0).max(axis=(-2, -1))


# ------------------------------------------------------------------ the model
class CrowdForecaster(nn.Module):
    """Encoder reads 30 s; forecaster continues in 10 s steps and draws one map per step."""

    def __init__(self, hidden: tuple[int, ...] = (32, 32), horizons: int = len(HORIZONS)):
        super().__init__()
        self.hidden, self.horizons = tuple(hidden), horizons
        sizes = (3,) + self.hidden
        self.encoder = nn.ModuleList(ConvLSTMCell(sizes[i], sizes[i + 1]) for i in range(len(hidden)))
        self.forecaster = nn.ModuleList(ConvLSTMCell(([1] + list(self.hidden))[i], self.hidden[i]) for i in range(len(hidden)))
        self.draw = nn.Conv2d(self.hidden[-1] + 1, 1, 3, padding=1)

    def forward(self, x):
        b, t, _, h, w = x.shape
        x = torch.cat([x[:, :, :1], x[:, :, 1:] * FLOW_SCALE], dim=2)
        state = [(x.new_zeros(b, c.hidden, h, w), x.new_zeros(b, c.hidden, h, w)) for c in self.encoder]
        for s in range(t):
            y = x[:, s]
            for k, cell in enumerate(self.encoder): state[k] = cell(y, state[k]); y = state[k][0]
        last, maps = x[:, -5:, :1].mean(dim=1), []     # start from the last 5 s and learn the change
        for _ in range(self.horizons):
            y = last
            for k, cell in enumerate(self.forecaster): state[k] = cell(y, state[k]); y = state[k][0]
            last = nn.functional.softplus(last + self.draw(torch.cat([y, last], 1)), beta=8)
            maps.append(last)
        return torch.cat(maps, dim=1)                  # (B, horizons, 9, 16) people per cell


def forecast_loss(predicted, target):
    """Squared error; crowded cells count more, because they are rare and the ones that matter."""
    return ((1 + 2 * target) * (predicted - target) ** 2).mean()


# ------------------------------------------------------------------ simple guesses to beat
def no_change(x: np.ndarray, gain: float = 1.0) -> np.ndarray:
    """The future equals the average of the last 5 s. x (B, T, 3, H, W)."""
    return np.repeat(x[:, -5:, 0].mean(1)[:, None] * gain, len(HORIZONS), axis=1)


def straight_line(x: np.ndarray, gain: float = 1.0) -> np.ndarray:
    """Continue the change between the first and last 10 s of memory in a straight line."""
    now, before = x[:, -10:, 0].mean(1), x[:, :10, 0].mean(1)
    slope = (now - before) / (x.shape[1] - 10)
    return np.maximum(np.stack([now + slope * (h + 4.5) for h in HORIZONS], axis=1), 0) * gain


def windows(seconds: int, stride: int = 1) -> np.ndarray:
    """Last second of every window that has a full memory and a full future."""
    return np.arange(MEMORY - 1, seconds - HORIZONS[-1], stride)
