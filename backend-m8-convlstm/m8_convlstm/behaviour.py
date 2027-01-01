"""Labels for behaviours that BUILD UP or SPREAD: congestion, opposing flow and standstill, from recorded positions of real people.

Data: Juelich pedestrian experiments (staged, filmed from above, every person's position is known, CC BY 4.0).
From the positions we make the same three maps the pipeline makes (density, flow-x, flow-y) on the pooled 9x16 grid,
and for every 3x3 block of cells we work out whether the behaviour is happening at that moment.

The definitions below are our own operational definitions, not danger levels measured by anybody.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from m8_convlstm.forecast import GRID, pool_sum, splat

RATE = 2                    # maps per second
VIEW = (16.0, 9.0)          # metres seen by the picture (one pooled cell = 1 m)
BLOCK = 3                   # a block is 3x3 pooled cells
BEHAVIOURS = ("congestion", "opposing flow", "standstill")
MIN_PEOPLE = 9.0            # congestion: at least this many people in the block ...
SLOW = 0.45                 # ... moving on average at most this fast (m/s). Free walking is about 1.3 m/s.
OPP_PEOPLE = 5.0            # opposing flow: at least this many moving people in the block (as in M6) ...
OPP_SHARE = 0.25            # ... with each direction holding at least a quarter of them (as in M6)
STILL_PEOPLE, STILL = 3.0, 0.15   # standstill (the "stop" of stop-and-go): 3 or more people, on average at most 0.15 m/s
MOVING = 0.2                # m/s: below this a person counts as standing
HOLD = 2                    # steps in a row (1 s) before it counts, so one odd moment is no event


def load_run(path: Path, fps: float, swap: bool = False) -> np.ndarray:
    """-> rows (person, frame, x, y) in metres. Header and note lines start with '#'."""
    a = np.array([line.split()[:4] for line in open(path, errors="replace") if line.strip() and line[0] != "#"], float)
    a[:, 2:] /= 100
    if swap: a[:, [2, 3]] = a[:, [3, 2]]
    a[:, 2:] += np.array(VIEW) / 2 - (np.percentile(a[:, 2:], .5, 0) + np.percentile(a[:, 2:], 99.5, 0)) / 2   # centre the scene
    a[:, 1] = (a[:, 1] - a[:, 1].min()) / fps          # frame number -> seconds
    return a[np.lexsort((a[:, 1], a[:, 0]))]


def moments(rows: np.ndarray) -> tuple[list, list]:
    """For every map step: positions with PAST speed (what a camera can know) and with CENTRED speed (for the label)."""
    n = int(rows[:, 1].max() * RATE) + 1
    past, label = [[] for _ in range(n)], [[] for _ in range(n)]
    for r in np.split(rows, np.flatnonzero(np.diff(rows[:, 0])) + 1):
        t = r[:, 1]; k = np.arange(np.ceil(t[0] * RATE), np.floor(t[-1] * RATE) + 1).astype(int)
        if len(k) == 0: continue
        at = lambda q: np.stack([np.interp(q, t, r[:, 2]), np.interp(q, t, r[:, 3])], 1)
        s, p = k / RATE, at(k / RATE)
        for a, b, out in ((np.maximum(s - 1, t[0]), s, past), (np.maximum(s - .5, t[0]), np.minimum(s + .5, t[-1]), label)):
            gap = (b - a)[:, None]; v = np.where(gap > .2, (at(b) - at(a)) / np.maximum(gap, 1e-6), 0)
            for i, q, w in zip(k, p, v): out[i].append((*q, *w))
    return [np.array(q).reshape(-1, 4) for q in past], [np.array(q).reshape(-1, 4) for q in label]


def make_maps(past: list) -> np.ndarray:
    """-> (steps, 3, 9, 16): people per cell, mean movement per cell in picture widths/heights per 0.2 s (as in M7)."""
    out = np.zeros((len(past), 3, *GRID), np.float32)
    for k, q in enumerate(past):
        if not len(q): continue
        uv = q[:, :2] / VIEW; v = q[:, 2:] / VIEW / 5; out[k, 0] = splat(uv); weight = out[k, 0] + 1e-3
        for c in (0, 1): out[k, 1 + c] = splat(uv, v[:, c]) / weight
    out = pool_sum(out); out[:, 1:] /= 4
    return out


def block_numbers(label: list) -> dict[str, np.ndarray]:
    """Per step and block: people, mean speed, moving people, share of the smaller of two opposite directions."""
    h, w = GRID[0] // 2 - BLOCK + 1, GRID[1] // 2 - BLOCK + 1; n = len(label)
    out = {k: np.zeros((n, h, w), np.float32) for k in ("people", "speed", "moving", "share")}
    for k, q in enumerate(label):
        for y in range(h):
            row = q[(q[:, 1] >= y) & (q[:, 1] < y + BLOCK)]
            for x in range(w):
                b = row[(row[:, 0] >= x) & (row[:, 0] < x + BLOCK)]
                if not len(b): continue
                sp = np.hypot(b[:, 2], b[:, 3]); m = b[sp >= MOVING, 2:]; out["people"][k, y, x] = len(b); out["speed"][k, y, x] = sp.mean(); out["moving"][k, y, x] = len(m)
                if len(m) >= 2: out["share"][k, y, x] = opposite_share(m)
    return out


def opposite_share(v: np.ndarray) -> float:
    """Split moving people by the main axis of movement; only those within 45 degrees of it count. -> smaller side / all."""
    u = v / np.hypot(v[:, 0], v[:, 1])[:, None]; angle = np.arctan2(u[:, 1], u[:, 0])
    axis = np.angle(np.exp(2j * angle).sum()) / 2      # doubling the angle makes "left" and "right" the same line
    along = u @ [np.cos(axis), np.sin(axis)]
    return min((along > .707).mean(), (along < -.707).mean())


def held(on: np.ndarray, steps: int = HOLD) -> np.ndarray:
    """Keep only stretches of at least `steps` steps in a row (time = first axis)."""
    out = np.zeros_like(on); run = np.zeros(on.shape[1:], int)
    for k in range(len(on)):
        run = np.where(on[k], run + 1, 0); out[k] |= run >= steps
        for back in range(1, steps): out[k - back] |= run == steps
    return out


def labels(num: dict) -> np.ndarray:
    """-> (steps, 3 behaviours, 7, 14) True where it is happening."""
    congestion = (num["people"] >= MIN_PEOPLE) & (num["speed"] <= SLOW)
    opposing = (num["moving"] >= OPP_PEOPLE) & (num["share"] >= OPP_SHARE)
    still = (num["people"] >= STILL_PEOPLE) & (num["speed"] <= STILL)
    return np.stack([held(congestion), held(opposing), held(still)], 1)


# --- the other behaviours of the website, measured from positions in the same way (own definitions again) ---
ALL = BEHAVIOURS + ("density build-up", "stop and go", "sudden acceleration", "panic-like running")
GROW_PEOPLE, GROW = 8.0, 1.5        # density build-up: 8 or more people, and 1.5 x the number of 3 to 5 s ago (as in M6) ...
GROW_MORE = 3.0                     # ... and at least 3 people more
WAVE, GO, SWITCHES = 8, 0.5, 3      # stop and go: 3 changes between standing (STILL) and walking (GO, m/s) inside the last 8 s (M6: 4 s)
JUMP, JUMP_MORE = 1.5, 0.5          # sudden acceleration: 1.5 x the speed of 1 to 3 s ago (as in M6) and 0.5 m/s faster
RUN = 2.0                           # panic-like running: 3 or more people at 2 m/s or more on average (running, not walking)


def mean_before(a: np.ndarray, far: int, near: int) -> np.ndarray:
    """Mean of steps k-far .. k-near for every step k; NaN where the recording is too young."""
    out = np.full(a.shape, np.nan, np.float32)
    for k in range(far, len(a)): out[k] = a[k - far:k - near + 1].mean(0)
    return out


def more_labels(num: dict) -> np.ndarray:
    """-> (steps, 4, 7, 14): density build-up, stop and go, sudden acceleration, panic-like running."""
    n, s = num["people"], num["speed"]; some = n >= STILL_PEOPLE
    with np.errstate(invalid="ignore"):
        was, before = mean_before(n, 5 * RATE, 3 * RATE), mean_before(s, 3 * RATE, RATE); there = mean_before((n >= 1).astype(np.float32), 3 * RATE, RATE) == 1     # people were there all that time
        grow = (n >= GROW_PEOPLE) & (n >= GROW * was) & (n >= was + GROW_MORE)
        jump = some & there & (s >= JUMP * before) & (s >= before + JUMP_MORE)
    state = np.zeros(n.shape, np.int8); change = np.zeros(n.shape, np.int16)        # state: -1 standing, 1 walking, 0 not known
    for k in range(len(n)):
        new = np.where(~some[k], 0, np.where(s[k] <= STILL, -1, np.where(s[k] >= GO, 1, state[k - 1] if k else 0)))
        if k: old = state[k - 1]; change[k] = (new * old == -1)
        state[k] = new
    wave = np.stack([change[max(0, k - WAVE * RATE + 1):k + 1].sum(0) for k in range(len(n))]) >= SWITCHES
    return np.stack([held(grow), held(wave & some), held(jump), held(some & (s >= RUN))], 1)


def all_labels(num: dict) -> np.ndarray:
    return np.concatenate([labels(num), more_labels(num)], 1)


# --- the same people seen by another camera: most real cameras look at the crowd from the side, not from straight above ---
def tilted_camera(rng: np.random.Generator):
    """A random camera. -> function: floor positions (n, 2) in metres -> places in the picture (0..16, 0..9), NaN if behind the camera"""
    look = np.array([rng.uniform(6, 10), rng.uniform(3.5, 5.5), 0.]); tilt, turn = np.radians(rng.uniform(30, 68)), rng.uniform(0, 2 * np.pi)     # tilt: 0 = straight down
    far, wide = rng.uniform(12, 28), rng.uniform(9, 18)                     # metres to the middle of the picture; metres of floor across it there
    side = np.array([np.cos(turn), np.sin(turn), 0.]); eye = look + far * np.array([*(-np.sin(tilt) * side[:2]), np.cos(tilt)]); ahead = (look - eye) / far
    right = np.array([side[1], -side[0], 0.]); down = np.cross(ahead, right)
    if down[2] > 0: down = -down                                           # nearer people are lower in the picture

    def see(xy):
        q = np.c_[xy, np.zeros(len(xy))] - eye; depth = q @ ahead; depth = np.where(depth > 1, depth, np.nan); f = far / wide * VIEW[0]
        return np.c_[VIEW[0] / 2 + f * (q @ right) / depth, VIEW[1] / 2 + f * (q @ down) / depth]
    return see


def views(rows: np.ndarray, see=None) -> tuple[list, list]:
    """Like moments(), for what one camera shows: places and movement in the PICTURE for the input, real speed in m/s for the label."""
    spot = rows[:, 2:] if see is None else see(rows[:, 2:]); ok = (spot[:, 0] >= 0) & (spot[:, 0] < VIEW[0]) & (spot[:, 1] >= 0) & (spot[:, 1] < VIEW[1])
    r, spot = rows[ok].copy(), spot[ok]
    if not len(r): return [], []
    new = np.r_[True, (np.diff(r[:, 0]) != 0) | (np.diff(r[:, 1]) > .5)]; r[:, 0] = np.cumsum(new)          # who leaves the picture and comes back is a new person
    image = r.copy(); image[:, 2:] = spot; past, place = moments(image); _, floor = moments(r)
    return past, [np.c_[a[:, :2], b[:, 2:]] for a, b in zip(place, floor)]
