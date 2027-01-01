"""CPU inference for recovered Kaggle weights. Scores are experimental, not risk levels."""
from collections import deque
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .behaviour import ALL, BLOCK, RATE
from .behaviour_net import Baseline, HORIZONS, make_net, simple_numbers
from .forecast import GRID, POOL, STEPS_PER_SECOND, pool_sum

# Only these four behaviours had coverage in every validation split.
SUPPORTED = ALL[:4]
MIN_COUNT = 5  # original evaluation threshold
PREVIEW_COUNT = 3  # provisional display only
DEFAULT_BUNDLE = Path(__file__).resolve().parents[2] / "data/models/recovered/large_8s_real_corridor.pt"


class Predictor:
    """Load the logistic transform and the two ConvLSTM layers together on CPU."""

    def __init__(self, bundle):
        if (bundle["version"] != 1 or tuple(bundle["labels"]) != ALL
                or tuple(bundle["horizons"]) != HORIZONS or bundle["memory"] not in (16, 30)):
            raise ValueError("Incompatible forecast bundle")
        self.name, self.memory = bundle["name"], bundle["memory"]
        self.net = make_net(bundle["hidden"], len(ALL))
        self.net.load_state_dict(bundle["state"])
        self.net.eval()
        self.line = Baseline(**bundle["baseline"])
        if not torch.all(self.line.std > 0):
            raise ValueError("Invalid baseline scales")

    @torch.inference_mode()
    def predict(self, windows):
        """(batch,time,channel,row,column) -> scores and the recent block count."""
        x = np.ascontiguousarray(windows, dtype=np.float32)
        if x.shape[1:] != (self.memory, 3, GRID[0] // POOL, GRID[1] // POOL) or not np.isfinite(x).all():
            raise ValueError("Invalid forecast window")
        raw = self.net(torch.from_numpy(x), self.line(x))
        if not torch.isfinite(raw).all():
            raise ValueError("Invalid forecast output")
        return raw.sigmoid().numpy(), simple_numbers(x)[..., 0]


@lru_cache(maxsize=2)
def load_forecast(path=DEFAULT_BUNDLE):
    model = Predictor(torch.load(path, map_location="cpu", weights_only=True))
    readout = Path(path).with_suffix(".current.pt")
    model.current = None
    if readout.is_file():
        model.current = torch.nn.Linear(len(HORIZONS) * len(ALL), len(SUPPORTED))
        model.current.load_state_dict(torch.load(readout, map_location="cpu", weights_only=True))
        model.current.eval()
    return model


def peaks(scores, counts, minimum=None):
    """Highest score per horizon and behaviour among blocks with enough observations."""
    eligible = counts >= (MIN_COUNT if minimum is None else minimum)
    if not eligible.any():
        return []
    rows = []
    for b in range(len(SUPPORTED)):
        row = []
        for plane in scores[:, b]:
            y, x = np.unravel_index(np.where(eligible, plane, -np.inf).argmax(), plane.shape)
            row.append({"score": round(float(plane[y, x]), 5), "x": int(x), "y": int(y)})
        rows.append(row)
    return rows


class Stream:
    """Causal adapter for M7. Each output is stamped with the newest frame actually seen."""

    def __init__(self, model):
        self.model = model
        self.window = deque(maxlen=model.memory)
        self.motion = deque()
        self.previous = 0.
        self.next_sample = 1 / RATE

    def push(self, seconds, step):
        """Keep the latest density, and average past motion over the preceding second."""
        dt = seconds - self.previous
        if not np.isfinite(seconds) or dt <= 0 or step.shape != (3, *GRID) or not np.isfinite(step).all():
            raise ValueError("Invalid M7 timestamp or feature grid")
        if dt > 1 / RATE + 1e-5:
            # Never fill in an unobserved interval by repeating a frame.
            self.window.clear()
            self.motion.clear()
            self.next_sample = seconds + 1 / RATE
            self.previous = seconds
            return None
        pooled = pool_sum(step)
        # Farneback stores displacement per input interval. Training uses picture
        # fractions per 0.2 s. Convert using measured video time, including 24/29.97 fps.
        self.motion.append((self.previous, seconds, pooled[1:] / (POOL ** 2 * dt * STEPS_PER_SECOND)))
        self.previous = seconds
        while self.motion[0][1] <= seconds - 1:
            self.motion.popleft()
        if seconds + 1e-6 < self.next_sample:
            return None
        self.next_sample += 1 / RATE
        weight = [end - max(start, seconds - 1) for start, end, _ in self.motion]
        pooled[1:] = np.average([v for _, _, v in self.motion], axis=0, weights=weight)
        self.window.append(pooled)
        if len(self.window) < self.model.memory:
            return None
        scores, counts = self.model.predict(np.stack(self.window)[None])
        current = getattr(self.model, "current", None)
        if current is not None:
            with torch.inference_mode():
                inputs = scores[0].transpose(2, 3, 0, 1).reshape(*scores.shape[-2:], -1)
                now = current(torch.from_numpy(inputs)).sigmoid().numpy().transpose(2, 0, 1)
            now = np.pad(now, ((0, len(ALL)-len(SUPPORTED)), (0, 0), (0, 0)))
            scores = np.concatenate([scores, now[None, None]], axis=1)
        maximum = float(counts[0].max())
        minimum = MIN_COUNT if maximum >= MIN_COUNT else PREVIEW_COUNT
        return {"timeS": round(float(seconds), 3), "peaks": peaks(scores[0], counts[0], minimum),
                "provisional": PREVIEW_COUNT <= maximum < MIN_COUNT, "maxCount": round(maximum, 3)}

    def describe(self):
        return {"model": self.model.name, "historyS": self.model.memory / RATE,
                "horizonsS": list(HORIZONS) + ([0] if getattr(self.model, "current", None) is not None else []), "labels": list(SUPPORTED),
                "grid": {"width": GRID[1] // POOL, "height": GRID[0] // POOL, "block": BLOCK},
                "minimumPeople": MIN_COUNT, "previewMinimum": PREVIEW_COUNT, "experimental": True}
