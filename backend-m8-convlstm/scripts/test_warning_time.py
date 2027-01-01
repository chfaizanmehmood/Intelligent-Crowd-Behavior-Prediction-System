"""Test 5 s forecasts against Juelich corridor onsets in the existing overhead head-detector sample."""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend-m8-convlstm"))
from m8_convlstm.behaviour import RATE
from m8_convlstm.operational_forecast import DEFAULT_BUNDLE, HORIZONS, SUPPORTED, MIN_COUNT, load_forecast

AHEAD = 5
CUTOFF = .5  # fixed reference, not tuned on the held-out corridor


def episodes(truth, scores, first):
    """Count rising alarms while quiet. Match one alarm to one onset within five seconds."""
    onsets = np.flatnonzero(truth & ~np.r_[False, truth[:-1]])
    # Include only onsets for which the model had the whole warning interval.
    onsets = onsets[onsets >= first + AHEAD * RATE]
    quiet = ~truth[first:]
    active = (scores >= CUTOFF) & quiet
    alarms = first + np.flatnonzero(active & ~np.r_[False, active[:-1]])
    leads, wrong = [], 0
    used = set()
    for a in alarms:
        future = onsets[(onsets > a) & (onsets <= a + AHEAD * RATE)]
        if len(future) and future[0] not in used:
            leads.append((future[0] - a) / RATE)
            used.add(future[0])
        elif a + AHEAD * RATE < len(truth) and a >= first:
            # Ignore starts in the warmup boundary where the full warning time was unavailable.
            if not truth[a+1:a+1+AHEAD*RATE].any():
                wrong += 1
    return len(onsets), leads, wrong, max(0, len(scores) - AHEAD * RATE) / RATE


def main():
    torch.set_num_threads(2)
    model = load_forecast()
    if not model.name.endswith("_corridor"):
        raise ValueError("This test requires the corridor withheld fold")
    print("Checkpoint", DEFAULT_BUNDLE.name, "threshold", CUTOFF, "horizon", AHEAD, "seconds")
    print("Staged overhead video maps from the specialised head detector. No YOLO or ordinary CCTV.")
    store = np.load(ROOT / "data/juelich/behaviour7.npz")
    starts = np.r_[0, store["length"].cumsum()[:-1]]
    labels = store["labels"]
    results = [[] for _ in SUPPORTED]
    for f in sorted((ROOT / "data/models/overhead_eye").glob("seen_*.npz")):
        run = f.stem[5:]
        i, = np.flatnonzero((store["name"] == run) & ~store["tilt"] & (store["place"] == "corridor"))
        maps = np.load(f)["maps"]
        n = min(len(maps), store["length"][i])
        truth = labels[starts[i]:starts[i]+n].any((2, 3))
        first = model.memory - 1
        peaks = []
        for a in range(first, n, 12):
            windows = np.stack([maps[e-first:e+1] for e in range(a, min(a+12, n))])
            scores, counts = model.predict(windows)
            scores = scores[:, HORIZONS.index(AHEAD), :len(SUPPORTED)]
            peaks.extend(np.where(counts[:, None] >= MIN_COUNT, scores, 0).max((2, 3)))
        for b, rows in enumerate(results):
            rows.append(episodes(truth[:, b], np.array(peaks)[:, b], first))
        print(run, "windows", len(peaks), flush=True)
    for name, rows in zip(SUPPORTED, results):
        total, leads, wrong, seconds = zip(*rows)
        lead = sum(leads, [])
        print(name, "onsets", sum(total), "warned", len(lead), "missed", sum(total)-len(lead),
              "median lead (s)", float(np.median(lead)) if lead else "n/a",
              "false episodes", sum(wrong), "per evaluated minute", round(60*sum(wrong)/sum(seconds), 3))


if __name__ == "__main__":
    main()
