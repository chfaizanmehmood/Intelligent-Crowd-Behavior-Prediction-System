"""How long before a dangerous crowd does the alarm start, and how often is it wrong? SYNTHETIC test runs, never trained on.

Danger starts when the TRUE crowding reaches 4 people per m2 and stays there 3 s. An alarm starts when any forecast (10 to 60 s) is above
the alarm level twice in a row (checked every 2 s). False alarm: no danger within the next 60 s.
The alarm level is chosen on other runs: most dangers warned 20 s early with at most 1 false alarm per 10 minutes.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from train_forecast import MODEL, load, fc, predict

STEP = 2


def fresh(path):
    return fc.render(path, np.random.default_rng(int(path.stem[4:])))


def series(part):
    saved = torch.load(MODEL, weights_only=True); net = fc.CrowdForecaster(saved["hidden"]); net.load_state_dict(saved["state"]); g, out = saved["gain"], []
    if isinstance(part, Path):                                   # a folder with extra test-only runs
        with ProcessPoolExecutor(3) as pool: data = list(pool.map(fresh, sorted(part.glob("sim_*.npz"))))
    else: data = load(part, 1)
    for seen, true, area in data:
        e = np.arange(fc.MEMORY - 1, len(seen), STEP); x = np.stack([seen[i - fc.MEMORY + 1:i + 1] for i in e])
        peak = lambda m: fc.crowding(m, np.broadcast_to(area, m.shape)).max(axis=1)
        out.append(dict(e=e, truth=fc.crowding(true, np.broadcast_to(area, true.shape)), ConvLSTM=peak(predict(net, x)),
                        **{"no change": peak(fc.no_change(x, g)), "straight line": peak(fc.straight_line(x, g))}))
    return out


def onset(truth):
    d = truth >= fc.DANGER; s = d[:-2] & d[1:-1] & d[2:]
    return int(np.argmax(s)) if s.any() else None


def judge(runs, name, level):
    """-> lead seconds per danger (nan = no alarm before it), false alarms, minutes watched before danger."""
    leads, false, minutes = [], [], 0.0
    for r in runs:
        start = onset(r["truth"]); end = len(r["truth"]) if start is None else start
        if end <= fc.MEMORY + 10: continue                       # dangerous before the memory was full: cannot be judged
        on = r[name] >= level; on = on & np.r_[False, on[:-1]]
        begins = r["e"][on & ~np.r_[False, on[:-1]]]; begins = begins[begins < end]
        false.append(sum(1 for b in begins if b + 60 < len(r["truth"]) and (start is None or start - b > 60)))
        minutes += (end - fc.MEMORY) / 60
        if start is not None:
            at = r["e"][on & (r["e"] < end) & (r["e"] >= end - 60)]; leads.append(end - at.min() if len(at) else np.nan)
    return np.array(leads, float), sum(false), minutes


def best_level(runs, name):
    scored = []
    for level in np.arange(1, 8, .1):
        l, f, m = judge(runs, name, level)
        if f / m <= .1: scored.append(((np.nan_to_num(l) >= 20).mean(), -level))
    return -max(scored)[1]


if __name__ == "__main__":
    choose, test = series("choose"), series(Path(sys.argv[1]) if len(sys.argv) > 1 else "test"); rng = np.random.default_rng(0)
    print(f"{len(test)} test runs.", end=" ")
    print("SYNTHETIC crowds only: nothing here says how well it works on real video.")
    print(f"{'method':14}{'level':>6}{'dangers':>9}{'warned':>8}{'>=10 s':>8}{'>=20 s':>8}{'>=30 s':>8}{'typical lead':>14}{'false/10 min':>14}{'  range for >=20 s (95 %)'}")
    for name in ("ConvLSTM", "no change", "straight line"):
        level = best_level(choose, name); l, f, m = judge(test, name, level); z = np.nan_to_num(l)
        b = [(rng.choice(z, len(z)) >= 20).mean() for _ in range(2000)]
        print(f"{name:14}{level:>6.1f}{len(l):>9}{(z > 0).mean():>8.0%}{(z >= 10).mean():>8.0%}{(z >= 20).mean():>8.0%}{(z >= 30).mean():>8.0%}{np.nanmedian(l):>12.0f} s{10 * f / m:>14.1f}   {np.percentile(b, 2.5):.0%} to {np.percentile(b, 97.5):.0%}")
