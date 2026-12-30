"""Can the crowding forecast warn early on REAL people? Grand Central Station (CVPR 2015 walking-path dataset, one camera).

  python forecast_real.py prepare            paths.npz -> maps, one per second (data/real/grand_central/maps.npz)
  python forecast_real.py train --fold 0     trains on the other parts of the video (starts from the simulated model unless --scratch)
  python forecast_real.py report

The positions are the HUMAN-MARKED ones, so the input is cleaner than what YOLO gives: this is the best case for the forecast.
No people per m2: crowding is the number of people in the busiest 3x3 block of the 9x16 grid. "Busy" is an own definition
(the busiest 10 % of the recording), not a real danger: nothing dangerous happens in this video.
The recording is cut into 8 blocks; each fold tests 2 neighbouring blocks, stops early on a third, and trains on the other 5.
Windows never cross a block border, so no second of a test window is seen in training.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend-m8-convlstm"))
from m8_convlstm import forecast as fc  # noqa: E402

DATA, OUT = ROOT / "data/real/grand_central", ROOT / "data/models/forecast_real"
FPS, SIZE, BLOCKS, FOLDS, AFTER = 25.0, (1920.0, 1080.0), 8, 4, 2   # AFTER: a target is the mean of +-2 s


def paths_to_maps(rows: np.ndarray, seconds: int) -> np.ndarray:
    """rows (person, x, y, video frame) -> (seconds, 3, 9, 16): people per cell and movement per 0.2 s, as in the pipeline."""
    per = [[] for _ in range(seconds)]
    for r in np.split(rows, np.flatnonzero(np.diff(rows[:, 0])) + 1):
        r = r[np.argsort(r[:, 3])]; t = r[:, 3] / FPS; s = np.arange(np.ceil(t[0]), min(np.floor(t[-1]), seconds - 1) + 1)
        if not len(s): continue
        at = lambda q: np.stack([np.interp(q, t, r[:, 1]) / SIZE[0], np.interp(q, t, r[:, 2]) / SIZE[1]], 1)
        a, b = at(s), at(np.maximum(s - 1, t[0])); gap = np.maximum(s - np.maximum(s - 1, t[0]), 1e-6)[:, None]
        for k, p, v in zip(s.astype(int), a, np.where(gap > .2, (a - b) / gap / 5, 0)): per[k].append((*p, *v))   # past only
    out = np.zeros((seconds, 3, *fc.GRID), np.float32)
    for k, q in enumerate(per):
        if not q: continue
        q = np.array(q); out[k, 0] = fc.splat(q[:, :2]); weight = out[k, 0] + 1e-3
        for c in (0, 1): out[k, 1 + c] = fc.splat(q[:, :2], q[:, 2 + c]) / weight
    out = fc.pool_sum(out); out[:, 1:] /= fc.POOL ** 2
    return out


def busiest(maps: np.ndarray) -> np.ndarray:
    """People in the busiest 3x3 block of cells. (..., 9, 16) -> (...)"""
    return np.lib.stride_tricks.sliding_window_view(maps, (3, 3), axis=(-2, -1)).sum((-1, -2)).max((-1, -2))


def blocks(n: int) -> list[tuple[int, int]]:
    e = np.linspace(0, n, BLOCKS + 1).astype(int); return list(zip(e[:-1], e[1:]))


def parts(n: int, fold: int) -> dict[str, list[tuple[int, int]]]:
    b = blocks(n); test = [2 * fold, 2 * fold + 1]; stop = (2 * fold + 2) % BLOCKS
    return {"test": [(b[test[0]][0], b[test[1]][1])], "stop": [b[stop]], "train": [b[i] for i in range(BLOCKS) if i not in (*test, stop)]}


def ends(spans, stride=1) -> np.ndarray:
    """Last seen second of every window whose memory and future both lie inside one span."""
    return np.concatenate([np.arange(a + fc.MEMORY - 1, z - fc.HORIZONS[-1] - AFTER, stride) for a, z in spans])


def windows(maps, e):
    x = np.stack([maps[i - fc.MEMORY + 1:i + 1] for i in e])
    y = np.stack([[maps[i + h - AFTER:i + h + AFTER + 1, 0].mean(0) for h in fc.HORIZONS] for i in e])
    return x, y


def fade(x, y):
    """Fit per horizon: how much of 'now' still holds, the rest is the usual map. Returns a predictor."""
    now, usual = x[:, -5:, 0].mean(1), y.mean((0, 1)); d = now - usual
    keep = [float((d * (y[:, j] - usual)).sum() / (d ** 2).sum()) for j in range(y.shape[1])]
    return lambda q: np.stack([usual + k * (q[:, -5:, 0].mean(1) - usual) for k in keep], 1)


def load_net(path):
    import torch
    s = torch.load(path, weights_only=True); net = fc.CrowdForecaster(s["hidden"]); net.load_state_dict(s["state"]); net.eval(); return net


def run_net(net, x):
    import torch
    with torch.no_grad(): return np.concatenate([net(torch.from_numpy(x[i:i + 64])).numpy() for i in range(0, len(x), 64)])


def train(fold: int, minutes: float, scratch: bool, threads: int):
    import torch
    torch.set_num_threads(threads); torch.manual_seed(fold); rng = np.random.default_rng(fold)
    maps = np.load(DATA / "maps.npz")["maps"]; p = parts(len(maps), fold)
    x, y = windows(maps, ends(p["train"])); vx, vy = windows(maps, ends(p["stop"], 5))
    net = fc.CrowdForecaster((24,)) if scratch else load_net(ROOT / "data/models/forecast_sim.pt")
    top = 2e-3 if scratch else 1e-3; opt = torch.optim.Adam(net.parameters(), top, weight_decay=1e-5); name = f"{'scratch' if scratch else 'tuned'}_{fold}"
    OUT.mkdir(parents=True, exist_ok=True); start, best, step = time.time(), 9e9, 0
    while True:
        done = (time.time() - start) / (60 * minutes)
        if step % 50 == 0 or done >= 1:
            v = float(((run_net(net, vx) - vy) ** 2).mean())
            if v < best: best, at = v, step; torch.save({"state": net.state_dict(), "hidden": net.hidden, "data": "Grand Central, marked positions"}, OUT / f"{name}.pt")
        if done >= 1: break
        for g in opt.param_groups: g["lr"] = top * (.05 + .95 * (1 + np.cos(np.pi * done)) / 2)
        i = rng.integers(len(x), size=32); a, b = x[i].copy(), y[i].copy()
        if rng.random() < .5: a, b = a[..., ::-1].copy(), b[..., ::-1].copy(); a[:, :, 1] *= -1        # mirrored station
        net.train(); loss = ((net(torch.from_numpy(a)) - torch.from_numpy(b)) ** 2).mean(); opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); step += 1
    print(f"{name}: {step} steps, best at step {at}, stop-part squared error {best:.4f} (no change {((fc.no_change(vx) - vy) ** 2).mean():.4f})", flush=True)


def starts(truth: np.ndarray, limit: float, calm: int = 20) -> np.ndarray:
    """Seconds where the busiest area reaches the limit and stays there 3 s, after at least `calm` s below it."""
    on = truth >= limit; view = np.lib.stride_tricks.sliding_window_view
    i = np.arange(calm, len(on) - 2); return i[view(on, 3)[i].all(1) & ~view(on, calm)[i - calm].any(1)]


def lead_times(e, score, level, truth, limit):
    """-> warning seconds before each start (0 = none), wrong alarm seconds, quiet seconds. e, score: one value per window.

    Quiet = not busy now and not within the next 60 s. Counting seconds, not alarms: an alarm that never stops must look bad."""
    on = score >= level; on = on & np.r_[False, on[:-1]]                         # two seconds in a row
    quiet = ~np.lib.stride_tricks.sliding_window_view(truth >= limit, 61)[e].any(1)
    s = starts(truth, limit); s = s[(s > e[0] + 10) & (s <= e[-1] + 60)]
    lead = []
    for q in s:
        w = on[(e < q) & (e >= q - 60)]; run = 0
        while run < len(w) and w[-1 - run]: run += 1                             # alarm still on when it starts
        lead.append(run)
    return np.array(lead), int((on & quiet).sum()), int(quiet.sum())


def report():
    maps = np.load(DATA / "maps.npz")["maps"]; n = len(maps); peak = busiest(maps[:, 0]); truth = np.convolve(peak, np.ones(5) / 5, "same"); limit = float(np.percentile(truth, 90))
    print("REAL people, HUMAN-MARKED positions (not YOLO), one camera, Grand Central Station.")
    print(f"{n} seconds, {maps[:, 0].sum((1, 2)).mean():.0f} people on average, busiest area {truth.mean():.1f} on average; 'busy' = {limit:.1f} or more people in it (busiest 10 %, own definition, not a danger)")
    folds = []
    for f in range(FOLDS):
        p = parts(n, f); e = ends(p["test"]); x, y = windows(maps, e); tx, ty = windows(maps, ends(p["train"], 3))
        m = {"ConvLSTM simulated only": run_net(load_net(ROOT / "data/models/forecast_sim.pt"), x)}
        for k, name in (("tuned", "ConvLSTM sim. + real"), ("scratch", "ConvLSTM real only")):
            if (OUT / f"{k}_{f}.pt").exists(): m[name] = run_net(load_net(OUT / f"{k}_{f}.pt"), x)
        m |= {"no change": fc.no_change(x), "straight line": fc.straight_line(x), "fade to usual": fade(tx, ty)(x)}
        folds.append((e, y, m))
    print("\nA. Error in the busiest area (people), by seconds ahead; last column: error of the whole map (people per cell)")
    for k in folds[0][2]:
        g = [np.concatenate([np.abs(busiest(m[k][:, j]) - busiest(y[:, j])) for _, y, m in folds]).mean() for j in range(6)]
        print(f"{k:25}" + "".join(f"{v:>7.2f}" for v in g) + f"{np.mean([np.abs(m[k] - y).mean() for _, y, m in folds]):>10.4f}")
    for share in (10, 20):
        limit = float(np.percentile(truth, 100 - share))
        print(f"\nB. Warning before the busiest area holds {limit:.0f} people (busiest {share} % of the time). The alarm level of each part is chosen on the OTHER parts (alarm wrongly on in at most 10 % of the quiet time).")
        print(f"{'method':25}{'starts':>7}{'>=5 s':>7}{'>=10 s':>8}{'>=20 s':>8}{'typical':>9}{'wrongly on':>12}")
        for k in folds[0][2]:
            sc = [busiest(m[k]).max(1) for _, _, m in folds]; grid = np.quantile(np.concatenate(sc), np.linspace(0, 1, 101)); grid[-1] += 1
            R = [[lead_times(folds[f][0], sc[f], l, truth, limit) for l in grid] for f in range(FOLDS)]; L, F, M = [], 0, 0
            for f in range(FOLDS):
                o = [i for i in range(FOLDS) if i != f]
                good = [(np.mean(np.concatenate([R[q][i][0] for q in o]) >= 10), i) for i in range(len(grid))
                        if sum(R[q][i][1] for q in o) <= .1 * sum(R[q][i][2] for q in o)]
                l, a, b = R[f][max(good)[1]]; L.append(l); F += a; M += b
            L = np.concatenate(L); print(f"{k:25}{len(L):>7}{(L >= 5).mean():>7.0%}{(L >= 10).mean():>8.0%}{(L >= 20).mean():>8.0%}{np.median(L):>7.0f} s{F / M:>12.0%}")

if __name__ == "__main__":
    q = argparse.ArgumentParser(); q.add_argument("what", choices=["prepare", "train", "report"]); q.add_argument("--fold", type=int, default=0)
    q.add_argument("--minutes", type=float, default=4); q.add_argument("--scratch", action="store_true"); q.add_argument("--threads", type=int, default=2); a = q.parse_args()
    if a.what == "prepare":
        rows = np.load(DATA / "paths.npz")["rows"]; n = np.bincount((rows[:, 3] / FPS).astype(int)); last = int(np.flatnonzero(n >= 20)[-1])
        maps = paths_to_maps(rows, last); np.savez_compressed(DATA / "maps.npz", maps=maps); c = maps[:, 0].sum((1, 2))
        print(f"{len(maps)} seconds; people per 5 minutes: {[round(float(v.mean())) for v in np.array_split(c, max(1, len(c) // 300))]}; seconds with fewer than 10 people: {(c < 10).sum()}")
        print("largest change of the count in one second:", round(float(np.abs(np.diff(c)).max()), 1))
    elif a.what == "train": train(a.fold, a.minutes, a.scratch, a.threads)
    else: report()
