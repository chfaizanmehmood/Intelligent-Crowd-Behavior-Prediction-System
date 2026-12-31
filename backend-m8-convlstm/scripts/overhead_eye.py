"""An 'eye' for cameras that look straight down: finds heads in the Juelich corridor videos, where YOLOv8n finds nobody.

  python overhead_eye.py calibrate         which video frame belongs to which position frame (data/juelich/corridor_calibration.json)
  python overhead_eye.py frames            cuts the needed pictures out of the videos
  python overhead_eye.py train --fold 0    learns heads from the runs outside that fold
  python overhead_eye.py read --fold 0     video -> head positions and movement -> the three pipeline maps, for the runs of that fold
  python overhead_eye.py clip              a short film of the forecast (data/juelich/forecast_<run>.mp4)
  python overhead_eye.py report            counting error, and the behaviour forecast from VIDEO ONLY

LIMITS: one camera, one hall, and everybody wears a light cap. This eye is NOT a general people detector for CCTV.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "backend-m8-convlstm"), str(ROOT / "backend-m8-convlstm/scripts")]
import behaviour_forecast as bf  # noqa: E402
from m8_convlstm import behaviour as bh  # noqa: E402

BASE = ROOT / "data/juelich"; VIDEO, CAL, CUT, SEEN, OUT = BASE / "sets/vid/bi", BASE / "corridor_calibration.json", BASE / "corridor_frames", BASE / "corridor_seen.npz", ROOT / "data/models/overhead_eye"
LENS = dict(cx=640., cy=513.5, scale=94.5, angle=-.007, bend=.212, x0=0., y0=2.04)   # found by laying the positions over the caps (runs b_01 and b_02)
X, Y, HALF = (90, 1190), (320, 704), 2       # part of the picture with the corridor; pictures are halved
GOOD = 3.0                                   # time match below this score is not trusted (such runs are left out)


def to_picture(p, lens=LENS):
    """Metres in the archive's coordinates -> pixels of the full picture (with the curve of the lens)."""
    d = p - [lens["x0"], lens["y0"]]; c, s = np.cos(lens["angle"]), np.sin(lens["angle"]); d = d @ np.array([[c, s], [-s, c]])
    m = lens["scale"] / (1 + lens["bend"] * (d ** 2).sum(1) / 25); return d * np.c_[m, -m] + [lens["cx"], lens["cy"]]


def to_floor(uv, lens=LENS):
    """Pixels -> metres; the lens curve is undone by repeating the step a few times."""
    e = (uv - [lens["cx"], lens["cy"]]) * [1, -1] / lens["scale"]; d = e.copy()
    for _ in range(60): d = np.clip(.5 * d + .5 * e * (1 + lens["bend"] * (d ** 2).sum(1, keepdims=True) / 25), -20, 20)     # far outside the hall: stop there
    c, s = np.cos(lens["angle"]), np.sin(lens["angle"]); return d @ np.array([[c, -s], [s, c]]) + [lens["x0"], lens["y0"]]


def rows_of(run):
    f = next((ROOT / "data/juelich/sets/traj").rglob(f"{run}.txt")); a = np.array([line.split()[:4] for line in open(f) if line.strip() and line[0] != "#"], float); a[:, 2:] /= 100; return a


def match(run):
    """Try every time shift and three video speeds; score = how bright the caps are where people should be."""
    cv2.setNumThreads(1); a = rows_of(run); v = cv2.VideoCapture(str(VIDEO / f"{run}.mp4")); n = int(v.get(7)); want = set(np.linspace(20, n - 20, 40).astype(int)); im = {}
    for i in range(n):
        if not v.grab(): break
        if i in want:
            g = cv2.cvtColor(v.retrieve()[1], cv2.COLOR_BGR2GRAY); t = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))).astype(np.float32)
            b = cv2.GaussianBlur(np.minimum(t, 120), (0, 0), 5); im[i] = (b - b.mean()) / (b.std() + 1)
    o = np.argsort(a[:, 1], kind="stable"); fr, uv = a[o, 1], to_picture(a[o, 2:])
    def score(rate, off):
        z = []
        for i in im:
            k = round(i * rate + off); l, h = np.searchsorted(fr, [k, k + 1])
            if h > l: z.append(im[i][np.clip(uv[l:h, 1], 0, 1023).astype(int), np.clip(uv[l:h, 0], 0, 1279).astype(int)])
        return float(np.concatenate(z).mean()) if len(z) > .4 * len(im) else -9.
    r = sorted(((score(q, off), q, off) for q in (25 / 16, 2., 25 / 12) for off in range(-1000, 1001, 4)), reverse=True)
    s, q, off = max((score(q, off), q, off) for q in np.linspace(r[0][1] * .998, r[0][1] * 1.002, 9) for off in range(r[0][2] - 8, r[0][2] + 9))
    return dict(run=run, rate=float(q), off=int(off), score=s, second=next(x[0] for x in r if abs(x[2] - r[0][2]) > 30 or x[1] != r[0][1]), frames=n)


def matched(): return [r for r in json.loads(CAL.read_text())["runs"] if r["score"] >= GOOD]


def steps_of(r):
    """Video frame for every map step of a run (same steps as in behaviour.py), and the frame about 0.2 s before it."""
    a = rows_of(r["run"]); t0, n = a[:, 1].min(), int((a[:, 1].max() - a[:, 1].min()) / 25 * bh.RATE) + 1
    now = np.round((t0 + np.arange(n) / bh.RATE * 25 - r["off"]) / r["rate"]).astype(int); back = round(5 / r["rate"]); return np.clip(now, back, r["frames"] - 1), back


def cut_run(r):
    cv2.setNumThreads(1); now, back = steps_of(r); need = {}
    for k, i in enumerate(now): need.setdefault(int(i), []).append((k, 0)); need.setdefault(int(i) - back, []).append((k, 1))
    out = np.zeros((len(now), 2, (Y[1] - Y[0]) // HALF, (X[1] - X[0]) // HALF), np.uint8); v = cv2.VideoCapture(str(VIDEO / f"{r['run']}.mp4"))
    for i in range(max(need) + 1):
        if not v.grab(): break
        if i in need:
            g = cv2.cvtColor(v.retrieve()[1], cv2.COLOR_BGR2GRAY)[Y[0]:Y[1], X[0]:X[1]]; g = cv2.resize(g, (out.shape[3], out.shape[2]), interpolation=cv2.INTER_AREA)
            for k, w in need[i]: out[k, w] = g
    CUT.mkdir(exist_ok=True); np.save(CUT / f"{r['run']}.npy", out); return r["run"], len(now)


def heads(r):
    """Recorded people per map step, as pixels of the cut picture."""
    a = rows_of(r["run"]); t0 = a[:, 1].min(); n = len(steps_of(r)[0]); a = a[np.argsort(a[:, 1], kind="stable")]; fr = a[:, 1]; out = []
    for k in range(n):
        f = round(t0 + k / bh.RATE * 25); l, h = np.searchsorted(fr, [f, f + 1]); out.append((to_picture(a[l:h, 2:]) - [X[0], Y[0]]) / HALF)
    return out


def inside():
    """Cut pixels where the archive has positions: elsewhere people are visible but not recorded, so they must not count as mistakes."""
    h, w = (Y[1] - Y[0]) // HALF, (X[1] - X[0]) // HALF; yy, xx = np.mgrid[:h, :w]; p = to_floor(np.c_[xx.ravel(), yy.ravel()] * HALF + [X[0], Y[0]]); return ((abs(p[:, 0] + .5) < 4.6) & (p[:, 1] > -.3) & (p[:, 1] < 4.8)).reshape(h, w)


def make_eye():
    from torch import nn
    c = lambda a, b, d=1: [nn.Conv2d(a, b, 3, padding=d, dilation=d), nn.BatchNorm2d(b), nn.ReLU()]
    return nn.Sequential(*c(1, 12), nn.MaxPool2d(2), *c(12, 24), *c(24, 24, 2), *c(24, 24, 4), *c(24, 24), nn.Conv2d(24, 1, 1))      # heat map at half of the cut size


def heat(points, h, w):
    yy, xx = np.mgrid[:h, :w]; out = np.zeros((h, w), np.float32)
    for x, y in points / 2:
        a, b = int(x), int(y); s = np.s_[max(b - 5, 0):b + 6, max(a - 5, 0):a + 6]
        if a > -5 and b > -5 and a < w + 5 and b < h + 5: out[s] = np.maximum(out[s], np.exp(-((xx[s] + .5 - x) ** 2 + (yy[s] + .5 - y) ** 2) / (2 * 1.3 ** 2)))
    return out


def light(p): return (p.astype(np.float32) - 60) / 60


def fold_runs(fold, test):
    names, _, _ = bf.load(); f = dict(zip(names, bf.fold_of(names))); return [r for r in matched() if (f[r["run"]] == fold) == test]


def train(fold, minutes):
    import torch
    torch.set_num_threads(1); torch.manual_seed(fold); rng = np.random.default_rng(fold); ok = inside()[1::2, 1::2]; P, T = [], []
    for r in fold_runs(fold, False):
        pic, hd = np.load(CUT / f"{r['run']}.npy", mmap_mode="r"), heads(r)
        for k in np.linspace(4, len(hd) - 5, 50).astype(int): P.append(np.array(pic[k, 0])); T.append(heat(hd[k], *ok.shape))
    P, T = np.stack(P), np.stack(T); net = make_eye(); opt = torch.optim.Adam(net.parameters(), 3e-3); start = time.time(); L = []
    while (done := (time.time() - start) / (60 * minutes)) < 1:
        for g in opt.param_groups: g["lr"] = 3e-3 * (.03 + .97 * (1 + np.cos(np.pi * done)) / 2)
        a, b, w = [], [], []
        for i in rng.integers(len(P), size=8):
            y, x = rng.integers(0, P.shape[1] // 2 - 64 + 1), rng.integers(0, P.shape[2] // 2 - 80 + 1); s, q = np.s_[2 * y:2 * y + 128, 2 * x:2 * x + 160], np.s_[y:y + 64, x:x + 80]; p, t, m = light(P[i][s]) * rng.uniform(.7, 1.4), T[i][q], ok[q]
            if rng.random() < .5: p, t, m = p[:, ::-1], t[:, ::-1], m[:, ::-1]
            if rng.random() < .5: p, t, m = p[::-1], t[::-1], m[::-1]
            a.append(p.copy()); b.append(t.copy()); w.append(m.copy())
        t = torch.from_numpy(np.stack(b)); z = net(torch.from_numpy(np.stack(a)).float()[:, None])[:, 0]
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(z, t, reduction="none") * (1 + 6 * t) * torch.from_numpy(np.stack(w))).mean(); opt.zero_grad(); loss.backward(); opt.step(); L.append(loss.item())
    OUT.mkdir(parents=True, exist_ok=True); torch.save(net.state_dict(), OUT / f"fold{fold}.pt"); print(f"eye {fold}: {len(P)} pictures, {len(L)} steps, loss {np.mean(L[:30]):.3f} -> {np.mean(L[-30:]):.3f}", flush=True)


def peaks(z, level=.35):
    """Heat map -> head pixels in the cut picture (a head = highest point within 2 pixels)."""
    y, x = np.nonzero((z == cv2.dilate(z, np.ones((5, 5)))) & (z > level)); return np.c_[x + .5, y + .5] * 2


def look(net, now, before, seconds, ok):
    """Two pictures -> people as (x, y, speed x, speed y) in metres. Movement = Farneback flow (as in M5) at each head."""
    import torch
    with torch.no_grad(): z = torch.sigmoid(net(torch.from_numpy(light(now))[None, None])[0, 0]).numpy()
    p = peaks(z); p = p[ok[np.clip(p[:, 1], 0, ok.shape[0] - 1).astype(int), np.clip(p[:, 0], 0, ok.shape[1] - 1).astype(int)]]
    if not len(p): return np.zeros((0, 4))
    f = cv2.calcOpticalFlowFarneback(now, before, None, .5, 4, 15, 3, 5, 1.2, 0); f = cv2.blur(f, (7, 7)); i = p.astype(int); old = p + f[i[:, 1], i[:, 0]]
    a, b = (to_floor(q * HALF + [X[0], Y[0]]) for q in (p, old)); return np.c_[a, (a - b) / seconds]


def pairs(real, found, reach=.25):
    """One detection per real head, nearest pairs first, at most `reach` metres apart. -> number of pairs"""
    if not len(real) or not len(found): return 0
    d = np.sqrt(((real[:, None] - found[None]) ** 2).sum(-1)); i, j = np.nonzero(d <= reach); a, b, n = set(), set(), 0
    for k in np.argsort(d[i, j]):
        if i[k] not in a and j[k] not in b: a.add(i[k]); b.add(j[k]); n += 1
    return n


def shift_of(run):
    """behaviour.py centres every scene in its 16 x 9 m picture: the same shift for the eye."""
    q = rows_of(run)[:, 2:]; return np.array(bh.VIEW) / 2 - (np.percentile(q, .5, 0) + np.percentile(q, 99.5, 0)) / 2


def read(fold):
    import torch
    torch.set_num_threads(1); cv2.setNumThreads(1); net = make_eye(); net.load_state_dict(torch.load(OUT / f"fold{fold}.pt", weights_only=True)); net.eval(); ok = inside()
    for r in fold_runs(fold, True):
        pic = np.load(CUT / f"{r['run']}.npy", mmap_mode="r"); sec = round(5 / r["rate"]) * r["rate"] / 25; s = shift_of(r["run"]); found = [look(net, np.array(p[0]), np.array(p[1]), sec, ok) for p in pic]
        hd = heads(r); g = lambda q: ok[np.clip(q[:, 1], 0, ok.shape[0] - 1).astype(int), np.clip(q[:, 0], 0, ok.shape[1] - 1).astype(int)]
        real = [to_floor(q[g(q)] * HALF + [X[0], Y[0]]) for q in hd]; hit = sum(pairs(a, b[:, :2]) for a, b in zip(real[::5], found[::5])); tot, det = sum(map(len, real[::5])), sum(map(len, found[::5]))
        moved = [np.c_[q[:, :2] + s, q[:, 2:]] for q in found]; np.savez_compressed(OUT / f"seen_{r['run']}.npz", maps=bh.make_maps(moved), found=[len(q) for q in found], real=[len(q) for q in real], hit=hit, tot=tot, det=det)
        print(f"{r['run']:18} real {np.mean([len(q) for q in real]):6.1f}  found {np.mean([len(q) for q in found]):6.1f}  heads found {hit / tot:.0%}  detections that are right {hit / det:.0%}", flush=True)


def report():
    """The same behaviour forecast as before, but its only input is the video."""
    import torch
    torch.set_flush_denormal(True); torch.set_num_threads(4); names, maps, y = bf.load(); f = bf.fold_of(names); rows = []; z = [np.load(OUT / f"seen_{r['run']}.npz") for r in matched()]
    real, found = np.concatenate([q["real"] for q in z]), np.concatenate([q["found"] for q in z]); hit, tot, det = (sum(int(q[k]) for q in z) for k in ("hit", "tot", "det"))
    print(f"UNSEEN videos, straight-down camera, people wear light caps: {len(z)} runs, {len(real) / bh.RATE / 60:.0f} minutes. One detection per head, at most 25 cm away.")
    print(f"heads found {hit / tot:.1%}, detections that are right {hit / det:.1%}; people per picture: real {real.mean():.1f}, found {found.mean():.1f}, average counting error {abs(real - found).mean():.1f}")
    for k in range(bf.FOLDS):
        runs = fold_runs(k, True)
        if not runs: continue
        net = bf.make_net(); net.load_state_dict(torch.load(bf.OUT / f"v2_fold{k}.pt", weights_only=True)); line = bf.fit_simple(names, maps, y, k)
        for r in runs:
            i = names.index(r["run"]); seen = np.load(OUT / f"seen_{r['run']}.npz")["maps"]; n = min(len(seen), len(y[i])); e = bf.ends(n); x, t = bf.cut(maps[i][:n], y[i], e); v, _ = bf.cut(seen[:n], y[i], e)
            keep = ~(y[i][e] | y[i][e - 1])[:, None].repeat(3, 1) & (bf.simple_numbers(x)[..., 0] >= 5)[:, None, None]
            rows.append((t > .5, keep, bf.predict(net, x, line), bf.predict(net, v, line), torch.sigmoid(line(v)).numpy()))
    print("\nWill an area that is still calm (5 or more people in it) turn on in 3 / 5 / 10 s?   AUC (0.5 = guessing) | average precision")
    for b, name in enumerate(bh.BEHAVIOURS):
        print(name.upper())
        for m, title in ((2, "ConvLSTM, exact positions"), (3, "ConvLSTM, VIDEO ONLY"), (4, "simple method, VIDEO ONLY")):
            q = [(np.concatenate([w[m][:, h, b][w[1][:, h, b]] for w in rows]), np.concatenate([w[0][:, h, b][w[1][:, h, b]] for w in rows])) for h in range(3)]
            print(f"  {title:28}" + "".join(f"{bf.auc(*u):>8.3f}" for u in q) + "   |" + "".join(f"{bf.average_precision(*u):>8.3f}" for u in q))



def clip(run, start, stop, ahead=1, level=.5):
    """Short demo film. Orange = the forecast from video only says 'congested in 5 s'; red line = congested right now (recorded truth)."""
    import torch
    names, maps, y = bf.load(); i = names.index(run); k = int(bf.fold_of(names)[i]); net = bf.make_net(); net.load_state_dict(torch.load(bf.OUT / f"v2_fold{k}.pt", weights_only=True)); line = bf.fit_simple(names, maps, y, k)
    seen, pic, s = np.load(OUT / f"seen_{run}.npz")["maps"], np.load(CUT / f"{run}.npy", mmap_mode="r"), shift_of(run); e = np.arange(start * bh.RATE, stop * bh.RATE)
    p = bf.predict(net, np.stack([seen[q - bf.MEMORY + 1:q + 1] for q in e]), line)[:, ahead, 0]
    film = cv2.VideoWriter(str(BASE / f"forecast_{run}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 4, (1100, 464)); mid = lambda by, bx: ((to_picture(np.array([[bx + a, by + b] for a, b in ((1, 1), (2, 1), (2, 2), (1, 2))], float) - s) - [X[0], Y[0]])).astype(int)
    for q, w in zip(e, p):
        im = cv2.cvtColor(cv2.resize(np.minimum(pic[q, 0] * 1.5, 255).astype(np.uint8), (1100, 384)), cv2.COLOR_GRAY2BGR); top = im.copy()
        for by, bx in zip(*np.nonzero(w >= level)): cv2.fillPoly(top, [mid(by, bx)], (0, 150, 255))
        im = cv2.addWeighted(top, .4, im, .6, 0)
        for by, bx in zip(*np.nonzero(y[i][q, 0])): cv2.polylines(im, [mid(by, bx)], True, (0, 0, 255), 2)
        out = np.full((464, 1100, 3), 30, np.uint8); out[80:] = im
        cv2.putText(out, f"{q / bh.RATE:5.1f} s   orange: ConvLSTM expects congestion in {bf.HORIZONS[ahead]} s (video only)", (15, 32), 0, .65, (0, 180, 255), 2); cv2.putText(out, "red line: congested now (recorded).   Staged experiment, Forschungszentrum Juelich, CC BY 4.0", (15, 64), 0, .6, (90, 90, 255), 1); film.write(out)
    film.release(); print("written", BASE / f"forecast_{run}.mp4", "| first orange", next((float(q / 2) for q, w in zip(e, p) if (w >= level).any()), None), "s | first red", next((float(q / 2) for q in e if y[i][q, 0].any()), None), "s")



if __name__ == "__main__":
    q = argparse.ArgumentParser(); q.add_argument("what", choices=["calibrate", "frames", "train", "read", "report", "clip"]); q.add_argument("--fold", type=int, default=0); q.add_argument("--run", default="bi_corr_400_b_04"); q.add_argument("--start", type=int, default=25); q.add_argument("--stop", type=int, default=75); q.add_argument("--minutes", type=float, default=4); a = q.parse_args()
    if a.what == "calibrate":
        with Pool(3) as p: out = p.map(match, sorted(f.stem for f in VIDEO.glob("*.mp4")), chunksize=1)
        CAL.write_text(json.dumps(dict(lens=LENS, runs=out), indent=1)); print(*out, sep="\n")
    elif a.what == "frames":
        with Pool(3) as p:
            for x in p.imap(cut_run, matched()): print(*x, flush=True)
    elif a.what == "train": train(a.fold, a.minutes)
    elif a.what == "read": read(a.fold)
    elif a.what == "report": report()
    else: clip(a.run, a.start, a.stop)
