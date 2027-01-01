"""Can a ConvLSTM say 3, 5 and 10 s EARLY where congestion, opposing flow and standstill will be? Real people, Juelich experiments.

  python behaviour_forecast.py prepare            position files -> maps and labels (data/juelich/behaviour.npz)
  python behaviour_forecast.py train --fold 0     trains without the runs of that fold
  python behaviour_forecast.py report             scores on the held-back runs, against simple methods

Input: 8 s of the pipeline's three maps. Output: per 3x3 block of cells, the chance that the behaviour is on in 3, 5, 10 s.
Version 2: the ConvLSTM starts from the answer of the simple method and learns only the correction.
LIMITS: staged experiments, filmed from above, positions measured by the archive (not YOLO), test runs are in the same halls.
"""
from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend-m8-convlstm"))
from m8_convlstm import behaviour as bh  # noqa: E402

SETS, STORE, OUT = ROOT / "data/juelich/sets/traj", ROOT / "data/juelich/behaviour.npz", ROOT / "data/models/behaviour"
MEMORY, HORIZONS, FOLDS, FLOW = 16, (3, 5, 10), 5, 100.0      # memory in steps (8 s), horizons in seconds
KINDS = len(bh.BEHAVIOURS)
MISS = 0.44                                                   # share of people our YOLO missed on the Mall pictures


def one_run(job):
    path, fps, swap = job; past, label = bh.moments(bh.load_run(path, fps, swap)); rng = np.random.default_rng(0)
    return bh.make_maps(past), bh.make_maps([q[rng.random(len(q)) > MISS] for q in past]), bh.labels(bh.block_numbers(label))


def prepare():
    jobs = [(p, 16. if "2009" in str(p) or "ring_" in p.name else 25., "2009" in str(p)) for p in sorted(SETS.rglob("*.txt")) if "PHASE" not in p.name or "ring_" in p.name]
    with Pool(4) as pool: done = pool.map(one_run, jobs, chunksize=1)
    out = {"names": np.array([j[0].stem for j in jobs])}
    for i, (m, s, y) in enumerate(done): out |= {f"maps{i}": m, f"missed{i}": s, f"labels{i}": y}
    np.savez_compressed(STORE, **out); print(len(jobs), "runs,", sum(len(d[0]) for d in done) / bh.RATE / 60, "minutes")


def load(which="maps"):
    with np.load(STORE) as z: names = list(z["names"]); return names, [z[f"{which}{i}"] for i in range(len(names))], [z[f"labels{i}"] for i in range(len(names))]


def fold_of(names):
    """Spread every experiment over the folds. A run is never in training and test of the same fold."""
    seen, out = {}, []
    for n in names: kind = n.split("_")[0].split("-")[0]; out.append(seen.get(kind, 0) % FOLDS); seen[kind] = seen.get(kind, 0) + 1
    return np.array(out)


def ends(n): return np.arange(MEMORY - 1, n - HORIZONS[-1] * bh.RATE)


def cut(maps, y, e):
    return np.stack([maps[i - MEMORY + 1:i + 1] for i in e]), np.stack([y[e + h * bh.RATE] for h in HORIZONS], 1).astype(np.float32)


def make_net(hidden=16):
    import torch
    from torch import nn
    from m8_convlstm.model import ConvLSTMCell

    class Net(nn.Module):
        def __init__(self, hidden):
            super().__init__(); self.a, self.b = ConvLSTMCell(3, hidden), ConvLSTMCell(hidden, hidden)
            self.out = nn.Sequential(nn.Conv2d(hidden + 3, 32, 3), nn.ReLU(), nn.Dropout2d(.1), nn.Conv2d(32, KINDS * len(HORIZONS), 1))   # 9x16 -> 7x14 blocks

            nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)      # start exactly at the simple method

        def forward(self, x, simple):
            x = torch.cat([x[:, :, :1], x[:, :, 1:] * FLOW], 2); z = x.new_zeros(len(x), self.a.hidden, *x.shape[-2:]); s, q = (z, z), (z, z)
            for t in range(x.shape[1]): s = self.a(x[:, t], s); q = self.b(s[0], q)
            return self.out(torch.cat([q[0], x[:, -1]], 1)).view(len(x), len(HORIZONS), KINDS, 7, 14) + simple
    return Net(hidden)


def predict(net, x, line):
    import torch
    net.eval()
    with torch.no_grad(): return np.concatenate([torch.sigmoid(net(torch.from_numpy(x[i:i + 64]), line(x[i:i + 64]))).numpy() for i in range(0, len(x), 64)])


def train(fold, steps):
    import torch
    torch.set_flush_denormal(True)      # near-zero map values make a CPU many times slower
    torch.set_num_threads(1); torch.manual_seed(fold); rng = np.random.default_rng(fold); names, maps, y = load(); f = fold_of(names)
    parts = [cut(maps[i], y[i], ends(len(maps[i]))) for i in range(len(names)) if f[i] != fold]; x, t = (np.concatenate(p) for p in zip(*parts))
    calm = 1 - .8 * np.stack([y_now for i in range(len(names)) if f[i] != fold for y_now in y[i][ends(len(maps[i]))]])     # areas already 'on' count less
    line = fit_simple(names, maps, y, fold); net = make_net(); opt = torch.optim.Adam(net.parameters(), 2e-3, weight_decay=1e-5); start = time.time(); losses = []
    for s in range(steps):
        for g in opt.param_groups: g["lr"] = 2e-3 * (.03 + .97 * (1 + np.cos(np.pi * s / steps)) / 2)
        i = rng.integers(len(x), size=24); a, b, w = x[i].copy(), t[i], calm[i]
        if rng.random() < .5: a, b = a[..., ::-1].copy(), b[..., ::-1].copy(); w = w[..., ::-1].copy(); a[:, :, 1] *= -1
        if rng.random() < .5: a, b = a[..., ::-1, :].copy(), b[..., ::-1, :].copy(); w = w[..., ::-1, :].copy(); a[:, :, 2] *= -1
        if rng.random() < .5: a[:, :, 0] *= rng.uniform(.5, 1)               # a detector that misses people
        net.train(); loss = torch.nn.functional.binary_cross_entropy_with_logits(net(torch.from_numpy(a), line(a)), torch.from_numpy(b), weight=torch.from_numpy(w[:, None]).float())
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); losses.append(loss.item())
    OUT.mkdir(parents=True, exist_ok=True); torch.save(net.state_dict(), OUT / f"v2_fold{fold}.pt")
    print(f"fold {fold}: {len(x)} windows, {steps} steps, {time.time() - start:.0f} s, loss {np.mean(losses[:50]):.3f} -> {np.mean(losses[-50:]):.3f}", flush=True)


def simple_numbers(x):
    """Hand-made numbers of every block for the simple method. x (N, T, 3, 9, 16) -> (N, 7, 14, numbers)"""
    view = np.lib.stride_tricks.sliding_window_view; box = lambda a: view(a, (3, 3), (-2, -1)).sum((-1, -2))
    d, u, v = x[:, :, 0], x[:, :, 1] * FLOW * 16 / 9, x[:, :, 2] * FLOW
    now, old = slice(-3, None), slice(-11, -8); people = lambda s: box(d[:, s].mean(1)); speed = lambda s: box((d * np.hypot(u, v))[:, s].mean(1)) / (people(s) + .5)
    wide = view(np.pad(d[:, now].mean(1), ((0, 0), (1, 1), (1, 1))), (5, 5), (-2, -1)).sum((-1, -2)); total = np.broadcast_to(d[:, now].mean(1).sum((1, 2))[:, None, None], wide.shape)
    n, s = people(now), speed(now); mix = 1 - np.hypot(box((d * u)[:, now].mean(1)), box((d * v)[:, now].mean(1))) / (box((d * np.hypot(u, v))[:, now].mean(1)) + 1e-3)
    grow = total - d[:, old].mean(1).sum((1, 2))[:, None, None]
    return np.stack([n, s, n * s, n - people(old), s - speed(old), wide - n, total, grow, mix, mix * n, n ** 2, s ** 2], -1)


def fit_simple(names, maps, y, fold):
    """Logistic regression on the numbers above, one per horizon and behaviour (trained on the same runs)."""
    import torch
    f = fold_of(names); p = [cut(maps[i], y[i], ends(len(maps[i]))[::3]) for i in range(len(names)) if f[i] != fold]
    return fit_line(*(np.concatenate(q) for q in zip(*p)))


def fit_line(x, t):
    import torch
    torch.manual_seed(0)
    a = simple_numbers(x).reshape(-1, 12); m, s = a.mean(0), a.std(0) + 1e-6; a = torch.from_numpy((a - m) / s).float(); t = torch.from_numpy(t.transpose(0, 3, 4, 1, 2).reshape(-1, KINDS * len(HORIZONS)))
    line = torch.nn.Linear(12, KINDS * len(HORIZONS)); opt = torch.optim.LBFGS(line.parameters(), max_iter=80)
    def step(): opt.zero_grad(); l = torch.nn.functional.binary_cross_entropy_with_logits(line(a), t); l.backward(); return l
    opt.step(step)
    def use(q):
        with torch.no_grad(): return line(torch.from_numpy((simple_numbers(q) - m) / s).float()).view(len(q), 7, 14, len(HORIZONS), KINDS).permute(0, 3, 4, 1, 2)     # logits
    return use


def auc(score, truth):
    """Chance that a random 'yes' gets a higher score than a random 'no'. 0.5 = guessing."""
    _, inv, count = np.unique(score, return_inverse=True, return_counts=True); rank = (np.cumsum(count) - (count - 1) / 2)[inv]; p = truth.sum(); q = len(truth) - p
    return float((rank[truth].sum() - p * (p + 1) / 2) / (p * q)) if p and q else float("nan")


def average_precision(score, truth):
    o = np.argsort(-score, kind="stable"); t = truth[o]; return float((np.cumsum(t) / np.arange(1, len(t) + 1))[t].mean()) if t.any() else float("nan")


def first_start(y, calm=2 * bh.RATE):
    """Step where the behaviour first appears anywhere, if the run was free of it before; None if it never does, -1 if already on."""
    on = y.any((1, 2)); k = np.flatnonzero(on); return None if not len(k) else (int(k[0]) if k[0] >= MEMORY + calm else -1)


def warning(score, e, start, level):
    """score: highest block score per window. -> (seconds the alarm was already on without a break when it started, wrong s, quiet s)

    Wrong = alarm more than 20 s before the start, or at any time in a run where it never starts."""
    on = score >= level; on &= np.r_[False, on[:-1]]
    quiet = np.ones(len(e), bool) if start is None else e < start - 20 * bh.RATE; lead = None
    if start is not None:
        w = on[e < start]; lead = 0
        while lead < len(w) and w[-1 - lead]: lead += 1
        lead /= bh.RATE
    return lead, (on & quiet).sum() / bh.RATE, quiet.sum() / bh.RATE


def report():
    import torch
    torch.set_flush_denormal(True); torch.set_num_threads(2); names, maps, y = load(); _, missed, _ = load("missed"); f = fold_of(names); methods = {"ConvLSTM": [], "simple (12 numbers)": [], "crowded now": [], "ConvLSTM, 44 % missed": []}; T, E, calm = [], [], []
    for k in range(FOLDS):
        net = make_net(); net.load_state_dict(torch.load(OUT / f"v2_fold{k}.pt", weights_only=True)); line = fit_simple(names, maps, y, k)
        for i in np.flatnonzero(f == k):
            e = ends(len(maps[i])); x, t = cut(maps[i], y[i], e); q, _ = cut(missed[i], y[i], e); n = simple_numbers(x)[..., 0]
            methods["ConvLSTM"].append(predict(net, x, line)); methods["simple (12 numbers)"].append(torch.sigmoid(line(x)).numpy()); methods["crowded now"].append(np.broadcast_to(n[:, None, None], t.shape)); methods["ConvLSTM, 44 % missed"].append(predict(net, q, line))
            T.append(t > .5); E.append((i, e)); calm.append(~(y[i][e] | y[i][e - 1])[:, None].repeat(3, 1))
    print(f"REAL people in STAGED experiments (Juelich), {len(names)} runs, {sum(map(len, maps)) / bh.RATE / 60:.0f} minutes, every run tested by a model that never saw it.\nPositions come from the archive, not from YOLO. '44 % missed' removes 44 % of the people at random (simulated misses).")
    t, c = np.concatenate(T), np.concatenate(calm)
    for title, c in (("every area, also empty floor (easy)", c), ("only areas that already hold 5 or more people (the fair test)", c & (np.concatenate(methods["crowded now"]) >= 5))):
      for b, name in enumerate(bh.BEHAVIOURS):
          print(f"\n{name.upper()}: areas where it is NOT happening now; will it be on in 3 / 5 / 10 s?   AUC (0.5 = guessing) | average precision\n  {title}")
          print(f"{'':25}" + " share that turn on: " + "  ".join(f"{t[:, h, b][c[:, h, b]].mean():.1%}" for h in range(3)))
          for m, s in methods.items():
              s = np.concatenate(s); r = [(s[:, h, b][c[:, h, b]], t[:, h, b][c[:, h, b]]) for h in range(3)]
              print(f"{m:25}" + "".join(f"{auc(*q):>8.3f}" for q in r) + "   |" + "".join(f"{average_precision(*q):>8.3f}" for q in r))
    b = 0; S = [first_start(y[i][:, b]) for i, _ in E]; use = [j for j, s in enumerate(S) if s != -1]
    print(f"\nCONGESTION, whole scene: warning before it first appears anywhere. {sum(S[j] is not None for j in use)} runs where it starts later, {sum(S[j] is None for j in use)} runs where it never starts.\nThe alarm level for each run is chosen on the OTHER runs (wrongly on in at most 10 % of their quiet time).")
    print(f"{'method (looks ahead)':33}{'>=3 s':>7}{'>=5 s':>7}{'>=10 s':>8}{'typical':>9}{'wrongly on':>12}   each run (s)")
    for m, s in methods.items():
        for h in range(3):
            peak = [s[j][:, h, b].max((1, 2)) for j in use]; grid = np.quantile(np.concatenate(peak), np.linspace(0, 1, 201)); R = [[warning(p, E[j][1], S[j], l) for l in grid] for p, j in zip(peak, use)]; L, F, Q = [], 0, 0
            for a in range(len(use)):
                o = [r for r in range(len(use)) if r != a]; good = [(np.mean([min(R[r][g][0], 10) for r in o if R[r][g][0] is not None]), g) for g in range(len(grid)) if sum(R[r][g][1] for r in o) <= .1 * sum(R[r][g][2] for r in o)]
                l, w, q = R[a][max(good)[1]]; F += w; Q += q
                if l is not None: L.append(l)
            L = np.array(L); print(f"{m + f' ({HORIZONS[h]} s)':33}{(L >= 3).mean():>7.0%}{(L >= 5).mean():>7.0%}{(L >= 10).mean():>8.0%}{np.median(L):>7.1f} s{F / Q:>12.0%}   " + " ".join(f"{v:.0f}" for v in L))
    short = dict(zip(methods, ("net", "simple", "crowded", "missed")))
    np.savez_compressed(OUT / "tested.npz", **{f"{short[m]}{E[j][0]}": v[j].astype(np.float32) for m, v in methods.items() for j in range(len(E))}, **{f"truth{E[j][0]}": T[j] for j in range(len(E))}, **{f"calm{E[j][0]}": calm[j] for j in range(len(E))})


def draw_again(a, b, truth, rng, times=300):
    """a, b, truth: lists with one array per RUN. Draws whole runs again and again. -> 95 % range of AUC(a) - AUC(b), share of draws where a wins"""
    d = []
    while len(d) < times:
        i = rng.integers(len(a), size=len(a)); t = np.concatenate([truth[k] for k in i])
        if t.any() and not t.all(): d.append(auc(np.concatenate([a[k] for k in i]), t) - auc(np.concatenate([b[k] for k in i]), t))
    return np.percentile(d, [2.5, 97.5]), np.mean(np.array(d) > 0)


def luck():
    """Is ConvLSTM > simple method just luck of these runs? Areas with 5 or more people, calm now."""
    z = np.load(OUT / "tested.npz"); n = sum(k.startswith("truth") for k in z.files); rng = np.random.default_rng(0); keep = [z[f"calm{i}"] & (z[f"crowded{i}"] >= 5) for i in range(n)]
    print("ConvLSTM minus simple method (AUC). Whole runs are drawn again 300 times; a range above 0 means: not explained by the luck of which runs we have.")
    for b, name in enumerate(bh.BEHAVIOURS):
        for h, sec in enumerate(HORIZONS):
            pick = lambda k: [z[f"{k}{i}"][:, h, b][keep[i][:, h, b]] for i in range(n)]; a, c, t = pick("net"), pick("simple"), pick("truth"); r, w = draw_again(a, c, t, rng)
            print(f"{name:14}{sec:>3} s   {auc(np.concatenate(a), np.concatenate(t)) - auc(np.concatenate(c), np.concatenate(t)):+.3f}   range {r[0]:+.3f} to {r[1]:+.3f}   better in {w:.0%} of the draws", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser(); q.add_argument("what", choices=["prepare", "train", "report", "luck"]); q.add_argument("--fold", type=int, default=0); q.add_argument("--steps", type=int, default=1200); a = q.parse_args()
    prepare() if a.what == "prepare" else train(a.fold, a.steps) if a.what == "train" else luck() if a.what == "luck" else report()
