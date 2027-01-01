"""Does training on SIMULATED crowds help on REAL people, in a PLACE the model has never seen? Seven behaviours, all labels measured from positions.

  python simulated_training.py prepare --data real | simulated     positions -> maps and labels, each seen from straight above AND by a random tilted camera
  python simulated_training.py count                               how often each behaviour happens
  python simulated_training.py train --fold k --mode real|mixed    never sees the real place(s) of that fold
  python simulated_training.py train --mode simulated              never sees a real person
  python simulated_training.py report --fold k, then total, then unseen

LIMITS: staged experiments and drills with known positions (not YOLO); the tilted camera is calculated, people do not hide each other.
"""
from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import behaviour_forecast as bf  # noqa: E402

bh = bf.bh; ROOT = bf.ROOT; MORE = ROOT / "data/juelich/more"
RUNS, OUT = ROOT / "data/simulated_behaviours/runs", ROOT / "data/models/behaviour7"
STORE = {"simulated": ROOT / "data/simulated_behaviours/maps.npz", "real": ROOT / "data/juelich/behaviour7.npz"}
bf.KINDS = len(bh.ALL)
PLACES = ("corridor", "crossing", "entrance", "drills", "oval")           # one fold each: tested by a model that never saw it
OLD = {"bi": "corridor", "entrance": "crossing", "ao": "entrance", "ring": "oval"}      # recordings we already had (2013 entrances go with the 2013 crossing)


def centred(r):
    r[:, 2:] += np.array(bh.VIEW) / 2 - (np.percentile(r[:, 2:], .5, 0) + np.percentile(r[:, 2:], 99.5, 0)) / 2; r[:, 1] -= r[:, 1].min()
    return r[np.lexsort((r[:, 1], r[:, 0]))]


def read_plain(path, fps):
    r = np.loadtxt(path, comments="#", usecols=(0, 1, 2, 3)); r[:, 1] /= fps
    if np.abs(r[:, 2:]).max() > 50: r[:, 2:] /= 100                        # some files are in centimetres
    return centred(r)


def read_drill(folder):
    return centred(np.concatenate([np.c_[np.full(len(a), i), a[:, 2] / 50, a[:, :2]] for i, a in enumerate(np.loadtxt(f, ndmin=2) for f in sorted(folder.glob("*.dat")))]))


def real_jobs():
    jobs = [(OLD[p.stem.split("_")[0].split("-")[0]], p.stem, "old", p) for p in sorted(bf.SETS.rglob("*.txt")) if "PHASE" not in p.name or "ring_" in p.name]
    jobs += [("crossing", p.stem, 16., p) for p in sorted((MORE / "crossing").glob("*.txt"))]
    jobs += [("entrance", d + "_" + p.stem, 25., p) for d in ("entrance", "school") for p in sorted((MORE / d).glob("*.txt"))]
    jobs += [("drills", p.name, "drill", p) for p in sorted((MORE / "drills/Trajectories").iterdir()) if p.is_dir()]
    return jobs + [("oval", p.stem, 25., p) for d in ("oval_left", "oval_right") for p in sorted((MORE / d).glob("*.txt"))]


def one(job):
    k, place, name, how, path = job
    if how == "simulated":
        with np.load(path) as z: r = z["rows"].astype(float)
        r[:, 1] /= 5; r = r[np.lexsort((r[:, 1], r[:, 0]))]
    elif how == "old": r = bh.load_run(path, 16. if "2009" in str(path) or "ring_" in path.name else 25., "2009" in str(path))
    else: r = read_drill(path) if how == "drill" else read_plain(path, how)
    people = len(np.unique(r[:, 0])); out = []
    for see in (None, bh.tilted_camera(np.random.default_rng(k))):
        past, label = bh.views(r, see)
        if len(past) < bf.MEMORY + 2 * bf.HORIZONS[-1] + 2: continue
        out.append((bh.make_maps(past).astype(np.float16), bh.all_labels(bh.block_numbers(label)), see is not None))
    return place, name, people, out


def prepare(what):
    jobs = [("simulated", p.stem, "simulated", p) for p in sorted(RUNS.glob("*.npz"))] if what == "simulated" else real_jobs()
    with Pool(4) as pool: done = pool.map(one, [(k, *j) for k, j in enumerate(jobs)], chunksize=2)
    done = [d for d in done if d[2] >= (16 if d[0] == "oval" else 1)]                          # oval walks with fewer than 16 people are nearly empty
    flat = [(place, name, tilt, m, y) for place, name, _, out in done for m, y, tilt in out]; length = np.array([len(f[3]) for f in flat])
    np.savez_compressed(STORE[what], place=np.array([f[0] for f in flat]), name=np.array([f[1] for f in flat]), tilt=np.array([f[2] for f in flat]), length=length,
                        maps=np.concatenate([f[3] for f in flat]), labels=np.concatenate([f[4] for f in flat]))
    print(what, len(done), "recordings,", len(flat), "camera views,", round(length[~np.array([f[2] for f in flat])].sum() / bh.RATE / 60), "minutes of crowd", flush=True)


unpack_to = None                     # another folder for the unpacked files (on Kaggle the data folder is read-only)


def unpack(what):
    """The two big arrays as plain files next to the store. -> their paths"""
    out = [(unpack_to or STORE[what].parent) / f"{STORE[what].stem}_{k}.npy" for k in ("maps", "labels")]
    if not all(f.exists() and f.stat().st_mtime >= STORE[what].stat().st_mtime for f in out):
        with np.load(STORE[what]) as z:
            for f, k in zip(out, ("maps", "labels")): np.save(f, z[k])
    return out


class Data:
    """All runs behind each other; a window is (run, last step seen)."""
    def __init__(self, what):
        with np.load(STORE[what]) as z: self.place, self.name, self.tilt, self.length = (z[k] for k in ("place", "name", "tilt", "length"))
        self.maps, self.y = (np.load(f, mmap_mode="r") for f in unpack(what))       # read from disk when needed: several trainings share the memory
        self.start = np.r_[0, np.cumsum(self.length)[:-1]]; self.use = self.length >= bf.MEMORY + bf.HORIZONS[-1] * bh.RATE + 1
        self.test = np.array([int(n[-4:]) // 8 % 6 == 0 for n in self.name]) if what == "simulated" else None

    def ends(self, i): return self.start[i] + bf.ends(self.length[i])

    def cut(self, e):
        x = np.stack([self.maps[k - bf.MEMORY + 1:k + 1] for k in e]).astype(np.float32)
        return x, np.stack([self.y[e + h * bh.RATE] for h in bf.HORIZONS], 1).astype(np.float32), (1 - .8 * self.y[e]).astype(np.float32)


def sampler(data, runs, rng):
    """Every place counts the same, then every run, then every moment."""
    groups = [[i for i in runs if data.place[i] == p] for p in sorted(set(data.place[runs]))]
    def draw(n):
        g = [groups[k] for k in rng.integers(len(groups), size=n)]; return np.array([rng.choice(data.ends(a[rng.integers(len(a))])) for a in g])
    return draw


def sources(mode, fold):
    """-> list of (data, runs the mode may learn from)"""
    out = []
    if mode != "simulated": d = Data("real"); out.append((d, np.flatnonzero((d.place != PLACES[fold]) & d.use)))
    if mode != "real": d = Data("simulated"); out.append((d, np.flatnonzero(~d.test & d.use)))
    return out


def line_for(src, seed):
    rng = np.random.default_rng(seed); got = [d.cut(sampler(d, r, rng)(4000 // len(src))) for d, r in src]; return bf.fit_line(*(np.concatenate([g[k] for g in got]) for k in (0, 1)))


def train(fold, mode, steps):
    import torch
    torch.set_flush_denormal(True); torch.set_num_threads(1); torch.manual_seed(fold); rng = np.random.default_rng(fold); src = sources(mode, fold); line = line_for(src, fold)
    draws = [(d, sampler(d, r, rng)) for d, r in src]; net = bf.make_net(); opt = torch.optim.Adam(net.parameters(), 2e-3, weight_decay=1e-5); start = time.time(); losses = []
    for s in range(steps):
        for g in opt.param_groups: g["lr"] = 2e-3 * (.03 + .97 * (1 + np.cos(np.pi * s / steps)) / 2)
        got = [d.cut(draw(24 // len(draws))) for d, draw in draws]; a, b, w = (np.concatenate([g[k] for g in got]) for k in range(3))
        if rng.random() < .5: a, b, w = a[..., ::-1].copy(), b[..., ::-1].copy(), w[..., ::-1].copy(); a[:, :, 1] *= -1
        if rng.random() < .5: a, b, w = a[..., ::-1, :].copy(), b[..., ::-1, :].copy(), w[..., ::-1, :].copy(); a[:, :, 2] *= -1
        if rng.random() < .5: a[:, :, 0] *= rng.uniform(.5, 1)
        net.train(); loss = torch.nn.functional.binary_cross_entropy_with_logits(net(torch.from_numpy(a), line(a)), torch.from_numpy(b), weight=torch.from_numpy(w[:, None]))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); losses.append(loss.item())
        if s % 200 == 199: print(mode, fold, s + 1, f"{time.time() - start:.0f} s, loss {np.mean(losses[-100:]):.4f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True); torch.save(net.state_dict(), OUT / f"{mode}_fold{fold}.pt")


def count():
    for what in ("simulated", "real"):
        d = Data(what)
        for p in sorted(set(d.place)):
            r = np.flatnonzero((d.place == p) & ~d.tilt); y = [d.y[d.start[i]:d.start[i] + d.length[i]].any((2, 3)) for i in r]; t = np.concatenate(y)
            print(f"{what + ' ' + p if what == 'real' else what:16}{len(r):>5} runs{len(t) / bh.RATE / 60:>6.0f} min | share of the time somewhere (runs): " + ", ".join(f"{n} {t[:, b].mean():.1%} ({sum(q[:, b].any() for q in y)})" for b, n in enumerate(bh.ALL)))


def judge(got, truth, calm, run, b, h):
    """Areas with 5 or more people where the behaviour is not on now. -> {method: (AUC, average precision)}, number of runs with a start"""
    c = calm[:, b]; t = truth[:, h, b][c]; starts = len(set(run[np.nonzero(truth[:, h, b] & c)[0]]))
    return ({m: (bf.auc(v[:, h, b][c], t), bf.average_precision(v[:, h, b][c], t)) for m, v in got.items()} if starts >= 3 and t.any() else None), starts, t.mean() if len(t) else 0.


def tested(data, runs, nets, every=2):
    import torch
    got, truth, calm, run = {m: [] for m in nets}, [], [], []
    for i in runs:
        x, t, _ = data.cut(data.ends(i)[::every]); e = data.ends(i)[::every]; now = data.y[e] | data.y[e - 1]; n = bf.simple_numbers(x)[..., 0]
        truth.append(t > .5); calm.append(~now & (n >= 5)[:, None]); run.append(np.full(len(x), i))
        for m, (net, line) in nets.items(): got[m].append((torch.sigmoid(line(x)).numpy() if net is None else bf.predict(net, x, line)).astype(np.float32))
    return {m: np.concatenate(v) for m, v in got.items()}, *(np.concatenate(q) for q in (truth, calm, run))


def methods(fold):
    import torch
    def net(mode, f): n = bf.make_net(); n.load_state_dict(torch.load(OUT / f"{mode}_fold{f}.pt", weights_only=True)); return n, line_for(sources(mode, f), f)
    real, mixed, sim = net("real", fold), net("mixed", fold), net("simulated", 0)
    return {"simple method, real only": (None, real[1]), "simple method, real + simulated": (None, mixed[1]), "ConvLSTM, real only": real, "ConvLSTM, simulated only": sim, "ConvLSTM, real + simulated": mixed}


def report(fold):
    """Scores one place and saves them; 'total' puts the places together."""
    import torch
    torch.set_flush_denormal(True); torch.set_num_threads(1); d = Data("real"); r = np.flatnonzero((d.place == PLACES[fold]) & d.use); got, truth, calm, run = tested(d, r, methods(fold))
    np.savez_compressed(OUT / f"tested{fold}.npz", truth=truth, calm=calm, run=run, tilt=d.tilt[run], **{f"m{k}": v for k, v in enumerate(got.values())}, names=np.array(list(got)))
    print("done", PLACES[fold], len(r), "views", flush=True)


def total():
    Z = [np.load(OUT / f"tested{k}.npz") for k in range(len(PLACES))]; names = list(Z[0]["names"]); Z = [{k: z[k] for k in z.files} for z in Z]
    print("REAL people, every PLACE tested by a model that never saw that place. AUC: 0.5 = guessing, 1.0 = perfect. Areas with 5 or more people where it is not on now.\nMean over the places where it really starts in 3 or more runs (each place counts the same).")
    for tilt, title in ((False, "CAMERA STRAIGHT ABOVE"), (True, "TILTED CAMERA (calculated)")):
        print(f"\n===== {title}")
        for b, name in enumerate(bh.ALL):
            rows = {m: [] for m in names}; where = []
            for h in range(3):
                each = []
                for k, z in enumerate(Z):
                    s = z["tilt"] == tilt; q, n, share = judge({m: z[f"m{i}"][s] for i, m in enumerate(names)}, z["truth"][s], z["calm"][s], z["run"][s], b, h)
                    if q: each.append(q); where.append(PLACES[k]) if h == 1 else None
                for m in names: rows[m].append((np.mean([q[m][0] for q in each]), np.mean([q[m][1] for q in each])) if each else (np.nan, np.nan))
            print(f"{name.upper()}: " + (", ".join(where) if where else "too few real starts, cannot be scored")); 
            if where:
                for m in names: print(f"  {m:34}" + "".join(f"{a:>7.3f}" for a, _ in rows[m]) + "   |" + "".join(f"{p:>7.3f}" for _, p in rows[m]) + "      (3 / 5 / 10 s: AUC | average precision)")
    rng = np.random.default_rng(0); i, j = names.index("ConvLSTM, real + simulated"), names.index("ConvLSTM, real only"); print("\n===== IS IT LUCK? 5 s ahead, both cameras: (real + simulated) minus (real only). Whole runs drawn again 200 times inside every place.")
    for b, name in enumerate(bh.ALL):
        use = []
        for k, z in enumerate(Z):
            c = z["calm"][:, b]; t = z["truth"][:, 1, b]
            if len(set(z["run"][np.nonzero(t & c)[0]])) >= 3: use.append([[(z[f"m{i}"][z["run"] == r, 1, b][c[z["run"] == r]], z[f"m{j}"][z["run"] == r, 1, b][c[z["run"] == r]], t[z["run"] == r][c[z["run"] == r]]) for r in np.unique(z["run"])], PLACES[k]])
        if not use: continue
        diff = []
        for _ in range(200):
            one_draw = []
            for runs, _p in use:
                q = [runs[a] for a in rng.integers(len(runs), size=len(runs))]; a, c, t = (np.concatenate([u[n] for u in q]) for n in range(3))
                if t.any(): keep = t | (rng.random(len(t)) < min(1, 40000 / len(t))); one_draw.append(bf.auc(a[keep], t[keep]) - bf.auc(c[keep], t[keep]))
            diff.append(np.mean(one_draw) if one_draw else np.nan)
        if np.isnan(diff).any(): print(f"  {name:22}too few real starts to say"); continue
        print(f"  {name:22}{np.mean(diff):+.3f}   range {np.percentile(diff, 2.5):+.3f} to {np.percentile(diff, 97.5):+.3f}   better in {np.mean(np.array(diff) > 0):.0%} of the draws", flush=True)


def simulated_report():
    import torch
    torch.set_num_threads(4); d = Data("simulated"); r = np.flatnonzero(d.test & d.use)[::3]; m = methods(0); got, truth, calm, run = tested(d, r, {"simple method": (None, m["ConvLSTM, simulated only"][1]), "ConvLSTM, simulated only": m["ConvLSTM, simulated only"]}, 8)
    print(f"\n===== UNSEEN SIMULATED scenes ({len(r)} views), 3 / 5 / 10 s. This says nothing about real crowds.")
    for b, name in enumerate(bh.ALL):
        q = [judge(got, truth, calm, run, b, h)[0] for h in range(3)]
        for k in got: print(f"  {name:22}{k:28}" + "".join(f"{v[k][0]:>7.3f}" if v else "      -" for v in q))


if __name__ == "__main__":
    q = argparse.ArgumentParser(); q.add_argument("what", choices=["prepare", "count", "train", "report", "total", "unseen"]); q.add_argument("--data", default="real"); q.add_argument("--fold", type=int, default=0); q.add_argument("--mode", default="real", choices=["real", "mixed", "simulated"]); q.add_argument("--steps", type=int, default=1600); a = q.parse_args()
    prepare(a.data) if a.what == "prepare" else count() if a.what == "count" else report(a.fold) if a.what == "report" else total() if a.what == "total" else simulated_report() if a.what == "unseen" else train(a.fold, a.mode, a.steps)
