"""Train the crowding forecast on SYNTHETIC crowds and compare it with simple guesses on runs it never saw.

  python backend-m8-convlstm\\scripts\\train_forecast.py prepare        (positions -> what the pipeline would see)
  python backend-m8-convlstm\\scripts\\train_forecast.py train --minutes 20
  python backend-m8-convlstm\\scripts\\train_forecast.py test
Runs are split by number: 70 % training, 15 % choosing, 15 % final test. Alarm levels are chosen on the middle part only.
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend-m8-convlstm"))
from m8_convlstm import forecast as fc  # noqa: E402

SIM, CACHE = ROOT / "data/simulated", ROOT / "data/simulated/seen"
MODEL = ROOT / "data/models/forecast_sim.pt"


def one(job):
    path, view = job; out = CACHE / f"{path.stem}_v{view}.npz"
    if not out.exists():
        seen, true, area = fc.render(path, np.random.default_rng(1000 * view + int(path.stem[4:])))
        np.savez_compressed(out, seen=seen.astype(np.float16), true=true.astype(np.float16), area=area)


def split(part):
    runs = sorted(int(p.stem[4:]) for p in SIM.glob("sim_*.npz")); n = len(runs); a, b = int(.7 * n), int(.85 * n)
    return {"train": runs[:a], "choose": runs[a:b], "test": runs[b:]}[part]


def load(part, views):
    out = []
    for r in split(part):
        for v in range(views):
            f = CACHE / f"sim_{r:04d}_v{v}.npz"
            if f.exists():
                with np.load(f) as z: out.append((z["seen"].astype(np.float32), z["true"].astype(np.float32), z["area"]))
    return out


def batch(data, picks):
    x = np.stack([data[i][0][e - fc.MEMORY + 1:e + 1] for i, e in picks])
    y = np.stack([data[i][1][[e + h for h in fc.HORIZONS]] for i, e in picks])
    return x, y


def picks_of(data, stride): return [(i, int(e)) for i, d in enumerate(data) for e in fc.windows(len(d[0]), stride)]


def predict(net, x):
    net.eval()
    with torch.no_grad(): return np.concatenate([net(torch.from_numpy(x[i:i + 64])).numpy() for i in range(0, len(x), 64)])


def train(minutes, seed, hidden):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); data, val = load("train", 2), load("choose", 1)
    all_picks, vp = picks_of(data, 1), picks_of(val, 12); vx, vy = batch(val, vp)
    net = fc.CrowdForecaster(hidden); opt = torch.optim.Adam(net.parameters(), 2e-3); start, best, step = time.time(), 9e9, 0
    x, y = batch(data, [all_picks[i] for i in rng.choice(len(all_picks), 2000)]); now = x[:, -5:, 0].mean(1)[:, None]
    gain = float((now * y).sum() / (now ** 2).sum() / y.shape[1])
    print(f"SYNTHETIC. {len(data)} views of {len(split('train'))} runs, {len(all_picks)} windows; choosing on {len(vp)}; {sum(p.numel() for p in net.parameters())} parameters; detector gain {gain:.2f}", flush=True)
    while (done := (time.time() - start) / (60 * minutes)) < 1:
        for g in opt.param_groups: g["lr"] = 2e-3 * (.05 + .95 * (1 + np.cos(np.pi * done)) / 2)
        net.train(); x, y = batch(data, [all_picks[i] for i in rng.integers(len(all_picks), size=32)])
        loss = fc.forecast_loss(net(torch.from_numpy(x)), torch.from_numpy(y)); opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); step += 1
        if step % 200 == 0:
            v = float(fc.forecast_loss(torch.from_numpy(predict(net, vx)), torch.from_numpy(vy)))
            if v < best: best = v; torch.save({"state": net.state_dict(), "hidden": hidden, "gain": gain, "data": "synthetic (JuPedSim)"}, MODEL)
            base = float(fc.forecast_loss(torch.from_numpy(fc.no_change(vx, gain)), torch.from_numpy(vy)))
            print(f"step {step} {time.time() - start:.0f}s train {float(loss.detach()):.4f} choose {v:.4f} best {best:.4f} (no change {base:.4f})", flush=True)


def report():
    saved = torch.load(MODEL, weights_only=True); net = fc.CrowdForecaster(saved["hidden"]); net.load_state_dict(saved["state"]); out = {}
    for part in ("choose", "test"):
        data = load(part, 1); p = picks_of(data, 5); x, y = batch(data, p); area = np.stack([data[i][2] for i, _ in p])[:, None]
        now = np.array([fc.crowding(data[i][1][e], data[i][2]) for i, e in p])
        maps = {"ConvLSTM": predict(net, x), "no change": fc.no_change(x, saved["gain"]), "straight line": fc.straight_line(x, saved["gain"])}
        out[part] = dict(y=y, now=now, runs=np.array([i for i, _ in p]), truth=fc.crowding(y, np.broadcast_to(area, y.shape)), maps=maps,
                         crowd={k: fc.crowding(m, np.broadcast_to(area, m.shape)) for k, m in maps.items()})
    c, t = out["choose"], out["test"]
    print(f"SYNTHETIC crowds only: nothing here says how well it works on real video.\nTest: {len(set(t['runs']))} runs never used in training, {len(t['now'])} windows. Danger = {fc.DANGER:g} or more people per m2.")
    print("\nWarnings BEFORE the danger: only windows that are not yet dangerous now. Alarm level chosen on other runs (best F1).")
    print(f"{'method':14}{'ahead':>6}{'dangers':>9}{'found':>7}{'alarms right':>14}{'F1':>6}{'map error':>11}{'crowding error':>16}")
    for k in t["maps"]:
        for j, h in enumerate(fc.HORIZONS):
            def score(d, level):
                m = d["now"] < fc.DANGER; a, b = d["crowd"][k][m, j] >= level, d["truth"][m, j] >= fc.DANGER; tp = (a & b).sum()
                return 2 * tp / max(a.sum() + b.sum(), 1), tp / max(b.sum(), 1), tp / max(a.sum(), 1), b.sum()
            level = max(np.arange(.5, 6, .1), key=lambda v: score(c, v)[0]); f, r, q, n = score(t, level)
            print(f"{k:14}{h:>5}s{n:>9}{r:>7.0%}{q:>14.0%}{f:>6.2f}{np.abs(t['maps'][k][:, j] - t['y'][:, j]).mean():>11.4f}{np.abs(t['crowd'][k][:, j] - t['truth'][:, j]).mean():>16.2f}")


if __name__ == "__main__":
    q = argparse.ArgumentParser(); q.add_argument("what", choices=["prepare", "train", "test"]); q.add_argument("--minutes", type=float, default=20)
    q.add_argument("--seed", type=int, default=0); q.add_argument("--hidden", type=int, nargs="+", default=[32, 32]); q.add_argument("--workers", type=int, default=3); a = q.parse_args()
    if a.what == "prepare":
        CACHE.mkdir(parents=True, exist_ok=True); t = time.time(); jobs = [(p, v) for p in sorted(SIM.glob("sim_*.npz")) for v in (0, 1)]
        with ProcessPoolExecutor(a.workers) as pool: list(pool.map(one, jobs, chunksize=4))
        print(len(jobs), "views ready in", round(time.time() - t), "s")
    elif a.what == "train": MODEL.parent.mkdir(exist_ok=True); train(a.minutes, a.seed, tuple(a.hidden))
    else: report()
