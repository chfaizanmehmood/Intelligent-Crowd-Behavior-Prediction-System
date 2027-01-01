"""The same training as simulated_training.py on a graphics card (Kaggle), to compare SIZES and MEMORY of the ConvLSTM fairly.

  python gpu_training.py --data <folder with real.npz and simulated.npz> --out <folder> [--quick]

For every setting and every place: learn without that place, then score on it. One in five of the learning runs is kept aside ("check runs").
The best setting is chosen on those check runs ONLY. The unseen place is never used to choose, otherwise the result would be flattering.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import simulated_training as st  # noqa: E402

bf, bh = st.bf, st.bh
SETTINGS = {"small, 8 s": (16, 16), "medium, 8 s": (32, 16), "large, 8 s": (64, 16), "medium, 15 s": (32, 30)}      # name: (hidden, memory steps)


def split(data, runs):
    """Keep every 5th run of every place aside. Both camera views of a run go to the same side."""
    aside = set()
    for p in sorted(set(data.place[runs])): aside |= {(p, n) for n in sorted(set(data.name[runs][data.place[runs] == p]))[2::5]}
    k = np.array([(data.place[i], data.name[i]) in aside for i in runs]); return runs[~k], runs[k]


class Card:
    """One data set on the card. Cutting windows there is much faster than in numpy."""
    def __init__(self, data, device):
        import torch
        self.d, self.maps, self.y = data, torch.from_numpy(np.array(data.maps)).to(device), torch.from_numpy(np.array(data.y)).to(device)

    def cut(self, e):
        import torch
        e = torch.as_tensor(e, device=self.maps.device); back = torch.arange(bf.MEMORY - 1, -1, -1, device=e.device); x = self.maps[e[:, None] - back].float()
        return x, torch.stack([self.y[e + h * bh.RATE] for h in bf.HORIZONS], 1).float(), 1 - .8 * self.y[e].float()


def simple_torch(line, device):
    """The simple method (fitted on the processor) used for windows that are on the card."""
    return lambda x: line(x.cpu().numpy()).to(device)


def learn(src, cards, hidden, steps, batch, device, seed):
    import torch
    torch.manual_seed(seed); rng = np.random.default_rng(seed); line = simple_torch(st.line_for(src, seed), device); net = bf.make_net(hidden).to(device)
    draws = [(c, st.sampler(c.d, r, rng)) for c, (_, r) in zip(cards, src)]; opt = torch.optim.Adam(net.parameters(), 2e-3, weight_decay=1e-5); plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=.05)
    for s in range(steps):
        got = [c.cut(draw(batch // len(draws))) for c, draw in draws]; a, b, w = (torch.cat([g[k] for g in got]) for k in range(3))
        for axis, channel in ((-1, 1), (-2, 2)):
            if rng.random() < .5: a, b, w = (q.flip(axis) for q in (a, b, w)); a[:, :, channel] *= -1
        if rng.random() < .5: a[:, :, 0] *= rng.uniform(.5, 1)
        net.train(); loss = torch.nn.functional.binary_cross_entropy_with_logits(net(a, line(a)), b, weight=w[:, None]); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); plan.step()
    return net.eval(), line


def look(card, runs, net, line, every):
    """-> score of every area, truth, areas to judge, run number, tilted camera?"""
    import torch
    S, T, C, R = [], [], [], []
    with torch.no_grad():
        for i in runs:
            e = card.d.ends(i)[::every]
            for k in range(0, len(e), 128):
                x, t, _ = card.cut(e[k:k + 128]); now = card.y[torch.as_tensor(e[k:k + 128], device=x.device)]; n = st.bf.simple_numbers(x[:, -11:].cpu().numpy())[..., 0]
                S.append(torch.sigmoid(line(x) if net is None else net(x, line(x))).cpu().numpy().astype(np.float32)); T.append(t.cpu().numpy() > .5); C.append(~now.cpu().numpy() & (n >= 5)[:, None]); R.append(np.full(len(x), i))
    S, T, C, R = (np.concatenate(q) for q in (S, T, C, R)); return S, T, C, R, card.d.tilt[R]


def scores(part):
    """-> {camera: {behaviour: [[AUC, average precision] for 3, 5, 10 s]}} where it starts in 3 or more runs"""
    S, T, C, R, tilt = part; out = {}
    for cam, pick in (("above", ~tilt), ("tilted", tilt)):
        out[cam] = {}
        for b, name in enumerate(bh.ALL):
            q = [st.judge({"m": S[pick]}, T[pick], C[pick], R[pick], b, h)[0] for h in range(3)]
            if all(q): out[cam][name] = [[float(v) for v in a["m"]] for a in q]
    return out


def mean_auc(s, h=1):
    v = [a[h][0] for cam in s.values() for a in cam.values()]; return float(np.mean(v)) if v else float("nan")


def main(data, out, quick):
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"; print("running on", torch.cuda.get_device_name(0) if device == "cuda" else "the PROCESSOR (no graphics card switched on: this would take far too long)", flush=True)
    st.STORE = {k: Path(data) / f"{k}.npz" for k in ("real", "simulated")}; st.unpack_to = Path(out); out = Path(out); out.mkdir(parents=True, exist_ok=True); steps, batch = (12, 8) if quick else (3000, 64)
    real, sim = Card(st.Data("real"), device), Card(st.Data("simulated"), device); start = time.time(); kept = None; book = out / "results.json"; done = json.loads(book.read_text()) if book.exists() else {}
    settings = dict(list(SETTINGS.items())[:1] + list(SETTINGS.items())[-1:]) if quick else SETTINGS
    for title, (hidden, memory) in settings.items():
        bf.MEMORY = memory; real.d.use = real.d.length >= 30 + bf.HORIZONS[-1] * bh.RATE + 1; sim.d.use = sim.d.length >= 30 + bf.HORIZONS[-1] * bh.RATE + 1      # the same runs for every setting
        for fold in ([0, 3] if quick else range(len(st.PLACES))):
            r = np.flatnonzero((real.d.place != st.PLACES[fold]) & real.d.use); learn_runs, check = split(real.d, r); s = np.flatnonzero(~sim.d.test & sim.d.use); unseen = np.flatnonzero((real.d.place == st.PLACES[fold]) & real.d.use)
            for mode, src, cards in (("real", [(real.d, learn_runs)], [real]), ("mixed", [(real.d, learn_runs), (sim.d, s)], [real, sim]), ("simulated", [(sim.d, s)], [sim])):
                key = f"{title} | {mode} | {st.PLACES[fold]}"
                if key in done: continue
                if mode != "simulated" or kept is None or kept[0] != title: kept = (title, *learn(src, cards, hidden, steps, batch, device, fold)) if mode == "simulated" else kept; net, line = kept[1:] if mode == "simulated" else learn(src, cards, hidden, steps, batch, device, fold)
                else: net, line = kept[1:]                                      # simulated only: one training serves all places
                every = 20 if quick else 2
                done[key] = {"check": scores(look(real, check, net, line, every)), "unseen": scores(look(real, unseen, net, line, every)), "unseen, simple method": scores(look(real, unseen, None, line, every)) if memory == 16 else None}
                torch.save(net.state_dict(), out / (key.replace(" | ", "_").replace(", ", "_").replace(" ", "") + ".pt")); book.write_text(json.dumps(done))
                print(f"{(time.time() - start) / 60:6.1f} min  {key:40} 5 s ahead, mean AUC: check runs {mean_auc(done[key]['check']):.3f}   unseen place {mean_auc(done[key]['unseen']):.3f}", flush=True)
    table(done, settings)


def table(done, settings):
    print("\nMEAN AUC 5 s ahead over the five places (0.5 = guessing). Choose by the CHECK column, believe the UNSEEN column."); rows = []
    for title in settings:
        for mode in ("real", "mixed", "simulated"):
            d = [v for k, v in done.items() if k.startswith(f"{title} | {mode} |")]; rows.append((np.mean([mean_auc(v["check"]) for v in d]), title, mode, np.mean([mean_auc(v["unseen"]) for v in d])))
    for c, title, mode, u in rows: print(f"  {title:14}{mode:11} check {c:.3f}   unseen {u:.3f}" + ("   <- chosen" if c == max(r[0] for r in rows) else ""))


if __name__ == "__main__":
    q = argparse.ArgumentParser(); q.add_argument("--data", required=True); q.add_argument("--out", required=True); q.add_argument("--quick", action="store_true"); a = q.parse_args(); main(a.data, a.out, a.quick)
