"""Little films of the SIMULATED scenes, so a person can look at them. One per scene kind. Dots are heads seen from above.

  python simulated_clips.py          -> data/simulated_behaviours/clips/<scene>.mp4
Dot colour = speed (blue standing, green walking, red running). Coloured squares = the measured label there, at that moment.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "backend-m8-convlstm"))
from m8_convlstm import behaviour as bh  # noqa: E402

BASE = ROOT / "data/simulated_behaviours"; S, TOP = 60, 90           # pixels per metre, title bar
COLOUR = ((0, 140, 255), (255, 0, 200), (160, 160, 160), (0, 220, 220), (255, 160, 0), (60, 200, 60), (0, 0, 230))


def clip(path):
    import cv2
    with np.load(path) as z: r, info = z["rows"].astype(float), json.loads(str(z["info"]))
    q = r.copy(); q[:, 1] /= 5; _, label = bh.moments(q[np.lexsort((q[:, 1], q[:, 0]))]); y = bh.all_labels(bh.block_numbers(label)); out = BASE / "clips" / f"{info['scene']}.mp4"
    w = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"avc1"), 10, (16 * S, 9 * S + TOP)); last = {}
    for k in range(int(r[:, 1].max()) + 1):
        im = np.full((9 * S + TOP, 16 * S, 3), 245, np.uint8); now = r[r[:, 1] == k]; l = y[min(k // 5 * 2 + (k % 5 >= 3), len(y) - 1)]; on = [b for b in range(len(bh.ALL)) if l[b].any()]; paint = im.copy()
        for b in on:
            for a, c in zip(*np.nonzero(l[b])): cv2.rectangle(paint, (c * S, a * S + TOP), ((c + 3) * S, (a + 3) * S + TOP), COLOUR[b], -1)
        im = cv2.addWeighted(paint, .35, im, .65, 0)
        for i, _, u, v in now:
            a = last.get(i, (u, v, 0)); sp = .7 * a[2] + .3 * np.hypot(u - a[0], v - a[1]) * 5; last[i] = (u, v, sp); c = (200, 90, 30) if sp < .3 else (40, 150, 40) if sp < 1.9 else (30, 30, 220); cv2.circle(im, (int(u * S), int(v * S) + TOP), 12, c, -1, cv2.LINE_AA)
        im[:TOP] = 35; cv2.putText(im, f"SIMULATED, not real people   scene: {info['scene'].replace('_', ' ')}   {k / 5:.0f} s   people: {len(now)}", (12, 32), 0, .75, (255, 255, 255), 2, cv2.LINE_AA); x = 12
        for b in on: cv2.putText(im, bh.ALL[b], (x, 72), 0, .7, COLOUR[b], 2, cv2.LINE_AA); x += 14 * len(bh.ALL[b]) + 20
        w.write(im)
    w.release(); return out.name, [bh.ALL[b] for b in range(len(bh.ALL)) if y[:, b].any()]


if __name__ == "__main__":
    (BASE / "clips").mkdir(exist_ok=True); first = {}
    for p in sorted((BASE / "runs").glob("*.npz")): first.setdefault(p.stem[:-5], []).append(p)
    with Pool(4) as pool:
        for r in pool.imap(clip, [v[2 % len(v)] for v in first.values()]): print(*r, flush=True)
