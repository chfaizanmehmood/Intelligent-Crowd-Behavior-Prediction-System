"""Is there ANY warning sign in the 5 s before an abnormal event? (event-aligned look at simple features)

For every event onset, compare a feature over the last 5 s before the onset with the same feature 10 to 5 s
before the onset. The same comparison is repeated at random calm moments to see what chance looks like.
If events look no different from chance, no model can predict them 5 s ahead from these features.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend-m8-convlstm")); sys.path.insert(0, str(ROOT / "backend-m8-convlstm" / "scripts"))
sys.path.append(str(ROOT / "icbps-backend-m1-m2"))
import numpy as np

from cross_test import med_videos, features  # noqa: E402
from m8_convlstm.external import levels_from_runs, overlay_runs  # noqa: E402
from m8_convlstm.metrics import onsets  # noqa: E402
from pscs_experiment import load_all  # noqa: E402

LAST, BEFORE = 25, 50     # steps at 5 fps: last 5 s, and the window that ends 5 s before the onset


def series(x):
    speed = np.hypot(x[:, 1], x[:, 2])
    return {"flow speed (mean)": speed.mean(axis=(1, 2)), "flow speed (peak cell)": speed.max(axis=(1, 2)),
            "people density (total)": x[:, 0].sum(axis=(1, 2)), "density concentration (max cell)": x[:, 0].max(axis=(1, 2))}


def ratio(v, s):
    base = v[s - BEFORE: s - LAST].mean(); now = v[s - LAST: s].mean()
    return (now + 1e-9) / (base + 1e-9)


def analyse(name, items, rng):
    out = [f"\n{name}"]
    names = list(series(items[0][0]).keys())
    for feat in names:
        ev, ch = [], []
        for x, y in items:
            v = series(x)[feat]
            for s in onsets(y, 2, 15):
                if s >= BEFORE: ev.append(ratio(v, s))
            calm = np.where(y == 0)[0]; calm = calm[calm >= BEFORE]
            if len(calm): ch.extend(ratio(v, int(s)) for s in rng.choice(calm, min(40, len(calm)), replace=False))
        ev, ch = np.array(ev), np.array(ch)
        if len(ev) == 0: continue
        thr = np.percentile(ch, 90)
        out.append(f"  {feat:34} events {len(ev):3d}: median ratio {np.median(ev):5.2f} (calm moments {np.median(ch):5.2f}); "
                   f"events above the calm 90th percentile: {int((ev > thr).sum())}/{len(ev)} (chance would be about {0.1 * len(ev):.1f})")
    return out


def main():
    rng = np.random.default_rng(0)
    lines = ["Warning signs before onset: last 5 s versus the 5 s that ended 5 s earlier (ratio > 1 = rising).",
             "If events are no more often above the calm 90th percentile than chance, there is no usable signal 5 s ahead."]
    med = [(v.x, v.y) for v in med_videos()]
    lines += analyse("MED (acted, panic onsets)", med, rng)
    pscs = [(v.x, v.y) for v, _, _ in load_all()]
    lines += analyse("PSCS-I (simulated, abnormal onsets)", pscs, rng)
    umn_id = json.loads((ROOT / "data" / "umn" / "video_ids.json").read_text())["umn"]
    x, fi, _ = features(umn_id)
    runs, _ = overlay_runs(r"D:\Downloads Data\Crowd-Activity-All (1).avi")
    lines += analyse("UMN (real, 11 events)", [(x, levels_from_runs(runs, fi))], rng)
    text = "\n".join(lines); print(text)
    (ROOT / "evidence" / "M8_precursor_analysis.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
