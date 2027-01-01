"""Recover the missing logistic layer and check an untouched Kaggle fold on CPU."""
import argparse
import hashlib
import io
import json
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
import gpu_training as gt

st, bf, bh = gt.st, gt.bf, gt.bh
ROOT = bf.ROOT
ARCHIVE = ROOT / "icbps_result.zip"
OUT = ROOT / "data/models/recovered"
CANDIDATES = {"large": ("large, 8 s", "real"), "small": ("small, 8 s", "mixed"),
              "long": ("medium, 15 s", "mixed"), "compact": ("small, 8 s", "real")}


def errors(observed, expected):
    """Require the same scored behaviours in each camera, then compare every metric."""
    if observed.keys() != expected.keys():
        raise ValueError("camera coverage changed")
    gaps = []
    for camera, data in expected.items():
        if observed[camera].keys() != data.keys():
            raise ValueError("behaviour coverage changed")
        for name, target in data.items():
            gaps.append(np.abs(np.array(observed[camera][name]) - target))
    return np.max(gaps, axis=(0, 1))


def recover(candidate, fold):
    title, mode = CANDIDATES[candidate]
    hidden, memory = gt.SETTINGS[title]
    place = st.PLACES[fold]
    bf.MEMORY = memory
    key = f"{title} | {mode} | {place}"
    name = key.replace(" | ", "_").replace(", ", "_").replace(" ", "")
    print("Recovering", key, flush=True)
    with ZipFile(ARCHIVE) as archive:
        reference = json.loads(archive.read("results.json"))[key]
        raw = archive.read(name + ".pt")
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    net = bf.make_net(hidden)
    net.load_state_dict(state)
    net.eval()
    real = st.Data("real")
    minimum = max(m for _, m in gt.SETTINGS.values()) + bf.HORIZONS[-1] * bh.RATE + 1
    usable = real.length >= minimum
    train, check = gt.split(real, np.flatnonzero((real.place != place) & usable))
    unseen = np.flatnonzero((real.place == place) & usable)
    sources = [(real, train)]
    if mode == "mixed":
        sim = st.Data("simulated")
        sources.append((sim, np.flatnonzero(~sim.test & (sim.length >= minimum))))
    start = time.perf_counter()
    line = st.line_for(sources, fold)
    print("Logistic fit seconds", round(time.perf_counter() - start, 2), flush=True)
    real.maps, real.y = real.maps.copy(), real.y.copy()
    card = gt.Card(real, "cpu")
    wrapped = gt.simple_torch(line, "cpu")
    start = time.perf_counter()
    # Limit each convolution batch to keep the CPU implementation within laptop RAM.
    def forward(x, base):
        return torch.cat([net(a, b) for a, b in zip(x.split(12), base.split(12))])
    part = gt.look(card, unseen, forward, wrapped, every=2)
    print("Unseen windows", len(part[0]), "seconds", round(time.perf_counter() - start, 2), flush=True)
    scores = gt.scores(part)
    delta = errors(scores, reference["unseen"])
    print("5 s AUC (CPU, Kaggle)", gt.mean_auc(scores), gt.mean_auc(reference["unseen"]),
          "max absolute gap (AUC, AP)", delta, flush=True)
    if not np.isfinite(delta).all() or max(delta) > 0.005:
        raise ValueError("Recovery differs from Kaggle beyond tolerance. No bundle saved.")
    del part
    check_scores = gt.scores(gt.look(card, check, forward, wrapped, every=2))
    gap = errors(check_scores, reference["check"])
    print("Check AUC (CPU, Kaggle)", gt.mean_auc(check_scores), gt.mean_auc(reference["check"]),
          "max absolute gap (AUC, AP)", gap, flush=True)
    if not np.isfinite(gap).all() or max(gap) > 0.005:
        raise ValueError("Validation results outside tolerance. No bundle saved.")
    bundle = dict(version=1, name=name, hidden=hidden, memory=memory, state=state,
                  baseline=vars(line), labels=list(bh.ALL), horizons=list(bf.HORIZONS),
                  sha256=hashlib.sha256(raw).hexdigest())
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / (name + ".pt")).open("xb") as f:
        torch.save(bundle, f)
    print("Saved verified fold", name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=CANDIDATES)
    parser.add_argument("--fold", type=int, choices=range(len(st.PLACES)), default=0)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_flush_denormal(True)
    recover(args.candidate, args.fold)
