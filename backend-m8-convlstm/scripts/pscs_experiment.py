"""PSCS-I experiment (SIMULATED indoor videos, fixed camera; labels Normal / Abnormal only).

    python scripts/pscs_experiment.py --hidden 32 32 --epochs 20 --seed 0

1. MED-trained model tested as it is on the PSCS-I Validation + Test videos (cross-dataset).
2. A new ConvLSTM and the logistic baseline trained on the PSCS-I Train videos only, scored on the
   Validation and Test videos (the split comes from the dataset's own annotation file).
Only two classes exist here (Safe = Normal, Dangerous = Abnormal); there is no Warning label.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend-m8-convlstm"))

import numpy as np
import torch

from m8_convlstm.data import HORIZON_NAMES, HORIZONS, VideoData, WindowSet, channel_statistics
from m8_convlstm.metrics import confusion, early_warning, scores
from m8_convlstm.pscs import pscs_step_levels
from m8_convlstm.train import (baseline_predict, fit, load_model, majority_predictions, persistence_predictions,
                               predict, predict_probabilities, save_model)

ANNOT = ROOT / "data" / "pscs1" / "PSCS-I_Compact" / "Annotations"
STORAGE = ROOT / "icbps-backend-m1-m2" / "storage"
MODELS = ROOT / "data" / "models"


def load_all():
    behaviour = json.loads((ANNOT / "behavior_analysis_annot.json").read_text())
    env = json.loads((ANNOT / "environment_annot.json").read_text())
    ids = json.loads((ROOT / "data" / "pscs1" / "video_ids.json").read_text())
    out = []
    for name, vid in ids.items():
        n = name.lstrip("p")
        folder = STORAGE / "videos" / vid / "features"
        manifest = json.loads((folder / "features_manifest.json").read_text())
        fi = manifest["steps"]["frame_index"]
        out.append((VideoData(int(n), vid, np.load(folder / "features.npy"), pscs_step_levels(behaviour[n], fi), fi),
                    env[n]["data_split"], behaviour[n]["abnormal_behaviors"]))
    return out


def report(title, videos, kinds, preds, windows, out):
    out.append(f"\n{title}: {len(videos)} videos, {len(windows)} windows")
    for method, p in preds.items():
        line = []
        for j, name in enumerate(HORIZON_NAMES):
            s = scores(confusion(windows.target[:, j], p[:, j]))
            d = s["per_class"][2]
            line.append(f"{name}: macroF1 {s['macro_f1']:.2f} (Dangerous recall {d['recall']:.2f} precision "
                        f"{(d['precision'] if d['precision'] is not None else float('nan')):.2f})")
        out.append(f"  {method:22} " + " | ".join(line))
    # per kind of abnormal behaviour: share of true-Dangerous windows found "now"
    for method, p in preds.items():
        if method in ("majority", "persistence_reference"):
            continue
        parts = []
        for kind in sorted(set(kinds)):
            rows = np.isin(windows.owner, [i for i, k in enumerate(kinds) if k == kind]) & (windows.target[:, 0] == 2)
            parts.append(f"{kind} {float((p[rows, 0] == 2).mean()):.2f}" if rows.any() else f"{kind} n/a")
        out.append(f"  {method:22} Dangerous found now, by kind: " + ", ".join(parts))
    # onset behaviour at the three horizons
    for method, p in preds.items():
        if method in ("majority", "persistence_reference"):
            continue
        for j, h in enumerate(HORIZONS):
            rs = [early_warning(v.y, windows.end[windows.owner == k], p[windows.owner == k, j] >= 2, h, 2)
                  for k, v in enumerate(videos)]
            on = sum(r["onsets"] for r in rs)
            late = sum(len([d for d in r["delays_after_onset_s"] if d is not None]) for r in rs)
            fa = sum(r["false_alarm_episodes"] for r in rs) / max(sum(r["minutes"] for r in rs), 1e-9)
            out.append(f"  {method:22} {HORIZON_NAMES[j]:5} onsets {on}, alarm within 10 s after onset {late}/{on}, "
                       f"false-alarm episodes/min {fa:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, nargs="+", default=[32, 32])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    hidden = tuple(a.hidden)
    data = load_all()
    train_v = [v for v, s, _ in data if s == "Train"]
    out = [f"PSCS-I experiment (SIMULATED data), hidden {hidden}, seed {a.seed}",
           f"videos: train {len(train_v)}, validation {sum(s == 'Validation' for _, s, _ in data)}, "
           f"test {sum(s == 'Test' for _, s, _ in data)}; labels Normal=Safe, Abnormal=Dangerous (no Warning)"]
    mean, std = channel_statistics(train_v)
    train = WindowSet(train_v)
    lstm = fit("convlstm", train, a.epochs, a.seed, mean, std, lambda m: print(m, flush=True), fraction=0.5, hidden=hidden)
    save_model(lstm, mean, std, hidden, MODELS / f"pscs_h{'-'.join(map(str, hidden))}_s{a.seed}.pt")
    logistic = fit("baseline", train, 150, a.seed, mean, std, lambda m: None)
    med_path = MODELS / f"convlstm_h{'-'.join(map(str, hidden))}_s{a.seed}.pt"
    med = load_model(med_path) if med_path.exists() else None
    for split in ("Validation", "Test"):
        sel = [(v, k) for v, s, k in data if s == split]
        videos, kinds = [v for v, _ in sel], [k for _, k in sel]
        w = WindowSet(videos)
        preds = {"majority": majority_predictions(train, w), "persistence_reference": persistence_predictions(w),
                 "baseline_pscs": baseline_predict(logistic, w), "convlstm_pscs": predict(lstm, w, mean, std, "convlstm")}
        if med:
            preds["convlstm_MED_only"] = predict(med[0], w, med[1], med[2], "convlstm")
        report(f"{split}", videos, kinds, preds, w, out)
    text = "\n".join(out)
    print(text)
    (ROOT / "evidence" / "M8_pscs1_results.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
