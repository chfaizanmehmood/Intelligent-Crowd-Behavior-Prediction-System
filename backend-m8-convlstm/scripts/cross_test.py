"""Train on ALL Motion Emotion videos, then test on videos from other places.

    python scripts/cross_test.py --hidden 32 32 --epochs 20 --seed 0

UMN has labels (derived from its red alarm text), so it gets scores. The Times Square and Turin
videos have no frame labels here, so they only get a picture of the predicted danger over time.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend-m8-convlstm"))
sys.path.append(str(ROOT / "icbps-backend-m1-m2"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from app.config import Settings
from app.services.video_storage import find_video
from m8_convlstm.data import HORIZON_NAMES, HORIZONS, WindowSet, channel_statistics, load_video, window_targets
from m8_convlstm.external import levels_from_runs, overlay_runs
from m8_convlstm.labels import LEVEL_NAMES, parse_label_file
from m8_convlstm.metrics import confusion, early_warning, scores
from m8_convlstm.train import fit, load_model, predict_probabilities, save_model

MED = ROOT / "data" / "med"
STORAGE = ROOT / "icbps-backend-m1-m2" / "storage"
LABELS = MED / "raw" / "Motion Emotion Dataset(MED) annotation" / "dataset_frames_abnormal_labeling.m"
MODELS = ROOT / "data" / "models"


def med_videos():
    ids = {}
    for part in sorted(MED.glob("video_ids_part*.json")):
        ids.update(json.loads(part.read_text()))
    behaviour = parse_label_file(LABELS.read_text())
    return [load_video(int(n), v, STORAGE, behaviour[int(n)], "panic_only") for n, v in sorted(ids.items(), key=lambda kv: int(kv[0]))]


def features(video_id: str):
    folder = STORAGE / "videos" / video_id / "features"
    manifest = json.loads((folder / "features_manifest.json").read_text())
    return np.load(folder / "features.npy"), manifest["steps"]["frame_index"], manifest["steps"]["time_s"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden", type=int, nargs="+", default=[32, 32])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    hidden = tuple(args.hidden)
    MODELS.mkdir(parents=True, exist_ok=True)
    name = f"convlstm_h{'-'.join(map(str, hidden))}_s{args.seed}"
    path = MODELS / f"{name}.pt"

    if path.exists():
        model, mean, std = load_model(path)
        print(f"loaded {path}", flush=True)
    else:
        videos = med_videos()
        mean, std = channel_statistics(videos)
        print(f"training {name} on {len(videos)} MED videos", flush=True)
        model = fit("convlstm", WindowSet(videos), args.epochs, args.seed, mean, std, lambda m: print(m, flush=True),
                    fraction=0.5, hidden=hidden)
        save_model(model, mean, std, hidden, path)
        model.eval()

    out = [f"model {name}: trained on all 31 MED videos (panic_only labels), tested on other places", ""]

    # ---- UMN: labelled by its red alarm text ----
    umn_id = json.loads((ROOT / "data" / "umn" / "video_ids.json").read_text())["umn"]
    x, frame_index, times = features(umn_id)
    runs, n_frames = overlay_runs(find_video(umn_id, Settings()))
    y = levels_from_runs(runs, frame_index)
    ends, probs = predict_probabilities(model, x, mean, std)
    pred = probs.argmax(axis=2)
    _, targets = window_targets(y)
    out += [f"UMN: {n_frames} frames, {len(runs)} abnormal runs (frames {runs[0][0]}-{runs[0][1]} ... {runs[-1][0]}-{runs[-1][1]}), "
            f"{len(ends)} windows, {int((y == 2).sum())} of {len(y)} steps Dangerous"]
    for j, h in enumerate(HORIZON_NAMES):
        s = scores(confusion(targets[:, j], pred[:, j]))
        rec = s["per_class"]
        out.append(f"  {h:5} macro-F1 {s['macro_f1']:.3f}  Safe recall {rec[0]['recall']:.2f}  "
                   f"Dangerous recall {rec[2]['recall']:.2f}  Dangerous precision "
                   f"{(rec[2]['precision'] if rec[2]['precision'] is not None else float('nan')):.2f}  n={s['n']}")
    out.append("  early warning on the 11 events (alarm = predicted Dangerous):")
    for j, h in enumerate(HORIZONS):
        r = early_warning(y, ends, pred[:, j] == 2, h, 2)
        late = [d for d in r["delays_after_onset_s"] if d is not None]
        out.append(f"   {HORIZON_NAMES[j]:5} onsets {r['onsets']}, warned before onset {r['caught']}, median lead "
                   f"{np.median(r['lead_times_s']) if r['lead_times_s'] else float('nan'):.1f} s, false-alarm episodes/min "
                   f"{r['false_alarm_episodes'] / r['minutes']:.2f}; alarm within 10 s after onset in {len(late)}/{r['onsets']}"
                   f"{f', median delay {np.median(late):.1f} s' if late else ''}")

    # ---- plots (UMN with labels; the other videos without) ----
    sets = [("UMN (labelled)", umn_id, y)]
    mv = json.loads((ROOT / "data" / "crowd_multiview" / "video_ids.json").read_text())
    for label, vid in mv.items():
        sets.append((label + " (no labels)", vid, None))
    fig, axes = plt.subplots(len(sets), 1, figsize=(12, 2.6 * len(sets)))
    for ax, (label, vid, labels) in zip(axes, sets):
        xs, _, ts = features(vid)
        e, p = predict_probabilities(model, xs, mean, std)
        t = np.asarray(ts)[e]
        ax.plot(t, p[:, 0, 2], color="#b00020", label="P(Dangerous) now")
        ax.plot(t, p[:, 2, 2], color="#1f4e79", label="P(Dangerous) in 3 s", alpha=0.8)
        if labels is not None:
            ax.fill_between(np.asarray(ts), 0, 1, where=labels == 2, color="#f4a582", alpha=0.5, step="mid", label="true Dangerous")
        ax.set_ylim(0, 1.02)
        ax.set_title(label, loc="left", fontsize=9)
        if label.startswith("times_square"):
            out.append(f"Times Square: share of windows predicted Dangerous now: {float((p[:, 0].argmax(1) == 2).mean()):.2f}")
        if label.startswith("turin"):
            out.append(f"{label.split(' ')[0]}: share of windows predicted Dangerous now: {float((p[:, 0].argmax(1) == 2).mean()):.2f}")
    axes[0].legend(fontsize=7, loc="upper right")
    axes[-1].set_xlabel("video time (s)")
    fig.tight_layout()
    fig.savefig(MODELS / f"crosstest_{name}.png", dpi=110)
    (MODELS / f"crosstest_{name}.txt").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
