"""Cross-validated training and testing on the MED features. Results go to data/med/results/.

    python scripts/train_med.py --epochs 20 --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend-m8-convlstm"))

import numpy as np
import torch

from m8_convlstm.data import load_video
from m8_convlstm.labels import parse_label_file
from m8_convlstm.report import accuracy_table, confusion_text, early_table
from m8_convlstm.splits import make_folds
from m8_convlstm.train import run_cv

MED = ROOT / "data" / "med"
STORAGE = ROOT / "icbps-backend-m1-m2" / "storage"
LABELS = MED / "raw" / "Motion Emotion Dataset(MED) annotation" / "dataset_frames_abnormal_labeling.m"


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--only-folds", type=int, nargs="*", help="run just these fold numbers (0-based)")
    parser.add_argument("--out", default="results")
    parser.add_argument("--scheme", default="three_level", choices=["three_level", "panic_only"])
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    ids: dict[str, str] = {}
    for part in sorted(MED.glob("video_ids_part*.json")):
        ids.update(json.loads(part.read_text()))
    behaviour = parse_label_file(LABELS.read_text())
    videos = [load_video(int(n), vid, STORAGE, behaviour[int(n)], args.scheme) for n, vid in sorted(ids.items(), key=lambda kv: int(kv[0]))]
    print(f"loaded {len(videos)} videos, {sum(len(v.y) for v in videos)} steps", flush=True)

    folds = make_folds(args.folds)
    if args.only_folds is not None:
        folds = [f for i, f in enumerate(folds) if i in args.only_folds]
    started = time.time()
    results = run_cv(videos, folds, epochs=args.epochs, seeds=tuple(args.seeds), log=lambda m: print(m, flush=True))
    results["seconds"] = time.time() - started

    out = MED / args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(to_jsonable(results)))
    text = [f"ConvLSTM vs baselines on MED, {len(folds)}-fold cross-validation over whole videos, label scheme: {args.scheme}",
            f"epochs {args.epochs}, seeds {args.seeds}, {results['seconds']:.0f} s", "",
            accuracy_table(results), early_table(results)]
    for horizon in ("now", "+3 s"):
        for method in (m for m in results["folds"][0]["result"] if m.startswith(("convlstm", "baseline"))):
            text += [f"Confusion matrix, {method}, {horizon}:", confusion_text(results, method, horizon), ""]
            break
    (out / "summary.txt").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


if __name__ == "__main__":
    main()
