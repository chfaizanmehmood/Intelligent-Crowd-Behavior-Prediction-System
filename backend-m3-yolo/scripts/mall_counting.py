"""Measure the people-counting error of M3 on the Mall dataset (real pictures with one human-marked point per person).

  python mall_counting.py convert --mall <mall_dataset folder>          (needs scipy; run once, writes mall_gt.npz)
  python mall_counting.py run --mall <mall_dataset folder> --imgsz 640  (needs the project's .venv)

Counts use the whole picture. Nothing is trained or tuned here.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def convert(mall: Path) -> None:
    from scipy.io import loadmat
    gt = loadmat(mall / "mall_gt.mat")
    points = [f["loc"][0, 0].astype(np.float32) for f in gt["frame"][0]]
    counts = gt["count"].ravel().astype(int)
    assert [len(p) for p in points] == counts.tolist(), "points and counts disagree"
    roi = loadmat(mall / "perspective_roi.mat")["roi"][0, 0]["mask"].astype(bool)
    np.savez_compressed(mall / "mall_gt.npz", counts=counts, points=np.concatenate(points), roi=roi)
    p = np.concatenate(points).astype(int); inside = roi[p[:, 1].clip(0, 479), p[:, 0].clip(0, 639)].mean()
    print(f"{len(counts)} pictures, {counts.sum()} marked people, {counts.min()} to {counts.max()} per picture, "
          f"mean {counts.mean():.1f}; {inside:.1%} of the points are inside the dataset's region mask")


def count_errors(true, found) -> dict:
    true, found = np.asarray(true, float), np.asarray(found, float)
    d = found - true
    return {"mean_true": true.mean(), "mean_found": found.mean(), "mae": np.abs(d).mean(), "rmse": np.sqrt((d ** 2).mean()),
            "bias": d.mean(), "found_share": found.sum() / true.sum(),
            "correlation": np.corrcoef(true, found)[0, 1] if true.std() and found.std() else float("nan")}


def matched(points, boxes) -> int:
    """People whose head point lies in the box (10 % margin), each box used once: the nearest box top-middle wins."""
    pairs = []
    for i, (x, y) in enumerate(points):
        for j, (x1, y1, x2, y2) in enumerate(boxes):
            mx, my = .1 * (x2 - x1), .1 * (y2 - y1)
            if x1 - mx <= x <= x2 + mx and y1 - my <= y <= y2 + my:
                pairs.append((np.hypot(x - (x1 + x2) / 2, y - y1), i, j))
    used_p, used_b = set(), set()
    for _, i, j in sorted(pairs):
        if i not in used_p and j not in used_b:
            used_p.add(i); used_b.add(j)
    return len(used_p)


def run(mall: Path, imgsz: int, every: int) -> None:
    import cv2
    from dataclasses import replace
    from m3_yolo.config import DetectionSettings
    from m3_yolo.detector import YoloPersonDetector
    gt = np.load(mall / "mall_gt.npz"); starts = np.r_[0, np.cumsum(gt["counts"])]
    detector = YoloPersonDetector.from_settings(replace(DetectionSettings(), imgsz=imgsz))
    true, found, hits, seconds = [], [], 0, []
    for i in range(0, len(gt["counts"]), every):
        image = cv2.imread(str(mall / "frames" / f"seq_{i + 1:06d}.jpg")); assert image is not None, i
        t = time.perf_counter(); people = detector.detect(image); seconds.append(time.perf_counter() - t)
        points = gt["points"][starts[i]:starts[i + 1]]
        true.append(len(points)); found.append(len(people)); hits += matched(points, [(p.x1, p.y1, p.x2, p.y2) for p in people])
    e = count_errors(true, found)
    print(f"YOLOv8n, imgsz {imgsz}, confidence {detector.confidence}: every {every}th picture, {len(true)} pictures, {int(sum(true))} marked people")
    print(f"  mean people per picture: marked {e['mean_true']:.1f}, found {e['mean_found']:.1f} ({e['found_share']:.0%})")
    print(f"  mean absolute error {e['mae']:.2f} people, RMSE {e['rmse']:.2f}, bias {e['bias']:+.2f}, correlation {e['correlation']:.2f}")
    print(f"  marked people with a box {hits / sum(true):.0%} (recall); boxes on a marked person {hits / max(1, sum(found)):.0%} (precision)")
    third = np.argsort(true, kind="stable"); 
    for name, part in zip(("least", "middle", "most"), np.array_split(third, 3)):
        q = count_errors(np.array(true)[part], np.array(found)[part])
        print(f"  {name} crowded third: marked {q['mean_true']:.1f}, found {q['mean_found']:.1f}, mean absolute error {q['mae']:.2f}")
    print(f"  time per picture (median): {np.median(seconds) * 1000:.0f} ms")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("command", choices=("convert", "run")); p.add_argument("--mall", type=Path, required=True)
    p.add_argument("--imgsz", type=int, default=640); p.add_argument("--every", type=int, default=10); a = p.parse_args()
    convert(a.mall) if a.command == "convert" else run(a.mall, a.imgsz, a.every)
