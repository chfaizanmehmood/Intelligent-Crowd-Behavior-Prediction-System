"""Command line: run YOLOv8 person detection on any video.

From backend-m3-yolo, with the M1/M2 venv active:
    python -m m3_yolo.cli path\\to\\video.mp4 --out output\\demo
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

M1M2 = Path(__file__).resolve().parents[2] / "icbps-backend-m1-m2"
if str(M1M2) not in sys.path:
    sys.path.append(str(M1M2))

from m3_yolo.config import DetectionSettings  # noqa: E402
from m3_yolo.detector import YoloPersonDetector  # noqa: E402
from m3_yolo.pipeline import REPORT_NAME, run_detection  # noqa: E402

if __name__ == "__main__":
    d = DetectionSettings()
    p = argparse.ArgumentParser(description="YOLOv8 person detection on a video.")
    p.add_argument("video", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fps", type=float, default=d.target_fps)
    p.add_argument("--conf", type=float, default=d.confidence)
    p.add_argument("--device", default=d.device)
    p.add_argument("--no-annotate", action="store_true")
    a = p.parse_args()

    ds = replace(d, target_fps=a.fps, confidence=a.conf, device=a.device, save_annotated=not a.no_annotate)
    report = run_detection(a.video, YoloPersonDetector.from_settings(ds), a.out, ds,
                           on_frame=lambda f: print(f"t={f['timestamp_s']:7.2f}s  people={f['person_count']}"))
    s = report["summary"]
    print(f"{s['frames_processed']} frames, mean {s['mean_person_count']}, max {s['max_person_count']}, "
          f"{s['processing_seconds']} s -> {a.out / REPORT_NAME}")
