"""Run the existing pipeline (M3 to M7) on the Motion Emotion (MED) videos.

For each video: store it like an upload (M1), then run the pipeline stages by calling the existing
services (no analysis logic is repeated here). Results go to icbps-backend-m1-m2/storage/videos/<id>/.
The mapping "MED video number -> video id" is saved in data/med/video_ids.json.

Run two parts at once (each uses 2 CPU threads):
    python scripts/extract_med.py --part 0 --of 2
    python scripts/extract_med.py --part 1 --of 2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # D:\ICBPS
for folder in ("icbps-backend-m1-m2", "backend-m3-yolo", "backend-m4-density", "backend-m5-flow",
               "backend-m6-abnormal", "backend-m7-features", "backend-pipeline"):
    sys.path.append(str(ROOT / folder))

import cv2
import torch

cv2.setNumThreads(2)
torch.set_num_threads(2)

from app.config import Settings
from app.services.video_storage import find_video, store_video
from icbps_pipeline.services.orchestrator import StageFailedError, run_stages
from icbps_pipeline.services.stages import build_stages
from m3_yolo.config import DetectionSettings
from m3_yolo.detector import YoloPersonDetector
from m4_density.shared_config import AnalysisConfig, FeatureConfig, FlowConfig
from m6_abnormal.config import BehaviourConfig

MED_DIR = ROOT / "data" / "med"
IDS_FILE = MED_DIR / "video_ids.json"


def med_videos() -> dict[int, Path]:
    found = {}
    for path in (MED_DIR / "raw").rglob("*.mp4"):
        found[int(path.name[:3])] = path
    return dict(sorted(found.items()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--of", type=int, default=1)
    args = parser.parse_args()

    settings = Settings()
    detector = YoloPersonDetector.from_settings(DetectionSettings())
    ids_path = MED_DIR / f"video_ids_part{args.part}.json"
    ids = json.loads(ids_path.read_text()) if ids_path.exists() else {}
    mine = [n for i, n in enumerate(med_videos()) if i % args.of == args.part]
    print(f"part {args.part}/{args.of}: videos {mine}", flush=True)

    for n in mine:
        started = time.perf_counter()
        if str(n) not in ids:
            with open(med_videos()[n], "rb") as handle:
                stored = store_video(handle, f"med_{n:03d}.mp4", settings)
            ids[str(n)] = stored.video_id
            ids_path.write_text(json.dumps(ids, indent=1))
        video_id = ids[str(n)]
        video_path = find_video(video_id, settings)
        stages = build_stages(video_path, video_id, lambda: detector, AnalysisConfig(), FlowConfig(),
                              BehaviourConfig(), FeatureConfig())
        try:
            steps = run_stages(stages)
        except StageFailedError as err:
            print(f"video {n}: FAILED at {err.stage}: {err.cause_message}", flush=True)
            continue
        summary = ", ".join(f"{s['stage'][:2]}={s['status'][:4]}" for s in steps)
        print(f"video {n} ({video_id}): {summary}; {time.perf_counter() - started:.0f} s", flush=True)
    print("part finished", flush=True)


if __name__ == "__main__":
    main()
