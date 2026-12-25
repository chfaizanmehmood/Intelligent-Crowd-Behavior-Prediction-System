"""Run the existing pipeline (M3 to M7) on any list of videos and remember their video ids.

    python scripts/process_videos.py --set umn "umn=D:\\Downloads Data\\Crowd-Activity-All (1).avi"

Ids are saved in data/<set>/video_ids.json. Results go to icbps-backend-m1-m2/storage/videos/<id>/.
"""
from __future__ import annotations

import argparse
import json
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", required=True, help="name of the data set, e.g. umn")
    parser.add_argument("videos", nargs="+", help='name=path pairs')
    args = parser.parse_args()

    settings = Settings()
    detector = YoloPersonDetector.from_settings(DetectionSettings())
    folder = ROOT / "data" / args.set
    folder.mkdir(parents=True, exist_ok=True)
    ids_path = folder / "video_ids.json"
    ids = json.loads(ids_path.read_text()) if ids_path.exists() else {}

    for pair in args.videos:
        name, path = pair.split("=", 1)
        started = time.perf_counter()
        if name not in ids:
            with open(path, "rb") as handle:
                stored = store_video(handle, Path(path).name, settings)
            ids[name] = stored.video_id
            ids_path.write_text(json.dumps(ids, indent=1))
        video_id = ids[name]
        stages = build_stages(find_video(video_id, settings), video_id, lambda: detector, AnalysisConfig(),
                              FlowConfig(), BehaviourConfig(), FeatureConfig())
        try:
            steps = run_stages(stages)
        except StageFailedError as err:
            print(f"{name}: FAILED at {err.stage}: {err.cause_message}", flush=True)
            continue
        print(f"{name} ({video_id}): " + ", ".join(f"{s['stage'][:2]}={s['status'][:4]}" for s in steps)
              + f"; {time.perf_counter() - started:.0f} s", flush=True)
    print("finished", flush=True)


if __name__ == "__main__":
    main()
