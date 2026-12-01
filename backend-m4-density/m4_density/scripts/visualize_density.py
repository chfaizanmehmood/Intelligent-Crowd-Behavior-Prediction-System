"""Visual check: one PNG per chosen frame, for a human to look at.

Left: the original frame (no M3 boxes) with a dot at each feet point and the region lines.
Right: the density map laid over the same frame.

From backend-m4-density:
    ..\\icbps-backend-m1-m2\\.venv\\Scripts\\python.exe -m m4_density.scripts.visualize_density <video_id> --out ..\\evidence\\M4_density_samples
By default it draws the first, peak and last sampled frames.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import m4_density.scripts._paths  # noqa: F401  (must come before the app / m3_yolo imports)

import cv2
import numpy as np

from app.config import Settings
from app.services.frame_extraction import iter_frames
from app.services.video_storage import find_video
from m3_yolo.api import detection_dir
from m3_yolo.pipeline import REPORT_NAME
from m4_density.api import density_dir
from m4_density.services.analysis import MAPS_NAME, RESULT_NAME
from m4_density.services.density import feet_points

BANNER = 44


def _banner(image: np.ndarray, text: str) -> np.ndarray:
    strip = np.zeros((BANNER, image.shape[1], 3), dtype=np.uint8)
    cv2.putText(strip, text, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([strip, image])


def render(frame_image: np.ndarray, density: np.ndarray, info: dict, points: np.ndarray,
           regions: list[dict], vmax: float) -> np.ndarray:
    height, width = frame_image.shape[:2]

    left = frame_image.copy()
    for region in regions:
        x1, y1, x2, y2 = (int(round(v)) for v in region["bbox_px"])
        cv2.rectangle(left, (x1, y1), (x2, y2), (255, 255, 255), 1)
        count = next(r["count"] for r in info["regions"]
                     if r["region_id"] == region["region_id"])
        cv2.putText(left, f"{region['region_id']}: {count}", (x1 + 4, y1 + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    for x, y in points:
        cv2.circle(left, (int(x), int(min(y, height - 1))), 3, (0, 0, 255), -1)

    # Same colour scale (0..vmax) on every PNG, so frames can be compared.
    scaled = np.clip(density / vmax, 0, 1)
    grid_image = cv2.resize(scaled, (width, height), interpolation=cv2.INTER_NEAREST)
    colours = cv2.applyColorMap((grid_image * 255).astype(np.uint8), cv2.COLORMAP_JET)
    right = cv2.addWeighted(frame_image, 0.45, colours, 0.55, 0)

    left = _banner(left, f"frame {info['frame_index']}  count {info['person_count']}  "
                         "red dot = feet point, label = region count")
    right = _banner(right, f"density map: sum {info['density_map_sum']:.3f}, "
                           f"colour 0 to {vmax:.2f} people/cell (blue to red)")
    return np.hstack([left, np.zeros((left.shape[0], 6, 3), dtype=np.uint8), right])


def visualize(video_id: str, out_dir: Path, frame_indices: list[int] | None = None,
              settings: Settings | None = None, prefix: str = "M4_visual") -> list[Path]:
    video_path = find_video(video_id, settings or Settings())
    result = json.loads((density_dir(video_path) / RESULT_NAME).read_text(encoding="utf-8"))
    report = json.loads((detection_dir(video_path) / REPORT_NAME).read_text(encoding="utf-8"))
    maps = np.load(density_dir(video_path) / MAPS_NAME)

    by_index = {f["frame_index"]: f for f in result["frames"]}
    if not frame_indices:
        frame_indices = [result["frames"][0]["frame_index"],
                         result["summary"]["peak_frame_index"],
                         result["frames"][-1]["frame_index"]]
    wanted = list(dict.fromkeys(frame_indices))
    unknown = [i for i in wanted if i not in by_index]
    if unknown:
        raise SystemExit(f"Not sampled frames: {unknown}")

    detections = {f["frame_index"]: f["detections"] for f in report["frames"]}
    vmax = float(maps[[by_index[i]["map_index"] for i in wanted]].max()) or 1.0
    sampling, config = result["input"]["sampling"], result["config"]

    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for sample in iter_frames(video_path, config["sampling_fps"], sampling["max_side"]):
        if sample.index not in wanted:
            continue
        info = by_index[sample.index]
        picture = render(sample.image, maps[info["map_index"]], info,
                         feet_points(detections[sample.index]), result["regions"], vmax)
        path = out_dir / f"{prefix}_frame_{sample.index:06d}.png"
        if not cv2.imwrite(str(path), picture):
            raise SystemExit(f"Could not write {path}")
        written.append(path)
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw M4 density maps over video frames.")
    parser.add_argument("video_id")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", type=int, nargs="*", help="source frame numbers")
    args = parser.parse_args()
    for written_path in visualize(args.video_id, args.out, args.frames):
        print(written_path)
