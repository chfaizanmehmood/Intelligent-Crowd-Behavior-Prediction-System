"""Visual check of M5 on CLEAN frames (never M3's annotated pictures). For a human to look at.

Left: one arrow per grid cell that is not almost still (from flow_cells.npz). Yellow = crowd
cell, red = outside the crowd mask. Arrow length = movement per step x ARROW_SCALE.
Right: dense per-pixel flow as colour (hue = direction, strength = speed), which also shows
motion that is not a person, such as shadows and noise.

From backend-m5-flow:
    ..\\icbps-backend-m1-m2\\.venv\\Scripts\\python.exe -m m5_flow.scripts.visualize_flow <video_id> --out ..\\evidence\\M5_flow_samples
By default it draws the first flow step, the fastest crowd step and the last step.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import m5_flow.scripts._paths  # noqa: F401  (must come before the project imports)

import cv2
import numpy as np

from app.config import Settings
from app.services.frame_extraction import iter_frames
from app.services.video_storage import find_video
from m4_density.shared_config import FlowConfig
from m5_flow.api import flow_dir
from m5_flow.services.analysis import CELLS_NAME, RESULT_NAME
from m5_flow.services.flow_maths import dense_flow

ARROW_SCALE = 4.0
ZOOM = 2  # enlarge so single arrows can be read
FULL_COLOUR_PX = 8.0  # movement per step that gives the strongest colour


def _banner(image: np.ndarray, lines: list[str]) -> np.ndarray:
    strip = np.zeros((26 * len(lines) + 8, image.shape[1], 3), dtype=np.uint8)
    for i, text in enumerate(lines):
        cv2.putText(strip, text, (8, 24 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([strip, image])


def render(previous: np.ndarray, current: np.ndarray, cells: dict, k: int, info: dict,
           still_norm_step: float, flow_config: FlowConfig) -> np.ndarray:
    height, width = current.shape[:2]
    left = cv2.resize(current, (width * ZOOM, height * ZOOM), interpolation=cv2.INTER_CUBIC)
    grid_h, grid_w = cells["crowd_mask"][k].shape
    for row in range(grid_h):
        for col in range(grid_w):
            if cells["speed_norm_step"][k, row, col] < still_norm_step:
                continue
            x = (col + 0.5) * width / grid_w * ZOOM
            y = (row + 0.5) * height / grid_h * ZOOM
            end = (x + cells["dx_px_step"][k, row, col] * ARROW_SCALE * ZOOM,
                   y + cells["dy_px_step"][k, row, col] * ARROW_SCALE * ZOOM)
            colour = (0, 215, 255) if cells["crowd_mask"][k, row, col] else (0, 0, 220)
            cv2.arrowedLine(left, (int(x), int(y)), (int(end[0]), int(end[1])), colour, 2,
                            cv2.LINE_AA, tipLength=0.3)

    flow = dense_flow(cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY),
                      cv2.cvtColor(current, cv2.COLOR_BGR2GRAY), flow_config)
    magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1], angleInDegrees=True)
    hsv = np.zeros((height, width, 3), dtype=np.uint8)
    hsv[..., 0] = (angle / 2).astype(np.uint8)  # OpenCV hue runs 0..179
    hsv[..., 1] = 255
    strength = np.clip(magnitude / FULL_COLOUR_PX, 0, 1)[..., None]
    hsv[..., 2] = 255
    colour = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    right = (current * (1 - strength) + colour * strength).astype(np.uint8)
    right = cv2.resize(right, (width * ZOOM, height * ZOOM), interpolation=cv2.INTER_NEAREST)

    crowd = info["crowd_only"]
    left = _banner(left, [
        f"flow {info['previous_frame_index']} -> {info['frame_index']}: arrows x{ARROW_SCALE:.0f}, "
        "yellow = crowd cell, red = other",
        f"crowd speed {crowd['speed_px_step']} px/step, coherence {crowd['direction_coherence']}"])
    right = _banner(right, ["dense flow colour: red=right, green=down, cyan=left, purple=up",
                            f"strongest colour = {FULL_COLOUR_PX:.0f} px per step or more"])
    return np.hstack([left, np.zeros((left.shape[0], 8, 3), dtype=np.uint8), right])


def visualize(video_id: str, out_dir: Path, frame_indices: list[int] | None = None,
              settings: Settings | None = None) -> list[Path]:
    video_path = find_video(video_id, settings or Settings())
    result = json.loads((flow_dir(video_path) / RESULT_NAME).read_text(encoding="utf-8"))
    with np.load(flow_dir(video_path) / CELLS_NAME) as saved:
        cells = {key: saved[key] for key in saved.files}
    by_index = {f["frame_index"]: f for f in result["frames"]}
    if not frame_indices:
        fastest = result["summary"]["crowd_only"]["max_speed"]
        frame_indices = [result["frames"][0]["frame_index"],
                         fastest["frame_index"] if fastest else result["frames"][len(by_index) // 2]["frame_index"],
                         result["frames"][-1]["frame_index"]]
    wanted = list(dict.fromkeys(frame_indices))
    unknown = [i for i in wanted if i not in by_index]
    if unknown:
        raise SystemExit(f"No flow step ends at frame(s): {unknown}")

    config = result["config"]
    flow_config = FlowConfig(**{k: config[k] for k in FlowConfig.__dataclass_fields__})
    out_dir.mkdir(parents=True, exist_ok=True)
    written, previous = [], None
    for sample in iter_frames(video_path, config["sampling_fps"], config["max_side"]):
        if sample.index in wanted:
            info = by_index[sample.index]
            picture = render(previous, sample.image, cells, info["flow_index"], info,
                             config["still_speed_norm_per_step"], flow_config)
            path = out_dir / f"M5_flow_frame_{sample.index:06d}.png"
            if not cv2.imwrite(str(path), picture):
                raise SystemExit(f"Could not write {path}")
            written.append(path)
        previous = sample.image
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw M5 flow on clean video frames.")
    parser.add_argument("video_id")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", type=int, nargs="*", help="LATER frame of each flow step")
    args = parser.parse_args()
    for written_path in visualize(args.video_id, args.out, args.frames):
        print(written_path)
