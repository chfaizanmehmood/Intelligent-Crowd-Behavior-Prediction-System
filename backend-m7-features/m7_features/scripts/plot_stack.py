"""Sanity figure from the SAVED stack: density and flow size for three steps.

From backend-m7-features:
    ..\\icbps-backend-m1-m2\\.venv\\Scripts\\python.exe -m m7_features.scripts.plot_stack <video_id> --out ..\\evidence\\M7_stack_samples.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import m7_features.scripts._paths  # noqa: F401

from app.config import Settings
from app.services.video_storage import find_video
from m7_features.api import features_dir
from m7_features.services.builder import FEATURES_NAME, MANIFEST_NAME


def plot(folder: Path, out_path: Path, steps: list[int] | None = None) -> Path:
    manifest = json.loads((folder / MANIFEST_NAME).read_text(encoding="utf-8"))
    features = np.load(folder / FEATURES_NAME)
    steps = steps or [0, len(features) // 2, len(features) - 1]
    density = features[steps, 0]
    # Length of (flow_x_norm, flow_y_norm), computed here only for the picture.
    magnitude = np.hypot(features[steps, 1], features[steps, 2])

    figure, axes = plt.subplots(2, len(steps), figsize=(4.4 * len(steps), 6), squeeze=False)
    for row, (data, label) in enumerate(((density, "density (people per cell)"),
                                         (magnitude, "flow size (frame fraction per step)"))):
        for col, step in enumerate(steps):
            image = axes[row, col].imshow(data[col], vmin=0, vmax=float(data.max()) or 1.0,
                                          cmap="viridis" if row == 0 else "magma")
            frame, time = manifest["steps"]["frame_index"][step], manifest["steps"]["time_s"][step]
            extra = f", sum {data[col].sum():.2f}" if row == 0 else f", max {data[col].max():.4f}"
            axes[row, col].set_title(f"step {step}: frame {frame} ({time} s){extra}", fontsize=9)
        figure.colorbar(image, ax=axes[row, :].tolist(), label=label, shrink=0.85)
    figure.suptitle(f"M7 saved stack {tuple(features.shape)}, video {manifest['video_id']} "
                    "(same colour scale along each row; grid cells, not scaled data)", fontsize=10)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=110)
    plt.close(figure)
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot three steps of the saved M7 stack.")
    parser.add_argument("video_id")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, nargs="*")
    args = parser.parse_args()
    print(plot(features_dir(find_video(args.video_id, Settings())), args.out, args.steps))
