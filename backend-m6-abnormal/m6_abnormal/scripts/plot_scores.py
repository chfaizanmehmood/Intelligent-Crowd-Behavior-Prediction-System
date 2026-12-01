"""Plot every indicator score over time from the saved behaviour.json.

Uses matplotlib, which is already installed in the venv because ultralytics (M3) depends on it.

From backend-m6-abnormal:
    ..\\icbps-backend-m1-m2\\.venv\\Scripts\\python.exe -m m6_abnormal.scripts.plot_scores <video_id> --out ..\\evidence\\M6_scores.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file; no window needed
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[3]  # D:\ICBPS
BEHAVIOUR_PATH = ("icbps-backend-m1-m2", "storage", "videos")


def plot(result: dict, out_path: Path) -> Path:
    rows = result["frames"]
    times = [r["timestamp_s"] for r in rows]
    names = list(result["summary"]["indicators"])
    half = 0.5 / result["input"]["effective_fps"]
    figure, axes = plt.subplots(len(names), 1, figsize=(11, 12), sharex=True)
    for axis, name in zip(axes, names):
        axis.plot(times, [r[f"{name}_score"] for r in rows], color="#1f4e79", linewidth=1.5)
        axis.axhline(0.5, color="#b00020", linestyle="--", linewidth=0.9)
        for row in rows:
            time = row["timestamp_s"]
            if not row[f"{name}_evaluable"]:
                axis.axvspan(time - half, time + half, color="0.85", linewidth=0)
            if row[f"{name}_active"]:
                axis.axvspan(time - half, time + half, color="#f4a582", alpha=0.6, linewidth=0)
        info = result["summary"]["indicators"][name]
        axis.set_title(f"{name}: {info['events']} event(s), active {info['active_steps']} of "
                       f"{len(rows)} steps", fontsize=10, loc="left")
        axis.set_ylim(-0.03, 1.03)
        axis.set_ylabel("score")
    axes[-1].set_xlabel("video time (s)")
    figure.suptitle(
        f"M6 rule scores, video {result['video_id']}\n"
        "dashed line 0.5 = threshold; orange = inside an event; grey = not enough data (score unknown)\n"
        "opposing_flow (v2): events also need both streams and a crowded region, so a high score alone is no event\n"
        "Operational rules, NOT ground truth; not validated on labelled abnormal footage",
        fontsize=10)
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=110)
    plt.close(figure)
    return out_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Plot M6 indicator scores over time.")
    parser.add_argument("video_id")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    path = PROJECT_ROOT.joinpath(*BEHAVIOUR_PATH, args.video_id, "behaviour", "behaviour.json")
    if not path.is_file():
        sys.exit(f"No behaviour.json at {path}. Run POST /api/analyze-behaviour first.")
    print(plot(json.loads(path.read_text(encoding="utf-8")), args.out))


if __name__ == "__main__":
    main()
