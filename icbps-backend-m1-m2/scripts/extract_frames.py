"""Command-line tool: extract sampled frames from any video file.

Run (from the backend folder):
    python -m scripts.extract_frames path\\to\\video.mp4 --out storage\\frames_demo --fps 5 --max-side 640
"""
from __future__ import annotations

import argparse
from pathlib import Path

from app.services.frame_extraction import save_frames

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract sampled frames from a video.")
    parser.add_argument("video", type=Path, help="input video file")
    parser.add_argument("--out", type=Path, required=True, help="output folder for JPEG frames")
    parser.add_argument("--fps", type=float, default=5.0, help="frames to keep per second")
    parser.add_argument("--max-side", type=int, default=640, help="longest side in pixels")
    args = parser.parse_args()

    result = save_frames(args.video, args.out, target_fps=args.fps, max_side=args.max_side)
    print(f"Source fps:     {result.source_fps:.2f}")
    print(f"Kept every:     {result.step} frame(s)  ->  effective {result.effective_fps:.2f} fps")
    print(f"Frames written: {result.frame_count}")
    print(f"Folder:         {result.out_dir}")
    print(f"Manifest:       {result.manifest_path}")
