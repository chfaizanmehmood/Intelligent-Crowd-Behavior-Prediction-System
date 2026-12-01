"""List several videos' M7 manifests in one dataset_index.json, for later training.

It only collects references. It adds no labels, does no scaling and makes no train/test split.

From backend-m7-features:
    ..\\icbps-backend-m1-m2\\.venv\\Scripts\\python.exe -m m7_features.scripts.build_dataset_index <video_id> [<video_id> ...] --out dataset_index.json
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import m7_features.scripts._paths  # noqa: F401  (must come before the project imports)

from app.config import Settings
from app.services.video_storage import find_video
from app.services.video_validation import VideoUnreadableError
from m7_features.api import features_dir
from m7_features.services.builder import MANIFEST_NAME

# These must be identical, or the arrays cannot be fed to one model.
MUST_MATCH = ("grid", "channels", "scalar_columns", "scaled")


def build_index(entries: list[tuple[Path, bool]]) -> dict:
    """`entries` are (manifest path, is_synthetic). Raises ValueError if they do not fit."""
    if not entries:
        raise ValueError("no manifests given")
    rows, first, warnings, seen = [], None, [], set()
    for path, synthetic in entries:
        if not path.is_file():
            raise ValueError(f"manifest not found: {path}")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest["video_id"] in seen:
            raise ValueError(f"video {manifest['video_id']} is listed twice")
        seen.add(manifest["video_id"])
        window = (manifest["windows"]["window_steps"], manifest["windows"]["window_stride"])
        if first is None:
            first, first_window = manifest, window
        else:
            for key in MUST_MATCH:
                if manifest[key] != first[key]:
                    raise ValueError(f"{manifest['video_id']}: '{key}' differs from the first video")
            if window != first_window:
                raise ValueError(f"{manifest['video_id']}: window settings differ")
            if manifest["sampling"]["effective_fps"] != first["sampling"]["effective_fps"]:
                warnings.append(f"{manifest['video_id']}: effective fps "
                                f"{manifest['sampling']['effective_fps']} differs from "
                                f"{first['sampling']['effective_fps']}, so a step lasts a different time")
        rows.append({"video_id": manifest["video_id"], "synthetic": synthetic,
                     "manifest_path": str(path), "features_shape": manifest["shapes"]["features"],
                     "scalars_shape": manifest["shapes"]["scalars"],
                     "steps": manifest["steps"]["count"], "windows": manifest["windows"]["count"],
                     "effective_fps": manifest["sampling"]["effective_fps"],
                     "frame_size": manifest["frame_size"]})
    real = [r for r in rows if not r["synthetic"]]
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "grid": first["grid"], "channels": [c["name"] for c in first["channels"]],
        "scalar_columns": first["scalar_columns"],
        "window_steps": first_window[0], "window_stride": first_window[1],
        "videos": rows,
        "totals": {"real_videos": len(real), "synthetic_videos": len(rows) - len(real),
                   "real_windows": sum(r["windows"] for r in real),
                   "synthetic_windows": sum(r["windows"] for r in rows if r["synthetic"])},
        "warnings": warnings,
        "notes": ["No labels. Values are not scaled. Split train/test by video, not by window.",
                  "Entries marked synthetic are made-up test data and must not be used for training."],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build dataset_index.json from M7 manifests.")
    parser.add_argument("video_ids", nargs="*")
    parser.add_argument("--synthetic-manifest", type=Path, action="append", default=[],
                        help="path to a SYNTHETIC manifest; it is labelled synthetic")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        entries = [(features_dir(find_video(v, Settings())) / MANIFEST_NAME, False)
                   for v in args.video_ids]
        entries += [(path, True) for path in args.synthetic_manifest]
        index = build_index(entries)
    except (ValueError, VideoUnreadableError) as err:
        sys.exit(f"error: {err}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"{args.out}: {index['totals']}")


if __name__ == "__main__":
    main()
