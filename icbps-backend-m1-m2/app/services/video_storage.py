"""Save an uploaded video safely and record its metadata.

Layout on disk:
    storage/videos/<video_id>/original<ext>   the video itself
    storage/videos/<video_id>/meta.json       metadata (size, fps, upload time...)

The folder and file names are generated here (a random id), never taken from the
uploaded filename, so a malicious name such as "../../x.mp4" cannot escape the
storage folder. The original name is kept only inside meta.json.
"""
from __future__ import annotations

import json
import re
import shutil
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO

from app.config import Settings
from app.services.video_validation import (
    EmptyFileError,
    FileTooLargeError,
    VideoInfo,
    VideoUnreadableError,
    VideoValidationError,
    check_extension,
    read_video_info,
)

_VIDEO_ID_RE = re.compile(r"^[0-9a-f]{32}$")


@dataclass(frozen=True)
class StoredVideo:
    video_id: str
    path: Path
    original_filename: str
    size_bytes: int
    uploaded_at: str
    info: VideoInfo


def _videos_root(settings: Settings) -> Path:
    return settings.storage_dir / "videos"


def store_video(stream: BinaryIO, filename: str, settings: Settings) -> StoredVideo:
    """Validate and store an uploaded video. Raises VideoValidationError subclasses.

    On any failure nothing is left behind on disk.
    """
    ext = check_extension(filename, settings.allowed_extensions)

    video_id = uuid.uuid4().hex
    video_dir = _videos_root(settings) / video_id
    video_dir.mkdir(parents=True, exist_ok=False)
    video_path = video_dir / f"original{ext}"

    try:
        size = 0
        with open(video_path, "wb") as out:
            while True:
                chunk = stream.read(settings.chunk_size)
                if not chunk:
                    break
                size += len(chunk)
                if size > settings.max_upload_bytes:
                    raise FileTooLargeError(
                        f"File exceeds the {settings.max_upload_bytes // (1024 * 1024)} MB limit."
                    )
                out.write(chunk)

        if size == 0:
            raise EmptyFileError("The uploaded file is empty.")

        info = read_video_info(video_path)  # raises VideoUnreadableError if corrupt

        original_name = Path(filename).name
        uploaded_at = datetime.now(timezone.utc).isoformat()
        meta = {
            "video_id": video_id,
            "original_filename": original_name,
            "stored_file": video_path.name,
            "size_bytes": size,
            "uploaded_at": uploaded_at,
            "info": asdict(info),
        }
        (video_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        return StoredVideo(video_id, video_path, original_name, size, uploaded_at, info)
    except Exception:
        shutil.rmtree(video_dir, ignore_errors=True)
        raise


def find_video(video_id: str, settings: Settings) -> Path:
    """Return the stored video's path for an id, or raise VideoUnreadableError.

    The id must be 32 hex characters, which blocks path tricks like "../".
    """
    if not _VIDEO_ID_RE.match(video_id):
        raise VideoUnreadableError("Invalid video id.")
    video_dir = _videos_root(settings) / video_id
    matches = list(video_dir.glob("original.*"))
    if not matches:
        raise VideoUnreadableError("No video with this id.")
    return matches[0]
