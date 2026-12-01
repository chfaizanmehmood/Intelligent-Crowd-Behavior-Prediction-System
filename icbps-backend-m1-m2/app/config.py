"""Central settings for the backend.

All limits live here so tests can change them (for example a tiny upload limit)
without editing the code that uses them.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# backend/ folder (this file is backend/app/config.py)
BACKEND_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    # Where uploaded videos and their metadata are stored (ignored by Git).
    storage_dir: Path = BACKEND_ROOT / "storage"
    # Largest accepted upload. 500 MB is an adjustable choice, not a requirement.
    max_upload_bytes: int = 500 * 1024 * 1024
    # Formats accepted by validation (Phase 1: "validate supported formats").
    allowed_extensions: tuple[str, ...] = (".mp4", ".avi", ".mov", ".mkv")
    # Upload is copied to disk in chunks so a big video never sits fully in RAM.
    chunk_size: int = 1024 * 1024
