"""Make the M1/M2 (app) and M3 (m3_yolo) folders importable for command-line scripts."""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]  # D:\ICBPS

for folder in ("icbps-backend-m1-m2", "backend-m3-yolo"):
    path = str(PROJECT_ROOT / folder)
    if path not in sys.path:
        sys.path.append(path)
