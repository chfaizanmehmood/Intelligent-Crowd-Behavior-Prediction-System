"""Make the earlier module folders importable for command-line scripts."""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]  # D:\ICBPS

for folder in ("icbps-backend-m1-m2", "backend-m3-yolo", "backend-m4-density", "backend-m5-flow",
               "backend-m6-abnormal"):
    path = str(PROJECT_ROOT / folder)
    if path not in sys.path:
        sys.path.append(path)
