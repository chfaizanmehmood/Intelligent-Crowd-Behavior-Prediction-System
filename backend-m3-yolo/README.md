# ICBPS M3: YOLOv8 person detection

Detects people (COCO class 0) in an uploaded video using YOLOv8n on CPU, with a 0.25
confidence threshold. Reuses the M1/M2 backend (`../icbps-backend-m1-m2`) for video lookup
(`find_video`), validation (`read_video_info`) and frame sampling (`iter_frames`).
It is served by the same FastAPI app.

## Setup (uses the M1/M2 venv)

```powershell
cd ..\icbps-backend-m1-m2
.venv\Scripts\Activate.ps1
pip install -r requirements.txt     # adds ultralytics (and PyTorch)
```

`yolov8n.pt` is downloaded to `backend-m3-yolo/models/` on the first real detection.

## API (run `uvicorn app.main:app --reload` from icbps-backend-m1-m2)

- `POST /api/videos/{videoId}/detect` runs detection and returns per-frame counts plus a summary.
- `GET /api/videos/{videoId}/detections` returns the full JSON report.

Output: `storage/videos/<videoId>/detection/report.json` and `detection/annotated/frame_*.jpg`.
Errors: `404 video_not_found`, `404 not_detected`, `422 video_unreadable`, `503 detector_unavailable`.

## Command line

```powershell
cd backend-m3-yolo
python -m m3_yolo.cli ..\icbps-backend-m1-m2\storage\sample_720p_30fps.mp4 --out output\demo
```

## Report format (`report.json`)

Each entry in `frames` has `frame_index` (the frame number in the source video), `timestamp_s`,
`person_count`, `detections` (`bbox` [x1, y1, x2, y2] in pixels of `frame_size`, and
`confidence`) and `annotated_frame`. There is also a `summary` (mean/max counts, timing),
plus `detector`, `sampling`, `source_size` and `frame_size`.

## Tests (mocked YOLO, no weights downloaded)

```powershell
cd backend-m3-yolo
..\icbps-backend-m1-m2\.venv\Scripts\python.exe -m pytest -v
```

## Files

| File | Purpose |
| --- | --- |
| `m3_yolo/config.py` | Detection settings (weights, conf, device, sampling) |
| `m3_yolo/detector.py` | YOLOv8 wrapper, person-class filtering |
| `m3_yolo/pipeline.py` | Runs detection over M1/M2 frames, saves annotated frames and the report |
| `m3_yolo/api.py` | FastAPI router mounted by `icbps-backend-m1-m2/app/main.py` |
| `m3_yolo/cli.py` | Command-line runner |
| `tests/` | Detector, pipeline and API tests |
