# ICBPS Backend (work in progress)

Python / FastAPI backend for the Intelligent Crowd Behavior Prediction System.

## Status

| Module | State | Evidence |
| --- | --- | --- |
| Video upload and validation (`/api/upload-video`) | Implemented, tested | `pytest` (see below) |
| Frame extraction and preprocessing | Implemented, tested | `pytest`, `scripts/extract_frames.py` |
| YOLO person detection | Implemented, tested | `../backend-m3-yolo` |
| Crowd density estimation | Implemented, tested | `../backend-m4-density` |
| Optical flow | Implemented, tested | `../backend-m5-flow` |
| Abnormal behaviour rules (rule-based, not validated) | Implemented, tested | `../backend-m6-abnormal` |
| Spatiotemporal features for the ConvLSTM | Implemented, tested | `../backend-m7-features` |
| Integrated pipeline (detection to features) | Implemented, tested | `../backend-pipeline` |
| ConvLSTM prediction, risk classes, alerts | Not started | - |
| Authentication, logging, database | Not started | - |

This folder holds the first two modules and the API app that mounts all the others. Accuracy on real
crowd footage has not been measured; see `STATUS.md` in the repository root for the details of each
module. Most tests use a **synthetic** video (moving circles) or stand-ins for the models. They are not
crowd footage.

## Setup on Windows (PowerShell, VS Code terminal)

```powershell
cd icbps-backend-m1-m2
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If activation is blocked: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate again.
Your prompt should now start with `(.venv)`.

## Run the tests

```powershell
pytest -v
```

Success looks like `25 passed` at the end.

## Run the API

```powershell
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs, choose `POST /api/upload-video`, click "Try it out", pick a video, Execute.
Or from a second terminal:

```powershell
python -m scripts.make_sample_video storage\sample.avi
curl.exe -F "file=@storage\sample.avi" http://127.0.0.1:8000/api/upload-video
```

| Upload | Result |
| --- | --- |
| Valid video | `201` with `videoId`, fps, frame count, size |
| Wrong extension (e.g. `.txt`) | `415 unsupported_format` |
| Corrupted file renamed to `.mp4` | `422 video_unreadable` |
| Empty file | `422 empty_file` |
| Larger than the limit (500 MB, see `app/config.py`) | `413 file_too_large` |

Rejected uploads leave nothing on disk.

## Extract frames from any video

```powershell
python -m scripts.extract_frames path\to\video.mp4 --out storage\frames_demo --fps 5 --max-side 640
```

Writes `frame_000000.jpg`, ... plus `manifest.json` (source fps, step, effective fps, frame list).

## What each file does

| File | Purpose |
| --- | --- |
| `app/config.py` | Limits and paths (upload size, allowed formats, storage folder) |
| `app/services/video_validation.py` | Extension check; opens the file with OpenCV to read fps, size, length |
| `app/services/video_storage.py` | Saves an upload under a random id, writes `meta.json`, cleans up on failure |
| `app/services/frame_extraction.py` | Samples frames at a target fps and resizes them (generator and JPEG writer) |
| `app/main.py` | The FastAPI app and its endpoints |
| `scripts/make_sample_video.py` | Makes a small synthetic test video |
| `scripts/extract_frames.py` | Command-line frame extractor |
| `tests/` | Automated tests |
