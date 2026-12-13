# Intelligent-Crowd-Behavior-Prediction-System

A final-year project that analyses recorded crowd videos to measure how a crowd is behaving, so that
a risky situation can be spotted early. It looks at the crowd as a **group only**: it does not
recognise people or follow individuals.

## What works today

The analysis backend (Python, FastAPI) takes a video and produces numbers and arrays for every
sampled frame:

```
upload and check -> sample frames -> find people (YOLOv8n) -> density map and counts
   -> movement (optical flow) -> rule-based behaviour indicators -> arrays for a ConvLSTM
```

| Folder | What it does |
| --- | --- |
| `icbps-backend-m1-m2` | Video upload, checking and storage; frame sampling; the API app that mounts every module |
| `backend-m3-yolo` | Person detection with YOLOv8n on the CPU |
| `backend-m4-density` | Crowd counts, density maps on a fixed grid, region statistics, centre of mass |
| `backend-m5-flow` | Optical flow: speed, direction and opposing movement per region |
| `backend-m6-abnormal` | Rule-based indicators (density build-up, opposing flow, sudden acceleration, stop-and-go, panic-like movement, bottleneck-like congestion) |
| `backend-m7-features` | Packs the results into arrays and windows ready to train a ConvLSTM |
| `backend-pipeline` | One request that runs all of the above, and one that returns the combined results |
| `evidence` | Saved test output, real-run results and charts |
| `STATUS.md` | What is written, run and tested for each part, and what is not |

## What is not done yet

- The **ConvLSTM prediction model**, the Safe / Warning / Dangerous classification and the alerts.
  The features it needs are ready, but no model has been trained and there are no labels yet.
- The database (PostgreSQL is planned), authentication, activity logging and the connection between
  the dashboard and the backend. The dashboard screens are on the `frontend` branch and show mock data.
- **No accuracy has been measured** for counting, movement or the behaviour rules. The behaviour
  rules are the project's own definitions and have not been checked against labelled abnormal
  footage. Everything was run on one short real clip, so treat all results as a demonstration that
  the pipeline works, not as proof that it detects dangerous crowds.

## Run it (Windows, PowerShell, Python 3.10 or newer)

Set up once:

```powershell
cd icbps-backend-m1-m2
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The YOLOv8n weights file is downloaded automatically the first time real detection runs.

Start the API:

```powershell
uvicorn app.main:app
```

Open http://127.0.0.1:8000/docs. A simple first try: `POST /api/upload-video` with a short video,
copy the returned `videoId`, then `POST /api/analyze-video/{videoId}` and
`GET /api/results/{videoId}`. Each module's own README lists its endpoints and error codes.

Run all tests from the repository root (this takes a little while):

```powershell
powershell -ExecutionPolicy Bypass -File .\run_all_tests.ps1
```

A few tests are skipped when the sample video used for the real runs is not present. The video is
not included in this repository.

## Notes

- Every module is developed and tested on a CPU; no graphics card is needed.
- Results are saved as files under `icbps-backend-m1-m2/storage/`, which is not tracked by Git.
- No physical units (metres, km/h) are used because the cameras are not calibrated.
