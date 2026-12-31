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
   -> ConvLSTM -> Safe / Warning / Dangerous -> alerts
```

| Folder | What it does |
| --- | --- |
| `icbps-backend-m1-m2` | Video upload, checking and storage; frame sampling; the API app that mounts every module |
| `backend-m3-yolo` | Person detection with YOLOv8n on the CPU |
| `backend-m4-density` | Crowd counts, density maps on a fixed grid, region statistics, centre of mass |
| `backend-m5-flow` | Optical flow: speed, direction and opposing movement per region |
| `backend-m6-abnormal` | Rule-based indicators (density build-up, opposing flow, sudden acceleration, stop-and-go, panic-like movement, bottleneck-like congestion) |
| `backend-m7-features` | Packs the results into arrays and windows ready to train a ConvLSTM |
| `backend-m8-convlstm` | ConvLSTM training, testing and experiments |
| `backend-m9-risk` | Turns the model output into Safe / Warning / Dangerous |
| `backend-m10-alerts` | Creates alerts from the risk levels |
| `backend-pipeline` | One request that runs all of the above, and one that returns the combined results |
| `evidence` | Saved test output, real-run results and charts |
| `STATUS.md` | What is written, run and tested for each part, and what is not |

## What is not done yet, and limits

- **Early prediction is not achieved.** The ConvLSTM detects panic-like movement shortly after it starts, in staged
  videos. A simple baseline is similar or better at this, and results are lower in places the model has not seen.
- The longer crowding forecast is an experiment on **simulated** crowds only.
- **Person-counting accuracy has not been measured**, and there are false alarms. See `STATUS.md` for the numbers.
- The behaviour rules and the risk limits are the project's own definitions.
- The trained model file is not in this repository (`data/models/convlstm_h32-32_s0.pt`); ask the project team for it.

## Run it (Windows, PowerShell, Python 3.10 or newer)

Set up once:

```powershell
cd icbps-backend-m1-m2
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create the PostgreSQL database once. The script asks for your PostgreSQL password and writes a private `.env` file
that must never be uploaded:

```powershell
python ..\backend-pipeline\scripts\setup_database.py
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
- Videos and arrays are saved under `icbps-backend-m1-m2/storage/`, which is not tracked by Git. Users, results,
  predictions, alerts and the activity log are stored in PostgreSQL.
- The dashboard is on the `frontend` branch.
- No physical units (metres, km/h) are used because the cameras are not calibrated.
