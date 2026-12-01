# ICBPS M4: crowd density estimation and movement analysis

M4 turns M3's saved person detections into numbers per sampled frame: a person count, a density
map on a fixed grid, counts for 9 regions, changes over time and the crowd's centre of mass.
It does **not** run its own YOLO pipeline.

```
M3 detection/report.json  ->  check it  ->  per-frame maths  ->  density/density.json
                                                                 density/density_maps.npy
```

## Setup

Nothing to install. M4 uses the M1/M2 virtual environment (`numpy` and `opencv` are already in it).
**No new dependencies.**

## Commands (Windows PowerShell)

Run the tests:

```powershell
cd D:\ICBPS\backend-m4-density
```

```powershell
..\icbps-backend-m1-m2\.venv\Scripts\python.exe -m pytest -v
```

Expected last line: `69 passed` (1 deprecation warning from FastAPI's test client). On a machine
without the stored real report, you see `68 passed, 1 skipped`.

Start the API (keep this window open):

```powershell
D:\ICBPS\icbps-backend-m1-m2\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir D:\ICBPS\icbps-backend-m1-m2
```

Then, in a second window, run the analysis and read the result. Swagger: http://127.0.0.1:8000/docs

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/analyze-density/7c8017c46d0743888e9cd732a6701518
```

```powershell
curl.exe http://127.0.0.1:8000/api/density/7c8017c46d0743888e9cd732a6701518
```

The first answers with `"status":"density_analyzed"` and a summary; the second returns all of `density.json`.

Draw the visual check (run after the analysis, from `D:\ICBPS\backend-m4-density`):

```powershell
..\icbps-backend-m1-m2\.venv\Scripts\python.exe -m m4_density.scripts.visualize_density 7c8017c46d0743888e9cd732a6701518 --out ..\evidence
```

It prints the paths of 3 PNGs (first, peak and last frame). Add `--frames 100 200` to choose others.

## API

| Endpoint | What it does |
| --- | --- |
| `POST /api/analyze-density/{video_id}` | Analyses and saves. If there is no M3 report it calls M3 once; with `?run_detection_if_missing=false` it returns an error instead |
| `GET /api/density/{video_id}` | Returns the saved `density.json` |

Errors use `{"detail":{"error":code,"message":...}}`:

| Status and code | Meaning |
| --- | --- |
| `404 video_not_found` | Unknown or badly formed video id |
| `404 detection_report_missing` | No M3 report, and running M3 was switched off |
| `404 not_computed` | `GET` before any successful analysis |
| `422 invalid_detection_report` | For example `person_count` differs from the number of boxes, a box is outside the frame, or frames are out of order or missing |
| `422 config_mismatch` | The shared config disagrees with how M3 sampled, or the grid shape does not match the frame |
| `422 video_unreadable` | M3 had to run and could not read the video |
| `503 detector_unavailable` | M3 had to run and YOLO could not load |

## The shared config (M5 and M7 must read this too)

`m4_density/shared_config.py`, class `AnalysisConfig`: grid 32x18, regions 3x3, Gaussian width
1 cell, smoothing window 5 frames. `sampling_fps` (5) and `max_side` (640) are **read from M3's
`DetectionSettings`**, so each number is written in one place only.

## How the numbers are calculated

* **Person count:** number of YOLO boxes in the frame.
* **Feet point:** bottom-centre of the box, used instead of the box centre because it is where the
  person stands on the ground.
* **Density map:** each person is a small Gaussian around the feet point (cut off about 3 cells
  away). Cells outside the grid do not exist, and each person's weights are divided by their own
  sum, so each person adds exactly 1 and `map.sum()` equals the count.
* **Image density:** `count * 10000 / area in pixels` (frame or region).
* **Regions:** `r0c0` is top-left, `r2c2` bottom-right. 32 columns do not divide by 3, so the
  columns are 11, 11 and 10 cells wide (220, 220, 200 px). Rows are 6 cells (120 px) each.
  A person is counted in the one region that holds their feet, so region counts add up to the total.
* **Share:** region count / frame count (0 when the frame is empty).
* **Changes:** current minus previous sampled frame (`null` for the first frame).
* **Smoothed count:** average of this frame and up to 4 earlier ones. It never uses future frames,
  which matters later for prediction.
* **Peak frame:** the first frame with the highest count. **Largest change:** the first frame pair
  with the biggest increase or decrease.
* **Centre of mass:** average feet position (`null` when nobody is detected).
* **Region shift:** change in each region's count and share between frames, and first to last frame.
  First-to-last compares two single frames, so it is sensitive to detection flicker.

## Limitations (also written into every `density.json`)

* The count is the YOLO detection count. **Its accuracy is not measured.** YOLO misses people in
  dense or occluded crowds, and the density map cannot recover them.
* Density is **image space only**. `physical_density_per_m2` is always `null`: there is no camera
  calibration. **Perspective makes image-space density unreliable across regions**, because people
  at the top of the frame are farther away and look smaller.
* **No speed and no direction.** Nobody is tracked. Centre of mass and region shifts only describe
  where detections are. Motion belongs to M5 optical flow.
* Only landscape frames close to the grid's 16:9 shape are accepted. Other shapes (4:3 or
  portrait) give `config_mismatch`. Supporting them means choosing the grid per video, which M7
  would also have to handle.
* If M3 is run again, run M4 again: the saved density does not update by itself.
  `input.report_created_at` shows which report it came from.
* **PostgreSQL is planned, not implemented.** Results are files. Each frame row has `video_id`
  and `frame_index`, so it can be inserted later.

## Swapping in a density-regression model later

M7 needs only `density_maps.npy`: shape `(T, 18, 32)`, each map summing to the people in that
frame, in the order of `frames[].map_index`. Another estimator can produce the same array.
`count`, region counts and centre of mass currently come from boxes, so they would need to be
derived from the new maps.

## Files

| File | Purpose and main functions |
| --- | --- |
| `m4_density/shared_config.py` | `AnalysisConfig`: the one settings place |
| `m4_density/services/report_input.py` | `load_report` reads M3's file; `validate_report` checks its contents; `check_config_matches` compares it with the config; the error classes |
| `m4_density/services/density.py` | Pure maths: `feet_points`, `grid_cells`, `density_map`, `split_edges`, `build_regions`, `region_counts`, `image_density`, `centre_of_mass`, `trailing_average` |
| `m4_density/services/analysis.py` | `analyze_report` builds the result and maps; `_summary` the totals; `save_result` writes both files safely; `run_density` does load, analyse, save |
| `m4_density/api.py` | `create_density_router`: the two endpoints; `density_dir`: the output folder |
| `m4_density/scripts/visualize_density.py` | `render` draws one picture; `visualize` writes the PNGs |
| `m4_density/scripts/_paths.py` | Lets command-line scripts import the M1/M2 and M3 code |
| `pytest.ini` | Tells pytest where the M1/M2 and M3 code is |
| `tests/conftest.py` | Builds **synthetic** boxes and reports |
| `tests/test_density_maths.py` | Maps, regions, changes, centre of mass, saved files |
| `tests/test_report_validation.py` | Bad reports and config mismatches are refused |
| `tests/test_density_api.py` | Endpoints and errors (synthetic video, fake detector) |
| `tests/test_real_report.py` | The real stored report: 69 frames, 2107 detections (skipped if absent) |

The one change outside this folder: `icbps-backend-m1-m2/app/main.py` adds this folder to the
import path and registers the M4 router.
