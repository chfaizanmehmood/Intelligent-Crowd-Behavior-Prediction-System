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

Expected last line: `84 passed` (1 deprecation warning from FastAPI's test client). On a machine
without the stored real report, the one real-report test is skipped.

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
..\icbps-backend-m1-m2\.venv\Scripts\python.exe -m m4_density.scripts.visualize_density 7c8017c46d0743888e9cd732a6701518 --out ..\evidence\M4_density_samples
```

It prints the paths of 3 PNGs (first, peak and last frame). Add `--frames 100 200` to choose others.
Each PNG has the clean frame with feet points on the left and the heat overlay on the clean
frame on the right (M3's annotated pictures are not used).

## Test it in Swagger

Start the API with the command above, then open http://127.0.0.1:8000/docs and go to the section
**M4 density and movement**. Video id: `7c8017c46d0743888e9cd732a6701518`.

1. Open `POST /api/analyze-density/{video_id}`, click **Try it out**, paste the id into `video_id`,
   leave `run_detection_if_missing` unset (default true), click **Execute**.
   Expect code **200** with `"status": "density_analyzed"`, `"detectionRanNow": false`,
   `"mapsShape": [69, 18, 32]`, and in `summary`: `"frames": 69`, `"total_detections": 2107`,
   `"mean_person_count": 30.536`, `"max_person_count": 40`, `"peak_frame_index": 75`.
2. Open `GET /api/density/{video_id}`, click **Try it out**, paste the same id, click **Execute**.
   Expect code **200** with `"module": "M4"`, the `config`, a `limitations` list and 69 entries in
   `frames`. The response is long, so Swagger may take a few seconds to show it.
3. Error check: run the `GET` again with `00000000000000000000000000000000`.
   Expect code **404** with `"error": "video_not_found"`.

These numbers are for this video and its current M3 report. They change if M3 is run again with
different settings.

## Output format (what M5, M6 and M7 consume)

Both files are in `icbps-backend-m1-m2\storage\videos\<video_id>\density\`.

**`density_maps.npy`**: `float32`, shape `(T, H, W)` = `(69, 18, 32)` for the test video.
`T` is sampled frames in time order, `H` rows (top to bottom), `W` columns (left to right).
`maps[t].sum()` is the person count of that frame (apart from tiny rounding). The values are
people per cell, not normalised to 0-1.

**`density.json`**:

| Key | Content |
| --- | --- |
| `video_id`, `module`, `schema_version`, `created_at` | Identity of the result |
| `input` | `report_created_at`, `detector`, `sampling` (`source_fps`, `step`, `effective_fps`, `max_side`), `source_size`, `frame_size` |
| `config` | `grid_width`, `grid_height`, `region_columns`, `region_rows`, `sampling_fps`, `max_side`, `gaussian_sigma_cells`, `smoothing_window` |
| `frame_size`, `grid`, `cell_size_px` | Analysed frame size; grid `width` x `height`; one cell's `width`, `height`, `area_px` in this video (added in `schema_version` 2) |
| `person_position`, `density_units` | Text: which point is used, and the unit |
| `regions[]` | `region_id`, `row`, `column`, `grid_columns` and `grid_rows` as `[start, end)`, `bbox_px`, `area_px` |
| `density_maps` | `file`, `dtype`, `shape`, `order` |
| `summary` | `frames`, `total_detections`, mean/min/max counts, `peak_frame_index`, `peak_timestamp_s`, `largest_count_change`, `first_centre_of_mass`, `last_centre_of_mass`, `region_shift_first_to_last[]`, `mean_region_count` |
| `limitations[]` | Text list |
| `frames[]` | `video_id`, `frame_index`, `timestamp_s`, `map_index`, `person_count`, `count_change`, `count_smoothed`, `image_density_per_10k_px`, `physical_density_per_m2` (null), `density_map_sum`, `centre_of_mass` (`x_px`, `y_px`, `x_norm`, `y_norm`, or null), `regions[]` |
| `frames[].regions[]` | `region_id`, `count`, `share`, `image_density_per_10k_px`, `count_change`, `share_change` |

How the next modules should use it (planned; none of them is built yet):

* **M5 (optical flow):** import `AnalysisConfig` for the same grid and fps, and use the same
  source frames (`frames[].frame_index`) so flow and density line up. Flow compares two frames,
  so T frames give T-1 flows; M5/M7 must decide how to align the first time step.
* **M6 (behaviour rules):** read the per-frame and per-region counts, changes and
  `count_smoothed`. Speed and direction must come from M5, not from M4.
* **M7 (features):** `density_maps.npy` is the density channel of `(T, C, H, W)`. Match time steps
  with `frames[].map_index`, `frame_index` and `timestamp_s`.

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
| `422 config_mismatch` | The shared config disagrees with how M3 sampled, or the frame is larger than `max_side` |
| `422 video_unreadable` | M3 had to run and could not read the video |
| `503 detector_unavailable` | M3 had to run and YOLO could not load |

## The shared config (M5 and M7 must read this too)

`m4_density/shared_config.py`, class `AnalysisConfig`: grid 32x18, regions 3x3, Gaussian width
1 cell, smoothing window 5 frames. `sampling_fps` (5) and `max_side` (640) are **read from M3's
`DetectionSettings`**, so each number is written in one place only.

## Any video shape (4:3, portrait, 16:9)

M2 resizes the longest side to 640 and keeps the shape, so the analysed frame can be 640x360,
640x480, 360x640 and so on. The grid is **always 32x18** (from the config), because the model
needs one input shape. Points are placed by their position **relative to the frame**:

`grid_x = x / frame_width * 32`, `grid_y = y / frame_height * 18` (`frame_size` from M3's report).

| Analysed frame | One cell (px) |
| --- | --- |
| 640x360 (16:9) | 20 x 20 |
| 640x480 (4:3) | 20 x 26.67 |
| 360x640 (portrait) | 11.25 x 35.56 |

What this means:

* Cells are square only when the frame has the grid's shape. Image density uses the real cell
  area of that video, so it stays correct "people per 10,000 pixels".
* The Gaussian width is 1 **cell** in both directions, so in pixels it is stretched like the cell
  (on portrait video about 3 times taller than wide). Totals are not affected; only how mass is
  spread between neighbouring cells.
* The same grid cell means the same *relative* place in the picture, not the same shape or real
  area on the ground. A model trained mostly on 16:9 video may behave differently on portrait
  video. This has not been tested.
* A frame larger than `max_side` is still refused (M2 cannot have produced it with this config).

On the test video, the new code gives byte-identical `density_maps.npy` to the old 16:9-only code
(`evidence\M4b_backward_compat.txt`). 4:3 and portrait support was tested with **synthetic** data
only.

## How the numbers are calculated

* **Person count:** number of YOLO boxes in the frame.
* **Feet point:** bottom-centre of the box, used instead of the box centre because it is where the
  person stands on the ground.
* **Density map:** each person is a small Gaussian around the feet point (cut off about 3 cells
  away). Cells outside the grid do not exist, and each person's weights are divided by their own
  sum, so each person adds exactly 1 and `map.sum()` equals the count.
* **Image density:** `count * 10000 / area in pixels` (frame or region).
* **Regions:** `r0c0` is top-left, `r2c2` bottom-right. 32 columns do not divide by 3, so the
  columns are 11, 11 and 10 cells wide; rows are 6 cells each (on a 640x360 frame: 220, 220,
  200 px wide and 120 px high). Region area = number of cells x real cell area.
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
* Cells are not square on non-16:9 video (see "Any video shape").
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
| `m4_density/services/density.py` | Pure maths: `feet_points`, `to_grid_coords` (pixels to grid position, any shape; M5 reuses it), `cell_size_px`, `grid_cells`, `density_map`, `split_edges`, `build_regions`, `region_counts`, `image_density`, `centre_of_mass`, `trailing_average` |
| `m4_density/services/analysis.py` | `analyze_report` builds the result and maps; `_summary` the totals; `save_result` writes both files safely; `run_density` does load, analyse, save |
| `m4_density/api.py` | `create_density_router`: the two endpoints; `density_dir`: the output folder |
| `m4_density/scripts/visualize_density.py` | `render` draws one picture; `visualize` writes the PNGs |
| `m4_density/scripts/_paths.py` | Lets command-line scripts import the M1/M2 and M3 code |
| `pytest.ini` | Tells pytest where the M1/M2 and M3 code is |
| `tests/conftest.py` | Builds **synthetic** boxes and reports |
| `tests/test_density_maths.py` | Maps, regions, changes, centre of mass, saved files |
| `tests/test_any_shape.py` | 4:3, portrait and 1280x720 (**synthetic**) |
| `tests/test_report_validation.py` | Bad reports and config mismatches are refused |
| `tests/test_density_api.py` | Endpoints and errors (synthetic video, fake detector) |
| `tests/test_real_report.py` | The real stored report: 69 frames, 2107 detections (skipped if absent) |

The one change outside this folder: `icbps-backend-m1-m2/app/main.py` adds this folder to the
import path and registers the M4 router.
