# ICBPS M7: spatiotemporal features (ConvLSTM input)

M7 packs the saved results of M4, M5 and M6 into arrays that a ConvLSTM (M8) can read later.
**It runs no model: no training, no prediction, no classification.** It recomputes no detection,
density or flow.

```
M4 density.json + density_maps.npy ─┐
M5 flow.json    + flow_maps.npy    ─┼─> features/features.npy, scalars.npy, scalars_mask.npy,
M6 behaviour.json                  ─┘            features_manifest.json
```

## Tests (Windows PowerShell)

Uses the M1/M2 virtual environment. **No new dependencies** (the figure uses matplotlib, already
installed for `ultralytics`).

```powershell
cd D:\ICBPS\backend-m7-features
```

```powershell
..\icbps-backend-m1-m2\.venv\Scripts\python.exe -m pytest -v
```

Expected last line: `43 passed` (1 deprecation warning). All tests use **synthetic** data except
one on the real video (skipped if it is absent).

## Swagger

```powershell
D:\ICBPS\icbps-backend-m1-m2\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir D:\ICBPS\icbps-backend-m1-m2
```

Open http://127.0.0.1:8000/docs. Video id `7c8017c46d0743888e9cd732a6701518`. M4, M5 and M6 must
have been run (in that order).

1. `POST /api/build-features/{video_id}`: **200**, `"status": "features_built"`,
   `"shapes": {"features": [68, 3, 18, 32], "scalars": [68, 50], "scalars_mask": [68, 50]}`,
   `"windows": 61`.
2. `GET /api/features/{video_id}`: **200**, `"module": "M7"`, the manifest (not the arrays).

| Error | Meaning |
| --- | --- |
| `404 video_not_found` | Unknown or badly formed id |
| `404 density_not_computed` / `flow_not_computed` / `behaviour_not_computed` | The message names the endpoint to run |
| `404 not_computed` | `GET` before `POST` |
| `422 invalid_input` | A source file is unreadable, incomplete, from another video or contains NaN maps |
| `422 config_mismatch` | Grid, sampling, frame size, fps or array shapes disagree |
| `422 frame_mismatch` | Frame lists or times disagree under the pairing rule |
| `422 stale_input` | An earlier module was re-run: run the later ones again |

## Input specification for the ConvLSTM

### `features.npy`: `float32 (T, C, H, W)`, C = 3, H = 18, W = 32

| Channel | Content | Units |
| --- | --- | --- |
| 0 `density` | M4 density map | people per cell; each detected person adds 1 over the map |
| 1 `flow_x_norm` | M5 flow, horizontal | fraction of frame **width** per sampled step, + = right |
| 2 `flow_y_norm` | M5 flow, vertical | fraction of frame **height** per sampled step, + = down |

* **T = N - 1** for N sampled frames. **Step k = sampled frame k+1**: the density of that frame
  and the flow from frame k to frame k+1. The first sampled frame is not a step.
  `steps.frame_index` and `steps.time_s` in the manifest give each step's source frame.
* Rows go top to bottom, columns left to right.
* **Not scaled or normalised.** The three channels have very different sizes (see the manifest's
  `channel_statistics`). Those statistics describe **one video** and must **not** be used to scale
  training data: fit scaling on the training set only, or information leaks from test videos.
* Flow covers the whole frame (not only the crowd).

### `scalars.npy`: `float32 (T, F)`, and `scalars_mask.npy`: `bool (T, F)`

F = 50. Names and units are in `scalar_columns` and `scalar_units`.

| Columns | Count | Source |
| --- | --- | --- |
| `m4_person_count`, `m4_count_change`, `m4_count_smoothed`, `m4_centre_x_norm`, `m4_centre_y_norm` | 5 | M4 |
| `m4_<region>_count`, `m4_<region>_count_change` | 18 | M4, regions `r0c0`..`r2c2` |
| `m5_crowd_cells`, `m5_crowd_speed_mean`, `m5_crowd_speed_std`, `m5_crowd_coherence`, `m5_crowd_still_fraction`, `m5_crowd_speed_change` (speeds normalised per step) | 6 | M5, crowd cells only |
| `m5_<region>_opposing_score` | 9 | M5 |
| `m6_<indicator>_score` | 6 | M6 |
| `m6_<indicator>_evaluable` | 6 | M6 |

**Missing values:** a `null` in a source becomes **NaN** with **mask False**. Nothing is filled with
0. M6 stores a score of 0 when a rule could not be judged; M7 turns that into NaN too (the
`evaluable` column says 0). A real zero stays 0 with mask True. **A model cannot take NaN as
input**, so M8 must decide how to use the mask. M6 `_active` flags and events are not columns.

### Windows

`FeatureConfig` in `backend-m4-density\m4_density\shared_config.py`: `window_steps` (T_in) = 8,
`window_stride` = 1. At 5 fps, 8 steps cover 1.6 s. Windows are **not copied to disk**; the
manifest lists each one's `start_step` and `end_step` (**end included**).
Count = `floor((T - 8) / 1) + 1`, or 0 if T < 8 (a clear message, not an error).

```python
import json, numpy as np
from m7_features.services.windows import get_window

manifest = json.load(open("features_manifest.json"))
features = np.load("features.npy", mmap_mode="r")
x = get_window(features, manifest, 0)      # shape (8, 3, 18, 32)
```

It works the same for `scalars.npy` and `scalars_mask.npy`. A window never crosses two videos.

### Deliberately NOT decided here (M8)

* **Prediction horizon** (how far ahead the model predicts) and the target.
* **Labels:** none exist.
* **Scaling / normalisation**, and how to handle NaN with the mask.
* Train/validation/test split. Split **by video**: neighbouring windows share 7 of 8 steps.
* Whether the model uses the scalars, and which columns. M6 columns are rule outputs: using
  them as labels would only teach the model to copy the rules.

## Dataset index

```powershell
..\icbps-backend-m1-m2\.venv\Scripts\python.exe -m m7_features.scripts.build_dataset_index 7c8017c46d0743888e9cd732a6701518 --out ..\evidence\dataset_index.json
```

Collects several videos' manifests (give more ids). It refuses videos whose grid, channels,
columns or window settings differ, and warns if fps differs. `--synthetic-manifest PATH` adds a
made-up entry marked `"synthetic": true`. Checked so far only with the one real video plus a
synthetic entry (a copy of the real manifest under a fake id, in
`evidence\M7_dataset_index_check.json`).

## Sanity figure

```powershell
..\icbps-backend-m1-m2\.venv\Scripts\python.exe -m m7_features.scripts.plot_stack 7c8017c46d0743888e9cd732a6701518 --out ..\evidence\M7_stack_samples.png
```

## Limits (also in every manifest)

No labels; not scaled; one real 13.7 s video (61 overlapping windows), far too little to train;
inherits M4/M5/M6 limits and unmeasured accuracy; different camera views are not equivalent;
PostgreSQL is planned, not implemented.

## Files

| File | Purpose and main functions |
| --- | --- |
| `m7_features/services/builder.py` | `load_inputs`, `check_inputs`, `build_stack` (alignment), `scalar_table`, `to_arrays` (NaN and mask), `channel_statistics`, `build_features`, `run_build` |
| `m7_features/services/windows.py` | `window_bounds`, `get_window` |
| `m7_features/api.py` | `create_features_router`, `features_dir` |
| `m7_features/scripts/build_dataset_index.py` | `build_index`: the dataset list |
| `m7_features/scripts/plot_stack.py` | `plot`: the sanity figure |
| `m7_features/scripts/_paths.py` | Import paths for scripts |
| `tests/conftest.py` | Synthetic inputs whose values identify their frame |
| `tests/test_builder.py` | Alignment, NaN/mask, windows, statistics, mismatches, index |
| `tests/test_features_api.py` | Endpoints and errors |
| `tests/test_real_video.py` | The real stack |

Changed outside this folder: `shared_config.py` (added `FeatureConfig`) and `app/main.py`.
