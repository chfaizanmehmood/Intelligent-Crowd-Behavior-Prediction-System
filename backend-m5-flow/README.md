# ICBPS M5: optical flow and crowd flow

M5 measures **how the picture moves** between consecutive sampled frames, using OpenCV's
Farneback dense optical flow, and sums it up on the same 32x18 grid and 3x3 regions as M4.
It labels nothing as abnormal (that is M6).

```
clean frames (M2 iter_frames) + M4 density.json / density_maps.npy + M3 report (person boxes)
      -> flow/flow.json, flow/flow_maps.npy, flow/flow_cells.npz
```

**Run M4 first.** M5 does not run it automatically, so you always know which M4 result was used.
M3's annotated pictures are never used (their drawn boxes would create fake motion).

## Setup

Uses the M1/M2 virtual environment. **No new dependencies** (OpenCV and numpy are already there).

## Tests (Windows PowerShell)

```powershell
cd D:\ICBPS\backend-m5-flow
```

```powershell
..\icbps-backend-m1-m2\.venv\Scripts\python.exe -m pytest -v
```

Expected last line: `74 passed` (1 deprecation warning). All tests except one use **synthetic**
sliding textures with known movement. The one real-video test is skipped if the video is absent.

## Swagger

```powershell
D:\ICBPS\icbps-backend-m1-m2\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir D:\ICBPS\icbps-backend-m1-m2
```

Open http://127.0.0.1:8000/docs. Video id: `7c8017c46d0743888e9cd732a6701518`.

1. If M4 has not been run: **M4** `POST /api/analyze-density/{video_id}`.
2. **M5 optical flow** `POST /api/analyze-flow/{video_id}` -> **Try it out**, paste the id,
   **Execute**. Expect **200**, `"status": "flow_analyzed"`, `"flowSteps": 68`,
   `"flowMapsShape": [68, 2, 18, 32]`. M3's report must exist (it does for this video).
3. `GET /api/flow/{video_id}` with the same id: **200**, `"module": "M5"`, 68 entries in
   `frames`. It is a long response (about 440 KB), so give Swagger a moment.
4. Error check: `GET` with `00000000000000000000000000000000` gives **404** `video_not_found`.

Draw the arrow pictures (after step 2):

```powershell
cd D:\ICBPS\backend-m5-flow
```

```powershell
..\icbps-backend-m1-m2\.venv\Scripts\python.exe -m m5_flow.scripts.visualize_flow 7c8017c46d0743888e9cd732a6701518 --out ..\evidence\M5_flow_samples
```

Expected: 3 PNG paths.

| Error | Meaning |
| --- | --- |
| `404 video_not_found` | Unknown or badly formed id |
| `404 density_not_computed` | Run M4 first (the message says which URL) |
| `404 detection_report_missing` | The M3 report (needed for the box mask) is missing |
| `422 invalid_detection_report` | The M3 report is unreadable or inconsistent |
| `404 not_computed` | `GET` before `POST` |
| `422 invalid_density_result` | M4's files are unreadable or incomplete |
| `422 config_mismatch` | M4 used another grid/region/sampling setting, or its array has the wrong shape |
| `422 frame_mismatch` | The video's frames, or M3's report, differ from what M4 used (re-run M4) |
| `422 not_enough_frames` | Fewer than 2 sampled frames |
| `422 video_unreadable` | The video cannot be read |

## Pairing rule

**Flow k is between sampled frames k-1 and k and carries the `frame_index` of the LATER frame.**
So it lines up with the M4 density map of that same frame. T sampled frames give **T-1** flows
(69 -> 68 on the test video). **M7 must start its stacks at the second sampled frame**:
use `density_maps[1:]` next to `flow_maps`.

## Config

Everything is in `backend-m4-density\m4_density\shared_config.py` (one file, no copies).
`AnalysisConfig` gives grid, regions, sampling fps and max_side. `FlowConfig`:

| Setting | Default | Meaning |
| --- | --- | --- |
| `pyr_scale`, `levels`, `winsize`, `iterations`, `poly_n`, `poly_sigma`, `flags` | 0.5, 3, 15, 3, 5, 1.2, 0 | Farneback settings (common defaults, not tuned) |
| `crowd_mask_source` | `boxes` | `boxes` = whole person boxes; `density` = the old feet-density mask |
| `crowd_box_min_cell_fraction` | 0.2 | `boxes`: a cell counts when one box covers **more** than this share of it |
| `crowd_density_threshold` | 0.05 | `density` only: crowd cell = M4 density above this |
| `still_speed_norm_per_s` | 0.01 | Slower than 1 % of the frame per second = almost still |
| `opposing_cone_deg` | 45 | Half-width of each direction group |
| `opposing_min_group_cells` | 2 | Cells needed in each opposite group |
| `opposing_min_moving_cells` | 4 | Moving crowd cells needed to score a region |

## The crowd mask (changed in the review fix)

A **crowd cell** is a grid cell of which one detected person's box covers more than 20 %. The
boxes come from M3's saved report (`frame_size`, `bbox` xyxy) and are mapped by relative
position, so any video shape works. Boxes of the **later** frame of each pair are used.

Before, the mask was "M4 density above 0.05". M4 places density at the **feet**, so torsos were
often left out and floor around the feet was counted. The old way is still available with
`crowd_mask_source="density"`.

On the real video (`evidence\M5b_before_after.txt`; whole-frame `flow_maps.npy` is identical):

| Number (68-step mean) | Old mask | Box mask |
| --- | --- | --- |
| Crowd cells per step (of 576) | 200.2 | 123.5 |
| Crowd speed, px per step | 2.509 | 4.023 |
| Almost-still share of crowd cells | 0.380 | 0.152 |
| Direction coherence | 0.213 | 0.234 |
| Share of mask cells that are moving | 0.621 | 0.848 |
| Share of all moving cells that are inside the mask | 0.637 | 0.537 |

The box mask contains much less still floor. It also holds a **smaller** share of all moving
cells. "Moving" cells include the flow halo and smears around bodies, so this is not a measure of
how many people are covered. Without ground truth we cannot say the new speeds are more accurate.
Boxes also contain some background, and flow is measured at positions in the earlier frame while
the boxes are from the later one.

## Definitions

* **Any shape:** each pixel centre goes to a cell by `x / frame_w * 32`, `y / frame_h * 18`
  (the same function as M4). A cell's `dx`, `dy` are the **averages** of its pixels' flow.
* **Cell speed:** length of that average vector.
* **Units:** `px_step` (pixels per sampled step); `px_s` (x effective fps); `norm_step`
  (`dx / frame_w`, `dy / frame_h`; speed = length of that pair). No m/s.
* **Direction:** degrees from the pixel vector: **0 right, 90 down, 180 left, 270 up**
  (clockwise on screen, because y points down). In `flow_cells.npz`, `-1` = almost still.
* **`whole_frame` / `whole_region`:** every cell. **`crowd_only`:** crowd cells only.
  The summary has both and names them.
* **Mean / std speed:** over crowd cells, each cell counted once.
* **Dominant direction:** direction of the summed vectors of **moving** crowd cells.
* **Coherence (0..1):** length of that sum / sum of lengths. 1 = all one way, 0 = cancels out.
* **Still fraction:** share of crowd cells that are almost still.
* **Speed change** (acceleration proxy): this step's crowd mean speed minus the previous step's.
* **`null`** means "cannot be computed" (for example no crowd cells, or nothing moving).
* **Opposing score (per region, moving crowd cells only):** for each cell direction `t`, group
  A = cells within 45 degrees of `t`, group B = within 45 degrees of `t + 180`.
  `score = 2 * min(speed sum A, speed sum B) / speed sum of all moving cells`; take the best `t`.
  **0** = no opposite group, **1** = two equally strong opposite groups holding all the motion.
  `null` if fewer than 4 cells move. It says nothing about collisions or danger: ordinary
  two-way walking scores high.

## Output (what M6 and M7 consume)

In `storage\videos\<video_id>\flow\`:

* **`flow_maps.npy`** `float32 (T-1, 2, 18, 32)`: channel 0 = normalised dx, channel 1 =
  normalised dy, **per sampled step**, whole frame (not masked). **This is M7's flow input.**
  The values are small (fractions of the frame), so M7/M8 will need to scale them using
  training-data statistics.
* **`flow_cells.npz`**: `(T-1, 18, 32)` arrays `dx_px_step`, `dy_px_step`, `dx_px_s`,
  `dy_px_s`, `speed_px_step`, `speed_px_s`, `speed_norm_step`, `direction_deg`,
  `crowd_mask` (bool), plus `frame_index` `(T-1,)`.
* **`flow.json`**: `video_id`, `input` (includes `density_fingerprint`, used by M6 to detect
  stale results), `config`, `pairing_rule`, `units`, `grid`, `regions`, `frame_index_list`,
  `summary`, `limitations`, and `frames[]`. Each frame has `frame_index`,
  `previous_frame_index`, `timestamp_s`, `flow_index`, `whole_frame`, `crowd_only` (`cells`,
  `moving_cells`, `speed_px_step`, `speed_px_s`, `speed_norm_step`, `speed_std_*`,
  `speed_change_px_step`, `speed_change_norm_step`, `still_fraction`, `mean_vector`,
  `dominant_direction_deg`, `direction_coherence`) and 9 `regions[]` (`whole_region`,
  `crowd_only`, `opposing_score`, `opposing_group_cells`,
  `opposing_group_speed_norm_step`). `schema_version` is 2.

Frame rate note: "per step" values depend on the step length (0.2 s at 5 fps). Videos whose
source fps does not divide evenly have a slightly different effective fps (24 fps -> 4.8).

## Limits (also written into every `flow.json`)

* Optical flow is **not tracking** and does not know what a person is. Shadows, reflections,
  compression noise, lighting changes and camera shake create flow too.
* **Accuracy on real footage is not measured** (no ground-truth motion).
* No physical speed; perspective makes far-away walkers look slower.
* The crowd mask is made of person **boxes**: it includes some background inside each box and
  misses everyone YOLO did not detect. This affects every crowd-only number.
* Cell averaging lowers speeds at body edges and cancels opposite movement inside one cell.
* Scene cuts or camera movement would look like fast motion everywhere.
* PostgreSQL is planned, not implemented.

## What the first real-video pictures showed (old feet-density mask, by eye, 3 frames)

`evidence\M5_flow_samples\`. Plausible: arrows on walkers mostly point the way their bodies
face (a still picture cannot confirm the true direction); the standing group shows little
motion; walkers nearer the camera move more pixels.
Not plausible or weak: colour spreads well beyond body outlines, with blocky smears behind some
walkers; many arrows on bodies are red (outside the feet-based crowd mask) and some yellow
arrows are on bare floor; one frame shows faint motion colour on empty floor; standing people
are nearly invisible to optical flow even though they are part of the crowd.

With the box mask (`evidence\M5b_flow_samples\`): yellow crowd arrows now cover walkers'
bodies and fewer sit on bare floor. Some walkers, and parts of the motion around large near-camera
walkers, are still outside the mask (red). The halos, smears and standing-people limits are
unchanged, because the optical flow itself did not change.

## Files

| File | Purpose and main functions |
| --- | --- |
| `m5_flow/services/flow_maths.py` | `dense_flow` (Farneback), `pixel_cell_index` and `grid_flow` (average per cell), `box_mask`, `normalised_speed`, `direction_deg`, `coherence`, `opposing_score` / `opposing_groups` |
| `m5_flow/services/analysis.py` | `load_density` and `check_density` (validate M4), `density_fingerprint`, `analyze_flow` (all numbers), `save_result`, `run_flow`, error classes |
| `m5_flow/api.py` | `create_flow_router` (two endpoints), `flow_dir` |
| `m5_flow/scripts/visualize_flow.py` | `render`, `visualize`: arrow and colour pictures |
| `m5_flow/scripts/_paths.py` | Import paths for command-line use |
| `tests/conftest.py` | Builds synthetic sliding textures and fake M4 results |
| `tests/test_flow.py` | Known shifts on 16:9, 4:3 and portrait; masks; opposing score; pairing |
| `tests/test_flow_api.py` | Endpoints and errors |
| `tests/test_box_mask.py` | Box-to-cell mapping, report checks, group speeds |
| `tests/test_real_video.py` | 68 flow steps on the real video |

Changed outside this folder: `shared_config.py` (added `FlowConfig`) and `app/main.py`
(registers the router).
