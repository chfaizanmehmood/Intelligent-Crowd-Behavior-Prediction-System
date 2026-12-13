# ICBPS M6: abnormal crowd behaviour rules

M6 reads the saved **M4** (density) and **M5** (flow) results and applies six simple rules. For
each flow step it gives a score from 0 to 1 per indicator, and it lists events.

> **These rules are operational definitions, not ground truth.** They have not been validated
> against labelled abnormal footage, and no accuracy is claimed. M6 does **not** output
> Safe / Warning / Dangerous (that is M9) and does **not** replace the ConvLSTM (M8).

No video is read here. Detection and optical flow are not recomputed.

## Tests (Windows PowerShell)

Uses the M1/M2 virtual environment. **No new dependencies** (the plot script uses matplotlib,
already installed because `ultralytics` needs it).

```powershell
cd D:\ICBPS\backend-m6-abnormal
```

```powershell
..\icbps-backend-m1-m2\.venv\Scripts\python.exe -m pytest -v
```

Expected last line: `73 passed` (1 deprecation warning). The rule tests use **synthetic** number
series. They show the code does what each definition says, not that the rules recognise real
incidents. One test uses the real video's saved results (skipped if absent).

## Swagger

```powershell
D:\ICBPS\icbps-backend-m1-m2\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir D:\ICBPS\icbps-backend-m1-m2
```

Open http://127.0.0.1:8000/docs. Video id: `7c8017c46d0743888e9cd732a6701518`.
For each step: open the endpoint, **Try it out**, paste the id, **Execute**.

1. `POST /api/analyze-density/{video_id}` (M4): **200**.
2. `POST /api/analyze-flow/{video_id}` (M5): **200**. Run this again whenever M4's numbers change.
3. `POST /api/analyze-behaviour/{video_id}` (M6): **200**, `"status": "behaviour_analyzed"`,
   `"flow_steps": 68`, `"total_events": 0` and `"events": []`.
4. `GET /api/behaviour/{video_id}`: **200**, `"module": "M6"`, 68 rows in `frames`.
5. Error check: `GET` with `00000000000000000000000000000000`: **404** `video_not_found`.

Plot the scores (after step 3):

```powershell
cd D:\ICBPS\backend-m6-abnormal
```

```powershell
..\icbps-backend-m1-m2\.venv\Scripts\python.exe -m m6_abnormal.scripts.plot_scores 7c8017c46d0743888e9cd732a6701518 --out ..\evidence\M6_scores.png
```

Expected: the path of the PNG.

| Error | Meaning |
| --- | --- |
| `404 video_not_found` | Unknown or badly formed id |
| `404 density_not_computed` | Run M4, then M5 |
| `404 flow_not_computed` | Run M5 |
| `404 not_computed` | `GET` before `POST` |
| `422 invalid_density_result` / `422 invalid_input` | A saved M4/M5 file is unreadable, incomplete or from another video |
| `422 frame_mismatch` | M5's `frame_index` list does not match M4's frames from the second one on |
| `422 stale_flow` | M4's numbers changed after M5 ran: run M5 again |

## Scores, events, evaluable

* **score:** 0.5 = exactly at the threshold, 1 = twice as far as needed ("lower is worse"
  parts: 1 at zero, 0.5 at the limit). With several requirements the **weakest** sets the score.
  Scores are **not probabilities**.
* A score of 0.5 or more means every requirement is met **at that step**. An **event** also
  needs the minimum duration. So a high score can exist outside an event.
* **evaluable = 0:** not enough data (for example no history yet). The score is 0 and means
  **unknown**, not normal.
* Minimum durations apply to each source (whole frame or one region) first. Qualified runs that
  overlap or touch are then merged, so short blips in different regions are never glued together.
* An event carries `start/end_frame_index`, `start/end_time_s` (times of those frames),
  `steps`, `peak_score`, `peak_frame_index`, `includes_whole_frame`, `regions` and
  `evidence_at_peak` (the numbers that triggered it).

## The six rules

"Speed" is M5's **crowd-only** mean speed, as a fraction of the frame per second.
"Baseline" is the **median of the previous 3 s** (needs 2 s of history, never uses the future).

| Indicator | Rule at one step | Must last |
| --- | --- | --- |
| `density_buildup` | Smoothed count minus baseline of the raw count >= max(25 % of baseline, 5 people) for the frame, or >= max(50 %, 3 people) for a region | 1 s |
| `opposing_flow` (**v2**) | In a region, ALL of (a), (b), (c) below | 1 s |
| `sudden_acceleration` | Speed >= 1.5 x median of the previous 1 s **and** >= 0.02 above it | 0.4 s |
| `stop_and_go` | In the last 4 s: max - min speed >= 0.02, and >= 3 switches between "moving" (>= 70 % of the window's peak) and "nearly still" (<= 35 % of the peak, or <= 0.01) | window |
| `panic_like_movement` | **All:** speed >= 1.5 x baseline and +0.02; a `sudden_acceleration` condition within the last 1 s; >= 3 regions each >= 1.5 x their own baseline and +0.02 (with >= 2 moving cells) | 0.4 s |
| `congestion_bottleneck_like` | In a region **all:** >= 5 people; image density >= 1.5 x the frame's; region speed <= 0.5 x the crowd speed baseline; motion flows in from at least 2 sides (see below) | 2 s |

### `opposing_flow` version 2: the conditions and why

| Part | Condition | Reason (one line) |
| --- | --- | --- |
| (a) | M5 opposing score >= 0.5 and >= 6 moving crowd cells | Two opposite groups must carry a large part of the motion |
| (b) | **Each** group holds >= 25 % of the region's crowd cells **and** its mean speed is >= 0.02 of the frame per second | A few cells or a slow drift on one side is not a second stream |
| (c) | The region's smoothed count >= 1.5 x the median of its own previous 3 s, **and** >= 5 people | Counter-flow matters when it is crowded; comparing a region with itself avoids perspective bias |
| (d) | (a)-(c) hold for >= 1 s | Short blips are noise |

The `opposing_flow_score` and `_evaluable` columns are calculated **as in v1** (they describe how
clear the two-way motion is, and stay a continuous feature for M7). Only `_active` and the events
changed. So for this indicator a score of 0.5 or more does **not** mean an event. (With the new
M5 crowd mask the score *values* differ from the first real run, because M5's inputs to the
score changed; the formula did not.)

**Known weakness of (c):** a region that stays crowded becomes its own baseline after about 2 s,
so a long dense counter-flow stops meeting (c). v2 mainly catches counter-flow while crowding is
rising. A very crowded scene from the first second would not fire at all.

### Version history of this rule

* **v1:** (a) and 1 s only.
* **What was wrong:** on the one real video (ordinary two-way walking) v1 gave 3 events active in
  53 of 68 steps (`evidence\M6_real_run_summary_v1.txt`). It could not separate normal two-way
  traffic from dangerous counter-flow.
* **v2:** adds (b) and (c). The values were committed with their synthetic tests **before** v2
  was run on the real video, and were not changed afterwards. v2 was still *designed after
  seeing v1's result on that video*, so the same clip is not an independent test of v2.

**Flow into a region:** in a strip 2 cells wide on each side of the region, take the moving crowd
cells (at least 2 per side). A side's value is the speed-weighted inward part of their direction
(+1 straight in, -1 straight out). The **second-highest** side must be >= 0.5, so one stream
passing through (one side in, the other out) does not count.

`panic_like_movement` is a movement pattern, **not** panic. The congestion rule is only
**bottleneck-like**: M6 knows no exits or walls, so scene and exit information is needed to
confirm a bottleneck.

## Config: every threshold, one line each

`m6_abnormal/config.py`, class `BehaviourConfig`. Each line there has its explanation.
Windows are in seconds and converted with the effective fps (5 fps: baseline 15 steps, history
10, acceleration 5, stop-and-go 20). These are design choices, **not fitted to any data**. The
values other than the `opposing_flow` v2 ones were written down in the design before the first
real M5 run and were not changed after seeing M6's real results (Git cannot prove the first
part, because `config.py` was first committed after M5's real run). The v2 values **are** proven
by Git to be committed before v2's real run. Changing them to make one video look better or worse would be tuning
without labels.

## Output (for M7, M9, M10)

`storage\videos\<video_id>\behaviour\behaviour.json`:

`video_id`, `module`, `schema_version`, `created_at`, `input`, `config` (with `window_steps`,
`min_event_steps`), `score_meaning`, `operational_definitions`, `feature_columns`, `summary`
(`flow_steps`, `total_events`, per indicator `events`, `active_steps`, `evaluable_steps`,
`max_score`), `events[]`, `limitations[]`, and `frames[]`.

**`frames[]`** is a flat, numbers-only table with one row per flow step (T-1): `frame_index`,
`timestamp_s`, then for each of the 6 indicators `<name>_score` (0..1), `<name>_active` (0/1),
`<name>_evaluable` (0/1): **18 feature columns**, in the order of `feature_columns`.
For M7: keep the `evaluable` columns next to the scores, so "unknown" is not read as "normal".

## Results on the one real video, and what they mean

| Run | M5 crowd mask | `opposing_flow` | Other five |
| --- | --- | --- | --- |
| v1 | feet density | 3 events, active 53 of 68 steps | no events |
| v2 (current) | person boxes | **0 events** | no events |

Files: `evidence\M6_real_run_summary_v1.txt`, `M6_real_run_summary.txt` (current),
`M6_v1_vs_v2.txt`, `M6_scores_v1.png`, `M6_scores.png`.

Why v2 is silent here, counted over 612 region-steps on the new M5 numbers (before the 1 s
duration): condition (a) holds 158 times, (b) 162, **(c) only 5**; (a)+(b) 139; all three 2.
So (b) removes little, and the **density condition** removes almost everything.

What this means:

* On this ordinary-looking clip, v2 no longer raises events. If the clip is normal, that is fewer
  false alarms.
* It does **not** show that v2 can detect dangerous counter-flow. This clip has no example of it,
  and v2 was designed after seeing v1 fail on this same clip.
* v2 could easily **miss** real counter-flow: in a place that is already crowded, the density
  condition compares with an equally crowded recent past and stays closed.
* The `opposing_flow_score` line is still high for most of the clip (it measures two-way motion
  only).
* The silent rules prove nothing about missed or false alarms. Labelled normal and abnormal
  clips are needed to measure precision and recall.

## Limits

Also written into every `behaviour.json`. In short: not ground truth; inherits M4/M5 errors
(missed people, feet-based crowd mask, optical-flow noise, perspective); short or unusual-from-
the-start videos defeat the baseline; image units depend on camera view; PostgreSQL is planned,
not implemented.

## Files

| File | Purpose and main functions |
| --- | --- |
| `m6_abnormal/config.py` | `BehaviourConfig`: all thresholds and windows |
| `m6_abnormal/services/rules.py` | One function per rule on plain lists, plus `rolling_baseline`, score helpers, `count_transitions`, `side_inflow`, `runs_at_least`, `build_events` |
| `m6_abnormal/services/analysis.py` | `load_flow`, `check_inputs`, `analyze_behaviour`, `run_behaviour`, definitions, limitations, error classes |
| `m6_abnormal/api.py` | `create_behaviour_router`, `behaviour_dir` |
| `m6_abnormal/scripts/plot_scores.py` | `plot`: the score chart |
| `tests/test_rules.py` | Synthetic series for every rule, durations and merging |
| `tests/test_opposing_v2.py` | The v2 conditions on synthetic series |
| `tests/test_behaviour_api.py` | Endpoints, errors, full M4-M6 run on a synthetic video |
| `tests/test_real_video.py` | One row per flow step on the real video |

Changed outside this folder: `app/main.py` registers the router.
