# ICBPS integrated pipeline

One request that runs **M3 -> M4 -> M5 -> M6 -> M7** for an uploaded video, and one that returns
all saved results together. It calls each module's existing service and contains no analysis
logic of its own.

**Prediction (ConvLSTM, M8), Safe/Warning/Dangerous classification (M9) and alerts (M10) are not
yet implemented.** The API says so and returns nothing in their place.

## API

`POST /api/analyze-video/{video_id}?force=false`

| Stage status | Meaning |
| --- | --- |
| `done` | Computed in this request (`reason` says why) |
| `skipped_existing` | The saved result is current |
| `failed` | This stage failed; the request stops here |
| `not_run` | Comes after the failed stage |

Each stage also returns `seconds` and `keyNumbers`. The request waits until the work ends.

**When is a stage skipped?** Only when its saved result is **current**, meaning it still belongs
to the present inputs and settings. A file that merely exists is not enough:

| Stage | Current when |
| --- | --- |
| `m3_detection` | The report exists (YOLO runs only if it is missing, or with `force=true`) |
| `m4_density` | Made from this M3 report, with the present config and output version |
| `m5_flow` | Made from these M4 numbers and this M3 report, with the present config |
| `m6_behaviour` | Made from this M5 run, with the present rule config and version |
| `m7_features` | All five source files are byte-for-byte the ones it was built from; same window config |

Once one stage is recomputed, **all later stages are recomputed**. `force=true` recomputes all
five, including YOLO. If M3 settings change, use `force=true`: an existing report is kept.

**Failure:** `422` (a module refused its input), `503` (YOLO unavailable) or `500` (unexpected),
with `{"detail":{"error":"stage_failed","message":...,"failedStage":...,"causeCode":...,"stages":[...]}}`.
Earlier results stay saved. Run again after fixing the cause: finished stages are skipped.

**One run per video:** a second request for a video that is being processed gets `409
already_running` at once. The lock is held in the memory of **one server process**: it does not
protect several worker processes, and the single-module endpoints (such as
`/api/analyze-flow`) do not use it.

`GET /api/results/{video_id}` returns: `videoId`, `processing`, `stages` (`exists` and
`state`: current / missing / stale), `video`, `detection` (detector, sampling, frame size),
`personCounts` (per frame), `behaviour` (summary and events), `features` (M7 summary) and
`notYetImplemented`. Missing sections are `null`. **Check `stages.*.state`:** a section can be
present but `stale` (for example after one module was run on its own).

## Test it in Swagger

1. Start the API:

```powershell
D:\ICBPS\icbps-backend-m1-m2\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir D:\ICBPS\icbps-backend-m1-m2
```

Expect `Uvicorn running on http://127.0.0.1:8000`.

2. Open http://127.0.0.1:8000/docs.
3. To see a run from scratch: `POST /api/upload-video` -> **Try it out** -> choose your video ->
   **Execute**. Expect **201** and a new `videoId`. Copy it.
   (The id already created during testing is `ab600a987e9141d5b37e4935b5bc0089`.)
4. Section **Pipeline**: `POST /api/analyze-video/{video_id}` -> **Try it out** -> paste the id ->
   leave `force` false -> **Execute**.
   * New upload: **200**, `"status": "completed"`, all five stages `done`. For the 14 s test
     video this took 24.7 s on the development PC (about 18.6 s of it YOLO).
   * Same id again (or the test id above): **200**, all five `skipped_existing`.
5. `GET /api/results/{video_id}` -> **Try it out** -> paste the id -> **Execute**. For the test
   video expect **200**, all `stages` `current`, 69 entries in `personCounts`,
   `behaviour.summary.total_events` 0, `features.shapes.features` `[68, 3, 18, 32]`,
   `features.windows` 61, and `notYetImplemented` listing prediction, risk classification and alerts.
6. Error check: `GET` with `00000000000000000000000000000000`: **404** `video_not_found`.

If **Execute** says "Required field is not provided" although the box is filled, click
**Execute** again.

## Tests

```powershell
cd D:\ICBPS\backend-pipeline
```

```powershell
..\icbps-backend-m1-m2\.venv\Scripts\python.exe -m pytest -v
```

Expected: `23 passed`. `test_orchestrator.py` uses **mocked** stages; `test_pipeline_api.py` runs
the real stages on a **synthetic** video with a **fake** detector. Neither runs YOLO.

All suites of the project in one go (used as Phase 3 evidence):

```powershell
powershell -ExecutionPolicy Bypass -File D:\ICBPS\run_all_tests.ps1
```

Expected last lines: a table ending `TOTAL 342 0 0 0 OK` and
`Saved: D:\ICBPS\evidence\all_tests_latest.txt`. `-ExecutionPolicy Bypass` applies to this one
run only; no Windows setting is changed.

## End-to-end evidence

`evidence\F_real_run_summary.txt` and `F_real_run_response.json`: the same video bytes uploaded
as a new id and analyzed from scratch. All compared numbers matched the earlier id, and M3's
boxes and confidences and the M4, M5 and M7 arrays were identical. That shows the run is
repeatable **on this PC with these versions**. It says nothing about accuracy.

## Limits

* Synchronous: a long video keeps the request open. There are no background jobs or progress bar.
* Lock is per process (see above). No authentication, activity log or database yet
  (PostgreSQL is planned).
* Results are files under `storage\videos\<id>\`.

## Files

| File | Purpose and main functions |
| --- | --- |
| `icbps_pipeline/services/orchestrator.py` | `Stage`, `run_stages` (order, skip, force, stop on failure), `video_lock`, `is_running`, errors |
| `icbps_pipeline/services/stages.py` | `build_stages`: for each module, how to check, run and summarise it |
| `icbps_pipeline/services/results.py` | `build_results`: the combined view |
| `icbps_pipeline/api.py` | `create_pipeline_router`: the two endpoints |
| `tests/test_orchestrator.py`, `tests/test_pipeline_api.py` | Tests |
| `..\run_all_tests.ps1` | Runs every suite and saves the output |

Changed outside this folder: `icbps-backend-m1-m2\app\main.py` registers the router.
