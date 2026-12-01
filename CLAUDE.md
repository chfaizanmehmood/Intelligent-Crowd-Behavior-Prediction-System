# ICBPS: Intelligent Crowd Behavior Prediction System (FYP, group S26CS042)

Final-year project, University of Central Punjab. The user (project leader, Faizan) is a beginner in parts of this stack and must be able to explain and defend every module in the viva. SDS Phase III is due 3 Dec 2026 and the final project 8 Dec 2026 (user-stated dates).

## Folders (Windows, D:\ICBPS)
- `frontend\`: React 18 + Vite + TypeScript prototype. Currently MOCK data only. Do not redesign it; wire it to real APIs later.
- `icbps-backend-m1-m2\`: FastAPI backend, modules M1/M2 (upload, validation, storage, frame extraction). 25 tests passed.
- `backend-m3-yolo\`: M3 YOLOv8 person detection (reported 20 tests passing with mocked YOLO, plus a manual real-video run).
FIRST TASK in any new session: inspect these three folders, say which backend folder is the latest, and propose merging them into ONE `backend\` inside the Git clone of https://github.com/chfaizanmehmood/Intelligent-Crowd-Behavior-Prediction-System (branches: main, frontend, Frame-Extraction). Never delete or overwrite existing files or branches without asking.

## Approved scope (fixed, do not remove features)
Phase 1 (SRS) and Phase 2 (SDS) are approved. Pipeline: upload/validate/frames, YOLO person detection, density estimation, optical flow and crowd flow, abnormal behaviour logic, spatiotemporal features, **ConvLSTM prediction (mandatory core; never replace with rules)**, Safe/Warning/Dangerous classification, alerts, React dashboard, auth, logging, database (PostgreSQL per SDS). Group-level analysis only: no identity recognition, no per-person tracking labels in the UI.
Current goal: finish everything BEFORE ConvLSTM (M4 to M7 plus an integrated pipeline and API). ConvLSTM (M8) comes next; shape M7's output for it.

## Module plan
- M4 density + movement: per-frame person count, density map on a FIXED grid, region counts, density change over time.
- M5 optical flow (OpenCV Farneback): flow maps on the SAME grid, speed, direction, opposing flow.
- M6 abnormal behaviour rules: sudden acceleration, stop-and-go, opposing flow, density buildup. Rules are operational definitions, not ground truth: say so in docs.
- M7 spatiotemporal features: stack per time window into arrays shaped `(T, C, H, W)` with channels density, flow-x, flow-y (plus scalar feature series). Save `.npy` plus a JSON manifest. This is the ConvLSTM input.
- Grid size and sampling fps live in ONE config place; every module reads them. Do not hard-code them twice.
- YOLO limits: it undercounts in very dense crowds. Keep person detection and density estimation as separate modules with a clear interface so a density-regression model can be swapped in later. YOLOv8n is the approved default; YOLO26n may be benchmarked on the same frames, and the version is chosen by measured results only.

## Rules of work
1. One module at a time. Inspect existing code and API contracts first. Match the existing style (services in `app/services`, scripts in `scripts`, tests in `tests`). Do not break or duplicate working code.
2. For EVERY module report three things separately: code written, code actually executed (with the command and real output), and tests that passed. Never mark a module complete because code exists.
3. Never fabricate results, accuracy, counts, or placeholder AI outputs. If a number was not computed, say so. Synthetic videos are fine for tests but must be labelled synthetic.
4. Tests: pytest. Include edge cases and a deliberate "break the code, confirm the test fails" check for the key logic. Save test output to `evidence\<module>_pytest.txt` after each module (used in the Phase 3 report).
5. Keep `STATUS.md` (repo root) updated only with evidence-backed statuses.
6. Explain each new file, function, dependency and command briefly in plain language, with exact PowerShell commands and the expected output. No unnecessary dependencies; say why each new one is needed.
7. Git: one feature branch per module (`feature/US-02-density`, ...), small commits (`feat(US-02): ...`), no pushes to `main`. If Claude helped write a commit, it may carry a Co-Authored-By line; the user decides.
8. Real-footage accuracy is unmeasured. Report counting error only against actual annotations (e.g. the Mall dataset); otherwise report qualitative checks.
9. Docs must match the code: never describe a feature as implemented before it is executed and tested.

## Known facts
- M1/M2 API: `GET /api/health`; `POST /api/upload-video` returns `videoId, status, filename, sizeBytes, fps, frameCount, width, height, durationSeconds`; errors `{"detail":{"error":code,"message":...}}` with 415/413/422. Videos at `storage/videos/<id>/original.<ext>` plus `meta.json`. `app/services/frame_extraction.py`: `iter_frames`, `save_frames`.
- Planned SDS endpoints: analyze-video, predict-risk, generate-alert, `GET /api/results/{video_id}`, `GET /api/alerts`, `GET /api/activity-log`, `POST /api/login`.
- Hardware: Intel Core i5 (8th gen), 16 GB RAM, no NVIDIA GPU. Run on CPU; use free Google Colab only for training.
- Python 3.10+, VS Code, Windows PowerShell.