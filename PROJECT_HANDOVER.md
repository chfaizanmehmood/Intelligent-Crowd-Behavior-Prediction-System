# ICBPS continuation checkpoint
Work in D:\ICBPS on feature/US-18-forecast-api and frontend's feature/US-18-forecast-panel. Preserve the pre-existing uncommitted gpu_training.py edits. No pushes, downloads or retraining. Backup in data/recovery_backup_8efb6dd. The local project is newer than github-ready. PostgreSQL schema checked read-only, ten tables, two users.

## M8
Commits 3aae462 and d87eca6. Original MED panic model still powers risk and alerts. The separate experimental behaviour forecast uses data/models/recovered/large_8s_real_corridor.pt, a CPU bundle from icbps_result.zip with reconstructed logistic coefficients. The small mixed fold exceeded the recovery tolerance. No ConvLSTM weights were retrained.
From the root in PowerShell, the following command recovered the large model. Do not rerun while the bundle exists. It only creates a new bundle.
```powershell
.\icbps-backend-m1-m2\.venv\Scripts\python.exe -B backend-m8-convlstm/scripts/recover_forecast.py large
```
See evidence/US17_large_cpu_recovery.txt. Corridor AUC 0.82530 vs Kaggle 0.82582. Validation 0.89014 vs 0.89016. CPU uses batches of 12 to fit laptop memory. behaviour_net.py shares the fitted baseline and ConvLSTM. operational_forecast.py pools density, normalises motion using elapsed time and emits a causal window every half-second after eight seconds. US17_m8_local_pytest.txt records 128 passes, US17_onset_pytest.txt another two. US17_sparse_break_check.txt shows the deliberate failure when disabling minimum counts.

## Warning-time check
```powershell
.\icbps-backend-m1-m2\.venv\Scripts\python.exe -B backend-m8-convlstm/scripts/test_warning_time.py
```
US17_onsets.txt records results using specialised overhead video maps, threshold 0.5, five-second horizon. Congestion 7/12 warned, 20 false episodes. Opposing flow 3/3, median lead 0.5 s. Standstill 25/53. Density build-up 1/176. Keep separate from operational alerts. Ordinary CCTV warning accuracy is unknown.

## Integration
forecast_api.py supports POST /api/forecast/{video_id} using existing M4-M6 outputs through M7 validation and stacking. LiveAnalysis also saves forecast rows. Risk and alerts shows ForecastPanel with 3/5/10 s horizons and area estimates. Older recordings have a button for recalculating from saved analysis. Existing UI and MED alerts remain available. Check evidence/US18* for latest results. Verify a fresh authenticated upload, playback and forecasts in a browser before claiming end-to-end completion. Use isolated temporary storage for tests and preserve existing videos. No new dependencies.

## Local startup
Use two PowerShell terminals from D:\ICBPS. Keep both open.
```powershell
Set-Location .\icbps-backend-m1-m2
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
```powershell
Set-Location .\frontend
npm.cmd run dev -- --host 127.0.0.1 --port 5173
```
Open http://127.0.0.1:5173 with the existing account. Do not expose credentials.

## US-18 verification
The experimental forecast is connected to recorded live analysis and the Risk and alerts screen (frontend db28b86). The earlier "not yet run on Kaggle" entry predates the downloaded result. See PROJECT_HANDOVER.md for model recovery and limitations. Saved evidence under evidence/US18_final_pipeline_pytest.txt records 115 passes, US18_frontend_build.txt a successful production build, and US18_saved_smoke.txt an HTTP 200 on existing recording 7c8017c46d0743888e9cd732a6701518 with 12 windows, 6 eligible. The dashboard and health endpoint returned 200 and unauthenticated videos returned 401 on localhost. Fresh authenticated browser upload and playback remain unverified.
