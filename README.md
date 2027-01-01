# ICBPS evaluation setup

Use Python 3.11, Node.js 22 or later and PostgreSQL on Windows. Run these commands in PowerShell from the clone.

```powershell
py -3.11 -m venv icbps-backend-m1-m2/.venv
$python = '.\icbps-backend-m1-m2\.venv\Scripts\python.exe'
& $python -m pip install -r icbps-backend-m1-m2/requirements.txt
& $python backend-pipeline/scripts/setup_database.py
& $python -m uvicorn app.main:app --app-dir icbps-backend-m1-m2 --host 127.0.0.1 --port 8000
```

In a second PowerShell window at the clone root, run the frontend.

```powershell
Set-Location frontend
npm.cmd ci
npm.cmd run dev -- --host 127.0.0.1 --port 5173
```

Open http://127.0.0.1:5173 and sign in with a local account created by the setup script. The first detector run may require internet access for Ultralytics to retrieve YOLOv8n. Bring your demo recording separately. The evaluation branch includes the ICBPS ConvLSTM checkpoints and current-time readout. It uses a new local PostgreSQL database and local credentials.

The prediction panel uses the same behaviour criteria for Current status and the three future horizons. Recalculate forecasts for recordings saved before the current-time readout was added. The separate panic alert history uses its original model. The new levels are experimental and do not issue automatic alerts.

