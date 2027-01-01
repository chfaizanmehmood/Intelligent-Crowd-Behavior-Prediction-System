# ICBPS · Calibration and counting review

## Model decision

Keep large_8s_real_corridor for continuity. This is a large two-layer ConvLSTM plus its recovered logistic component, using eight seconds of movement. It led the original 5 s check criterion by less than 0.001 AUC. At 10 s, medium 15 s mixed had the best mean unseen AUC. Neither result establishes a statistically significant winner. The unseen column has already been inspected and cannot act as an independent selection set for another round of tuning.

The comparison read [all 60 archived checkpoints](US23_checkpoints.csv) and aggregated their **existing** Kaggle metrics. Five folds per configuration. Each fold averages available behaviour-camera pairs. Coverage varies. Fold averages receive equal weight. AP means average precision and is included in [the CSV](US23_models.csv). The thresholds below apply only to the bundle actually used by the website.

| Setting | Check AUC 3 / 5 / 10 s | Unseen AUC 3 / 5 / 10 s |
| --- | --- | --- |
| large, 8 s · real | 0.8954 / 0.8927 / 0.8815 | 0.8098 / 0.7915 / 0.7485 |
| large, 8 s · mixed | 0.8955 / 0.8917 / 0.8832 | 0.8112 / 0.8024 / 0.7865 |
| medium, 8 s · real | 0.8924 / 0.8886 / 0.8801 | 0.8009 / 0.7819 / 0.7365 |
| medium, 8 s · mixed | 0.8889 / 0.8851 / 0.8770 | 0.8079 / 0.8018 / 0.7854 |
| medium, 15 s · real | 0.8829 / 0.8836 / 0.8786 | 0.7629 / 0.7765 / 0.7753 |
| medium, 15 s · mixed | 0.8841 / 0.8819 / 0.8768 | 0.7942 / 0.8047 / 0.8138 |
| small, 8 s · real | 0.8845 / 0.8810 / 0.8733 | 0.7989 / 0.7807 / 0.7405 |
| small, 8 s · mixed | 0.8801 / 0.8769 / 0.8704 | 0.8121 / 0.8059 / 0.7882 |
| medium, 15 s · simulated | 0.7703 / 0.7675 / 0.7554 | 0.7729 / 0.7631 / 0.7621 |
| large, 8 s · simulated | 0.7633 / 0.7495 / 0.7330 | 0.7823 / 0.7652 / 0.7445 |
| medium, 8 s · simulated | 0.7578 / 0.7440 / 0.7233 | 0.7790 / 0.7610 / 0.7369 |
| small, 8 s · simulated | 0.7434 / 0.7351 / 0.7176 | 0.7639 / 0.7519 / 0.7323 |

## Local thresholds

24 check recordings from the original split, 3,980 overlapping windows. Compare against 15 separate corridor recordings, 4,161 windows, already inspected in Phase 1. The data consist of staged trajectories. No YOLO errors are included here. Only local blocks with at least five recent people and the behaviour absent at issue qualify. Maximise F1 per horizon on the check set with at least three positive and three negative recordings. Target is the exact future block state. Scores are model outputs without probability calibration.

| Behaviour | Lead | Threshold | Old F1 | New F1 | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- |
| congestion | 3 | 0.348997 | 36.0% | 35.3% | 26.4% | 53.5% |
| opposing flow | 3 | 0.179233 | 27.1% | 34.6% | 36.8% | 32.6% |
| standstill | 3 | 0.473083 | 15.9% | 20.7% | 12.1% | 73.4% |
| density build-up | 3 | 0.163587 | 10.0% | 15.0% | 18.4% | 12.7% |
| congestion | 5 | 0.291916 | 40.5% | 40.6% | 31.2% | 58.1% |
| opposing flow | 5 | 0.186385 | 26.8% | 34.5% | 39.5% | 30.6% |
| standstill | 5 | 0.469043 | 17.9% | 23.2% | 13.7% | 74.5% |
| density build-up | 5 | 0.112558 | 4.6% | 12.1% | 11.6% | 12.8% |
| congestion | 10 | 0.245586 | 48.6% | 49.7% | 40.2% | 65.0% |
| opposing flow | 10 | 0.177639 | 25.4% | 35.3% | 41.6% | 30.7% |
| standstill | 10 | 0.458636 | 21.2% | 27.4% | 16.7% | 76.6% |
| density build-up | 10 | 0.020192 | 0.0% | 5.6% | 3.1% | 35.8% |

F1 rose on 11 of 12 comparisons. The 10 s density build-up threshold found more positives but precision was only 3.1%. A low score crossing this cutoff cannot justify dispatch. [Thresholds and confusion counts](US23_thresholds.json).

### Synthetic research only

Real validation contained zero positive runs for stop-and-go and panic-like running, and one or two for sudden acceleration. Fit these nine exploratory thresholds on 28 generated runs and check on 28 separate generated runs. Each of 14 scenario families supplied two runs per split, excluding Phase 1 selections. Very low F1 and tiny thresholds make these unsuitable for the website.

| Behaviour | Lead | Simulated threshold | Test F1 |
| --- | --- | --- | --- |
| stop and go | 3 | 0.000119582 | 0.2% |
| stop and go | 5 | 0.000681452 | 5.1% |
| stop and go | 10 | 6.19945e-06 | 0.3% |
| sudden acceleration | 3 | 4.25342e-06 | 2.5% |
| sudden acceleration | 5 | 3.67361e-05 | 1.8% |
| sudden acceleration | 10 | 8.12486e-05 | 3.3% |
| panic-like running | 3 | 2.4416e-06 | 0.1% |
| panic-like running | 5 | 1.75493e-06 | 0.1% |
| panic-like running | 10 | 2.10365e-06 | 0.2% |

## Operator display

A forecast for any region and one for an individual block have different error rates. The research comparison under Forecast details uses the peak score for each behaviour on the exact supported model and regular samples only. Standstill remains informational. The main display retains its previous policy. No automatic commands are sent. The data have no verified three-level danger labels, so these studies cannot calibrate Dangerous.

| Behaviour | Balanced 3 / 5 / 10 s | Strict 3 / 5 / 10 s |
| --- | --- | --- |
| congestion | 0.43534 / 0.42437 / 0.36104 | 0.58026 / 0.68715 / 0.71554 |
| opposing flow | 0.15207 / 0.22791 / 0.31447 | 0.03659 / 0.05165 / 0.08479 |
| standstill | 0.42852 / 0.34973 / 0.3706 | 0.62932 / 0.66947 / 0.6874 |
| density build-up | 0.01854 / 0.01507 / 0.00886 | 0.06181 / 0.05582 / 0.02873 |

Balanced maximises sensitivity plus specificity per behaviour. Strict limits each behaviour to 3% false positives on its validation negatives. It was explored after seeing the corridor degradation. Timing selection searched 36 combinations for mean validation balanced accuracy minus 0.25 times the fraction of transitions. Both candidates require 0.5 s to rise and 1 s to clear. Balanced releases below its threshold, strict below 80%. Current policy requires 1 s to rise and 5 s below 80% to clear. All policies reset on excluded sparse samples in this controlled comparison. The binary target is any future congestion, opposing flow or density build-up in eligible blocks, including ongoing behaviour. This does not measure injury or emergency risk.

| Data | Policy | Balanced accuracy 3 / 5 / 10 s | False positives 3 / 5 / 10 s | Misses 3 / 5 / 10 s |
| --- | --- | --- | --- | --- |
| Validation | Current | 88.7% / 87.7% / 82.4% | 105 / 120 / 211 | 89 / 109 / 156 |
| Validation | Balanced | 93.9% / 91.6% / 88.0% | 43 / 70 / 126 | 130 / 141 / 183 |
| Validation | Strict | 93.8% / 87.8% / 78.5% | 42 / 59 / 105 | 141 / 439 / 836 |
| Corridor | Current | 63.7% / 58.6% / 54.2% | 51 / 82 / 214 | 34 / 36 / 32 |
| Corridor | Balanced | 57.5% / 55.3% / 52.6% | 60 / 89 / 223 | 16 / 16 / 14 |
| Corridor | Strict | 56.1% / 55.3% / 52.6% | 62 / 89 / 223 | 16 / 16 / 14 |
| Short entrance | Current | 43.8% / 43.8% / 42.3% | 40 / 89 / 48 | 41 / 33 / 12 |
| Short entrance | Balanced | 57.0% / 59.3% / 56.7% | 33 / 71 / 20 | 22 / 17 / 10 |
| Short entrance | Strict | 57.6% / 67.0% / 56.7% | 32 / 47 / 4 | 24 / 25 / 11 |

The 23 short entrance recordings (220 windows) were excluded by the original minimum length and evaluated after freezing both candidates. At +10 s only 13 samples were positive. The strict policy missed 11 of those. Both candidates performed worse than current on corridor balanced accuracy. Neither qualifies as a general replacement. The old policy also has poor specificity there.

## Detector choice

Keep YOLOv8n and 640 resolution. Use 0.15 confidence for new analyses. The validation trade-off retained at least 87% precision on both cameras with lower counting error than 0.25. Higher resolution was slower and lowering to 0.10 further reduced precision. The choice is a project trade-off. Only YOLOv8n weights were present. This was a settings benchmark, without new training or downloads.

[Full measurement table](US24_count_metrics.csv) covers 40 Mall frames and 40 MOT20-02 frames. Earlier frames were used for parameter selection and later frames for checking. Mall used 20/20 frames and the station used 21/19. These are different times from the same cameras. Person matches use the existing Mall head-point method or one-to-one box IoU at least 0.5 on marked MOT pedestrians. Frame extraction was capped at 640 pixels. The resolution comparison varied detector inference size. Confidence sweeps filter one 0.10 inference per size. Inference timing includes concurrent CPU work. Count error is mean absolute people per frame.

| Camera | Confidence | Count error | Precision | Recall |
| --- | --- | --- | --- | --- |
| mall | 0.15 | 11.0 | 90.6% | 57.5% |
| mall | 0.25 | 13.75 | 95.1% | 51.7% |
| station | 0.15 | 45.95 | 89.6% | 29.6% |
| station | 0.25 | 49.68 | 93.9% | 25.9% |

[Replay](US24_forecast.csv) at 0.15 raised regular coverage from 60 to 81 out of 84 street samples and from 24 to 125 out of 207 station samples. At 10 s the displayed Warning sample counts went from 0 to 15 and 43 to 73 respectively. These are repeated time samples, not independent incidents. Neither video provides emergency labels. More coverage does not prove better prediction. Existing saved reports retain their original detections.

## Reproduction

Use PowerShell at D:\ICBPS with the existing venv, node and locally retained data. These are the commands for a clean evaluation workspace. The scripts deliberately create new files and refuse to overwrite prior evidence. Keep the existing Phase 1 corridor cache and the original demo JSONs. No dependency changes are required.

~~~powershell
$py = '.\icbps-backend-m1-m2\.venv\Scripts\python.exe'
$dir = 'backend-m8-convlstm/scripts'
& $py -B -u "$dir/phase2_compare.py"
& $py -B -u "$dir/phase2_validation.py"
& $py -B -u "$dir/phase2_calibrate.py"
& $py -B -u "$dir/phase2_panel.py"
& $py -B -u "$dir/phase2_strict.py"
& $py -B -u "$dir/phase2_short.py"
& $py -B -u "$dir/phase2_synthetic.py"
& $py -B -m pytest -q -p no:cacheprovider backend-m8-convlstm/tests/test_phase2.py backend-m8-convlstm/tests/test_phase1.py
& $py -B -u backend-m3-yolo/scripts/phase3_counting.py
& $py -B backend-m3-yolo/scripts/phase3_summary.py
& $py -B -u backend-m3-yolo/scripts/phase3_replay.py
node backend-m3-yolo/scripts/phase3_panel.mjs
node frontend/calibration.test.mjs
node frontend/forecastLevel.test.mjs
Push-Location frontend
npm.cmd run build -- --outDir ../tmp/us23-build
Pop-Location
$env:ICBPS_DATABASE_URL='sqlite://'
& $py -B -m pytest -q -p no:cacheprovider backend-m3-yolo/tests
& $py -B -m pytest -q -p no:cacheprovider backend-pipeline/tests
~~~

The comparator checks archive files and averages metrics. Validation reconstructs the exact check partition. Calibration selects local and screen thresholds. The two panel studies compare confirmation and release timing. The short and synthetic scripts evaluate disjoint sets. The counting scripts measure YOLO errors and summarise them. Replay and the Node panel script evaluate the actual forecast path on both demos. In the frontend, calibration.ts holds the measured operating points for the supported model and replays them without affecting risk or dispatch. The UI uses the balanced comparison only. The older Phase 1 replay explicitly requests 0.25 for reproducibility.

The detector and pipeline suites use an isolated in-memory database. The first sandbox test attempt could not connect to PostgreSQL. The detector test rerun with local socket access and an isolated database passed 26 tests. The forecasting tests passed 9 tests, the two Node checks passed and the frontend build succeeded. The deliberate one-run threshold and old confidence mutations both failed as expected.

The full pipeline suite passed 115 tests in 132.84 seconds. Its warnings concerned the Starlette TestClient dependency and a short key in a token rejection test. See US24_pipeline_verified.txt and US24_m3_verified.txt.
