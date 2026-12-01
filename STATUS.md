# ICBPS implementation status

Only evidence-backed statuses. "Written" = code exists. "Executed" = run with real output. "Tested" = automated tests passed.

| Module | Written | Executed | Tested | Evidence / notes |
| --- | --- | --- | --- | --- |
| M1 Upload, validation, storage | Yes | Yes | Yes (25/25 with M2) | Verified in a separate environment on a synthetic video. 2026-12-01: 25/25 re-run locally after the M4 router was added, `evidence\M4_regression_m1m2_m3.txt` |
| M2 Frame extraction, preprocessing | Yes | Yes | Yes | Same as above; user also ran synthetic 720p/1080p, 30 fps MP4 |
| M3 YOLOv8 person detection | Yes | Yes (one video with people, reported by user) | Yes (20/20, YOLO mocked) | Accuracy on crowded footage NOT evaluated. 2026-12-01: Claude re-ran the 20 mocked tests (`evidence\M4_regression_m1m2_m3.txt`) and read the saved real report; Claude did not re-run real detection |
| M4 Density and movement | Yes | Yes (one real video, 69 sampled frames, through the API) | Yes (84/84 after the any-shape fix; mutation checks caught) | Counts are YOLO detections, accuracy NOT measured. Image-space density only (no per m2). No speed or direction. PostgreSQL planned, not implemented. `evidence\M4_pytest.txt`, `M4_mutation_checks.txt`, `M4_real_run_summary.txt`, `M4_real_run_response.json`, `evidence\M4_density_samples\*.png` (maps follow the detections by eye; some visible people appear undetected; not an accuracy measure). Swagger POST and GET checked on port 8000. Any video shape: 4:3 and portrait tested with SYNTHETIC data only; on the real 16:9 video the new maps are byte-identical to the old (`evidence\M4b_backward_compat.txt`, `M4b_pytest.txt`, `M4b_mutation_checks.txt`, `regression_A.txt`) |
| M5 Optical flow and crowd flow | Yes | Yes (one real video, 68 flow steps, through the API; re-run with the M5b box mask) | Yes (74/74; mutation checks caught) | Flow accuracy NOT measured. No m/s. M5b: crowd mask now from full person boxes (old feet-density mask still selectable); whole-frame flow_maps identical, crowd-only numbers changed (`evidence\M5b_before_after.txt`), not shown to be more accurate. 4:3 and portrait tested with SYNTHETIC data only. `evidence\M5b_pytest.txt`, `M5b_mutation_checks.txt`, `M5b_real_run_response.json`, `M5b_flow_samples\`, `regression_D.txt`; first version: `M5_*` |
| M6 Abnormal behaviour rules | Yes | Yes (one real video, 68 steps, through the API; opposing_flow v2) | Yes (73/73; mutation checks caught) | Rules are operational definitions, NOT ground truth, NOT validated on labelled abnormal footage; tests use SYNTHETIC series. v1 opposing_flow: 3 events, 53 of 68 steps on ordinary two-way walking. v2 (values committed before its real run): 0 events, mainly because the density condition held in only 5 of 612 region-steps; v2 is NOT shown to detect counter-flow and may miss it in steadily crowded scenes. No events from any rule. No Safe/Warning/Dangerous output. `evidence\M6b_pytest.txt`, `M6b_mutation_checks.txt`, `M6_real_run_summary.txt`, `M6_real_run_summary_v1.txt`, `M6_v1_vs_v2.txt`, `M6_scores.png`, `regression_D.txt` |
| M7 Spatiotemporal features | No | No | No | |
| M8 ConvLSTM | No | No | No | Core component; starts after M7 |
| M9 Risk classification | No | No | No | |
| M10 Alerts | No | No | No | |
| Pipeline integration, DB, auth, logging | No | No | No | |
| Frontend connected to real API | No | No | No | Frontend is mock only |

Evaluation done so far on crowded footage: none (no labelled data used; M4-M6 real runs on one 13.7 s clip are checks that they run, plus visual inspection).