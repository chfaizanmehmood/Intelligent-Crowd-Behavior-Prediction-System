# ICBPS implementation status

Only evidence-backed statuses. "Written" = code exists. "Executed" = run with real output. "Tested" = automated tests passed.

| Module | Written | Executed | Tested | Evidence / notes |
| --- | --- | --- | --- | --- |
| M1 Upload, validation, storage | Yes | Yes | Yes (25/25 with M2) | Verified in a separate environment on a synthetic video; re-run locally and save to `evidence\` |
| M2 Frame extraction, preprocessing | Yes | Yes | Yes | Same as above; user also ran synthetic 720p/1080p, 30 fps MP4 |
| M3 YOLOv8 person detection | Yes | Yes (one video with people, reported by user) | Yes (20/20, YOLO mocked) | Accuracy on crowded footage NOT evaluated. Not yet independently verified |
| M4 Density and movement | No | No | No | |
| M5 Optical flow and crowd flow | No | No | No | |
| M6 Abnormal behaviour rules | No | No | No | |
| M7 Spatiotemporal features | No | No | No | |
| M8 ConvLSTM | No | No | No | Core component; starts after M7 |
| M9 Risk classification | No | No | No | |
| M10 Alerts | No | No | No | |
| Pipeline integration, DB, auth, logging | No | No | No | |
| Frontend connected to real API | No | No | No | Frontend is mock only |

Evaluation done so far on crowded footage: none.