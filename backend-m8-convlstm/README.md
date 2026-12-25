# ICBPS M8: ConvLSTM crowd-state prediction (experiments, not a finished predictor)

Trains a small ConvLSTM on the M7 feature arrays to say, for a window of 1.6 s of video, what the crowd
state is **now** and what it will be **+1 s, +3 s and +5 s** ahead. It is tested with 5-fold
cross-validation over **whole videos** (a video is never in both training and test data).

## Data

Motion Emotion dataset (MED): 31 staged videos, 854x480, 30 fps, about 44,000 frames, labelled frame by
frame (panic, fight, congestion, obstacle, neutral, nothing). It was downloaded from the Dropbox link on
the dataset's GitHub page. No licence is stated, so check the terms before sharing the videos or labels.
The videos are not in this repository.

All videos look like one courtyard from an elevated camera, with small changes of angle and zoom, so a good
score here says nothing about other places. The 31 videos were run through the existing pipeline
(M3 to M7) by `scripts/extract_med.py`, giving arrays of shape (T, 3, 18, 32).

## What the data can and cannot support (computed, see `evidence/M8_feature_check.txt`)

* **Panic is visible**: optical-flow speed in panic frames is about 4x neutral (8.4e-3 against 2.2e-3), in all 11 panic videos.
* **Fight, congestion and obstacle look like neutral** in density and flow in these videos.
* **Panic starts abruptly.** In 10 of 11 videos flow speed does not rise before the onset, then roughly doubles in
  the first second and triples in the second.

## Label schemes (a project decision; MED itself only gives behaviours)

| Scheme | Safe | Warning | Dangerous | Ignored |
| --- | --- | --- | --- | --- |
| `three_level` | neutral | congestion, obstacle | panic, fight | "nothing" |
| `panic_only` | neutral, congestion, obstacle | (not used) | panic | fight, "nothing" |

`panic_only` was added after the first experiment, once the feature check showed that only panic is visible.

## Results (real, from `evidence/`)

Pooled over all 31 test videos, `n` is about 5,700 windows. The simple baseline is a linear model on 11 hand-made
numbers per window (mean and spread of people count and flow speed, and similar).

**Experiment 1, three levels** (`evidence/M8_cv_three_level_summary.txt`, one seed): macro-F1 now 0.45 (ConvLSTM)
and 0.46 (baseline); a model that always says "Safe" gets 0.26. Warning is found about 30 % of the time. **The three-level
version does not work on this data**, because two of the three levels look like neutral.

**Experiment 2, panic only** (`evidence/M8_cv_panic_only_summary.txt`, two seeds, macro-F1; Dangerous recall in brackets):

| When | Always "Safe" | Baseline | ConvLSTM |
| --- | --- | --- | --- |
| now | 0.485 | **0.890** (0.86) | 0.835 (0.78) |
| +1 s | 0.484 | 0.806 (0.72) | 0.764 (0.66) |
| +3 s | 0.484 | 0.605 (0.59) | 0.658 (0.47) |
| +5 s | 0.482 | 0.529 (0.52) | 0.600 (0.39) |

* **Detecting panic now works**: all 11 panic onsets raised an alarm within 10 s; median delay after the onset was
  0.4 s (baseline) and 1.2 s (ConvLSTM) in the "now" setting, with about 0.8 to 1.0 false alarm runs per minute of video.
* **The ConvLSTM did not beat the simple baseline at detecting panic now.** It was somewhat better at +3 s and +5 s on
  macro-F1, but with lower Dangerous recall and many false alarms (2 to 8 alarm runs per minute at those horizons).
* **Predicting panic seconds ahead is not shown to work.** The "caught" and "lead time" numbers in the summary count any
  alarm in the 10 s before an onset, including false alarms, so large lead times there are not evidence of early warning.
  This matches the feature check: there is no visible build-up before a staged panic.
* The best use of the results is **fast detection (about a second) of panic**, not prediction.

## Test on other places (added later): train on all MED, test on UMN, Times Square and Turin

Run by `scripts/cross_test.py`. The model is trained on all 31 MED videos (`panic_only` labels) and then tested on real
videos from other places that it never saw. Results: `evidence/M8_crosstest_h32.txt` and `.png`, `evidence/M8_crosstest_h16.txt`.
One seed each, no tuning on the test videos.

**UMN** (11 real events: people walking, then running away; 320x240; 3 scenes): the label is "red alarm text visible in the
video" (`m8_convlstm/external.py`), so labels are derived from that overlay, not from a separate annotation file.

| Model | now macro-F1 | Dangerous found / precision (now) | +3 s macro-F1 | alarm within 10 s after the onset | false alarm runs per minute (now) |
| --- | --- | --- | --- | --- | --- |
| ConvLSTM 2 x 32 (115,000 parameters) | **0.72** | 44 % / 61 % | 0.50 | 10 of 11 | 2.6 |
| ConvLSTM 2 x 16 (30,000 parameters) | 0.63 | 50 % / 32 % | 0.47 | 11 of 11 | 4.5 |

* The larger model is better at the current state (fewer false alarms, higher F1). The real gain is precision, not recall.
* **Early prediction does not generalise.** At +3 s the larger model finds only 14 % of Dangerous frames, and the +3 s curve
  rises at the same moment as the "now" curve in the plot. Its "warned before onset" count (6 of 11, median lead 0.9 to 1.8 s)
  and the small model's "10 of 11, lead 9 to 10 s" are mostly flickering alarms, not real warnings: the small model raised
  4.5 to 5.6 false alarm runs per minute, so some alarm falls in almost every 10 s window.
* **Times Square (3 scenes, 138 s, no frame labels):** the larger model flags the running crowd in the middle scene (about 47 to 76 s)
  and does not flag the far overhead scene. Without labels this is a look at the curve, not a score.
* **Turin (2 clips, no labels):** both are flagged Dangerous most of the time (86 % and 48 % of windows). The clips are very dense,
  and one is hand-held news footage whose camera movement also creates optical flow, so this cannot be called correct.
  YOLO also misses most people at this density and distance.

## Limits

* 31 staged videos, one place, 11 panic events. Results with this little data can change a lot with another split.
* Different cameras, places and real incidents have not been tested.
* Flow and density come from the M4/M5 pipeline, whose accuracy is itself unmeasured.
* Warning (a slow build-up of density or abnormality) is not learnable from these labels, so it is not claimed.
* ConvLSTM details: 2 layers of 16 (or 32 in the other-places test), 3x3 convolutions, input pooled to 9x16, 20 epochs, half the
  training windows each epoch, no tuning on test videos (settings fixed in advance). One or two seeds only.
* The larger 2 x 32 model has been tested only on the other-places data above; the cross-validation on MED used 2 x 16.
* The model is written in PyTorch by this project (standard ConvLSTM design, Shi et al. 2015), not pretrained, and not copied from a repository.
* Input is scaled with training-video statistics only. The M7 scalar columns are not used.

## Run

```powershell
cd D:\ICBPS\backend-m8-convlstm
..\icbps-backend-m1-m2\.venv\Scripts\python.exe -m pytest -v
```

Expected: `40 passed`. To rebuild the features and results (about 20 minutes plus 45 minutes on a CPU):

```powershell
..\icbps-backend-m1-m2\.venv\Scripts\python.exe scripts\extract_med.py --part 0 --of 2
..\icbps-backend-m1-m2\.venv\Scripts\python.exe scripts\extract_med.py --part 1 --of 2
..\icbps-backend-m1-m2\.venv\Scripts\python.exe scripts\train_med.py --epochs 20 --seeds 0 1 --scheme panic_only --out run2_panic
```

(Run the two extraction parts at the same time in two windows. Put TEMP on D if C is nearly full.)

## Files

| File | Purpose |
| --- | --- |
| `m8_convlstm/labels.py` | Reads the MED label file and maps behaviours to levels |
| `m8_convlstm/data.py` | Loads M7 arrays, cuts 8-step windows, builds the "now / +1 s / +3 s / +5 s" targets |
| `m8_convlstm/splits.py` | The 5 folds made of whole videos |
| `m8_convlstm/model.py` | The ConvLSTM and the simple baseline |
| `m8_convlstm/train.py` | Training, prediction and cross-validation |
| `m8_convlstm/metrics.py` | Confusion matrix, F1, early-warning lead time, delay after onset, false alarms |
| `m8_convlstm/report.py` | Result tables |
| `m8_convlstm/external.py` | Finds the red alarm text in the UMN video to label its frames |
| `scripts/extract_med.py`, `scripts/process_videos.py`, `scripts/train_med.py` | Run the pipeline on the videos; train and test |
| `scripts/cross_test.py` | Train on all MED, save the model, test on UMN / Times Square / Turin |
| `scripts/remote_zip.py` | List and download single files from a huge remote .zip using HTTP Range requests (for datasets too big to download whole). Tested only on a local fake server so far |
| `scripts/mutation_checks.py` | Break key code on purpose and confirm the tests fail |
| `tests/` | 40 tests (synthetic data, plus one that reads the real label file) |
