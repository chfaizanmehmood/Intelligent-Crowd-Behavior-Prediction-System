# ICBPS M8: ConvLSTM crowd-state prediction (first experiments)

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

## Limits

* 31 staged videos, one place, 11 panic events. Results with this little data can change a lot with another split.
* Different cameras, places and real incidents have not been tested.
* Flow and density come from the M4/M5 pipeline, whose accuracy is itself unmeasured.
* Warning (a slow build-up of density or abnormality) is not learnable from these labels, so it is not claimed.
* ConvLSTM details: 2 layers of 16, 3x3 convolutions, input pooled to 9x16, 20 epochs, half the training windows each
  epoch, no tuning on test videos (settings fixed in advance). Two seeds only.
* Input is scaled with training-video statistics only. The M7 scalar columns are not used.

## Run

```powershell
cd D:\ICBPS\backend-m8-convlstm
..\icbps-backend-m1-m2\.venv\Scripts\python.exe -m pytest -v
```

Expected: `22 passed`. To rebuild the features and results (about 20 minutes plus 45 minutes on a CPU):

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
| `scripts/extract_med.py`, `scripts/train_med.py` | Run the pipeline on the videos; train and test |
| `tests/` | 22 tests (synthetic data, plus one that reads the real label file) |
