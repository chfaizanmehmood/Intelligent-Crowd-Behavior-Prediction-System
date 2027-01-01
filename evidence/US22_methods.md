# Phase 1 evaluation guide

## Which demo to use

- Use [MOT20-02](../data/phase1_demo/MOT20-02.mp4) for an example of changing predictions. The stationary elevated camera covers a crowd entering a station. At 45.6 seconds the smoothed +10 s panel first confirms a congestion warning for 55.6 seconds. At 61 seconds it confirms another warning driven by opposing flow. These are provisional forecasts. Of 207 forecasts, only 24 reached the standard five-person threshold in a local block. The camera has perspective and frequent occlusion.
- Use [MOT17-03](../data/phase1_demo/MOT17-03.mp4) as a control. It has 60 regular and 24 provisional forecasts. The displayed forecast stayed Safe throughout. This describes the output only.
- MOT17-04 had 7 regular forecasts out of 54. A fixed centre-walkway crop of MOT20-02 had only 2 regular forecasts out of 207. The crop was excluded from the recommended demo.
- [MOTChallenge 2020](https://motchallenge.net/data/MOT20/) supplied [station footage](https://motchallenge.net/sequenceVideos/MOT20-02-raw.webm) and [pedestrian annotations](https://motchallenge.net/data/MOT20Labels.zip). [MOTChallenge 2017](https://motchallenge.net/data/MOT17/) supplied the [03](https://motchallenge.net/sequenceVideos/MOT17-03-raw.webm) and [04](https://motchallenge.net/sequenceVideos/MOT17-04-raw.webm) previews. Files are local for research. The 960x540 preview videos were converted to H.264 MP4 at source cadence with FFmpeg, no audio, no temporal cuts. Original downloads and checksums retained. No footage committed.
- Also inspected [Jülich 120-degree crossing](https://doi.org/10.34735/ped.2013.3), run crossing_120_a_06. This directly overhead video shows mainly heads. Its existing trajectory run belongs to the crossing evaluation fold. The archive video is 8 fps and the trajectory loader uses 16 fps. No direct video-to-trajectory timestamp comparison was made for this run.
- MOT annotations give pedestrian box locations. The station check uses marked pedestrians, class 1, feet at the bottom centre of each box, and original 1920x1080 coordinates for the same field of view. Congestion requires at least nine people and mean speed at most 0.45 m/s over two steps. A count below nine contradicts the count requirement for that region. A count of nine or more alone cannot confirm congestion. No danger labels are supplied.

## How the accuracy test works

- Use all 134 staged recordings with at least 51 samples in the prepared real trajectory set. One overhead view per recording. These are controlled experiments. Position-derived maps skip YOLO and camera errors. The two street videos, the station clip and its crop do not enter these figures.
- Apply the frozen large 8 s real-data ConvLSTM for each of five held-out environment groups. Only the corridor group uses the exact bundle currently served on the website. The other groups use the corresponding Kaggle weights with the missing logistic input layer reconstructed in memory using the training partition and original random seed. No ConvLSTM weights changed. The pooled result evaluates the approach across environments. It cannot be claimed as deployment accuracy.
- Use every half-second issuance with 16 input steps and all three future times inside the same run. The time range is common to every horizon and omits the final 10 seconds as issue times. Targets are the project's seven movement definitions derived from recorded positions. They are not independent human risk ratings. Overlapping windows and regions are correlated, so the sample count is not a count of independent events.
- Local test uses each 3 by 3 block with at least five recent people and the behaviour absent at issuance. Compare its score with its state in that same block exactly 3, 5 or 10 seconds later. A positive target can be an event that began between those two times. The separate start test requires absence throughout the interval and a start exactly at the target. An adjacent block can count the same physical event. These are local starts, not unique incidents.
- Raw scores use a common exploratory threshold of 0.30. AUC measures ranking, with 0.5 indicating chance. AP is average precision. Accuracy includes true negatives. Precision is the fraction of raised signals that match a positive target. Recall is the fraction of positive targets detected. F1 balances the two. Missing metrics have a zero denominator.
- The per-behaviour smoothing experiment applies the warning gate separately in each block. Require 1 s at or above 0.30 to raise, 5 s below 0.24 to release. Missing local evidence resets the gate. The dashboard only smooths the aggregate risk, so this seven-output experiment does not describe website behaviour.
- The panel replay calls the actual frontend policy per run and horizon. It compares the old four-score maximum, the raw three-score maximum excluding standstill, and the same three scores after smoothing. The independent target is presence of congestion, opposing flow or density build-up in any region eligible at issue time. Both Warning and Dangerous count as an issued warning. This proxy cannot validate safety or distinguish Warning from Dangerous. Pending means no warning issued. Missing is excluded. Changes count transitions between confirmed levels including Warning to Dangerous, ignoring pending and resetting on missing. The regular subset keeps the live history including preceding provisional samples. False segments are consecutive warnings with a negative target, not dispatched alerts.
- The synthetic stress test uses the exact deployed bundle on three runs spaced across each generator family in the reserved synthetic partition. It is reported separately. The overhead simulations do not establish performance on real crowds.
- See US22_audit.csv for the original Kaggle comparison at every second. Differences over 0.005 are marked outside the project's existing recovery tolerance. Treat pooled results as exploratory. The original recovery trial stopped when gradients were disabled for the missing logistic layer. Its completed corridor cache was kept. The remaining folds ran with gradient calculation enabled only for that reconstruction.

## Reproduce in PowerShell from D:\ICBPS

Use a fresh evaluation workspace for a new run. The scripts expect the existing trajectory arrays, Kaggle archive, recovered corridor bundle and downloaded clips. They do not install dependencies. Output CSVs and demo JSONs refuse to overwrite earlier results. The inference script reuses completed per-place caches from tmp/phase1.

~~~powershell
$py = '.\icbps-backend-m1-m2\.venv\Scripts\python.exe'
$dir = 'backend-m8-convlstm/scripts'
& $py -B -u "$dir/phase1_infer.py"
& $py -B -u "$dir/phase1_score.py"
& $py -B -u "$dir/phase1_synthetic.py"
foreach ($clip in 'MOT17-03','MOT17-04','MOT20-02','MOT20-02-walkway') {
    & $py -B -u "$dir/phase1_demo.py" $clip
}
node backend-m8-convlstm/scripts/phase1_demo_results.mjs
& $py -B -u "$dir/phase1_station.py"
& $py -B -m pytest -q -p no:cacheprovider backend-m8-convlstm/tests/test_phase1.py
~~~

Inference prints fold counts and recovery differences. Scoring produces behaviour, panel, starts, runs and audit CSVs. The Node helper phase1_panel.mjs calls the TypeScript policy directly. The synthetic script records selected run names and a separate CSV. The demo runner uses the live detector, density, optical flow and forecast computation in memory, bypassing independent panic detection, post-processing, alerts and database writes. The second Node helper prints panel timelines. The station script checks future counts. The five unit tests include alignment, a gap, standstill, undefined rates and exact starts. An in-memory fault that used present labels in place of future labels was rejected.

After the CSVs are complete, run & $py -B "$dir/phase1_report.py" to generate US22_results.md. The script expects a new output path. The audit CSV compares 114 CPU metrics against the original Kaggle archive.
