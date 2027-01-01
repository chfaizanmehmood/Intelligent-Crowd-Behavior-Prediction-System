# Phase 1 · Forecast evaluation

134 staged recordings, 22,493 issue times, 3 horizons and 7 model outputs. The main test uses measured pedestrian trajectories. See [methods, videos and limitations](US22_methods.md) before interpreting the figures.

## Main finding

Smoothing reduced switching but kept the warning active during more negative samples. The 10-second panel almost always warned. A baseline that warns continuously was about as accurate. The display is experimental. Neither this test nor the downloaded demos validate a Dangerous classification.

| Lead | Always warn accuracy | Raw signal rate | Smoothed signal rate | Raw accuracy | Smoothed accuracy |
| --- | --- | --- | --- | --- | --- |
| 3 s | 75.9% | 97.3% | 98.0% | 77.7% | 75.6% |
| 5 s | 75.1% | 97.4% | 98.0% | 77.0% | 74.8% |
| 10 s | 71.6% | 95.9% | 97.5% | 74.6% | 71.7% |

## Local forecasting across five held-out groups

Only areas where the behaviour is absent at issue time and at least five people are observed qualify. Positive means present at the exact target time. A dash indicates an undefined metric. Fewer than three positive runs provide insufficient evidence. Where there are zero positives, accuracy only reflects negatives and cannot measure detection. Gated F1 is a separate local experiment using the dashboard timing rule.

| Behaviour | +s | Runs with positives | Positive / eligible | AUC | Always absent accuracy | Raw accuracy | Precision | Recall | Raw F1 | Gated F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| congestion | 3 | 109 | 26822 / 364785 | 0.710 | 92.6% | 54.2% | 11.2% | 75.2% | 19.4% | 18.2% |
| congestion | 5 | 106 | 33276 / 364785 | 0.704 | 90.9% | 53.5% | 13.3% | 74.2% | 22.5% | 21.5% |
| congestion | 10 | 91 | 44284 / 364785 | 0.698 | 87.9% | 53.5% | 17.1% | 73.7% | 27.8% | 26.8% |
| opposing flow | 3 | 74 | 37502 / 620863 | 0.823 | 94.0% | 89.3% | 27.1% | 45.1% | 33.8% | 34.0% |
| opposing flow | 5 | 71 | 42468 / 620863 | 0.814 | 93.2% | 88.4% | 28.1% | 44.9% | 34.6% | 35.6% |
| opposing flow | 10 | 65 | 47290 / 620863 | 0.802 | 92.4% | 87.5% | 29.1% | 44.3% | 35.1% | 36.6% |
| standstill | 3 | 102 | 35129 / 620972 | 0.837 | 94.3% | 91.2% | 21.0% | 20.1% | 20.5% | 24.7% |
| standstill | 5 | 100 | 39754 / 620972 | 0.830 | 93.6% | 90.5% | 22.7% | 20.2% | 21.4% | 25.9% |
| standstill | 10 | 99 | 45110 / 620972 | 0.817 | 92.7% | 89.8% | 23.7% | 18.3% | 20.7% | 26.3% |
| density build-up | 3 | 63 | 5323 / 772748 | 0.900 | 99.3% | 99.3% | 33.8% | 6.2% | 10.5% | 6.8% |
| density build-up | 5 | 61 | 4802 / 772748 | 0.903 | 99.4% | 99.3% | 23.8% | 4.4% | 7.4% | 5.5% |
| density build-up | 10 | 51 | 3918 / 772748 | 0.857 | 99.5% | 99.5% | 0.0% | 0.0% | 0.0% | 0.0% |
| stop and go | 3 | 2 | 15 / 785966 | 0.864 | 100.0% | 100.0% | — | 0.0% | 0.0% | 0.0% |
| stop and go | 5 | 2 | 17 / 785966 | 0.625 | 100.0% | 100.0% | — | 0.0% | 0.0% | 0.0% |
| stop and go | 10 | 2 | 21 / 785966 | 0.107 | 100.0% | 100.0% | — | 0.0% | 0.0% | 0.0% |
| sudden acceleration | 3 | 7 | 57 / 785925 | 0.375 | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| sudden acceleration | 5 | 10 | 74 / 785925 | 0.328 | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| sudden acceleration | 10 | 11 | 88 / 785925 | 0.193 | 100.0% | 100.0% | — | 0.0% | 0.0% | 0.0% |
| panic-like running | 3 | 0 | 0 / 785975 | — | 100.0% | 100.0% | — | — | — | — |
| panic-like running | 5 | 0 | 0 / 785975 | — | 100.0% | 100.0% | — | — | — | — |
| panic-like running | 10 | 0 | 0 / 785975 | — | 100.0% | 100.0% | — | — | — | — |

## Dashboard comparison · All available forecasts

Warning or Dangerous counts as a signal. The proxy target is future congestion, opposing flow or density build-up anywhere in an eligible block. This measures a behaviour signal, not verified danger. Pending counts as no signal. Flips count changes between confirmed display levels.

| +s | Mode | Scored | Pending | Flips | False positives | Missed | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | old_with_still | 22479 | 0 | 436 | 4907 | 98 | 77.7% | 77.6% | 99.4% | 87.1% |
| 3 | raw | 22479 | 0 | 436 | 4907 | 98 | 77.7% | 77.6% | 99.4% | 87.1% |
| 3 | stable | 22479 | 269 | 29 | 5227 | 264 | 75.6% | 76.3% | 98.5% | 85.9% |
| 5 | old_with_still | 22479 | 0 | 433 | 5095 | 78 | 77.0% | 76.7% | 99.5% | 86.7% |
| 5 | raw | 22479 | 0 | 433 | 5095 | 78 | 77.0% | 76.7% | 99.5% | 86.7% |
| 5 | stable | 22479 | 267 | 36 | 5398 | 258 | 74.8% | 75.5% | 98.5% | 85.5% |
| 10 | old_with_still | 22479 | 0 | 511 | 5586 | 127 | 74.6% | 74.1% | 99.2% | 84.8% |
| 10 | raw | 22479 | 0 | 516 | 5586 | 127 | 74.6% | 74.1% | 99.2% | 84.8% |
| 10 | stable | 22479 | 268 | 62 | 6092 | 273 | 71.7% | 72.2% | 98.3% | 83.3% |

## Dashboard comparison · Standard coverage only

Warning or Dangerous counts as a signal. The proxy target is future congestion, opposing flow or density build-up anywhere in an eligible block. This measures a behaviour signal, not verified danger. Pending counts as no signal. Flips count changes between confirmed display levels.

| +s | Mode | Scored | Pending | Flips | False positives | Missed | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | old_with_still | 21065 | 0 | 356 | 3624 | 96 | 82.3% | 82.4% | 99.4% | 90.1% |
| 3 | raw | 21065 | 0 | 356 | 3624 | 96 | 82.3% | 82.4% | 99.4% | 90.1% |
| 3 | stable | 21065 | 254 | 27 | 3955 | 260 | 80.0% | 80.9% | 98.5% | 88.8% |
| 5 | old_with_still | 21065 | 0 | 357 | 3815 | 75 | 81.5% | 81.5% | 99.6% | 89.6% |
| 5 | raw | 21065 | 0 | 357 | 3815 | 75 | 81.5% | 81.5% | 99.6% | 89.6% |
| 5 | stable | 21065 | 252 | 32 | 4129 | 253 | 79.2% | 80.1% | 98.5% | 88.3% |
| 10 | old_with_still | 21065 | 0 | 440 | 4305 | 124 | 79.0% | 78.7% | 99.2% | 87.8% |
| 10 | raw | 21065 | 0 | 445 | 4305 | 124 | 79.0% | 78.7% | 99.2% | 87.8% |
| 10 | stable | 21065 | 253 | 61 | 4824 | 268 | 75.8% | 76.6% | 98.3% | 86.1% |

## Dashboard comparison · Deployed checkpoint on its held-out corridor group

Warning or Dangerous counts as a signal. The proxy target is future congestion, opposing flow or density build-up anywhere in an eligible block. This measures a behaviour signal, not verified danger. Pending counts as no signal. Flips count changes between confirmed display levels.

| +s | Mode | Scored | Pending | Flips | False positives | Missed | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | old_with_still | 4161 | 0 | 63 | 64 | 2 | 98.4% | 98.5% | 100.0% | 99.2% |
| 3 | raw | 4161 | 0 | 63 | 64 | 2 | 98.4% | 98.5% | 100.0% | 99.2% |
| 3 | stable | 4161 | 30 | 0 | 79 | 28 | 97.4% | 98.1% | 99.3% | 98.7% |
| 5 | old_with_still | 4161 | 0 | 66 | 90 | 2 | 97.8% | 97.8% | 100.0% | 98.9% |
| 5 | raw | 4161 | 0 | 66 | 90 | 2 | 97.8% | 97.8% | 100.0% | 98.9% |
| 5 | stable | 4161 | 30 | 0 | 106 | 29 | 96.8% | 97.4% | 99.3% | 98.4% |
| 10 | old_with_still | 4161 | 0 | 86 | 228 | 2 | 94.5% | 94.5% | 99.9% | 97.1% |
| 10 | raw | 4161 | 0 | 86 | 228 | 2 | 94.5% | 94.5% | 99.9% | 97.1% |
| 10 | stable | 4161 | 30 | 0 | 239 | 28 | 93.6% | 94.2% | 99.3% | 96.7% |

## Local starts at the exact lead time

A start must be absent from issuance through the sample immediately before target. Count only hits at that lead, including held signals. Sparse starts are listed but excluded from the hit rate. Multiple blocks can describe a single event.

| Behaviour | +s | Starts | Eligible | Raw hits | Gated hits | Raw hit rate | Gated hit rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| congestion | 3 | 4301 | 4267 | 2872 | 3248 | 67.3% | 76.1% |
| congestion | 5 | 3292 | 3237 | 2111 | 2404 | 65.2% | 74.3% |
| congestion | 10 | 2137 | 2052 | 1333 | 1454 | 65.0% | 70.9% |
| opposing flow | 3 | 6901 | 5841 | 2243 | 3052 | 38.4% | 52.3% |
| opposing flow | 5 | 4809 | 4021 | 1434 | 1989 | 35.7% | 49.5% |
| opposing flow | 10 | 2603 | 2170 | 652 | 954 | 30.0% | 44.0% |
| standstill | 3 | 7283 | 5329 | 892 | 1418 | 16.7% | 26.6% |
| standstill | 5 | 5071 | 3656 | 593 | 883 | 16.2% | 24.2% |
| standstill | 10 | 3181 | 2086 | 234 | 381 | 11.2% | 18.3% |
| density build-up | 3 | 1778 | 1226 | 42 | 42 | 3.4% | 3.4% |
| density build-up | 5 | 1586 | 1209 | 21 | 24 | 1.7% | 2.0% |
| density build-up | 10 | 1213 | 960 | 0 | 0 | 0.0% | 0.0% |
| stop and go | 3 | 3 | 3 | 0 | 0 | 0.0% | 0.0% |
| stop and go | 5 | 3 | 2 | 0 | 0 | 0.0% | 0.0% |
| stop and go | 10 | 3 | 3 | 0 | 0 | 0.0% | 0.0% |
| sudden acceleration | 3 | 49 | 25 | 0 | 0 | 0.0% | 0.0% |
| sudden acceleration | 5 | 50 | 34 | 0 | 0 | 0.0% | 0.0% |
| sudden acceleration | 10 | 43 | 34 | 0 | 0 | 0.0% | 0.0% |
| panic-like running | 3 | 0 | 0 | 0 | 0 | — | — |
| panic-like running | 5 | 0 | 0 | 0 | 0 | — | — |
| panic-like running | 10 | 0 | 0 | 0 | 0 | — | — |

## Deployed model alone · corridor

| Behaviour | +s | Runs with positives | Positive / eligible | AUC | Always absent accuracy | Raw accuracy | Precision | Recall | Raw F1 | Gated F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| congestion | 3 | 12 | 8541 / 85965 | 0.810 | 90.1% | 78.7% | 25.7% | 60.3% | 36.0% | 32.1% |
| congestion | 5 | 12 | 11357 / 85965 | 0.802 | 86.8% | 77.8% | 31.4% | 57.0% | 40.5% | 38.4% |
| congestion | 10 | 12 | 16281 / 85965 | 0.802 | 81.1% | 77.0% | 42.2% | 57.5% | 48.6% | 47.6% |
| opposing flow | 3 | 15 | 16062 / 118022 | 0.733 | 86.4% | 85.1% | 40.7% | 20.3% | 27.1% | 34.8% |
| opposing flow | 5 | 15 | 18454 / 118022 | 0.726 | 84.4% | 83.5% | 43.8% | 19.3% | 26.8% | 36.3% |
| opposing flow | 10 | 15 | 20859 / 118022 | 0.721 | 82.3% | 81.8% | 46.0% | 17.5% | 25.4% | 36.1% |
| standstill | 3 | 10 | 2060 / 205821 | 0.948 | 99.0% | 91.1% | 8.8% | 84.6% | 15.9% | 12.3% |
| standstill | 5 | 10 | 2507 / 205821 | 0.943 | 98.8% | 90.6% | 10.0% | 84.7% | 17.9% | 14.2% |
| standstill | 10 | 10 | 3205 / 205821 | 0.946 | 98.4% | 90.1% | 12.1% | 85.6% | 21.2% | 16.8% |
| density build-up | 3 | 15 | 2018 / 206747 | 0.882 | 99.0% | 98.9% | 26.8% | 6.1% | 10.0% | 5.7% |
| density build-up | 5 | 14 | 1865 / 206747 | 0.886 | 99.1% | 99.0% | 16.0% | 2.7% | 4.6% | 3.1% |
| density build-up | 10 | 15 | 1802 / 206747 | 0.801 | 99.1% | 99.1% | 0.0% | 0.0% | 0.0% | 0.0% |
| stop and go | 3 | 0 | 0 / 211438 | — | 100.0% | 100.0% | — | — | — | — |
| stop and go | 5 | 0 | 0 / 211438 | — | 100.0% | 100.0% | — | — | — | — |
| stop and go | 10 | 0 | 0 / 211438 | — | 100.0% | 100.0% | — | — | — | — |
| sudden acceleration | 3 | 1 | 2 / 211438 | 0.691 | 100.0% | 100.0% | — | 0.0% | 0.0% | 0.0% |
| sudden acceleration | 5 | 2 | 4 / 211438 | 0.777 | 100.0% | 100.0% | — | 0.0% | 0.0% | 0.0% |
| sudden acceleration | 10 | 2 | 4 / 211438 | 0.442 | 100.0% | 100.0% | — | 0.0% | 0.0% | 0.0% |
| panic-like running | 3 | 0 | 0 / 211438 | — | 100.0% | 100.0% | — | — | — | — |
| panic-like running | 5 | 0 | 0 / 211438 | — | 100.0% | 100.0% | — | — | — | — |
| panic-like running | 10 | 0 | 0 / 211438 | — | 100.0% | 100.0% | — | — | — | — |

## Kaggle replay audit

All folds use frozen weights. Only the corridor fold uses the deployed bundle. Other logistic inputs were reconstructed from training data. Values over the prior 0.005 absolute tolerance require review. Do not substitute these bundles into production.

- corridor · 0 of 24 outside tolerance, maximum gap 0.00481
- crossing · 2 of 30 outside tolerance, maximum gap 0.00678
- drills · 0 of 24 outside tolerance, maximum gap 0.00206
- entrance · 1 of 18 outside tolerance, maximum gap 0.00618
- oval · 0 of 18 outside tolerance, maximum gap 0.00097

## Synthetic stress test only

Reserved generated scenarios evaluated separately with the deployed checkpoint. Do not combine with real recordings.

| Behaviour | +s | Runs with positives | Positive / eligible | AUC | Always absent accuracy | Raw accuracy | Precision | Recall | Raw F1 | Gated F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| congestion | 3 | 26 | 6313 / 126422 | 0.845 | 95.0% | 91.0% | 27.6% | 48.7% | 35.2% | 36.0% |
| opposing flow | 3 | 17 | 3395 / 167583 | 0.912 | 98.0% | 96.5% | 23.0% | 30.4% | 26.2% | 26.0% |
| standstill | 3 | 27 | 7885 / 140181 | 0.892 | 94.4% | 94.3% | 48.8% | 22.0% | 30.4% | 48.2% |
| density build-up | 3 | 32 | 6730 / 163863 | 0.699 | 95.9% | 95.9% | 41.8% | 1.3% | 2.6% | 0.9% |
| stop and go | 3 | 14 | 718 / 178044 | 0.547 | 99.6% | 99.6% | — | 0.0% | 0.0% | 0.0% |
| sudden acceleration | 3 | 14 | 956 / 177941 | 0.657 | 99.5% | 99.3% | 0.0% | 0.0% | 0.0% | 0.0% |
| panic-like running | 3 | 3 | 72 / 178827 | 0.710 | 100.0% | 100.0% | — | 0.0% | 0.0% | 0.0% |
| congestion | 5 | 26 | 8236 / 126422 | 0.885 | 93.5% | 90.0% | 34.1% | 56.7% | 42.6% | 39.5% |
| opposing flow | 5 | 15 | 3736 / 167583 | 0.894 | 97.8% | 96.2% | 22.5% | 28.7% | 25.2% | 26.7% |
| standstill | 5 | 28 | 9063 / 140181 | 0.931 | 93.5% | 94.1% | 59.0% | 26.3% | 36.4% | 45.2% |
| density build-up | 5 | 32 | 6866 / 163863 | 0.698 | 95.8% | 95.8% | 5.4% | 0.0% | 0.1% | 0.4% |
| stop and go | 5 | 14 | 700 / 178044 | 0.502 | 99.6% | 99.6% | — | 0.0% | 0.0% | 0.0% |
| sudden acceleration | 5 | 14 | 1177 / 177941 | 0.426 | 99.3% | 99.3% | 0.0% | 0.0% | 0.0% | 0.0% |
| panic-like running | 5 | 5 | 124 / 178827 | 0.439 | 99.9% | 99.9% | — | 0.0% | 0.0% | 0.0% |
| congestion | 10 | 26 | 11270 / 126422 | 0.846 | 91.1% | 85.7% | 32.7% | 57.2% | 41.6% | 38.1% |
| opposing flow | 10 | 17 | 4024 / 167583 | 0.847 | 97.6% | 95.9% | 21.3% | 26.1% | 23.5% | 25.8% |
| standstill | 10 | 27 | 12352 / 140181 | 0.907 | 91.2% | 92.0% | 61.4% | 24.0% | 34.5% | 44.4% |
| density build-up | 10 | 32 | 6124 / 163863 | 0.611 | 96.3% | 96.3% | — | 0.0% | 0.0% | 0.0% |
| stop and go | 10 | 12 | 777 / 178044 | 0.384 | 99.6% | 99.6% | — | 0.0% | 0.0% | 0.0% |
| sudden acceleration | 10 | 17 | 1013 / 177941 | 0.567 | 99.4% | 99.4% | — | 0.0% | 0.0% | 0.0% |
| panic-like running | 10 | 7 | 259 / 178827 | 0.294 | 99.9% | 99.9% | — | 0.0% | 0.0% | 0.0% |

