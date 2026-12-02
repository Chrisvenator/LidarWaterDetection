# T5. External label-free baselines, scored once

| method | Pielach F1 | Inn A | Inn B | Inn C | Inn D | Inn E |
|---|---|---|---|---|---|---|
| B1a WSM, tol 0.00 m | 0.667 [0.596, 0.703] | not run | not run | not run | not run | not run |
| B1b WSM, tol 0.30 m | 0.909 [0.854, 0.947] | not run | not run | not run | not run | not run |
| B2a GMM labels | 0.454 [0.318, 0.539] | 0.942 [0.930, 0.953] | 0.932 [0.899, 0.960] | 0.976 [0.927, 0.997] | 1.000 [1.000, 1.000] | 1 of 36 |
| B2b GMM labels + our XGBoost head | 0.443 [0.306, 0.528] | 0.939 [0.927, 0.950] | 0.917 [0.882, 0.949] | 0.959 [0.920, 0.979] | 1.000 [1.000, 1.000] | 1 of 36 |
| B3a k-means waveform | 0.484 [0.366, 0.568] | 0.450 [0.429, 0.474] | 0.486 [0.469, 0.505] | 0.514 [0.391, 0.605] | 0.200 [0.181, 0.214] | 26 of 36 |
| B3b k-means + DBSCAN | 0.484 [0.366, 0.568] | 0.451 [0.427, 0.475] | 0.504 [0.477, 0.530] | 0.504 [0.367, 0.599] | 0.037 [0.012, 0.068] | 30 of 36 |
| our pipeline (recorded) | 0.911 [0.842, 0.953] | 0.986 [0.982, 0.989] | 0.971 [0.953, 0.986] | 0.920 [0.879, 0.946] | 1.000 [1.000, 1.000] | 3 of 36 |

- Protocol: context/baseline_protocol.md, frozen before any score; results in paper_context.md section 17. Pielach: F1 on the Mandlburger matches. Inn: strict balanced accuracy (A, B) or recall (C, D, E), seed 42, no-look labels.
- B1 is the reference dataset's own published water surface model; it exists only on Pielach. B2 and B3 are label-free baselines in the spirit of C4 and C5, not reimplementations of them (related_work.md, Reimplementation fidelity): B2 is a joint GMM on elevation and reflectance, B3 clusters the max-normalised green waveform; C5 was published for an infrared channel.
- Inn E is 36 points in 3 blocks: a count, not a rate.
