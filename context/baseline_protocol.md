# External baseline protocol — frozen before any score

Written 2026-12-02, before any baseline was run or scored. Nothing in this
file may be changed after the first scoring run; see §7.

## 1. Why

Every comparison in `context/paper_context.md` §13–15 is against a rule this
repo wrote itself (`z < level + 0.05 m`, a reflectance cut, our own
bootstrap). `context/related_work.md` ("Positioning") names the resulting
reviewer objection: published label-free methods exist, and the paper does
not run any of them. This protocol fixes which external baselines are run,
how they are implemented, and how they are scored, **before** any number is
seen.

## 2. Evaluation sets — unchanged, and both already used once

- **Pielach:** the 26,645 reference matches in
  `validation_results/tables/per_point_matches.csv` (`ref_water` is truth).
  This is Pielach's only independent reference.
- **Inn:** the no-look label set and strata A–E exactly as defined in
  `context/inn_testset_protocol.md` §4.

Our own pipeline's numbers on both sets are **already recorded** (§11, §15)
and are not recomputed, re-fitted or re-tuned here. The baselines are scored
once, on the same points, and compared against those recorded values. No
pipeline code, config or default changes in this work.

## 3. Baselines

All are label-free. Each takes only what its published description takes,
plus the site quantities our own method is also given by
`derive_site_config` (water level, reflectance percentile). Nothing is
hand-tuned per site.

### B1 — the data provider's own published water surface (Pielach only)

Closest prior art and the fairest possible elevation baseline: the
reference dataset's own water surface model, published by the authors of the
reference classification.

- Raster: `data/Pielach/mandlburger_pielach_2024/Pielach_20241024_WSM.tif`
  (record `taz19-r6618`, DOI `10.48436/taz19-r6618`, CC-BY 4.0; EPSG:25833,
  0.5 m cells). Measured 2026-12-02 before this protocol was written: 86.1%
  of the 26,645 matched points fall on a valid cell; the water surface over
  our reach is 259.82–260.10 m.
- Rule: a point is **water** if `z <= WSM(x, y) + tol`, looked up by nearest
  cell centre.
- Points with no valid WSM cell are **land**. The raster exists only where
  the provider detected water, so this is the rule's own reading. No
  gap-filling.
- Two tolerances, both fixed here, both reported:
  - **B1a, `tol = 0.00 m`** — the rule as stated.
  - **B1b, `tol = 0.30 m`** — the same headroom our own geometry stage is
    given (`WATER_Z_MARGIN`, `SurfaceConfig`), so neither side gets the
    tighter rule. **B1b is the primary B1 variant** for the headline table,
    chosen for that symmetry and not from any score.
- Inn has no published water surface, so B1 does not exist there. Say so;
  do not substitute our own surface.

### B2 — GMM on elevation and reflectance (both sites)

The nearest prior *design*: automatic training-label selection from an
elevation/intensity histogram, then a supervised classifier (C4, Shaker et
al. 2019). Only a truncated abstract of C4 could be read
(`context/related_work.md`), so this is a reimplementation of the design it
describes, not of its exact feature set. State that limitation with every
B2 number.

- Features: per-point `z` and `reflectance_dB`, each standardised per site.
- `sklearn.mixture.GaussianMixture(n_components=2, covariance_type="full",
  random_state=42)`, fitted on all points of the site under test.
- **water = the component with the lower mean standardised `z`.** Fixed
  here; label-free.
- **B2a** = those component labels, used directly as the classification.
- **B2b** = an XGBoost classifier trained on the B2a labels, using the same
  scalar features and the same hyperparameters as our own head
  (`_train_xgb_head`: 600 trees, depth 5, lr 0.05, subsample 0.8,
  colsample 0.8, `scale_pos_weight` from the label balance, seed 42), then
  thresholded at 0.5. B2b is "their label generator, our model", so B2b
  against our pipeline isolates the contribution of the sheet bootstrap.

### B3 — k-means on waveform amplitude, with DBSCAN (both sites)

The published unsupervised waveform method (C5). It was written for an
infrared channel and is run here on green waveforms; that change must be
stated with every B3 number. C5 was read as an open-access abstract only.

- Features: the per-point max-normalised waveform grid (200 bins) already
  cached for each site (`waveform_grids_norm.npy`).
- `KMeans(n_clusters=2, n_init=10, random_state=42)` fitted on a random
  subsample of 50,000 points (seed 42), then applied to all points.
- **water = the cluster with the lower median `z`.** Fixed here; label-free.
- **B3a** = those cluster labels.
- **B3b** = B3a plus the published spatial step: `DBSCAN(eps=1.0,
  min_samples=10)` on `x, y` within each class; points DBSCAN marks as
  noise are flipped to the other class. Only the abstract of C5 was
  available, so B3b is our reading of that step, not a reproduction.

### Not run, with reasons

B4 (elevation intervals from a RANSAC water plane) reduces to the elevation
rule we already report. B5 (3DMASC) and B6 (Gaussian-decomposition tree
models) are supervised, so they are not label-free comparisons; if either is
added later it is an upper bound, and a separate protocol. B7 (PointCNN)
needs licensed software.

## 4. Scoring

Identical to the recorded runs, by calling the same functions, not new ones:

- Pielach: F1 and balanced accuracy as in §11 / `make_paper.py`, abstention
  counted as a miss. Baselines never abstain, so this can only favour them.
- Inn: strict balanced accuracy as in §15 (uncertain is wrong), strata A–E,
  water/land recall for C, D, E; E as a count out of 36 with no interval.
- 95% intervals: 2,000 resamples of 10 m blocks, as before.
- Paired differences **baseline − our pipeline (flags off)**, on the same
  points, with block-bootstrap intervals.

## 5. Outputs

- `src/diagnostics/evaluate_baselines.py`, committed before the first score.
- `runs/baselines/` for results; `paper/tables/T5_baselines.{md,csv}`.
- `make_paper.py` gains T5 and assertions on the recorded baseline numbers.

## 6. What would change the paper's claim

Stated in advance:

- If any label-free baseline **matches or beats our pipeline on Inn strata
  C and D** (land below the water level, gravel spit), the claim that the
  sheet bootstrap is what makes those cases work is **not supported**, and
  the contribution must be restated.
- If **B2b** (their labels, our model) is within the interval of our full
  pipeline on both sites, the bootstrap is the contribution and the rest of
  the pipeline is not shown to add anything. That is a publishable finding
  and must be reported as such, not buried.
- If **B1b beats our pipeline on Pielach**, the paper cannot claim to match
  the best available elevation baseline there, only its own.

## 7. Freeze rule

1. This file and `evaluate_baselines.py` are committed before any baseline
   is scored.
2. One scoring run. Every run is logged to `runs/baselines/score_run.log`.
3. No variant, tolerance, feature or assignment rule is added or changed
   after a score is seen. A genuine implementation bug may be fixed only if
   the fix is justified without reference to any score, and both the bug and
   the re-run are recorded in `paper_context.md`.
4. Baseline results go into the paper whichever way they fall.
