# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment

- **Python**: 3.12.3 (CPython) via `.venv/` (virtualenv with system site-packages)
- **Activate**: `source .venv/bin/activate`
- **Install packages**: `pip install <package>` (or `pip install --break-system-packages <package>` if needed outside venv)

The `.venv/` and `data/` directories are gitignored and not in version control.

## Project Goal

Build a **water vs. land classifier** from **full-waveform bathymetric LiDAR point cloud data** with **no labeled training data**. The approach:

1. Build a **rule-based auto-labeler** from domain knowledge
2. Use auto-labels to bootstrap a supervised ML model

## Folder Structure

```
LidarWaterDetection/
├── src/
│   ├── labeling/          # Auto-labeling pipeline (waveform-based + surface model)
│   │   ├── auto_labeler.py         ← ACTIVE: waveform-only labeler (v6), outputs labels_current.csv
│   │   ├── water_surface_model.py  ← ACTIVE: tight footprint + local adaptive surface (v8/v10)
│   │   └── river_boundary.py       ← ACTIVE: probability-field contour extraction (v10 + final boundary)
│   ├── features/          # Feature engineering
│   │   ├── feature_extractor.py    (original 35-col extractor)
│   │   ├── add_features.py         (adds 7 generalizable features → features_current.csv)
│   │   └── canopy_features.py      ← ACTIVE: echo/DTM/structure features for canopy model
│   ├── training/          # Model training scripts
│   │   ├── baseline_model.py       (XGBoost baseline helper)
│   │   ├── deep_model.py           (WaveformNet definition)
│   │   ├── train_deep.py           (deep model training)
│   │   ├── preprocess_wcn.py       ← ACTIVE: one-time prep for WCN v9 (waveform_grids_norm.npy, features_v9.csv)
│   │   ├── train_wcn_v9.py         ← ACTIVE: WCN v9 three-phase training → models/wcn_v9/
│   │   └── train_canopy.py         ← ACTIVE: canopy XGBoost (z-band bootstrap) → models/canopy_v1/
│   ├── evaluation/        # Metrics, comparison, export
│   │   ├── evaluate.py
│   │   ├── compare_models.py
│   │   └── export_predictions.py
│   ├── diagnostics/       # Exploratory / diagnostic scripts (no training)
│   │   └── diagnostic_transition_zone.py  (z-band waveform + separability analysis)
│   └── inference/
│       ├── inference_pipeline.py   (two-stage cascade inference on full 234k points)
│       └── merge_canopy.py         ← ACTIVE: merges canopy preds into v10 → labeled_pointcloud_final.csv
│
├── models/                # Trained model artifacts
│   ├── current/           (v8 surface-model outputs: v8_xgb.json, v8_deep.pt, v8_deep_stats.json, v8_metrics.json)
│   ├── wcn_v9/            ← CURRENT: wcn_pretrained.pt, wcn_finetuned.pt, wcn_refined.pt, wcn_xgb.json, wcn_stats.json
│   ├── v10/               (v10 geometry-only outputs: plots + metrics from --geometry-only run)
│   ├── canopy_v1/         ← CURRENT: canopy_xgb.json, metrics.json, diagnostic plots
│   ├── final/             ← FINAL: canopy-aware river boundary (boundary.geojson + plots)
│   ├── labeling/          (auto_labeler outputs: v6_xgb.json, v6_deep.pt, diagnostic plots)
│   └── diagnostics/       (exploratory plots: reflectance histograms, waveform clusters, etc.)
│
├── data_processed/        # Computed features, labels, waveform grids (not raw data)
│   ├── features_current.csv    (42-col feature matrix)
│   ├── features_v9.csv         ← CURRENT: 11 generalizable features + x, y, z (WCN v9 input)
│   ├── canopy_features.csv     ← CURRENT: echo/DTM/structure features (canopy model input, cached)
│   ├── labels_current.csv      (current auto-labels from auto_labeler.py)
│   ├── waveform_grids.npy      (234024 × 200 dense amplitude grids, raw)
│   └── waveform_grids_norm.npy ← CURRENT: per-sample max-normalised grids (WCN v9 input)
│
├── pointclouds/           # Final classified point clouds (open in CloudCompare)
│   ├── labeled_pointcloud_waveform_only.csv  (intermediate: auto_labeler output)
│   ├── labeled_pointcloud_current.csv        (v8 surface model output)
│   ├── labeled_pointcloud_wcn.csv            ← CURRENT: WCN v9 predictions
│   ├── labeled_pointcloud_v10.csv            ← CURRENT: v10 geometry-only output (0=land,1=water,2=uncertain,3=recon-water)
│   ├── labeled_pointcloud_canopy.csv         ← CURRENT: canopy predictions (canopy_proba, canopy_pred)
│   └── labeled_pointcloud_final.csv          ← FINAL: v10 + canopy merged (0=land,1=water,2=uncertain,3=water-under-canopy,4=canopy)
│
├── context/               # Domain knowledge, architecture spec, project notes
│   ├── architecture_recommendation.md
│   ├── knowledge_base.md
│   ├── project_spec.md
│   └── file_inventory.md
│
├── runs/                  # Per-dataset outputs (gitignored) — one tree per survey
│   └── <dataset>/{cache,models,pointclouds,plots}/ + site_profile.json, metrics.json
│
└── data/                  # RAW data (gitignored), one folder per survey
    ├── Pielach/           ← the study area this pipeline is built on
    │   ├── point_cloud_df.txt  (~19MB, 234k rows: x, y, z, reflectance_dB)
    │   └── waveform_df.txt     (~92MB, Time [SI] + Amplitude [ADC] as list strings)
    └── Inn_DeepLearning/  ← second survey; same format, very different site
        ├── point_cloud_df_inn.txt  (~19MB, 230k rows)
        └── waveform_df_inn.txt     (~795MB, full-range-gate records)
```

## Active Pipeline (run in order)

All paths are resolved relative to the repo root via `ROOT = Path(__file__).resolve().parent.parent.parent`.

```bash
source .venv/bin/activate

# Stage 1 — initial waveform-only labels (v6)
python src/labeling/auto_labeler.py
    # → data_processed/labels_current.csv
    # → pointclouds/labeled_pointcloud_waveform_only.csv
    # → models/labeling/

# Stage 2 — surface-model refinement (v8): geometry phases + V8Net/XGBoost retrain
python src/labeling/water_surface_model.py
    # → pointclouds/labeled_pointcloud_current.csv
    # → models/current/

# Stage 3 — WCN v9 training (one-time preprocessing first)
python src/training/preprocess_wcn.py
    # → data_processed/waveform_grids_norm.npy
    # → data_processed/features_v9.csv
python src/training/train_wcn_v9.py
    # → models/wcn_v9/{wcn_pretrained,wcn_finetuned,wcn_refined}.pt
    # → models/wcn_v9/wcn_xgb.json, wcn_stats.json
    # → pointclouds/labeled_pointcloud_wcn.csv

# Stage 4 — v10: geometry phases driven by WCN v9 probas (no retraining)
python src/labeling/water_surface_model.py \
    --geometry-only \
    --label-src pointclouds/labeled_pointcloud_wcn.csv \
    --out pointclouds/labeled_pointcloud_v10.csv \
    --plot-dir models/v10/
    # → pointclouds/labeled_pointcloud_v10.csv
    # → models/v10/

# Stage 5 — canopy model (needs v10: water surface = ground reference over the river)
python src/features/canopy_features.py
    # → data_processed/canopy_features.csv  (cached — use --force to rebuild)
python src/training/train_canopy.py
    # → models/canopy_v1/
    # → pointclouds/labeled_pointcloud_canopy.csv

# Stage 6 — final merge: canopy refines v10 land/uncertain classes
python src/inference/merge_canopy.py
    # → pointclouds/labeled_pointcloud_final.csv

# Stage 7 — canopy-aware river boundary (vector product)
python src/labeling/river_boundary.py \
    --input pointclouds/labeled_pointcloud_final.csv \
    --out-dir models/final
    # → models/final/boundary.geojson (+ heatmap/scatter plots)
    # canopy points excluded as evidence; water/recon-water=1.0, land=0.0,
    # uncertain=deep_proba; canopy gaps bridged by nearest-neighbour fill
```

## Running on a Different Survey

The scripts under `src/labeling/`, `src/features/`, `src/training/` are
Pielach-only by construction (hardcoded paths, absolute z constants). Use the
`lidarwater` library for any other dataset:

```bash
python scripts/run_dataset.py data/Inn_DeepLearning --profile-only   # inspect
python scripts/run_dataset.py data/Inn_DeepLearning --fit            # train + classify
```

`derive_site_config(cloud)` (`src/lidarwater/site.py`) measures the four
things the Pielach defaults actually depend on and rebases them: water level
(densest 0.1 m z-bin) shifts every absolute z threshold; a reflectance
percentile shifts the dB gates; waveform energy distribution picks
`FeatureConfig.grid_origin`; height above a per-cell ground surface decides
whether the site has canopy at all. Architecture, hyperparameters and
dimensionless ratios are untouched. `pytest -m golden` still passes because it
runs `PipelineConfig()`, not the derived config. On the Pielach cloud the
derivation is **not** a no-op (measured 2026-11-12): thresholds move by only
2 mm / 0.001 dB, but it also selects the elevation-free bootstrap, appends
`reflectance_dB` and sets `fallback_tol_m` 0.3 -> 1.0. Since 2026-11-14 the
bootstrap it selects is `method="sheet"`, and a from-scratch Pielach fit with
it scores F1 0.903 [0.82, 0.95] / 0.906 [0.83, 0.95] (seeds 42 / 43) on the
Mandlburger matches against 0.862 / 0.880 with `PipelineConfig()` — scored
once, after the design was frozen in commit 8c06eb3
(`context/paper_context.md` §14). With the older `method="surface"` the same
fit failed (F1 0.415 [0.28, 0.59], §13). The elevation rule `z < level +
0.05 m` still scores 0.928 [0.87, 0.97] there; the derived pipeline is not
shown to beat it (-0.025 [-0.074, 0.008]). The canopy stage still
bootstraps from z-bands under either config unless
`CanopyConfig(bootstrap="structure")` is set (§19; no water metric depends on it).

Outputs go to `runs/<dataset>/` (`Workspace`), never into the repo-level
`models/`, `pointclouds/`, `data_processed/` trees, which belong to Pielach.

**Five failure modes worth knowing** (all auto-detected):
- **Full-record waveforms.** Pielach's waveform rows hold only short sample
  blocks around each echo, so `times[0]` is the first return. Inn's rows
  hold a contiguous range-gate section — ~700 samples, first ~535
  pre-trigger noise. These match the VQ-840's two documented recording
  modes (detection-triggered blocks vs unconditional range-gate recording;
  `context/related_work.md` S3, M3, M6); which mode each survey used is
  inferred from the records. No public source documents an "SVB export
  format" — don't write one. Anchoring
  the 200-bin grid at `times[0]` captured 8.0% of Inn's waveform energy;
  `grid_origin="first_return"` raises it to 87% (re-measured 2026-11-16,
  `python src/diagnostics/verify_ledger.py`; an earlier "7.8%" was off).
- **Pulse length.** `energy_concentration` = share of energy in a fixed
  30-bin window sized to Pielach's ~60-bin pulse; the geometry stage gates
  surface candidates at `> 0.85`. Inn's returns occupy ~150 grid bins
  (Pielach: 41), so almost no point reaches 0.85 — the gate passed 48.6% of
  Pielach but 0.8% of Inn's un-gated probe records, leaving 79 RANSAC
  candidates and aborting the stage. The threshold is rebased by
  percentile (0.294 on Inn → 13,481 candidates). Both counts were taken
  with the shipped Pielach model run on Inn (site standardisation) and are
  62 / 13,819 with today's features; with the per-site fit they are 2,174 /
  19,253, so the stage would no longer abort (`verify_ledger.py`,
  2026-11-16). The *window* is not rebased, so the feature is weaker on
  very different pulse lengths. **Known mismatch:** the gate is derived on
  un-gated grids but applied to the noise-gated feature, so 0.294 passes
  57.0% of Inn, not the intended 48.6%.
- **Full-record noise pedestal.** ~80% of a full-range-gate record is
  digitiser noise above zero, so `n_gaps`/`n_clusters`/`active_bins_ratio`
  measure the recording format, and the WCN's occupancy-mask channel goes
  all-ones. `FeatureConfig.noise_gate` drops noise-floor samples: on Inn it
  moved `n_gaps` +4.86 sigma -> -0.81, `n_clusters` likewise,
  `energy_ratio_late` +3.02 -> +0.66. `WcnConfig.standardize="site"`
  recomputes the scalar z-scoring from the cloud under test (the shipped
  stats saturated the net to 97.6% water; site stats give 68.3%) — a
  mitigation only: head agreement stays ~40% either way (39.8% / 42.5%). Cross-site
  inference is a smoke test, not a result.
- **Reflectance excluded from the WCN.** WCN v9's 11 scalar features are all
  dimensionless by design — `reflectance_dB` is left out because its dB scale
  is a property of the scanner and survey, so it does not transfer between
  sites. On Inn it is a strong water/land signal, but not enough on its own: a
  single reflectance threshold at +0.25 dB gets 97.2% on the 65 picked
  points but only 70.5% [64.3, 78.4] on the hand-drawn regions (land recall
  41%), because the 65 contain almost no dark vegetated land (see "Inn
  evaluation labels" below). On geometric proxies reflectance alone scores
  AUC 0.973 against 0.924 for all 11 waveform features (0.983 combined), but
  those are proxies, not labels. A model fitted for one site is only ever used
  there, so `derive_site_config` appends `reflectance_dB` to
  `WcnConfig.scalar_features` (n_scalar 11 -> 12). `wcn.predict` reads the
  feature list from the checkpoint's own stats file, so the shipped 11-feature
  Pielach model still loads unchanged.
- **Land below the water surface — the root cause of everything above.**
  Every label in the pipeline descends from `create_labels(z, zones)`, which
  takes elevation and nothing else. The WCN never sees z as a *feature*, but
  z is its entire *teaching signal*, so it learns to reproduce an elevation
  rule from waveforms — and does, at F1 0.992. On Inn, 97.68% of the
  z-band-bootstrapped output was reproduced by the single rule `z < 380.44 m`
  (that run is no longer on disk, so treat the figure as unreproduced). Note
  that a z rule (`z < 380.77`) also scores 96.0% on the hand-drawn regions:
  they barely contain the land-below-water-level case, so they cannot show the
  pipeline beating elevation.
  Where elevation genuinely separates (Pielach) that is fine. Inn's bank
  rises then falls below water level, so it is wrong by construction, and the
  model is confidently wrong rather than randomly wrong.
  `BootstrapConfig(method="surface")` replaces it with an elevation-free
  bootstrap: rasterise, take each cell's top surface, keep cells whose top
  agrees with their neighbours' (a coherent sheet), and split those by the
  median reflectance of the *surface layer only*. Isolating the surface is
  what makes the reflectance histogram bimodal — over all points the deepest
  Otsu valley falls inside the water mode (-7.05 dB, 61.0% balanced accuracy
  on the 65 picked points); over surface layers it lands at -0.22 dB and
  97.2% (100% water, 94.4% land), within 0.5 dB of the 65-point optimum
  (re-measured 2026-11-16; earlier notes said -7.10 / -0.46 dB). It
  also holds on the hand-drawn regions (96.2% [94.8, 97.6]) where a bare
  reflectance cut collapses to 70.5%, so isolating the surface layer is doing
  real work.
  Stable across 2-4 m cells. The z-bands remain the default so
  `PipelineConfig()` and the golden test are untouched.
  **`"surface"` fails under trees; `derive_site_config` selects
  `method="sheet"` instead** (2026-11-14, `python
  src/diagnostics/diagnose_bootstrap.py`, `context/paper_context.md` §14).
  On Pielach 49.5% of cells have their top >= 3 m above the water level and
  only 26.6% have it at the level, and canopy is as dark as water (point
  reflectance p50 -23.1 dB against -24.6 dB), so the top-surface split marks
  crowns as water and labels 15% of the eye-checked water band water (F1
  0.290 on its own). `"sheet"` replaces each cell's top with the top of its
  highest *dense* 0.1 m z-bin (one holding >= `dense_layer_ratio` = 0.5 of the
  cell's fullest bin: crowns spread over metres, water and ground stack), and
  labels relative to that sheet rather than the whole column: at or below a
  dark coherent sheet is water, above it land; in other cells the sheet and
  what stands on it are land and returns beneath it stay unlabelled.
  Bootstrap alone: Pielach F1 0.755 [0.60, 0.85] (z-bands 0.634, surface
  0.290); Inn regions balanced accuracy 0.976 (surface 0.962). Inn full
  pipeline unchanged (F1 0.9943 / 0.9948 against 0.9943 / 0.9947). Known
  weak points: `dense_layer_ratio` has little headroom upward (0.7 gives
  0.936 on Inn, <= 0.4 lets canopy into Pielach's water), and ~3% of
  Pielach's bootstrap water labels sit > 0.3 m above the level (dark flat
  terrace cells) until geometry removes them. `CleanupConfig.surface_prior`
  still reads the top-surface labels.
  Note flatness alone is *not* enough: a gravel bar is a flat coherent sheet
  too (cell-wise flatness gives 100% water recall but ~40% on land), and
  per-point planarity is actively misleading here (water 0.61, land 0.73 —
  a k-NN ball around a water point catches riverbed returns beneath it).
- **Sites without vegetation.** The canopy stage probes how much of the cloud
  stands >3 m above the water-aware ground reference; below
  `CanopyConfig.min_canopy_frac` it returns all-zero probabilities without
  loading or training a model. Phase 3b (waterbed reconstruction) switches off
  the same way below `BedReconstructionConfig.min_canopy_frac` — with no crowns
  there is no water hidden under them, and on Inn it was inventing 17.9% of the
  cloud as a class the site does not contain (measured with the shipped
  Pielach model on Inn; 17.8% today. With the per-site fit, forcing it on
  relabels 0.8%).
  **Inn is above the canopy gate**: its probe reads 1.24% against
  `min_canopy_frac` 0.2%, so the canopy stage runs there and calls ~5.9% of
  the cloud canopy (shrubs, median 2.4 m above the reference). Do not
  describe the canopy stage as switched off on Inn (`context/paper_context.md` §19).

**Inn evaluation labels — read before quoting any Inn number.** Audited
2026-11-11 (`context/paper_context.md` §11, `src/diagnostics/audit_inn_labels.py`):
- *Hand-drawn regions* (`data/Inn_DeepLearning_labels/*.asc`): seven
  overlapping regions drawn in CloudCompare, **180,394 unique points** (136,502
  water, 43,892 land; 78.2% of the cloud). Earlier "192k" / "208k" counts were
  sums over overlapping files — withdrawn. These regions were the development
  set for all three optional flags below, so numbers on them are agreement
  with a development set, not a test result.
- *65 picked points* (`*.txt`): picked at random by the author (stated
  2026-11-12; earlier notes said "clicked by eye" — wrong). 46 of them lie
  inside the regions, so the two sets are not independent. Their spread is
  consistent with a random draw, but their land sample is not the cloud's
  land: 34 of 36 land points are brighter than 0 dB against 41% of the
  cloud's non-water points, so reflectance-based scores on them are inflated.
  n = 65 is small; treat them as a secondary check.
- Score with 10 m block-bootstrap intervals, each point counted once.
- *No-look regions* (`data/Inn_DeepLearning_Labels_nolook/*.asc`, drawn
  2026-11-16 without looking at pipeline output): 175,650 unique points
  (129,980 water, 45,670 land). **This is the Inn test set**; scored once
  under a pre-registered protocol (`context/inn_testset_protocol.md`,
  `python src/diagnostics/evaluate_inn_testset.py`, `context/paper_context.md`
  §15). Limits to state with every number: 94% of the points lie in the area
  of the old regions (new labels, old ground); the ~39k points nobody could
  label, mostly the shoreline strip, are excluded, so the hardest margin is
  missing. `Wasser4.asc` was added after the protocol's file table and is
  supplementary only.

**Inn test result (2026-11-16): 98.6% balanced accuracy [98.2, 98.9]**, base
configuration, sheet bootstrap, seed 42 (seed 43: 98.5%), with uncertain
counted as wrong for both classes. Under the older scoring (abstention on a
land point counts as right) the same output is 99.5%. Elevation rule
`z < level + 0.05 m`: 95.2% [91.4, 97.9]; paired difference +0.034
[0.007, 0.070]. On the 10,826 points outside every old label: 97.1% against
94.7%, difference +0.024 [-0.032, 0.102] — not separable. Where elevation is
wrong by construction the pipeline wins: land 1.6 m below the level, recall
0.92 against 0; gravel spit at the level, 1.00 against 0.04 (pre-registered
criterion met, both seeds). Where it loses: 36 bright points under a few cm
of water at the bank — pipeline 2-3 of 36, elevation 36 of 36. Diagnosed 2026-11-16
(`python src/diagnostics/diagnose_inn_margin.py`): same symptom as the
Pielach margin under-call, mostly a different branch. 27 of the 32 land
calls lie outside the footprint, where both heads say land (median
`wcn_proba` 0.008, +1.4 dB, 6 peaks) and geometry is never asked; only 5-6
are the 0.5 guard vetoing geometry inside the footprint.

Base configuration (all three flags off), current code, fresh fit: **99.4%
[99.1, 99.7]** on the regions, **96.6% [91.4, 100]** on the 65. All three flags
on: 99.89% / 100%. The flags are worth ~0.5 points with current models. The
older 97.4 -> 98.7 -> 99.3 -> 99.9 ladder came from 2026-09-06 models that the
committed code no longer reproduces — withdrawn, do not quote it. No reach of
Inn is untouched by flag tuning, so no flags-on figure is a test result.

**External baselines (2026-12-02, `context/baseline_protocol.md` frozen
first, `python src/diagnostics/evaluate_baselines.py`, §17).** Scored once,
no fit. On Pielach the reference dataset's own published water surface model
(`Pielach_20241024_WSM.tif`, record `taz19-r6618`, 55 KB) given the same
0.30 m headroom as our geometry stage scores F1 0.909 [0.854, 0.947] against
our 0.911; paired -0.002 [-0.023, 0.031]. So the pipeline **matches the
provider's own surface**, not just our elevation rule (at 0.00 m the same
raster scores 0.667). On Inn a two-component GMM on elevation and
reflectance scores 0.942 [0.930, 0.953] against our 0.986 (paired -0.043
[-0.055, -0.032]) **but beats us on land below the waterline** (0.976
against 0.920, paired +0.056 [0.035, 0.072]) and ties on the gravel spit, so
**Inn strata C and D are not evidence for the sheet bootstrap** — the
protocol's first criterion fired and the claim is restated in §9. k-means on
the waveform recovers 30 of the 36 bright shallow-margin points where we get
3: a label-free method beats us on the known limit. Do not tune on it, both
test sets are used. No baseline works on both sites: the same GMM collapses
to F1 0.454 on Pielach, where its components separate bright from dark
rather than water from land (its "water" has median reflectance -15.0 dB
against -24.0 dB, and 43.1% of its water calls sit above 260.75 m).
**The GMM (B2) and k-means (B3) baselines are not Shaker et al. 2019 (C4)
or Liang et al. 2021 (C5)** — full texts read 2026-12-02
(`context/related_work.md`, "Reimplementation fidelity"). C4 splits one
1-D histogram and re-thresholds on elevation; C5 clusters raw infrared
amplitude, which our max-normalised grid removes, and its authors exclude
green-only systems. Call them "in the spirit of" C4/C5, never their
methods, and don't attribute B2's or B3's results to those papers.

`SurfaceConfig.resolve_uncertain` (default off) decides class 2 by the model's
own probability instead of emitting it. Residual base-configuration error is
mostly abstention (uncertain), not misclassification.

`CleanupConfig.majority_filter` (default off) flips points contradicted by
their neighbours; canopy is never moved.

`CleanupConfig.surface_prior` (default off) restores water the per-point model
rejects over reaches too deep for a bed echo: volume backscatter gives those
surface returns many peaks and a long record, i.e. the land signature. The
bootstrap gets them right from cell context the model cannot see, and a
probability floor of 0.15 keeps real land (~0.000) untouched.

**Pielach reference F1 is 0.911 [0.84, 0.95]**, not 0.931: the 0.931 dropped
our 1,203 uncertain points; counting abstention as a miss gives 0.911
(n = 26,645, only 28 ten-metre blocks). The channel-margin under-call is the
0.5 `deep_proba` guard letting the waveform ensemble veto geometry
(`src/lidarwater/_stages/surface.py`), not the footprint or z margin. Don't
tune that guard on the Mandlburger matches — it is the only independent
reference.

**Do not attempt a cross-site model.** Re-measured 2026-11-11 on honest labels
(`python src/diagnostics/measure_transfer.py` regenerates every number in
`context/cross_site_transfer.md`; 10 m block intervals). Waveform-only AUC
within a site: Pielach 0.890 [0.806, 0.946] on the Mandlburger matches (the
old 0.989 was against pipeline labels), Inn 0.993 on the regions. Transfer:
Pielach -> Inn 0.43-0.65 (chance); Inn -> Pielach 0.63-0.73 (weak, balanced
accuracy 0.52-0.57). Site-rank encoding and dropping `gap_ratio`, `n_gaps`,
`n_clusters`, `max_amp_norm_by_energy` do not help. Those four do die or
reverse on Inn, but **"export format is the cause" is not supported**:
re-exporting both surveys through one echo-window function makes the
gap/cluster shifts vanish and leaves transfer where it was. The bigger
difference is the recording itself (Inn's echo is 69 samples wide at half
maximum, Pielach's 3; an Inn record ends 7 Pielach-equivalent samples after
its first return). **Reflectance rank does not transfer**: Pielach -> Inn
0.601 [0.486, 0.740] on the regions; the old 0.958 and the "0.958 -> 0.745"
drop were artefacts of the 65 picked points' unusually bright land sample —
withdrawn.

Measured site profiles: Pielach — water 260.29 m, reflectance p5/50/95
-28.6/-22.3/-12.3 dB, energy gate 0.845, 46.1% of points >3 m above ground.
Inn — water 380.76 m (+120.5 m), reflectance +14.1 dB (p95 = +5.6 dB, i.e.
positive), energy gate 0.294, grid_origin=first_return, 1.3% of points >3 m
above ground.

## Data

Raw data at `data/` (gitignored):

| File | Size | Description |
|------|------|-------------|
| `data/Pielach/point_cloud_df.txt` | ~19 MB | ~234k rows: `x, y, z, _riegl.reflectance` (dB, negative values) |
| `data/Pielach/waveform_df.txt` | ~92 MB | Same row count: `Time [SI], Amplitude [ADC]` (stored as Python list strings) |
| `data/Inn_DeepLearning/point_cloud_df_inn.txt` | ~19 MB | 230,559 rows, same columns; z 377.5–386.4 m |
| `data/Inn_DeepLearning/waveform_df_inn.txt` | ~795 MB | Full-range-gate records: median ~410 samples/row spanning t 0–700, first return near sample 535, noise floor (10th percentile) ~27 ADC |

- Coordinates: ETRS89/UTM 33N (EPSG: 25833), local-offset (x ≈ -269, y ≈ 97, z ≈ 261–264)
- One waveform row can correspond to multiple point cloud rows (shared pulse, multiple extracted echoes)
- `Time [SI]`: sample intervals (~0.5 ns each); `Amplitude [ADC]`: raw digitizer counts
- Waveform time arrays are **non-contiguous** — gaps between clusters indicate distinct returns

## Domain Context (Critical)

**Scanner**: RIEGL VQ-840-GL, **532 nm green laser** (topo-bathymetric UAV LiDAR)
- Green light penetrates water → one pulse can yield returns from: (1) water surface, (2) water column backscatter, (3) riverbed
- Processing pipeline uses **OWP** (Online Waveform Processing) + **SVB** (Surface-Volume-Bottom) algorithm

**Study area**: Pielach River, Austria — surveyed October 2024, ~250k points at 15 cm spacing (downsampled from 1.6M)

**Elevation zones** (narrow river valley — critical for understanding feature behavior):
- z > 263.283m: 100% canopy — user-verified June 2026 (banks are tree-covered; only
  ~1% flat-ground label noise, handled by the open-sky-low exclusion)
- z 260.408–263.283m: transition — may be canopy, ground, or water; model must classify
- z ≤ 260.1m: water (surface + riverbed), 0% canopy
- Water surface sits at 259.85–260.75m (v10 local surface model)

**Key classification signals** (corrected — counter-intuitive):
- Water waveforms are **compact and early** — high `energy_concentration`, high `max_amp_norm_by_energy`
- Dry ground/gravel produces **complex multi-return** waveforms — more peaks and gaps than water
- `height_above_local_min_10m` is NOT a canopy detector in this valley — the river provides the 10m minimum for all bank points
- **Water depth masquerades as vegetation height** if the DTM (= riverbed under water)
  is the ground reference — always use max(DTM, water surface) for height features
- **Open-sky-low = not canopy**: ≤1 neighbor ≥2m overhead + <1.2m above reference is
  ground cover (grass/gravel/water); dipping branches keep their crown overhead
- **Pulse recovery**: hashing waveform rows groups shared pulses (1:1 row alignment
  with the point cloud; duplicate rows = multi-echo pulse) → echo rank features

## Model Architecture

### v6 — auto_labeler.py (waveform-only bootstrap)
Trains V6Net + XGBoost using waveform features + `reflectance_dB` — **no elevation, no geometry**.
Zone boundaries verified by manual cross-section inspection in CloudCompare.

### v8 — water_surface_model.py (surface-model refinement)
Refines v6 labels using a 5-phase geometry pipeline, then retrains V8Net + XGBoost:

- **Phase 1**: Two-tier concave-hull footprint from high-conf water anchors (eroded inward 1m)
  - Tier 1: conf ≥ 0.8, z < 259.6m (riverbed) | Tier 2: conf ≥ 0.85, z < 261.5m (surface)
- **Phase 2**: 2m-cell local surface grid, Gaussian-smoothed, RANSAC fallback for distant cells
- **Phase 3**: Inside footprint + z ≤ surface+0.3m → WATER; above → LAND
- **Phase 3b**: Waterbed reconstruction — recovers tree-over-water points missed by Phase 3 (label=3)
- **Phase 4**: Retrain V8Net + XGBoost on geometry-refined labels

**V8Net architecture** (must match `water_surface_model.py` and `inference_pipeline.py`):
`_CB(1,32,3) → _CB(32,64,5) → _CB(64,64,11) → MaxPool1d(4) → _CB(64,128,5) → AdaptiveAvgPool1d(1)`
fused with spatial MLP: `128 → 64 → 32`, head: `160 → 128 → 64 → 2`. No Dropout.

### WCN v9 — train_wcn_v9.py (current best deep model)
Three-phase training on 11 generalizable waveform features:
1. **Masked waveform autoencoder** — self-supervised, no labels (~50 epochs)
2. **Supervised fine-tuning** — confidence-weighted focal loss (~150 epochs)
3. **Pseudo-label refinement** — 2 rounds × 30 epochs

Input features: `features_v9.csv` (11 dimensionless ratios/counts). Input grids: `waveform_grids_norm.npy` (per-sample max-normalised). Deploy: `wcn_refined.pt` + `wcn_xgb.json`.

### v10 — water_surface_model.py --geometry-only (current best output)
Runs all geometry phases (1–3b) using WCN v9 probas as anchors — **no Phase 4 retraining**.
`wcn_proba` column auto-aliased to `deep_proba` for compatibility.
Output label values: 0=land, 1=water, 2=uncertain, 3=reconstructed-water (tree-over-water recovery).

**river_boundary.py** is used by v10 and v8 to draw probability-field contours at three thresholds:
- `PROB_INNER=0.65` (conservative), `PROB_CENTER=0.50`, `PROB_OUTER=0.35` (generous)

### Canopy v1 — train_canopy.py + merge_canopy.py (final stage)
XGBoost bootstrapped from z-band labels (z > 263.283 canopy, z ≤ 260.1 not) plus two
pseudo-negative rules (water-surface points; open-sky-low: n_above_2m ≤ 1 AND
height_above_ref < 1.2 m). **z is never a model feature** — features are echo rank
within pulse (waveform-row hashing recovers shared pulses), height above a
water-aware ground reference (DTM, raised to the v10 water surface), echo ratio,
points-overhead counts, and waveform shape. Runs AFTER v10 because the reference
surface needs the water model (water depth otherwise masquerades as vegetation
height). merge_canopy.py then overrides v10 land/uncertain with canopy (label 4);
water labels win conflicts. Full design + iteration log: `context/canopy_plan.md`.

The library also has an elevation-free option, `CanopyConfig(bootstrap="structure")`
(default stays `"zones"`; `derive_site_config` does not select it). It labels by
height above the water-aware reference instead of z: `> probe_height_m` (3 m) is
canopy, `< -surface_tol_m` is not. Agreement with the z-band model: 94.7% on
Pielach, 98.0% on Inn. It calls less canopy, almost entirely low returns under
crowns. There is no canopy truth, so neither definition is shown to be better.
The merge never touches water labels, so **no water F1 depends on the canopy
bootstrap**. Strict balanced accuracy can move by at most 0.065 points on
Inn. A protocol re-score is not worth it. `context/paper_context.md` §19,
`python src/diagnostics/diagnose_canopy_bootstrap.py [--inn]`.

## Parsing Waveform Data

Waveform columns are stored as **numpy `repr()` strings** — space-separated,
multi-line, e.g. `"[ 37  38  39 ...\n  55  56 ...]"`. This is NOT valid
Python list syntax: `ast.literal_eval` raises `SyntaxError` on it (missing
commas). Parse by extracting integers with a regex:

```python
import re
import numpy as np
import pandas as pd

NUM_RE = re.compile(r'[-+]?\d+')

def parse_array_string(s: str) -> np.ndarray:
    return np.array(NUM_RE.findall(s), dtype=np.int64)

wf = pd.read_csv('data/Pielach/waveform_df.txt')
wf['Time [SI]'] = wf['Time [SI]'].apply(parse_array_string)
wf['Amplitude [ADC]'] = wf['Amplitude [ADC]'].apply(parse_array_string)
```

For large-scale processing, use chunked reads: `pd.read_csv(..., chunksize=10_000)`.
The library equivalent is `lidarwater.io.read_pielach_txt(...)`, which does
exactly this (chunked, plus the `_riegl.reflectance` column rename).

## Code Review Standards

After completing any implementation, review the code for:
- Functions longer than 30 lines (likely doing too much — split it)
- Logic duplicated 3+ times (extract to a named helper)
- Magic numbers not assigned to a named constant
- Bare `except` or `except Exception` without re-raise or logging
- Python loops where vectorized numpy/pandas ops would work

Run /simplify before presenting code to the user.

### Python Style Rules

**Names**: `snake_case` vars/functions, `PascalCase` classes, `UPPER_CASE` module-level constants.

**Functions**: One job each. If you need "and" to describe it, split it. Max ~30 lines. Type-hint signatures:
```python
def compute_surface(grid: np.ndarray, sigma: float) -> np.ndarray:
```

**Imports**: stdlib → third-party → local. No wildcard imports (`from x import *`).

**Comments**: Explain *why*, not *what*. Self-explanatory code needs no comment.
```python
# BAD: increment counter
count += 1

# GOOD: SVB always yields surface echo first — skip it
peak_idx = peaks[1]
```

**Constants**: Magic values at module top, not buried in logic.
```python
RIVERBED_Z_MAX   = 259.6  # anchor cutoff for high-conf riverbed points
WATER_Z_MARGIN   = 0.3    # z headroom above local surface → still water
```

**Error handling**: Only at system boundaries (file I/O, raw data parsing). Don't wrap internal logic in try/except.

**Data code**: Vectorize. No row-by-row loops on DataFrames.
```python
# BAD
for i, row in df.iterrows():
    df.loc[i, 'label'] = 1 if row['z'] < thr else 0
# GOOD
df['label'] = (df['z'] < thr).astype(int)
```

**Paths**: `pathlib.Path` only, never `os.path`.

**No over-engineering**: No abstract base classes, factory patterns, or config objects unless reuse is proven. Three similar lines beat a premature abstraction.

## Agent skills

### Issue tracker

Issues tracked as GitHub Issues on `Chrisvenator/LidarWaterDetection` via `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Default five-role vocabulary (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: root `CONTEXT.md` + `docs/adr/`. See `docs/agents/domain.md`.
